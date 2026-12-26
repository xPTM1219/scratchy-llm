#!/usr/bin/env python3
"""Full fine-tune Qwen/Qwen3-0.6B on chat JSONL with assistant-only loss.

Builds ChatML manually (``<|im_start|>role\\n...<|im_end|>\\n``), masks labels
with -100 on all non-assistant tokens (the assistant ``<|im_end|>`` token is
kept as a label), packs examples into ``seq_len`` chunks, and trains with
AdamW + cosine schedule, bf16 autocast, gradient clipping, and checkpointing.
Saves the model with safetensors via ``save_pretrained``.
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def load_config(path):
    """Load a YAML config file."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def enc_ids(tok, text):
    """Encode *text* to a list of token ids without special tokens."""
    out = tok.encode(text, add_special_tokens=False)
    return out.ids if hasattr(out, "ids") else list(out)


def build_packed_stream(tok, path, seq_len):
    """Tokenize chat JSONL into packed (tokens, labels) chunks.

    Returns two int32 numpy arrays of shape (n_chunks, seq_len). All label
    positions that are not assistant content or the assistant ``<|im_end|>``
    token are set to -100.
    """
    im_start = tok.convert_tokens_to_ids(IM_START)
    im_end = tok.convert_tokens_to_ids(IM_END)
    newline = enc_ids(tok, "\n")
    role_ids = {
        r: enc_ids(tok, f"{r}\n")
        for r in ("user", "assistant", "system")
    }
    tokens = []
    labels = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for msg in row["messages"]:
                role = msg["role"]
                prefix = [im_start] + role_ids[role]
                content = enc_ids(tok, msg["content"])
                suffix = [im_end] + newline
                tokens.extend(prefix + content + suffix)
                if role == "assistant":
                    labels.extend([-100] * len(prefix) + content + [im_end] + [-100] * len(newline))
                else:
                    labels.extend([-100] * (len(prefix) + len(content) + len(suffix)))
    n_chunks = len(tokens) // seq_len
    t = np.asarray(tokens[: n_chunks * seq_len], dtype=np.int32).reshape(n_chunks, seq_len)
    y = np.asarray(labels[: n_chunks * seq_len], dtype=np.int32).reshape(n_chunks, seq_len)
    # Drop chunks with no predicted (shifted) assistant label; an all-(-100)
    # target makes the HF cross-entropy loss NaN.
    keep = (y[:, 1:] != -100).any(axis=1)
    return t[keep], y[keep]


def lr_for_step(step, cfg, total_steps):
    """Cosine schedule with linear warmup."""
    warmup = cfg.get("warmup_steps", min(100, max(1, total_steps // 10)))
    min_lr = cfg.get("min_lr", cfg["lr"] * 0.1)
    if step < warmup:
        return cfg["lr"] * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_lr + 0.5 * (cfg["lr"] - min_lr) * (1 + math.cos(math.pi * prog))


def sample_batch(t, y, batch_size, device, generator=None):
    """Return random (inputs, labels) tensors from packed chunks."""
    n = t.shape[0]
    idx = torch.randint(0, n, (batch_size,), generator=generator)
    x = torch.from_numpy(t[idx.numpy()].astype(np.int64)).to(device)
    lab = torch.from_numpy(y[idx.numpy()].astype(np.int64)).to(device)
    return x, lab


@torch.no_grad()
def estimate_loss(model, t, y, cfg, device, eval_iters=None):
    """Validation loss over the whole val set (deterministic).

    *eval_iters* is kept for config compatibility: when set and smaller than
    the number of chunks, that many evenly spaced chunks are evaluated.
    """
    model.eval()
    n = t.shape[0]
    if eval_iters and eval_iters < n:
        step = max(1, n // int(eval_iters))
        idxs = list(range(0, n, step))[: int(eval_iters)]
    else:
        idxs = list(range(n))
    total_loss = 0.0
    total_tokens = 0
    for i in idxs:
        x = torch.from_numpy(t[i : i + 1].astype(np.int64)).to(device)
        lab = torch.from_numpy(y[i : i + 1].astype(np.int64)).to(device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            out = model(input_ids=x, labels=lab)
        ntok = int((lab[:, 1:] != -100).sum().item())
        total_loss += out.loss.item() * ntok
        total_tokens += ntok
    model.train()
    return total_loss / max(1, total_tokens)


def save_model(model, tok, out_dir):
    """Save model weights (safetensors) and tokenizer to *out_dir*."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--report-name", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    name = args.report_name or cfg.get("name") or pathlib.Path(args.config).stem
    out_dir = pathlib.Path(args.out or cfg.get("out_dir") or f"checkpoints/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = pathlib.Path("reports")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"train_{name}.log"

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device: {device} | config: {args.config} | out: {out_dir}")

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    print("tokenizing train/val ...")
    train_t, train_y = build_packed_stream(tok, cfg["train_file"], cfg["seq_len"])
    val_t, val_y = build_packed_stream(tok, cfg["val_file"], cfg["seq_len"])
    print(f"train chunks={train_t.shape} val chunks={val_t.shape}")

    weight_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"],
        dtype=weight_dtype,
        attn_implementation="sdpa",
    ).to(device)
    if cfg.get("grad_checkpoint", True):
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    tokens_per_step = cfg["batch_size"] * cfg.get("grad_accum", 1) * cfg["seq_len"]
    steps_per_epoch = max(1, (train_t.shape[0] * cfg["seq_len"]) // tokens_per_step)
    if args.max_steps is not None:
        total_steps = args.max_steps
    else:
        total_steps = int(cfg.get("epochs", 1) * steps_per_epoch)
    print(f"tokens/step={tokens_per_step} steps/epoch={steps_per_epoch} total_steps={total_steps}")

    decay = {n for n, p in model.named_parameters() if p.dim() >= 2}
    params = [
        {"params": [p for n, p in model.named_parameters() if n in decay], "weight_decay": cfg.get("weight_decay", 0.01)},
        {"params": [p for n, p in model.named_parameters() if n not in decay], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.95))
    amp_enabled = device.type == "cuda"
    eval_interval = cfg.get("eval_interval", 50)
    log_interval = cfg.get("log_interval", 5)
    torch.manual_seed(cfg.get("seed", 1337))

    if amp_enabled:
        torch.cuda.reset_peak_memory_stats(device)
    log_fh = log_path.open("w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    best_val = float("inf")
    best_step = -1
    t_start = time.time()
    tokens_seen = 0
    last_loss = 0.0
    for step in range(total_steps):
        lr = lr_for_step(step, cfg, total_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        accum = cfg.get("grad_accum", 1)
        last_loss = 0.0
        for _ in range(accum):
            x, lab = sample_batch(train_t, train_y, cfg["batch_size"], device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(input_ids=x, labels=lab)
                loss = out.loss / accum
            loss.backward()
            last_loss += loss.item()
            tokens_seen += int(x.numel())
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
        opt.step()

        if step % log_interval == 0 or step == total_steps - 1:
            dt = time.time() - t_start
            tok_s = tokens_seen / max(dt, 1e-6)
            vram = ""
            if amp_enabled:
                vram = f" vram={torch.cuda.max_memory_allocated(device) / 1e9:.2f}GB"
            log(
                f"step {step}/{total_steps} loss={last_loss:.4f} lr={lr:.2e} "
                f"tok/s={tok_s:.0f}{vram}"
            )

        if (step + 1) % eval_interval == 0 or step == total_steps - 1:
            val_loss = estimate_loss(
                model, val_t, val_y, cfg, device, eval_iters=cfg.get("eval_iters", 10)
            )
            log(f"step {step}/{total_steps} val_loss={val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                best_step = step
                save_model(model, tok, out_dir)
                log(f"saved best checkpoint -> {out_dir}")

    last_dir = out_dir
    if best_step != total_steps - 1:
        # Do not overwrite the best checkpoint with a worse final state.
        last_dir = out_dir.parent / f"{out_dir.name}_last"
        save_model(model, tok, last_dir)
        log(f"final weights -> {last_dir}")
    elapsed = time.time() - t_start
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if amp_enabled else 0.0
    summary = {
        "name": name,
        "device": str(device),
        "params": sum(p.numel() for p in model.parameters()),
        "steps": total_steps,
        "tokens_seen": tokens_seen,
        "elapsed_s": elapsed,
        "tok_per_s": tokens_seen / max(elapsed, 1e-6),
        "peak_vram_gb": peak,
        "best_val_loss": best_val,
        "final_loss": last_loss,
    }
    (log_dir / f"train_{name}.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary, indent=2))
    log_fh.close()
    print(f"saved -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
