#!/usr/bin/env python3
"""Train the scratch GPT on the packed token stream.

Reads a YAML config, streams random batches from ``data/stream/{train,val}.bin``,
runs AdamW with cosine learning-rate decay, bf16 autocast, optional gradient
checkpointing, logs step/val loss, tokens/s, and peak VRAM, and saves
checkpoints under the configured output directory.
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scratch_model import GPT  # noqa: E402


def load_config(path):
    """Load a YAML config file."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_batch(data, seq_len, batch_size, device, generator=None):
    """Sample a random (x, y) batch from a flat token array."""
    n = len(data) - seq_len - 1
    ix = torch.randint(0, n, (batch_size,), generator=generator)
    arr = np.stack([data[i : i + seq_len + 1] for i in ix.tolist()])
    x = torch.from_numpy(arr[:, :-1].astype(np.int64)).to(device)
    y = torch.from_numpy(arr[:, 1:].astype(np.int64)).to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model, data, cfg, device, eval_iters=20):
    """Average loss over a few random batches from *data*."""
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(data, cfg["seq_len"], cfg["batch_size"], device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            _, loss = model(x, y, use_checkpoint=False)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def lr_for_step(step, cfg, total_steps):
    """Cosine schedule with linear warmup."""
    warmup = cfg.get("warmup_steps", min(100, max(1, total_steps // 10)))
    min_lr = cfg.get("min_lr", cfg["lr"] * 0.1)
    if step < warmup:
        return cfg["lr"] * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_lr + 0.5 * (cfg["lr"] - min_lr) * (1 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--report-name", default=None)
    ap.add_argument("--stream-dir", default="data/stream")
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

    meta = json.loads((pathlib.Path(args.stream_dir) / "meta.json").read_text())
    train_tokens = np.memmap(
        pathlib.Path(args.stream_dir) / "train.bin", dtype=np.uint16, mode="r"
    )
    val_tokens = np.memmap(
        pathlib.Path(args.stream_dir) / "val.bin", dtype=np.uint16, mode="r"
    )
    vocab_size = int(meta["vocab_size"])

    torch.manual_seed(cfg.get("seed", 1337))
    model = GPT(
        vocab_size=vocab_size,
        dim=cfg["dim"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        seq_len=cfg["seq_len"],
        dropout=cfg.get("dropout", 0.0),
    ).to(device)
    print(f"params: {model.num_params() / 1e6:.2f}M")

    tokens_per_step = cfg["batch_size"] * cfg.get("grad_accum", 1) * cfg["seq_len"]
    if args.max_steps is not None:
        total_steps = args.max_steps
    else:
        epochs = cfg.get("epochs", 1)
        total_steps = max(1, int(epochs * len(train_tokens) / tokens_per_step))
    print(f"tokens/step={tokens_per_step} total_steps={total_steps}")

    decay = {n for n, p in model.named_parameters() if p.dim() >= 2}
    params = [
        {"params": [p for n, p in model.named_parameters() if n in decay], "weight_decay": cfg.get("weight_decay", 0.1)},
        {"params": [p for n, p in model.named_parameters() if n not in decay], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.95))
    use_ckpt = bool(cfg.get("grad_checkpoint", False))
    amp_enabled = device.type == "cuda"
    eval_interval = cfg.get("eval_interval", max(1, total_steps // 20))
    log_interval = cfg.get("log_interval", 10)
    save_interval = cfg.get("save_interval", 0)

    if amp_enabled:
        torch.cuda.reset_peak_memory_stats(device)

    log_fh = log_path.open("w", encoding="utf-8")

    def log(msg):
        print(msg)
        log_fh.write(msg + "\n")
        log_fh.flush()

    best_val = float("inf")
    t_start = time.time()
    tokens_seen = 0
    model.train()
    for step in range(total_steps):
        lr = lr_for_step(step, cfg, total_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        step_t0 = time.time()
        opt.zero_grad(set_to_none=True)
        accum = cfg.get("grad_accum", 1)
        last_loss = 0.0
        for _ in range(accum):
            x, y = get_batch(train_tokens, cfg["seq_len"], cfg["batch_size"], device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                _, loss = model(x, y, use_checkpoint=use_ckpt)
                loss = loss / accum
            loss.backward()
            last_loss += loss.item()
            tokens_seen += x.numel()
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
            val_loss = estimate_loss(model, val_tokens, cfg, device)
            log(f"step {step}/{total_steps} val_loss={val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                save_ckpt(model, cfg, out_dir, step, "best")
        if save_interval and (step + 1) % save_interval == 0:
            save_ckpt(model, cfg, out_dir, step, f"step{step + 1}")

    save_ckpt(model, cfg, out_dir, total_steps - 1, "final")
    elapsed = time.time() - t_start
    tok_s = tokens_seen / max(elapsed, 1e-6)
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if amp_enabled else 0.0
    summary = {
        "name": name,
        "device": str(device),
        "params": model.num_params(),
        "steps": total_steps,
        "tokens_seen": tokens_seen,
        "elapsed_s": elapsed,
        "tok_per_s": tok_s,
        "peak_vram_gb": peak,
        "best_val_loss": best_val,
        "final_loss": last_loss,
    }
    (log_dir / f"train_{name}.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary, indent=2))
    log_fh.close()
    print(f"best_val_loss={best_val:.4f} saved -> {out_dir}")
    return 0


def save_ckpt(model, cfg, out_dir, step, tag):
    """Save model weights and config under *out_dir* as ``<tag>.pt``."""
    path = pathlib.Path(out_dir) / f"{tag}.pt"
    torch.save(
        {"model": model.state_dict(), "config": model.config, "step": step},
        path,
    )
    return path


if __name__ == "__main__":
    sys.exit(main())
