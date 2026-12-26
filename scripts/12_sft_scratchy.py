#!/usr/bin/env python3
"""SFT trainer for Scratchy with the Scratchy template and tool calls.

Builds packed token/label chunks through ``scratchy_format.encode_row`` so
only assistant text, tool-call JSON and assistant ``<|im_end|>`` tokens are
trained. Enables router logits for the auxiliary load-balancing loss, logs
aux loss and per-expert token shares at every eval, and saves the best
checkpoint with the Scratchy template, tokenizer and model card.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scratchy_format import encode_row  # noqa: E402
from scratchy_tools import SYSTEM_PROMPT  # noqa: E402

TEMPLATE_PATH = pathlib.Path("configs/scratchy_chat_template.jinja")


def load_config(path):
    """Load a YAML config file."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_packed_stream(tokenizer, path, seq_len):
    """Tokenize JSONL rows into packed (tokens, labels) chunks.

    Returns two int32 numpy arrays of shape (n_chunks, seq_len). Chunks
    with no predicted assistant label are dropped.
    """
    tokens = []
    labels = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            ids, lab = encode_row(tokenizer, row)
            tokens.extend(ids)
            labels.extend(lab)
    n_chunks = len(tokens) // seq_len
    t = np.asarray(
        tokens[: n_chunks * seq_len], dtype=np.int32
    ).reshape(n_chunks, seq_len)
    y = np.asarray(
        labels[: n_chunks * seq_len], dtype=np.int32
    ).reshape(n_chunks, seq_len)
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


def parse_eval_indices(n, eval_iters):
    """Pick evenly spaced chunk indices for validation."""
    if eval_iters and eval_iters < n:
        step = max(1, n // int(eval_iters))
        return list(range(0, n, step))[: int(eval_iters)]
    return list(range(n))


def expert_token_share(router_logits, top_k, num_experts):
    """Return per-expert share of selected tokens across all MoE layers."""
    counts = torch.zeros(num_experts, dtype=torch.float64)
    total = 0
    for layer_logits in router_logits or ():
        if layer_logits is None:
            continue
        logits = layer_logits.reshape(-1, num_experts).float()
        probs = torch.softmax(logits, dim=-1)
        k = min(top_k, num_experts)
        indices = torch.topk(probs, k, dim=-1).indices
        flat = indices.reshape(-1).cpu()
        counts += torch.bincount(flat, minlength=num_experts).double()
        total += flat.numel()
    if total == 0:
        return [0.0] * num_experts
    return [float(x / total) for x in counts]


@torch.no_grad()
def estimate_loss(model, t, y, device, eval_iters, top_k, num_experts):
    """Return token-weighted val CE loss, mean aux loss and expert share."""
    was_training = model.training
    model.eval()
    cfg = model.config
    aux_coef = float(getattr(cfg, "router_aux_loss_coef", 0.0))
    n = t.shape[0]
    idxs = parse_eval_indices(n, eval_iters)
    total_ce = 0.0
    total_aux = 0.0
    total_tokens = 0
    share_sum = [0.0] * num_experts
    n_chunks = 0
    for i in idxs:
        x = torch.from_numpy(t[i:i + 1].astype(np.int64)).to(device)
        lab = torch.from_numpy(y[i:i + 1].astype(np.int64)).to(device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            out = model(input_ids=x, labels=lab)
        ntok = int((lab[:, 1:] != -100).sum().item())
        aux = float(out.aux_loss.item()) if out.aux_loss is not None else 0.0
        # out.loss = CE + aux_coef * aux_loss.
        ce = float(out.loss.item()) - aux_coef * aux
        total_ce += ce * ntok
        total_aux += aux
        total_tokens += ntok
        n_chunks += 1
        share = expert_token_share(
            out.router_logits, top_k, num_experts
        )
        for j in range(num_experts):
            share_sum[j] += share[j]
    if was_training:
        model.train()
    val_ce = total_ce / max(1, total_tokens)
    mean_aux = total_aux / max(1, n_chunks)
    mean_share = [x / max(1, n_chunks) for x in share_sum]
    return val_ce, mean_aux, mean_share


def save_checkpoint(model, tok, out_dir, report_name):
    """Save model, tokenizer, template and model card to *out_dir*."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    old_router = model.config.output_router_logits
    model.config.output_router_logits = False
    model.save_pretrained(out_dir, safe_serialization=True)
    model.config.output_router_logits = old_router
    tok.save_pretrained(out_dir)
    if TEMPLATE_PATH.is_file():
        shutil.copyfile(TEMPLATE_PATH, out_dir / "chat_template.jinja")
    config_path = out_dir / "config.json"
    config_json = json.loads(config_path.read_text(encoding="utf-8"))
    config_json["_name_or_path"] = "Scratchy"
    config_json["output_router_logits"] = False
    config_json["use_cache"] = True
    config_path.write_text(
        json.dumps(config_json, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    params = sum(p.numel() for p in model.parameters())
    card = (
        "# Scratchy (Scratchy-0.6B-MoE)\n\n"
        "Scratchy is a small mixture-of-experts assistant fine-tuned on local\n"
        "OpenWebUI, Kilo and Termide data plus curated behavior rows. It has\n"
        "no thinking mode and no vision input.\n\n"
        f"- Parameters: {params:,}\n"
        "- Experts: "
        f"{model.config.num_experts} top-{model.config.num_experts_per_tok}, "
        f"moe_intermediate_size {model.config.moe_intermediate_size}\n"
        "- Default system prompt is Scratchy; see `chat_template.jinja`.\n"
        f"- Training run: `{report_name}`\n"
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8")


def setup_optimizer(model, cfg, lr=None):
    """Create AdamW with weight decay on 2D+ parameters."""
    decay = {n for n, p in model.named_parameters() if p.dim() >= 2}
    params = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and n in decay
            ],
            "weight_decay": cfg.get("weight_decay", 0.01),
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and n not in decay
            ],
            "weight_decay": 0.0,
        },
    ]
    params = [group for group in params if group["params"]]
    return torch.optim.AdamW(params, lr=lr or cfg["lr"], betas=(0.9, 0.95))


def main():
    """Parse arguments and run SFT training."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--report-name", default=None)
    ap.add_argument("--freeze-embeddings", action="store_true")
    ap.add_argument("--router-warmup", type=int, default=0)
    ap.add_argument("--kd-coef", type=float, default=0.0)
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
    print(f"device: {device} | config: {args.config} | out: {out_dir}",
          flush=True)

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if TEMPLATE_PATH.is_file():
        tok.chat_template = TEMPLATE_PATH.read_text(encoding="utf-8")
    print("tokenizing train/val ...", flush=True)
    train_t, train_y = build_packed_stream(tok, cfg["train_file"], cfg["seq_len"])
    val_t, val_y = build_packed_stream(tok, cfg["val_file"], cfg["seq_len"])
    print(f"train chunks={train_t.shape} val chunks={val_t.shape}",
          flush=True)

    weight_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=weight_dtype, attn_implementation="sdpa"
    ).to(device)
    model.config.output_router_logits = True
    if cfg.get("grad_checkpoint", True):
        model.config.use_cache = False
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.train()
    if args.freeze_embeddings:
        model.model.embed_tokens.weight.requires_grad = False
        if hasattr(model, "lm_head"):
            model.lm_head.weight.requires_grad = False

    top_k = model.config.num_experts_per_tok
    num_experts = model.config.num_local_experts

    teacher = None
    if args.kd_coef > 0:
        teacher_path = cfg.get("teacher", "Qwen/Qwen3-0.6B")
        teacher = AutoModelForCausalLM.from_pretrained(
            teacher_path, dtype=weight_dtype, attn_implementation="sdpa"
        ).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

    tokens_per_step = cfg["batch_size"] * cfg.get("grad_accum", 1) * cfg["seq_len"]
    steps_per_epoch = max(1, (train_t.shape[0] * cfg["seq_len"]) // tokens_per_step)
    total_steps = (
        args.max_steps if args.max_steps is not None
        else int(cfg.get("epochs", 1) * steps_per_epoch)
    )
    print(f"tokens/step={tokens_per_step} steps/epoch={steps_per_epoch} "
          f"total_steps={total_steps}", flush=True)

    torch.manual_seed(cfg.get("seed", 1337))
    generator = torch.Generator()
    generator.manual_seed(cfg.get("seed", 1337))
    amp_enabled = device.type == "cuda"
    eval_interval = cfg.get("eval_interval", 50)
    log_interval = cfg.get("log_interval", 5)
    log_fh = log_path.open("w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    if amp_enabled:
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    tokens_seen = 0
    last_loss = 0.0
    last_aux = 0.0

    if args.router_warmup > 0:
        log(f"router warm-up for {args.router_warmup} steps")
        for p in model.parameters():
            p.requires_grad = False
        for layer in model.model.layers:
            layer.mlp.gate.weight.requires_grad = True
        opt = setup_optimizer(model, cfg, lr=1e-3)
        for step in range(args.router_warmup):
            opt.zero_grad(set_to_none=True)
            accum = cfg.get("grad_accum", 1)
            for _ in range(accum):
                x, lab = sample_batch(
                    train_t, train_y, cfg["batch_size"], device, generator
                )
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16,
                    enabled=amp_enabled,
                ):
                    out = model(input_ids=x, labels=lab)
                    loss = out.loss / accum
                loss.backward()
                last_aux = float(out.aux_loss.item()) if out.aux_loss is not None else 0.0
                tokens_seen += int(x.numel())
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            opt.step()
            if step % max(1, log_interval) == 0 or step == args.router_warmup - 1:
                log(f"router {step}/{args.router_warmup} aux={last_aux:.4f}")
        for p in model.parameters():
            p.requires_grad = True
        if args.freeze_embeddings:
            model.model.embed_tokens.weight.requires_grad = False
            if hasattr(model, "lm_head"):
                model.lm_head.weight.requires_grad = False

    opt = setup_optimizer(model, cfg)
    best_val = float("inf")
    best_step = -1
    best_aux = 0.0
    best_share = [0.0] * num_experts
    all_experts_used = False

    for step in range(total_steps):
        lr = lr_for_step(step, cfg, total_steps)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        accum = cfg.get("grad_accum", 1)
        last_loss = 0.0
        ce_sum = 0.0
        aux_sum = 0.0
        for _ in range(accum):
            x, lab = sample_batch(
                train_t, train_y, cfg["batch_size"], device, generator
            )
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                out = model(input_ids=x, labels=lab)
                loss = out.loss / accum
                if teacher is not None:
                    with torch.no_grad():
                        teacher_logits = teacher(input_ids=x).logits
                    mask = lab[:, 1:] != -100
                    if mask.any():
                        s_logits = out.logits[:, :-1][mask].float()
                        t_logits = teacher_logits[:, :-1][mask].float()
                        kd = F.kl_div(
                            F.log_softmax(s_logits, dim=-1),
                            F.softmax(t_logits, dim=-1),
                            reduction="batchmean",
                        )
                        loss = loss + args.kd_coef * kd / accum
            loss.backward()
            last_loss += float(loss.item())
            aux = float(out.aux_loss.item()) if out.aux_loss is not None else 0.0
            last_aux = aux
            aux_sum += aux
            aux_coef = float(getattr(model.config, "router_aux_loss_coef", 0.0))
            ce_sum += float(out.loss.item()) - aux_coef * aux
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
                f"step {step}/{total_steps} loss={last_loss:.4f} "
                f"ce={ce_sum / accum:.4f} aux={aux_sum / accum:.4f} "
                f"lr={lr:.2e} tok/s={tok_s:.0f}{vram}"
            )

        if (step + 1) % eval_interval == 0 or step == total_steps - 1:
            val_loss, val_aux, share = estimate_loss(
                model, val_t, val_y, device,
                cfg.get("eval_iters", 10), top_k, num_experts,
            )
            used = all(s > 0 for s in share)
            log(
                f"step {step}/{total_steps} val_loss={val_loss:.4f} "
                f"val_aux={val_aux:.4f} experts_used={used} "
                f"expert_share={[round(s, 4) for s in share]}"
            )
            if val_loss < best_val:
                best_val = val_loss
                best_step = step
                best_aux = val_aux
                best_share = share
                all_experts_used = used
                save_checkpoint(model, tok, out_dir, name)
                log(f"saved best checkpoint -> {out_dir}")

    last_dir = out_dir
    if best_step != total_steps - 1:
        last_dir = out_dir.parent / f"{out_dir.name}_last"
        save_checkpoint(model, tok, last_dir, name)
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
        "best_step": best_step,
        "best_aux_loss": best_aux,
        "best_expert_share": best_share,
        "all_experts_used": all_experts_used,
        "final_loss": last_loss,
        "final_aux_loss": last_aux,
        "router_aux_loss_coef": float(model.config.router_aux_loss_coef),
        "num_experts": int(num_experts),
        "num_experts_per_tok": int(top_k),
        "freeze_embeddings": bool(args.freeze_embeddings),
        "router_warmup": int(args.router_warmup),
        "kd_coef": float(args.kd_coef),
    }
    (log_dir / f"train_{name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    log(json.dumps(summary, indent=2))
    log_fh.close()
    print(f"saved -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
