#!/usr/bin/env python3
"""Upcycle Qwen/Qwen3-0.6B into the Scratchy MoE checkpoint.

Creates a Qwen3MoeForCausalLM (8 experts, top-2, moe_intermediate_size 768),
copies embeddings, attention and norms 1:1, splits each dense MLP into
expert slices, adds small noise to the second half of the experts, and
initializes every router gate with small random weights. Saves the initial
checkpoint, runs a dense-vs-MoE val-loss parity check, and writes the report.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import sys

import torch
import yaml
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scratchy_format import encode_row  # noqa: E402


def load_yaml(path):
    """Load the MoE YAML config."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_config(cfg, experts, top_k, moe_intermediate):
    """Build the Qwen3MoeConfig from the YAML table and CLI overrides."""
    config = Qwen3MoeConfig(
        vocab_size=cfg["vocab_size"],
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"],
        hidden_act=cfg["hidden_act"],
        max_position_embeddings=cfg["max_position_embeddings"],
        rms_norm_eps=cfg["rms_norm_eps"],
        attention_bias=cfg["attention_bias"],
        attention_dropout=cfg["attention_dropout"],
        tie_word_embeddings=cfg["tie_word_embeddings"],
        rope_parameters=cfg["rope_parameters"],
        num_local_experts=experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_intermediate,
        decoder_sparse_step=cfg["decoder_sparse_step"],
        mlp_only_layers=cfg.get("mlp_only_layers") or [],
        norm_topk_prob=cfg["norm_topk_prob"],
        router_aux_loss_coef=cfg["router_aux_loss_coef"],
        output_router_logits=cfg.get("output_router_logits", False),
    )
    config.head_dim = cfg["head_dim"]
    config.architectures = ["Qwen3MoeForCausalLM"]
    config._name_or_path = "Scratchy"
    return config


def copy_weights(dense, moe, cfg, stats, parity_init=False):
    """Copy dense weights into the MoE model and split dense MLPs."""
    dsd = dense.state_dict()
    msd = moe.state_dict()
    experts = cfg.num_local_experts
    moe_inter = cfg.moe_intermediate_size
    dense_inter = dense.config.intermediate_size
    num_slices = experts // 2
    if dense_inter != num_slices * moe_inter:
        raise SystemExit(
            f"dense intermediate {dense_inter} != {num_slices} * {moe_inter}"
        )

    copied = 0
    with torch.no_grad():
        for name, tensor in dsd.items():
            if name in msd and tensor.shape == msd[name].shape:
                msd[name].copy_(tensor)
                copied += 1
        # Tied lm_head may not be a separate dense state entry in all versions.
        if hasattr(dense, "lm_head") and hasattr(moe, "lm_head"):
            if dense.lm_head.weight.shape == moe.lm_head.weight.shape:
                moe.lm_head.weight.copy_(dense.lm_head.weight)

    torch.manual_seed(1234)
    scale = (experts / cfg.num_experts_per_tok) if parity_init else 1.0
    for layer_idx in range(cfg.num_hidden_layers):
        dlayer = dense.model.layers[layer_idx]
        mlayer = moe.model.layers[layer_idx]
        gate = dlayer.mlp.gate_proj.weight.detach()
        up = dlayer.mlp.up_proj.weight.detach()
        down = dlayer.mlp.down_proj.weight.detach()
        gate_up = mlayer.mlp.experts.gate_up_proj
        down_proj = mlayer.mlp.experts.down_proj
        with torch.no_grad():
            for expert in range(experts):
                slice_idx = expert % num_slices
                start = slice_idx * moe_inter
                end = start + moe_inter
                gate_slice = gate[start:end].clone()
                up_slice = up[start:end].clone()
                down_slice = down[:, start:end].clone() * scale
                if expert >= num_slices and not parity_init:
                    for piece in (gate_slice, up_slice, down_slice):
                        noise_std = 0.01 * float(piece.std())
                        piece.add_(torch.randn_like(piece) * noise_std)
                        stats["expert_slices_noised"] += 1
                gate_up[expert, :moe_inter].copy_(gate_slice)
                gate_up[expert, moe_inter:].copy_(up_slice)
                down_proj[expert].copy_(down_slice)
        with torch.no_grad():
            if parity_init:
                # Paired equal router rows pick one whole pair (0,1) or
                # (2,3); both pairs hold the same two dense halves, so the
                # top-2 average matches the dense MLP after the scale.
                router = mlayer.mlp.gate.weight
                half = experts // 2
                vec_a = torch.randn(router.shape[1]) * 0.01
                vec_b = torch.randn(router.shape[1]) * 0.01
                router[:half].copy_(vec_a.unsqueeze(0))
                router[half:].copy_(vec_b.unsqueeze(0))
            else:
                mlayer.mlp.gate.weight.normal_(mean=0.0, std=0.01)
    stats["copied_state_entries"] = copied
    unmatched = [
        name for name, tensor in dsd.items()
        if not (name in msd and tensor.shape == msd[name].shape)
        and not name.endswith(("gate_proj.weight", "up_proj.weight",
                               "down_proj.weight"))
    ]
    stats["unmatched_dense_keys"] = len(unmatched)
    stats["unmatched_dense_key_names"] = unmatched[:20]
    return moe


def model_param_count(model):
    """Return the total parameter count."""
    return sum(p.numel() for p in model.parameters())


def check_router_gates(model):
    """Return gate std/min/max/nonzero summary over all layers."""
    stds = []
    nonzeros = []
    for layer in model.model.layers:
        weight = layer.mlp.gate.weight.detach().float()
        stds.append(float(weight.std()))
        nonzeros.append(int((weight != 0).sum().item()))
    return {
        "layers": len(stds),
        "min_std": min(stds),
        "max_std": max(stds),
        "min_nonzero": min(nonzeros),
        "max_nonzero": max(nonzeros),
    }


def build_val_chunks(tokenizer, val_path, seq_len, limit=20):
    """Build up to *limit* evenly spaced val chunks of scratchy rows."""
    tokens = []
    labels = []
    with open(val_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            ids, lab = encode_row(tokenizer, row)
            tokens.extend(ids)
            labels.extend(lab)
    n_chunks = len(tokens) // seq_len
    if n_chunks == 0:
        return []
    if limit < n_chunks:
        step = max(1, n_chunks // limit)
        indices = list(range(0, n_chunks, step))[:limit]
    else:
        indices = list(range(n_chunks))
    chunks = []
    for idx in indices:
        start = idx * seq_len
        x = torch.tensor(tokens[start:start + seq_len], dtype=torch.long)
        y = torch.tensor(labels[start:start + seq_len], dtype=torch.long)
        if (y[1:] != -100).any():
            chunks.append((x, y))
    return chunks


@torch.no_grad()
def eval_loss(model, chunks, device):
    """Return token-weighted cross-entropy over the val chunks."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in chunks:
        x = x.unsqueeze(0).to(device)
        y = y.unsqueeze(0).to(device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            out = model(input_ids=x, labels=y)
        ntok = int((y[:, 1:] != -100).sum().item())
        total_loss += float(out.loss.item()) * ntok
        total_tokens += ntok
    return total_loss / max(1, total_tokens), total_tokens


def write_model_card(out_dir, param_count, cfg):
    """Write the Scratchy checkpoint model card."""
    text = (
        "# Scratchy (Scratchy-0.6B-MoE)\n\n"
        "Scratchy is a small mixture-of-experts assistant upcycled from\n"
        "Qwen3-0.6B for local text-only use. It has no thinking mode and no\n"
        "vision input.\n\n"
        f"- Experts: {cfg['num_local_experts']}, top-{cfg['num_experts_per_tok']}\n"
        f"- moe_intermediate_size: {cfg['moe_intermediate_size']}\n"
        f"- Parameters: {param_count:,}\n"
        "- Chat template: `chat_template.jinja` (Qwen3 tool XML, no thinking)\n"
        "- System prompt default: Scratchy identity\n"
    )
    (out_dir / "README.md").write_text(text, encoding="utf-8")


def main():
    """Parse arguments, upcycle, save, run parity check, write report."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/scratchy_moe.yaml")
    ap.add_argument("--dense-model", default=None)
    ap.add_argument("--out", default="checkpoints/scratchy_moe_init")
    ap.add_argument("--report", default="reports/scratchy_upcycle.md")
    ap.add_argument("--template", default="configs/scratchy_chat_template.jinja")
    ap.add_argument("--val-file", default="data/scratchy/val.jsonl")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--experts", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--moe-intermediate", type=int, default=None)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "cpu"])
    ap.add_argument("--parity-init", action="store_true")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    dense_name = args.dense_model or cfg.get("dense_model", "Qwen/Qwen3-0.6B")
    experts = args.experts or cfg["num_local_experts"]
    top_k = args.top_k or cfg["num_experts_per_tok"]
    moe_inter = args.moe_intermediate or cfg["moe_intermediate_size"]
    cfg["num_local_experts"] = experts
    cfg["num_experts_per_tok"] = top_k
    cfg["moe_intermediate_size"] = moe_inter
    if experts != 8:
        cfg["fallback"] = f"{experts} experts, top-{top_k}, moe {moe_inter}"

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    torch.manual_seed(1337)

    print(f"loading dense {dense_name} ...", flush=True)
    dense = AutoModelForCausalLM.from_pretrained(
        dense_name, dtype=torch.float32, attn_implementation="sdpa"
    )
    config = build_config(cfg, experts, top_k, moe_inter)
    print(f"creating MoE {experts} experts top-{top_k} moe={moe_inter} ...",
          flush=True)
    moe = Qwen3MoeForCausalLM(config)
    stats = {"expert_slices_noised": 0}
    moe = copy_weights(
        dense, moe, config, stats,
        parity_init=(args.parity_init or bool(cfg.get("parity_init", False))),
    )
    moe.tie_weights()
    params = model_param_count(moe)
    gate_stats = check_router_gates(moe)
    print(f"params={params:,} gate_std={gate_stats['min_std']:.4f}.."
          f"{gate_stats['max_std']:.4f} copied={stats['copied_state_entries']} "
          f"unmatched={stats['unmatched_dense_keys']}", flush=True)

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    config.output_router_logits = False
    config._name_or_path = "Scratchy"
    config.architectures = ["Qwen3MoeForCausalLM"]
    template_text = pathlib.Path(args.template).read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(dense_name)
    tokenizer.chat_template = template_text

    moe = moe.to(torch.bfloat16)
    moe.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    shutil.copyfile(args.template, out_dir / "chat_template.jinja")
    write_model_card(out_dir, params, cfg)
    # Re-write config explicitly so the name and router flag stay set.
    saved_config = AutoConfig.from_pretrained(out_dir)
    saved_config._name_or_path = "Scratchy"
    saved_config.output_router_logits = False
    saved_config.architectures = ["Qwen3MoeForCausalLM"]
    saved_config.save_pretrained(out_dir)
    config_path = out_dir / "config.json"
    config_json = json.loads(config_path.read_text(encoding="utf-8"))
    config_json["_name_or_path"] = "Scratchy"
    config_path.write_text(
        json.dumps(config_json, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"saved -> {out_dir}", flush=True)

    parity = {"skipped": True}
    if not args.skip_parity and pathlib.Path(args.val_file).is_file():
        print("building parity val chunks ...", flush=True)
        chunks = build_val_chunks(
            tokenizer, args.val_file, args.seq_len, limit=args.eval_batches
        )
        if chunks:
            dense_eval = AutoModelForCausalLM.from_pretrained(
                dense_name, dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to(device)
            moe_eval = Qwen3MoeForCausalLM.from_pretrained(
                out_dir, dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to(device)
            dense_loss, dense_ntok = eval_loss(dense_eval, chunks, device)
            moe_loss, moe_ntok = eval_loss(moe_eval, chunks, device)
            del dense_eval, moe_eval
            if device.type == "cuda":
                torch.cuda.empty_cache()
            parity = {
                "skipped": False,
                "chunks": len(chunks),
                "seq_len": args.seq_len,
                "dense_loss": dense_loss,
                "moe_init_loss": moe_loss,
                "delta_nats": moe_loss - dense_loss,
                "dense_tokens": dense_ntok,
                "moe_tokens": moe_ntok,
            }
            print(f"parity: dense={dense_loss:.4f} moe={moe_loss:.4f} "
                  f"delta={moe_loss - dense_loss:+.4f}", flush=True)

    report_lines = [
        "# Scratchy MoE upcycle report",
        "",
        f"- dense base: `{dense_name}`",
        f"- checkpoint: `{out_dir}`",
        f"- experts: {experts}, top-k: {top_k}, "
        f"moe_intermediate_size: {moe_inter}",
        f"- total parameters: {params:,}",
        f"- active parameters (top-{top_k}): "
        f"{params - (experts - top_k) * config.num_hidden_layers * 3 * config.hidden_size * moe_inter:,}",
        f"- copied dense state entries: {stats['copied_state_entries']}",
        f"- unmatched dense keys: {stats['unmatched_dense_keys']} "
        f"{stats['unmatched_dense_key_names']}",
        f"- noised expert slices: {stats['expert_slices_noised']}",
        f"- router gate init: std {gate_stats['min_std']:.4f}.."
        f"{gate_stats['max_std']:.4f}, nonzero {gate_stats['min_nonzero']}.."
        f"{gate_stats['max_nonzero']}",
        "",
        "## Dense vs MoE-init parity",
        "",
    ]
    if parity.get("skipped"):
        report_lines += ["Parity check skipped (no val chunks).", ""]
    else:
        delta = parity["delta_nats"]
        fallback = delta > 0.5
        report_lines += [
            f"- val chunks: {parity['chunks']} x {parity['seq_len']} tokens",
            f"- dense loss: {parity['dense_loss']:.4f}",
            f"- MoE init loss: {parity['moe_init_loss']:.4f}",
            f"- delta: {delta:+.4f} nats",
            f"- fallback needed (> 0.5 nats): **{fallback}**",
            "",
        ]
        if fallback:
            report_lines += [
                "The init loss delta is above 0.5 nats. The plan fallback is",
                "4 experts, top-2, `moe_intermediate_size = 1536` "
                "(same total size, no sparse speed gain).",
                "",
            ]
    report_path = pathlib.Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"wrote report -> {report_path}", flush=True)
    print(json.dumps({"params": params, "parity": parity}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
