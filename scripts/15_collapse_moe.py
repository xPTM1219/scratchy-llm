#!/usr/bin/env python3
"""Collapse the Scratchy MoE checkpoint into a dense Qwen3 checkpoint.

`11_make_scratchy_moe.py` put FFN half 1 in experts 0 and 2 and FFN half 2 in
experts 1 and 3. The router can select two copies of the same half, and then
the other half is lost. This script averages the copies of each half and joins
the halves, so the model always uses the full FFN. No training is necessary.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import sys

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen3Config

EXPERT_KEY = re.compile(
    r"(model\.layers\.\d+\.mlp)\.experts\.(\d+)\.(\w+)\.weight")
SHARED_FIELDS = (
    "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "head_dim", "hidden_act",
    "max_position_embeddings", "initializer_range", "rms_norm_eps",
    "rope_parameters", "attention_bias", "attention_dropout",
    "tie_word_embeddings", "use_cache",
)


def collapse_experts(experts, proj, halves, scale):
    """Join the expert tensors of one projection into one dense tensor.

    [1] Expert `i` holds FFN slice `i % halves`. The mean of the copies of one
        slice is taken in fp32.
    [2] The rows of `gate_proj` and `up_proj` are FFN units. For `down_proj`
        the columns are the units, and the tensor was multiplied by `scale`
        at init, so the scale is removed here.
    """
    # See note [1] in the docstring
    parts = [
        torch.stack([experts[i].float()
                     for i in range(part, len(experts), halves)]).mean(0)
        for part in range(halves)
    ]
    # See note [2] in the docstring
    if proj == "down_proj":
        return torch.cat(parts, dim=1) / scale
    return torch.cat(parts, dim=0)


def collapse_state(path, cfg):
    """Return the dense state dict for the MoE safetensors file at *path*."""
    count = cfg["num_local_experts"]
    scale = count / cfg["num_experts_per_tok"]
    halves = count // 2
    state, groups = {}, {}
    with safe_open(path, "pt") as handle:
        for key in handle.keys():
            match = EXPERT_KEY.fullmatch(key)
            if match:
                mlp, idx, proj = match.groups()
                groups.setdefault((mlp, proj), {})[int(idx)] = (
                    handle.get_tensor(key))
            elif not key.endswith(".mlp.gate.weight"):
                state[key] = handle.get_tensor(key)
    for (mlp, proj), found in groups.items():
        if sorted(found) != list(range(count)):
            raise SystemExit(f"{mlp}.{proj}: found experts {sorted(found)}")
        dense = collapse_experts(
            [found[i] for i in range(count)], proj, halves, scale)
        state[f"{mlp}.{proj}.weight"] = dense.to(
            found[0].dtype).contiguous()
    return state


def compare_with_base(state, base_dir):
    """Check names and shapes against the base and return the FFN distance.

    The distance is `|new - base| / |base|`. A wrong half order or a wrong
    scale gives a distance near 1 or more.
    """
    base = {}
    for path in sorted(pathlib.Path(base_dir).glob("*.safetensors")):
        with safe_open(path, "pt") as handle:
            base.update({k: handle.get_tensor(k) for k in handle.keys()})
    if state["model.embed_tokens.weight"].shape == base.get(
            "lm_head.weight", torch.empty(0)).shape:
        base.pop("lm_head.weight")
    if {k: v.shape for k, v in state.items()} != {
            k: v.shape for k, v in base.items()}:
        raise SystemExit("tensor names or shapes differ from the dense base")
    worst = {}
    for key, new in state.items():
        proj = key.split(".")[-2]
        if ".mlp." in key:
            old = base[key].float()
            dist = float((new.float() - old).norm() / old.norm())
            worst[proj] = max(worst.get(proj, 0.0), dist)
    return worst


def main():
    """Parse arguments, collapse the experts, check and save the result."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="checkpoints/scratchy")
    ap.add_argument("--out", default="checkpoints/scratchy_0.6b_fix")
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B",
                    help="dense base in the local Hugging Face cache")
    ap.add_argument("--max-distance", type=float, default=0.2)
    args = ap.parse_args()

    src, out = pathlib.Path(args.src), pathlib.Path(args.out)
    if out.resolve() == src.resolve():
        raise SystemExit("--out must be different from --src")
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if cfg["num_local_experts"] != 2 * cfg["num_experts_per_tok"] or (
            cfg["num_experts_per_tok"] * cfg["moe_intermediate_size"]
            != cfg["intermediate_size"]):
        raise SystemExit("this expert layout is not two copies of the FFN")

    state = collapse_state(src / "model.safetensors", cfg)
    worst = compare_with_base(
        state, snapshot_download(args.base, local_files_only=True))
    if max(worst.values()) > args.max_distance:
        raise SystemExit(f"FFN too far from the base: {worst}")

    out.mkdir(parents=True, exist_ok=True)
    save_file(state, out / "model.safetensors", metadata={"format": "pt"})
    for name in ("tokenizer.json", "tokenizer_config.json",
                 "chat_template.jinja"):
        shutil.copyfile(src / name, out / name)
    eos = AutoTokenizer.from_pretrained(out).convert_tokens_to_ids(
        "<|im_end|>")
    config = Qwen3Config(
        intermediate_size=cfg["intermediate_size"], eos_token_id=eos,
        **{field: cfg[field] for field in SHARED_FIELDS})
    config.architectures = ["Qwen3ForCausalLM"]
    config.dtype = cfg["dtype"]
    config.save_pretrained(out)
    print(json.dumps({
        "out": str(out),
        "parameters": sum(t.numel() for t in state.values()),
        "largest_ffn_distance_from_base": worst,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
