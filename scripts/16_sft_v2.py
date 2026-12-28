#!/usr/bin/env python3
"""Fine-tune a dense base model for Scratchy v2 (full fp32 or LoRA).

Writes `best/` (dev-set selection), `last/` and, for LoRA, `merged/` (the best
adapters in the base) below the output folder. The log and the summary go to
`reports/`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sft_v2_data import Encoder  # noqa: E402
from sft_v2_train import (  # noqa: E402
    load_dev_cases,
    load_model,
    load_tokenizer,
    merge_adapter,
    save_model,
    train,
)


def main():
    """Parse arguments, encode the data, train and save."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", help="replaces `name` and the output folder")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="replace config values, for example lr=2e-4")
    args = ap.parse_args()
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text("utf-8"))
    for item in args.set:
        key, value = item.split("=", 1)
        try:
            cfg[key] = json.loads(value)
        except ValueError:
            cfg[key] = value
    if args.name:
        cfg["name"] = args.name
    out_dir = pathlib.Path("checkpoints") / cfg["name"]
    report = pathlib.Path("reports") / f"train_{cfg['name']}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(f"{report}.log", "w", encoding="utf-8") as handle:
        def log(text):
            """Print one line and add it to the log file."""
            print(text, flush=True)
            handle.write(text + "\n")
            handle.flush()

        log(json.dumps(cfg))
        tok = load_tokenizer(cfg)
        data = {}
        for part in ("train", "val"):
            encoder = Encoder(tok, cfg["seq_len"], cfg.get("template_kwargs"),
                              cfg.get("max_sequences_per_row", 8))
            data[part] = encoder.encode_file(cfg[f"{part}_file"])
            log(f"{part}: {json.dumps(encoder.stats)}")
        limit = cfg.get("val_sequences", 200)
        if len(data["val"]) > limit:
            data["val"] = random.Random(0).sample(data["val"], limit)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_model(cfg, device)
        summary = train(model, tok, data["train"], cfg, data["val"],
                        load_dev_cases(cfg), out_dir, log)
        save_model(model, tok, out_dir / "last")
        if device == "cuda":
            summary["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
        del model
        if cfg.get("mode", "lora") == "lora":
            merge_adapter(cfg["model"], out_dir / "best", out_dir / "merged")
            log(f"merged -> {out_dir / 'merged'}")
        summary["config"] = cfg
        pathlib.Path(f"{report}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
