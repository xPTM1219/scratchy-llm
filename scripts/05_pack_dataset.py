#!/usr/bin/env python3
"""Pack chat JSONL into uint16 token streams for the scratch GPT.

Renders each row with the role tags ``<|user|>`` / ``<|assistant|>``, encodes
it with the trained tokenizer, appends ``<|end|>``, and writes flat uint16
arrays to ``data/stream/train.bin`` and ``val.bin`` plus ``meta.json``.
"""
import argparse
import json
import pathlib
import sys

import numpy as np
from tokenizers import Tokenizer

USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"


def render_row(messages):
    """Render chat messages to tagged text."""
    parts = []
    for msg in messages:
        tag = USER if msg["role"] == "user" else ASSISTANT
        parts.append(f"{tag}\n{msg['content']}\n")
    return "".join(parts)


def pack_file(tok, path, out_path):
    """Tokenize one chat JSONL file and write the flat uint16 token stream."""
    ids = []
    user_id = tok.token_to_id(USER)
    asst_id = tok.token_to_id(ASSISTANT)
    end_id = tok.token_to_id(END)
    rows = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for msg in row["messages"]:
                ids.append(user_id if msg["role"] == "user" else asst_id)
                ids.extend(tok.encode("\n" + msg["content"] + "\n", add_special_tokens=False).ids)
            ids.append(end_id)
            rows += 1
    arr = np.asarray(ids, dtype=np.uint16)
    arr.tofile(out_path)
    return arr, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--train", default="data/chat/dataset-train.jsonl")
    ap.add_argument("--val", default="data/chat/dataset-val.jsonl")
    ap.add_argument("--outdir", default="data/stream")
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    train_path = outdir / "train.bin"
    val_path = outdir / "val.bin"
    train_arr, train_rows = pack_file(tok, args.train, train_path)
    val_arr, val_rows = pack_file(tok, args.val, val_path)

    meta = {
        "dtype": "uint16",
        "vocab_size": tok.get_vocab_size(),
        "n_tokens": int(train_arr.size),
        "n_tokens_val": int(val_arr.size),
        "n_rows": train_rows,
        "n_rows_val": val_rows,
        "eot_id": tok.token_to_id(END),
        "special_tokens": {
            "end": tok.token_to_id(END),
            "user": tok.token_to_id(USER),
            "assistant": tok.token_to_id(ASSISTANT),
        },
        "tokenizer": args.tokenizer,
    }
    (outdir / "meta.json").write_text(json.dumps(meta, indent=2))

    first = tok.decode(train_arr[:100].tolist(), skip_special_tokens=False)
    print(json.dumps(meta, indent=2))
    print(f"train.bin bytes={train_path.stat().st_size} expected={train_arr.size * 2}")
    print(f"first 100 tokens decode:\n{first[:1000]}")
    assert train_path.stat().st_size == train_arr.size * 2
    assert val_path.stat().st_size == val_arr.size * 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
