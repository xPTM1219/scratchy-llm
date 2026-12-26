#!/usr/bin/env python3
"""Train a byte-level BPE tokenizer for the scratch GPT model.

Reads the chat training split (``data/chat/dataset-train.jsonl``), trains a
BPE tokenizer with vocabulary 16384 plus the special tokens ``<|end|>``,
``<|user|>``, ``<|assistant|>``, saves it to ``data/tokenizer.json``, and
reports round-trip and compression checks.
"""
import argparse
import glob
import json
import pathlib
import sys
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|end|>", "<|user|>", "<|assistant|>"]


def iter_texts(paths):
    """Yield message texts from chat JSONL files."""
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for msg in row["messages"]:
                    yield msg["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/chat/dataset-train.jsonl")
    ap.add_argument("--out", default="data/tokenizer.json")
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--report", default="reports/tokenizer.md")
    args = ap.parse_args()

    paths = [args.train]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(iter_texts(paths), trainer=trainer)
    tok.add_special_tokens(SPECIAL_TOKENS)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))

    # Round-trip check.
    samples = [
        "hello world",
        SPECIAL_TOKENS[1] + "\nFix the bug.\n" + SPECIAL_TOKENS[2] + "\nDone.\n" + SPECIAL_TOKENS[0],
        "def f(x):\n    return x * 2\n",
    ]
    for s in samples:
        enc = tok.encode(s, add_special_tokens=False)
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        if dec != s:
            print(f"ROUNDTRIP FAIL: {s!r} -> {dec!r}", file=sys.stderr)
            return 1

    # Compression over the training corpus.
    n_chars = 0
    n_tokens = 0
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for msg in row["messages"]:
                    n_chars += len(msg["content"])
                    n_tokens += len(tok.encode(msg["content"], add_special_tokens=False).ids)
    ratio = n_tokens / max(1, n_chars)
    report = (
        "# Tokenizer report\n\n"
        f"- vocab_size: {tok.get_vocab_size()}\n"
        f"- special_tokens: {SPECIAL_TOKENS}\n"
        f"- train chars: {n_chars}\n"
        f"- train tokens: {n_tokens}\n"
        f"- tokens/char: {ratio:.4f}\n"
        f"- chars/token: {1 / ratio:.3f}\n"
        "- round-trip: OK\n"
    )
    rp = pathlib.Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(report)
    print(report)
    print(f"saved tokenizer -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
