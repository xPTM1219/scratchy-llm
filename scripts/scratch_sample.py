#!/usr/bin/env python3
"""Generate text from a scratch GPT checkpoint."""
import argparse
import pathlib
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scratch_model import GPT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/scratch_500m/final.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument(
        "--prompt", default="<|user|>\nExplain what this project does.\n<|assistant|>\n"
    )
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = GPT(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = Tokenizer.from_file(args.tokenizer)
    torch.manual_seed(args.seed)

    ids = tok.encode(args.prompt, add_special_tokens=False).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    text = tok.decode(out[0].tolist(), skip_special_tokens=False)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
