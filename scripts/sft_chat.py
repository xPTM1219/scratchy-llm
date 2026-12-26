#!/usr/bin/env python3
"""Interactive chat with the fine-tuned Qwen3 model using manual ChatML."""
import argparse
import pathlib
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def build_prompt(messages):
    """Render chat messages as a ChatML prompt ending with the assistant tag."""
    parts = []
    for msg in messages:
        parts.append(f"{IM_START}{msg['role']}\n{msg['content']}{IM_END}\n")
    parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft_qwen3_0.6b")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--prompt", default=None, help="one-shot prompt; omit for interactive mode")
    ap.add_argument("--system", default=None)
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    ckpt_path = pathlib.Path(args.ckpt)
    model_path = str(ckpt_path if ckpt_path.is_dir() else pathlib.Path(args.ckpt).parent)
    tok = AutoTokenizer.from_pretrained(model_path)
    weight_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=weight_dtype, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    im_end = tok.convert_tokens_to_ids(IM_END)

    conversation = []
    if args.system:
        conversation.append({"role": "system", "content": args.system})

    def respond(user_text):
        """Generate one assistant reply and append it to the conversation."""
        conversation.append({"role": "user", "content": user_text})
        prompt = build_prompt(conversation)
        ids = tok.encode(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=im_end,
                pad_token_id=im_end,
            )
        text = tok.decode(out[0][ids.shape[1]:].tolist(), skip_special_tokens=False)
        reply = text.split(IM_END)[0]
        conversation.append({"role": "assistant", "content": reply})
        return reply

    if args.prompt:
        print(respond(args.prompt))
        return 0

    print("Chat with the model. Type 'exit' or Ctrl-D to quit.")
    while True:
        try:
            line = input("\nuser> ")
        except (EOFError, KeyboardInterrupt):
            break
        if line.strip() in ("exit", "quit"):
            break
        if not line.strip():
            continue
        print("\nassistant> " + respond(line))
    return 0


if __name__ == "__main__":
    sys.exit(main())
