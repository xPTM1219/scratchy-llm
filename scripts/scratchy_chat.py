#!/usr/bin/env python3
"""Interactive chat with the Scratchy model, showing parsed tool calls.

Uses the Scratchy chat template and default system prompt (no thinking block).
Built-in tool schemas are included unless ``--no-tools`` is given. The chat
prints any ``<tool_call>`` blocks as parsed name/arguments lines; it does not
execute tools.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scratchy_format import (  # noqa: E402
    IM_END,
    parse_tool_calls,
    render_messages,
    strip_tool_call_blocks,
)
from scratchy_tools import builtin_tools  # noqa: E402


def show_tool_calls(reply):
    """Print parsed tool calls from *reply* and return them."""
    calls = parse_tool_calls(reply)
    for name, arguments, raw in calls:
        if name is None:
            print(f"[tool_call parse error] {raw}")
        else:
            print(f"[tool_call] {name}({json.dumps(arguments, ensure_ascii=False)})")
    return calls


def main():
    """Parse arguments, load the model, and run chat."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="checkpoints/scratchy")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "cpu"])
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--prompt", default=None,
                    help="one-shot prompt; omit for interactive mode")
    ap.add_argument("--system", default=None)
    ap.add_argument("--no-tools", action="store_true")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model_path = pathlib.Path(args.ckpt)
    if not model_path.is_dir():
        raise SystemExit(f"checkpoint not found: {model_path}")
    tok = AutoTokenizer.from_pretrained(model_path)
    template_path = model_path / "chat_template.jinja"
    if not getattr(tok, "chat_template", None) and template_path.is_file():
        tok.chat_template = template_path.read_text(encoding="utf-8")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    model.config.output_router_logits = False
    im_end_id = tok.convert_tokens_to_ids(IM_END)
    tools = None if args.no_tools else builtin_tools()
    conversation = []
    if args.system:
        conversation.append({"role": "system", "content": args.system})

    def respond(user_text):
        """Generate one assistant reply and append it to the conversation."""
        conversation.append({"role": "user", "content": user_text})
        prompt = render_messages(
            conversation, tools=tools, add_generation_prompt=True
        )
        ids = tok.encode(
            prompt, add_special_tokens=False, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature if args.temperature > 0 else None,
                top_p=args.top_p,
                eos_token_id=im_end_id,
                pad_token_id=im_end_id,
            )
        text = tok.decode(
            out[0][ids.shape[1]:].tolist(), skip_special_tokens=False
        )
        reply = text.split(IM_END)[0]
        conversation.append({"role": "assistant", "content": reply})
        return reply

    if args.prompt:
        reply = respond(args.prompt)
        print(reply)
        calls = show_tool_calls(reply)
        if calls and not strip_tool_call_blocks(reply):
            return 0
        return 0

    print("Chat with Scratchy. Type 'exit' or Ctrl-D to quit.")
    while True:
        try:
            line = input("\nuser> ")
        except (EOFError, KeyboardInterrupt):
            break
        if line.strip() in ("exit", "quit"):
            break
        if not line.strip():
            continue
        reply = respond(line)
        print("\nassistant> " + reply)
        show_tool_calls(reply)
    return 0


if __name__ == "__main__":
    sys.exit(main())
