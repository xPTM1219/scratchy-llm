#!/usr/bin/env python3
"""Evaluate installed Ollama models on the v2 cases.

Each request goes through the Ollama chat API, so the result covers the chat
template, the quantization and the tool-call parser. Writes one JSON file for
each model and one Markdown table with all results in the output folder.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_v2_lib import (  # noqa: E402
    GROUPS,
    load_cases,
    run_case,
    summarize,
    wilson,
)
from scratchy_tools import SYSTEM_PROMPT  # noqa: E402


def post(host, route, body, timeout=300):
    """Send one JSON request to Ollama and return the JSON reply."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"{host}{route}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


class OllamaChat:
    """Chat backend for one Ollama model, with speed counters."""

    def __init__(self, host, model, num_ctx, num_predict, model_settings):
        """Read the model capabilities and keep the request options."""
        self.host, self.model = host, model
        self.options = {"num_predict": num_predict, "seed": 1}
        if not model_settings:
            self.options.update(temperature=0, num_ctx=num_ctx)
        info = post(host, "/api/show", {"model": model})
        self.thinking = "thinking" in info.get("capabilities", [])
        self.details = info.get("details", {})
        self.out_tokens = self.out_ns = 0

    def __call__(self, messages, tools):
        """Send one turn and return content, calls and JSON problems."""
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": self.options, "keep_alive": "5m"}
        if tools:
            body["tools"] = tools
        if self.thinking:
            body["think"] = False
        try:
            reply = post(self.host, "/api/chat", body)
        except urllib.error.HTTPError as exc:
            text = exc.read().decode(errors="replace")
            if re.search(r"tool|pars|json", text, re.I):
                return {"content": "", "tool_calls": [], "invalid": text}
            raise RuntimeError(f"Ollama error {exc.code}: {text}") from exc
        self.out_tokens += reply.get("eval_count", 0)
        self.out_ns += reply.get("eval_duration", 0)
        message = reply["message"]
        content = message.get("content") or ""
        calls = []
        for call in message.get("tool_calls") or []:
            function = call["function"]
            args = function.get("arguments")
            calls.append((function.get("name", ""),
                          args if isinstance(args, dict) else {}))
        # A call that Ollama cannot parse stays in the text.
        leak = re.search(r"</?tool_call>|<function=", content)
        return {"content": content, "tool_calls": calls,
                "invalid": content if leak else None}


def disk_and_vram(host, model):
    """Return the file size and the VRAM use of *model* in GB."""
    def find(route):
        for item in post(host, route, None).get("models", []):
            if item["name"].removesuffix(":latest") == model.removesuffix(
                    ":latest"):
                return item
        return {}
    return (find("/api/tags").get("size", 0) / 1e9,
            find("/api/ps").get("size_vram", 0) / 1e9)


def write_table(out_dir, split):
    """Write the Markdown table for all JSON results of *split*."""
    results = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(out_dir.glob(f"{split}__*.json"))]
    results.sort(key=lambda r: -r["summary"]["total"][0])
    lines = [
        f"# Eval v2 results ({split} split)", "",
        "Pass rates in percent. `total` has the 95% Wilson interval.", "",
        "| Model | " + " | ".join(GROUPS) + " | total | unneeded calls | "
        "invented tools | invalid JSON | bad arguments | GB | VRAM GB | "
        "tok/s |",
        "|---|" + "---:|" * (len(GROUPS) + 8),
    ]
    for res in results:
        summ = res["summary"]
        cells = []
        for group in GROUPS:
            good, count = summ["groups"].get(group, (0, 0))
            cells.append(f"{100 * good / count:.1f}" if count else "-")
        good, count = summ["total"]
        low, high = wilson(good, count)
        cells.append(f"{100 * good / count:.1f} ({low:.0f}-{high:.0f})")
        cells += [str(summ[k]) for k in ("unneeded_calls", "invented",
                                         "invalid_json", "bad_args")]
        cells += [f"{res['disk_gb']:.2f}", f"{res['vram_gb']:.2f}",
                  f"{res['tok_s']:.0f}"]
        lines.append(f"| {res['label']} | " + " | ".join(cells) + " |")
    path = out_dir / f"{split}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main():
    """Parse arguments, run each model and write the reports."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--cases", default="data/eval_v2")
    ap.add_argument("--out", default="reports/eval_v2")
    ap.add_argument("--host", default=os.environ.get(
        "OLLAMA_HOST", "127.0.0.1:11434"))
    ap.add_argument("--system", default="scratchy",
                    choices=["scratchy", "model"],
                    help="scratchy: send the training prompt; "
                         "model: use the prompt in the Modelfile")
    ap.add_argument("--model-settings", action="store_true",
                    help="use temperature and num_ctx of the Modelfile")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--num-predict", type=int, default=512)
    args = ap.parse_args()
    host = args.host if "://" in args.host else f"http://{args.host}"
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = load_cases(f"{args.cases}/{args.split}.jsonl")
    system = SYSTEM_PROMPT if args.system == "scratchy" else None

    for model in args.models:
        chat = OllamaChat(host, model, args.num_ctx, args.num_predict,
                          args.model_settings)
        start = time.time()
        records = [run_case(case, chat, system) for case in cases]
        disk, vram = disk_and_vram(host, model)
        label = model
        if args.system == "model" or args.model_settings:
            label += " (Modelfile settings)"
        result = {
            "label": label, "model": model, "details": chat.details,
            "summary": summarize(records), "disk_gb": disk, "vram_gb": vram,
            "tok_s": chat.out_tokens / max(chat.out_ns / 1e9, 1e-9),
            "seconds": time.time() - start, "records": records,
        }
        safe = re.sub(r"[^\w.-]+", "_", label).strip("_")
        path = out_dir / f"{args.split}__{safe}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                        encoding="utf-8")
        print(label, json.dumps(result["summary"]),
              f"{result['seconds']:.0f}s", flush=True)
    print(f"wrote {write_table(out_dir, args.split)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
