#!/usr/bin/env python3
"""Extract Termide session conversations into a manifest JSONL.

Globs ``~/.config/termide/ai/sessions/**/*.jsonl``, orders message events by
timestamp, applies the content policy from the plan (text, tool_call
name/arguments, tool_result text; no thinking; images skipped; tool text
capped at 1000 chars), scrubs secrets, and chunks the turns.
"""
import argparse
import glob
import json
import os
import pathlib
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (  # noqa: E402
    TOOL_LIMIT,
    cap_text,
    chunk_turns,
    merge_adjacent,
    redact,
    write_manifest_row,
)

DEFAULT_ROOT = os.path.expanduser("~/.config/termide/ai/sessions")


def load_events(path):
    """Read one Termide JSONL session file into (header, events)."""
    header = {}
    events = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for order, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "session":
                header = obj
                continue
            obj["_order"] = order
            events.append(obj)
    return header, events


def build_turns(events, stats):
    """Convert one session's events into ordered role turns."""
    messages = [e for e in events if e.get("type") == "message"]
    messages.sort(key=lambda e: (e.get("timestamp", 0), e.get("_order", 0)))
    turns = []
    for event in messages:
        msg = event.get("message") or {}
        role = msg.get("role")
        content = msg.get("content") or []
        if role == "user":
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    text = part.get("text") or ""
                    if text.strip():
                        turns.append({"role": "user", "content": text})
                else:
                    stats[f"skip_user_part_{part.get('type')}"] += 1
        elif role == "assistant":
            for part in content:
                ptype = part.get("type")
                if ptype == "text":
                    text = part.get("text") or ""
                    if text.strip():
                        turns.append({"role": "assistant", "content": text})
                elif ptype == "tool_call":
                    name = part.get("name") or "unknown"
                    arguments = part.get("arguments")
                    if isinstance(arguments, str):
                        args = arguments
                    else:
                        args = json.dumps(arguments, ensure_ascii=False)
                    args = cap_text(args or "", TOOL_LIMIT)
                    turns.append(
                        {"role": "assistant", "content": f"[tool_call {name}] {args}"}
                    )
                else:
                    stats[f"skip_assistant_part_{ptype}"] += 1
        elif role == "tool_result":
            name = msg.get("tool_name") or "unknown"
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part.get("text") or "")
                else:
                    stats["skip_tool_result_part"] += 1
            text = "\n".join(parts)
            text = cap_text(text, TOOL_LIMIT)
            label = f"[tool_result {name} error]" if msg.get("is_error") else f"[tool_result {name}]"
            turns.append({"role": "user", "content": f"{label} {text}"})
        else:
            stats[f"skip_message_role_{role}"] += 1
    return turns


def scrub_turns(turns, stats):
    """Redact secrets from every turn and count hits."""
    out = []
    for t in turns:
        text, hits = redact(t["content"])
        if hits:
            stats["redaction_hits"] += hits
            stats["redaction_turns"] += 1
        out.append({"role": t["role"], "content": text})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default="data/manifest/termide.jsonl")
    ap.add_argument("--report", default="reports/extract_termide.json")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = pathlib.Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.root, "**", "*.jsonl"), recursive=True))
    stats = Counter()
    stats["files"] = len(files)

    with out_path.open("w", encoding="utf-8") as fh:
        for path in files:
            header, events = load_events(path)
            stats["sessions"] += 1
            stem = pathlib.Path(path).stem
            sid = header.get("id") or stem.split("_")[-1]
            cwd = header.get("cwd") or ""
            project = os.path.basename(cwd.rstrip("/")) or "unknown"
            turns = build_turns(events, stats)
            turns = scrub_turns(turns, stats)
            turns = merge_adjacent(turns)
            if not any(t["role"] == "assistant" for t in turns):
                stats["sessions_dropped_no_assistant"] += 1
                continue
            chunks = chunk_turns(turns)
            if not chunks:
                stats["sessions_dropped_empty"] += 1
                continue
            stats["sessions_kept"] += 1
            for n, chunk in enumerate(chunks):
                write_manifest_row(
                    fh,
                    chunk,
                    {
                        "id": f"termide:{sid}:{n}",
                        "session": sid,
                        "source": "termide",
                        "project": project,
                    },
                )
                stats["rows"] += 1
                stats["chars"] += sum(len(m["content"]) for m in chunk)
                stats["turns"] += len(chunk)

    report_path.write_text(json.dumps(dict(stats), indent=2, sort_keys=True))
    print(json.dumps(dict(stats), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
