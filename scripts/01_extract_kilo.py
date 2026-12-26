#!/usr/bin/env python3
"""Extract Kilo session conversations from kilo.db into a manifest JSONL.

Reads kilo.db read-only, walks message and part rows per session, applies the
content policy from the plan (text, tool call args, tool result output; no
reasoning; tool text capped at 1000 chars), scrubs secrets, and chunks the
turns to the manifest format.
"""
import argparse
import json
import os
import pathlib
import sqlite3
import sys
from collections import Counter, defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (  # noqa: E402
    TOOL_LIMIT,
    cap_text,
    chunk_turns,
    merge_adjacent,
    redact,
    write_manifest_row,
)

DEFAULT_DB = os.path.expanduser("~/.local/share/kilo/kilo.db")


def iter_sessions(con):
    """Yield (session_id, messages, parts) with both queries in lockstep.

    *messages* is a list of ``(id, time_created, data_dict)`` and *parts* a
    list of ``(message_id, time_created, data_dict)`` ordered by time and id.
    """
    msg_cur = con.execute(
        "SELECT id, session_id, time_created, data FROM message "
        "ORDER BY session_id, time_created, id"
    )
    part_cur = con.execute(
        "SELECT id, message_id, session_id, time_created, data FROM part "
        "ORDER BY session_id, time_created, id"
    )
    msg_row = msg_cur.fetchone()
    part_row = part_cur.fetchone()

    while msg_row is not None:
        sid = msg_row[1]
        messages = []
        while msg_row is not None and msg_row[1] == sid:
            messages.append((msg_row[0], msg_row[2], json.loads(msg_row[3])))
            msg_row = msg_cur.fetchone()
        parts = []
        while part_row is not None and part_row[2] < sid:
            part_row = part_cur.fetchone()
        while part_row is not None and part_row[2] == sid:
            parts.append((part_row[1], part_row[3], json.loads(part_row[4])))
            part_row = part_cur.fetchone()
        yield sid, messages, parts


def build_turns(messages, parts, stats):
    """Convert one Kilo session's messages and parts into role turns."""
    parts_by_msg = defaultdict(list)
    for message_id, _ts, pdata in parts:
        parts_by_msg[message_id].append(pdata)

    turns = []
    for msg_id, _ts, mdata in messages:
        role = mdata.get("role")
        if role not in ("user", "assistant"):
            stats["skip_message_role"] += 1
            continue
        for pdata in parts_by_msg.get(msg_id, []):
            if pdata.get("synthetic") or pdata.get("ignored"):
                stats["skip_synthetic_ignored"] += 1
                continue
            ptype = pdata.get("type")
            if ptype == "text":
                text = pdata.get("text") or ""
                if text.strip():
                    turns.append({"role": role, "content": text})
            elif ptype == "tool" and role == "assistant":
                name = pdata.get("tool") or "unknown"
                state = pdata.get("state") or {}
                inp = state.get("input")
                if isinstance(inp, str):
                    args = inp
                else:
                    args = json.dumps(inp, ensure_ascii=False)
                args = cap_text(args or "", TOOL_LIMIT)
                turns.append(
                    {"role": "assistant", "content": f"[tool_call {name}] {args}"}
                )
                error = state.get("error") or state.get("status") == "error"
                out = state.get("error") if error else state.get("output")
                if out is None:
                    out = ""
                if not isinstance(out, str):
                    out = json.dumps(out, ensure_ascii=False)
                out = cap_text(out, TOOL_LIMIT)
                label = f"[tool_result {name} error]" if error else f"[tool_result {name}]"
                turns.append({"role": "user", "content": f"{label} {out}"})
            else:
                stats[f"skip_part_{ptype}"] += 1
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
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--out", default="data/manifest/kilo.jsonl")
    ap.add_argument("--report", default="reports/extract_kilo.json")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = pathlib.Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    dirs = {row[0]: row[1] for row in con.execute("SELECT id, directory FROM session")}
    stats = Counter()
    per_source_turns = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for sid, messages, parts in iter_sessions(con):
            stats["sessions"] += 1
            turns = build_turns(messages, parts, stats)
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
            directory = dirs.get(sid) or ""
            project = os.path.basename(directory.rstrip("/")) or "unknown"
            for n, chunk in enumerate(chunks):
                write_manifest_row(
                    fh,
                    chunk,
                    {
                        "id": f"kilo:{sid}:{n}",
                        "session": sid,
                        "source": "kilo",
                        "project": project,
                    },
                )
                stats["rows"] += 1
                stats["chars"] += sum(len(m["content"]) for m in chunk)
                per_source_turns += len(chunk)
    con.close()

    stats["turns"] = per_source_turns
    report_path.write_text(json.dumps(dict(stats), indent=2, sort_keys=True))
    print(json.dumps(dict(stats), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
