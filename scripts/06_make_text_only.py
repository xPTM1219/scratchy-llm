#!/usr/bin/env python3
"""Build a text-only manifest: drop tool_call and tool_result turns.

Re-runs the extractor turn builders from kilo.db and the Termide sessions,
keeps only user text turns and assistant text turns, merges adjacent turns,
and re-chunks. The per-session split from ``data/manifest/all.jsonl`` is
reused so the splits stay comparable across models.
"""
import argparse
import importlib.util
import json
import pathlib
import sqlite3
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import chunk_turns, merge_adjacent, redact, write_manifest_row  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


def load_module(filename, name):
    """Import a numbered script from this directory as a module."""
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def filter_text_only(turns):
    """Drop tool_call/tool_result turns, keeping plain user/assistant text."""
    out = []
    for t in turns:
        c = t["content"].lstrip()
        if c.startswith("[tool_call") or c.startswith("[tool_result"):
            continue
        out.append(t)
    return out


def load_split_map(path):
    """Return {(source, session): split} from an existing manifest."""
    mapping = {}
    p = pathlib.Path(path)
    if not p.is_file():
        return mapping
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            meta = json.loads(line)["metadata"]
            mapping[(meta["source"], meta["session"])] = None
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row["metadata"]
            mapping[(meta["source"], meta["session"])] = row.get("split")
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(pathlib.Path.home() / ".local/share/kilo/kilo.db"))
    ap.add_argument("--termide-root", default=str(pathlib.Path.home() / ".config/termide/ai/sessions"))
    ap.add_argument("--split-manifest", default="data/manifest/all.jsonl")
    ap.add_argument("--out", default="data/manifest_text/all.jsonl")
    ap.add_argument("--report", default="reports/stats_text.md")
    args = ap.parse_args()

    kilo = load_module("01_extract_kilo.py", "extract_kilo")
    termide = load_module("02_extract_termide.py", "extract_termide")
    split_map = load_split_map(args.split_manifest)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    by_source = Counter()
    by_split = Counter()
    chars_by_source = Counter()
    sessions = {"train": set(), "val": set(), "test": set()}
    seen = set()

    def emit(chunk, meta, split):
        """Write one chunk unless its messages duplicate an earlier row."""
        sig = json.dumps(chunk, ensure_ascii=False, sort_keys=True)
        if sig in seen:
            stats["duplicate_rows"] += 1
            return
        seen.add(sig)
        write_manifest_row(fh, chunk, meta, split)
        stats["rows"] += 1
        nchars = sum(len(m["content"]) for m in chunk)
        stats["chars"] += nchars
        by_source[meta["source"]] += 1
        by_split[split] += 1
        chars_by_source[meta["source"]] += nchars
        sessions[split].add((meta["source"], meta["session"]))

    with out_path.open("w", encoding="utf-8") as fh:
        # Kilo sessions.
        con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
        dirs = {row[0]: row[1] for row in con.execute("SELECT id, directory FROM session")}
        for sid, messages, parts in kilo.iter_sessions(con):
            turns = kilo.build_turns(messages, parts, stats)
            turns = kilo.scrub_turns(turns, stats)
            turns = merge_adjacent(filter_text_only(turns))
            if not any(t["role"] == "assistant" for t in turns):
                stats["sessions_dropped_no_text_assistant"] += 1
                continue
            chunks = chunk_turns(turns)
            if not chunks:
                stats["sessions_dropped_empty"] += 1
                continue
            split = split_map.get(("kilo", sid)) or "train"
            directory = dirs.get(sid) or ""
            project = directory.rstrip("/").rsplit("/", 1)[-1] or "unknown"
            for n, chunk in enumerate(chunks):
                emit(
                    chunk,
                    {"id": f"kilo:{sid}:{n}", "session": sid, "source": "kilo", "project": project},
                    split,
                )
        con.close()

        # Termide sessions.
        import glob
        files = sorted(glob.glob(str(pathlib.Path(args.termide_root) / "**" / "*.jsonl"), recursive=True))
        for path in files:
            header, events = termide.load_events(path)
            stem = pathlib.Path(path).stem
            sid = header.get("id") or stem.split("_")[-1]
            cwd = header.get("cwd") or ""
            project = cwd.rstrip("/").rsplit("/", 1)[-1] or "unknown"
            turns = termide.build_turns(events, stats)
            turns = termide.scrub_turns(turns, stats)
            turns = merge_adjacent(filter_text_only(turns))
            if not any(t["role"] == "assistant" for t in turns):
                stats["sessions_dropped_no_text_assistant"] += 1
                continue
            chunks = chunk_turns(turns)
            if not chunks:
                stats["sessions_dropped_empty"] += 1
                continue
            split = split_map.get(("termide", sid)) or "train"
            for n, chunk in enumerate(chunks):
                emit(
                    chunk,
                    {"id": f"termide:{sid}:{n}", "session": sid, "source": "termide", "project": project},
                    split,
                )

    total_chars = sum(chars_by_source.values())
    lines = [
        "# sm-llm text-only manifest stats",
        "",
        f"- rows: {stats['rows']}",
        f"- total chars: {total_chars}",
        f"- estimated tokens (chars/4): {total_chars // 4}",
        "",
        "| source | rows | chars | est. tokens |",
        "|---|---:|---:|---:|",
    ]
    for src in sorted(by_source):
        lines.append(f"| {src} | {by_source[src]} | {chars_by_source[src]} | {chars_by_source[src] // 4} |")
    lines += [
        "",
        "| split | sessions | rows |",
        "|---|---:|---:|",
    ]
    for sp in ("train", "val", "test"):
        lines.append(f"| {sp} | {len(sessions[sp])} | {by_split[sp]} |")
    lines += [
        "",
        "## Counters",
        "",
        "```",
        json.dumps(dict(stats), indent=2, sort_keys=True),
        "```",
        "",
    ]
    rp = pathlib.Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
