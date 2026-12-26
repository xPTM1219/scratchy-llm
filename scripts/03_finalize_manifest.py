#!/usr/bin/env python3
"""Merge extractor manifests, dedupe, assign per-session splits, write stats.

Reads ``data/manifest/kilo.jsonl`` and ``termide.jsonl``, drops exact row
duplicates, assigns each session (source + session id) to train/val/test with
a seeded 90/5/5 split, and writes ``data/manifest/all.jsonl`` and
``reports/stats.md``.
"""
import argparse
import json
import pathlib
import random
import sys
from collections import Counter, defaultdict


def load_rows(paths):
    """Load manifest rows from *paths* and drop exact duplicate messages."""
    rows = []
    seen = set()
    dupes = 0
    for path in paths:
        if not pathlib.Path(path).is_file():
            print(f"WARN: missing manifest {path}", file=sys.stderr)
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sig = json.dumps(row["messages"], ensure_ascii=False, sort_keys=False)
                if sig in seen:
                    dupes += 1
                    continue
                seen.add(sig)
                rows.append(row)
    return rows, dupes


def assign_splits(rows, seed=42):
    """Assign each session to train/val/test (90/5/5) with a seeded shuffle."""
    sessions = sorted({(r["metadata"]["source"], r["metadata"]["session"]) for r in rows})
    rng = random.Random(seed)
    rng.shuffle(sessions)
    n = len(sessions)
    n_test = max(1, round(n * 0.05)) if n >= 3 else 0
    n_val = max(1, round(n * 0.05)) if n >= 3 else 0
    test = set(sessions[:n_test])
    val = set(sessions[n_test:n_test + n_val])
    splits = {}
    for s in sessions:
        if s in test:
            splits[s] = "test"
        elif s in val:
            splits[s] = "val"
        else:
            splits[s] = "train"
    return splits


def load_report(path):
    """Load an extractor JSON report if it exists."""
    p = pathlib.Path(path)
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--inputs",
        nargs="+",
        default=["data/manifest/kilo.jsonl", "data/manifest/termide.jsonl"],
    )
    ap.add_argument("--out", default="data/manifest/all.jsonl")
    ap.add_argument("--report", default="reports/stats.md")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows, dupes = load_rows(args.inputs)
    splits = assign_splits(rows, args.seed)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            key = (row["metadata"]["source"], row["metadata"]["session"])
            row["split"] = splits[key]
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_source = Counter()
    by_split = Counter()
    chars_by_source = Counter()
    chars_by_split = Counter()
    sessions_by_split = defaultdict(set)
    sessions_by_source = defaultdict(set)
    for row in rows:
        src = row["metadata"]["source"]
        sp = row["split"]
        nchars = sum(len(m["content"]) for m in row["messages"])
        by_source[src] += 1
        by_split[sp] += 1
        chars_by_source[src] += nchars
        chars_by_split[sp] += nchars
        sessions_by_split[sp].add((src, row["metadata"]["session"]))
        sessions_by_source[src].add(row["metadata"]["session"])

    overlap_val = sessions_by_split["val"] & sessions_by_split["train"]
    overlap_test = sessions_by_split["test"] & sessions_by_split["train"]
    overlap_vt = sessions_by_split["val"] & sessions_by_split["test"]

    kilo_rep = load_report("reports/extract_kilo.json")
    termide_rep = load_report("reports/extract_termide.json")
    redaction_hits = kilo_rep.get("redaction_hits", 0) + termide_rep.get("redaction_hits", 0)

    total_chars = sum(chars_by_source.values())
    lines = [
        "# sm-llm manifest stats",
        "",
        f"- rows: {len(rows)}",
        f"- duplicate rows dropped: {dupes}",
        f"- total chars: {total_chars}",
        f"- estimated tokens (chars/4): {total_chars // 4}",
        f"- redaction hits: {redaction_hits} "
        f"(kilo {kilo_rep.get('redaction_hits', 0)}, termide {termide_rep.get('redaction_hits', 0)})",
        "",
        "## By source",
        "",
        "| source | sessions | rows | chars | est. tokens |",
        "|---|---:|---:|---:|---:|",
    ]
    for src in sorted(by_source):
        lines.append(
            f"| {src} | {len(sessions_by_source[src])} | {by_source[src]} | "
            f"{chars_by_source[src]} | {chars_by_source[src] // 4} |"
        )
    lines += [
        "",
        "## By split",
        "",
        "| split | sessions | rows | chars | est. tokens |",
        "|---|---:|---:|---:|---:|",
    ]
    for sp in ("train", "val", "test"):
        lines.append(
            f"| {sp} | {len(sessions_by_split[sp])} | {by_split[sp]} | "
            f"{chars_by_split[sp]} | {chars_by_split[sp] // 4} |"
        )
    lines += [
        "",
        "## Split integrity",
        "",
        f"- val/train session overlap: {len(overlap_val)}",
        f"- test/train session overlap: {len(overlap_test)}",
        f"- val/test session overlap: {len(overlap_vt)}",
        "",
        "## Extractor counters",
        "",
        "### kilo",
        "```",
        json.dumps(kilo_rep, indent=2, sort_keys=True),
        "```",
        "",
        "### termide",
        "```",
        json.dumps(termide_rep, indent=2, sort_keys=True),
        "```",
        "",
    ]
    report_path = pathlib.Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))
    print("\n".join(lines[:30]))
    print(f"wrote {len(rows)} rows -> {out_path}; stats -> {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
