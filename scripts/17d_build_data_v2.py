#!/usr/bin/env python3
"""Mix all data v2 rows and write ``data/v2/train.jsonl`` and ``val.jsonl``.

Inputs: ``data/v2/work/`` (public, sandbox and teacher rows) and the
behavior rows of ``data/curated/``. The shares are in ``data_v2_lib.SHARES``.
Run ``17_validate_data_v2.py`` after this script.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from collections import Counter, defaultdict

from common import redact
from data_v2_catalog import apply_aliases, pick_tools
from data_v2_lib import (
    CUT_RE,
    ROOT,
    SHARES,
    WORK,
    NearIndex,
    calls_of,
    eval_index,
    make_row,
    read_jsonl,
    schema_problem,
    user_texts,
    words,
    write_jsonl,
)

OUT = ROOT / "data" / "v2"
CURATED = ROOT / "data" / "curated" / "scratchy_train.jsonl"
ALIAS_SHARE = 0.2
THANKS_SHARE = 0.08
MAX_SAME = 3
TEMP_RE = re.compile(r"/[\w./-]*/scratchy_data_\w+/?")
LEAK_RE = re.compile(r"<think>|</?tool_call>|<\|im_|\bQwen\b|Alibaba|"
                     r"/home/xptm|rmoreno", re.I)
THANKS = [("Thanks!", "You're welcome!"),
          ("Great, thank you.", "Glad I could help."),
          ("Perfect, that is all.", "Good. I'm here if you need more."),
          ("ok thx", "You're welcome!"),
          ("Nice, exactly what I needed.", "Happy to help!"),
          ("Cool, thank you so much", "Any time!"),
          ("Good to know.", "Let me know if you want to check more.")]
SOURCES = """# Sources of data v2

| Source | Rows | License |
|---|---:|---|
{rows}

- ToolACE: https://huggingface.co/datasets/Team-ACE/ToolACE
- When2Call (`train_sft` only), NVIDIA, CC-BY 4.0, changed (tools added,
  rows selected): https://huggingface.co/datasets/nvidia/When2Call
- Everyday Conversations, Hugging Face:
  https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k
- `teacher` and `sandbox` rows: made with qwen3:14b and
  Qwen3-4B-Instruct-2507 (both Apache 2.0) on this computer.
- `curated` and `arithmetic` rows: made in this repository.
"""


def curated_rows(rng):
    """Return the hand-written behavior rows, some of them with tools.

    The `tool_use` rows are not used: their tool results are not realistic.
    """
    rows = []
    for item in read_jsonl(CURATED):
        if item["metadata"]["category"] == "tool_use":
            continue
        messages = [m for m in item["messages"] if m["role"] != "system"]
        messages = [{"role": m["role"], "content": m["content"]}
                    for m in messages]
        kind = rng.choice(["chat", "chat", "direct"])
        tools = pick_tools(rng) if kind == "direct" else []
        rows.append(make_row(kind, "curated", messages, tools,
                             type=item["metadata"]["category"]))
    return rows


def arithmetic_rows(rng, count):
    """Return small calculations with the exact result."""
    rows = []
    for index in range(count):
        a, b = rng.randint(3, 99), rng.randint(3, 99)
        kind = rng.choice(["+", "-", "*", "/", "%"])
        if kind == "-":
            a, b = max(a, b) + 20, min(a, b)
        if kind == "*":
            b = rng.randint(3, 12)
        if kind == "/":
            b = rng.randint(3, 12)
            a = b * rng.randint(3, 30)
        if kind == "%":
            a, b = rng.choice([5, 10, 20, 25, 50, 75]), \
                rng.randrange(20, 900, 20)
        value = {"+": a + b, "-": a - b, "*": a * b, "/": a // max(b, 1),
                 "%": a * b / 100}[kind]
        value = int(value) if value == int(value) else value
        word = {"+": "plus", "-": "minus", "*": "times",
                "/": "divided by"}.get(kind)
        if kind == "%":
            request = rng.choice([f"What is {a}% of {b}?",
                                  f"{a} percent of {b}?",
                                  f"Calculate {a}% of {b}."])
            reply = rng.choice([f"{a}% of {b} is {value}.", f"{value}"])
        else:
            request = rng.choice([
                f"What is {a} {kind} {b}?", f"{a} {word} {b}?",
                f"Calculate {a} {kind} {b}.", f"how much is {a} {word} {b}",
                f"Can you work out {a} {word} {b} for me?"])
            reply = rng.choice([f"{a} {kind} {b} = {value}.",
                                f"{a} {word} {b} is {value}.", f"{value}"])
        with_tools = index % 3 != 0
        rows.append(make_row(
            "direct" if with_tools else "chat", "arithmetic",
            [{"role": "user", "content": request},
             {"role": "assistant", "content": reply}],
            pick_tools(rng) if with_tools else [], type="arithmetic"))
    return rows


def load_rows(rng, stats):
    """Return all candidate rows. The best sources come first.

    [1] An error row or a multi-step row starts with the same call as its
        call row. Then the short call row is not used.
    [2] Public chat rows get a tool list in two of three cases.
    [3] Some error texts contain the temporary folder of the sandbox.
    """
    rows = curated_rows(rng) + arithmetic_rows(rng, 330)
    outside = read_jsonl(WORK / "t_outside.jsonl")
    # See note [3] in the docstring
    rows += [json.loads(TEMP_RE.sub("", json.dumps(r, ensure_ascii=False)))
             for r in outside if r["metadata"]["source"] == "sandbox"]
    teacher = read_jsonl(WORK / "t_rows.jsonl")
    # See note [1] in the docstring
    longer = {json.dumps(r["messages"][:2], sort_keys=True)
              for r in teacher if r["metadata"]["kind"] in ("tool_error",
                                                            "multi_step")}
    for row in teacher:
        if row["metadata"]["kind"] == "call" and json.dumps(
                row["messages"], sort_keys=True) in longer:
            stats["call row is a part of a longer row"] += 1
            continue
        # See note [2] in the docstring
        if row["metadata"]["source"] == "everyday":
            if rng.random() < 0.67:
                row["tools"] = pick_tools(rng)
            else:
                row["metadata"]["kind"] = "chat"
        rows.append(row)
    rows += [r for r in outside if r["metadata"]["source"] != "sandbox"]
    rows += read_jsonl(WORK / "public_call.jsonl")
    return rows


def problem(row, index):
    """Return the reason to reject *row*, or ``None``."""
    text = json.dumps(row["messages"], ensure_ascii=False)
    if CUT_RE.search(text):
        return "cut text"
    if LEAK_RE.search(" ".join(m["content"] for m in row["messages"]
                               if m["role"] == "assistant")) \
            and row["metadata"]["source"] != "curated":
        return "leaked text"
    if redact(text)[1]:
        return "secret"
    last, before = row["messages"][-1]["content"], json.dumps(
        row["messages"][:-1], ensure_ascii=False)
    if "tool_calls" in before and any(
            sign in last and sign not in before for sign in "$€£"):
        return "invented currency"
    if any(schema_problem(n, a, row["tools"]) for n, a in calls_of(row)):
        return "bad call"
    if any(index.find(t) for t in user_texts(row)):
        return "near-copy of an evaluation case"
    return None


def select(rows, total, rng, stats):
    """Return the rows of the final mix.

    [1] Rows that say almost the same as an earlier row of the same kind are
        not used. Rows of different kinds can have the same request, because
        a different tool list needs a different answer.
    [2] A kind with too few rows gets all of them. The others do not grow, so
        that the shares stay near the plan.
    [3] Sandbox rows with the same request have different files and a
        different answer. Thus, the same request can occur up to three times.
    """
    index = eval_index()
    seen = defaultdict(lambda: NearIndex(0.8))
    same = Counter()
    kinds = defaultdict(list)
    for row in rows:
        kind = row["metadata"]["kind"]
        reason = problem(row, index)
        first = user_texts(row)[0]
        # See note [1] in the docstring
        if row["metadata"]["source"] == "sandbox":
            # See note [3] in the docstring
            same[" ".join(words(first))] += 1
            if same[" ".join(words(first))] > MAX_SAME:
                reason = "request occurs too often"
        elif reason is None and seen[kind].find(first):
            reason = "near-copy of a different row"
        if reason:
            stats[f"{row['metadata']['source']}: {reason}"] += 1
            continue
        seen[kind].add(first)
        kinds[kind].append(row)
    out = []
    for kind, share in SHARES.items():
        # See note [2] in the docstring
        want = round(total * share)
        have = kinds[kind]
        print(f"  {kind:15s} {len(have):5d} usable, {want:5d} wanted")
        out += have[:want]
    rng.shuffle(out)
    return out


def add_variants(rng, rows):
    """Rename the built-in tools and add thanks in a part of the rows."""
    for row in rows:
        if row["metadata"]["kind"] == "multi_step" \
                and rng.random() < THANKS_SHARE:
            user, reply = rng.choice(THANKS)
            row["messages"] += [{"role": "user", "content": user},
                                {"role": "assistant", "content": reply}]
        if row["tools"] and rng.random() < ALIAS_SHARE:
            original = copy.deepcopy(row)
            apply_aliases(rng, row)
            names = [t["function"]["name"] for t in row["tools"]]
            if len(set(names)) != len(names):
                row.clear()
                row.update(original)


def split_rows(rng, rows, val_size):
    """Return the train rows and the val rows.

    Rows with the same first request always go to the same split.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[" ".join(words(user_texts(row)[0]))].append(row)
    keys = sorted(groups)
    rng.shuffle(keys)
    train, val = [], []
    for key in keys:
        (val if len(val) < val_size else train).extend(groups[key])
    rng.shuffle(train)
    return train, val


def main():
    """Build the files and print the counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total", type=int, default=16000)
    parser.add_argument("--val", type=int, default=400)
    args = parser.parse_args()
    rng = random.Random(17)
    stats = Counter()
    rows = select(load_rows(rng, stats), args.total, rng, stats)
    add_variants(rng, rows)
    for number, row in enumerate(rows):
        row["metadata"]["id"] = f"v2:{row['metadata']['source']}:{number:05d}"
    train, val = split_rows(rng, rows, args.val)
    write_jsonl(OUT / "train.jsonl", train)
    write_jsonl(OUT / "val.jsonl", val)
    counts = Counter(r["metadata"]["source"] for r in rows)
    licenses = {"toolace": "Apache 2.0", "when2call": "CC-BY 4.0",
                "everyday": "Apache 2.0"}
    (OUT / "SOURCES.md").write_text(SOURCES.format(rows="\n".join(
        f"| {name} | {count} | {licenses.get(name, 'own data')} |"
        for name, count in counts.most_common())), encoding="utf-8")
    for reason, count in sorted(stats.items()):
        print(f"  not used, {reason}: {count}")
    print(f"train {len(train)}, val {len(val)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
