#!/usr/bin/env python3
"""Check data v2 against the rules of the plan. Exit code 1 on a failure.

Rules:
    [1] No cut arguments and no placeholder descriptions.
    [2] At least 25% of the rows with tools have no call.
    [3] No tool and no request of the evaluation (near-copies included).
    [4] Each call uses a tool of the list and agrees with its schema.
    [5] Each tool row has 3 to 20 tools with different names.
    [6] The message order is correct and the last message is an answer or a
        call.
    [7] No secrets, no private paths and no text of the chat template.
    [8] No double rows, and no request in both the train and the val file.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict

from common import redact
from data_v2_lib import (
    CUT_RE,
    PLACEHOLDER_RE,
    ROOT,
    SHARES,
    calls_of,
    eval_index,
    loops,
    read_jsonl,
    schema_problem,
    user_texts,
    words,
)
from eval_v2_catalog import EVAL_MCP_NAMES

PRIVATE_RE = re.compile(r"/home/xptm|rmoreno\w*@|\bxptm\b", re.I)
TEMPLATE_RE = re.compile(r"<\|im_|<\|start_of|</?tool_call>|<think>")
MIN_NO_CALL = 0.25


def order_problem(messages):
    """Return a problem of the message order, or ``None``.

    Each call needs one result, with the same tool name and order.
    """
    if not messages or messages[0]["role"] != "user":
        return "the first message is not from the user"
    if messages[-1]["role"] != "assistant":
        return "the last message is not from the assistant"
    waiting = []
    for before, message in zip([None, *messages], messages):
        role = message["role"]
        if role == "tool":
            if not waiting or waiting.pop(0) != message.get("name"):
                return "a tool result has no call"
            continue
        if waiting:
            return "a call has no result"
        if before and before["role"] == role:
            return "two messages of the same role"
        if role == "assistant":
            calls = message.get("tool_calls") or []
            waiting = [c["function"]["name"] for c in calls]
            if not calls and not message["content"].strip():
                return "empty answer"
    return None


def row_problems(row, index):
    """Yield the name of each rule that *row* breaks."""
    messages, tools = row["messages"], row["tools"]
    names = [t["function"]["name"] for t in tools]
    text = " ".join(m["content"] for m in messages)
    calls = calls_of(row)
    if CUT_RE.search(json.dumps([a for _, a in calls],
                                ensure_ascii=False)):
        yield "cut arguments"
    if CUT_RE.search(text):
        yield "cut text"
    for tool in tools:
        description = tool["function"].get("description") or ""
        if len(description) < 12 or PLACEHOLDER_RE.search(description):
            yield "placeholder description"
    if set(names) & set(EVAL_MCP_NAMES):
        yield "evaluation tool"
    if any(index.find(t) for t in user_texts(row)):
        yield "evaluation request"
    if any(schema_problem(n, a, tools) for n, a in calls):
        yield "bad call"
    if tools and not 3 <= len(tools) <= 20:
        yield "number of tools"
    if len(set(names)) != len(names):
        yield "double tool name"
    if any(not re.fullmatch(r"[\w-]{1,100}", n) for n in names):
        yield "bad tool name"
    if order_problem(messages):
        yield f"order: {order_problem(messages)}"
    if redact(text + json.dumps([a for _, a in calls]))[1]:
        yield "secret"
    if PRIVATE_RE.search(json.dumps(row, ensure_ascii=False)):
        yield "private data"
    if TEMPLATE_RE.search(text):
        yield "chat template text"
    if any(loops(m["content"]) for m in messages
           if m["role"] == "assistant"):
        yield "repeated text"


def main():
    """Check both files, print a report and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data" / "v2"))
    parser.add_argument("--report",
                        default=str(ROOT / "reports" / "data_v2.md"))
    args = parser.parse_args()
    index = eval_index()
    failures, examples = Counter(), defaultdict(list)
    kinds, sources, seen, requests = Counter(), Counter(), Counter(), {}
    with_tools = no_call = total = 0
    tool_names, sizes = Counter(), Counter()
    for split in ("train", "val"):
        rows = read_jsonl(f"{args.data}/{split}.jsonl")
        if not rows:
            failures[f"no rows in {split}"] += 1
        for row in rows:
            total += 1
            meta = row["metadata"]
            kinds[meta["kind"]] += 1
            sources[meta["source"]] += 1
            for name in set(row_problems(row, index)):
                failures[name] += 1
                examples[name].append(meta.get("id"))
            if row["tools"]:
                with_tools += 1
                no_call += not calls_of(row)
                sizes[len(row["tools"])] += 1
                tool_names.update({t["function"]["name"]
                                   for t in row["tools"]})
            key = json.dumps([row["messages"], sorted(
                t["function"]["name"] for t in row["tools"])],
                sort_keys=True)
            seen[key] += 1
            request = " ".join(words(user_texts(row)[0]))
            if requests.setdefault(request, split) != split:
                failures["request in train and val"] += 1
    failures["double row"] += sum(n - 1 for n in seen.values())
    share = no_call / max(1, with_tools)
    if share < MIN_NO_CALL:
        failures["too few tool rows without a call"] += 1
    failures = +failures

    lines = ["# Data v2 report", "",
             f"Rows: {total}. Tool rows: {with_tools}. Tool rows without a "
             f"call: {100 * share:.1f}% (minimum {100 * MIN_NO_CALL:.0f}%).",
             f"Different tools: {len(tool_names)}. Tools in a row: "
             f"{min(sizes, default=0)} to {max(sizes, default=0)}.", "",
             "| Kind | Rows | Share | Plan |", "|---|---:|---:|---:|"]
    lines += [f"| {k} | {kinds[k]} | {100 * kinds[k] / max(1, total):.1f}% |"
              f" {100 * s:.0f}% |" for k, s in SHARES.items()]
    lines += ["", "| Source | Rows |", "|---|---:|"]
    lines += [f"| {k} | {n} |" for k, n in sources.most_common()]
    lines += ["", "## Result", ""]
    lines += [f"- FAIL {name}: {count} {examples[name][:3]}"
              for name, count in failures.most_common()] or [
                  "- PASS: all rules are correct."]
    text = "\n".join(lines) + "\n"
    print(text)
    with open(args.report, "w", encoding="utf-8") as handle:
        handle.write(text)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
