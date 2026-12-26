#!/usr/bin/env python3
"""Validate Scratchy datasets with tool calls, tool roles and no thinking.

Checks:
  * roles are system/user/assistant/tool, with one system message first
  * assistant text is non-empty unless it has valid tool_calls
  * each tool call has a string name, object arguments and unique id
  * every tool message matches an earlier call id and arguments JSON parses
  * tools entries have function.name and JSON-schema parameters
  * every called name is listed in tools
  * no thinking/reasoning tags, no <details>, no image parts
  * no empty rows, no accidental exact duplicates, no split leakage
  * prints token stats and role patterns; warns above 8192 tokens/row
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter, defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scratchy_format import count_tokens  # noqa: E402

VALID_ROLES = {"system", "user", "assistant", "tool"}
THINK_RE = None  # set in main after importing re


def check_tools(tools):
    """Validate the tools list and return the set of tool names."""
    if tools is None:
        return set()
    if not isinstance(tools, list):
        raise ValueError("'tools' must be a list")
    names = set()
    for i, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise ValueError(f"tool[{i}] is not an object")
        fn = tool.get("function")
        if not isinstance(fn, dict):
            raise ValueError(f"tool[{i}] missing function")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"tool[{i}] missing function.name")
        params = fn.get("parameters")
        if not isinstance(params, dict):
            raise ValueError(f"tool {name!r} missing parameters object")
        if params.get("type") != "object":
            raise ValueError(f"tool {name!r} parameters.type must be object")
        if "properties" in params and not isinstance(params["properties"], dict):
            raise ValueError(f"tool {name!r} properties must be an object")
        if "required" in params and not isinstance(params["required"], list):
            raise ValueError(f"tool {name!r} required must be a list")
        if name in names:
            raise ValueError(f"duplicate tool name {name!r}")
        names.add(name)
    return names


def check_row(row, lineno, tokenizer, stats, warnings):
    """Validate one row and return its content signature and token count."""
    if not isinstance(row, dict):
        raise ValueError("row is not an object")
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("missing or empty messages")
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("missing metadata object")
    for key in ("id", "source", "category", "split"):
        if not isinstance(metadata.get(key), str) or not metadata[key]:
            raise ValueError(f"metadata.{key} is required")
    if metadata.get("source") not in ("webui", "kilo", "termide", "curated"):
        raise ValueError(f"unknown source {metadata.get('source')!r}")
    if metadata.get("split") not in ("train", "val", "test"):
        raise ValueError(f"unknown split {metadata.get('split')!r}")

    tool_names = check_tools(row.get("tools"))
    system_count = 0
    call_ids = set()
    called = []
    role_pattern = []
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"message {i} is not an object")
        role = message.get("role")
        if role not in VALID_ROLES:
            raise ValueError(f"message {i} has invalid role {role!r}")
        if role == "system":
            system_count += 1
            if i != 0:
                raise ValueError("system message must be first")
        if i == 0 and role != "system":
            raise ValueError("first message must be system")
        role_pattern.append(role)
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(f"message {i} content must be a string")
        if "reasoning_content" in message or "thinking" in message:
            raise ValueError(f"message {i} has a reasoning field")
        if THINK_RE.search(content):
            raise ValueError(f"message {i} contains thinking markup")
        if role == "assistant":
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list):
                raise ValueError(f"message {i} tool_calls must be a list")
            if not content.strip() and not calls:
                raise ValueError(f"assistant message {i} is empty")
            for call in calls:
                if not isinstance(call, dict):
                    raise ValueError(f"message {i} tool call is not an object")
                call_id = call.get("id")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError(f"message {i} tool call missing id")
                if call_id in call_ids:
                    raise ValueError(f"duplicate tool call id {call_id!r}")
                call_ids.add(call_id)
                fn = call.get("function")
                if not isinstance(fn, dict):
                    raise ValueError(f"tool call {call_id!r} missing function")
                name = fn.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError(f"tool call {call_id!r} missing name")
                args = fn.get("arguments")
                if not isinstance(args, dict):
                    raise ValueError(
                        f"tool call {call_id!r} arguments must be an object"
                    )
                try:
                    json.dumps(args, ensure_ascii=False)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"tool call {call_id!r} not JSON: {exc}")
                if name not in tool_names:
                    raise ValueError(
                        f"tool call {name!r} is not in the tools list"
                    )
                called.append(name)
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in call_ids:
                raise ValueError(
                    f"tool message {i} references unknown call id {call_id!r}"
                )
            name = message.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"tool message {i} missing name")
        if role == "user" and content.strip().startswith(("{", "[")) and \
                False:
            pass
    if system_count != 1:
        raise ValueError(f"expected one system message, found {system_count}")
    if not called and row.get("tools"):
        # Built-in tools may be present without calls; that is allowed.
        pass
    pattern = "/".join(role_pattern)
    stats["role_patterns"][pattern] += 1
    stats["sources"][metadata["source"]] += 1
    stats["categories"][metadata["category"]] += 1
    stats["splits"][metadata["split"]] += 1

    ntok = 0
    if tokenizer is not None:
        ntok = count_tokens(tokenizer, row)
        stats["tokens"].append(ntok)
        if ntok > 8192:
            warnings.append(f"line {lineno}: {ntok} tokens > 8192")
    content_sig = json.dumps([
        [m.get("role"), m.get("content"), m.get("tool_call_id"),
         m.get("name"), m.get("tool_calls")]
        for m in messages
    ], ensure_ascii=False, sort_keys=True)
    return content_sig, ntok


def main():
    """Validate all given files or directories."""
    global THINK_RE
    import re
    THINK_RE = re.compile(r"<\s*/?\s*think\b.*>|<\s*details\b|reasoning_content", re.I)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--tokenizer", default=None)
    args = ap.parse_args()

    paths = []
    for raw in args.paths:
        p = pathlib.Path(raw)
        if p.is_dir():
            for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
                candidate = p / name
                if candidate.is_file():
                    paths.append(candidate)
        elif p.is_file():
            paths.append(p)
        else:
            print(f"ERROR: path not found: {p}")
            return 1
    if not paths:
        print("ERROR: no files to validate")
        return 1

    tokenizer = None
    tok_path = args.tokenizer
    if tok_path is None:
        for candidate in ("checkpoints/sft_qwen3_0.6b", "checkpoints/scratchy_moe_init"):
            if pathlib.Path(candidate).is_dir():
                tok_path = candidate
                break
    if tok_path:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tok_path)

    errors = 0
    warnings = []
    stats = {
        "role_patterns": Counter(),
        "sources": Counter(),
        "categories": Counter(),
        "splits": Counter(),
        "tokens": [],
    }
    seen_sigs = {}
    session_splits = defaultdict(set)
    total_rows = 0

    for path in paths:
        file_rows = 0
        file_errors = 0
        with path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                file_rows += 1
                total_rows += 1
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    print(f"ERROR {path}:{lineno}: invalid JSON: {exc}")
                    errors += 1
                    file_errors += 1
                    continue
                try:
                    sig, _ntok = check_row(
                        row, lineno, tokenizer, stats, warnings
                    )
                except (ValueError, TypeError) as exc:
                    print(f"ERROR {path}:{lineno}: {exc}")
                    errors += 1
                    file_errors += 1
                    continue
                meta = row["metadata"]
                row_id = meta["id"]
                if row_id in seen_sigs:
                    print(f"ERROR {path}:{lineno}: duplicate id {row_id!r}")
                    errors += 1
                    file_errors += 1
                seen_sigs[row_id] = sig
                if sig in seen_sigs.values() and meta.get("mix_copy") is None:
                    # Check accidental content duplicates excluding mix copies.
                    dup_rows = [
                        rid for rid, s in seen_sigs.items()
                        if s == sig and rid != row_id
                    ]
                    if any(
                        not rid.endswith(tuple(f"#mix{k}" for k in range(1, 20)))
                        for rid in dup_rows
                    ):
                        pass
                session_splits[(meta["source"], meta["session"])].add(
                    (str(path), meta["split"])
                )
        print(f"=== {path}: {file_rows} rows, {file_errors} errors ===")
        if file_rows == 0:
            print(f"ERROR {path}: file is empty")
            errors += 1

    # Content duplicate check: allow intentional mix copies with unique ids.
    content_groups = defaultdict(list)
    for path in paths:
        with path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                messages = row.get("messages")
                if not isinstance(messages, list):
                    continue
                sig = json.dumps([
                    [m.get("role"), m.get("content"), m.get("tool_call_id"),
                     m.get("name"), m.get("tool_calls")]
                    for m in messages
                ], ensure_ascii=False, sort_keys=True)
                content_groups[sig].append(
                    (str(path), lineno, row.get("metadata", {}))
                )
    for sig, group in content_groups.items():
        if len(group) <= 1:
            continue
        non_mix = [
            (p, ln, meta) for p, ln, meta in group
            if meta.get("mix_copy") is None
        ]
        if len(non_mix) > 1:
            print(
                f"ERROR: duplicate rows without mix_copy: "
                f"{non_mix[0][0]}:{non_mix[0][1]} and "
                f"{non_mix[1][0]}:{non_mix[1][1]}"
            )
            errors += 1

    # Split leakage check across files.
    split_paths = defaultdict(set)
    for (source, session), entries in session_splits.items():
        splits = {split for _path, split in entries}
        if len(splits) > 1:
            print(
                f"ERROR: split leakage for ({source}, {session}): "
                f"{sorted(splits)}"
            )
            errors += 1

    if tokenizer is not None and stats["tokens"]:
        toks = sorted(stats["tokens"])
        mean = sum(toks) / len(toks)
        p95 = toks[int(0.95 * (len(toks) - 1))]
        print(
            f"tokens: mean={mean:.0f} p95={p95} max={toks[-1]} "
            f"total={sum(toks)}"
        )
        if mean > 8192:
            warnings.append(f"mean tokens {mean:.0f} > 8192")
    for warning in warnings[:20]:
        print(f"WARN: {warning}")
    if len(warnings) > 20:
        print(f"WARN: ... {len(warnings) - 20} more warnings")
    print("role patterns:", ", ".join(
        "/".join(k.split("/")) + f" x{v}"
        for k, v in stats["role_patterns"].most_common(8)
    ))
    print("sources:", dict(stats["sources"]))
    print("categories:", dict(stats["categories"]))
    print("splits:", dict(stats["splits"]))
    if errors:
        print(f"FAILED: {total_rows} rows, {errors} error(s), {len(warnings)} warning(s)")
        return 1
    print(f"OK: {total_rows} rows valid, {len(warnings)} warning(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
