#!/usr/bin/env python3
"""Build the Scratchy train/val/test datasets from the three local sources.

Sources: cleaned webui manifest, Kilo sessions, Termide sessions and curated
behavior rows. Kilo/Termide pseudo-text tool turns are parsed into structured
``tool_calls`` and ``role: tool`` messages, mapped to the Scratchy tool
catalog, split by session, mixed with per-source train weights, and written
with a stats report.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import pathlib
import random
import re
import sqlite3
import sys
from collections import Counter, defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import cap_text  # noqa: E402
from scratchy_format import count_tokens  # noqa: E402
from scratchy_tools import (  # noqa: E402
    SYSTEM_PROMPT,
    build_mcp_catalog,
    map_tool_call,
    tools_for_row,
)

HERE = pathlib.Path(__file__).resolve().parent
TOOL_CALL_RE = re.compile(r"^\s*\[tool_call\s+([^\]]+?)\]\s*(.*)$", re.S)
TOOL_RESULT_RE = re.compile(r"^\s*\[tool_result\s+([^\]]+?)\]\s*(.*)$", re.S)
IDENTITY_RE = re.compile(
    r"qwen|alibaba|tongyi|通义|chatgpt|claude|gemini|llama|mistral",
    re.I,
)
THINK_RE = re.compile(
    r"<\s*/?\s*think\b|<\s*details\b|reasoning_content", re.I
)
GREETING_RE = re.compile(
    r"^(hi|hello|hey|hiya|howdy|yo|good\s+(morning|afternoon|evening|day))"
    r"[\s!.,?]*$",
    re.I,
)
CODE_REQUEST_RE = re.compile(
    r"\b(write|create|implement|make|fix|debug)\b.*\b(function|code|class|"
    r"script|program|query|regex|bug|error|traceback|exception)\b",
    re.I,
)
DEBUG_RE = re.compile(
    r"\b(error|traceback|exception|bug|crash|stack trace|debug|fails?)\b",
    re.I,
)
GUIDANCE_RE = re.compile(
    r"\b(how\s+do\s+i\s+start|where\s+do\s+i\s+start|what\s+should\s+i\s+learn|"
    r"guide\s+me|roadmap|learning\s+path|steps\s+to|get\s+started\s+with)\b",
    re.I,
)
QUESTION_RE = re.compile(
    r"^\s*(what|how|why|when|where|who|which|can|is|are|does|do|did|should|"
    r"could|would)\b|\?\s*$",
    re.I,
)
CHUNK_BUDGET = 12000
LONG_START = 6000
DETAILS_BLOCK_RE = re.compile(r"<details\b[^>]*>.*?</details>", re.S | re.I)
DETAILS_TAG_RE = re.compile(r"<\s*/?\s*details\b", re.I)
THINK_BLOCK_RE = re.compile(
    r"<\s*think\b[^>]*>.*?<\s*/\s*think\s*>", re.S | re.I
)
THINK_TAG_RE = re.compile(r"<\s*/?\s*think\b", re.I)
REASONING_FIELD_RE = re.compile(r"reasoning_content", re.I)
VISION_CLAIM_RE = re.compile(
    r"\b(i can see (?:the |this |a )?(?:image|picture|photo|screenshot)"
    r"|i see (?:the |this |a )?(?:image|picture|photo|screenshot)"
    r"|(?:the|this) (?:image|picture|photo|screenshot) "
    r"(?:shows|depicts|displays|contains)"
    r"|in (?:the|this) (?:image|picture|photo|screenshot)"
    r"|based on (?:the|this) (?:image|picture|photo|screenshot)"
    r"|looking at (?:the|this) (?:image|picture|photo|screenshot)"
    r"|from (?:the|this) (?:image|picture|photo|screenshot))\b",
    re.I,
)


def load_module(filename, name):
    """Import a numbered script from this directory as a module."""
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_split_map(path):
    """Return {(source, session): split} from the existing manifest."""
    mapping = {}
    p = pathlib.Path(path)
    if not p.is_file():
        return mapping
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row.get("metadata") or {}
            mapping[(meta.get("source"), meta.get("session"))] = row.get("split")
    return mapping


def message_len(message):
    """Return a character cost for one message including tool-call args."""
    total = len(message.get("content") or "")
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        total += len(fn.get("name") or "")
        total += len(json.dumps(fn.get("arguments") or {}, ensure_ascii=False))
    return total


def conversation_len(messages):
    """Return the total character cost of a conversation."""
    return sum(message_len(m) for m in messages)


def filter_conflicts(messages, stats):
    """Drop assistant turns with thinking tags or model identity claims."""
    bad_ids = set()
    kept = []
    for message in messages:
        if message["role"] == "assistant":
            text = message.get("content") or ""
            if THINK_RE.search(text):
                stats["thinking_assistant_turns_dropped"] += 1
                for call in message.get("tool_calls") or []:
                    bad_ids.add(call["id"])
                continue
            if IDENTITY_RE.search(text):
                stats["identity_conflict_assistant_turns_dropped"] += 1
                for call in message.get("tool_calls") or []:
                    bad_ids.add(call["id"])
                continue
            if VISION_CLAIM_RE.search(text):
                stats["vision_conflict_assistant_turns_dropped"] += 1
                for call in message.get("tool_calls") or []:
                    bad_ids.add(call["id"])
                continue
        kept.append(message)
    out = []
    for message in kept:
        if message["role"] == "tool" and message.get("tool_call_id") in bad_ids:
            stats["tool_messages_dropped_with_conflict"] += 1
            continue
        out.append(message)
    return out


def normalize_messages(messages):
    """Merge adjacent turns, trim to user..assistant, drop empty turns."""
    out = []
    for message in messages:
        role = message["role"]
        content = message.get("content") or ""
        if role in ("user", "assistant"):
            has_calls = bool(message.get("tool_calls"))
            if not content.strip() and not has_calls:
                continue
            if out and out[-1]["role"] == role and \
                    not out[-1].get("tool_calls") and not has_calls:
                out[-1]["content"] = (
                    out[-1]["content"].rstrip() + "\n\n" + content.lstrip()
                ).strip()
                continue
        out.append(dict(message))
    while out and out[0]["role"] != "user":
        out.pop(0)
    while out and out[-1]["role"] != "assistant":
        out.pop()
    # Merge any adjacent user/assistant text turns left after filtering.
    merged = []
    for message in out:
        role = message["role"]
        if merged and role == merged[-1]["role"] == "assistant" \
                and not message.get("tool_calls") \
                and not merged[-1].get("tool_calls"):
            merged[-1]["content"] = (
                merged[-1]["content"].rstrip() + "\n\n" +
                (message.get("content") or "").lstrip()
            ).strip()
        elif merged and role == merged[-1]["role"] == "user":
            merged[-1]["content"] = (
                merged[-1]["content"].rstrip() + "\n\n" +
                message["content"].lstrip()
            ).strip()
        else:
            merged.append(message)
    return merged


def group_by_user(messages):
    """Split a conversation into user-anchored groups."""
    groups = []
    current = []
    for message in messages:
        if message["role"] == "user" and current:
            groups.append(current)
            current = [message]
        else:
            if not current and message["role"] != "user":
                continue
            current.append(message)
    if current:
        groups.append(current)
    return groups


def fit_group(group, budget, stats):
    """Truncate long text messages in one group until it fits *budget*."""
    total = conversation_len(group)
    while total > budget:
        best_idx = -1
        best_len = 0
        for i, message in enumerate(group):
            if message["role"] not in ("user", "assistant"):
                continue
            length = len(message.get("content") or "")
            if length > best_len:
                best_len = length
                best_idx = i
        if best_idx < 0 or best_len <= 600:
            break
        message = group[best_idx]
        excess = total - budget
        limit = max(600, best_len - excess - 80)
        text = message.get("content") or ""
        cut = text.rfind("\n\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        new_text = text[:cut].rstrip() + " …[truncated]"
        if len(new_text) >= best_len:
            break
        stats["messages_truncated_for_budget"] += 1
        message["content"] = new_text
        total = conversation_len(group)
    return group


def chunk_conversation(messages, budget=CHUNK_BUDGET):
    """Pack user-anchored groups into chunks of at most *budget* chars."""
    stats = Counter()
    groups = group_by_user(messages)
    chunks = []
    current = []
    current_len = 0
    for group in groups:
        group_len = conversation_len(group)
        if not current and group_len > budget:
            group = fit_group(group, budget, stats)
            group_len = conversation_len(group)
        if current and current_len + group_len > budget:
            chunks.append(current)
            current = []
            current_len = 0
        current.extend(group)
        current_len += group_len
    if current:
        chunks.append(current)
    return chunks, stats


def sanitize_content(text, stats):
    """Strip thinking/details markup and reasoning field names from text."""
    text, n1 = DETAILS_BLOCK_RE.subn("", text)
    text, n2 = DETAILS_TAG_RE.subn("", text)
    text, n3 = THINK_BLOCK_RE.subn("", text)
    text, n4 = THINK_TAG_RE.subn("", text)
    text, n5 = REASONING_FIELD_RE.subn("reasoning field", text)
    count = n1 + n2 + n3 + n4 + n5
    if count:
        stats["thinking_markup_sanitized"] += count
    return text


def sanitize_messages(messages, stats):
    """Sanitize every message content and drop assistant turns left empty."""
    out = []
    for message in messages:
        content = sanitize_content(message.get("content") or "", stats)
        message = dict(message)
        message["content"] = content
        if message["role"] == "assistant" and not content.strip() \
                and not message.get("tool_calls"):
            continue
        if message["role"] == "user" and not content.strip():
            continue
        out.append(message)
    return out


def ensure_tool_links(messages, stats):
    """Drop tool messages whose call id did not appear in an earlier turn."""
    seen = set()
    out = []
    for message in messages:
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or []:
                if call.get("id"):
                    seen.add(call["id"])
            out.append(message)
        elif message["role"] == "tool":
            if message.get("tool_call_id") not in seen:
                stats["orphan_tool_messages_dropped"] += 1
                continue
            out.append(message)
        else:
            out.append(message)
    return out


def finalize_messages(messages, stats):
    """Apply link cleanup, markup sanitizing, normalization and renumbering."""
    messages = ensure_tool_links(messages, stats)
    messages = sanitize_messages(messages, stats)
    messages = ensure_tool_links(messages, stats)
    messages = normalize_messages(messages)
    messages = renumber_calls(messages)
    return messages


def renumber_calls(messages):
    """Renumber tool call ids in one conversation as call_1, call_2, ..."""
    mapping = {}
    counter = 0
    for message in messages:
        for call in message.get("tool_calls") or []:
            counter += 1
            old = call.get("id")
            new = f"call_{counter}"
            if old:
                mapping[old] = new
            call["id"] = new
    for message in messages:
        if message["role"] == "tool":
            new = mapping.get(message.get("tool_call_id"))
            if new:
                message["tool_call_id"] = new
    return messages


def cap_arg_strings(value, limit=1000):
    """Truncate long string values inside tool arguments with a marker."""
    if isinstance(value, str):
        return cap_text(value, limit)
    if isinstance(value, list):
        return [cap_arg_strings(item, limit) for item in value]
    if isinstance(value, dict):
        return {key: cap_arg_strings(item, limit) for key, item in value.items()}
    return value


def parse_pseudo_turns(turns, stats, observed_counter, conflict_counter):
    """Parse extractor pseudo-text turns into structured messages."""
    messages = []
    pending = []
    call_counter = 0
    for turn in turns:
        role = turn["role"]
        content = turn.get("content") or ""
        if role == "assistant":
            match = TOOL_CALL_RE.match(content)
            if match:
                observed = match.group(1).strip()
                args_text = match.group(2).strip()
                try:
                    raw_args = json.loads(args_text)
                except ValueError:
                    stats["invalid_tool_call_json"] += 1
                    pending.append({
                        "call_id": None,
                        "canonical": None,
                        "observed": observed,
                        "consumed": False,
                    })
                    continue
                raw_args = cap_arg_strings(raw_args)
                mapped = map_tool_call(observed, raw_args)
                if mapped is None:
                    stats["unmapped_tool_calls"] += 1
                    observed_counter[observed] += 1
                    pending.append({
                        "call_id": None,
                        "canonical": None,
                        "observed": observed,
                        "consumed": False,
                    })
                    continue
                canonical, canonical_args = mapped
                call_counter += 1
                call_id = f"call_{call_counter}"
                call = {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": canonical, "arguments": canonical_args},
                }
                if messages and messages[-1]["role"] == "assistant":
                    messages[-1].setdefault("tool_calls", []).append(call)
                else:
                    messages.append({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [call],
                    })
                pending.append({
                    "call_id": call_id,
                    "canonical": canonical,
                    "observed": observed,
                    "consumed": False,
                })
                continue
            if content.strip():
                if messages and messages[-1]["role"] == "assistant":
                    prev = messages[-1]
                    prev["content"] = (
                        (prev.get("content") or "").rstrip() + "\n" +
                        content.lstrip()
                    ).strip()
                else:
                    messages.append({"role": "assistant", "content": content})
        elif role == "user":
            match = TOOL_RESULT_RE.match(content)
            if match:
                inner = match.group(1).strip()
                result_text = (match.group(2) or "").lstrip()
                is_error = inner.endswith(" error")
                name = inner[:-6].strip() if is_error else inner
                entry = None
                for item in pending:
                    if item["consumed"]:
                        continue
                    if item["observed"] == name or item["canonical"] == name:
                        entry = item
                        break
                if entry is None:
                    stats["orphan_tool_results_dropped"] += 1
                    continue
                entry["consumed"] = True
                if entry["canonical"] is None:
                    stats["results_for_unmapped_calls_dropped"] += 1
                    continue
                if is_error and result_text and \
                        not result_text.lower().startswith("error"):
                    result_text = "Error: " + result_text
                messages.append({
                    "role": "tool",
                    "tool_call_id": entry["call_id"],
                    "name": entry["canonical"],
                    "content": cap_text(result_text, 1200),
                })
                continue
            if content.strip():
                if messages and messages[-1]["role"] == "user":
                    messages[-1]["content"] = (
                        messages[-1]["content"].rstrip() + "\n\n" +
                        content.lstrip()
                    ).strip()
                else:
                    messages.append({"role": "user", "content": content})
    messages = filter_conflicts(messages, conflict_counter)
    return messages


def classify(messages, source):
    """Classify a row with simple deterministic rules."""
    tool_count = sum(len(m.get("tool_calls") or []) for m in messages)
    if tool_count > 2:
        return "agent_work"
    if tool_count:
        return "tool_use"
    user_text = ""
    assistant_text = ""
    for message in messages:
        if message["role"] == "user" and not user_text:
            user_text = message.get("content") or ""
        if message["role"] == "assistant":
            assistant_text += (message.get("content") or "") + "\n"
    if GREETING_RE.match(user_text.strip()):
        return "smalltalk"
    if CODE_REQUEST_RE.search(user_text):
        return "code"
    if DEBUG_RE.search(user_text):
        return "debug"
    if "```" in assistant_text and source in ("webui", "curated"):
        return "code"
    if GUIDANCE_RE.search(user_text):
        return "guidance"
    if re.search(r"(who are you|what model|are you qwen|can you see)", user_text, re.I):
        return "identity"
    if QUESTION_RE.search(user_text):
        return "general_qa"
    if source == "kilo":
        return "code"
    if source == "termide":
        return "guidance"
    return "general_qa"


def parse_mix(spec):
    """Parse ``webui=2,kilo=0.6`` into a source weight dict."""
    weights = {}
    for part in spec.split(","):
        if not part.strip():
            continue
        name, value = part.split("=", 1)
        weights[name.strip()] = float(value)
    return weights


def collect_tool_names(messages):
    """Return the set of canonical tool names called in *messages*."""
    used = set()
    for message in messages:
        for call in message.get("tool_calls") or []:
            used.add(call["function"]["name"])
    return used


def add_system(row):
    """Insert the Scratchy system prompt at the start of one row."""
    messages = row["messages"]
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = SYSTEM_PROMPT
    else:
        row["messages"] = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    return row


def main():
    """Parse arguments, build datasets, and write the stats report."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--webui-manifest", default="data/manifest/webui.jsonl")
    ap.add_argument("--webui-report", default="reports/webui_manifest.json")
    ap.add_argument("--db", default=str(pathlib.Path.home() / ".local/share/kilo/kilo.db"))
    ap.add_argument("--termide-root", default=str(pathlib.Path.home() / ".config/termide/ai/sessions"))
    ap.add_argument("--split-manifest", default="data/manifest/all.jsonl")
    ap.add_argument("--curated-train", default="data/curated/scratchy_train.jsonl")
    ap.add_argument("--curated-eval", default="data/curated/scratchy_eval.jsonl")
    ap.add_argument("--out-dir", default="data/scratchy")
    ap.add_argument("--report", default="reports/scratchy_stats.md")
    ap.add_argument("--mix", default="webui=2,kilo=0.6,termide=1,curated=4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokenizer", default="checkpoints/sft_qwen3_0.6b")
    args = ap.parse_args()

    weights = parse_mix(args.mix)
    stats = Counter()
    observed_counter = Counter()
    conflict_counter = Counter()
    tool_name_counter = Counter()
    source_rows = Counter()
    source_chars = Counter()
    rows_by_split = defaultdict(list)

    # --- Webui rows ---
    webui_rows = []
    with pathlib.Path(args.webui_manifest).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            messages = filter_conflicts(raw["messages"], conflict_counter)
            messages = finalize_messages(messages, stats)
            if not messages:
                stats["webui_rows_dropped_empty"] += 1
                continue
            meta = dict(raw.get("metadata") or {})
            split = raw.get("split") or meta.get("split") or "train"
            meta.update({
                "source": "webui",
                "session": meta.get("session") or meta.get("id") or "",
                "split": split,
                "category": classify(messages, "webui"),
            })
            row = add_system({"messages": messages, "metadata": meta})
            webui_rows.append((row, split))

    # --- Kilo and Termide sessions ---
    kilo = load_module("01_extract_kilo.py", "extract_kilo")
    termide = load_module("02_extract_termide.py", "extract_termide")
    # Keep full tool-call JSON so structured arguments parse; tool results
    # are capped to 1,200 chars when they become ``role: tool`` messages.
    kilo.TOOL_LIMIT = 200000
    termide.TOOL_LIMIT = 200000
    split_map = load_split_map(args.split_manifest)
    extractor_stats = Counter()
    agent_rows = []

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    dirs = {row[0]: row[1] for row in con.execute("SELECT id, directory FROM session")}
    for sid, messages, parts in kilo.iter_sessions(con):
        stats["kilo_sessions"] += 1
        turns = kilo.build_turns(messages, parts, extractor_stats)
        turns = kilo.scrub_turns(turns, extractor_stats)
        structured = parse_pseudo_turns(
            turns, stats, observed_counter, conflict_counter
        )
        structured = normalize_messages(structured)
        if not structured:
            stats["kilo_sessions_dropped_empty"] += 1
            continue
        split = split_map.get(("kilo", sid)) or "train"
        directory = dirs.get(sid) or ""
        project = directory.rstrip("/").rsplit("/", 1)[-1] or "unknown"
        chunks, chunk_stats = chunk_conversation(structured)
        stats.update(chunk_stats)
        for n, chunk in enumerate(chunks):
            chunk = finalize_messages(chunk, stats)
            if not chunk:
                continue
            meta = {
                "id": f"kilo:{sid}:{n}",
                "session": sid,
                "source": "kilo",
                "project": project,
                "category": classify(chunk, "kilo"),
                "split": split,
            }
            row = add_system({"messages": chunk, "metadata": meta})
            agent_rows.append((row, split))
    con.close()

    files = sorted(glob.glob(
        str(pathlib.Path(args.termide_root) / "**" / "*.jsonl"),
        recursive=True,
    ))
    for path in files:
        header, events = termide.load_events(path)
        stats["termide_sessions"] += 1
        stem = pathlib.Path(path).stem
        sid = header.get("id") or stem.split("_")[-1]
        cwd = header.get("cwd") or ""
        project = cwd.rstrip("/").rsplit("/", 1)[-1] or "unknown"
        turns = termide.build_turns(events, extractor_stats)
        turns = termide.scrub_turns(turns, extractor_stats)
        structured = parse_pseudo_turns(
            turns, stats, observed_counter, conflict_counter
        )
        structured = normalize_messages(structured)
        if not structured:
            stats["termide_sessions_dropped_empty"] += 1
            continue
        split = split_map.get(("termide", sid)) or "train"
        chunks, chunk_stats = chunk_conversation(structured)
        stats.update(chunk_stats)
        for n, chunk in enumerate(chunks):
            chunk = finalize_messages(chunk, stats)
            if not chunk:
                continue
            meta = {
                "id": f"termide:{sid}:{n}",
                "session": sid,
                "source": "termide",
                "project": project,
                "category": classify(chunk, "termide"),
                "split": split,
            }
            row = add_system({"messages": chunk, "metadata": meta})
            agent_rows.append((row, split))

    # --- Build MCP catalog from observed arguments and attach tools ---
    mcp_calls = defaultdict(list)
    for row, _split in agent_rows + webui_rows:
        for message in row["messages"]:
            for call in message.get("tool_calls") or []:
                fn = call["function"]
                tool_name_counter[fn["name"]] += 1
                if fn["name"].startswith("mcp__"):
                    mcp_calls[fn["name"]].append(fn["arguments"])
    mcp_catalog = build_mcp_catalog(mcp_calls)
    for row, _split in agent_rows + webui_rows:
        used = collect_tool_names(row["messages"])
        if used:
            row["tools"] = tools_for_row(used, mcp_catalog)
            stats["rows_with_tools"] += 1

    # --- Curated rows ---
    curated_rows = []
    for path, default_split in (
        (args.curated_train, "train"),
        (args.curated_eval, "test"),
    ):
        p = pathlib.Path(path)
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                meta = dict(row.get("metadata") or {})
                split = meta.get("split") or default_split
                meta["split"] = split
                meta.setdefault("source", "curated")
                meta.setdefault("category", "general_qa")
                if not meta.get("session"):
                    meta["session"] = f"curated_{split}"
                row["metadata"] = meta
                add_system(row)
                curated_rows.append((row, split))
                for message in row["messages"]:
                    for call in message.get("tool_calls") or []:
                        tool_name_counter[call["function"]["name"]] += 1

    # --- Deduplicate source rows before mixing ---
    def dedupe(items, stats):
        seen = set()
        out = []
        for row, split in items:
            signature = json.dumps(row["messages"], ensure_ascii=False, sort_keys=True)
            key = (split, signature)
            if key in seen:
                stats["duplicate_source_rows_dropped"] += 1
                continue
            seen.add(key)
            out.append((row, split))
        return out

    all_rows = dedupe(webui_rows, stats) + dedupe(agent_rows, stats) + \
        dedupe(curated_rows, stats)

    # --- Split and mix train rows ---
    rng = random.Random(args.seed)
    final = {"train": [], "val": [], "test": []}
    for row, split in all_rows:
        if split not in final:
            split = "train"
        source = row["metadata"]["source"]
        if split == "train":
            weight = weights.get(source, 1.0)
            base = int(weight)
            frac = weight - base
            copies = base + (1 if rng.random() < frac else 0)
            for k in range(copies):
                copy_row = json.loads(json.dumps(row, ensure_ascii=False))
                if k > 0:
                    copy_row["metadata"]["id"] = (
                        copy_row["metadata"]["id"] + f"#mix{k}"
                    )
                    copy_row["metadata"]["mix_copy"] = k
                copy_row["metadata"]["split"] = "train"
                final["train"].append(copy_row)
                stats["mixed_copies"] += 1
        else:
            row = json.loads(json.dumps(row, ensure_ascii=False))
            row["metadata"]["split"] = split
            final[split].append(row)

    rng.shuffle(final["train"])

    # --- Write files and report stats ---
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        path = out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in final[split]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                source = row["metadata"]["source"]
                source_rows[source] += 1
                nchars = sum(len(m.get("content") or "") for m in row["messages"])
                for call in sum(
                    (m.get("tool_calls") or [] for m in row["messages"]), []
                ):
                    nchars += len(json.dumps(call["function"]["arguments"], ensure_ascii=False))
                source_chars[source] += nchars
                stats[f"rows_{split}"] += 1
                stats[f"chars_{split}"] += nchars
                rows_by_split[split].append(row)

    # Token counts with the Scratchy renderer.
    from transformers import AutoTokenizer
    tok_path = args.tokenizer
    if not pathlib.Path(tok_path).is_dir() and \
            pathlib.Path("checkpoints/sft_qwen3_0.6b").is_dir():
        tok_path = "checkpoints/sft_qwen3_0.6b"
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    token_stats = {}
    for split in ("train", "val", "test"):
        total = 0
        by_source = Counter()
        by_category = Counter()
        per_row = []
        for row in rows_by_split[split]:
            ntok = count_tokens(tokenizer, row)
            total += ntok
            per_row.append(ntok)
            by_source[row["metadata"]["source"]] += ntok
            by_category[row["metadata"]["category"]] += ntok
        token_stats[split] = {
            "total": total,
            "by_source": by_source,
            "by_category": by_category,
            "mean": total / max(1, len(per_row)),
            "max": max(per_row) if per_row else 0,
            "over_8192": sum(1 for n in per_row if n > 8192),
        }

    # Merge webui report counters and extractor counters.
    extra = {}
    webui_report = pathlib.Path(args.webui_report)
    if webui_report.is_file():
        webui_data = json.loads(webui_report.read_text())
        extra["webui_details_blocks_removed"] = webui_data.get("details_blocks_removed", 0)
        extra["webui_think_blocks_removed"] = webui_data.get("think_blocks_removed", 0)
        extra["webui_identity_pairs_dropped"] = webui_data.get("identity_pairs_dropped", 0)
        extra["webui_redaction_hits"] = webui_data.get("redaction_hits", 0)
        extra["webui_long_assistant_split"] = webui_data.get("long_assistant_split", 0)
        extra["webui_duplicate_rows_dropped"] = webui_data.get("duplicate_rows_dropped", 0)
    extra["extractor_redaction_hits"] = extractor_stats.get("redaction_hits", 0)
    extra["extractor_redaction_turns"] = extractor_stats.get("redaction_turns", 0)
    extra["extractor_reasoning_parts_skipped"] = (
        extractor_stats.get("skip_part_reasoning", 0) +
        extractor_stats.get("skip_assistant_part_thinking", 0)
    )
    extra["identity_conflict_assistant_turns_dropped"] = conflict_counter.get(
        "identity_conflict_assistant_turns_dropped", 0
    )
    extra["thinking_assistant_turns_dropped"] = conflict_counter.get(
        "thinking_assistant_turns_dropped", 0
    )
    extra["vision_conflict_assistant_turns_dropped"] = conflict_counter.get(
        "vision_conflict_assistant_turns_dropped", 0
    )
    extra["thinking_markup_sanitized"] = stats.get(
        "thinking_markup_sanitized", 0
    )

    report_path = pathlib.Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Scratchy dataset stats",
        "",
        f"- mix weights: `{args.mix}` (seed {args.seed})",
        f"- rows: train {stats['rows_train']}, val {stats['rows_val']}, test {stats['rows_test']}",
        "",
        "## Tokens and rows by split/source",
        "",
        "| split | source | rows | chars | tokens | token share |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split in ("train", "val", "test"):
        split_total = token_stats[split]["total"] or 1
        # rows/chars by source for this split
        split_rows_src = Counter(r["metadata"]["source"] for r in rows_by_split[split])
        split_chars_src = Counter()
        for row in rows_by_split[split]:
            nchars = sum(len(m.get("content") or "") for m in row["messages"])
            split_chars_src[row["metadata"]["source"]] += nchars
        for source in sorted(split_rows_src):
            ntok = token_stats[split]["by_source"][source]
            lines.append(
                f"| {split} | {source} | {split_rows_src[source]} | "
                f"{split_chars_src[source]} | {ntok} | "
                f"{100 * ntok / split_total:.1f}% |"
            )
    lines += [
        "",
        f"Mean tokens/row: train {token_stats['train']['mean']:.0f}, "
        f"val {token_stats['val']['mean']:.0f}, "
        f"test {token_stats['test']['mean']:.0f}",
        f"Max tokens/row: train {token_stats['train']['max']}, "
        f"val {token_stats['val']['max']}, test {token_stats['test']['max']}",
        f"Rows > 8192 tokens: train {token_stats['train']['over_8192']}, "
        f"val {token_stats['val']['over_8192']}, test {token_stats['test']['over_8192']}",
        "",
        "## Train tokens by category",
        "",
        "| category | tokens | share |",
        "|---|---:|---:|",
    ]
    train_total = token_stats["train"]["total"] or 1
    for category, ntok in token_stats["train"]["by_category"].most_common():
        lines.append(f"| {category} | {ntok} | {100 * ntok / train_total:.1f}% |")
    lines += [
        "",
        "## Counters",
        "",
        "```json",
        json.dumps({
            "stats": dict(stats),
            "extra": extra,
            "extractor": dict(extractor_stats),
            "unmapped_tool_calls": stats.get("unmapped_tool_calls", 0),
            "unmapped_tools": dict(observed_counter.most_common(30)),
            "top_tool_names": dict(tool_name_counter.most_common(30)),
        }, indent=2, sort_keys=True),
        "```",
        "",
    ]
    report_path.write_text("\n".join(lines))
    print("\n".join(lines[:40]))
    print(f"wrote -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
