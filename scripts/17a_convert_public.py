#!/usr/bin/env python3
"""Convert the public tool-calling sets to Scratchy v2 candidate rows.

Sources in ``data/v2/raw/`` (see ``data/v2/raw/SHA256SUMS``):
    * Team-ACE/ToolACE, Apache 2.0: calls and multi-turn rows.
    * nvidia/When2Call ``train_sft``, CC-BY 4.0: ask and decline rows. The
      test set of When2Call has BFCL prompts and is not used.
    * HuggingFaceTB/everyday-conversations-llama3.1-2k, Apache 2.0: chat.

Writes ``data/v2/work/public_*.jsonl``. The teacher script checks the
ask/decline rows, and the build script selects the final rows.
"""
from __future__ import annotations

import ast
import json
import random
import re
import sys
from collections import Counter

import pandas as pd

from data_v2_catalog import MAX_TOOL_CHARS, pick_tools, tool_chars
from data_v2_lib import (
    PLACEHOLDER_RE,
    RAW,
    WORK,
    call_message,
    content_tokens,
    loops,
    make_row,
    schema_problem,
    tool_message,
    ungrounded,
    words,
    write_jsonl,
)

TYPES = {"dict": "object", "object": "object", "int": "integer",
         "integer": "integer", "long": "integer", "float": "number",
         "number": "number", "double": "number", "str": "string",
         "string": "string", "bool": "boolean", "boolean": "boolean",
         "list": "array", "array": "array", "tuple": "array", "set": "array"}
STATS = Counter()


def clean_schema(schema):
    """Return *schema* with standard JSON-schema types, or ``None``.

    ``None`` means that a type is not known.
    """
    kind = str(schema.get("type") or "").strip()
    match = re.match(r"(?i)(?:optional\[)?(\w+)(?:\[(\w+)\])?", kind)
    if not match or match[1].lower() not in TYPES:
        return None
    out = {"type": TYPES[match[1].lower()]}
    if schema.get("description"):
        out["description"] = str(schema["description"]).strip()
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        out["enum"] = schema["enum"]
    if out["type"] == "array":
        items = schema.get("items")
        if isinstance(items, dict) and items.get("type"):
            out["items"] = clean_schema(items)
            if out["items"] is None:
                return None
        elif match[2] and match[2].lower() in TYPES:
            out["items"] = {"type": TYPES[match[2].lower()]}
    if isinstance(schema.get("properties"), dict):
        out["properties"] = {}
        for key, value in schema["properties"].items():
            value = clean_schema(value) if isinstance(value, dict) else None
            if value is None:
                return None
            out["properties"][key] = value
        required = schema.get("required")
        if isinstance(required, list):
            out["required"] = [k for k in required if k in out["properties"]]
    return out


def clean_name(name):
    """Return a tool name with only letters, digits and underscores."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")[:60]


def clean_tool(tool):
    """Return one public tool as a function schema, or ``None``."""
    parameters = clean_schema({**(tool.get("parameters") or {}),
                               "type": "object"})
    name = clean_name(tool.get("name") or "")
    text = str(tool.get("description") or "").strip()
    if parameters is None or not name or len(text) < 12 \
            or PLACEHOLDER_RE.search(text):
        return None
    parameters.setdefault("properties", {})
    parameters.setdefault("required", [])
    if isinstance(tool.get("required"), list):
        parameters["required"] = [k for k in tool["required"]
                                  if k in parameters["properties"]]
    parameters.pop("description", None)
    return {"type": "function", "function": {
        "name": name, "description": text, "parameters": parameters}}


def _split(text):
    """Split *text* at commas that are not in quotes or brackets."""
    parts, depth, quote, start, index = [], 0, "", 0, 0
    while index < len(text):
        char = text[index]
        if quote:
            if char == "\\":
                index += 1
            elif char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
        index += 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def _value(text):
    """Return the Python value of one argument text."""
    try:
        return whole(json.loads(text))
    except ValueError:
        text = re.sub(r"\btrue\b", "True", text)
        text = re.sub(r"\bfalse\b", "False", text)
        return whole(ast.literal_eval(re.sub(r"\bnull\b", "None", text)))


def whole(value):
    """Return *value* with an integer in place of each float such as 15.0."""
    if isinstance(value, dict):
        return {k: whole(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [whole(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def parse_calls(text, names):
    """Parse a ToolACE call text such as ``[Name(a=1), Other(b="x")]``.

    *names* maps an original tool name to its clean name. The result is a
    list of ``(clean name, arguments)`` pairs. A syntax problem raises
    ``ValueError``.
    """
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError("not a call list")
    calls = []
    for part in _split(text[1:-1]):
        name = next((n for n in sorted(names, key=len, reverse=True)
                     if part.startswith(n + "(")), None)
        if name is None or not part.endswith(")"):
            raise ValueError("unknown tool")
        args = {}
        for item in _split(part[len(name) + 1:-1]):
            key, _, value = item.partition("=")
            try:
                args[key.strip()] = _value(value.strip())
            except (SyntaxError, ValueError) as exc:
                raise ValueError("bad value") from exc
        calls.append((names[name], args))
    return calls


def english(text):
    """Return True if almost all characters of *text* are ASCII."""
    return sum(ord(c) < 128 for c in text) >= 0.97 * max(1, len(text))


def add_distractors(rng, tools, text):
    """Return *tools* plus training tools that do not fit *text*."""
    if sum(map(tool_chars, tools)) > MAX_TOOL_CHARS - 1500:
        return None
    return pick_tools(rng, text=text, extra=tools)


def toolace_rows(rng):
    """Return the call rows and the multi-turn rows of ToolACE.

    [1] The first user text must support all argument values. Tool results
        also count for later calls.
    [2] A row ends at the last text answer. Rows with an empty turn, a role
        play or a long answer are not used.
    """
    data = json.loads((RAW / "toolace" / "data.json").read_text("utf-8"))
    singles, multis = [], []
    for item in data:
        system, turns = item["system"], item["conversations"]
        start = system.find('[{"name"')
        try:
            raw = json.JSONDecoder().raw_decode(system[start:])[0]
        except ValueError:
            STATS["toolace: tools cannot be read"] += 1
            continue
        tools = [clean_tool(t) for t in raw]
        names = {t["name"]: clean_name(t["name"]) for t in raw}
        if None in tools or len(set(names.values())) != len(tools):
            STATS["toolace: bad tool schema"] += 1
            continue
        if "Role definition" in turns[0]["value"] \
                or not all(english(t["value"]) for t in turns) \
                or len(turns[0]["value"]) > 1200:
            STATS["toolace: role play, language or length"] += 1
            continue
        try:
            messages = _toolace_messages(turns, names, tools)
        except ValueError as exc:
            STATS[f"toolace: {exc}"] += 1
            continue
        text = " ".join(t["value"] for t in turns if t["from"] == "user")
        tools = add_distractors(rng, tools, text)
        if tools is None:
            STATS["toolace: tools too long"] += 1
            continue
        if len(turns) == 2:
            if messages[-1].get("tool_calls"):
                singles.append(make_row("call", "toolace", messages, tools))
        # See note [2] in the docstring
        elif any(m["role"] == "tool" for m in messages):
            multis.append(make_row("multi_step", "toolace", messages, tools))
    return singles, multis


def _toolace_messages(turns, names, tools):
    """Return the messages of one ToolACE row, or raise ``ValueError``."""
    messages, seen, pending = [], "", []
    for turn in turns:
        text = turn["value"].strip()
        if turn["from"] == "assistant" and text.startswith("["):
            calls = parse_calls(text, names)
            if not 1 <= len(calls) <= 4:
                raise ValueError("number of calls")
            for name, args in calls:
                if schema_problem(name, args, tools):
                    raise ValueError("call does not agree with the schema")
                if ungrounded(args, seen, tools, name):
                    raise ValueError("invented argument")
            if len({json.dumps(c, sort_keys=True) for c in calls}) \
                    != len(calls):
                raise ValueError("double call")
            messages.append(call_message(calls))
            pending = [name for name, _ in calls]
        elif turn["from"] == "tool":
            try:
                results = json.loads(text)
            except ValueError as exc:
                raise ValueError("bad tool result") from exc
            if len(results) != len(pending) or len(text) > 3000 \
                    or "base64" in text:
                raise ValueError("bad tool result")
            for name, result in zip(pending, results):
                body = result.get("results", result)
                messages.append(tool_message(name, body if isinstance(
                    body, str) else json.dumps(body, ensure_ascii=False)))
        else:
            if not text:
                raise ValueError("empty turn")
            messages.append({"role": turn["from"], "content": text})
        seen += " " + text
    if len(turns) > 2:
        while messages and not (messages[-1]["role"] == "assistant"
                                and messages[-1]["content"]):
            messages.pop()
    replies = [m["content"] for m in messages if m["role"] == "assistant"]
    if any(len(words(r)) > 110 or loops(r) for r in replies):
        raise ValueError("long answer")
    if len(turns) > 2 and re.search(
            r"(?i)the (function|api|tool) |parameter", " ".join(replies)):
        raise ValueError("answer about the tool schema")
    return messages


def when2call_rows(rng):
    """Return the ask and the decline candidates of When2Call.

    [1] The answer to a missing argument ends with a question.
    [2] A decline row is used only if the request needs outside data or an
        action. A language model can do other tasks without a tool.
    [3] The request must not share words with a tool that is in the list.
    """
    asks, declines = [], []
    with open(RAW / "when2call" / "sft.jsonl", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            request, reply = (m["content"].strip() for m in item["messages"])
            tools = [clean_tool(json.loads(t)) for t in item["tools"]]
            if None in tools or not english(request + reply) \
                    or len(words(request)) < 3 or len(reply) > 400:
                STATS["when2call: schema, language or length"] += 1
                continue
            if reply.startswith("<TOOLCALL>"):
                STATS["when2call: call row, not used"] += 1
                continue
            # See note [1] in the docstring
            asking = reply.endswith("?") and re.search(
                r"(?i)could you|can you|what|which|please|may i|need", reply)
            if asking and tools:
                kind, out = "ask", asks
            elif re.search(r"(?i)unable|can't|cannot|don't have|not able",
                           reply):
                # See note [2] in the docstring
                if not re.match(r"(?i)(please )?(can you |could you )?(fetch|"
                                r"retrieve|get|download|log in|send|book|"
                                r"track|delete|upload|update|check|show me|"
                                r"find (hotels|flights|the latest))",
                                request):
                    STATS["when2call: no clear need for a tool"] += 1
                    continue
                # See note [3] in the docstring
                topic = content_tokens(request)
                if any(len(topic & content_tokens(
                        t["function"]["name"].replace("_", " ") + " "
                        + t["function"]["description"])) >= 2
                        for t in tools):
                    STATS["when2call: a tool can fit"] += 1
                    continue
                kind, out = "decline", declines
            else:
                STATS["when2call: other answer"] += 1
                continue
            full = pick_tools(rng, text=request, extra=tools, exclude=(
                "web_search", "web_fetch", "run_command"))
            out.append(make_row(
                "ask_or_decline", "when2call",
                [{"role": "user", "content": request},
                 {"role": "assistant", "content": reply}], full, why=kind))
    return asks, declines


def everyday_rows(rng):
    """Return short chat rows, half of them without the first greeting."""
    data = pd.read_parquet(RAW / "everyday" / "train.parquet")
    out = []
    for turns in data["messages"]:
        messages = [{"role": m["role"], "content": m["content"].strip()}
                    for m in turns]
        while messages and messages[-1]["role"] != "assistant":
            messages.pop()
        if len(messages) >= 4 and rng.random() < 0.7:
            messages = messages[2:]
        text = " ".join(m["content"] for m in messages)
        if len(messages) < 2 or not english(text) or re.search(
                r"(?i)as an ai|language model|real-time|\bcurrent(ly)?\b|"
                r"i can show|here's a link", text):
            STATS["everyday: not used"] += 1
            continue
        out.append(make_row("direct", "everyday", messages, []))
    return out


def main():
    """Convert all sources and print the counts."""
    rng = random.Random(1)
    singles, multis = toolace_rows(rng)
    asks, declines = when2call_rows(rng)
    parts = {"call": singles, "multi": multis, "ask": asks,
             "decline": declines, "direct": everyday_rows(rng)}
    for name, rows in parts.items():
        rng.shuffle(rows)
        write_jsonl(WORK / f"public_{name}.jsonl", rows)
        print(f"{name}: {len(rows)}")
    for reason, count in sorted(STATS.items()):
        print(f"  {reason}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
