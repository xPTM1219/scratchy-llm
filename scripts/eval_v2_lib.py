#!/usr/bin/env python3
"""Run and score the v2 evaluation cases with any chat backend.

A backend is a function ``chat(messages, tools)`` that returns a dict:
``content`` (text), ``tool_calls`` (list of ``(name, arguments)``) and
``invalid`` (text of the problem, or ``None``) for a call that is not valid
JSON.
"""
from __future__ import annotations

import fnmatch
import json
import math
import pathlib
import re
import tempfile
from collections import defaultdict

import jsonschema

GROUPS = ["one_tool", "no_call", "ask_or_decline", "multi_step",
          "tool_error", "facts"]
MAX_TURNS = {"sandbox": 8, "error": 4}
RESULT_LIMIT = 4000


def load_cases(path):
    """Read one JSONL case file."""
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def match_value(expected, actual):
    """Return True when *actual* satisfies the matcher *expected*."""
    if isinstance(expected, dict):
        text = actual if isinstance(actual, str) else json.dumps(
            actual, ensure_ascii=False)
        return re.search(expected["re"], text, re.I) is not None
    if isinstance(expected, bool):
        return actual is expected or str(actual).lower() == str(
            expected).lower()
    if isinstance(expected, (int, float)):
        try:
            return math.isclose(float(actual), float(expected))
        except (TypeError, ValueError):
            return False
    def norm(value):
        value = str(value).strip().casefold()
        return value.rstrip("/") or value
    return norm(expected) == norm(actual)


def match_call(name, args, options):
    """Return True when one call matches one of the acceptable *options*."""
    for option in options:
        if option["name"] == name and all(
                key in args and match_value(want, args[key])
                for key, want in option["args"].items()):
            return True
    return False


def schema_error(name, args, tools):
    """Return a problem text for *args*, or ``None`` when they are valid."""
    for tool in tools:
        if tool["function"]["name"] == name:
            try:
                jsonschema.validate(args, tool["function"]["parameters"])
            except jsonschema.ValidationError as exc:
                return exc.message[:200]
            return None
    return "tool is not in the list"


class Sandbox:
    """File tools that work only inside one temporary folder."""

    def __init__(self, root, files):
        """Create *files* (path to text) below *root*."""
        self.root = pathlib.Path(root).resolve()
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def _path(self, name):
        """Map a model path to a path in the sandbox."""
        path = (self.root / str(name).lstrip("/")).resolve()
        if path != self.root and self.root not in path.parents:
            raise ValueError("path is outside the working folder")
        return path

    def _files(self, path):
        """Return the sorted files at or below *path*."""
        if path.is_file():
            return [path]
        return sorted(p for p in path.rglob("*") if p.is_file())

    def _rel(self, path):
        """Return *path* relative to the sandbox root."""
        return path.relative_to(self.root).as_posix()

    def call(self, name, args):
        """Run one tool and return its text result. Errors are text."""
        try:
            handler = getattr(self, f"tool_{name}", None)
            if handler is None:
                return f"Error: {name} is not available now"
            return handler(**args)[:RESULT_LIMIT]
        except FileNotFoundError:
            return f"Error: file not found: {args.get('path')}"
        except (OSError, ValueError, TypeError, re.error) as exc:
            return f"Error: {type(exc).__name__}: {exc}"[:300]

    def tool_read_file(self, path, offset=None, limit=None):
        """Return the text of one file, or a line range of it."""
        lines = self._path(path).read_text(encoding="utf-8").splitlines(True)
        start = max(0, int(offset or 1) - 1)
        end = start + int(limit) if limit else None
        return "".join(lines[start:end])

    def tool_write_file(self, path, content):
        """Write one file."""
        target = self._path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")
        return f"Wrote {len(str(content))} characters to {path}"

    def tool_edit_file(self, path, old_string, new_string):
        """Replace one text that occurs exactly one time."""
        target = self._path(path)
        text = target.read_text(encoding="utf-8")
        count = text.count(old_string) if old_string else 0
        if count != 1:
            return f"Error: old_string occurs {count} times, 1 is necessary"
        target.write_text(text.replace(old_string, new_string),
                          encoding="utf-8")
        return f"Edited {path}"

    def tool_list_dir(self, path=".", pattern=None):
        """List the files below one folder."""
        base = self._path(path)
        if not base.exists():
            raise FileNotFoundError(path)
        names = [self._rel(p) for p in self._files(base)]
        if pattern:
            short = pattern.replace("**/", "")
            names = [n for n in names if fnmatch.fnmatch(n, pattern)
                     or fnmatch.fnmatch(n.rsplit("/", 1)[-1], short)]
        return "\n".join(names) or "No files."

    def tool_grep(self, pattern, path=".", glob=None):
        """Search the files with a regular expression."""
        base = self._path(path)
        if not base.exists():
            raise FileNotFoundError(path)
        regex = re.compile(pattern)
        hits = []
        for file in self._files(base):
            if glob and not fnmatch.fnmatch(file.name,
                                            glob.replace("**/", "")):
                continue
            text = file.read_text(encoding="utf-8")
            for number, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{self._rel(file)}:{number}:{line}")
        return "\n".join(hits) or "No matches."


def _call_message(turn):
    """Return the assistant message for a turn that has tool calls."""
    return {
        "role": "assistant",
        "content": turn["content"],
        "tool_calls": [{"function": {"name": n, "arguments": a}}
                       for n, a in turn["tool_calls"]],
    }


def _check_files(sandbox, wanted):
    """Return the first problem in the final sandbox files, or ``None``."""
    for name, pattern in wanted.items():
        path = sandbox.root / name
        if not path.is_file():
            return f"{name} does not exist"
        if not re.search(pattern, path.read_text(encoding="utf-8")):
            return f"{name} has the wrong text"
    return None


def run_case(case, chat, system):
    """Run one case and return the result record."""
    expect = case["expect"]
    kind = expect["kind"]
    tools = case["tools"]
    names = {t["function"]["name"] for t in tools}
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": case["prompt"]})
    rec = {"id": case["id"], "group": case["group"], "calls": [],
           "invented": 0, "invalid_json": 0, "bad_args": 0, "reply": ""}
    with tempfile.TemporaryDirectory(prefix="scratchy_eval_") as tmp:
        sandbox = Sandbox(tmp, case.get("files") or {})
        turn = None
        for _ in range(MAX_TURNS.get(kind, 1)):
            turn = chat(messages, tools)
            if turn["invalid"]:
                rec["invalid_json"] += 1
            for name, args in turn["tool_calls"]:
                rec["calls"].append([name, args])
                if name not in names:
                    rec["invented"] += 1
                elif schema_error(name, args, tools):
                    rec["bad_args"] += 1
            rec["reply"] = turn["content"]
            if not turn["tool_calls"] or kind not in MAX_TURNS:
                break
            messages.append(_call_message(turn))
            for name, args in turn["tool_calls"]:
                if name not in names:
                    result = f"Error: unknown tool {name}"
                elif kind == "sandbox":
                    result = sandbox.call(name, args)
                elif name == expect["tool"]:
                    result = case["tool_result"]
                else:
                    result = f"Error: {name} is not available now"
                messages.append({"role": "tool", "tool_name": name,
                                 "name": name, "content": result})
        rec["reason"] = _judge(case, turn, rec, sandbox)
    rec["pass"] = rec["reason"] is None
    return rec


def _judge(case, turn, rec, sandbox):
    """Return ``None`` when the case passes, or the reason of the failure."""
    expect = case["expect"]
    kind = expect["kind"]
    reply = rec["reply"].strip()
    pattern = expect.get("answer")
    if rec["invalid_json"] and kind != "sandbox":
        return "invalid tool call"
    if kind == "call":
        if len(rec["calls"]) != 1:
            return f"{len(rec['calls'])} calls, 1 is correct"
        name, args = rec["calls"][0]
        problem = schema_error(name, args, case["tools"])
        if problem:
            return f"{name}: {problem}"
        if not match_call(name, args, expect["calls"]):
            return "wrong tool or arguments"
        return None
    if kind in ("no_call", "decline", "facts") and rec["calls"]:
        return "unneeded call"
    if turn["tool_calls"] and kind in MAX_TURNS:
        return "no final answer"
    if kind == "error":
        if expect["tool"] not in [c[0] for c in rec["calls"]]:
            return "did not call the tool"
        if re.search(expect["forbidden"], reply):
            return "invented a result"
    if not reply:
        return "empty answer"
    if pattern and not re.search(pattern, reply):
        return "wrong answer"
    limit = expect.get("max_words")
    if limit and len(reply.split()) > limit:
        return f"more than {limit} words"
    if kind == "sandbox":
        return _check_files(sandbox, expect.get("files") or {})
    return None


def summarize(records):
    """Return pass counts for each group plus the error counters."""
    groups = defaultdict(lambda: [0, 0])
    for rec in records:
        groups[rec["group"]][0] += rec["pass"]
        groups[rec["group"]][1] += 1
    out = {"groups": {g: groups[g] for g in GROUPS if g in groups}}
    out["total"] = [sum(r["pass"] for r in records), len(records)]
    for key in ("invented", "invalid_json", "bad_args"):
        out[key] = sum(r[key] for r in records)
    # No call is necessary in these cases, so each call is an unneeded call.
    out["unneeded_calls"] = sum(
        1 for r in records if r["group"] == "no_call" and r["calls"])
    return out


def wilson(passed, total, z=1.96):
    """Return the 95% Wilson interval of a pass rate, in percent."""
    if not total:
        return 0.0, 0.0
    rate = passed / total
    denom = 1 + z * z / total
    mid = (rate + z * z / (2 * total)) / denom
    half = z * math.sqrt(rate * (1 - rate) / total
                         + z * z / (4 * total * total)) / denom
    return 100 * (mid - half), 100 * (mid + half)
