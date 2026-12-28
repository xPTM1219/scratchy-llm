#!/usr/bin/env python3
"""Shared helpers for the data v2 scripts: text overlap, checks and files."""
from __future__ import annotations

import json
import pathlib
import re
from collections import Counter, defaultdict

import jsonschema

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = ROOT / "data" / "v2" / "work"
RAW = ROOT / "data" / "v2" / "raw"
EVAL_DIR = ROOT / "data" / "eval_v2"

# Plan targets, as a share of all rows.
SHARES = {"call": 0.35, "direct": 0.25, "multi_step": 0.15,
          "ask_or_decline": 0.10, "tool_error": 0.05, "chat": 0.10}

STOPWORDS = frozenset(
    "a an and are as at be by can could do does for from get give have help "
    "how i in into is it me my of on or our please show so some tell that "
    "the them there these this to up us want was we what when where which "
    "who will with would you your need find like just also using use "
    "current folder files".split())
NUMBER_WORDS = {word: str(i) for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven "
    "twelve".split())}
NUMBER_WORDS.update({"fifteen": "15", "twenty": "20", "thirty": "30",
                     "forty": "40", "fifty": "50", "sixty": "60",
                     "ninety": "90", "hundred": "100", "half": "30",
                     "once": "1", "single": "1", "couple": "2",
                     "dozen": "12", "first": "1", "second": "2",
                     "third": "3"})
CUT_RE = re.compile(r"\[truncated\]|…\s*\[|\(truncated|<truncated|"
                    r"\btruncated\b.{0,20}\bchars\b", re.I)
PLACEHOLDER_RE = re.compile(r"^call the .{0,80} tool\.?$|^(todo|tbd|n/?a|"
                            r"description|string|none|null)\.?$", re.I)
MONTHS = ("january february march april may june july august september "
          "october november december").split()


def read_jsonl(path):
    """Return all rows of one JSONL file, or an empty list if it is absent."""
    path = pathlib.Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    """Write *rows* to one JSONL file."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def words(text):
    """Return the lowercase words and numbers of *text*."""
    return re.findall(r"[^\W_]+(?:'[a-z]+)?", str(text).casefold())


def content_tokens(text):
    """Return the set of words that carry the meaning of *text*."""
    found = {w for w in words(text) if w not in STOPWORDS}
    return found or set(words(text))


def jaccard(left, right):
    """Return the Jaccard similarity of two sets."""
    union = len(left | right)
    return len(left & right) / union if union else 1.0


class NearIndex:
    """Find texts that are near-copies of texts that were added before."""

    def __init__(self, threshold):
        """Keep the similarity limit and an empty index."""
        self.threshold = threshold
        self.items = []
        self.by_token = defaultdict(list)

    def add(self, text):
        """Add one text."""
        tokens = content_tokens(text)
        self.items.append((text, tokens))
        for token in tokens:
            self.by_token[token].append(len(self.items) - 1)

    def find(self, text):
        """Return the first text that is too similar, or ``None``."""
        tokens = content_tokens(text)
        shared = Counter()
        for token in tokens:
            shared.update(self.by_token.get(token, ()))
        for index, count in shared.most_common(20):
            other = self.items[index][1]
            if count / (len(tokens) + len(other) - count) >= self.threshold:
                return self.items[index][0]
        return None


def eval_cases():
    """Return the cases of the dev and the test split."""
    return [case for split in ("dev", "test")
            for case in read_jsonl(EVAL_DIR / f"{split}.jsonl")]


def eval_index(threshold=0.7):
    """Return a near-copy index with all evaluation requests."""
    index = NearIndex(threshold)
    for case in eval_cases():
        index.add(case["prompt"].replace(
            "The files are in the current folder.", ""))
    return index


def user_texts(row):
    """Return the text of each user message of *row*."""
    return [m["content"] for m in row["messages"] if m["role"] == "user"]


def calls_of(row):
    """Return all tool calls of *row* as ``(name, arguments)`` pairs."""
    return [(c["function"]["name"], c["function"]["arguments"])
            for m in row["messages"] for c in m.get("tool_calls") or []]


def call_message(calls):
    """Return one assistant message with *calls* and no text."""
    return {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": n, "arguments": a}}
        for n, a in calls]}


def tool_message(name, content):
    """Return one tool-result message."""
    return {"role": "tool", "name": name, "content": content}


def make_row(kind, source, messages, tools, model=None, **extra):
    """Return one data row with its metadata."""
    return {"messages": messages, "tools": tools,
            "metadata": {"kind": kind, "source": source, "model": model,
                         **extra}}


def schema_problem(name, args, tools):
    """Return a problem text for one call, or ``None`` if it is correct.

    [1] Unknown parameters are always a problem, also when the schema does
        not forbid them.
    """
    for tool in tools:
        function = tool["function"]
        if function["name"] != name:
            continue
        schema = function.get("parameters") or {"type": "object"}
        # See note [1] in the docstring
        unknown = set(args) - set(schema.get("properties") or {})
        if unknown:
            return f"unknown parameters {sorted(unknown)}"
        try:
            jsonschema.validate(args, schema)
        except jsonschema.ValidationError as exc:
            return exc.message[:200]
        except jsonschema.SchemaError as exc:
            return f"bad schema: {exc.message[:150]}"
        return None
    return "tool is not in the list"


def _numbers(text):
    """Return the numbers that *text* contains, as normalized strings."""
    clean = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.casefold())
    found = {_norm_number(n) for n in re.findall(r"\d+(?:\.\d+)?", clean)}
    found |= {NUMBER_WORDS[w] for w in words(clean) if w in NUMBER_WORDS}
    return found


def _norm_number(number):
    """Return *number* without leading zeros and without an empty fraction."""
    value = float(number)
    return str(int(value)) if value == int(value) else str(value)


def _number_known(number, known):
    """Return True if *number* is in *known* in one of its usual forms.

    [1] A percentage can become a fraction, and hours can become minutes.
    [2] A 12-hour time can become a 24-hour time.
    """
    value = float(number)
    # See note [1] in the docstring
    forms = [value, value * 100, value / 100, value / 60, value / 3600,
             value / 1000]
    # See note [2] in the docstring
    if 12 < value < 24:
        forms.append(value - 12)
    return any(_norm_number(round(f, 6)) in known for f in forms)


def ungrounded(args, text, tools=(), name=None):
    """Return the first argument value that *text* does not support.

    The result is ``None`` when all values are supported. This finds
    invented values, for example a date with a year that nobody gave.

    [1] Enum values, defaults and booleans are choices, not facts.
    [2] In a date or a number, each number that is not zero must be known.
        A month name in the text gives the month number.
    [3] For other text, half of the words must occur in the request. The
        first four letters are sufficient, because the form can change.
    """
    allowed = set()
    for tool in tools:
        if tool["function"]["name"] == name:
            allowed = {str(v).casefold() for v in _choices(
                tool["function"].get("parameters") or {})}
    known = _numbers(text)
    lower = text.casefold()
    known |= {str(i) for i, month in enumerate(MONTHS, 1)
              if re.search(rf"\b{month[:3]}", lower)}
    stems = {w[:4] for w in words(text)}
    initials = "".join(w[0] for w in words(text))

    def check(value):
        """Return the first bad leaf in *value*."""
        if isinstance(value, dict):
            return next((b for b in map(check, value.values()) if b), None)
        if isinstance(value, list):
            return next((b for b in map(check, value) if b), None)
        # See note [1] in the docstring
        if value is None or isinstance(value, bool) \
                or str(value).casefold() in allowed or value == "":
            return None
        if isinstance(value, (int, float)):
            good = value == 0 or _number_known(abs(value), known)
            return None if good else str(value)
        # See note [2] in the docstring
        if re.fullmatch(r"[\d\s:T/.,+\-Z]+", value):
            parts = re.findall(r"\d+", value)
            good = all(int(p) == 0 or _number_known(p, known)
                       or p in lower for p in parts)
            return None if good else value
        if value.casefold() in lower:
            return None
        # See note [3] in the docstring
        tokens = words(value)
        hits = sum(t[:4] in stems or t in known
                   or (len(t) in (2, 3) and t in initials) for t in tokens)
        return None if tokens and hits * 2 >= len(tokens) else value

    return check(args)


def _choices(schema):
    """Yield all enum and default values below *schema*."""
    if isinstance(schema, dict):
        yield from (v for v in schema.get("enum") or []
                    if not isinstance(v, (dict, list)))
        if not isinstance(schema.get("default"), (dict, list, type(None))):
            yield schema["default"]
        for value in schema.values():
            yield from _choices(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from _choices(value)


def loops(text):
    """Return True if *text* repeats the same part many times."""
    return re.search(r"(.{12,}?)\1{3,}", text, re.S) is not None
