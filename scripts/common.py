#!/usr/bin/env python3
"""Shared helpers for the sm-llm data pipeline.

Includes secret scrubbing, text truncation, turn merging, and session chunking
to the manifest format used by the finetune-data-prep skill.
"""
import json
import re

TOOL_LIMIT = 1000
CHUNK_BUDGET = 12000
TRUNC_SUFFIX = " …[truncated]"

# Patterns from the plan section 4.1 (secrets to redact).
_PATTERNS = [
    # Private key blocks (multi-line).
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
        re.DOTALL,
    ),
    # Provider API tokens.
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # Long hex/base64 values next to key/token/secret/password.
    re.compile(
        r"(?i)(\b(?:api[_-]?)?(?:key|token|secret|password)\b[\"']?\s*[:=]\s*[\"']?)"
        r"([A-Za-z0-9/+_=-]{20,})"
    ),
]


def redact(text):
    """Replace secrets in *text* with ``<redacted>``.

    Returns a ``(clean_text, hits)`` tuple, where *hits* is the number of
    replacements made.
    """
    hits = 0
    for i, pat in enumerate(_PATTERNS):
        if i == len(_PATTERNS) - 1:
            # Labeled secret pattern: keep the label, replace the value.
            def _sub(m):
                return m.group(1) + "<redacted>"
            text, n = pat.subn(_sub, text)
        else:
            text, n = pat.subn("<redacted>", text)
        hits += n
    return text, hits


def cap_text(text, limit):
    """Truncate *text* to *limit* chars, appending the truncation marker."""
    if len(text) <= limit:
        return text
    cut = max(0, limit - len(TRUNC_SUFFIX))
    return text[:cut] + TRUNC_SUFFIX


def merge_adjacent(turns):
    """Merge adjacent turns with the same role using a blank line join.

    *turns* is a list of ``{"role", "content"}`` dicts. Empty contents are
    dropped. Leading assistant turns and trailing user turns are trimmed so
    the conversation starts with ``user`` and ends with ``assistant``.
    """
    out = []
    for t in turns:
        text = t["content"]
        if not text or not text.strip():
            continue
        if out and out[-1]["role"] == t["role"]:
            out[-1]["content"] += "\n\n" + text
        else:
            out.append({"role": t["role"], "content": text})
    while out and out[0]["role"] != "user":
        out.pop(0)
    while out and out[-1]["role"] != "assistant":
        out.pop()
    return out


def chunk_turns(turns, budget=CHUNK_BUDGET):
    """Split alternating turns into chunks of at most *budget* chars.

    Every chunk starts with a ``user`` turn and ends with an ``assistant``
    turn. Turns are paired as (user, assistant) and packed greedily; a pair
    that alone exceeds the budget is truncated to fit.
    """
    pairs = []
    for i in range(0, len(turns) - 1, 2):
        u = turns[i]
        a = turns[i + 1]
        if u["role"] != "user" or a["role"] != "assistant":
            continue
        user_text = cap_text(u["content"], budget)
        asst_text = cap_text(a["content"], budget)
        if len(user_text) + len(asst_text) > budget:
            # Give the user turn at most two thirds so the assistant reply
            # still has room to be represented.
            max_user = budget * 2 // 3
            if len(user_text) > max_user:
                user_text = cap_text(user_text, max_user)
            asst_text = cap_text(asst_text, budget - len(user_text))
        pairs.append((user_text, asst_text))

    chunks = []
    cur = []
    cur_len = 0
    for pair in pairs:
        pair_len = len(pair[0]) + len(pair[1])
        if cur and cur_len + pair_len > budget:
            chunks.append(cur)
            cur = []
            cur_len = 0
        if cur_len + pair_len <= budget or not cur:
            cur.append({"role": "user", "content": pair[0]})
            cur.append({"role": "assistant", "content": pair[1]})
            cur_len += pair_len
    if cur:
        chunks.append(cur)
    return chunks


def write_manifest_row(fh, messages, metadata, split=None):
    """Write one manifest row as a JSONL line.

    *messages* is the list of role/content turns, *metadata* the passthrough
    metadata dict, and *split* an optional split name.
    """
    row = {"messages": messages, "metadata": metadata}
    if split:
        row["split"] = split
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
