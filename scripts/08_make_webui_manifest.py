#!/usr/bin/env python3
"""Clean the Open WebUI chat export into a Scratchy manifest JSONL.

Steps: strip ``<details>`` / thinking blocks from assistant text, drop empty
assistant turns and identity-conflict pairs, scrub secrets, split long
assistant turns at paragraph boundaries, chunk chats to a ~5,000-char budget,
deduplicate rows, and split chats 90/5/5 by chat id with seed 42.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import TRUNC_SUFFIX, redact  # noqa: E402

DETAILS_RE = re.compile(r"<details\b[^>]*>.*?</details>", re.S | re.I)
THINK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.S | re.I)
IDENTITY_TERMS_RE = re.compile(
    r"qwen|alibaba|tongyi|通义|chatgpt|claude|gemini|llama|mistral",
    re.I,
)
IDENTITY_ASK_RE = re.compile(
    r"(?:\bwho\s+(?:are|made|created|built)\s+you\b)"
    r"|(?:\bwhat\s+(?:model|ai)\s+(?:are\s+you|is\s+this)\b)"
    r"|(?:\bwhich\s+model\b)"
    r"|(?:\bare\s+you\s+(?:qwen|chatgpt|claude|gemini|llama|mistral|gpt)\b)"
    r"|(?:\byour\s+(?:model|name|maker|creator)\b)",
    re.I,
)
VISION_CLAIM_RE = re.compile(
    r"\b(?:i can see (?:the |this |a )?(?:image|picture|photo|screenshot)"
    r"|i see (?:the |this |a )?(?:image|picture|photo|screenshot)"
    r"|(?:the|this) (?:image|picture|photo|screenshot) "
    r"(?:shows|depicts|displays|contains)"
    r"|(?:in|from|based on) (?:the|this) "
    r"(?:image|picture|photo|screenshot)"
    r"|looking at (?:the|this) (?:image|picture|photo|screenshot)"
    r"|(?:here is|the) extracted text)\b",
    re.I,
)
VISION_ASK_RE = re.compile(
    r"^\s*(?:please\s+)?(?:describe|explain|analy[sz]e|read|"
    r"extract(?: the)? text(?: from)?|tell me (?:what|about)|"
    r"what do you see|what is in|look at)\b"
    r"[^\n]{0,120}\b(?:image|picture|photo|screenshot|attached)\b"
    r"|\bcan you (?:describe|read|see|extract)\b[^\n]{0,80}"
    r"\b(?:image|picture|photo|screenshot)\b"
    r"|\b(?:the|this) (?:image|picture|photo|screenshot) "
    r"(?:attached|provided|above|below)\b",
    re.I,
)
CHUNK_BUDGET = 5000
LONG_ASSISTANT_CHARS = 6000


def strip_reasoning(text, stats):
    """Remove reasoning detail and think blocks from assistant text."""
    text, n = DETAILS_RE.subn("", text)
    stats["details_blocks_removed"] += n
    text, n = THINK_RE.subn("", text)
    stats["think_blocks_removed"] += n
    return text.strip()


def merge_adjacent_turns(messages):
    """Merge adjacent same-role messages and trim to user..assistant."""
    out = []
    for msg in messages:
        text = msg["content"]
        if not text.strip():
            continue
        if out and out[-1]["role"] == msg["role"]:
            out[-1]["content"] += "\n\n" + text
        else:
            out.append({"role": msg["role"], "content": text})
    while out and out[0]["role"] != "user":
        out.pop(0)
    while out and out[-1]["role"] != "assistant":
        out.pop()
    return out


def split_paragraphs(text, limit):
    """Split *text* into <= *limit* pieces at paragraph boundaries."""
    if len(text) <= limit:
        return [text]
    paragraphs = text.split("\n\n")
    parts = []
    current = ""
    for para in paragraphs:
        candidate = para if not current else current + "\n\n" + para
        if len(candidate) <= limit:
            current = candidate
            continue
        if current:
            parts.append(current)
            current = ""
        while len(para) > limit:
            cut = para.rfind("\n", 0, limit)
            if cut <= 0:
                cut = limit
            parts.append(para[:cut])
            para = para[cut:].lstrip("\n")
        current = para
    if current:
        parts.append(current)
    return parts or [text[:limit]]


def truncate_at_paragraph(text, limit):
    """Truncate *text* to *limit* chars, preferring a paragraph break."""
    if len(text) <= limit:
        return text
    budget = max(1, limit - len(TRUNC_SUFFIX))
    cut = text.rfind("\n\n", 0, budget)
    if cut < budget // 2:
        cut = text.rfind("\n", 0, budget)
    if cut <= 0:
        cut = budget
    return text[:cut].rstrip() + TRUNC_SUFFIX


def clean_chat(messages, stats):
    """Strip reasoning, drop identity-conflict pairs, and merge turns."""
    cleaned = []
    for msg in messages:
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        text = msg.get("content") or ""
        if not isinstance(text, str):
            continue
        if role == "assistant":
            text = strip_reasoning(text, stats)
            if not text:
                stats["empty_assistant_dropped"] += 1
                continue
        if text.strip():
            cleaned.append({"role": role, "content": text})
    cleaned = merge_adjacent_turns(cleaned)

    pairs = []
    for i in range(0, len(cleaned) - 1, 2):
        user = cleaned[i]
        assistant = cleaned[i + 1]
        if user["role"] != "user" or assistant["role"] != "assistant":
            continue
        ask = bool(IDENTITY_ASK_RE.search(user["content"]))
        claim = bool(IDENTITY_TERMS_RE.search(assistant["content"]))
        vision_ask = bool(VISION_ASK_RE.search(user["content"]))
        vision_claim = bool(VISION_CLAIM_RE.search(assistant["content"]))
        if ask or claim or vision_ask or vision_claim:
            stats["identity_pairs_dropped"] += 1 if (ask or claim) else 0
            if ask:
                stats["identity_user_asks_dropped"] += 1
            if claim:
                stats["identity_assistant_claims_dropped"] += 1
            if vision_ask or vision_claim:
                stats["vision_pairs_dropped"] += 1
                if vision_ask:
                    stats["vision_user_asks_dropped"] += 1
                if vision_claim:
                    stats["vision_assistant_claims_dropped"] += 1
            continue
        pairs.append((user["content"], assistant["content"]))
    return pairs


def build_chunks(pairs, stats):
    """Turn cleaned (user, assistant) pairs into <= budget message chunks."""
    pieces = []
    for user_text, assistant_text in pairs:
        if len(assistant_text) > LONG_ASSISTANT_CHARS:
            stats["long_assistant_split"] += 1
            parts = split_paragraphs(assistant_text, LONG_ASSISTANT_CHARS)
            for part in parts:
                pieces.append((user_text, part))
        else:
            pieces.append((user_text, assistant_text))

    chunks = []
    current = []
    current_len = 0
    for user_text, assistant_text in pieces:
        pair_len = len(user_text) + len(assistant_text)
        if pair_len > CHUNK_BUDGET:
            stats["pairs_truncated"] += 1
            user_budget = min(len(user_text), CHUNK_BUDGET // 3)
            if len(user_text) > user_budget:
                user_text = truncate_at_paragraph(user_text, user_budget)
            assistant_text = truncate_at_paragraph(
                assistant_text, CHUNK_BUDGET - len(user_text)
            )
            pair_len = len(user_text) + len(assistant_text)
        if current and current_len + pair_len > CHUNK_BUDGET:
            chunks.append(current)
            current = []
            current_len = 0
        current.append({"role": "user", "content": user_text})
        current.append({"role": "assistant", "content": assistant_text})
        current_len += pair_len
    if current:
        chunks.append(current)
    return chunks


def split_map(chat_ids, seed=42):
    """Return {chat_id: split} with deterministic 90/5/5 chat-id split."""
    ids = sorted(chat_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * 0.90)
    n_val_end = int(n * 0.95)
    mapping = {}
    for i, chat_id in enumerate(ids):
        if i < n_train:
            split = "train"
        elif i < n_val_end:
            split = "val"
        else:
            split = "test"
        mapping[chat_id] = split
    return mapping


def redact_pair(user_text, assistant_text, stats):
    """Scrub secrets from one pair and count hits."""
    clean = []
    for text in (user_text, assistant_text):
        new_text, hits = redact(text)
        if hits:
            stats["redaction_hits"] += hits
            stats["redaction_turns"] += 1
        clean.append(new_text)
    return clean[0], clean[1]


def main():
    """Parse arguments, clean the webui export, and write the manifest."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/chat/webui-dec2226.jsonl")
    ap.add_argument("--out", default="data/manifest/webui.jsonl")
    ap.add_argument("--report", default="reports/webui_manifest.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    in_path = pathlib.Path(args.input)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    rows = []
    seen = set()
    chat_ids = []
    split_sessions = {"train": set(), "val": set(), "test": set()}
    split_rows = Counter()
    chars_by_split = Counter()

    raw_chats = []
    with in_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                raw_chats.append(json.loads(line))
    stats["chats_processed"] = len(raw_chats)

    for chat in raw_chats:
        meta = chat.get("metadata") or {}
        chat_id = meta.get("id") or f"chat-{len(chat_ids)}"
        chat_ids.append(chat_id)
        pairs = clean_chat(chat.get("messages") or [], stats)
        pairs = [redact_pair(u, a, stats) for u, a in pairs]
        if not pairs:
            stats["chats_dropped_empty"] += 1
            continue
        chunks = build_chunks(pairs, stats)
        if not chunks:
            stats["chats_dropped_empty"] += 1
            continue
        stats["chats_kept"] += 1
        for n, chunk in enumerate(chunks):
            signature = json.dumps(chunk, ensure_ascii=False, sort_keys=True)
            if signature in seen:
                stats["duplicate_rows_dropped"] += 1
                continue
            seen.add(signature)
            row_meta = {
                "id": f"webui:{chat_id}:{n}",
                "session": chat_id,
                "source": "webui",
                "title": meta.get("title") or "",
            }
            rows.append({
                "messages": chunk,
                "metadata": row_meta,
                "_split": chat_id,
            })

    mapping = split_map(chat_ids, seed=args.seed)
    stats["chats_with_split"] = len(mapping)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            chat_id = row.pop("_split")
            split = mapping[chat_id]
            row["metadata"]["split"] = split
            row["split"] = split
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["rows"] += 1
            nchars = sum(len(m["content"]) for m in row["messages"])
            stats["chars"] += nchars
            split_rows[split] += 1
            chars_by_split[split] += nchars
            split_sessions[split].add(chat_id)

    stats["split_train_chats"] = len(split_sessions["train"])
    stats["split_val_chats"] = len(split_sessions["val"])
    stats["split_test_chats"] = len(split_sessions["test"])
    stats["split_train_rows"] = split_rows["train"]
    stats["split_val_rows"] = split_rows["val"]
    stats["split_test_rows"] = split_rows["test"]
    stats["split_train_chars"] = chars_by_split["train"]
    stats["split_val_chars"] = chars_by_split["val"]
    stats["split_test_chars"] = chars_by_split["test"]
    stats["overlap_train_val"] = len(
        split_sessions["train"] & split_sessions["val"]
    )
    stats["overlap_train_test"] = len(
        split_sessions["train"] & split_sessions["test"]
    )
    stats["overlap_val_test"] = len(
        split_sessions["val"] & split_sessions["test"]
    )

    report_path = pathlib.Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(dict(stats), indent=2, sort_keys=True))
    print(json.dumps(dict(stats), indent=2, sort_keys=True))
    print(f"wrote -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
