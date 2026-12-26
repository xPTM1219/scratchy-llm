#!/usr/bin/env python3
"""Extract chat messages from an Open WebUI SQLite database to JSONL.

The script reads the ``chat`` and ``chat_message`` tables, rebuilds each
chat's active conversation branch from ``current_message_id`` through the
``parent_id`` links, decodes the JSON ``content`` field, and writes one
JSON object per chat (``messages`` plus ``metadata``) as JSONL.

Notes:
    [1] Open WebUI stores a message id as ``<chat_id>-<uuid>`` while the
        ``parent_id`` and ``current_message_id`` columns hold the bare uuid.
    [2] When ``content`` is empty (for example while streaming), the visible
        text is taken from the ``message`` parts of the JSON ``output`` list.
"""
import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "models_files" / "webui-dec2226.db"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "chat"
    / "webui-dec2226.jsonl"
)


def decode_json(value):
    """Decode a JSON text column, returning ``None`` when it is empty/null."""
    if value is None:
        return None
    text = value.strip()
    if not text or text == "null":
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return value


def part_text(part_content):
    """Return plain text from an ``output`` part's content field."""
    if isinstance(part_content, str):
        return part_content
    if isinstance(part_content, list):
        chunks = []
        for item in part_content:
            if isinstance(item, dict):
                chunks.append(str(item.get("text", "")))
            elif isinstance(item, str):
                chunks.append(item)
        return "".join(chunks)
    if isinstance(part_content, dict):
        return str(part_content.get("text", ""))
    return ""


def final_output_text(output):
    """Join the ``message`` parts of a decoded ``output`` list."""
    # See note [2] in the docstring
    if not isinstance(output, list):
        return ""
    texts = [
        part_text(part.get("content"))
        for part in output
        if isinstance(part, dict) and part.get("type") == "message"
    ]
    return "\n\n".join(text for text in texts if text.strip())


def resolve_message_id(msgs, chat_id, message_id):
    """Resolve a bare uuid or full id to a key in ``msgs``."""
    # See note [1] in the docstring
    if not message_id:
        return None
    if message_id in msgs:
        return message_id
    full_id = f"{chat_id}-{message_id}"
    if full_id in msgs:
        return full_id
    return None


def active_branch(msgs, chat_id, current_message_id):
    """Return the chat messages on the active branch, root first."""
    start = resolve_message_id(msgs, chat_id, current_message_id)
    if start is None:
        # Fallback: take the newest message in the chat as the branch tip.
        chat_msgs = [m for m in msgs.values() if m["chat_id"] == chat_id]
        if not chat_msgs:
            return []
        start = max(chat_msgs, key=lambda m: m["created_at"] or 0)["id"]

    chain = []
    seen = set()
    cursor = start
    while cursor and cursor not in seen:
        seen.add(cursor)
        message = msgs.get(cursor)
        if message is None:
            break
        chain.append(message)
        cursor = resolve_message_id(msgs, chat_id, message["parent_id"])
    chain.reverse()
    return chain


def message_text(message):
    """Decode a message's visible text from ``content`` or ``output``."""
    content = decode_json(message["content"])
    if isinstance(content, str) and content.strip():
        return content
    output = decode_json(message["output"])
    return final_output_text(output)


def extract(db_path):
    """Read chats and active-branch messages from the SQLite database."""
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        chats = [
            dict(row) for row in connection.execute("SELECT * FROM chat")
        ]
        msgs = {
            row["id"]: dict(row)
            for row in connection.execute("SELECT * FROM chat_message")
        }
    finally:
        connection.close()

    records = []
    stats = Counter()
    for chat in chats:
        chat_meta = decode_json(chat.get("chat")) or {}
        metadata = {
            "id": chat["id"],
            "title": chat["title"],
            "user_id": chat["user_id"],
            "models": chat_meta.get("models", []),
            "created_at": chat["created_at"],
            "updated_at": chat["updated_at"],
            "source": Path(db_path).name,
        }
        messages = []
        branch = active_branch(msgs, chat["id"], chat["current_message_id"])
        stats["branch_messages"] += len(branch)
        for message in branch:
            role = message["role"]
            if role not in ("user", "assistant"):
                stats["skipped_role"] += 1
                continue
            text = message_text(message)
            if not text.strip():
                stats["skipped_empty"] += 1
                continue
            messages.append({"role": role, "content": text})
            stats[f"role_{role}"] += 1
        if messages:
            records.append({"messages": messages, "metadata": metadata})
            stats["chats"] += 1
        else:
            stats["empty_chats"] += 1
    stats["messages"] = sum(len(record["messages"]) for record in records)
    stats["total_messages_in_db"] = len(msgs)
    return records, stats


def main():
    """Parse arguments, run the extraction, and write the JSONL file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    records, stats = extract(args.db)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Wrote {stats['chats']} chats / {stats['messages']} messages "
          f"to {args.out}")
    print(f"Database messages: {stats['total_messages_in_db']}, "
          f"active branch: {stats['branch_messages']}, "
          f"skipped empty: {stats['skipped_empty']}, "
          f"skipped role: {stats['skipped_role']}, "
          f"empty chats: {stats['empty_chats']}")


if __name__ == "__main__":
    main()
