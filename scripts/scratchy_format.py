#!/usr/bin/env python3
"""Scratchy chat rendering and token/label segmentation.

The functions here mirror ``configs/scratchy_chat_template.jinja``: no
thinking block, no reasoning branch, optional Qwen3 tool block, and
segment-level trainable flags for assistant-only loss.
"""
from __future__ import annotations

import bisect
import json
import re

from scratchy_tools import SYSTEM_PROMPT

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def render_segments(messages, tools=None, add_generation_prompt=False):
    """Return a list of ``(text, trainable)`` segments for *messages*.

    Assistant content, tool-call text and the assistant ``<|im_end|>`` are
    trainable. System, user, tool-response text and the trailing newline
    after ``<|im_end|>`` are not. With *tools*, the Qwen3 ``# Tools`` block
    is rendered in the leading system message.
    """
    segments = []
    first_is_system = bool(messages) and messages[0].get("role") == "system"
    if tools:
        head = f"{IM_START}system\n"
        if first_is_system:
            sys_text = (messages[0].get("content") or "") + "\n\n"
        else:
            sys_text = SYSTEM_PROMPT + "\n\n"
        block = (
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query."
            "\n\nYou are provided with function signatures within "
            "<tools></tools> XML tags:\n<tools>"
        )
        for tool in tools:
            block += "\n" + json.dumps(tool, ensure_ascii=False)
        block += (
            "\n</tools>\n\nFor each function call, return a json object with "
            "function name and arguments within <tool_call></tool_call> XML "
            "tags:\n<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n'
            "</tool_call>" + IM_END + "\n"
        )
        segments.append((head + sys_text + block, False))
    else:
        if first_is_system:
            sys_text = messages[0].get("content") or ""
        else:
            sys_text = SYSTEM_PROMPT
        segments.append((f"{IM_START}system\n{sys_text}{IM_END}\n", False))

    for i, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            content = ""
        if role == "user" or (role == "system" and i != 0):
            segments.append(
                (f"{IM_START}{role}\n{content}{IM_END}\n", False)
            )
        elif role == "assistant":
            segments.append((f"{IM_START}assistant\n", False))
            segments.append((content, True))
            tool_calls = message.get("tool_calls") or []
            for j, tool_call in enumerate(tool_calls):
                if (j == 0 and content) or j > 0:
                    segments.append(("\n", True))
                function = tool_call.get("function", tool_call)
                name = function.get("name", "")
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    arg_text = arguments
                else:
                    arg_text = json.dumps(arguments, ensure_ascii=False)
                segments.append((
                    f'<tool_call>\n{{"name": "{name}", '
                    f'"arguments": {arg_text}}}\n</tool_call>',
                    True,
                ))
            segments.append((IM_END, True))
            segments.append(("\n", False))
        elif role == "tool":
            if i == 0 or messages[i - 1].get("role") != "tool":
                segments.append((f"{IM_START}user", False))
            segments.append(
                (f"\n<tool_response>\n{content}\n</tool_response>", False)
            )
            if i == len(messages) - 1 \
                    or messages[i + 1].get("role") != "tool":
                segments.append((f"{IM_END}\n", False))

    if add_generation_prompt:
        segments.append((f"{IM_START}assistant\n", False))
    return segments


def render_text(segments):
    """Join segment texts into one prompt string."""
    return "".join(text for text, _ in segments)


def render_messages(messages, tools=None, add_generation_prompt=False):
    """Render *messages* to the Scratchy template text."""
    return render_text(
        render_segments(messages, tools, add_generation_prompt)
    )


def tokenize_segments(tokenizer, segments):
    """Tokenize segments and return ``(input_ids, labels)``.

    Labels are token ids inside trainable segments and ``-100`` elsewhere.
    Tokenization runs on the full text so token boundaries match the chat
    template string exactly.
    """
    text = render_text(segments)
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids = list(encoded["input_ids"])
    offsets = encoded["offset_mapping"]
    spans = []
    pos = 0
    for seg_text, trainable in segments:
        end = pos + len(seg_text)
        if trainable and end > pos:
            if spans and spans[-1][1] == pos:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((pos, end))
        pos = end
    starts = [s for s, _ in spans]
    labels = []
    for idx_tok, (tok_start, tok_end) in enumerate(offsets):
        label = -100
        if spans and tok_start < tok_end:
            idx = bisect.bisect_right(starts, tok_start) - 1
            if idx >= 0:
                span_start, span_end = spans[idx]
                if span_start <= tok_start and tok_end <= span_end:
                    label = input_ids[idx_tok]
        labels.append(label)
    return input_ids, labels


def encode_row(tokenizer, row):
    """Encode one dataset row into ``(input_ids, labels)``."""
    segments = render_segments(
        row["messages"],
        tools=row.get("tools") or None,
        add_generation_prompt=False,
    )
    return tokenize_segments(tokenizer, segments)


def count_tokens(tokenizer, row):
    """Return the exact token count of the rendered row."""
    input_ids, _ = encode_row(tokenizer, row)
    return len(input_ids)


def parse_tool_calls(text):
    """Parse ``<tool_call>`` blocks into ``[(name, arguments, raw), ...]``.

    A malformed block returns an entry with ``name=None`` and the parse
    error in the raw field, so callers can report it.
    """
    calls = []
    for match in TOOL_CALL_RE.finditer(text):
        raw = match.group(1)
        try:
            obj = json.loads(raw)
        except ValueError as exc:
            calls.append((None, None, f"invalid JSON: {exc}"))
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            calls.append((None, None, "missing name"))
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError as exc:
                calls.append((None, None, f"invalid arguments JSON: {exc}"))
                continue
        if not isinstance(args, dict):
            calls.append((None, None, "arguments is not an object"))
            continue
        calls.append((obj["name"], args, raw))
    return calls


def strip_tool_call_blocks(text):
    """Remove all ``<tool_call>`` blocks from *text*."""
    return TOOL_CALL_RE.sub("", text).strip()
