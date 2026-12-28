#!/usr/bin/env python3
"""Turn chat rows into training sequences for the v2 trainer.

The text comes from the chat template of the base model, so no new format is
taught. Each assistant turn is trained after the same prompt that the model
gets at inference time. Each sequence starts with the system prompt, the tools
and a user request.
"""
from __future__ import annotations

import json
import random
from collections import Counter

from scratchy_tools import SYSTEM_PROMPT

# Tokens that a template adds around one message (upper estimate).
MESSAGE_OVERHEAD = 16


def _sorted_keys(value):
    """Return *value* with all dictionary keys in alphabetical order."""
    if isinstance(value, dict):
        return {key: _sorted_keys(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_keys(item) for item in value]
    return value


def _ollama_property(prop):
    """Return one schema property as Ollama sends it to the template."""
    out = {}
    if prop.get("anyOf"):
        out["anyOf"] = [_ollama_property(item) for item in prop["anyOf"]]
    if prop.get("type"):
        kind = prop["type"]
        single = isinstance(kind, list) and len(kind) == 1
        out["type"] = kind[0] if single else kind
    if prop.get("items") is not None:
        out["items"] = _sorted_keys(prop["items"])
    if prop.get("description"):
        out["description"] = prop["description"]
    if prop.get("enum"):
        out["enum"] = _sorted_keys(prop["enum"])
    if prop.get("properties"):
        out["properties"] = {key: _ollama_property(item)
                             for key, item in prop["properties"].items()}
    if prop.get("required"):
        out["required"] = prop["required"]
    return out


def ollama_tool(tool):
    """Return *tool* with the fields and the key order that Ollama uses.

    Ollama parses each schema, drops the fields that it does not know and
    writes `required` before `properties`. The training text must be the same
    as the text that the installed model gets.
    """
    function = tool["function"]
    schema = function.get("parameters") or {}
    params = {"type": schema.get("type", "")}
    for key in ("$defs", "items"):
        if schema.get(key):
            params[key] = _sorted_keys(schema[key])
    if schema.get("required"):
        params["required"] = schema["required"]
    params["properties"] = {
        key: _ollama_property(prop)
        for key, prop in (schema.get("properties") or {}).items()}
    out = {"name": function["name"]}
    if function.get("description"):
        out["description"] = function["description"]
    out["parameters"] = params
    return {"type": "function", "function": out}


def clean_messages(messages, system=SYSTEM_PROMPT):
    """Return messages with only template fields and a system prompt first."""
    out = []
    for message in messages:
        item = {"role": message["role"],
                "content": message.get("content") or ""}
        if message.get("name"):
            item["name"] = message["name"]
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function", call)
            args = function.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            calls.append({"type": "function", "function": {
                "name": function["name"], "arguments": args}})
        if calls:
            item["tool_calls"] = calls
        out.append(item)
    if not out or out[0]["role"] != "system":
        out.insert(0, {"role": "system", "content": system})
    return out


class Encoder:
    """Encode chat rows with the chat template of one tokenizer."""

    def __init__(self, tokenizer, seq_len, template_kwargs=None,
                 max_sequences=8):
        """Keep the tokenizer, the length limit and the template options."""
        self.tok = tokenizer
        self.seq_len = seq_len
        self.kwargs = {"enable_thinking": False, **(template_kwargs or {})}
        self.max_sequences = max_sequences
        self.stats = Counter()

    def render(self, messages, tools, prompt=False):
        """Return the template text. *prompt* adds the assistant header."""
        return self.tok.apply_chat_template(
            messages, tools=tools or None, tokenize=False,
            add_generation_prompt=prompt, **self.kwargs)

    def ids(self, text):
        """Return the token ids of *text* with no extra special tokens."""
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def encode(self, messages, tools, targets):
        """Return the sequences that train the turns at indexes *targets*.

        [1] The reply is trained up to and including the end-of-turn token.
        [2] A turn goes in the current sequence only if that text is the start
            of its real prompt. Some templates change older turns (Qwen
            removes the empty thinking block). Then a new sequence starts, and
            the older turns are context without labels.
        """
        sequences, text = [], None
        for index in targets:
            prompt = self.render(messages[:index], tools, prompt=True)
            full = self.render(messages[:index + 1], tools)
            if not full.startswith(prompt):
                raise ValueError("the reply does not follow the prompt text")
            # See note [1] in the docstring
            reply = full[len(prompt):].rstrip()
            if not reply.endswith(self.tok.eos_token):
                raise ValueError("the reply has no end-of-turn token")
            # See note [2] in the docstring
            if text is None or not prompt.startswith(text):
                sequences.append(([], []))
                text = ""
            ids, labels = sequences[-1]
            context, answer = self.ids(prompt[len(text):]), self.ids(reply)
            ids += context + answer
            labels += [-100] * len(context) + answer
            text = prompt + reply
        return sequences

    def _window(self, messages, costs, head, targets, budget):
        """Return `(start, count)` for the first target, or ``None``.

        `start` is the first message after the system prompt and `count` is
        the number of targets that fit.

        [1] The nearest earlier block is necessary, because it has the tool
            results for this turn. More distant blocks can fill only half of
            the budget, so that later turns also fit.
        [2] A window that starts with an assistant turn also repeats the user
            request of that turn.
        """
        first = targets[0]
        start, used = None, 0
        total = head + costs[first]
        for index in range(first - 1, 0, -1):
            total += costs[index]
            role = messages[index]["role"]
            if role not in ("user", "assistant"):
                continue
            # See note [2] in the docstring
            request = _request(messages, index)
            if request is None:
                break
            size = total + (costs[request] if request != index else 0)
            # See note [1] in the docstring
            if size > (budget if start is None else budget // 2):
                break
            start, used = index, size
        if start is None:
            return None
        count = 1
        for previous, target in zip(targets, targets[1:]):
            used += sum(costs[previous + 1:target + 1])
            if used > budget:
                break
            count += 1
        return start, count

    def encode_row(self, row):
        """Return all sequences of one row as `(ids, labels)` pairs.

        [1] The window size uses estimated lengths. If the real length is
            above the limit, the window is made again with a smaller budget.
        """
        messages = clean_messages(row["messages"])
        tools = [ollama_tool(tool) for tool in row.get("tools") or []]
        targets = [i for i, m in enumerate(messages)
                   if m["role"] == "assistant"]
        if not targets:
            self.stats["rows_without_target"] += 1
            return []
        costs = [MESSAGE_OVERHEAD + len(self.ids(
            m["content"] + json.dumps(m.get("tool_calls") or "",
                                      ensure_ascii=False)))
                 for m in messages]
        head = len(self.ids(self.render(
            [messages[0], {"role": "user", "content": ""}], tools)))
        out = []
        while targets:
            budget = self.seq_len
            while True:
                window = self._window(messages, costs, head, targets, budget)
                if window is None:
                    self.stats["turns_skipped"] += 1
                    targets = targets[1:]
                    break
                start, count = window
                part = [messages[0]]
                if messages[start]["role"] != "user":
                    part.append(messages[_request(messages, start)])
                shift = len(part) - start
                part += messages[start:targets[count - 1] + 1]
                found = self.encode(
                    part, tools, [t + shift for t in targets[:count]])
                over = max(len(ids) for ids, _ in found) - self.seq_len
                # See note [1] in the docstring
                if over > 0:
                    budget -= over + MESSAGE_OVERHEAD
                    continue
                out += found
                self.stats["turns"] += count
                targets = targets[count:]
                break
        if self.max_sequences and len(out) > self.max_sequences:
            self.stats["sequences_dropped"] += len(out) - self.max_sequences
            step = len(out) / self.max_sequences
            out = [out[int(i * step)] for i in range(self.max_sequences)]
        self.stats["rows"] += 1
        self.stats["sequences"] += len(out)
        return out

    def encode_file(self, path):
        """Return the sequences of all rows in one JSONL file."""
        out = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    out += self.encode_row(json.loads(line))
        return out


def _request(messages, index):
    """Return the index of the last user message at or before *index*."""
    while index > 0:
        if messages[index]["role"] == "user":
            return index
        index -= 1
    return None


def make_batches(lengths, batch_tokens, rng=random):
    """Group sequence indexes into batches of similar length.

    The padded size of a batch is at most *batch_tokens*. A sequence that is
    longer than this limit gets its own batch.
    """
    order = list(range(len(lengths)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), 512):
        block = sorted(order[start:start + 512], key=lengths.__getitem__)
        batch = []
        for index in block:
            if batch and lengths[index] * (len(batch) + 1) > batch_tokens:
                batches.append(batch)
                batch = []
            batch.append(index)
        batches.append(batch)
    rng.shuffle(batches)
    return batches
