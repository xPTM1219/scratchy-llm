#!/usr/bin/env python3
"""Ollama client and resumable job runner for the data v2 teachers."""
from __future__ import annotations

import concurrent.futures as futures
import json
import os
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

from data_v2_lib import WORK, read_jsonl
from scratchy_tools import SYSTEM_PROMPT

HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1:11500")
HOST = HOST if "://" in HOST else f"http://{HOST}"
WRITER = "qwen3:14b"        # writes requests, simulates tools, judges
SOLVER = "qwen3-4b-2507"    # Qwen3-4B-Instruct-2507: answers as Scratchy
CONTEXT = {WRITER: 4096, SOLVER: 6144}


def chat(model, messages, tools=None, seed=0, temperature=0.0, limit=500):
    """Send one chat request.

    Returns ``(text, calls, complete)``. *calls* has ``(name, arguments)``
    pairs. *complete* is False if the reply reached the token limit.
    """
    body = {"model": model, "messages": messages, "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": temperature, "seed": seed,
                        "num_predict": limit, "num_ctx": CONTEXT[model]}}
    if tools:
        body["tools"] = tools
    if model == WRITER:
        body["think"] = False
    request = urllib.request.Request(
        f"{HOST}/api/chat", json.dumps(body).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as reply:
        data = json.load(reply)
    message = data["message"]
    calls = [(c["function"]["name"], c["function"].get("arguments") or {})
             for c in message.get("tool_calls") or []]
    text = re.sub(r"(?s)<think>.*?</think>", "", message.get("content") or "")
    return text.strip(), calls, data.get("done_reason") != "length"


def solve(messages, tools, hint="", seed=0, temperature=0.0, limit=400):
    """Return the reply of the solver model in the role of Scratchy.

    *hint* is an extra instruction. It is not a part of the training row.
    """
    system = SYSTEM_PROMPT + (f"\n\n{hint}" if hint else "")
    return chat(SOLVER, [{"role": "system", "content": system}, *messages],
                tools, seed, temperature, limit)


def write(prompt, seed=0, temperature=0.9, limit=900):
    """Return the text that the writer model makes for *prompt*."""
    return chat(WRITER, [{"role": "user", "content": prompt}], None, seed,
                temperature, limit)[0]


def judge(question, seed=0):
    """Return True if the writer model answers *question* with yes."""
    text = chat(WRITER, [{"role": "user", "content": question
                          + "\n\nAnswer with one word: yes or no."}],
                None, seed, 0.0, 6)[0]
    return text.strip().lower().startswith("yes")


def parse_list(text):
    """Return the items of the first JSON list in *text*.

    [1] A list that was cut at the token limit gives its complete items.
    """
    start = text.find("[")
    if start < 0:
        return []
    decoder, index, out = json.JSONDecoder(), start + 1, []
    # See note [1] in the docstring
    while index < len(text):
        while index < len(text) and text[index] in " \t\r\n,":
            index += 1
        try:
            item, index = decoder.raw_decode(text, index)
        except ValueError:
            break
        out.append(item)
    return out


def run_jobs(stage, jobs, work, workers=8):
    """Run *work* for each job and return the results in the job order.

    [1] Each job is a dict with a unique ``id``. *work* returns a list of
        dicts. Results go to ``work/<stage>.jsonl`` at once, so that a new
        start continues where the last one stopped.
    [2] One failed request does not stop the stage. It is tried again at the
        next start. If the server does not answer, the stage stops.
    [3] All exceptions are caught here. If one leaves the loop, the pool
        still runs all other jobs, but their results are lost.
    """
    path = WORK / f"{stage}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    # See note [1] in the docstring
    done = {r["id"]: r["out"] for r in read_jsonl(path)}
    todo = [j for j in jobs if j["id"] not in done]
    lock, start, count, failed = threading.Lock(), time.time(), 0, 0
    print(f"[{stage}] {len(jobs)} jobs, {len(todo)} to do", flush=True)
    with path.open("a", encoding="utf-8") as handle, \
            futures.ThreadPoolExecutor(workers) as pool:
        running = {pool.submit(work, job): job for job in todo}
        for future in futures.as_completed(running):
            job = running[future]
            try:
                out = future.result()
            except Exception as exc:
                # See note [3] in the docstring
                if isinstance(exc, urllib.error.URLError) \
                        and not isinstance(exc, urllib.error.HTTPError):
                    pool.shutdown(cancel_futures=True)
                    raise
                # See note [2] in the docstring
                failed += 1
                if failed < 6:
                    traceback.print_exception(exc)
                    print(f"[{stage}] failed: {job['id']}", file=sys.stderr,
                          flush=True)
                continue
            with lock:
                done[job["id"]] = out
                handle.write(json.dumps({"id": job["id"], "out": out},
                                        ensure_ascii=False) + "\n")
                handle.flush()
                count += 1
                if count % 250 == 0:
                    rate = count / (time.time() - start)
                    print(f"[{stage}] {count}/{len(todo)} "
                          f"{rate * 60:.0f}/min", flush=True)
    kept = sum(bool(done.get(j["id"])) for j in jobs)
    print(f"[{stage}] done in {time.time() - start:.0f}s, "
          f"{kept} jobs with output, {failed} failed", flush=True)
    return [item for job in jobs for item in done.get(job["id"], [])]
