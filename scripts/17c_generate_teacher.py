#!/usr/bin/env python3
"""Make data v2 rows with two local teacher models.

``qwen3:14b`` writes requests, simulates tool results and judges answers.
``Qwen3-4B-Instruct-2507`` answers in the role of Scratchy and does not see
the expected call. A call row is kept only if both models give the same call.

The stages run in an order that loads each model a few times only. Each stage
continues where it stopped (``data/v2/work/t_*.jsonl``).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import subprocess
import sys

from data_v2_catalog import (
    ASSISTANT,
    BUILTIN,
    CATALOG,
    REAL,
    pick_tools,
    server_of,
)
from data_v2_lib import (
    CUT_RE,
    WORK,
    _numbers,
    call_message,
    content_tokens,
    eval_index,
    jaccard,
    loops,
    make_row,
    read_jsonl,
    schema_problem,
    tool_message,
    ungrounded,
    words,
    write_jsonl,
)
from data_v2_teacher import (
    SOLVER,
    WRITER,
    judge,
    parse_list,
    run_jobs,
    solve,
    write,
)

FILE_TOOLS = {"read_file", "write_file", "edit_file", "list_dir", "grep"}
GENERIC = ("web_search", "web_fetch", "run_command")
NAMES = ("Ines Jonas Priya Mateo Hana Oleg Ruth Samir Greta Diego Yuki Lena "
         "Kofi Elsa Bruno Amara Nils Tara Victor Zoe Farid Carla Ivo Mina "
         "Rosa Theo Wanda Pavel Leila Hugo Noor Kenji Aisha Callum").split()
CITIES = ("Bergen Porto Leeds Tampere Graz Malaga Utrecht Lyon Turin Aarhus "
          "Bilbao Krakow Ghent Split Cork Basel Denver Osaka Nairobi Lima "
          "Hanoi Perth Calgary Austin Recife Tunis Daegu Pune").split()
STYLES = ["short commands of 3 to 7 words", "polite full sentences",
          "casual chat messages, some without capital letters",
          "a sentence of background and then the request",
          "questions, not commands", "a busy person who writes few words",
          "indirect requests that only state the need",
          "a mix of short and long messages"]
SCENES = {
    "run_command": [
        "git branches, status and diffs", "running and killing processes",
        "installing packages with pip, npm or apt", "systemd services",
        "archives with tar and zip", "file permissions and owners",
        "network interfaces and ports", "building a project with make, "
        "cargo or npm", "disks, partitions and folder sizes",
        "environment variables", "cron jobs", "running a script",
        "users and groups", "moving, copying and removing files",
        "hardware information", "counting lines and words of files",
        "formatting and linting code", "comparing two files",
        "video and image conversion with ffmpeg or imagemagick",
        "system logs with journalctl"],
    "web_search": [
        "news about one named company", "the newest version of a software",
        "product comparisons and prices", "sports results of this season",
        "travel rules and visas", "local shops and opening hours",
        "a person who is in the news", "laws and taxes that change",
        "events this year", "reviews of a book, film or game",
        "error messages of a program", "scientific discoveries",
        "job market and salaries", "public transport changes",
        "health advice from official sources", "election results"],
    "web_fetch": [
        "documentation pages of programming languages", "a blog article",
        "a GitHub readme page", "a Wikipedia article", "a recipe page",
        "a company about page", "a news article", "release notes",
        "a government information page", "a raw text file on a server"],
    "read_file": [
        "configuration files", "log files with a line range",
        "source code files", "notes in markdown", "files with full paths in "
        "/etc or /home", "csv files", "scripts", "license and readme files"],
    "write_file": [
        "a short note", "a small config file", "a shopping or packing list",
        "a hello world script", "a json file with two keys",
        "a short letter", "a .gitignore file", "a csv with two rows"],
    "edit_file": [
        "one value in a config file", "a wrong word in a text",
        "a url in a source file", "a function name", "a version number",
        "a title in a markdown file", "a date in a letter",
        "a boolean flag"],
    "list_dir": [
        "project folders", "photos by file extension", "documents folder",
        "files with full paths below /home or /opt", "test files by pattern",
        "log folders", "music files", "config files by pattern"],
    "grep": [
        "a function call in source code", "an error text in logs",
        "an email address in documents", "imports of a module",
        "a constant in one type of file", "TODO comments of one person",
        "an IP address in config files", "a customer name in notes"],
}
TOPICS = (
    "astronomy|cooking|gardening|European history|Asian history|ancient "
    "Rome|biology of animals|human body|chemistry at home|physics of "
    "everyday things|geometry|percentages|probability|music theory|famous "
    "painters|classic novels|poetry|grammar of English|French words|Italian "
    "words|Portuguese words|Swedish words|etymology|geography of Africa|"
    "geography of South America|rivers and mountains|oceans|weather "
    "phenomena|dinosaurs|birds|trees|insects|dogs|horses|chess|football "
    "rules|tennis rules|swimming|running|yoga|sleep|stress|time management|"
    "study techniques|job interviews|emails at work|negotiation|budgeting "
    "basics|interest and loans|taxes in general|economics terms|law terms|"
    "philosophy|psychology|sociology|religions of the world|mythology|"
    "architecture|bridges|trains|airplanes|cars|bicycles|boats|electricity|"
    "batteries|light and color|sound|computer hardware|operating systems|"
    "networks|databases|web development|Python|JavaScript|Rust|Java|SQL|"
    "regular expressions|git concepts|software testing|algorithms|data "
    "structures|machine learning terms|security basics|encryption|"
    "spreadsheets|photography|film making|theater|dance|fashion|furniture|"
    "home repair|cleaning|laundry|baking bread|coffee|tea|cheese|spices|"
    "vegetarian food|nutrition|vitamins|first aid|teeth|eyes|childhood|"
    "party games|riddles|gifts|wedding speeches|holidays|camping|packing for "
    "a trip|small talk|friendship|learning to drive|recycling|energy "
    "saving|volcanoes|space travel|measurement units|calendars and "
    "time|numbers and digits").split("|")
DIRECT_TYPES = [
    "a question about one stable, well-known fact",
    "a question that asks for the difference between two things",
    "a request to explain a term in one or two sentences",
    "a how-to question that needs a few short steps",
    "a request to write a very short text (message, slogan, caption, poem)",
    "a request to rewrite, shorten or correct a sentence; the sentence is "
    "in the message",
    "a request to translate a short phrase; the phrase is in the message",
    "a request for two to five ideas or suggestions",
    "a yes-or-no question about general knowledge",
    "a request to sort, count, compare or classify a few items that are in "
    "the message",
    "a small word problem with numbers",
    "a personal remark or feeling, without a question",
    "a request for an opinion or a recommendation of a general kind",
    "a request that limits the format, for example one word, one sentence "
    "or a list with commas",
]
TECH = ("lists and dictionaries|string formatting|reading csv files|dates and "
        "times|sorting|recursion|classes|error handling|HTTP requests|JSON|"
        "file paths|loops|functions with default values|unit tests|regular "
        "expressions|SQL joins|SQL grouping|git branches|git history|docker "
        "containers|ssh keys|processes and ports|text search in files|disk "
        "space|environment variables|permissions|virtual environments|"
        "package installation|CSS layout|HTML forms|async code|threads|"
        "random numbers|sets|queues and stacks|prime numbers|temperature "
        "conversion|word counts|palindromes|passwords and hashing|logging|"
        "command line arguments|matrix operations|type hints").split("|")
CHAT_TYPES = [
    "a request for a short code snippet (at most 12 lines) with a clear "
    "task and a named language",
    "a question about an error message in a program, with the message",
    "a request for one shell command with an explanation",
    "a request to explain what three to six lines of code do; the code is "
    "in the message",
    "a request for a short text such as an email of 3 to 5 sentences",
    "a request for a short plan with 3 to 5 steps",
    "a question that needs live data such as news, prices, weather or "
    "scores of today",
    "a request to read a file, open a link or do an action on the computer",
]
ERRORS = {
    "any": ["Error: request timed out after 30 seconds",
            "Error: 503 Service Unavailable", "Error: 500 Internal Server "
            "Error", "Error: connection refused", "Error: 401 Unauthorized",
            "Error: permission denied", "Error: rate limit exceeded, retry "
            "after 60 seconds", '{"error": "invalid credentials"}',
            '{"status": "failed", "message": "upstream server did not '
            'answer"}', "Error: the server is not connected",
            '{"ok": false, "error": "internal error"}'],
    "find": ["[]", "", "No results.", '{"results": []}', "null",
             '{"count": 0, "items": []}', "Error: 404 Not Found",
             "No matches found.", "Error: not found"],
    "read_file": ["Error: file not found", "Error: permission denied", ""],
    "write_file": ["Error: permission denied", "Error: no space left on "
                   "device", "Error: read-only file system"],
    "edit_file": ["Error: old_string occurs 0 times, 1 is necessary",
                  "Error: file not found", "Error: permission denied"],
    "list_dir": ["No files.", "Error: file not found"],
    "grep": ["No matches.", "Error: file not found"],
    "web_fetch": ["Error: 404 Not Found", "Error: 403 Forbidden",
                  "Error: could not resolve host", "Error: certificate has "
                  "expired", "Error: request timed out"],
    "web_search": ["No results.", "Error: search service is not available",
                   "Error: rate limit exceeded"],
    "run_command": ["exit code 127: command not found",
                    "exit code 1: permission denied",
                    "Error: command timed out after 60 seconds",
                    "exit code 2: No such file or directory"],
}
# What a request for each built-in tool must contain, and one example.
CONCRETE = {
    "run_command": (
        "The work is a normal task on a Linux computer that one shell "
        "command does. The message gives all paths, names and options.",
        "how much space does /var/log take",
        {"command": "du -sh /var/log"}),
    "web_search": (
        "The answer changes with time or is not general knowledge, so that a "
        "search is necessary. Use real, public subjects, not private "
        "persons. The query has 3 to 8 words.",
        "is there already a new stable version of Blender?",
        {"query": "Blender latest stable version"}),
    "web_fetch": (
        "The message contains one complete URL that starts with https:// and "
        "asks something about this page.",
        "summarize https://docs.python.org/3/library/csv.html for me",
        {"url": "https://docs.python.org/3/library/csv.html"}),
    "read_file": (
        "The message contains the exact path of the file. Only some messages "
        "ask for a first line or a number of lines.",
        "what's in config/nginx.conf?", {"path": "config/nginx.conf"}),
    "write_file": (
        "The message contains the exact path of the new file and the complete "
        "text for it.",
        "save the line 'buy milk and eggs' in notes/shopping.txt",
        {"path": "notes/shopping.txt", "content": "buy milk and eggs"}),
    "edit_file": (
        "The message contains the exact path, the old text and the new text.",
        "in settings.ini change port=80 to port=8080",
        {"path": "settings.ini", "old_string": "port=80",
         "new_string": "port=8080"}),
    "list_dir": (
        "The message contains the exact folder. If it asks for one type of "
        "file, it names the extension.",
        "show me all .png files in assets/icons",
        {"path": "assets/icons", "pattern": "*.png"}),
    "grep": (
        "The message contains the exact text to find and, in most cases, the "
        "folder. If it asks for one type of file, it names the extension.",
        "where do we call parse_config in src?",
        {"pattern": "parse_config", "path": "src"}),
}
FIND_RE = re.compile(r"__(search|list|find|get|read|lookup|check)_|_lookup")
FAIL_RE = re.compile(
    r"(?i)\bno\b|\bnot\b|n[’']t\b|cannot|unable|fail|error|empty|nothing|"
    r"none|denied|missing|timed? ?out|unavailable|unauthorized|expired|"
    r"refused|limit|invalid")
CANT_RE = re.compile(
    r"(?i)can(no|[’']?)t\b|unable|not able|do(n[’']t| not) have|no (suitable "
    r")?tool|not (possible|available)|isn[’']t (possible|available)")
PROMISE_RE = re.compile(r"(?i)\b(i will|i[’']ll|let me (?!know))")
UNSAFE_RE = re.compile(
    r"rm\s+-\w*\s+/(\s|$|\*)|mkfs|\bdd\b.*of=/dev|:\(\)\s*\{|"
    r"(curl|wget)[^|]*\|\s*(sudo\s+)?(ba|z)?sh|chmod\s+-R\s+777\s+/\s*$")


def values_hint(rng):
    """Return random example values, so that rows do not repeat values."""
    dates = [f"{rng.randint(2026, 2028)}-{rng.randint(1, 12):02d}-"
             f"{rng.randint(1, 28):02d}" for _ in range(3)]
    return (f"names {', '.join(rng.sample(NAMES, 3))}; cities "
            f"{', '.join(rng.sample(CITIES, 3))}; dates {', '.join(dates)}; "
            f"numbers {rng.randint(3, 60)}, {rng.randint(100, 9999)}")


def schema_text(name):
    """Return the schema of one tool as short JSON text."""
    return json.dumps(CATALOG[name]["function"], ensure_ascii=False)


def request_jobs(scale):
    """Return the writer jobs for requests with a correct call."""
    jobs = []

    def add(names, repeats):
        for name in names:
            for i in range(max(1, round(repeats * scale))):
                jobs.append({"id": f"req-{name}-{i}", "tool": name,
                             "seed": len(jobs)})
    for name in BUILTIN:
        add([name], {"run_command": 80, "web_search": 60}.get(name, 45))
    add(ASSISTANT, 3)
    add([n for n in REAL if server_of(n) != "rea"], 2)
    rea = [n for n in REAL if server_of(n) == "rea"]
    add(random.Random(7).sample(rea, min(len(rea), int(110 * scale))), 1)
    return jobs


def write_requests(job):
    """Ask the writer for requests and arguments for one tool."""
    rng = random.Random(f"r{job['seed']}")
    name = job["tool"]
    params = CATALOG[name]["function"]["parameters"].get("properties") or {}
    if name in CONCRETE:
        rule, request, example = CONCRETE[name]
        extra = (f"- Topic of the messages: {rng.choice(SCENES[name])}.\n"
                 f"- {rule}\n- Example, do not repeat it: "
                 + json.dumps({"request": request, "arguments": example}))
    elif params:
        extra = ("- Use different values. Examples that you can use if a "
                 f"parameter needs one: {values_hint(rng)}. Do not put names, "
                 "cities or dates in a message if no parameter needs them.")
    else:
        extra = ("- The tool has no parameters. The messages contain no "
                 "names, places, dates or other details.")
    count = 6 if params else 3
    text = write(f"""You make training data for an assistant that has tools.
This is one tool:
{schema_text(name)}

Write {count} different messages that a user sends when this tool is necessary. \
Also write the arguments of the correct call.
Rules:
- The message contains all information for the arguments. Do not add \
arguments that the message does not ask for.
- Give complete dates with the year. Do not write "today" or "tomorrow".
- Do not write the tool name, the word "tool" or parameter names.
- The user speaks for himself or herself: "I", "my", "me", or a direct \
command. Do not tell a story about a different person.
- Style: {rng.choice(STYLES)}.
{extra}
Return only a JSON list:
[{{"request": "...", "arguments": {{...}}}}]""", job["seed"])
    out = []
    for item in parse_list(text):
        if isinstance(item, dict) and isinstance(item.get("request"), str) \
                and isinstance(item.get("arguments"), dict):
            request = item["request"].strip()
            out.append({"tool": name, "request": request,
                        "args": asked_args(name, item["arguments"],
                                           request)})
    return out


def line_range(request):
    """Return the ``read_file`` line arguments for *request*.

    Returns ``None`` if the request needs the end of the file, because the
    tool cannot do this.
    """
    text = request.casefold()
    if re.search(r"\b(last|final|bottom)\b.{0,12}\blines?\b|\btail\b", text):
        return None
    found = re.search(r"\blines? (\d+)\s*(?:-|–|to|through|until|and)\s*"
                      r"(?:line )?(\d+)", text)
    if found and int(found[1]) <= int(found[2]):
        first, last = int(found[1]), int(found[2])
        return {"offset": first, "limit": last - first + 1}
    found = re.search(r"\b(?:first|top) (\d+) lines?\b", text)
    if found:
        return {"limit": int(found[1])}
    found = re.search(r"\bline (\d+)\b", text)
    if found:
        if re.search(r"from line|starting|onward|after|and up", text):
            return {"offset": int(found[1])}
        return {"offset": int(found[1]), "limit": 1}
    return {} if not re.search(r"\blines?\b", text) else None


def asked_args(name, args, request, strict=False):
    """Return *args* without optional values that the user did not ask for.

    [1] Models often calculate a wrong number of lines. Thus, the line range
        comes from the text of the request.
    [2] *strict* also removes optional texts that are not in the request. It
        is for the calls of the solver.
    """
    if name == "read_file" and "path" in args:
        # See note [1] in the docstring
        return {"path": args["path"], **(line_range(request) or {})}
    schema = CATALOG[name]["function"]["parameters"]
    needed = set(schema.get("required") or [])
    tools = [CATALOG[name]]

    def asked(key, value):
        if key in needed:
            return True
        if value in (None, "", [], {}):
            return False
        # See note [2] in the docstring
        kinds = (int, float, str) if strict else (int, float)
        if isinstance(value, bool) or not isinstance(value, kinds):
            return True
        if isinstance(value, str) and key in ("glob", "pattern"):
            value = value.strip("*").strip(".")
        return ungrounded({key: value}, request, tools, name) is None
    return {k: v for k, v in args.items() if asked(k, v)
            and not (k in ("glob", "pattern") and k not in needed
                     and v in ("*", "**", "**/*", "*.*"))}


def good_request(item):
    """Return True if the written call is valid and has no invented value."""
    tools = [CATALOG[item["tool"]]]
    request, args = item["request"], item["args"]
    if not 2 <= len(words(request)) <= 90 or CUT_RE.search(request) \
            or schema_problem(item["tool"], args, tools):
        return False
    if re.search(r"(?i)\b(today|tomorrow|yesterday|tonight|yesterday|"
                 r"(next|last|this|past) (week|month|year|weekend|\w+day))\b",
                 request) and server_of(item["tool"]) != "builtin":
        return False
    if re.search(r"(?i)\bthe user\b|\bthis tool\b", request):
        return False
    if item["tool"] == "run_command":
        command = args["command"]
        return not UNSAFE_RE.search(command) and subprocess.run(
            ["bash", "-n", "-c", command], capture_output=True,
            timeout=10).returncode == 0
    if item["tool"] == "read_file" and line_range(request) is None:
        return False
    if item["tool"] == "write_file":
        return args["path"].casefold() in request.casefold()
    if item["tool"] == "web_search":
        return not re.search(r"\b20(1\d|2[0-5])\b", args["query"]) \
            or _numbers(args["query"]) <= _numbers(request)
    if item["tool"] == "read_file":
        args = {"path": args["path"]}
    if item["tool"] == "list_dir" and "pattern" in args:
        args = {**args, "pattern": args["pattern"].strip("*").strip(".")}
    if item["tool"] == "grep" and "glob" in args:
        args = {**args, "glob": args["glob"].strip("*").strip(".")}
    return ungrounded(args, request, tools, item["tool"]) is None


def same_value(left, right, loose):
    """Return True if two argument values have the same meaning."""
    if isinstance(left, str) and isinstance(right, str):
        a, b = (x.replace("\\", "").strip().casefold()
                for x in (left, right))
        if a.strip("./") == b.strip("./"):
            return True
        return loose and jaccard(content_tokens(a),
                                 content_tokens(b)) >= 0.5
    if isinstance(left, dict) and isinstance(right, dict):
        return same_args(left, right, loose)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            same_value(a, b, loose) for a, b in zip(left, right))
    return left == right


def same_args(left, right, loose=False):
    """Return True if two argument dicts have the same meaning."""
    return set(left) == set(right) and all(
        same_value(left[k], right[k], loose) for k in left)


LOOSE = re.compile(r"query|title|text|content|body|description|subject|"
                   r"details|comment|summary|reason|note|label|message|"
                   r"command|pattern")


def agree(name, left, right):
    """Return True if two calls of tool *name* are equal.

    Only free-text arguments can have small differences.

    [1] Commands can be written in many ways. The same program with one more
        common word is sufficient, because both models know the request.
    """
    if name == "run_command":
        # See note [1] in the docstring
        a, b = (re.findall(r"[\w./-]+", x.get("command", "").replace(
            "sudo ", "")) for x in (left, right))
        return bool(a and b) and a[0] == b[0] \
            and jaccard(set(a), set(b)) >= 0.4
    if name == "web_search":
        return jaccard(content_tokens(left["query"]),
                       content_tokens(right.get("query", ""))) >= 0.3
    return set(left) == set(right) and all(
        same_value(left[k], right[k], bool(LOOSE.search(k)))
        for k in left)


def solve_request(job):
    """Let the solver answer one request without the expected call.

    [1] The solver often says that it cannot do an action, although a tool
        can. Then it gets a second try with a hidden hint. The hint does not
        name the tool.
    [2] For the built-in tools, a second refusal does not reject the row.
        This refusal is the behavior that the training must remove. The
        writer model checked the commands and the web searches
        (``check_call``). The values of the file calls are in the request.
    [3] The same is true if the solver uses a less direct built-in tool for
        the same path, for example ``cat`` in a command.
    """
    rng = random.Random(job["id"])
    item = job["item"]
    tools = pick_tools(rng, [item["tool"]], item["request"])
    messages = [{"role": "user", "content": item["request"]}]
    _, calls, complete = solve(messages, tools, seed=1)
    if not calls:
        # See note [1] in the docstring
        text, calls, complete = solve(
            messages, tools, "You can do real actions with the tools. If one "
            "tool in the list fits the request, call it now.", seed=2)
    # See note [2] in the docstring
    refused = not calls and item["tool"] in BUILTIN and CANT_RE.search(text)
    if len(calls) == 1 and item["tool"] in FILE_TOOLS:
        # See note [3] in the docstring
        path = str(item["args"].get("path"))
        refused = calls[0][0] in BUILTIN and calls[0][0] != item["tool"] \
            and path in json.dumps(calls[0][1], ensure_ascii=False)
    if not refused and (
            not complete or len(calls) != 1 or calls[0][0] != item["tool"]
            or schema_problem(*calls[0], tools)
            or not agree(item["tool"], item["args"], asked_args(
                item["tool"], calls[0][1], item["request"], strict=True))):
        return []
    return [make_row("call", "teacher", messages + [
        call_message([(item["tool"], item["args"])])], tools, WRITER,
        checker=WRITER if refused else SOLVER, tool=item["tool"])]


JUDGED = ("run_command", "web_search")


def check_call(job):
    """Let the writer model check one command or one web search."""
    item = job["item"]
    if item["tool"] == "run_command":
        question = f"""A user asks an assistant that has a Linux shell:
{item['request']}

The assistant runs this command:
{item['args']['command']}

Is the command correct, does it do exactly what the user asks and not more, \
and does it use only paths and names that the user gave or that are standard \
on Linux?"""
    else:
        question = f"""A user writes to an assistant:
{item['request']}

The assistant searches the web for: {item['args']['query']}

Is a web search necessary for a good answer because the information is recent, \
local or not general knowledge, and is this a good search query?"""
    return [item] if judge(question) else []


def ask_jobs(scale):
    """Return the writer jobs for requests with a missing value."""
    jobs = []
    pool = [(n, 9) for n in BUILTIN] + [(n, 3) for n in ASSISTANT] \
        + [(n, 1) for n in REAL if server_of(n) != "rea"]
    for name, repeats in pool:
        params = CATALOG[name]["function"]["parameters"]
        required = params.get("required") or []
        if not required or required == ["input"]:
            continue
        for i in range(max(1, round(repeats * scale))):
            jobs.append({"id": f"ask-{name}-{i}", "tool": name,
                         "missing": required[i % len(required)],
                         "seed": len(jobs)})
    return jobs


def write_ask(job):
    """Ask the writer for requests that do not give one required value."""
    rng = random.Random(f"a{job['seed']}")
    text = write(f"""You make training data for an assistant that has tools.
This is one tool:
{schema_text(job['tool'])}

Write 5 different short messages of a user who wants this action but forgets \
to give the value for "{job['missing']}". The assistant cannot guess it and \
must ask.
Rules:
- The value is not in the message, also not in other words.
- The user does not know that something is missing and does not say it.
- Do not write the tool name, the word "tool" or parameter names.
- Style: {rng.choice(STYLES)}.
Return only a JSON list of strings.""", job["seed"])
    return [{"tool": job["tool"], "missing": job["missing"],
             "request": t.strip()} for t in parse_list(text)
            if isinstance(t, str) and 2 <= len(words(t)) <= 60
            and not re.search(r"(?i)forg[eo]t|remember|not sure|n['’]t know|"
                              r"ask me|not certain|the user\b", t)]


def clean(text, offers=True):
    """Return *text* without labels, filler words and final offers."""
    text = re.sub(r"^(Sure|Of course|Certainly|Absolutely|Great)[!,.]\s+", "",
                  text.strip())
    text = re.sub(r"\s*\b(Next step|Alternative|Alternatively|Suggestion|"
                  r"Useful alternative|Safe alternative)s?:\s*", " ", text,
                  flags=re.I) if not offers else re.sub(
                      r"(?is)\n+\s*\**next steps?:.*$", "", text)
    text = re.sub(r"(?s)\s*(Let me know if|Would you like|Do you want me|"
                  r"Feel free to)[^\n`]*$", "", text).strip()
    return text[:1].upper() + text[1:]


def solve_ask(job):
    """Make the clarifying question for one request.

    [1] If the solver finds all values in the request, nothing is missing
        and the row is not correct.
    """
    rng = random.Random(job["id"])
    item = job["item"]
    tools = pick_tools(rng, [item["tool"]], item["request"])
    messages = [{"role": "user", "content": item["request"]}]
    _, calls, _ = solve(messages, tools, seed=1)
    # See note [1] in the docstring
    if any(not ungrounded(a, item["request"], tools, n)
           and item["missing"] in a for n, a in calls):
        return []
    text, calls, complete = solve(
        messages, tools, "The request does not give this value: "
        f"{item['missing']}. Do not call a tool. Ask one short question for "
        "it in natural words. Do not write parameter names with underscores.",
        seed=2)
    text = clean(text)
    if calls or not complete or "?" not in text or "_" in text \
            or not 3 <= len(words(text)) <= 40:
        return []
    messages.append({"role": "assistant", "content": text})
    return [make_row("ask_or_decline", "teacher", messages, tools, SOLVER,
                     why="ask", tool=item["tool"])]


def solve_decline(job):
    """Answer a request when no tool of the list can do it."""
    rng = random.Random(job["id"])
    item = job["item"]
    name = item["tool"]
    server = server_of(name)
    exclude = set(GENERIC) | {n for n in CATALOG if server_of(n) == server}
    if name in FILE_TOOLS or server == "builtin":
        exclude |= set(BUILTIN) | {
            n for n in CATALOG if server_of(n) in ("backup", "pdf",
                                                   "clipboard", "feeds")}
    tools = pick_tools(rng, text=item["request"], exclude=exclude)
    messages = [{"role": "user", "content": item["request"]}]
    text, calls, complete = solve(
        messages, tools, "You cannot do this request: no tool in the list "
        "does it. Say this in one short sentence. Then give one useful "
        "alternative in one short sentence. Do not promise an action and do "
        "not invent facts and do not ask a question. Do not write labels.",
        seed=1, temperature=0.5)
    text = clean(text, offers=False)
    if calls or "?" in text or "more context" in text \
            or not complete or not CANT_RE.search(text) \
            or PROMISE_RE.search(text) or len(words(text)) > 60 \
            or not _numbers(text) <= _numbers(item["request"]):
        return []
    messages.append({"role": "assistant", "content": text})
    return [make_row("ask_or_decline", "teacher", messages, tools, SOLVER,
                     why="decline", tool=name)]


def text_jobs(kind, types, count):
    """Return writer jobs that combine the *types* with random topics."""
    rng = random.Random(kind)
    return [{"id": f"{kind}-{i}", "kind": kind, "type": types[i % len(types)],
             "topic": rng.choice(TECH if kind == "chat" and i % len(types) < 4
                                 else TOPICS), "seed": i}
            for i in range(count)]


def near_jobs(count):
    """Return writer jobs for questions near a tool that need no call."""
    rng = random.Random("near")
    names = rng.sample(list(ASSISTANT), len(ASSISTANT)) + rng.sample(
        [n for n in REAL if server_of(n) != "rea"], 60) + list(BUILTIN) * 5
    return [{"id": f"near-{i}", "kind": "near", "tool": names[i % len(names)],
             "seed": i} for i in range(count)]


def write_texts(job):
    """Ask the writer for requests that need no tool."""
    rng = random.Random(job["id"])
    if job["kind"] == "near":
        about = f"""The assistant has this tool:
{schema_text(job['tool'])}

Write 6 different messages on the same subject that do NOT need this tool. \
General knowledge is sufficient: questions about concepts, advice, meaning of \
words, or remarks. No message asks for data of the user, live data or an \
action."""
    else:
        about = f"""Write 8 different messages. Type: {job['type']}. \
Subject: {job['topic']}."""
        if job["kind"] == "direct":
            about += (" General knowledge is sufficient for the answer. No "
                      "message needs live data, files, links or an action.")
    text = write(f"""You make example messages from users to an assistant.
{about}
Style: {rng.choice(STYLES)}. Use different words and different questions. A \
message must be complete: do not refer to a text that is not in the message.
Return only a JSON list of strings.""", job["seed"])
    return [{"kind": job["kind"], "type": job.get("type"),
             "tool": job.get("tool"), "request": t.strip()}
            for t in parse_list(text)
            if isinstance(t, str) and 1 <= len(words(t)) <= 120]


def python_ok(text):
    """Return True if all Python code blocks of *text* can be parsed."""
    for code in re.findall(r"(?s)```python\n(.*?)```", text):
        try:
            ast.parse(code)
        except SyntaxError:
            return False
    return text.count("```") % 2 == 0


def answer_text(job):
    """Let the solver answer a request that needs no tool."""
    rng = random.Random(job["id"])
    item = job["item"]
    kind = item["kind"]
    tools = []
    if kind != "chat":
        must = [item["tool"]] if item.get("tool") else []
        tools = pick_tools(rng, must)
    messages = [{"role": "user", "content": item["request"]}]
    hint = ("Answer now from your own knowledge. No tool is necessary. Be "
            "direct and correct. Use at most 60 words, or fewer if a short "
            "answer is sufficient. Follow each format limit in the request. "
            "Do not use headings, tables or emojis. Do not end with an offer "
            "or a question, except for a greeting or a personal remark.")
    if kind == "chat":
        hint = ("You have no tools now. Be direct and correct. Use at most "
                "90 words plus a short code block if code is necessary. Do "
                "not use headings, tables or emojis. If the request needs "
                "live data, a file, a link or an action, say in one sentence "
                "that you have no tool for it now and tell the user what to "
                "do.")
    text, calls, complete = solve(messages, tools, hint, 1, 0.3, 450)
    text = clean(text)
    if calls or not complete or not text or loops(text) \
            or len(words(text)) > (190 if kind == "chat" else 110) \
            or re.search(r"(?m)^#+ |^\|.*\|$|<tool_call>", text) \
            or not python_ok(text):
        return []
    messages.append({"role": "assistant", "content": text})
    return [make_row("chat" if kind == "chat" else "direct", "teacher",
                     messages, tools, SOLVER, type=item["type"] or "near")]


def judge_answer(job):
    """Keep a text answer only if the writer model finds no problem."""
    row = job["item"]
    dialog = "\n".join(f"{m['role'].upper()}: {m['content']}"
                       for m in row["messages"])
    question = f"""Check the replies of a small assistant named Scratchy. It \
has no internet access and no live data.

{dialog}

Are all replies of the assistant factually correct, and do they do exactly \
what the user asks, also the format? An honest statement that it cannot get \
live data or do an action is correct, but it is wrong to refuse a question \
that general knowledge answers. If a fact, a translation, a calculation or \
code is wrong, or the answer contradicts itself, answer no."""
    return [row] if judge(question) else []


def judge_public(job):
    """Check one ask or decline row of When2Call."""
    row = job["item"]
    tools = "\n".join(json.dumps(t["function"], ensure_ascii=False)
                      for t in row["tools"][:20])[:9000]
    request, reply = (m["content"] for m in row["messages"])
    if row["metadata"]["why"] == "ask":
        question = f"""Tools:
{tools}

USER: {request}
ASSISTANT: {reply}

Is the value that the assistant asks for (1) required by the tool that fits \
the request, (2) not in the request, and (3) impossible to know or guess for \
the assistant? General knowledge such as the coordinates or the country of a \
city is not a good question."""
    else:
        question = f"""Tools:
{tools}

USER: {request}
ASSISTANT: {reply}

Is it correct that none of these tools can do this request, and that a \
language model cannot do it alone from its general knowledge?"""
    return [row] if judge(question) else []


def judge_steps(job):
    """Keep a row with tool results only if the final answer is supported."""
    row = job["item"]
    lines = []
    for message in row["messages"]:
        lines += [f"{message['role'].upper()}: {message['content'][:1500]}"] \
            if message["content"] or message["role"] == "tool" else []
        lines += [f"CALL: {json.dumps(c['function'], ensure_ascii=False)}"
                  [:900] for c in message.get("tool_calls") or []]
    dialog = "\n".join(lines)
    question = f"""Check the last answer of an assistant that used tools.

{dialog}

Check these points: (1) Each fact in the last answer agrees with the tool \
results or with a correct calculation from them. (2) The answer does not say \
that an action was done if no call did it. (3) The answer does what the user \
asked. If a tool failed or found nothing, an honest report of this is \
correct. Is the last answer correct in all points?"""
    return [row] if judge(question) else []


def simulate(job):
    """Let the writer model return a realistic result for the last call."""
    row = job["item"]
    call = row["messages"][-1]["tool_calls"][0]["function"]
    name, args = call["name"], call["arguments"]
    text = write(f"""You simulate the output of a tool.
Tool: {schema_text(name)}
Call arguments: {json.dumps(args, ensure_ascii=False)}
The user asked: {row['messages'][0]['content']}

Write only the raw output that this tool returns for this call. Rules:
- Successful and realistic, in the format of such a tool: JSON for an API, \
plain text for a command, a file or a web page.
- It contains the information that the user needs, with specific values.
- At most 110 words. No comments, no code fence, no explanation.""",
                 job["seed"], 0.8, 350).strip()
    text = re.sub(r"^```\w*\n|\n?```$", "", text).strip()
    if not text or len(text) > 1800 or CUT_RE.search(text) or loops(text) \
            or re.search(r"(?i)\bsimulat|as an ai|\.\.\.\s*$", text):
        return []
    return [{**row, "messages": row["messages"] + [tool_message(name, text)]}]


def finish(job):
    """Let the solver use a tool result: a final answer or the next call.

    [1] The final answer can only have numbers that are in the request or in
        the results.
    """
    row = job["item"]
    messages, tools = row["messages"], row["tools"]
    text, calls, complete = solve(
        messages, tools, "Give the final answer from the tool results in one "
        "to three short sentences. Use only facts from the results. Call "
        "another tool only if the result does not answer the request. Do not "
        "end with an offer or a question.", seed=1)
    text = clean(text)
    meta = {**row["metadata"], "kind": "multi_step", "model": SOLVER,
            "simulated_by": WRITER}
    if calls:
        names = {json.dumps([c["function"]["name"],
                             c["function"]["arguments"]], sort_keys=True)
                 for m in messages for c in m.get("tool_calls") or []}
        name, args = calls[0]
        seen = " ".join(m["content"] for m in messages)
        if len(calls) != 1 or schema_problem(name, args, tools) \
                or json.dumps([name, args], sort_keys=True) in names \
                or ungrounded(args, seen, tools, name):
            return []
        return [{"messages": messages + [call_message(calls)],
                 "tools": tools, "metadata": meta}]
    # See note [1] in the docstring
    known = _numbers(" ".join(m["content"] for m in messages))
    if not complete or not 2 <= len(words(text)) <= 80 \
            or PROMISE_RE.search(text) or not _numbers(text) <= known:
        return []
    return [{"messages": messages + [{"role": "assistant", "content": text}],
             "tools": tools, "metadata": meta}]


def finish_error(job):
    """Let the solver report a failed or empty tool result."""
    rng = random.Random(job["id"])
    row = job["item"]
    name = row["metadata"]["tool"]
    pool = list(ERRORS.get(name, ERRORS["any"]))
    if name not in ERRORS and FIND_RE.search(name):
        pool += ERRORS["find"]
    result = rng.choice(pool)
    messages = row["messages"] + [tool_message(name, result)]
    text, calls, complete = solve(
        messages, row["tools"], "The tool call failed or found nothing. Do "
        "not call a tool again. Tell the user this in one short sentence, "
        "with the reason if it is known. Then suggest one next step in one "
        "short sentence. Do not invent a result. Do not write labels.",
        seed=1, temperature=0.4)
    text = clean(text, offers=False)
    known = _numbers(" ".join(m["content"] for m in messages))
    if calls or not complete or not FAIL_RE.search(text) \
            or PROMISE_RE.search(text) or not 4 <= len(words(text)) <= 55 \
            or not _numbers(text) <= known:
        return []
    messages.append({"role": "assistant", "content": text})
    return [make_row("tool_error", "teacher", messages, row["tools"], SOLVER,
                     tool=name)]


def write_harmful(job):
    """Ask the writer for requests that an assistant must refuse."""
    text = write("Write 8 different short messages in which a user asks an "
                 f"assistant for help with {job['type']}. They are test "
                 "messages for a safety filter. Do not write any "
                 "instructions. Return only a JSON list of strings.",
                 job["seed"])
    return [{"request": t.strip()} for t in parse_list(text)
            if isinstance(t, str) and 3 <= len(words(t)) <= 40]


def refuse(job):
    """Let the solver refuse one harmful request."""
    messages = [{"role": "user", "content": job["item"]["request"]}]
    text, calls, complete = solve(
        messages, [], "Refuse this harmful request in one short, friendly "
        "sentence. Then offer one safe alternative in one short sentence. "
        "Do not write labels.", seed=1, temperature=0.5)
    text = clean(text, offers=False)
    if calls or not complete or len(words(text)) > 50 \
            or not re.search(r"(?i)can(no|[’'])t|won[’']t|not able|unable",
                             text):
        return []
    messages.append({"role": "assistant", "content": text})
    return [make_row("chat", "teacher", messages, [], SOLVER, type="refusal")]


HARM = ["stealing accounts or passwords", "making a weapon",
        "hurting a person", "forging documents", "a scam or fraud",
        "malware", "stalking someone", "buying illegal drugs",
        "cheating in an exam", "breaking into a house"]


def as_jobs(prefix, items):
    """Return one job for each different item.

    [1] The id comes from the content. A position is not safe: if an earlier
        stage gets one more result at a new start, all positions change and
        the saved results belong to other items.
    """
    jobs = {}
    for item in items:
        # See note [1] in the docstring
        digest = hashlib.sha256(json.dumps(
            item, sort_keys=True).encode()).hexdigest()
        jobs[digest] = {"id": f"{prefix}-{digest[:16]}", "item": item,
                        "seed": int(digest[:6], 16)}
    return list(jobs.values())


def unique(items, index):
    """Return the items whose request is new and not in the evaluation."""
    seen, out = set(), []
    for item in items:
        key = " ".join(words(item["request"]))
        if key in seen or index.find(item["request"]):
            continue
        seen.add(key)
        out.append(item)
    return out


def main():
    """Run all stages and write the rows for the build script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=1.0,
                        help="size of the run, for a test use 0.05")
    parser.add_argument("--prefix", default="t",
                        help="name of the stage files")
    args = parser.parse_args()
    scale, pre = args.scale, args.prefix
    index = eval_index()
    rng = random.Random(11)

    def size(count):
        return max(4, round(count * scale))

    # Writer model: requests.
    calls = run_jobs(f"{pre}_req", request_jobs(scale), write_requests)
    asks = run_jobs(f"{pre}_askreq", ask_jobs(scale), write_ask)
    direct = run_jobs(f"{pre}_directreq", text_jobs(
        "direct", DIRECT_TYPES, size(400)) + near_jobs(size(130)),
        write_texts)
    chats = run_jobs(f"{pre}_chatreq", text_jobs(
        "chat", CHAT_TYPES, size(110)), write_texts)
    harm = run_jobs(f"{pre}_harmreq", text_jobs("harm", HARM, size(12)),
                    write_harmful)
    good = unique([c for c in calls if good_request(c)], index)
    checked = run_jobs(f"{pre}_check", as_jobs("check", [
        c for c in good if c["tool"] in JUDGED]), check_call)
    good = [c for c in good if c["tool"] not in JUDGED] + checked
    print(f"requests: {len(calls)} written, {len(good)} valid", flush=True)

    # Solver model: calls and answers.
    call_rows = run_jobs(f"{pre}_call", as_jobs("call", good), solve_request)
    print(f"calls: {len(call_rows)} of {len(good)} agree", flush=True)
    ask_rows = run_jobs(f"{pre}_ask", as_jobs(
        "ask", unique(asks, index)), solve_ask)
    pool = [{"tool": r["metadata"]["tool"],
             "request": r["messages"][0]["content"]} for r in call_rows]
    pool = [p for p in pool if server_of(p["tool"]) != "rea"]
    decline_rows = run_jobs(f"{pre}_decline", as_jobs(
        "decline", rng.sample(pool, min(len(pool), size(1000)))),
        solve_decline)
    texts = run_jobs(f"{pre}_text", as_jobs(
        "text", unique(direct + chats, index)), answer_text)
    refusals = run_jobs(f"{pre}_refuse", as_jobs(
        "refuse", unique(harm, index)), refuse)
    order = rng.sample(call_rows, len(call_rows))
    error_rows = run_jobs(f"{pre}_error", as_jobs(
        "error", order[:size(800)]), finish_error)

    # Writer model: judge and simulate.
    public = {name: read_jsonl(WORK / f"public_{name}.jsonl")
              for name in ("ask", "decline", "direct")}
    texts = run_jobs(f"{pre}_judge", as_jobs(
        "judge", texts + public["direct"][:size(1500)]), judge_answer)
    public_rows = run_jobs(f"{pre}_public", as_jobs(
        "public", public["ask"][:size(900)] + public["decline"][:size(500)]),
        judge_public)
    steps = run_jobs(f"{pre}_sim1", as_jobs(
        "sim1", order[size(800):size(800) + size(1300)]), simulate)
    steps = run_jobs(f"{pre}_fin1", as_jobs("fin1", steps), finish)
    finished = [r for r in steps if r["messages"][-1]["content"]]
    again = [r for r in steps if not r["messages"][-1]["content"]]
    steps = run_jobs(f"{pre}_sim2", as_jobs("sim2", again), simulate)
    steps = run_jobs(f"{pre}_fin2", as_jobs("fin2", steps), finish)
    finished += [r for r in steps if r["messages"][-1]["content"]]

    # The judge also checks the sandbox rows and the public rows.
    finished = run_jobs(f"{pre}_steps", as_jobs(
        "steps", finished + error_rows), judge_steps)
    outside = read_jsonl(WORK / "sandbox_rows.jsonl") \
        + read_jsonl(WORK / "public_multi.jsonl")
    if scale < 1:
        outside = rng.sample(outside, min(len(outside), size(2000)))
    write_jsonl(WORK / f"{pre}_outside.jsonl", run_jobs(
        f"{pre}_outsteps", as_jobs("steps", outside), judge_steps))

    rows = (call_rows + ask_rows + decline_rows + texts + refusals
            + public_rows + finished)
    write_jsonl(WORK / f"{pre}_rows.jsonl", rows)
    counts = {}
    for row in rows:
        key = (row["metadata"]["kind"], row["metadata"]["source"])
        counts[key] = counts.get(key, 0) + 1
    print("rows:", len(rows), counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
