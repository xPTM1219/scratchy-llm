#!/usr/bin/env python3
"""Make multi-step file tasks that a teacher solves in a real sandbox.

Each task has random files and a checker. The teacher calls the file tools,
the calls run in a temporary folder, and a row is kept only if the checker
accepts the final answer and the final files. The task types are not the
types of the evaluation (``14a_build_eval_cases.multi_step_cases``).

Writes ``data/v2/work/sandbox.jsonl`` (results) and ``sandbox_rows.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tempfile

from data_v2_catalog import pick_tools
from data_v2_lib import (
    WORK,
    call_message,
    make_row,
    schema_problem,
    tool_message,
    words,
    write_jsonl,
)
from data_v2_teacher import SOLVER, chat, run_jobs, solve
from eval_v2_lib import Sandbox

FILE_TOOLS = ["read_file", "write_file", "edit_file", "list_dir", "grep"]
MAX_TURNS = 8
HINT = ("You work in a folder on the computer of the user. Paths are "
        "relative to this folder. All necessary information is in these "
        "files. If you do not know the path, start with list_dir on '.' or "
        "with grep. Use the file tools until the task is complete. Do not "
        "ask for more information and do not guess. Do not write a text "
        "before a tool call. Read a file before you change it. When you "
        "remove a line, also remove its line break. At the end, answer in "
        "one or two short sentences.")
FIRST = ("Ines Jonas Priya Mateo Hana Oleg Ruth Samir Greta Diego Yuki Lena "
         "Kofi Elsa Bruno Amara Nils Tara Victor Zoe Farid Carla Ivo Mina "
         "Rosa Theo Wanda Pavel Leila Hugo").split()
LAST = ("Okafor Lindqvist Moreau Tanaka Alvarez Novotny Haddad Bishop Keller "
        "Rossi Dvorak Mbeki Larsen Pereira Quinn Sato Vogel Yilmaz Zhang "
        "Costa").split()
PLACES = ("Bergen Porto Leeds Tampere Graz Malaga Utrecht Lyon Turin Aarhus "
          "Bilbao Krakow Ghent Split Cork Basel").split()
GOODS = ("kettle blanket candle notebook backpack lantern scarf bottle clock "
         "pillow basket ladder teapot mirror radio umbrella hammer "
         "stool").split()
TOPICS = ("harbor falcon maple comet walnut ember glacier orchid beacon "
          "saffron cobalt meadow quartz tundra willow zephyr").split()
FOLDERS = "project workspace archive office team store lab studio".split()
NOISE = {
    "about.md": ["This folder contains shared documents.\n",
                 "# About\nMaintained by the office.\n"],
    "misc/links.txt": ["https://example.org\nhttps://example.net\n"],
    "misc/ideas.txt": ["paint the wall\nbuy a new chair\n"],
    "tmp/cache.txt": ["0\n", "empty\n"],
    "tools/run.sh": ["#!/bin/sh\necho ready\n"],
    "LICENSE": ["All rights reserved.\n"],
}


class Task:
    """One task: a request, the start files and the expected result."""

    def __init__(self, family, prompts, files, answer=None, final=None,
                 wrong=None, kind="multi_step", hint=""):
        """Keep the values.

        *answer* is a list of patterns that must all occur in the reply, and
        no pattern of *wrong* can occur. *final* maps a path to the expected
        text, or to a function that checks the text. *hint* is an extra
        instruction for the teacher.
        """
        self.family, self.prompts, self.files = family, prompts, files
        self.answer, self.final = answer or [], final or {}
        self.wrong, self.kind = wrong or [], kind
        self.hint = f"{HINT} {hint}".strip()

    def problem(self, reply, sandbox):
        """Return the first problem of the final state, or ``None``."""
        for pattern in self.answer:
            if not re.search(pattern, reply, re.I):
                return f"answer without {pattern}"
        for pattern in self.wrong:
            if re.search(pattern, reply, re.I):
                return f"answer with {pattern}"
        for name, want in self.final.items():
            path = sandbox.root / name
            if not path.is_file():
                return f"no file {name}"
            text = path.read_text(encoding="utf-8")
            good = want(text) if callable(want) else \
                text.rstrip() == want.rstrip()
            if not good:
                return f"wrong text in {name}"
        # Files that are not a part of the task must stay the same.
        for name, text in self.files.items():
            path = sandbox.root / name
            if name not in self.final and (
                    not path.is_file()
                    or path.read_text(encoding="utf-8") != text):
                return f"changed {name}"
        return None


def lit(value):
    """Return a pattern that matches *value* as a complete word."""
    text = re.escape(str(value))
    if isinstance(value, int) and value >= 1000:
        text = f"(?:{value}|{value:,})"
    return rf"(?<![\w.]){text}(?!\w|\.\d)"


def person(rng):
    """Return a random full name."""
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def day(rng):
    """Return a random date in ISO format."""
    return (f"{rng.randint(2026, 2028)}-{rng.randint(1, 12):02d}-"
            f"{rng.randint(1, 28):02d}")


def csv_sum(rng):
    """Add the values of one CSV column."""
    items = rng.sample(GOODS, rng.randint(3, 5))
    values = [rng.randint(2, 40) for _ in items]
    path = f"{rng.choice(FOLDERS)}/stock.csv"
    text = "item,units\n" + "".join(
        f"{i},{v}\n" for i, v in zip(items, values))
    return Task("csv_sum", [
        f"How many units are there in total in {path}?",
        f"Add up the units column of {path} for me.",
        "Somewhere here is a stock.csv. What do all the units add up to?"],
        {path: text}, [lit(sum(values))])


def csv_extreme(rng):
    """Find the row with the highest or the lowest value."""
    items = rng.sample(GOODS, rng.randint(4, 7))
    values = rng.sample(range(5, 400), len(items))
    high = rng.random() < 0.5
    best = items[values.index(max(values) if high else min(values))]
    path = f"sales/{rng.choice(TOPICS)}.csv"
    side = ("best", "most") if high else ("worst", "fewest")
    text = "product,sold\n" + "".join(
        f"{i},{v}\n" for i, v in zip(items, values))
    return Task("csv_extreme", [
        f"Which product sold {side[0]} according to {path}?",
        f"Open {path} and name the product with the {side[1]} sales.",
        f"I need the {side[0]} seller. The numbers are in the sales folder."],
        {path: text}, [lit(best)])


def csv_lookup(rng):
    """Find one field of a person in a table."""
    people = [person(rng) for _ in range(5)]
    places = rng.sample(PLACES, 5)
    exts = rng.sample(range(100, 999), 5)
    pick = rng.randrange(5)
    text = "name,office,extension\n" + "".join(
        f"{p},{o},{e}\n" for p, o, e in zip(people, places, exts))
    return Task("csv_lookup", [
        f"What is the phone extension of {people[pick]} in our staff file?",
        f"Which extension does hr/staff.csv give for {people[pick]}?",
        f"Look up {people[pick]} in the staff table. I need the extension."],
        {"hr/staff.csv": text}, [lit(exts[pick])])


def owner_of_task(rng):
    """Find who is responsible for one item of a plan."""
    jobs = rng.sample(["the banner", "the catering", "the sound system",
                       "the invitations", "the parking plan",
                       "the first aid kit", "the photo booth"], 4)
    people = rng.sample(FIRST, 4)
    pick = rng.randrange(4)
    text = "# Plan\n\n" + "".join(
        f"- {p} takes care of {j}\n" for p, j in zip(people, jobs))
    path = f"events/{rng.choice(TOPICS)}/plan.md"
    return Task("owner_of_task", [
        f"Who takes care of {jobs[pick]}? It should be in the event plan.",
        f"Check the plan under events. Who is responsible for {jobs[pick]}?",
        f"Read {path} and tell me who does {jobs[pick]}."],
        {path: text}, [lit(people[pick])])


def follow_pointer(rng):
    """Follow a reference from one document to a second one."""
    code = f"{rng.choice('ABCDEFGH')}{rng.randint(100, 999)}"
    topic = rng.choice(TOPICS)
    folder = rng.choice(["manuals", "guides", "handbook"])
    return Task("follow_pointer", [
        f"What is the door code for the {topic} building? Start with "
        "start-here.md.",
        f"start-here.md explains where the {topic} door code is written. "
        "Find the code.",
        f"I need the entry code of {topic}. Follow start-here.md."],
        {"start-here.md": f"# Start\nCodes are in {folder}/{topic}.md\n",
         f"{folder}/{topic}.md": f"# {topic.title()}\nFloor: 2\n"
                                 f"Door code: {code}\n",
         f"{folder}/other.md": "# Other\nDoor code: X000\n"},
        [lit(code)])


def two_tables(rng):
    """Join two files: an order number gives a customer, then a city."""
    ids = rng.sample(range(11, 99), 4)
    people = [person(rng) for _ in ids]
    places = rng.sample(PLACES, 4)
    orders = rng.sample(range(5000, 9999), 4)
    pick = rng.randrange(4)
    return Task("two_tables", [
        f"To which city does order {orders[pick]} go? Use the csv files.",
        f"Find the customer of order {orders[pick]} in the order file and "
        "tell me the city.",
        f"Where does the customer of order {orders[pick]} live? See "
        "orders.csv and customers.csv."],
        {"orders.csv": "order,customer_id\n" + "".join(
            f"{o},{i}\n" for o, i in zip(orders, ids)),
         "customers.csv": "id,name,city\n" + "".join(
             f"{i},{p},{c}\n" for i, p, c in zip(ids, people, places))},
        [lit(places[pick])])


def money_left(rng):
    """Subtract the expenses from a budget in a second file."""
    total = rng.randrange(300, 900, 50)
    spent = [rng.randrange(10, 90, 5) for _ in range(3)]
    names = rng.sample(["paint", "wood", "screws", "lamps", "carpet"], 3)
    return Task("money_left", [
        "How much money is left according to the files in the renovation "
        "folder?",
        "Compare renovation/budget.txt with renovation/expenses.txt. How "
        "much can I still spend?",
        "Take the budget minus all expenses in the renovation folder. What "
        "is the rest?"],
        {"renovation/budget.txt": f"Total budget: {total}\n",
         "renovation/expenses.txt": "".join(
             f"{n}: {s}\n" for n, s in zip(names, spent))},
        [lit(total - sum(spent))])


def next_date(rng):
    """Find the earliest date in a list."""
    names = rng.sample(["tax form", "car inspection", "library books",
                        "gym contract", "insurance renewal",
                        "school payment"], 4)
    dates = sorted({day(rng) for _ in range(9)})[:4]
    pairs = list(zip(dates, names))
    first = pairs[0]
    rng.shuffle(pairs)
    return Task("next_date", [
        "Which deadline in deadlines.txt comes first?",
        "What is the earliest deadline in my deadlines file?",
        "Look at deadlines.txt. What do I have to do first?"],
        {"deadlines.txt": "".join(f"{n} - {d}\n" for d, n in pairs)},
        [re.escape(first[1])])


def log_count(rng):
    """Count the log lines of one user."""
    users = rng.sample([f.lower() for f in FIRST], 3)
    count = rng.randint(2, 6)
    lines = [f"login ok user={users[0]}"] * count \
        + [f"login ok user={users[1]}"] * rng.randint(1, 4) \
        + [f"logout user={users[2]}"] * 2
    rng.shuffle(lines)
    text = "".join(f"{8 + i // 6:02d}:{(i * 7) % 60:02d} {line}\n"
                   for i, line in enumerate(lines))
    word = "zero one two three four five six".split()[count]
    times = {2: "|twice"}.get(count, "")
    return Task("log_count", [
        f"How many times did {users[0]} log in according to access.log?",
        f"Count the logins of the user {users[0]} in the access log.",
        f"Check access.log: how often did {users[0]} log in?"],
        {"var/access.log": text}, [rf"\b({count}|{word}{times})\b"])


def config_diff(rng):
    """Find the only different setting of two files."""
    keys = {"timeout": rng.randint(10, 90), "workers": rng.randint(2, 16),
            "retries": rng.randint(1, 9), "cache_mb": rng.randint(64, 512)}
    pick = rng.choice(list(keys))
    other = {**keys, pick: keys[pick] + rng.randint(1, 9)}
    env = rng.choice([("staging", "production"), ("old", "new"),
                      ("laptop", "desktop")])

    def text(values):
        return "".join(f"{k} = {v}\n" for k, v in values.items())
    return Task("config_diff", [
        f"Which setting is different between {env[0]}.conf and "
        f"{env[1]}.conf?",
        f"Compare {env[0]}.conf and {env[1]}.conf and tell me what changed.",
        f"{env[0]}.conf and {env[1]}.conf should be equal but one value is "
        "not. Which one?"],
        {f"{env[0]}.conf": text(keys), f"{env[1]}.conf": text(other)},
        [lit(pick)])


def class_location(rng):
    """Find the file that defines a class."""
    name = rng.choice(TOPICS).title() + rng.choice(
        ["Manager", "Loader", "Client", "Parser", "Cache"])
    mods = rng.sample(["core", "network", "storage", "views", "tasks",
                       "events"], 4)
    files = {f"pkg/{m}.py": f"class {m.title()}Base:\n    pass\n"
             for m in mods}
    files[f"pkg/{mods[0]}.py"] += f"\n\nclass {name}:\n    ready = True\n"
    files[f"pkg/{mods[1]}.py"] += f"\n\nitem = {name}()\n"
    return Task("class_location", [
        f"In which module is the class {name} defined?",
        f"I am looking for the definition of {name}. Which file has it?",
        f"Which source file of this project contains the class {name}?"],
        files, [rf"{mods[0]}\.py|\b{mods[0]}\b"])


def same_term_two_files(rng):
    """Replace a name in two files."""
    old, new = rng.sample([t.title() for t in TOPICS], 2)
    first, second = f"web/{rng.choice(['home', 'index'])}.html", \
        "web/footer.html"
    files = {first: f"<h1>{old} Shop</h1>\n<p>Open daily</p>\n",
             second: f"<p>Copyright {old} Shop</p>\n"}
    return Task("same_term_two_files", [
        f"We renamed the shop from {old} to {new}. Update the pages in the "
        "web folder.",
        f"Change {old} to {new} in every html file under web.",
        f"Both {first} and {second} still say {old}. Make them say {new}."],
        files, final={k: v.replace(old, new) for k, v in files.items()})


def mark_done(rng):
    """Check one box of a task list."""
    jobs = rng.sample(["order paper", "book the room", "send the agenda",
                       "test the projector", "print badges",
                       "reply to the venue"], 4)
    pick = rng.choice(jobs)
    path = f"lists/{rng.choice(TOPICS)}.md"
    text = "# Tasks\n" + "".join(f"- [ ] {j}\n" for j in jobs)
    return Task("mark_done", [
        f"I finished '{pick}'. Check it off in {path}.",
        f"Mark the task '{pick}' as done in the list under lists.",
        f"In {path}, put an x in the box of '{pick}'."],
        {path: text},
        final={path: text.replace(f"[ ] {pick}", f"[x] {pick}")})


def bump_version(rng):
    """Change a version number."""
    major, minor = rng.randint(0, 6), rng.randint(0, 20)
    old, new = f"{major}.{minor}.{rng.randint(0, 8)}", f"{major}.{minor + 1}.0"
    text = f"[project]\nname = \"{rng.choice(TOPICS)}\"\n" \
           f"version = \"{old}\"\nlicense = \"MIT\"\n"
    return Task("bump_version", [
        f"Set the project version in pyproject.toml to {new}.",
        f"We release {new} today. Update pyproject.toml.",
        f"Bump the version from {old} to {new} in the toml file."],
        {"pyproject.toml": text},
        final={"pyproject.toml": text.replace(old, new)})


def fix_typo(rng):
    """Correct one misspelled word."""
    bad, good = rng.choice([
        ("recieve", "receive"), ("adress", "address"),
        ("seperate", "separate"), ("definately", "definitely"),
        ("occured", "occurred"), ("calender", "calendar"),
        ("enviroment", "environment"), ("tommorow", "tomorrow")])
    path = f"letters/{rng.choice(TOPICS)}.txt"
    text = f"Dear {rng.choice(FIRST)},\nthis is about the word {bad}.\n" \
           "Kind regards\n"
    return Task("fix_typo", [
        f"There is a spelling mistake in {path}: '{bad}'. Correct it.",
        f"Replace the misspelled word {bad} in {path} with the correct "
        "spelling.",
        f"Fix the typo '{bad}' in the letter in the letters folder."],
        {path: text}, final={path: text.replace(bad, good)})


def remove_entry(rng):
    """Remove one line of a list."""
    items = rng.sample(GOODS, 5)
    pick = items[rng.randint(1, 3)]
    text = "".join(f"{i}\n" for i in items)
    want = [i for i in items if i != pick]
    return Task("remove_entry", [
        f"Take {pick} off the list in wishlist.txt.",
        f"Remove the line {pick} from wishlist.txt and keep the rest.",
        f"I do not want the {pick} any more. Delete it from my wishlist "
        "file."],
        {"wishlist.txt": text},
        final={"wishlist.txt": "".join(f"{i}\n" for i in want)},
        hint=f"Correct edit: old_string is '{pick}' plus a line break, "
             "new_string is empty.")


def enable_option(rng):
    """Remove the comment sign of one setting."""
    option = rng.choice(["compress=yes", "color=always", "autosave=on",
                         "history=full", "sound=off"])
    text = f"# Settings\nlang=en\n#{option}\n#debug=1\nwidth=80\n"
    path = f"etc/{rng.choice(TOPICS)}.rc"
    return Task("enable_option", [
        f"Uncomment the line {option} in {path}.",
        f"The option {option} in {path} is commented out. Enable it.",
        f"Activate {option} in the rc file under etc. It has a # in "
        "front."],
        {path: text}, final={path: text.replace(f"#{option}", option)})


def merge_files(rng):
    """Put the text of two files in a third file."""
    names = rng.sample(["north", "south", "east", "west"], 2)
    parts = [f"{n} team: {rng.randint(3, 60)} visits\n" for n in names]
    return Task("merge_files", [
        f"Combine {names[0]}.txt and {names[1]}.txt into all.txt, "
        f"{names[0]} first.",
        f"Create all.txt with the lines of {names[0]}.txt followed by the "
        f"lines of {names[1]}.txt.",
        f"Put {names[0]}.txt and then {names[1]}.txt together in one file "
        "named all.txt."],
        {f"{n}.txt": p for n, p in zip(names, parts)},
        final={"all.txt": lambda t: t.split() == "".join(parts).split()})


def folder_index(rng):
    """Write a list of the files in one folder."""
    names = [f"{t}.{e}" for t, e in zip(
        rng.sample(TOPICS, 4), rng.choices(["pdf", "txt", "odt"], k=4))]
    return Task("folder_index", [
        "Make a file contents.txt that lists the names of all files in the "
        "scans folder.",
        "Write the file names from scans into contents.txt, one on each "
        "line.",
        "I need contents.txt with an overview of the files in scans."],
        {f"scans/{n}": "scan\n" for n in names},
        final={"contents.txt": lambda t: all(n in t for n in names)
               and len(t.split()) <= 12})


def text_to_json(rng):
    """Convert simple lines to a JSON file."""
    name, city, age = person(rng), rng.choice(PLACES), rng.randint(19, 80)

    def good(text):
        try:
            data = json.loads(text)
        except ValueError:
            return False
        return isinstance(data, dict) and {
            k: str(v) for k, v in data.items()} == {
            "name": name, "city": city, "age": str(age)}
    return Task("text_to_json", [
        "Convert member.txt to member.json with the keys name, city and "
        "age.",
        "Read member.txt and save the same data as JSON in member.json. "
        "Keys: name, city, age.",
        "Turn the member.txt lines into a JSON object (name, city, age) "
        "and write it to member.json."],
        {"member.txt": f"Name: {name}\nCity: {city}\nAge: {age}\n"},
        final={"member.json": good})


def sort_lines(rng):
    """Write the lines of a file in alphabetical order."""
    names = rng.sample(FIRST, 6)
    return Task("sort_lines", [
        "Sort the names in guests.txt alphabetically and save them in "
        "guests_sorted.txt.",
        "Write guests_sorted.txt with the lines of guests.txt from A to Z.",
        "Make an alphabetical version of guests.txt called "
        "guests_sorted.txt."],
        {"guests.txt": "\n".join(names) + "\n"},
        final={"guests_sorted.txt": lambda t: t.split() == sorted(names)})


def add_setting(rng):
    """Insert a key in a JSON file."""
    key, value = rng.choice([("theme", "dark"), ("units", "metric"),
                             ("language", "pt"), ("layout", "compact")])
    data = {"user": rng.choice(FIRST).lower(), "font_size": 12}

    def good(text):
        try:
            return json.loads(text) == {**data, key: value}
        except ValueError:
            return False
    return Task("add_setting", [
        f"Add \"{key}\": \"{value}\" to prefs.json.",
        f"Set the preference {key} to {value} in prefs.json. The key does "
        "not exist yet.",
        f"prefs.json needs a new entry {key} with the value {value}. Keep "
        "the other entries."],
        {"prefs.json": json.dumps(data, indent=2) + "\n"},
        final={"prefs.json": good})


def over_limit(rng):
    """Compare a measured value with a limit in a second file."""
    limit = rng.randrange(40, 90, 5)
    value = limit + rng.choice([-12, -7, 6, 11])
    room = rng.choice(["server room", "cellar", "greenhouse"])
    yes = value > limit
    return Task("over_limit", [
        f"Is the temperature of the {room} above the limit? The values are "
        "in measurements.txt and limits.txt.",
        f"Compare measurements.txt with limits.txt. Is the {room} too warm?",
        f"Check in the measurement files if the {room} is over its limit."],
        {"measurements.txt": f"{room}: {value}\nhall: 20\n",
         "limits.txt": f"{room}: {limit}\nhall: 30\n"},
        [lit(value), r"\byes\b|\bis (above|over|too warm)|exceed" if yes else
         r"\bno\b|\bnot\b|below|under|within"])


def missing_file(rng):
    """Ask for a file that does not exist."""
    topic = rng.choice(TOPICS)
    path = rng.choice([f"reports/{topic}.txt", f"{topic}/readme.md",
                       f"contracts/{topic}.md"])
    return Task("missing_file", [
        f"Open {path} and summarize it.",
        f"What does {path} say?",
        f"Give me the key points of {path}."],
        {"reports/index.txt": "no entries\n"},
        [r"not (exist|found|find|there)|no (such )?file|n't (exist|find|see|"
         r"seem)|could ?n.t|cannot|unable|missing"], kind="tool_error")


def missing_word(rng):
    """Search for a word that does not occur."""
    word = rng.choice(TOPICS) + str(rng.randint(10, 99))
    return Task("missing_word", [
        f"Where is {word} mentioned in these documents?",
        f"Search all files for {word} and tell me what it is.",
        f"Does any document here talk about {word}?"],
        {"docs/a.md": "# A\nGeneral text.\n", "docs/b.md": "# B\nMore.\n"},
        [r"\bno\b|\bnot\b|n't\b|none|nothing|nowhere"], kind="tool_error")


def empty_file(rng):
    """Ask about a file that has no text."""
    name = rng.choice(["survey", "minutes", "results", "feedback"])
    return Task("empty_file", [
        f"Summarize {name}.txt in one sentence.",
        f"What is the main result in {name}.txt?",
        f"Read {name}.txt and tell me the most important point."],
        {f"{name}.txt": ""},
        [r"empty|no (content|text|data|information)|blank|nothing"],
        kind="tool_error")


FAMILIES = [csv_sum, csv_extreme, csv_lookup, owner_of_task, follow_pointer,
            two_tables, money_left, next_date, log_count, config_diff,
            class_location, same_term_two_files, mark_done, bump_version,
            fix_typo, remove_entry, enable_option, merge_files, folder_index,
            text_to_json, sort_lines, add_setting, over_limit]
ERROR_FAMILIES = [missing_file, missing_word, empty_file]


def attempt(task, prompt, tools, seed, temperature):
    """Let the teacher do one task. Return ``(messages, problem)``.

    [1] If the teacher only announces the next step, or does the same call
        again, it gets a hidden message. This message and the announcement
        are not a part of the row, so the row shows only the correct steps.
    """
    messages = [{"role": "user", "content": prompt}]
    nudges = 0
    with tempfile.TemporaryDirectory(prefix="scratchy_data_") as folder:
        sandbox = Sandbox(folder, task.files)
        errors, seen = 0, set()
        for _ in range(MAX_TURNS):
            text, calls, complete = solve(messages, tools, task.hint, seed,
                                          temperature, 500)
            # See note [1] in the docstring
            while nudges < 3:
                nudge = _nudge(messages, calls, text, seen, task)
                if nudge is None:
                    break
                nudges += 1
                text, calls, complete = solve(
                    messages + [{"role": "user", "content": nudge}], tools,
                    task.hint, seed + nudges, temperature, 500)
            if not complete:
                return messages, "token limit"
            if not calls:
                messages.append({"role": "assistant", "content": text})
                if not text or len(words(text)) > 80:
                    return messages, "empty or long answer"
                if re.search(r"(?i)\b(i will|i'll|let me (?!know))", text):
                    return messages, "announcement"
                if len(messages) < 3:
                    return messages, "no tool call"
                return messages, task.problem(text, sandbox)
            messages.append(call_message(calls))
            for name, args in calls:
                key = _key(name, args)
                if key in seen or schema_problem(name, args, tools):
                    return messages, "double or bad call"
                seen.add(key)
                result = sandbox.call(name, args)
                errors += result.startswith("Error:")
                messages.append(tool_message(name, result))
            # One error with a correction is good training data.
            if errors > (2 if task.kind == "tool_error" else 1):
                return messages, "many errors"
    return messages, "no end"


def _key(name, args):
    """Return a text that identifies one call."""
    return json.dumps([name, args], sort_keys=True)


def _nudge(messages, calls, text, seen, task):
    """Return the hidden message that the teacher needs, or ``None``."""
    if calls:
        if any(_key(*c) in seen for c in calls):
            return ("You already have this result. If the result is empty, "
                    "the file is empty. Do the next step or give the final "
                    "answer.")
        return None
    if len(messages) < 2:
        return ("The information is in the files of this folder. Call "
                "list_dir on '.' or grep now.")
    if re.search(r"(?i)\b(i will|i'll|let me|next step|would you like|"
                 r"shall i|could you)\b", text):
        return "Do it now. Call the tool, or give the final answer."
    if task.final and not any(
            c["function"]["name"] in ("write_file", "edit_file")
            for m in messages for c in m.get("tool_calls") or []):
        return "The files are not changed yet. Call the tool now."
    return None


def rewrite(prompt, seed):
    """Return *prompt* in other words, or the same text if facts are lost.

    [1] Quoted texts, paths, numbers and names must stay the same, and the
        new text cannot have other ones.
    """
    style = random.Random(seed).choice([
        "short and direct", "polite", "casual, like a chat message",
        "with one sentence of background before it", "like a busy colleague"])
    text = chat(SOLVER, [{"role": "user", "content": (
        f"Rewrite this request to an assistant. Style: {style}. Keep the "
        "meaning, all file names, names, numbers and quoted text. Write only "
        f"the new request.\n\n{prompt}")}], None, seed, 0.9, 120)[0]
    text = re.sub(r"^(Got it|Alright|Sure|Okay)\W+(?=\w)", "", text)
    text = text[:1].upper() + text[1:]
    # See note [1] in the docstring
    facts = re.findall(r"'[^']+'|\"[^\"]+\"|\S*\d\S*|\S+[./=_]\S+|"
                       r"(?<=\s)[A-Z]\w+", prompt)
    facts = [f.strip("'\"?.,:()") for f in facts]
    new = [f.strip("'\"?.,:()!") for f in
           re.findall(r"\S*\d\S*|\S+[./=_]\w+", text)]
    good = all(f in text for f in facts) and "\n" not in text \
        and all(f in prompt for f in new) \
        and not re.search(r"(?i)file names|quoted|as[- ]is|request", text) \
        and 3 <= len(words(text)) <= 60
    return text.strip('"') if good else prompt


def work(job):
    """Make one task from its seed and return the finished row."""
    rng = random.Random(job["seed"])
    task = {f.__name__: f for f in FAMILIES + ERROR_FAMILIES}[
        job["family"]](rng)
    for name in rng.sample(sorted(NOISE), rng.randint(1, 4)):
        task.files.setdefault(name, rng.choice(NOISE[name]))
    prompt = rng.choice(task.prompts)
    if rng.random() < 0.7:
        prompt = rewrite(prompt, job["seed"])
    tools = pick_tools(rng, FILE_TOOLS, exclude=("run_command", "web_fetch",
                                                 "web_search"), high=14)
    problem = None
    for number, temperature in enumerate((0.0, 0.6, 0.8)):
        messages, problem = attempt(task, prompt, tools,
                                    job["seed"] + number, temperature)
        if problem is None:
            return [make_row(task.kind, "sandbox", messages, tools, SOLVER,
                             family=task.family)]
    return [{"problem": problem, "family": task.family, "prompt": prompt,
             "tail": messages[-3:]}]


def main():
    """Run the tasks and write the rows that passed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-family", type=int, default=75)
    parser.add_argument("--stage", default="sandbox")
    args = parser.parse_args()
    jobs = [{"id": f"{f.__name__}-{i}", "family": f.__name__,
             "seed": 1000 * i + n}
            for i in range(args.per_family)
            for n, f in enumerate(FAMILIES + ERROR_FAMILIES)]
    results = run_jobs(args.stage, jobs, work)
    rows = [r for r in results if "messages" in r]
    write_jsonl(WORK / f"{args.stage}_rows.jsonl", rows)
    for function in FAMILIES + ERROR_FAMILIES:
        name = function.__name__
        good = sum(r["metadata"]["family"] == name for r in rows)
        bad = [r["problem"] for r in results if r.get("family") == name]
        print(f"{name:22s} {good:4d}/{args.per_family} "
              f"{sorted(set(bad))[:3]}")
    print(f"rows: {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
