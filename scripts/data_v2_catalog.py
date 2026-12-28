#!/usr/bin/env python3
"""Tool catalog for the v2 training data.

Three groups: the built-in Scratchy tools (also with other names), the real
tools of the installed MCP servers, and assistant tools that are written only
for training. No tool of ``eval_v2_catalog.EVAL_MCP_TOOLS`` can be here, so
that the evaluation continues to measure tools that the model did not see.
"""
from __future__ import annotations

import copy
import inspect
import json

from data_v2_lib import RAW, content_tokens
from eval_v2_catalog import EVAL_MCP_NAMES
from scratchy_tools import BUILTIN_TOOLS

S, I, N, B, A = "string", "integer", "number", "boolean", "array"
MAX_TOOL_CHARS = 9000      # all tools of one row, about 2,300 tokens
MAX_ONE_TOOL_CHARS = 2600  # a longer schema leaves no space for other tools


def make_tool(name, description, params):
    """Return one function schema.

    Each parameter is ``(type, text)`` or ``(type, text, enum)``. The name of
    an optional parameter starts with ``opt_``.
    """
    properties, required = {}, []
    for key, spec in params.items():
        optional = key.startswith("opt_")
        key = key.removeprefix("opt_")
        entry = {"type": spec[0], "description": spec[1]}
        if len(spec) > 2:
            entry["enum"] = list(spec[2])
        if spec[0] == A:
            entry["items"] = {"type": "string"}
        properties[key] = entry
        if not optional:
            required.append(key)
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required}}}


DATE = (S, "Date in YYYY-MM-DD format.")
_SERVERS = {
    "library": [
        ("search_catalog", "Search the public library catalog for books.",
         {"query": (S, "Title, author or subject."),
          "opt_format": (S, "Type of item.", ("book", "ebook", "audiobook"))}),
        ("renew_loan", "Renew one borrowed library item.",
         {"item_id": (S, "Id that is printed on the item.")}),
        ("list_loans", "List the items that the user has on loan.", {})],
    "podcasts": [
        ("search_episodes", "Search podcast episodes by topic or show name.",
         {"query": (S, "Topic or show name."),
          "opt_max_minutes": (I, "Longest episode length in minutes.")}),
        ("subscribe", "Subscribe the user to a podcast.",
         {"show": (S, "Name of the podcast.")})],
    "budget": [
        ("add_expense", "Record one expense in the household budget.",
         {"amount": (N, "Amount in the default currency."),
          "category": (S, "Budget category, for example groceries."),
          "opt_note": (S, "Short comment."), "opt_date": DATE}),
        ("get_summary", "Get the total spending for each category in one "
         "month.", {"month": (S, "Month in YYYY-MM format.")}),
        ("set_limit", "Set the monthly spending limit for a category.",
         {"category": (S, "Budget category."),
          "limit": (N, "Limit for one month.")})],
    "habits": [
        ("mark_done", "Mark a habit as done for one day.",
         {"habit": (S, "Name of the habit."), "opt_date": DATE}),
        ("get_streak", "Get the number of days in a row that a habit was "
         "done.", {"habit": (S, "Name of the habit.")})],
    "kanban": [
        ("create_card", "Create a card on the kanban board.",
         {"title": (S, "Card title."),
          "opt_column": (S, "Column.", ("backlog", "doing", "review",
                                        "done")),
          "opt_assignee": (S, "Person who does the work.")}),
        ("move_card", "Move a card to a different column.",
         {"card_id": (I, "Number of the card."),
          "column": (S, "New column.", ("backlog", "doing", "review",
                                        "done"))}),
        ("list_cards", "List the cards in one column.",
         {"column": (S, "Column.", ("backlog", "doing", "review",
                                    "done"))})],
    "backup": [
        ("start_backup", "Start a backup of one folder to the backup disk.",
         {"path": (S, "Folder to save."),
          "opt_label": (S, "Name of the snapshot.")}),
        ("list_snapshots", "List the saved backup snapshots, newest first.",
         {"opt_limit": (I, "Maximum number of snapshots.")}),
        ("restore_file", "Restore one file from a snapshot.",
         {"snapshot_id": (S, "Id of the snapshot."),
          "path": (S, "Path of the file.")})],
    "vpn": [
        ("connect", "Connect this computer to a VPN location.",
         {"location": (S, "Country or city of the VPN server.")}),
        ("get_status", "Report if the VPN is connected and to which "
         "location.", {})],
    "cinema": [
        ("get_showtimes", "Get the show times of a movie in one city.",
         {"movie": (S, "Movie title."), "city": (S, "City name."),
          "opt_date": DATE}),
        ("search_movies", "Search a movie database by title, actor or "
         "director.", {"query": (S, "Search text."),
                       "opt_year": (I, "Year of release.")})],
    "travel": [
        ("search_flights", "Search flights between two cities on one date.",
         {"origin": (S, "Departure city or airport code."),
          "destination": (S, "Arrival city or airport code."),
          "date": DATE, "opt_max_price": (N, "Highest price in euros.")}),
        ("search_hotels", "Search hotels in a city for a period.",
         {"city": (S, "City name."),
          "check_in": (S, "First night, YYYY-MM-DD."),
          "nights": (I, "Number of nights."),
          "opt_guests": (I, "Number of guests.")}),
        ("get_flight_status", "Get the live status of one flight.",
         {"flight_number": (S, "Flight number, for example LH454.")})],
    "garden": [
        ("get_plant_care", "Get care instructions for a plant species.",
         {"plant": (S, "Plant name.")}),
        ("read_soil_sensor", "Read the moisture of one garden bed.",
         {"bed": (S, "Name of the garden bed.")})],
    "pets": [
        ("log_feeding", "Record that a pet got food.",
         {"pet": (S, "Name of the pet."), "grams": (I, "Amount of food."),
          "opt_food": (S, "Type of food.")}),
        ("get_vaccinations", "List the vaccinations of a pet.",
         {"pet": (S, "Name of the pet.")})],
    "vehicle": [
        ("log_refuel", "Record a stop at the fuel station.",
         {"liters": (N, "Amount of fuel."),
          "price_total": (N, "Total price."),
          "opt_odometer_km": (I, "Odometer value.")}),
        ("get_service_history", "List the past services of the car.",
         {"opt_since": DATE}),
        ("get_tire_pressure", "Read the pressure of the four tires.", {})],
    "inventory": [
        ("find_item", "Find in which box or shelf an item is stored.",
         {"item": (S, "Name of the item.")}),
        ("update_stock", "Change the stored quantity of a product.",
         {"sku": (S, "Product code."),
          "change": (I, "Number to add. Negative to remove.")})],
    "crm": [
        ("find_customer", "Search customers by name or company.",
         {"query": (S, "Name or company.")}),
        ("add_interaction", "Save a call or meeting with a customer.",
         {"customer": (S, "Customer name."),
          "kind": (S, "Type of interaction.", ("call", "meeting", "visit")),
          "summary": (S, "What was discussed.")})],
    "invoices": [
        ("create_invoice", "Create a draft invoice.",
         {"customer": (S, "Customer name."), "amount": (N, "Net amount."),
          "description": (S, "Work or product that is billed."),
          "opt_due_date": DATE}),
        ("list_unpaid", "List the invoices that are not paid.",
         {"opt_older_than_days": (I, "Only invoices older than this.")})],
    "timesheet": [
        ("log_hours", "Record work hours on a project.",
         {"project": (S, "Project name."), "hours": (N, "Number of hours."),
          "opt_date": DATE, "opt_comment": (S, "What was done.")}),
        ("request_leave", "Request days off work.",
         {"start_date": (S, "First day, YYYY-MM-DD."),
          "end_date": (S, "Last day, YYYY-MM-DD."),
          "opt_reason": (S, "Reason for the leave.")})],
    "netcheck": [
        ("dns_lookup", "Look up the DNS records of a domain.",
         {"domain": (S, "Domain name."),
          "opt_record_type": (S, "Record type.", ("A", "AAAA", "MX", "TXT",
                                                  "CNAME", "NS"))}),
        ("check_certificate", "Check the TLS certificate of a host and "
         "return the expiry date.", {"host": (S, "Host name."),
                                     "opt_port": (I, "Port number.")}),
        ("ping_host", "Measure the network delay to a host.",
         {"host": (S, "Host name or IP address."),
          "opt_count": (I, "Number of packets.")})],
    "k8s": [
        ("list_pods", "List the pods in a Kubernetes namespace.",
         {"namespace": (S, "Namespace.")}),
        ("get_pod_logs", "Get the last log lines of a Kubernetes pod.",
         {"namespace": (S, "Namespace."), "pod": (S, "Pod name."),
          "opt_tail": (I, "Number of lines.")}),
        ("scale_deployment", "Change the number of replicas of a "
         "deployment.", {"namespace": (S, "Namespace."),
                         "deployment": (S, "Deployment name."),
                         "replicas": (I, "New number of replicas.")})],
    "wiki": [
        ("search_pages", "Search the company wiki.",
         {"query": (S, "Search text."),
          "opt_space": (S, "Wiki space, for example HR.")}),
        ("get_page", "Get the text of one company wiki page.",
         {"page_id": (I, "Id of the page.")})],
    "papers": [
        ("search_papers", "Search scientific papers by topic.",
         {"query": (S, "Topic or title."),
          "opt_from_year": (I, "Oldest year of publication."),
          "opt_max_results": (I, "Maximum number of papers.")}),
        ("get_abstract", "Get the abstract of one paper.",
         {"doi": (S, "DOI of the paper.")})],
    "videos": [
        ("search_videos", "Search for online videos.",
         {"query": (S, "Search text."),
          "opt_duration": (S, "Length.", ("short", "medium", "long"))}),
        ("get_transcript", "Get the transcript of one online video.",
         {"video_url": (S, "Link of the video."),
          "opt_language": (S, "Two-letter language code.")})],
    "feeds": [
        ("list_unread", "List the unread articles of the RSS reader.",
         {"opt_feed": (S, "Name of one feed.")}),
        ("add_feed", "Add an RSS feed to the reader.",
         {"url": (S, "Address of the feed.")})],
    "pdf": [
        ("extract_text", "Extract the text of a PDF file.",
         {"path": (S, "Path of the PDF file."),
          "opt_pages": (S, "Page range, for example 2-5.")}),
        ("merge_files", "Merge PDF files into one file.",
         {"paths": (A, "PDF files in the correct order."),
          "output": (S, "Path of the new file.")})],
    "media": [
        ("convert_audio", "Convert an audio file to a different format.",
         {"path": (S, "Path of the audio file."),
          "format": (S, "New format.", ("mp3", "wav", "flac", "ogg"))}),
        ("resize_image", "Resize an image file.",
         {"path": (S, "Path of the image."),
          "width": (I, "New width in pixels."),
          "opt_height": (I, "New height in pixels.")})],
    "clipboard": [
        ("get_text", "Return the text that is on the clipboard.", {}),
        ("set_text", "Put text on the clipboard.",
         {"text": (S, "Text to copy.")})],
    "blinds": [
        ("set_position", "Open or close the window blinds in one room.",
         {"room": (S, "Room name."),
          "percent_open": (I, "0 is closed, 100 is fully open.")})],
    "charger": [
        ("set_charge_limit", "Set the charge limit of the electric car.",
         {"percent": (I, "Limit from 50 to 100.")}),
        ("get_charge_state", "Get the battery level and the charging speed "
         "of the electric car.", {})],
    "cityevents": [
        ("search_events", "Search public events in a city.",
         {"city": (S, "City name."),
          "opt_category": (S, "Type of event.",
                           ("music", "sports", "theater", "family", "food")),
          "opt_date": DATE})],
    "sports": [
        ("get_fixtures", "Get the next matches of a team.",
         {"team": (S, "Team name."), "opt_count": (I, "Number of matches.")}),
        ("get_league_table", "Get the current table of a league.",
         {"league": (S, "League name.")})],
    "skywatch": [
        ("get_sun_times", "Get the times of sunrise and sunset.",
         {"place": (S, "City or place."), "opt_date": DATE}),
        ("get_iss_passes", "Get the next times that the space station is "
         "visible.", {"place": (S, "City or place.")})],
    "tides": [
        ("get_tides", "Get high and low tide times for a harbor.",
         {"harbor": (S, "Harbor or beach."), "opt_date": DATE})],
    "flashcards": [
        ("add_card", "Add a card to a flashcard deck.",
         {"deck": (S, "Name of the deck."), "front": (S, "Question side."),
          "back": (S, "Answer side.")}),
        ("due_count", "Get the number of cards to review now.",
         {"opt_deck": (S, "Name of one deck.")})],
    "journal": [
        ("add_entry", "Write an entry in the private journal.",
         {"text": (S, "Text of the entry."),
          "opt_mood": (S, "Mood.", ("good", "neutral", "bad"))}),
        ("get_entry", "Read the journal entry of one day.", {"date": DATE})],
    "health": [
        ("log_meal", "Record a meal in the food diary.",
         {"meal": (S, "Meal.", ("breakfast", "lunch", "dinner", "snack")),
          "description": (S, "What the user ate."),
          "opt_calories": (I, "Energy in kilocalories.")}),
        ("get_sleep_report", "Get the sleep data of one night.",
         {"date": DATE}),
        ("log_weight", "Record the body weight.",
         {"kilograms": (N, "Weight in kilograms.")})],
    "links": [
        ("shorten_url", "Create a short link.",
         {"url": (S, "Long link."), "opt_alias": (S, "Custom ending.")}),
        ("create_qr_code", "Create a QR code image for a text or link.",
         {"content": (S, "Text or link."),
          "output": (S, "Path of the new PNG file.")})],
    "dictionary": [
        ("lookup_etymology", "Look up the origin and history of a word.",
         {"word": (S, "Word to look up."),
          "opt_language": (S, "Language of the word.")})],
    "jobs": [
        ("search_openings", "Search open jobs.",
         {"title": (S, "Job title."), "location": (S, "City or remote."),
          "opt_min_salary": (I, "Lowest yearly salary.")})],
    "realestate": [
        ("search_rentals", "Search apartments for rent.",
         {"city": (S, "City name."), "max_rent": (N, "Highest monthly rent."),
          "opt_bedrooms": (I, "Number of bedrooms.")})],
    "ticketdesk": [
        ("open_ticket", "Open a support ticket with the IT helpdesk.",
         {"subject": (S, "Short problem title."),
          "details": (S, "Description of the problem."),
          "opt_priority": (S, "Priority.", ("low", "normal", "high"))}),
        ("get_ticket", "Get the status of one support ticket.",
         {"ticket_id": (I, "Ticket number.")})],
}
ASSISTANT_TOOLS = [
    make_tool(f"mcp__{server}__{name}", description, params)
    for server, tools in _SERVERS.items()
    for name, description, params in tools]

# Other names for the built-in tools: tool -> [(name, text, new arg names)].
ALIASES = {
    "web_search": [
        ("search_web", "Look up information on the internet.", {}),
        ("internet_search", "Run a search engine query and return the top "
         "results.", {"query": "q", "max_results": "count"})],
    "web_fetch": [
        ("fetch_url", "Download a web page and return the readable text.",
         {}),
        ("open_page", "Open a link and return the content of the page.",
         {"url": "link"})],
    "run_command": [
        ("bash", "Execute a bash command on this computer.", {}),
        ("shell_exec", "Run one command in the terminal and return the "
         "output.", {"command": "cmd", "timeout": "timeout_s"})],
    "read_file": [
        ("open_file", "Return the content of a text file.",
         {"path": "file_path", "offset": "start_line",
          "limit": "max_lines"}),
        ("cat_file", "Show the text of a file on disk.",
         {"path": "filename"})],
    "write_file": [
        ("create_file", "Create a file, or replace it, with the given text.",
         {"path": "file_path", "content": "text"}),
        ("save_file", "Save text to a file on disk.",
         {"path": "filename"})],
    "edit_file": [
        ("replace_in_file", "Find a text in a file and replace it.",
         {"path": "file_path", "old_string": "find",
          "new_string": "replace"}),
        ("patch_file", "Change one exact piece of text in a file.",
         {"old_string": "old_text", "new_string": "new_text"})],
    "list_dir": [
        ("list_files", "Show the files in a folder.",
         {"path": "directory", "pattern": "glob"}),
        ("ls", "List the content of a directory.", {})],
    "grep": [
        ("search_files", "Find a text or regular expression in files.",
         {"path": "directory", "glob": "file_glob"}),
        ("find_in_files", "Search the content of files for a pattern.",
         {"pattern": "regex"})],
}


def real_mcp_tools():
    """Return the usable tools of the installed MCP servers, by name.

    The descriptions are not changed, only the indentation is removed. Very
    long schemas are left out.
    """
    path = RAW / "mcp_tools.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for server, tools in data.items():
        for tool in tools:
            item = {"type": "function", "function": {
                "name": f"mcp__{server}__{tool['name']}",
                "description": inspect.cleandoc(tool["description"]),
                "parameters": tool["inputSchema"]}}
            if tool_chars(item) <= MAX_ONE_TOOL_CHARS:
                out[item["function"]["name"]] = item
    return out


def tool_chars(tool):
    """Return the length of one tool schema as JSON text."""
    return len(json.dumps(tool, ensure_ascii=False))


BUILTIN = {t["function"]["name"]: t for t in BUILTIN_TOOLS}
ASSISTANT = {t["function"]["name"]: t for t in ASSISTANT_TOOLS}
REAL = real_mcp_tools()
CATALOG = {**BUILTIN, **ASSISTANT, **REAL}
_BAD = set(EVAL_MCP_NAMES) & set(CATALOG)
if _BAD:
    raise RuntimeError(f"evaluation tools in the training catalog: {_BAD}")
_TOKENS = {name: content_tokens(name.replace("_", " ") + " " +
                                tool["function"]["description"][:160])
           for name, tool in CATALOG.items()}


def get_tools(names):
    """Return copies of the schemas for *names*, in this order."""
    return [copy.deepcopy(CATALOG[name]) for name in names]


def server_of(name):
    """Return the MCP server part of a tool name, or ``builtin``."""
    return name.split("__")[1] if name.startswith("mcp__") else "builtin"


def pick_tools(rng, must=(), text=None, exclude=(), low=3, high=20,
               extra=()):
    """Return a shuffled tool list with *must* and distractors.

    [1] Distractors come from a few servers, as in a real client: often the
        built-in tools, some tools of the same server, then other servers.
    [2] With *text*, a distractor that shares two words with the request is
        not used, because it could also be a correct tool.
    [3] *extra* contains schemas that are not in the catalog.
    """
    tokens = content_tokens(text) if text else set()
    size = rng.randint(max(low, len(must) + len(extra) + 1), high)
    names = list(must)
    # See note [3] in the docstring
    used = {t["function"]["name"] for t in extra}
    chars = sum(tool_chars(t) for t in extra)
    chars += sum(tool_chars(CATALOG[n]) for n in names)
    servers = {server_of(n) for n in names}
    # See note [1] in the docstring
    same = [n for n in CATALOG if server_of(n) in servers - {"builtin"}]
    rng.shuffle(same)
    builtin = list(BUILTIN) if rng.random() < 0.7 else []
    rng.shuffle(builtin)
    others = list(ASSISTANT)
    rng.shuffle(others)
    real = list(REAL)
    rng.shuffle(real)
    pool = same[:rng.randint(1, 6)] + builtin
    rest = others + real[:rng.randint(0, 5)]
    rng.shuffle(rest)
    for name in pool + rest:
        if len(names) + len(extra) >= size:
            break
        # See note [2] in the docstring
        if name in names or name in exclude or name in used \
                or (text and name not in same
                    and len(_TOKENS[name] & tokens) >= 2):
            continue
        if chars + tool_chars(CATALOG[name]) > MAX_TOOL_CHARS:
            continue
        chars += tool_chars(CATALOG[name])
        names.append(name)
    tools = get_tools(names) + [copy.deepcopy(t) for t in extra]
    rng.shuffle(tools)
    return tools


def apply_aliases(rng, row):
    """Give the built-in tools of *row* other names, in schemas and calls."""
    mapping = {}
    for tool in row["tools"]:
        function = tool["function"]
        name = function["name"]
        if name not in ALIASES:
            continue
        alias, text, args = rng.choice(ALIASES[name])
        mapping[name] = (alias, args)
        params = function["parameters"]
        function["name"], function["description"] = alias, text
        params["properties"] = {args.get(k, k): v for k, v in
                                params["properties"].items()}
        params["required"] = [args.get(k, k) for k in params["required"]]
    for message in row["messages"]:
        if message.get("name") in mapping:
            message["name"] = mapping[message["name"]][0]
        for call in message.get("tool_calls") or []:
            function = call["function"]
            if function["name"] in mapping:
                alias, args = mapping[function["name"]]
                function["name"] = alias
                function["arguments"] = {
                    args.get(k, k): v
                    for k, v in function["arguments"].items()}
    row["metadata"]["aliased"] = bool(mapping)
    return row
