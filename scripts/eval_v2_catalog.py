#!/usr/bin/env python3
"""MCP tool catalog that only the v2 evaluation uses.

The tools here must not occur in training data. The data validator
(``scripts/17_validate_data_v2.py``) fails if a training row contains one of
these names.
"""
from __future__ import annotations

import copy

from scratchy_tools import BUILTIN_TOOLS


def _tool(name, description, required=None, optional=None):
    """Build one function schema.

    *required* and *optional* map a parameter name to ``(type, text)`` or to
    ``(type, text, enum)``.
    """
    required = required or {}
    properties = {}
    for key, spec in {**required, **(optional or {})}.items():
        entry = {"type": spec[0], "description": spec[1]}
        if len(spec) > 2:
            entry["enum"] = list(spec[2])
        if spec[0] == "array":
            entry["items"] = {"type": "string"}
        properties[key] = entry
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
            },
        },
    }


S, I, N, B, A = "string", "integer", "number", "boolean", "array"

EVAL_MCP_TOOLS = [
    _tool("mcp__calendar__create_event",
          "Create a new event in the user's calendar.",
          {"title": (S, "Event title."),
           "date": (S, "Event date in YYYY-MM-DD format.")},
          {"time": (S, "Start time in 24-hour HH:MM format."),
           "duration_minutes": (I, "Length of the event in minutes.")}),
    _tool("mcp__calendar__list_events",
          "List the calendar events on one date.",
          {"date": (S, "Date in YYYY-MM-DD format.")}),
    _tool("mcp__weather__get_forecast",
          "Get the weather forecast for a city.",
          {"city": (S, "City name.")},
          {"days": (I, "Number of days to forecast, 1 to 7.")}),
    _tool("mcp__weather__get_air_quality",
          "Get the current air quality index for a city.",
          {"city": (S, "City name.")}),
    _tool("mcp__notes__search_notes",
          "Search the user's personal notes for a word or phrase.",
          {"query": (S, "Text to look for.")}),
    _tool("mcp__notes__create_note",
          "Save a new personal note.",
          {"title": (S, "Note title."), "body": (S, "Note text.")}),
    _tool("mcp__spotify__play_track",
          "Play a song on the user's Spotify player.",
          {"track": (S, "Song title.")},
          {"artist": (S, "Artist name.")}),
    _tool("mcp__spotify__set_volume",
          "Set the playback volume of the music player.",
          {"percent": (I, "Volume from 0 to 100.")}),
    _tool("mcp__spotify__pause",
          "Pause the music that is playing now."),
    _tool("mcp__email__send_message",
          "Send an email from the user's account.",
          {"to": (S, "Email address of the recipient."),
           "subject": (S, "Subject line."),
           "body": (S, "Message text.")}),
    _tool("mcp__email__search_inbox",
          "Search the user's inbox and return matching emails.",
          {"query": (S, "Search text, for example a sender or a subject.")},
          {"limit": (I, "Maximum number of emails to return.")}),
    _tool("mcp__home__set_light",
          "Turn a light in the house on or off.",
          {"room": (S, "Room name."),
           "state": (S, "Desired state.", ("on", "off"))},
          {"brightness": (I, "Brightness from 1 to 100.")}),
    _tool("mcp__home__set_thermostat",
          "Set the target temperature of the house thermostat.",
          {"celsius": (N, "Target temperature in degrees Celsius.")}),
    _tool("mcp__home__lock_door",
          "Lock one door of the house.",
          {"door": (S, "Door name, for example front or garage.")}),
    _tool("mcp__maps__get_directions",
          "Get directions and travel time between two places.",
          {"origin": (S, "Start address or place."),
           "destination": (S, "End address or place.")},
          {"mode": (S, "Travel mode.",
                    ("driving", "walking", "cycling", "transit"))}),
    _tool("mcp__maps__find_places",
          "Find businesses or places of one type near a location.",
          {"category": (S, "Type of place, for example pharmacy."),
           "near": (S, "Address, area or city.")}),
    _tool("mcp__contacts__find_contact",
          "Look up a person in the address book.",
          {"name": (S, "Name of the person.")}),
    _tool("mcp__reminders__add_reminder",
          "Add a reminder that alerts the user at a set time.",
          {"text": (S, "What to remind the user about."),
           "when": (S, "Date and time in YYYY-MM-DD HH:MM format.")}),
    _tool("mcp__timer__start_timer",
          "Start a countdown timer.",
          {"minutes": (N, "Length of the timer in minutes.")},
          {"label": (S, "Name of the timer.")}),
    _tool("mcp__currency__convert",
          "Convert an amount of money with the live exchange rate.",
          {"amount": (N, "Amount to convert."),
           "from_currency": (S, "Three-letter code, for example USD."),
           "to_currency": (S, "Three-letter code, for example EUR.")}),
    _tool("mcp__stocks__get_quote",
          "Get the latest price of a stock.",
          {"symbol": (S, "Ticker symbol, for example AAPL.")}),
    _tool("mcp__sqlite__run_query",
          "Run one read-only SQL query on a local SQLite database.",
          {"database": (S, "Path of the database file."),
           "sql": (S, "SQL SELECT statement.")}),
    _tool("mcp__slack__post_message",
          "Post a message to a Slack channel.",
          {"channel": (S, "Channel name without the # sign."),
           "text": (S, "Message text.")}),
    _tool("mcp__docker__list_containers",
          "List the Docker containers on this machine.",
          None,
          {"all": (B, "Include stopped containers.")}),
    _tool("mcp__docker__container_logs",
          "Return the last log lines of one Docker container.",
          {"container": (S, "Container name.")},
          {"lines": (I, "Number of lines.")}),
    _tool("mcp__shopping__add_item",
          "Add one item to the shopping list.",
          {"item": (S, "Item name.")},
          {"quantity": (I, "How many to buy.")}),
    _tool("mcp__shopping__get_list",
          "Return the items that are on the shopping list."),
    _tool("mcp__fitness__log_workout",
          "Record a workout in the fitness log.",
          {"activity": (S, "Type of activity, for example running."),
           "minutes": (I, "Duration in minutes.")}),
    _tool("mcp__photos__search_photos",
          "Search the user's photo library.",
          {"query": (S, "What to look for in the photos.")}),
    _tool("mcp__recipes__find_recipe",
          "Find recipes that use the given ingredients.",
          {"ingredients": (A, "List of ingredients.")}),
    _tool("mcp__transit__next_departures",
          "List the next departures from a bus or train stop.",
          {"stop": (S, "Stop or station name.")}),
    _tool("mcp__package__track",
          "Track a parcel and return its delivery status.",
          {"tracking_number": (S, "Tracking number.")}),
]

CATALOG = {
    t["function"]["name"]: t for t in list(BUILTIN_TOOLS) + EVAL_MCP_TOOLS
}
EVAL_MCP_NAMES = [t["function"]["name"] for t in EVAL_MCP_TOOLS]


def get_tools(names):
    """Return deep copies of the catalog schemas for *names*, in order."""
    return [copy.deepcopy(CATALOG[name]) for name in names]
