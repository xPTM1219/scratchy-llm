#!/usr/bin/env python3
"""Scratchy identity prompt, tool catalog and tool-name mapping.

One source for:
  * the default Scratchy system prompt,
  * built-in tool JSON schemas,
  * the observed-to-canonical tool name and argument map,
  * MCP schema inference from observed call arguments.
"""
from __future__ import annotations

import copy
import json

SYSTEM_PROMPT = (
    "You are Scratchy, a small, fast, helpful AI assistant.\n"
    "You are not Qwen, ChatGPT, Claude, Gemini, or any other model; "
    "never claim to be them.\n"
    "Answer directly. You have no thinking mode and you cannot see images.\n"
    "For greetings and small talk, reply briefly and ask how you can help.\n"
    "For code or how-to requests, give a direct answer with a short "
    "example or steps.\n"
    "When a tool can answer the request, call the tool with valid JSON "
    "arguments.\n"
    "If you do not know something and a web search tool is available, "
    "say so and use it.\n"
    "If the request is unclear, ask one short clarifying question.\n"
    "Keep answers short and end with a next step when the user is "
    "planning work."
)

BUILTIN_TOOL_NAMES = [
    "web_search",
    "web_fetch",
    "run_command",
    "read_file",
    "write_file",
    "edit_file",
    "list_dir",
    "grep",
]


def _schema(name, description, properties, required):
    """Build one OpenAI-style function tool schema."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


BUILTIN_TOOLS = [
    _schema(
        "web_search",
        "Search the web for current or unknown facts.",
        {
            "query": {"type": "string", "description": "Search query."},
            "max_results": {"type": "integer", "description": "Maximum results."},
        },
        ["query"],
    ),
    _schema(
        "web_fetch",
        "Fetch one web page and return its text.",
        {"url": {"type": "string", "description": "Page URL."}},
        ["url"],
    ),
    _schema(
        "run_command",
        "Run a shell command and return its output.",
        {
            "command": {"type": "string", "description": "Shell command."},
            "timeout": {"type": "integer", "description": "Timeout in seconds."},
        },
        ["command"],
    ),
    _schema(
        "read_file",
        "Read a text file with optional line offset and limit.",
        {
            "path": {"type": "string", "description": "File path."},
            "offset": {"type": "integer", "description": "First line number."},
            "limit": {"type": "integer", "description": "Number of lines."},
        },
        ["path"],
    ),
    _schema(
        "write_file",
        "Write text content to a file.",
        {
            "path": {"type": "string", "description": "File path."},
            "content": {"type": "string", "description": "File content."},
        },
        ["path", "content"],
    ),
    _schema(
        "edit_file",
        "Replace one exact text string in a file.",
        {
            "path": {"type": "string", "description": "File path."},
            "old_string": {"type": "string", "description": "Text to replace."},
            "new_string": {"type": "string", "description": "Replacement text."},
        },
        ["path", "old_string", "new_string"],
    ),
    _schema(
        "list_dir",
        "List files under a directory with an optional glob pattern.",
        {
            "path": {"type": "string", "description": "Directory path."},
            "pattern": {"type": "string", "description": "Glob pattern."},
        },
        ["path"],
    ),
    _schema(
        "grep",
        "Search file contents with a regular expression.",
        {
            "pattern": {"type": "string", "description": "Regular expression."},
            "path": {"type": "string", "description": "Directory or file path."},
            "glob": {"type": "string", "description": "File glob filter."},
        },
        ["pattern"],
    ),
]

TERMIDE_MCP_TOOLS = {
    "terminals",
    "recall",
    "checklist",
    "question",
    "todowrite",
    "task",
    "background_process",
    "plan_exit",
    "suggest",
    "suggest_command",
}

MCP_SERVER_PREFIXES = ("blender", "github", "rea", "openproject")


def _as_dict(args):
    """Return *args* as a dict, parsing one JSON object string if needed."""
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _first(args, names):
    """Return the first present value among *names*."""
    for name in names:
        if name in args and args[name] is not None:
            return args[name]
    return None


def _as_int(value):
    """Return *value* as int when it is a number or numeric string."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def normalize_mcp_name(observed):
    """Return ``mcp__<server>__<tool>`` for a known MCP server name."""
    for server in MCP_SERVER_PREFIXES:
        if observed.startswith(server + "__"):
            rest = observed[len(server) + 2:]
        elif observed.startswith(server + "_"):
            rest = observed[len(server) + 1:]
        else:
            continue
        rest = rest.lstrip("_")
        if rest:
            return f"mcp__{server}__{rest}"
    if observed in TERMIDE_MCP_TOOLS:
        return f"mcp__termide__{observed}"
    return None


def map_tool_call(observed, raw_args):
    """Map one observed tool call to (canonical_name, canonical_args).

    Returns ``None`` when the tool is not in the catalog or the required
    arguments are missing.
    """
    args = _as_dict(raw_args)
    if args is None:
        return None

    if observed in ("bash", "shell"):
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return None
        out = {"command": command}
        timeout = _as_int(args.get("timeout"))
        if timeout is not None:
            out["timeout"] = timeout
        return "run_command", out

    if observed == "read":
        path = _first(args, ("filePath", "path", "file_path"))
        if not isinstance(path, str) or not path.strip():
            return None
        out = {"path": path}
        for key in ("offset", "limit"):
            val = _as_int(args.get(key))
            if val is not None:
                out[key] = val
        return "read_file", out

    if observed == "write":
        path = _first(args, ("filePath", "path"))
        content = args.get("content")
        if not isinstance(path, str) or not isinstance(content, str):
            return None
        return "write_file", {"path": path, "content": content}

    if observed == "edit":
        path = _first(args, ("filePath", "path"))
        old = _first(args, ("oldString", "old_string"))
        new = _first(args, ("newString", "new_string"))
        if not isinstance(path, str) or not isinstance(old, str) \
                or not isinstance(new, str):
            return None
        return "edit_file", {"path": path, "old_string": old, "new_string": new}

    if observed == "grep":
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            return None
        out = {"pattern": pattern}
        path = args.get("path")
        if isinstance(path, str) and path:
            out["path"] = path
        glob = _first(args, ("glob", "include"))
        if isinstance(glob, str) and glob:
            out["glob"] = glob
        return "grep", out

    if observed == "glob":
        pattern = args.get("pattern")
        out = {"path": args.get("path") if isinstance(args.get("path"), str) else "."}
        if isinstance(pattern, str) and pattern:
            out["pattern"] = pattern
        return "list_dir", out

    if observed in ("webfetch", "fetch"):
        url = args.get("url")
        if not isinstance(url, str) or not url:
            return None
        return "web_fetch", {"url": url}

    if observed == "web_search":
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return None
        out = {"query": query}
        max_results = _as_int(_first(args, ("max_results", "limit", "numResults")))
        if max_results is not None:
            out["max_results"] = max_results
        return "web_search", out

    mcp_name = normalize_mcp_name(observed)
    if mcp_name is not None:
        return mcp_name, args
    return None


def _json_type(value):
    """Return a JSON-schema type object for one observed value."""
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if isinstance(value, str):
        return {"type": "string"}
    if isinstance(value, list):
        item_types = {_json_type(v).get("type") for v in value}
        item_types.discard("null")
        if len(item_types) == 1:
            return {"type": "array", "items": {"type": next(iter(item_types))}}
        return {"type": "array"}
    if isinstance(value, dict):
        return {"type": "object"}
    return {"type": "string"}


def infer_parameters(arg_lists, min_calls=1, required_threshold=0.95):
    """Infer a JSON-schema parameters object from call argument dicts."""
    calls = [a for a in arg_lists if isinstance(a, dict)]
    if len(calls) < min_calls or not calls:
        return {"type": "object"}
    key_counts = {}
    key_types = {}
    for args in calls:
        for key, value in args.items():
            key_counts[key] = key_counts.get(key, 0) + 1
            if value is not None:
                t = _json_type(value).get("type", "string")
                key_types.setdefault(key, set()).add(t)
    properties = {}
    for key in sorted(key_counts):
        types = key_types.get(key) or {"string"}
        types = sorted(types)
        properties[key] = {"type": types[0] if len(types) == 1 else types}
    required = sorted(
        key for key, count in key_counts.items()
        if count / len(calls) >= required_threshold
    )
    if not properties:
        return {"type": "object"}
    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def build_tool_schema(name, arg_lists, description=None, min_calls=1,
                      required_threshold=0.95):
    """Build one function tool schema for *name* from observed arguments."""
    if description is None:
        label = name.replace("mcp__", "").replace("__", " ")
        description = f"Call the {label} tool."
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": infer_parameters(
                arg_lists,
                min_calls=min_calls,
                required_threshold=required_threshold,
            ),
        },
    }


def build_mcp_catalog(calls_by_name):
    """Build MCP tool schemas from {name: [arg_dict, ...]}."""
    return {
        name: build_tool_schema(name, arg_lists, min_calls=3)
        for name, arg_lists in sorted(calls_by_name.items())
    }


def builtin_tools():
    """Return a deep copy of the built-in tool schemas."""
    return copy.deepcopy(BUILTIN_TOOLS)


def tools_for_row(used_names, mcp_catalog=None):
    """Return the tools list for one row.

    Built-in tools come first. MCP tools are added only when the row uses
    them. A row with no tool calls gets an empty list.
    """
    if not used_names:
        return []
    tools = builtin_tools()
    mcp_catalog = mcp_catalog or {}
    for name in sorted(set(used_names)):
        if name in BUILTIN_TOOL_NAMES:
            continue
        if name not in mcp_catalog:
            mcp_catalog[name] = build_tool_schema(name, [], min_calls=1)
        tools.append(copy.deepcopy(mcp_catalog[name]))
    return tools
