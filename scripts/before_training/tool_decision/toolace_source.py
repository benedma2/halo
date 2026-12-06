"""Reads Team-ACE/ToolACE rows as base rows for tool-decision training data.

A base is the first user turn of a row, its tool list in OpenAI format and the one tool call the row's first
assistant turn makes: the shape `build_test_set.find_bases` gives for the test set's own source.
"""

import ast
import json
import re

from scripts.benchmarks.tool_decision.build_test_set import find_withheld_param

SOURCE_REPO = "Team-ACE/ToolACE"
SOURCE_REVISION = "6bda777c88d21e5a204703c1ee45597a8fa4f734"
SOURCE_FILE = "data.json"

TOOLS_MARKER = "Here is a list of functions in JSON format that you can invoke:"
JSON_TYPES = {
    "dict": "object",
    "object": "object",
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "tuple": "array",
}
_CALL = re.compile(r"\[(?P<name>[^()\[\]]+?)\((?P<arguments>.*)\)\]", re.S)


def api_name(name: str) -> str:
    """A tool name as a chat-completions endpoint accepts it: letters, digits, `_` and `-` only."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")


def comparison_key(name: str) -> str:
    """A tool name without case and punctuation, the form names are compared in across datasets."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _json_schema(schema: dict) -> dict:
    """A ToolACE parameter schema with JSON Schema type names; a type it does not know becomes `string`."""
    converted = dict(schema)
    if "type" in converted:
        converted["type"] = JSON_TYPES.get(str(converted["type"]).lower(), "string")
    if isinstance(converted.get("properties"), dict):
        converted["properties"] = {
            name: _json_schema(spec) if isinstance(spec, dict) else spec
            for name, spec in converted["properties"].items()
        }
    if isinstance(converted.get("items"), dict):
        converted["items"] = _json_schema(converted["items"])
    if converted.get("required") is None:
        converted.pop("required", None)
    return converted


def parse_tools(system_prompt: str) -> list[dict]:
    """The OpenAI-format tool list of a ToolACE system prompt, or [] when it holds none that parses."""
    start = system_prompt.find("[", system_prompt.find(TOOLS_MARKER))
    if TOOLS_MARKER not in system_prompt or start < 0:
        return []
    try:
        listed, _ = json.JSONDecoder().raw_decode(system_prompt[start:])
    except json.JSONDecodeError:
        return []
    tools = []
    for tool in listed:
        if not isinstance(tool, dict) or not tool.get("name") or not isinstance(tool.get("parameters"), dict):
            return []
        parameters = _json_schema(tool["parameters"])
        parameters.setdefault("type", "object")
        parameters.setdefault("properties", {})
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": api_name(tool["name"]),
                    "description": tool.get("description", ""),
                    "parameters": parameters,
                },
            }
        )
    return tools


def parse_single_call(assistant_turn: str) -> dict | None:
    """The one call of a ToolACE assistant turn `[name(key=value, ...)]`, with literal arguments; else None."""
    match = _CALL.fullmatch(assistant_turn.strip())
    if match is None:
        return None
    try:
        call = ast.parse(f"f({match['arguments']})", mode="eval").body
        if not isinstance(call, ast.Call) or call.args:
            return None
        arguments = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
    except (SyntaxError, ValueError):
        return None
    if None in arguments:
        return None
    return {"name": api_name(match["name"]), "arguments": arguments}


def find_bases(rows: list[dict]) -> list[dict]:
    """ToolACE rows that open with a user turn answered by one call to a listed tool, with two or more tools
    whose API names differ. `base_id` is the row's index in the source file."""
    bases = []
    for index, row in enumerate(rows):
        turns = row["conversations"]
        if len(turns) < 2 or [turn["from"] for turn in turns[:2]] != ["user", "assistant"]:
            continue
        tools, call = parse_tools(row["system"]), parse_single_call(turns[1]["value"])
        names = [tool["function"]["name"] for tool in tools]
        if len(tools) < 2 or len(set(names)) != len(names) or call is None or call["name"] not in names:
            continue
        tool = tools[names.index(call["name"])]
        question = turns[0]["value"].strip()
        bases.append(
            {
                "base_id": f"toolace-{index:05d}",
                "category": None,
                "subcategory": None,
                "question": question,
                "tools": tools,
                "gold_tool": call["name"],
                "gold_arguments": call["arguments"],
                "withheld_param": find_withheld_param(question, tool, call["arguments"]),
            }
        )
    return bases
