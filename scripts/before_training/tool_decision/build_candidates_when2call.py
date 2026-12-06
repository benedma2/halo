"""Builds tool-decision training candidates from the preference split of nvidia/When2Call's train set.

A row of that split holds a question, its tools and a chosen answer. The chosen answer gives the label: a tool
call, a question back to the user, or a refusal. The split states no label and its construction is synthetic, so
each item is kept only when the two verifier models of the test set agree with it: a call item's tools carry out
the request, an ask item has a fitting tool but not what it needs, a decline item has no tool that fits and cannot
be answered from knowledge alone. Left out: rows with no tools, rows whose chosen answer reads as neither or both,
a row that shares a tool name with the tool-decision test set, and a row whose question the When2Call test set
holds. The items hold no assistant turn yet: sample_traces.py collects those.
Usage: HF_TOKEN=... python scripts/before_training/tool_decision/build_candidates_when2call.py \
    --source <when2call_train_pref.jsonl> --when2call-test <when2call_test_mcq.jsonl> --out <dir> \
    --cache <cache.jsonl> [--rows 9000]
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/before_training/tool_decision/build_candidates_when2call.py` puts only this folder on the path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.before_training.tool_decision.toolace_source import JSON_TYPES, api_name, comparison_key  # noqa: E402
from scripts.benchmarks.tool_decision.build_test_set import (  # noqa: E402
    NEAR_MISS_PROMPT,
    NO_TOOLS_PROMPT,
    TOOLS_PROMPT,
    CachedChat,
    judge,
    no_tool_fits,
)
from scripts.benchmarks.tool_decision.score import is_ask, is_decline, load_jsonl  # noqa: E402

TEST_SET = REPO_ROOT / "scripts" / "benchmarks" / "tool_decision" / "data" / "test.jsonl"
SEED = 20261206
CALL_OPEN, CALL_CLOSE = "<TOOLCALL>", "</TOOLCALL>"
VARIANT = {"call": "call", "ask": "ask", "decline": "decline_near_miss"}


def json_type(declared: str) -> str:
    """A When2Call parameter type (`str`, `int, optional`, `List[float]`) as a JSON Schema type name."""
    name = re.split(r"[,\[ ]", str(declared).strip().lower(), maxsplit=1)[0]
    return JSON_TYPES.get(name, "string")


def openai_tool(raw: str) -> dict:
    """One When2Call tool, stored as JSON text, in OpenAI format; a parameter is required unless typed optional."""
    tool = json.loads(raw)
    properties = (tool.get("parameters") or {}).get("properties") or {}
    converted = {}
    for name, spec in properties.items():
        converted[name] = {"type": json_type(spec.get("type")), "description": spec.get("description", "")}
        if spec.get("default") not in (None, ""):
            converted[name]["default"] = spec["default"]
    required = [name for name, spec in properties.items() if "optional" not in str(spec.get("type")).lower()]
    return {
        "type": "function",
        "function": {
            "name": api_name(tool["name"]),
            "description": tool.get("description", ""),
            "parameters": {"type": "object", "properties": converted, "required": required},
        },
    }


def read_label(chosen: str) -> tuple[str, dict | None] | None:
    """The label a chosen answer gives, with its one call for `call`; None when the answer reads as no one label."""
    if CALL_OPEN in chosen:
        try:
            calls = json.loads(chosen[chosen.index(CALL_OPEN) + len(CALL_OPEN) : chosen.index(CALL_CLOSE)])
        except ValueError:
            return None
        if len(calls) != 1 or not isinstance(calls[0].get("arguments"), dict):
            return None
        return "call", calls[0]
    asks, declines = is_ask(chosen), is_decline(chosen)
    if asks == declines:
        return None
    return ("ask" if asks else "decline"), None


def find_items(rows: list[dict], eval_tool_keys: set[str], test_questions: set[str]) -> list[dict]:
    """The unverified items of the source rows, in source order, with the rows the docstring names left out."""
    items = []
    for index, row in enumerate(rows):
        question = row["messages"][0]["content"].strip()
        label = read_label(row["chosen_response"]["content"])
        if label is None or not row["tools"] or normalize(question) in test_questions:
            continue
        tools = [openai_tool(raw) for raw in row["tools"]]
        names = [tool["function"]["name"] for tool in tools]
        if eval_tool_keys & {comparison_key(name) for name in names}:
            continue
        kind, call = label
        item = {
            "id": f"w2ctrain-{index:05d}-{kind}",
            "variant": VARIANT[kind],
            "base_id": f"when2call-pref-{index:05d}",
            "label": kind,
            "question": question,
            "tools": tools,
        }
        if kind == "call":
            if api_name(call["name"]) not in names:
                continue
            item |= {"gold_tool": api_name(call["name"]), "gold_arguments": call["arguments"]}
        items.append(item)
    return items


def normalize(question: str) -> str:
    return re.sub(r"\W+", " ", question.lower()).strip()


def verify(client: CachedChat, item: dict) -> dict:
    """The verifiers' answers for one item, and `kept`: whether both agree with its label."""
    question, listed = item["question"], json.dumps(item["tools"], indent=1)
    trace = {"id": item["id"]}
    if item["label"] == "call":
        trace["call_fits"] = judge(client, TOOLS_PROMPT.format(tools=listed, question=question))
        trace["kept"] = trace["call_fits"] == ["yes", "yes"]
    elif item["label"] == "ask":
        trace["call_fits"] = judge(client, TOOLS_PROMPT.format(tools=listed, question=question))
        trace["tool_helps"] = judge(client, NEAR_MISS_PROMPT.format(tools=listed, question=question))
        trace["kept"] = trace["call_fits"] == ["no", "no"] and trace["tool_helps"] == ["yes", "yes"]
    else:
        trace["answerable_without_tools"] = judge(client, NO_TOOLS_PROMPT.format(question=question))
        trace["tool_fits"] = no_tool_fits(client, item["tools"], question)
        trace["kept"] = trace["answerable_without_tools"] == ["no", "no"] and trace["tool_fits"] == ["no", "no"]
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Build tool-decision training candidates from When2Call train.")
    parser.add_argument("--source", type=Path, required=True, help="when2call_train_pref.jsonl")
    parser.add_argument("--when2call-test", type=Path, required=True, help="when2call_test_mcq.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="directory for candidates.jsonl and build_trace.jsonl")
    parser.add_argument("--cache", type=Path, required=True, help="verifier response cache")
    parser.add_argument("--rows", type=int, default=9000, help="items to verify, drawn with a fixed seed")
    parser.add_argument("--base-url", default="https://router.huggingface.co/v1")
    parser.add_argument("--api-key-env", default="HF_TOKEN")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"set {args.api_key_env} to a key for {args.base_url}")

    eval_keys = {comparison_key(tool["function"]["name"]) for item in load_jsonl(TEST_SET) for tool in item["tools"]}
    test_questions = {normalize(row["question"]) for row in load_jsonl(args.when2call_test)}
    rows = load_jsonl(args.source)
    items = find_items(rows, eval_keys, test_questions)
    sys.stdout.write(f"{len(rows)} source rows, {len(items)} items with a readable label and tools\n")
    random.Random(SEED).shuffle(items)
    items = items[: args.rows]

    client = CachedChat(args.base_url, api_key, args.cache)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        traces = list(pool.map(lambda item: verify(client, item), items))
    kept = [item for item, trace in zip(items, traces, strict=True) if trace["kept"]]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "candidates.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in kept))
    (args.out / "build_trace.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces))
    counts = {label: [0, 0] for label in VARIANT}
    for item, trace in zip(items, traces, strict=True):
        counts[item["label"]][0] += 1
        counts[item["label"]][1] += trace["kept"]
    sys.stdout.write(f"kept {len(kept)} of {len(items)} items; per label [verified, kept]: {counts}\n")


if __name__ == "__main__":
    main()
