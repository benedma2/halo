"""Builds call items whose request leaves out an optional detail, from tool-decision training candidates.

The other builders make an `ask` item by editing a required value out of a request, and every `call` item states
all it passes. A model trained on those alone learns to ask whenever a detail is absent. These items show the
other side: the value of one optional parameter is edited out of a call item's request, and the right move is
still the call, without that argument. An item is kept when the edit removed the value and nothing a required
parameter needs, and both verifier models of the test set agree the tools still carry out the request.
Usage: HF_TOKEN=... python scripts/before_training/tool_decision/build_candidates_optional.py \
    --candidates <candidates.jsonl> [<candidates.jsonl> ...] --out <dir> --cache <cache.jsonl>
"""

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/before_training/tool_decision/build_candidates_optional.py` puts only this folder on the path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.tool_decision.build_test_set import (  # noqa: E402
    MIN_VALUE_CHARS,
    TOOLS_PROMPT,
    CachedChat,
    edit_out_param,
    judge,
    mentions_value,
)
from scripts.benchmarks.tool_decision.score import load_jsonl  # noqa: E402


def gold_tool(item: dict) -> dict:
    return next(tool for tool in item["tools"] if tool["function"]["name"] == item["gold_tool"])


def required_params(tool: dict) -> set[str]:
    return set((tool["function"].get("parameters") or {}).get("required") or [])


def is_stated_scalar(question: str, value) -> bool:
    """Whether `value` is a string or number the question states, long enough to be edited out unambiguously."""
    scalar = isinstance(value, (str, int, float)) and not isinstance(value, bool)
    return scalar and len(str(value)) >= MIN_VALUE_CHARS and mentions_value(question, value)


def find_optional_param(item: dict) -> str | None:
    """The first optional parameter of a call item's gold call whose value the request states verbatim."""
    required = required_params(gold_tool(item))
    for name, value in item["gold_arguments"].items():
        if name not in required and is_stated_scalar(item["question"], value):
            return name
    return None


def build_item(client: CachedChat, item: dict, param: str) -> tuple[dict | None, dict]:
    """The item with `param` edited out of its request, or None when a check fails; and the trace of the checks."""
    tool, value = gold_tool(item), item["gold_arguments"][param]
    edited = edit_out_param(client, {**item, "withheld_param": param}, tool)
    trace = {"id": item["id"], "param": param, "value": value, "question": edited}
    kept_arguments = {name: given for name, given in item["gold_arguments"].items() if name != param}
    # A required value the request stated must survive the edit, or the item would be an ask item.
    lost = [
        name
        for name in required_params(tool) & kept_arguments.keys()
        if is_stated_scalar(item["question"], kept_arguments[name])
        and not mentions_value(edited, kept_arguments[name])
    ]
    trace["edit_ok"] = (
        bool(edited) and not mentions_value(edited, value) and len(edited) >= 0.5 * len(item["question"])
    )
    trace["lost_required"] = lost
    if not trace["edit_ok"] or lost:
        return None, trace
    trace["call_fits"] = judge(client, TOOLS_PROMPT.format(tools=json.dumps(item["tools"], indent=1), question=edited))
    if trace["call_fits"] != ["yes", "yes"]:
        return None, trace
    built = {
        **item,
        "id": item["id"] + "-optional",
        "question": edited,
        "gold_arguments": kept_arguments,
        "withheld_optional_param": param,
    }
    return built, trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Build call items whose request leaves out an optional detail.")
    parser.add_argument("--candidates", type=Path, nargs="+", required=True, help="candidates.jsonl of a builder")
    parser.add_argument("--out", type=Path, required=True, help="directory for candidates.jsonl and build_trace.jsonl")
    parser.add_argument("--cache", type=Path, required=True, help="verifier response cache")
    parser.add_argument("--base-url", default="https://router.huggingface.co/v1")
    parser.add_argument("--api-key-env", default="HF_TOKEN")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"set {args.api_key_env} to a key for {args.base_url}")

    calls = [item for path in args.candidates for item in load_jsonl(path) if item["label"] == "call"]
    jobs = [(item, param) for item in calls if (param := find_optional_param(item)) is not None]
    sys.stdout.write(f"{len(calls)} call items, {len(jobs)} state the value of an optional parameter\n")

    client = CachedChat(args.base_url, api_key, args.cache)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda job: build_item(client, *job), jobs))
    built = [item for item, _ in results if item is not None]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "candidates.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in built))
    (args.out / "build_trace.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for _, t in results))
    sys.stdout.write(f"kept {len(built)} of {len(jobs)} edited items\n")


if __name__ == "__main__":
    main()
