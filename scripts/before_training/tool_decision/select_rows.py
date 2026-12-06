"""Selects training rows from sampled answers to tool-decision candidates, and reports the keep rates.

A sample is kept when it makes the item's right move under the test set's strict score, its reasoning is not
empty, its generation ended on its own, a call passes every published argument, and neither its reasoning nor its
text refers to the sampling prompt, which a training row does not carry. Each item gives one row: its first kept
sample, without the system prompt. A wrong sample of the same item is stored beside it as `rejected`.
Usage: python scripts/before_training/tool_decision/select_rows.py \
    --candidates <candidates.jsonl> --samples <samples.jsonl> --out <dir>
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/before_training/tool_decision/select_rows.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.tool_decision.build_test_set import is_same_value  # noqa: E402
from scripts.benchmarks.tool_decision.score import VARIANTS, load_jsonl, score_response  # noqa: E402

# A trace that leans on the sampling prompt: the row it would give has no such prompt to lean on.
PROMPT_REFERENCE = re.compile(
    r"\bsystem (?:instruction|prompt|message)|\binstructions?\b|\bguidelines?\b|\bpolic(?:y|ies)\b"
    r"|\bI (?:am|was|have been) (?:told|instructed)\b|\bi(?:'m| am) (?:supposed|required) to\b"
    r"|\bthe prompt\b|\binstead of (?:guessing|calling a tool)\b|\bmaking up an answer\b",
    re.IGNORECASE,
)
REASONS = ("wrong_move", "cut_off", "no_reasoning", "wrong_arguments", "refers_to_prompt")


def parse_arguments(raw) -> dict | None:
    """A tool call's arguments as a dict; None when the endpoint returned text that is not a JSON object."""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def passes_gold_arguments(item: dict, sample: dict) -> bool:
    """Whether the sample's one call to the item's tool passes every published argument with its value."""
    calls = [call for call in sample["tool_calls"] if call["name"] == item["gold_tool"]]
    if len(sample["tool_calls"]) != 1 or len(calls) != 1:
        return False
    arguments = parse_arguments(calls[0]["arguments"])
    if arguments is None:
        return False
    for name, value in item["gold_arguments"].items():
        if name not in arguments:
            return False
        given = arguments[name]
        same = is_same_value(given, value) if isinstance(value, (str, int, float)) else given == value
        if not same:
            return False
    return True


def rejection_reason(item: dict, sample: dict) -> str | None:
    """Why a sample gives no training row, as one of REASONS; None when it is kept."""
    if not score_response(item, sample)["strict"]:
        return "wrong_move"
    if sample["finish_reason"] not in ("stop", "tool_calls"):
        return "cut_off"
    if not sample["reasoning"].strip():
        return "no_reasoning"
    if item["variant"] == "call" and not passes_gold_arguments(item, sample):
        return "wrong_arguments"
    if PROMPT_REFERENCE.search(sample["reasoning"]) or PROMPT_REFERENCE.search(sample["content"]):
        return "refers_to_prompt"
    return None


def assistant_turn(sample: dict) -> dict:
    """A sample as an assistant message: reasoning under `reasoning_content`, calls with parsed arguments."""
    turn = {"role": "assistant", "content": sample["content"], "reasoning_content": sample["reasoning"].strip()}
    if sample["tool_calls"]:
        turn["tool_calls"] = [
            {"type": "function", "function": {"name": call["name"], "arguments": parse_arguments(call["arguments"])}}
            for call in sample["tool_calls"]
        ]
    return turn


def select(items: list[dict], samples: list[dict]) -> tuple[list[dict], dict]:
    """The training rows, one per item with a kept sample, and per-variant counts of samples and items."""
    by_item: dict[str, list[dict]] = {}
    for sample in sorted(samples, key=lambda s: (s["id"], s["sample"])):
        by_item.setdefault(sample["id"], []).append(sample)
    rows = []
    blank = {"items": 0, "items_kept": 0, "samples": 0, "kept": 0} | dict.fromkeys(REASONS, 0)
    stats = {variant: dict(blank) for variant in VARIANTS}
    for item in items:
        counts = stats[item["variant"]]
        counts["items"] += 1
        kept, wrong = [], []
        for sample in by_item.get(item["id"], []):
            reason = rejection_reason(item, sample)
            counts["samples"] += 1
            counts["kept" if reason is None else reason] += 1
            if reason is None:
                kept.append(sample)
            elif reason == "wrong_move" and sample["finish_reason"] in ("stop", "tool_calls"):
                wrong.append(sample)
        if not kept:
            continue
        counts["items_kept"] += 1
        row = {
            "id": item["id"],
            "variant": item["variant"],
            "source": item["base_id"],
            "tools": item["tools"],
            "messages": [{"role": "user", "content": item["question"]}, assistant_turn(kept[0])],
        }
        if wrong:
            row["rejected"] = assistant_turn(wrong[0])
        rows.append(row)
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Select tool-decision training rows from sampled answers.")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="directory for rows.jsonl and stats.json")
    args = parser.parse_args()
    rows, stats = select(load_jsonl(args.candidates), load_jsonl(args.samples))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rows.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
