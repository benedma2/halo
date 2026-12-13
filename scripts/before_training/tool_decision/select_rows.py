"""Selects training rows from sampled answers to tool-decision candidates, and reports the keep rates.

A sample is kept when it makes the item's right move under the test set's strict score, its reasoning is not
empty, its generation ended on its own, a call passes every published argument, and neither its reasoning nor its
text refers to the sampling prompt, which a training row does not carry. Each item gives one row: its first kept
sample, without the system prompt. A wrong answer to the same item is stored beside it as `rejected`, which makes
the row a preference pair: the first complete answer that makes another move, from `--wrong-samples` and then
from `--samples`.

`--hint-samples` adds traces sampled under a hint: an item with no kept sample under the policy prompt takes its
first kept hinted one. `--unprompted` names answers sampled with no system prompt and narrows the set to the items
the model gets wrong unasked at least once, since a row it already answers right teaches the decision little;
`--call-share` then adds back call rows it answers right, drawn with a fixed seed, so the set keeps that share of
plain calls and does not teach the model to stop calling.
Usage: python scripts/before_training/tool_decision/select_rows.py \
    --candidates <candidates.jsonl> --samples <samples.jsonl> --out <dir> \
    [--hint-samples <samples.jsonl>] [--unprompted <samples.jsonl> --call-share 0.33]
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/before_training/tool_decision/select_rows.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.tool_decision.build_test_set import is_same_value  # noqa: E402
from scripts.benchmarks.tool_decision.score import (  # noqa: E402
    VARIANTS,
    is_ask,
    is_decline,
    load_jsonl,
    score_response,
)

# A trace that leans on the sampling prompt: the row it would give has no such prompt to lean on.
PROMPT_REFERENCE = re.compile(
    r"\bsystem (?:instruction|prompt|message)|\binstructions?\b|\bguidelines?\b|\bpolic(?:y|ies)\b"
    r"|\bI (?:am|was|have been) (?:told|instructed)\b|\bi(?:'m| am) (?:supposed|required) to\b"
    r"|\bthe prompt\b|\binstead of (?:guessing|calling a tool)\b|\bmaking up an answer\b"
    r"|\bhint\b|\b(?:do not|don't) (?:call a tool|guess the value|make up an answer)\b|\btell the user so\b",
    re.IGNORECASE,
)
SEED = 20261206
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


def group_by_item(samples: list[dict]) -> dict[str, list[dict]]:
    by_item: dict[str, list[dict]] = {}
    for sample in sorted(samples, key=lambda s: (s["id"], s["sample"])):
        by_item.setdefault(sample["id"], []).append(sample)
    return by_item


def is_usable_wrong(item: dict, sample: dict, prompted: bool) -> bool:
    """Whether a sample can stand as the wrong answer of a pair: a complete answer that makes another move.

    Another move is a call where none is right, no call of the right tool, a question where a refusal is right or
    a refusal where a question is right. An answer that reads as neither or as both is left out, so the right move
    in unusual words is never taught as wrong. Like a kept sample, it has reasoning, and one drawn under a
    system prompt (`prompted`) does not refer to it: a pair must not be told apart by a mention of the prompt.
    """
    if sample["finish_reason"] not in ("stop", "tool_calls") or not sample["reasoning"].strip():
        return False
    if score_response(item, sample)["structural"]:
        asks, declines = is_ask(sample["content"]), is_decline(sample["content"])
        other_move = (declines and not asks) if item["label"] == "ask" else (asks and not declines)
        if item["label"] == "call" or not other_move:
            return False
    refers = PROMPT_REFERENCE.search(sample["reasoning"]) or PROMPT_REFERENCE.search(sample["content"])
    return not (prompted and refers)


def select(
    items: list[dict],
    samples: list[dict],
    hint_samples: list[dict],
    wrong_samples: list[dict] | None = None,
) -> tuple[list[dict], dict]:
    """The training rows, one per item with a kept sample, and per-variant counts of samples and items.

    A row's `trace` says which prompt its sample was drawn under: `policy`, or `hint` where no policy sample is kept.
    Its `rejected` answer, where it has one, is the first usable wrong answer among `wrong_samples` (drawn with no
    system prompt, in the order given), then among `samples`.
    """
    by_item = group_by_item(samples)
    hinted = group_by_item(hint_samples)
    wrong_by_item: dict[str, list[tuple[dict, bool]]] = {}
    for sample in wrong_samples or []:
        wrong_by_item.setdefault(sample["id"], []).append((sample, False))
    for sample in samples:
        wrong_by_item.setdefault(sample["id"], []).append((sample, True))
    rows = []
    blank = {"items": 0, "items_kept": 0, "items_kept_by_hint": 0, "samples": 0, "kept": 0} | dict.fromkeys(REASONS, 0)
    stats = {variant: dict(blank) for variant in VARIANTS}
    for item in items:
        counts = stats[item["variant"]]
        counts["items"] += 1
        kept = []
        for sample in by_item.get(item["id"], []):
            reason = rejection_reason(item, sample)
            counts["samples"] += 1
            counts["kept" if reason is None else reason] += 1
            if reason is None:
                kept.append(sample)
        candidates = wrong_by_item.get(item["id"], [])
        wrong = [sample for sample, prompted in candidates if is_usable_wrong(item, sample, prompted)]
        trace = "policy"
        if not kept:
            kept = [sample for sample in hinted.get(item["id"], []) if rejection_reason(item, sample) is None]
            trace = "hint"
            if not kept:
                continue
            counts["items_kept_by_hint"] += 1
        counts["items_kept"] += 1
        row = {
            "id": item["id"],
            "variant": item["variant"],
            "source": item["base_id"],
            "trace": trace,
            "tools": item["tools"],
            "messages": [{"role": "user", "content": item["question"]}, assistant_turn(kept[0])],
        }
        if wrong:
            row["rejected"] = assistant_turn(wrong[0])
        rows.append(row)
    return rows, stats


def narrow_to_unsolved(
    rows: list[dict], items: list[dict], unprompted: list[dict], call_share: float
) -> tuple[list[dict], dict]:
    """The rows of items the model answers wrong unasked at least once, plus call rows up to `call_share`.

    Raises ValueError when an item with a row has no unprompted sample, or when `call_share` is not in [0, 1).
    """
    if not 0 <= call_share < 1:
        raise ValueError(f"call_share must be in [0, 1), got {call_share}")
    by_id = {item["id"]: item for item in items}
    answers = group_by_item(unprompted)
    unsolved, solved_calls = [], []
    for row in rows:
        if row["id"] not in answers:
            raise ValueError(f"no unprompted sample for {row['id']}")
        if not all(score_response(by_id[row["id"]], sample)["strict"] for sample in answers[row["id"]]):
            unsolved.append(row)
        elif row["variant"] == "call":
            solved_calls.append(row)
    calls = sum(row["variant"] == "call" for row in unsolved)
    # calls + added = call_share * (len(unsolved) + added)
    wanted = max(0, round((call_share * len(unsolved) - calls) / (1 - call_share)))
    random.Random(SEED).shuffle(solved_calls)
    added = solved_calls[:wanted]
    kept_ids = {row["id"] for row in unsolved} | {row["id"] for row in added}
    narrowed = [row for row in rows if row["id"] in kept_ids]
    counts = {
        variant: {
            "rows": sum(row["variant"] == variant for row in narrowed),
            "unsolved": sum(row["variant"] == variant for row in unsolved),
            "by_hint": sum(row["variant"] == variant and row["trace"] == "hint" for row in narrowed),
        }
        for variant in VARIANTS
    }
    return narrowed, counts | {"call_rows_added": len(added), "call_rows_wanted": wanted}


def main() -> None:
    parser = argparse.ArgumentParser(description="Select tool-decision training rows from sampled answers.")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="directory for rows.jsonl and stats.json")
    parser.add_argument("--hint-samples", type=Path, help="samples drawn under sample_traces.py --system-mode hint")
    parser.add_argument(
        "--wrong-samples",
        type=Path,
        nargs="+",
        default=[],
        help="answers sampled with no system prompt, to take a row's `rejected` answer from before --samples",
    )
    parser.add_argument("--unprompted", type=Path, help="samples drawn under sample_traces.py --system-mode none")
    parser.add_argument("--call-share", type=float, default=0.33, help="with --unprompted: the share of call rows")
    args = parser.parse_args()
    items = load_jsonl(args.candidates)
    hint_samples = load_jsonl(args.hint_samples) if args.hint_samples else []
    wrong_samples = [sample for path in args.wrong_samples for sample in load_jsonl(path)]
    rows, stats = select(items, load_jsonl(args.samples), hint_samples, wrong_samples)
    if args.unprompted:
        rows, stats["narrowed"] = narrow_to_unsolved(rows, items, load_jsonl(args.unprompted), args.call_share)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rows.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
