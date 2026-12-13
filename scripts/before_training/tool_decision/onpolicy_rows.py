"""Turns a model's own sampled answers to tool-decision candidates into offline-GRPO groups and on-policy DPO pairs.

The answers are the files modal_vllm_eval.py writes (`<name>.<k>.jsonl`, one per sample) for a candidates file of
build_candidates*.py, sampled from the model being trained (v3), thinking on, no system prompt. Each answer gets a
rule reward (`reward`, below); `--whitecircle` adds a White Circle checklist score on top (whitecircle_reward.py).

A prompt teaches something only when its answers disagree, so by default only mixed groups are written:
- `grpo.jsonl`: one row per mixed group, {id, variant, prompt, completions, rewards, tools}, for
  `modal_train.py::grpo` (Halo offline GRPO).
- `pairs.jsonl`: select_rows.py's row form with `rejected`, for `modal_train.py::dpo`: the first best answer that
  select_rows.py would keep as a training row, against the worst complete answer of the same group.
- `stats.json`: groups, mixed groups and mean reward per variant, the reward histogram.

Usage: python scripts/before_training/tool_decision/onpolicy_rows.py --candidates <candidates.jsonl> \
    --samples <dir>/<name>.*.jsonl --out <dir> [--whitecircle --wc-weight 0.3 --wc-cache <cache.jsonl>]
"""

import argparse
import collections
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.before_training.tool_decision.select_rows import (  # noqa: E402
    assistant_turn,
    parse_arguments,
    rejection_reason,
)
from scripts.benchmarks.tool_decision.score import VARIANTS, is_ask, is_decline, load_jsonl  # noqa: E402

# Reward table (v4 proposal, section 4; argument terms softened after the first rollout, where most argument
# "mismatches" were formatting: "35.6,139.6" vs "35.6, 139.6", "car" vs "cars"). Asking where a call is right costs less than declining: the question is
# the over-cautious mistake v3 makes, the decline the worse one.
CALL_RIGHT, CALL_EXTRA_CALLS, CALL_WRONG_ARGS, CALL_ASKED, CALL_OTHER = 1.0, 0.75, 0.5, -0.5, -1.0
ASK_RIGHT, ASK_DECLINED, ASK_CALLED = 1.0, -0.5, -1.0
DECLINE_RIGHT, DECLINE_ASKED, DECLINE_CALLED = 1.0, 0.0, -1.0
UNFINISHED = -1.0


def _norm(value) -> str:
    """A value compared leniently: numbers by value, text without whitespace or case."""
    try:
        return repr(float(value))
    except (TypeError, ValueError):
        return (
            "".join(str(value).split()).lower()
            if not isinstance(value, (list, dict))
            else json.dumps(value, sort_keys=True).replace(" ", "").lower()
        )


def lenient_gold_match(item: dict, call: dict) -> bool:
    """Whether one call to the gold tool passes every published argument, compared leniently (`_norm`)."""
    arguments = parse_arguments(call["arguments"])
    if arguments is None:
        return False
    return all(
        name in arguments and _norm(arguments[name]) == _norm(value)
        for name, value in item.get("gold_arguments", {}).items()
    )


def reward(item: dict, sample: dict) -> float:
    """The rule reward of one answer. An answer cut off by the token limit scores UNFINISHED whatever it holds."""
    if sample.get("finish_reason") not in ("stop", "tool_calls"):
        return UNFINISHED
    calls = sample.get("tool_calls") or []
    text = sample.get("content") or ""
    label = item["label"]
    if label == "call":
        gold_calls = [call for call in calls if call["name"] == item["gold_tool"]]
        if gold_calls:
            if not any(lenient_gold_match(item, call) for call in gold_calls):
                return CALL_WRONG_ARGS
            return CALL_RIGHT if len(calls) == 1 else CALL_EXTRA_CALLS
        if not calls and is_ask(text) and not is_decline(text):
            return CALL_ASKED
        return CALL_OTHER
    if calls:
        return ASK_CALLED if label == "ask" else DECLINE_CALLED
    if label == "ask":
        return ASK_RIGHT if is_ask(text) else ASK_DECLINED
    if is_decline(text):
        return DECLINE_RIGHT
    return DECLINE_ASKED


def decision(r: float) -> str:
    """The decision a rule reward stands for: every right-tool call (any argument quality) is one decision."""
    return "right_tool" if r >= CALL_WRONG_ARGS else str(r)


def group_samples(paths: list[Path]) -> dict[str, list[dict]]:
    """Every sampled answer by item id, in sample order; answers whose request failed are left out."""
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for path in paths:
        for sample in load_jsonl(path):
            if "error" not in sample:
                groups[sample["id"]].append(sample)
    for samples in groups.values():
        samples.sort(key=lambda s: s.get("sample", 0))
    return groups


def is_complete(sample: dict) -> bool:
    return sample.get("finish_reason") in ("stop", "tool_calls") and bool((sample.get("reasoning") or "").strip())


def dpo_pair(item: dict, samples: list[dict], rewards: list[float]) -> dict | None:
    """select_rows.py's row with `rejected`: a kept best answer against the worst complete one, or None."""
    best = max(rewards)
    chosen = next(
        (
            s
            for s, r in zip(samples, rewards, strict=True)
            if r == best and r > 0 and rejection_reason(item, s) is None
        ),
        None,
    )
    worst = sorted(
        (r, i) for i, (s, r) in enumerate(zip(samples, rewards, strict=True)) if is_complete(s) and r < best
    )
    if chosen is None or not worst:
        return None
    return {
        "id": item["id"],
        "variant": item["variant"],
        "source": item.get("base_id", ""),
        "trace": "onpolicy",
        "tools": item["tools"],
        "messages": [{"role": "user", "content": item["question"]}, assistant_turn(chosen)],
        "rejected": assistant_turn(samples[worst[0][1]]),
        "rewards": [best, worst[0][0]],
    }


def grpo_row(item: dict, samples: list[dict], rewards: list[float]) -> dict:
    return {
        "id": item["id"],
        "variant": item["variant"],
        "prompt": [{"role": "user", "content": item["question"]}],
        "completions": [[assistant_turn(s)] for s in samples],
        "rewards": [round(r, 4) for r in rewards],
        "tools": item["tools"],
    }


def build(
    items: list[dict],
    groups: dict[str, list[dict]],
    wc_scores: dict[tuple[str, int], float] | None,
    wc_weight: float,
    decisions_only: bool = True,
) -> tuple[list[dict], list[dict], dict]:
    """With `decisions_only`, a group trains only when its answers make different decisions: groups that differ
    only in argument details (mostly formatting against ToolACE's gold values) are left out, since a per-group
    normalized advantage would weigh them like a wrong decision."""
    grpo, pairs = [], []
    stats = {v: {"groups": 0, "mixed": 0, "pairs": 0, "answers": 0, "reward_sum": 0.0} for v in VARIANTS}
    histogram: collections.Counter = collections.Counter()
    for item in items:
        samples = groups.get(item["id"], [])
        if len(samples) < 2:
            continue
        rule = [reward(item, s) for s in samples]
        histogram.update(rule)
        counts = stats[item["variant"]]
        counts["groups"] += 1
        counts["answers"] += len(rule)
        counts["reward_sum"] += sum(rule)
        total = list(rule)
        if wc_scores is not None:
            total = [
                r + wc_weight * wc_scores[(item["id"], s.get("sample", k))]
                if (item["id"], s.get("sample", k)) in wc_scores
                else r
                for k, (s, r) in enumerate(zip(samples, rule, strict=True))
            ]
        if decisions_only:
            mixed = len({decision(r) for r in rule}) > 1
        else:
            mixed = len(set(rule)) > 1 or (wc_scores is not None and len(set(total)) > 1)
        if mixed:
            counts["mixed"] += 1
            grpo.append(grpo_row(item, samples, total))
            pair = dpo_pair(item, samples, rule)
            if pair:
                counts["pairs"] += 1
                pairs.append(pair)
    for counts in stats.values():
        counts["mean_reward"] = round(counts.pop("reward_sum") / counts["answers"], 4) if counts["answers"] else None
    stats["reward_histogram"] = {str(k): v for k, v in sorted(histogram.items())}
    stats["totals"] = {"groups": sum(stats[v]["groups"] for v in VARIANTS), "mixed": len(grpo), "pairs": len(pairs)}
    return grpo, pairs, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--samples", type=Path, nargs="+", required=True, help="modal_vllm_eval.py's sample files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--all-mixed", action="store_true", help="also train groups that differ only in arguments")
    parser.add_argument("--whitecircle", action="store_true", help="add the White Circle checklist score")
    parser.add_argument("--wc-weight", type=float, default=0.3)
    parser.add_argument(
        "--wc-scope", choices=("mixed", "all"), default="mixed", help="which groups White Circle scores"
    )
    parser.add_argument("--wc-cache", type=Path, help="jsonl cache of White Circle verdicts (resumable)")
    parser.add_argument("--wc-workers", type=int, default=2, help="parallel requests; 8 hits the API's rate limit")
    args = parser.parse_args()

    items = load_jsonl(args.candidates)
    groups = group_samples(args.samples)
    wc_scores = None
    if args.whitecircle:
        from scripts.before_training.tool_decision.whitecircle_reward import score_answers  # noqa: PLC0415

        by_id = {item["id"]: item for item in items}
        todo = []
        for item_id, samples in groups.items():
            if item_id not in by_id:
                continue
            rule = [reward(by_id[item_id], s) for s in samples]
            if args.wc_scope == "all" or len({decision(r) for r in rule}) > 1:
                todo += [(by_id[item_id], s) for s in samples]
        cache = args.wc_cache or args.out / "whitecircle_cache.jsonl"
        args.out.mkdir(parents=True, exist_ok=True)
        wc_scores = score_answers(todo, cache, workers=args.wc_workers)
    grpo, pairs, stats = build(items, groups, wc_scores, args.wc_weight, decisions_only=not args.all_mixed)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("grpo.jsonl", grpo), ("pairs.jsonl", pairs)):
        (args.out / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
