"""Builds tool-decision training candidates from ToolACE with the test set's own construction and checks.

Each base row gives up to four items (`call`, `ask`, `decline_near_miss`, `decline_unrelated`) whose label follows
from what was removed, verified by the two models `build_test_set` uses. A base that shares a tool name with the
tool-decision test set is left out. The items hold no assistant turn yet: sample_traces.py collects those.
Usage: HF_TOKEN=... python scripts/before_training/tool_decision/build_candidates.py \
    --source <ToolACE data.json> --out <dir> --cache <cache.jsonl> [--bases 120]
"""

import argparse
import concurrent.futures
import json
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/before_training/tool_decision/build_candidates.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.before_training.tool_decision.toolace_source import comparison_key, find_bases  # noqa: E402
from scripts.benchmarks.tool_decision.build_test_set import CachedChat, build_items, verify_base  # noqa: E402
from scripts.benchmarks.tool_decision.score import load_jsonl  # noqa: E402

TEST_SET = REPO_ROOT / "scripts" / "benchmarks" / "tool_decision" / "data" / "test.jsonl"
SEED = 20261206


def tool_keys(tools: list[dict]) -> set[str]:
    return {comparison_key(tool["function"]["name"]) for tool in tools}


def find_donor(bases: list[dict], index: int) -> dict:
    """The next base, in order, that shares no tool name with base `index`: the source of its unrelated tools."""
    own = tool_keys(bases[index]["tools"])
    for offset in range(1, len(bases)):
        donor = bases[(index + offset) % len(bases)]
        if not own & tool_keys(donor["tools"]):
            return donor
    raise ValueError(f"no base has tools disjoint from those of {bases[index]['base_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build tool-decision training candidates from ToolACE.")
    parser.add_argument("--source", type=Path, required=True, help="data.json of Team-ACE/ToolACE")
    parser.add_argument("--out", type=Path, required=True, help="directory for candidates.jsonl and build_trace.jsonl")
    parser.add_argument("--cache", type=Path, required=True, help="verifier response cache")
    parser.add_argument("--bases", type=int, default=120, help="base rows to verify, drawn with a fixed seed")
    parser.add_argument("--base-url", default="https://router.huggingface.co/v1")
    parser.add_argument("--api-key-env", default="HF_TOKEN")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"set {args.api_key_env} to a key for {args.base_url}")

    eval_keys = set().union(*(tool_keys(item["tools"]) for item in load_jsonl(TEST_SET)))
    parsed = find_bases(json.loads(args.source.read_text()))
    disjoint = [base for base in parsed if not eval_keys & tool_keys(base["tools"])]
    print(f"{len(parsed)} single-call bases, {len(parsed) - len(disjoint)} dropped for a tool name of the test set")
    random.Random(SEED).shuffle(disjoint)
    bases = disjoint[: args.bases]

    client = CachedChat(args.base_url, api_key, args.cache)
    donors = [find_donor(bases, index) for index in range(len(bases))]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        traces = list(pool.map(lambda pair: verify_base(client, *pair), zip(bases, donors, strict=True)))

    items = []
    for index, (base, donor, trace) in enumerate(zip(bases, donors, traces, strict=True)):
        for item in build_items(index, base, donor, trace):
            item["id"] = item["id"].replace("td-", "tdtrain-", 1)
            if item["variant"] in ("call", "ask"):
                item["gold_arguments"] = base["gold_arguments"]
            items.append(item)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "candidates.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    (args.out / "build_trace.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces))
    counts = {}
    for item in items:
        counts[item["variant"]] = counts.get(item["variant"], 0) + 1
    print(f"{len(items)} items from {sum(bool(t['variants']) for t in traces)} of {len(bases)} bases: {counts}")


if __name__ == "__main__":
    main()
