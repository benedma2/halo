"""Picks the prompts for on-policy sampling (v4): a fixed number per variant from verified candidate files, items the
trained model never saw as a training row first, then the rest, with a fixed seed.

    python scripts/before_training/tool_decision/pick_prompts.py --candidates <a.jsonl> <b.jsonl> ... \
        --seen-rows <v3 rows.jsonl> --per-variant call=1500 ask=800 decline_near_miss=1000 decline_unrelated=500 \
        [--always <optional_candidates.jsonl>] --out prompts.jsonl

`--always` files are taken whole (e.g. the optional-detail cases, where a call is right by construction). Items whose
id repeats keep their first copy. Test-set overlap is not checked here: the candidate builders already drop bases
that share a tool name with the test set; rerun the overlap check before training.
"""

import argparse
import collections
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.tool_decision.score import load_jsonl  # noqa: E402

SEED = 20261211


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--seen-rows", type=Path, nargs="*", default=[], help="training rows of the model (ids)")
    parser.add_argument("--per-variant", nargs="+", required=True, help="variant=count")
    parser.add_argument("--always", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    wanted = {k: int(v) for k, v in (pair.split("=") for pair in args.per_variant)}
    seen = {row["id"] for path in args.seen_rows for row in load_jsonl(path)}
    picked, ids = [], set()
    for path in args.always:
        for item in load_jsonl(path):
            if item["id"] not in ids:
                picked.append(item)
                ids.add(item["id"])
    by_variant = collections.defaultdict(list)
    for path in args.candidates:
        for item in load_jsonl(path):
            if item["id"] not in ids:
                by_variant[item["variant"]].append(item)
                ids.add(item["id"])
    rng = random.Random(SEED)
    report = {}
    for variant, count in wanted.items():
        pool = by_variant.get(variant, [])
        unseen = [item for item in pool if item["id"] not in seen]
        known = [item for item in pool if item["id"] in seen]
        rng.shuffle(unseen)
        rng.shuffle(known)
        chosen = (unseen + known)[:count]
        picked += chosen
        report[variant] = {
            "pool": len(pool),
            "unseen": len(unseen),
            "picked": len(chosen),
            "picked_unseen": sum(item["id"] not in seen for item in chosen),
        }
    report["always"] = sum(1 for path in args.always for _ in load_jsonl(path))
    report["total"] = len(picked)
    args.out.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in picked))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
