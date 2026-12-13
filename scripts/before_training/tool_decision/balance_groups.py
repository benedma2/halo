"""Rebalances offline-GRPO rows (onpolicy_rows.py's grpo.jsonl) so no one decision dominates training.

Plain GRPO on all decision-mixed groups drifted toward calling (call groups were 314 of 607). v4 was trained on a
rebalanced file: a random 160 call groups, every ask group three times, every decline group once, shuffled. Repeated
rows get a `#r<k>` id suffix so each id stays unique.

Usage: python scripts/before_training/tool_decision/balance_groups.py --rows <grpo.jsonl> --out <grpo_balanced.jsonl> \
    [--calls 160] [--ask-repeats 3] [--seed 20261212]
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def balance(rows: list[dict], calls: int, ask_repeats: int, seed: int) -> list[dict]:
    """The balanced rows, in the exact order and with the exact ids v4 was trained on (for the default arguments)."""
    rng = random.Random(seed)
    call = [r for r in rows if r["variant"] == "call"]
    rng.shuffle(call)
    ask = [r for r in rows if r["variant"] == "ask"]
    decline = [r for r in rows if r["variant"].startswith("decline")]
    out = call[:calls] + ask * ask_repeats + decline
    rng.shuffle(out)
    return [{**r, "id": f"{r['id']}#r{k}"} for k, r in enumerate(out)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--calls", type=int, default=160)
    parser.add_argument("--ask-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.rows).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = balance(rows, args.calls, args.ask_repeats, args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(out), dict(Counter(r["variant"] for r in out)))


if __name__ == "__main__":
    main()
