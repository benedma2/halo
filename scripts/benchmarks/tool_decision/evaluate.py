"""Scores one model on the tool-decision test set in one command: local generation, then the judge-free score.

It needs one GPU and no token: the model, the adapter and the test set are public, and nothing is uploaded. The
base model is scored when no adapter is given. The answers and the summary go to `--out`, outside the checkout.
Usage: python scripts/benchmarks/tool_decision/evaluate.py [--adapter <Hub repo or directory>] [--seed 0]
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# `python scripts/benchmarks/tool_decision/evaluate.py` puts only this folder on the import path.
sys.path.insert(0, str(HERE.parents[2]))
from scripts.benchmarks.tool_decision.score import load_jsonl, summarize  # noqa: E402

MODEL = "google/gemma-4-26B-A4B-it"
TEST = HERE / "data" / "test.jsonl"
CHAT_TEMPLATE = HERE.parents[2] / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"


def check_test_set(test: Path = TEST) -> None:
    """Raises ValueError when the frozen test set differs from its recorded digest."""
    recorded = (test.parent / "test.sha256").read_text().split()[0]
    found = hashlib.sha256(test.read_bytes()).hexdigest()
    if found != recorded:
        raise ValueError(f"{test} has sha256 {found}, expected {recorded}: the frozen test set was changed")


def run_label(adapter: str, seed: int) -> str:
    """The file stem of one run: the adapter's last path part, or `base`, and the seed."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", adapter.rstrip("/").split("/")[-1]) if adapter else "base"
    return f"{name}.seed{seed}"


def generation_command(args: argparse.Namespace, prefix: Path, test: Path = TEST) -> list[str]:
    """The run_local.py call for one sample of every item: thinking on, no system prompt, model-card sampling."""
    command = [
        sys.executable,
        str(HERE / "run_local.py"),
        f"--model={args.model}",
        f"--chat-template={CHAT_TEMPLATE}",
        f"--test={test}",
        f"--out={prefix}",
        "--samples=1",
        f"--seed={args.seed}",
        f"--batch-size={args.batch_size}",
    ]
    if args.adapter:
        command.append(f"--adapter={args.adapter}")
    return command


def report(items: list[dict], responses: list[dict], args: argparse.Namespace) -> dict:
    """The score of one run with what fixes it; raises KeyError when an item has no response."""
    summary = summarize(items, {response["id"]: response for response in responses})
    return {
        "model": args.model,
        "adapter": args.adapter,
        "seed": args.seed,
        "structural_accuracy": summary["structural_accuracy"],
        "unwanted_call_rate": summary["unwanted_call_rate"],
        "strict_accuracy": summary["strict_accuracy"],
        "cut_off_responses": sum(response.get("finish_reason") == "length" for response in responses),
        **{key: value for key, value in summary.items() if key not in ("structural_accuracy", "strict_accuracy")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a model on the tool-decision test set, without a judge.")
    parser.add_argument("--adapter", default="", help="a PEFT adapter: a Hub repo or a directory; none = base model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "tool-decision-eval")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--limit", type=int, default=0, help="N items spread over the set: a smoke run, not a score to report"
    )
    args = parser.parse_args()

    check_test_set()
    items = load_jsonl(TEST)
    prefix = args.out / run_label(args.adapter, args.seed)
    test = TEST
    if args.limit:
        items = items[:: max(1, len(items) // args.limit)][: args.limit]  # spread over the four item types
        test = Path(f"{prefix}.test.jsonl")
        test.parent.mkdir(parents=True, exist_ok=True)
        test.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items))
    subprocess.run(generation_command(args, prefix, test), check=True)
    summary = report(items, load_jsonl(Path(f"{prefix}.1.jsonl")), args)
    text = json.dumps(summary, indent=2)
    Path(f"{prefix}.score.json").write_text(text + "\n")
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
