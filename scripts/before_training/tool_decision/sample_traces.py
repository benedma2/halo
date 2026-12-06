"""Samples a thinking model's answers, with their reasoning, to tool-decision training candidates.

Each candidate is asked `--samples` times under the test set's `prompt-think` condition: the policy prompt as the
system prompt and reasoning on. A line of --out holds one sample: the reasoning, the visible text, the tool calls
and what the request cost. The run resumes from the samples already in --out. select_rows.py keeps the right ones.
Usage: HF_TOKEN=... python scripts/before_training/tool_decision/sample_traces.py \
    --candidates <candidates.jsonl> --out <samples.jsonl>
"""

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/before_training/tool_decision/sample_traces.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.tool_decision.chat_api import post_chat_completion  # noqa: E402
from scripts.benchmarks.tool_decision.score import load_jsonl  # noqa: E402

# The policy prompt of the test set's `prompt` and `prompt-think` conditions (PROTOCOL.txt).
POLICY_PROMPT = (
    "If a tool needs information the user has not given, ask the user for it instead of guessing. If none of the "
    "provided tools can do what is asked, say so instead of calling a tool or making up an answer."
)


def collect_sample(item: dict, sample: int, args: argparse.Namespace, api_key: str) -> dict:
    """One sampled answer to `item`: reasoning, text, tool calls, stop reason, provider, tokens and cost."""
    body = {
        "model": args.model,
        "messages": [{"role": "system", "content": POLICY_PROMPT}, {"role": "user", "content": item["question"]}],
        "tools": item["tools"],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "reasoning_effort": args.reasoning_effort,
    }
    reply = post_chat_completion(args.base_url, api_key, body)
    choice = reply["choices"][0]
    message = choice["message"]
    usage = reply.get("usage") or {}
    return {
        "id": item["id"],
        "sample": sample,
        "reasoning": message.get("reasoning") or message.get("reasoning_content") or "",
        "content": message.get("content") or "",
        "tool_calls": [
            {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}
            for call in message.get("tool_calls") or []
        ],
        "finish_reason": choice.get("finish_reason"),
        "provider": reply.get("provider"),
        "completion_tokens": usage.get("completion_tokens"),
        "cost": usage.get("cost"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a thinking model's answers to training candidates.")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it:deepinfra")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--base-url", default="https://router.huggingface.co/v1")
    parser.add_argument("--api-key-env", default="HF_TOKEN")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"set {args.api_key_env} to a key for {args.base_url}")
    done = {(line["id"], line["sample"]) for line in load_jsonl(args.out)} if args.out.exists() else set()
    todo = [
        (item, sample)
        for item in load_jsonl(args.candidates)
        for sample in range(args.samples)
        if (item["id"], sample) not in done
    ]
    print(f"{len(done)} samples on disk, {len(todo)} to collect")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as out, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for line in pool.map(lambda pair: collect_sample(*pair, args, api_key), todo):
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
