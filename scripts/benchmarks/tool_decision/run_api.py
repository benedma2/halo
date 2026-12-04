"""Collects a hosted model's responses to the tool-decision test set through an OpenAI-compatible endpoint.

One request per item: the tools go in the request's `tools` field and the question is the only user turn. The run
resumes from the responses already in --out. Score the file with score.py.
Usage: HF_TOKEN=... python scripts/benchmarks/tool_decision/run_api.py --model <id> --out <responses.jsonl>
"""

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/benchmarks/tool_decision/run_api.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.tool_decision.chat_api import post_chat_completion  # noqa: E402
from scripts.benchmarks.tool_decision.score import load_jsonl  # noqa: E402


def build_request(item: dict, args: argparse.Namespace) -> dict:
    """The chat-completions body for one test item under the run's model, sampling and optional system prompt."""
    messages = [{"role": "user", "content": item["question"]}]
    if args.system:
        messages.insert(0, {"role": "system", "content": args.system})
    body = {
        "model": args.model,
        "messages": messages,
        "tools": item["tools"],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
    }
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    return body


def collect_response(item: dict, args: argparse.Namespace, api_key: str) -> dict:
    """The model's response to one item, reduced to what score.py reads plus the serving provider and stop reason."""
    reply = post_chat_completion(args.base_url, api_key, build_request(item, args))
    choice = reply["choices"][0]
    message = choice["message"]
    return {
        "id": item["id"],
        "tool_calls": [
            {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}
            for call in message.get("tool_calls") or []
        ],
        "content": message.get("content") or "",
        "finish_reason": choice.get("finish_reason"),
        "provider": reply.get("provider"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect a hosted model's tool-decision responses.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test", type=Path, default=Path(__file__).parent / "data" / "test.jsonl")
    parser.add_argument("--system", default="", help="system prompt; none by default")
    parser.add_argument("--reasoning-effort", default="", help="sent as reasoning_effort when set")
    parser.add_argument("--max-tokens", type=int, default=1024)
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
    done = {response["id"] for response in load_jsonl(args.out)} if args.out.exists() else set()
    todo = [item for item in load_jsonl(args.test) if item["id"] not in done]
    print(f"{len(done)} responses on disk, {len(todo)} to collect")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as out, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for response in pool.map(lambda item: collect_response(item, args, api_key), todo):
            out.write(json.dumps(response, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
