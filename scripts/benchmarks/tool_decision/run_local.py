"""Collects a local model's responses to the tool-decision test set with plain transformers, on one GPU.

The counterpart of run_api.py for a model no endpoint serves, such as a base model with a trained LoRA adapter.
Each item is rendered with its tools through the chat template and sampled `--samples` times; sample k goes to
`<out>.<k>.jsonl` in the form score.py reads. Tool calls are read from Gemma 4's native call tokens.
Usage: python scripts/benchmarks/tool_decision/run_local.py --model google/gemma-4-26B-A4B-it \
    [--adapter <checkpoint dir>] --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
    --out <prefix> [--test <test.jsonl>] [--system "<prompt>"] [--no-thinking]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

STOP_TOKENS = ("<eos>", "<turn|>", "<|tool_response>")
TOOL_CALL = re.compile(r"<\|tool_call>call:([^{\s]+)\{(.*?)\}<tool_call\|>", re.DOTALL)
THOUGHT = re.compile(r"<\|channel>thought\n(.*?)(?:<channel\|>|$)", re.DOTALL)
SPECIAL = re.compile(r"<eos>|<turn\|>|<pad>|<\|tool_response>|<bos>")


def parse_generation(text: str) -> dict:
    """The reasoning, the visible text and the tool calls of one generated model turn."""
    thought = THOUGHT.search(text)
    answer = text[thought.end() :] if thought else text
    calls = [{"name": name, "arguments": arguments} for name, arguments in TOOL_CALL.findall(answer)]
    return {
        "tool_calls": calls,
        "content": SPECIAL.sub("", TOOL_CALL.sub("", answer)).strip(),
        "reasoning": thought.group(1).strip() if thought else "",
    }


def load_model(args: argparse.Namespace):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.chat_template:
        tokenizer.chat_template = Path(args.chat_template).read_text()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<pad>"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    if args.adapter:
        from peft import PeftModel  # noqa: PLC0415 — only a run with an adapter needs peft

        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    return tokenizer, model.eval()


def render(tokenizer, item: dict, args: argparse.Namespace) -> str:
    messages = [{"role": "user", "content": item["question"]}]
    if args.system:
        messages.insert(0, {"role": "system", "content": args.system})
    return tokenizer.apply_chat_template(
        messages,
        tools=item["tools"] or None,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=not args.no_thinking,
    )


def generate_batch(tokenizer, model, prompts: list[str], stop_ids: list[int], args: argparse.Namespace) -> list[dict]:
    """One sampled model turn per prompt, parsed, with how its generation ended."""
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=stop_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = []
    for row in output[:, inputs.input_ids.shape[1] :]:
        new_ids = row.tolist()
        stopped = any(token in stop_ids for token in new_ids)
        text = tokenizer.decode(new_ids, skip_special_tokens=False)
        generated.append(
            {
                **parse_generation(text),
                "finish_reason": "stop" if stopped else "length",
                "raw": "" if stopped else SPECIAL.sub("", text),
            }
        )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect a local model's tool-decision responses.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default="", help="a PEFT adapter directory to merge into the model")
    parser.add_argument("--chat-template", default="", help="a .jinja file that replaces the tokenizer's template")
    parser.add_argument("--out", required=True, help="prefix: sample k is written to <out>.<k>.jsonl")
    parser.add_argument("--test", type=Path, default=Path(__file__).parent / "data" / "test.jsonl")
    parser.add_argument("--system", default="", help="system prompt; none by default")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="first N items only")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    items = [json.loads(line) for line in args.test.read_text().splitlines() if line.strip()]
    if args.limit:
        items = items[: args.limit]
    tokenizer, model = load_model(args)
    stop_ids = [tokenizer.convert_tokens_to_ids(token) for token in STOP_TOKENS]
    torch.manual_seed(args.seed)

    jobs = [(item, sample, render(tokenizer, item, args)) for item in items for sample in range(1, args.samples + 1)]
    jobs.sort(key=lambda job: len(job[2]))  # a batch of prompts of similar length wastes little padding
    lines = {sample: [] for sample in range(1, args.samples + 1)}
    pending = [jobs[start : start + args.batch_size] for start in range(0, len(jobs), args.batch_size)]
    done = 0
    while pending:
        batch = pending.pop(0)
        try:
            generated = generate_batch(tokenizer, model, [prompt for _, _, prompt in batch], stop_ids, args)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            pending[:0] = [batch[: len(batch) // 2], batch[len(batch) // 2 :]]
            sys.stdout.write(f"out of memory at {len(batch)} prompts: halving the batch\n")
            continue
        for (item, sample, _), line in zip(batch, generated, strict=True):
            lines[sample].append({"id": item["id"], **line})
        done += len(batch)
        sys.stdout.write(f"{done}/{len(jobs)} generations\n")
        sys.stdout.flush()

    order = {item["id"]: index for index, item in enumerate(items)}
    for sample, collected in lines.items():
        collected.sort(key=lambda line: order[line["id"]])
        path = Path(f"{args.out}.{sample}.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in collected))


if __name__ == "__main__":
    main()
