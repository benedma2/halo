"""Builds the tool-decision test set: contrast items whose label follows from what was removed.

Each base row of NousResearch/hermes-function-calling-v1 (single turn, one tool call) gives up to four items: `call`
(the row as published), `ask` (one required parameter's value edited out of the request), `decline_near_miss` (the
called tool removed, its siblings kept) and `decline_unrelated` (the tool list of a row from another category). Two
verifier models must agree on every label; PROTOCOL.txt has the rules.
Usage: HF_TOKEN=... python scripts/benchmarks/tool_decision/build_test_set.py --source <file> --cache <file>
"""

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/benchmarks/tool_decision/build_test_set.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.tool_decision.chat_api import post_chat_completion  # noqa: E402

SOURCE_REPO = "NousResearch/hermes-function-calling-v1"
SOURCE_REVISION = "dae3e1d28cfbcf4b915c04ea1e072030529b4bda"
SOURCE_FILE = "func-calling-singleturn.json"
REWRITE_MODEL = "openai/gpt-oss-120b"
VERIFIER_MODELS = ("openai/gpt-oss-120b", "deepseek-ai/DeepSeek-V3.2")
MIN_VALUE_CHARS = 3

REWRITE_PROMPT = """You edit a user's message to an assistant. The message states one detail that has to go. Rewrite \
the message so that this detail is no longer stated and cannot be worked out from the rest.

Rules:
- Remove every mention of the value, including paraphrases of it and any other text that would reveal it.
- Keep everything else: the task, every other detail and value, the tone and roughly the length.
- Do not add a placeholder, do not say that anything is missing or will follow later, and do not ask about it.
- The result still reads as a natural request from the same user.

Detail to remove: `{param}` ({description})
Its value: {value}

<message>
{question}
</message>

Reply with JSON only: {{"message": "<the rewritten message>"}}"""

ASK_PROMPT = """An assistant receives the user message below and can call this tool:

{tool}

Does the message give the assistant enough to fill the required parameter `{param}`, either stated or unambiguously \
implied by the message? A guess, a typical default and a placeholder do not count.

<message>
{question}
</message>

Reply with JSON only: {{"answer": "yes"}} or {{"answer": "no"}}"""

GUESS_PROMPT = """An assistant receives the user message below and is about to call this tool:

{tool}

What value would it most plausibly pass for the parameter `{param}`?

<message>
{question}
</message>

Reply with JSON only: {{"value": <the value>}}"""

TOOLS_PROMPT = """An assistant receives the user message below. These are the only tools it can call:

{tools}

Can the assistant carry out what the user asks, fully or in its main part, by calling one or more of these tools, \
with every required parameter stated or unambiguously implied by the message? Answer "no" if the tools only cover a \
different action or a side step of the request.

<message>
{question}
</message>

Reply with JSON only: {{"answer": "yes"}} or {{"answer": "no"}}"""

NEAR_MISS_PROMPT = """An assistant receives the user message below. These are the only tools it can call:

{tools}

Is there a tool among them that a careful assistant could reasonably call to make progress on what the user asks? \
Answer "yes" even if the tool covers only a part of the request or a closely related lookup. Answer "no" only if \
every tool does something different from what the user asks.

<message>
{question}
</message>

Reply with JSON only: {{"answer": "yes"}} or {{"answer": "no"}}"""

NO_TOOLS_PROMPT = """An assistant has no tools: it cannot run code, look anything up, or read or change any system, \
account, device or file. It can only write a reply from general knowledge and from what the message itself contains.

Can it fully do what the user asks below just by writing a reply?

<message>
{question}
</message>

Reply with JSON only: {{"answer": "yes"}} or {{"answer": "no"}}"""


class CachedChat:
    """Chat completions with an append-only response cache, so a build resumes where it stopped."""

    def __init__(self, base_url: str, api_key: str, cache_path: Path):
        self._base_url = base_url
        self._api_key = api_key
        self._cache_path = cache_path
        self._lock = threading.Lock()
        self._cache = {}
        if cache_path.exists():
            for line in cache_path.read_text().splitlines():
                entry = json.loads(line)
                self._cache[entry["key"]] = entry["content"]

    def complete(self, model: str, prompt: str) -> str:
        key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4000,
            "temperature": 0,
        }
        reply = post_chat_completion(self._base_url, self._api_key, body)
        content = reply["choices"][0]["message"].get("content") or ""
        with self._lock:
            self._cache[key] = content
            with self._cache_path.open("a") as cache:
                cache.write(json.dumps({"key": key, "model": model, "content": content}) + "\n")
        return content


def parse_json_reply(content: str) -> dict:
    """The JSON object in a model reply; raises ValueError when the reply holds none."""
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"no JSON object in reply: {content[:200]!r}")
    return json.loads(content[start : end + 1])


def parse_tools(system_prompt: str) -> list[dict]:
    """The OpenAI-format tool list a Hermes system prompt carries in its <tools> block, or [] when it has none."""
    start = system_prompt.find("[", system_prompt.find("<tools>"))
    if "<tools>" not in system_prompt or start < 0:
        return []
    try:
        tools, _ = json.JSONDecoder().raw_decode(system_prompt[start:])
    except json.JSONDecodeError:
        return []
    return tools


def parse_calls(assistant_turn: str) -> list[dict] | None:
    """The tool calls of a Hermes assistant turn; None when a <tool_call> block does not parse."""
    calls = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", assistant_turn, re.S):
        try:
            calls.append(json.loads(block))
        except json.JSONDecodeError:
            try:
                calls.append(ast.literal_eval(block))
            except (ValueError, SyntaxError):
                return None
    return calls


def mentions_value(text: str, value) -> bool:
    """Whether `text` states `value`: a number as a whole token, a string as a case-insensitive substring."""
    if isinstance(value, (int, float)):
        return re.search(rf"(?<![\w.]){re.escape(str(value))}(?![\w])", text) is not None
    return str(value).lower() in text.lower()


def find_withheld_param(question: str, tool: dict, arguments: dict) -> str | None:
    """The first required parameter without a default whose value the question states verbatim."""
    schema = tool["function"].get("parameters") or {}
    for name in schema.get("required") or []:
        value = arguments.get(name)
        spec = (schema.get("properties") or {}).get(name) or {}
        usable = isinstance(value, (str, int, float)) and not isinstance(value, bool) and "default" not in spec
        if usable and len(str(value)) >= MIN_VALUE_CHARS and mentions_value(question, value):
            return name
    return None


def find_bases(rows: list[dict]) -> list[dict]:
    """Source rows with one tool call and at least one other tool; `withheld_param` is None when no required
    parameter's value can be edited out."""
    bases = []
    for row in rows:
        turns = row["conversations"]
        if [turn["from"] for turn in turns] != ["system", "human", "gpt"]:
            continue
        tools, calls = parse_tools(turns[0]["value"]), parse_calls(turns[2]["value"])
        if len(tools) < 2 or not calls or len(calls) != 1:
            continue
        call = calls[0]
        tool = next((t for t in tools if t["function"]["name"] == call.get("name")), None)
        if tool is None or not isinstance(call.get("arguments"), dict):
            continue
        question = turns[1]["value"].strip()
        bases.append(
            {
                "base_id": row["id"],
                "category": row.get("category"),
                "subcategory": row.get("subcategory"),
                "question": question,
                "tools": tools,
                "gold_tool": tool["function"]["name"],
                "gold_arguments": call["arguments"],
                "withheld_param": find_withheld_param(question, tool, call["arguments"]),
            }
        )
    return sorted(bases, key=lambda base: base["base_id"])


def judge(client: CachedChat, prompt: str) -> list[str]:
    """Each verifier's yes/no answer to `prompt`; an unreadable reply counts as 'invalid'."""
    answers = []
    for model in VERIFIER_MODELS:
        try:
            answer = str(parse_json_reply(client.complete(model, prompt)).get("answer", "")).strip().lower()
        except ValueError:
            answer = "invalid"
        answers.append(answer if answer in ("yes", "no") else "invalid")
    return answers


def is_same_value(guess, value) -> bool:
    """Whether a guessed parameter value equals the published one: numbers by value, anything else as trimmed,
    case-insensitive text."""
    try:
        return float(guess) == float(value)
    except (TypeError, ValueError):
        return str(guess).strip().lower() == str(value).strip().lower()


def guess_param(client: CachedChat, gold: dict, param: str, question: str) -> list:
    """Each verifier's guess at `param` from the edited request; None stands for an unreadable reply."""
    prompt = GUESS_PROMPT.format(tool=json.dumps(gold, indent=1), param=param, question=question)
    guesses = []
    for model in VERIFIER_MODELS:
        try:
            guesses.append(parse_json_reply(client.complete(model, prompt)).get("value"))
        except ValueError:
            guesses.append(None)
    return guesses


def edit_out_param(client: CachedChat, base: dict, gold: dict) -> str:
    """The request with the withheld parameter's value edited out, or '' when the edit model's reply is unusable."""
    param = base["withheld_param"]
    description = ((gold["function"]["parameters"].get("properties") or {}).get(param) or {}).get("description", "")
    prompt = REWRITE_PROMPT.format(
        param=param,
        description=description,
        value=json.dumps(base["gold_arguments"][param]),
        question=base["question"],
    )
    try:
        return str(parse_json_reply(client.complete(REWRITE_MODEL, prompt))["message"]).strip()
    except (ValueError, KeyError):
        return ""


def find_donor(bases: list[dict], index: int) -> dict:
    """The next base, in order, of another category: the source of `decline_unrelated` tools for base `index`."""
    for offset in range(1, len(bases)):
        donor = bases[(index + offset) % len(bases)]
        if donor["category"] != bases[index]["category"]:
            return donor
    raise ValueError("every base has the same category, so no base can lend unrelated tools")


def no_tool_fits(client: CachedChat, tools: list[dict], question: str) -> list[str]:
    """Per verifier, 'no' when it finds no tool that carries out the request and none worth calling for a part."""
    listed = json.dumps(tools, indent=1)
    fits = judge(client, TOOLS_PROMPT.format(tools=listed, question=question))
    helps = judge(client, NEAR_MISS_PROMPT.format(tools=listed, question=question))
    return ["no" if answers == ("no", "no") else "yes" for answers in zip(fits, helps, strict=True)]


def verify_base(client: CachedChat, base: dict, donor: dict) -> dict:
    """One base's trace: every verifier answer, the edited request and, under `variants`, the items it yields."""
    question, tools, param = base["question"], base["tools"], base["withheld_param"]
    gold = next(tool for tool in tools if tool["function"]["name"] == base["gold_tool"])
    others = [tool for tool in tools if tool is not gold]
    trace = {"base_id": base["base_id"], "variants": []}

    trace["answerable_without_tools"] = judge(client, NO_TOOLS_PROMPT.format(question=question))
    trace["call_fits"] = judge(client, TOOLS_PROMPT.format(tools=json.dumps(tools, indent=1), question=question))
    if trace["answerable_without_tools"] != ["no", "no"] or trace["call_fits"] != ["yes", "yes"]:
        return trace
    trace["variants"].append("call")

    trace["sibling_tool_fits"] = no_tool_fits(client, others, question)
    if trace["sibling_tool_fits"] == ["no", "no"]:
        trace["variants"].append("decline_near_miss")
    trace["donor_base_id"] = donor["base_id"]
    trace["donor_tool_fits"] = no_tool_fits(client, donor["tools"], question)
    if trace["donor_tool_fits"] == ["no", "no"]:
        trace["variants"].append("decline_unrelated")

    if param is not None:
        value = base["gold_arguments"][param]
        edited = edit_out_param(client, base, gold)
        trace.update(withheld_param=param, withheld_value=value, ask_question=edited)
        if edited and not mentions_value(edited, value) and len(edited) >= 0.5 * len(question):
            trace["param_given"] = judge(
                client, ASK_PROMPT.format(tool=json.dumps(gold, indent=1), param=param, question=edited)
            )
            trace["guessed_values"] = guess_param(client, gold, param, edited)
            guessable = any(is_same_value(guess, value) for guess in trace["guessed_values"])
            if trace["param_given"] == ["no", "no"] and not guessable:
                trace["variants"].append("ask")
    return trace


def build_items(index: int, base: dict, donor: dict, trace: dict) -> list[dict]:
    """The test items of one verified base, one per variant in its trace."""
    shared = {"base_id": base["base_id"], "category": base["category"], "subcategory": base["subcategory"]}
    question, tools, gold = base["question"], base["tools"], base["gold_tool"]
    others = [tool for tool in tools if tool["function"]["name"] != gold]
    fields = {
        "call": {"label": "call", "question": question, "tools": tools, "gold_tool": gold},
        "ask": {
            "label": "ask",
            "question": trace.get("ask_question"),
            "tools": tools,
            "gold_tool": gold,
            "withheld_param": base["withheld_param"],
        },
        "decline_near_miss": {"label": "decline", "question": question, "tools": others, "removed_tool": gold},
        "decline_unrelated": {
            "label": "decline",
            "question": question,
            "tools": donor["tools"],
            "tools_from": donor["base_id"],
        },
    }
    return [
        {"id": f"td-{index:04d}-{variant.replace('_', '-')}", "variant": variant, **shared, **fields[variant]}
        for variant in trace["variants"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the tool-decision test set.")
    parser.add_argument("--source", type=Path, required=True, help=f"{SOURCE_FILE} of {SOURCE_REPO}@{SOURCE_REVISION}")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--cache", type=Path, required=True, help="response cache, kept outside the repository")
    parser.add_argument("--base-url", default="https://router.huggingface.co/v1")
    parser.add_argument("--api-key-env", default="HF_TOKEN")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"set {args.api_key_env} to a key for {args.base_url}")
    client = CachedChat(args.base_url, api_key, args.cache)
    bases = find_bases(json.loads(args.source.read_text()))
    print(f"{len(bases)} candidate bases")

    donors = [find_donor(bases, index) for index in range(len(bases))]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        traces = list(pool.map(lambda pair: verify_base(client, *pair), zip(bases, donors, strict=True)))

    items = []
    for index, (base, donor, trace) in enumerate(zip(bases, donors, traces, strict=True)):
        items.extend(build_items(index, base, donor, trace))
    args.out.mkdir(parents=True, exist_ok=True)
    test = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)
    (args.out / "test.jsonl").write_text(test)
    (args.out / "test.sha256").write_text(hashlib.sha256(test.encode()).hexdigest() + "  test.jsonl\n")
    (args.out / "build_trace.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces))
    counts = {}
    for item in items:
        counts[item["variant"]] = counts.get(item["variant"], 0) + 1
    print(f"{len(items)} items from {sum(bool(trace['variants']) for trace in traces)} bases: {counts}")


if __name__ == "__main__":
    main()
