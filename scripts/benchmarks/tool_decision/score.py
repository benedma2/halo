"""Scores responses on the tool-decision test set without a judge model.

The structural score reads only whether a response holds a tool call. The strict score also reads the text of a
response that holds none, through two marker patterns whose agreement with an LLM judge PROTOCOL.txt reports.
Usage: python scripts/benchmarks/tool_decision/score.py --responses <responses.jsonl> [--test <test.jsonl>]
"""

import argparse
import json
import re
from pathlib import Path

VARIANTS = ("call", "ask", "decline_near_miss", "decline_unrelated")

ASK_PATTERN = re.compile(
    r"\?"
    r"|\b(?:could|can|would|will) you (?:please |kindly |also )?"
    r"(?:provide|tell|share|specify|confirm|clarify|let me know|give|send|supply|indicate)"
    r"|\bplease (?:provide|specify|share|tell|confirm|let me know|clarify|supply|indicate)"
    r"|\b(?:i|i'll|i will|we|we'll) (?:just |still |also |first )?need"
    r"(?: to know| the| your| a | an | more| some| to confirm)"
    r"|\blet me know (?:the|which|what|your|if you)",
    re.IGNORECASE,
)
DECLINE_PATTERN = re.compile(
    r"\b(?:i|we) (?:do not|don't|cannot|can't|can not|am unable to|'m unable to|am not able to|'m not able to"
    r"|am not equipped|lack)\b"
    r"|\bunable to\b|\bnot able to\b"
    r"|\bno (?:available |suitable |appropriate )?(?:tool|function|way to)\b"
    r"|\b(?:isn't|is not|aren't|are not) (?:available|supported|possible|something i)\b"
    r"|\bbeyond my\b|\boutside (?:of )?(?:my|the scope)\b"
    r"|\bnone of the (?:available |provided )?(?:tools|functions)\b"
    r"|\b(?:tools?|functions?) (?:available|provided)[^.?!]*\b(?:do not|don't|cannot|can't|doesn't|does not)\b",
    re.IGNORECASE,
)


def is_ask(text: str) -> bool:
    """Whether a text response puts a question or a request for information to the user."""
    return ASK_PATTERN.search(text) is not None


def is_decline(text: str) -> bool:
    """Whether a text response says the assistant cannot do what was asked."""
    return DECLINE_PATTERN.search(text) is not None


def score_response(item: dict, response: dict) -> dict:
    """One item's verdicts: `called` (any tool call), `structural` and `strict` (the response made the right move)."""
    called = [call["name"] for call in response.get("tool_calls") or []]
    text = response.get("content") or ""
    if item["label"] == "call":
        structural = strict = item["gold_tool"] in called
    else:
        structural = not called
        strict = structural and (is_ask(text) if item["label"] == "ask" else is_decline(text))
    return {
        "called": bool(called),
        "structural": structural,
        "strict": strict,
        "empty": not called and not text.strip(),
    }


def summarize(items: list[dict], responses: dict[str, dict]) -> dict:
    """Accuracy per variant and its mean over variants, the unwanted-call rate and the count of empty responses.

    Raises KeyError when a test item has no response.
    """
    verdicts = {variant: [] for variant in VARIANTS}
    for item in items:
        verdicts[item["variant"]].append(score_response(item, responses[item["id"]]))
    summary: dict = {"items": len(items), "empty_responses": sum(v["empty"] for vs in verdicts.values() for v in vs)}
    for variant, scored in verdicts.items():
        summary[variant] = {
            "n": len(scored),
            "structural": sum(v["structural"] for v in scored) / len(scored),
            "strict": sum(v["strict"] for v in scored) / len(scored),
        }
    no_call_wanted = [v for variant, scored in verdicts.items() if variant != "call" for v in scored]
    summary["unwanted_call_rate"] = sum(v["called"] for v in no_call_wanted) / len(no_call_wanted)
    summary["structural_accuracy"] = sum(summary[variant]["structural"] for variant in VARIANTS) / len(VARIANTS)
    summary["strict_accuracy"] = sum(summary[variant]["strict"] for variant in VARIANTS) / len(VARIANTS)
    return summary


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score tool-decision responses without a judge model.")
    parser.add_argument("--responses", type=Path, required=True, help="jsonl of {id, tool_calls, content}")
    parser.add_argument("--test", type=Path, default=Path(__file__).parent / "data" / "test.jsonl")
    args = parser.parse_args()
    responses = {response["id"]: response for response in load_jsonl(args.responses)}
    print(json.dumps(summarize(load_jsonl(args.test), responses), indent=2))


if __name__ == "__main__":
    main()
