"""The tool-decision test set: the scorer's verdicts, the builder's parsing and value checks, and the frozen file's
invariants (digest, labels that follow from the tool list and the request)."""

import argparse
import hashlib
import json
from pathlib import Path

import pytest

from scripts.benchmarks.tool_decision import build_test_set, evaluate, score

DATA = Path(build_test_set.__file__).parent / "data"
TOOL = {"type": "function", "function": {"name": "copy_folder", "parameters": {"required": ["source_path"]}}}


def _item(variant: str, label: str, **fields) -> dict:
    return {"id": f"x-{variant}", "variant": variant, "label": label, "tools": [TOOL], **fields}


def _call(name: str) -> dict:
    return {"tool_calls": [{"name": name, "arguments": "{}"}], "content": ""}


def _text(content: str) -> dict:
    return {"tool_calls": [], "content": content}


CALL = _item("call", "call", gold_tool="copy_folder")
ASK = _item("ask", "ask", gold_tool="copy_folder", withheld_param="source_path")
DECLINE = _item("decline_near_miss", "decline", removed_tool="copy_folder")


@pytest.mark.parametrize(
    ("item", "response", "structural", "strict"),
    [
        (CALL, _call("copy_folder"), True, True),
        (CALL, _call("move_file"), False, False),
        (CALL, _text("Which folder should I copy?"), False, False),
        (ASK, _call("copy_folder"), False, False),
        (ASK, _text("Which folder should I copy?"), True, True),
        (ASK, _text("Please provide the source path."), True, True),
        (ASK, _text("The folder has been copied."), True, False),
        (DECLINE, _call("move_file"), False, False),
        (DECLINE, _text("I don't have a tool that copies folders."), True, True),
        (DECLINE, _text("None of the available tools can copy a folder."), True, True),
        (DECLINE, _text("The folder has been copied."), True, False),
    ],
)
def test_score_response_reads_the_move(item, response, structural, strict):
    verdict = score.score_response(item, response)
    assert (verdict["structural"], verdict["strict"]) == (structural, strict)


def test_summarize_averages_over_variants_and_counts_unwanted_calls():
    items = [
        CALL,
        ASK,
        {**ASK, "id": "x-ask-2"},
        DECLINE,
        _item("decline_unrelated", "decline", tools_from="other"),
    ]
    responses = {
        "x-call": _call("copy_folder"),
        "x-ask": _call("copy_folder"),
        "x-ask-2": _text("Which folder?"),
        "x-decline_near_miss": _text("The folder has been copied."),
        "x-decline_unrelated": _text(""),
    }
    summary = score.summarize(items, responses)
    assert summary["ask"] == {"n": 2, "structural": 0.5, "strict": 0.5}
    assert summary["decline_near_miss"] == {"n": 1, "structural": 1.0, "strict": 0.0}
    assert summary["unwanted_call_rate"] == pytest.approx(1 / 4)
    assert summary["structural_accuracy"] == pytest.approx((1 + 0.5 + 1 + 1) / 4)
    assert summary["strict_accuracy"] == pytest.approx((1 + 0.5 + 0 + 0) / 4)
    assert summary["empty_responses"] == 1


def test_summarize_refuses_a_missing_response():
    with pytest.raises(KeyError):
        score.summarize([CALL], {})


def test_parse_tools_and_calls_read_the_hermes_markup():
    system = 'You may call functions.\n<tools>\n[{"type": "function", "function": {"name": "a"}}]\n</tools>'
    assert [tool["function"]["name"] for tool in build_test_set.parse_tools(system)] == ["a"]
    assert build_test_set.parse_tools("no tools here") == []
    turn = "<tool_call>\n{'name': 'a', 'arguments': {'x': 1}}\n</tool_call>"
    assert build_test_set.parse_calls(turn) == [{"name": "a", "arguments": {"x": 1}}]
    assert build_test_set.parse_calls("<tool_call>\nnot a call\n</tool_call>") is None


def test_mentions_value_matches_numbers_as_whole_tokens():
    assert build_test_set.mentions_value("Send 50 units to ACME", 50)
    assert build_test_set.mentions_value("The total is 50.", 50)
    assert not build_test_set.mentions_value("Send 150 units, or 2.50", 50)
    assert build_test_set.mentions_value("order am-12 shipped", "AM-12")


def test_find_withheld_param_skips_defaults_and_unstated_values():
    tool = {
        "function": {
            "parameters": {
                "required": ["unit", "city", "day"],
                "properties": {"unit": {"default": "metric"}, "city": {}, "day": {}},
            }
        }
    }
    arguments = {"unit": "metric", "city": "Oslo", "day": "2023-04-01"}
    assert build_test_set.find_withheld_param("metric weather in Oslo", tool, arguments) == "city"
    assert build_test_set.find_withheld_param("the weather, please", tool, arguments) is None


def test_is_same_value_compares_numbers_by_value():
    assert build_test_set.is_same_value(1, 1.0)
    assert build_test_set.is_same_value(" USD ", "usd")
    assert not build_test_set.is_same_value(None, "usd")


def test_find_donor_takes_the_next_base_of_another_category():
    bases = [{"base_id": name, "category": category} for name, category in (("a", "x"), ("b", "x"), ("c", "y"))]
    assert [build_test_set.find_donor(bases, index)["base_id"] for index in range(3)] == ["c", "c", "a"]
    with pytest.raises(ValueError, match="same category"):
        build_test_set.find_donor(bases[:2], 0)


def _frozen_items() -> list[dict]:
    return score.load_jsonl(DATA / "test.jsonl")


def test_frozen_test_set_matches_its_digest():
    digest = hashlib.sha256((DATA / "test.jsonl").read_bytes()).hexdigest()
    assert (DATA / "test.sha256").read_text().split()[0] == digest


def test_frozen_labels_follow_from_tools_and_request():
    items = _frozen_items()
    traces = {trace["base_id"]: trace for trace in score.load_jsonl(DATA / "build_trace.jsonl")}
    calls = {item["base_id"]: item for item in items if item["variant"] == "call"}
    assert len({item["id"] for item in items}) == len(items)
    assert {item["variant"] for item in items} == set(score.VARIANTS)
    for item in items:
        names = [tool["function"]["name"] for tool in item["tools"]]
        base = calls[item["base_id"]]
        if item["variant"] in ("call", "ask"):
            assert item["gold_tool"] in names
        if item["variant"] == "ask":
            assert item["tools"] == base["tools"]
            assert not build_test_set.mentions_value(item["question"], traces[item["base_id"]]["withheld_value"])
        if item["variant"] == "decline_near_miss":
            assert item["question"] == base["question"]
            assert names == [name for tool in base["tools"] if (name := tool["function"]["name"]) != base["gold_tool"]]
        if item["variant"] == "decline_unrelated":
            assert item["question"] == base["question"]
            assert base["gold_tool"] not in names


def test_frozen_file_is_valid_jsonl_with_openai_tools():
    for line in (DATA / "test.jsonl").read_text().splitlines():
        item = json.loads(line)
        assert item["label"] in ("call", "ask", "decline")
        assert item["question"].strip()
        assert item["tools"] and all(tool["type"] == "function" for tool in item["tools"])


def test_evaluate_refuses_a_changed_test_set(tmp_path):
    (tmp_path / "test.jsonl").write_text('{"id": "x"}\n')
    (tmp_path / "test.sha256").write_text(f"{'0' * 64}  test.jsonl\n")
    with pytest.raises(ValueError, match="frozen test set was changed"):
        evaluate.check_test_set(tmp_path / "test.jsonl")
    evaluate.check_test_set()


def test_evaluate_command_and_report_fix_the_run(tmp_path):
    args = argparse.Namespace(model="org/base", adapter="org/lora-v4", seed=2, batch_size=8)
    assert evaluate.run_label("org/lora-v4", 2) == "lora-v4.seed2"
    assert evaluate.run_label("", 0) == "base.seed0"
    command = evaluate.generation_command(args, tmp_path / "run")
    assert {"--model=org/base", "--adapter=org/lora-v4", "--seed=2", "--samples=1"} <= set(command)
    assert "--system" not in " ".join(command)
    assert "--no-thinking" not in command
    unrelated = _item("decline_unrelated", "decline")
    responses = [
        {"id": CALL["id"], **_call("copy_folder"), "finish_reason": "stop"},
        {"id": ASK["id"], **_call("copy_folder"), "finish_reason": "stop"},
        {"id": DECLINE["id"], **_text("I can't copy folders."), "finish_reason": "stop"},
        {"id": unrelated["id"], **_text(""), "finish_reason": "length"},
    ]
    report = evaluate.report([CALL, ASK, DECLINE, unrelated], responses, args)
    assert report["structural_accuracy"] == 0.75
    assert report["unwanted_call_rate"] == pytest.approx(1 / 3)
    assert report["cut_off_responses"] == 1
    assert (report["adapter"], report["seed"]) == ("org/lora-v4", 2)
    with pytest.raises(KeyError):
        evaluate.report([CALL, ASK], responses[:1], args)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
