"""Tool-decision training data: the ToolACE reader's parsing and the rules that keep or drop a sampled answer."""

import json

import pytest

from scripts.before_training.tool_decision import select_rows, toolace_source

SYSTEM = (
    "You are an expert in composing functions.\n"
    + toolace_source.TOOLS_MARKER
    + '\n[{"name": "Market Trends API", "description": "Trends.", "parameters": {"type": "dict", "properties": '
    '{"country": {"type": "str", "description": "Country code."}, "limit": {"type": "int", "default": 5}}, '
    '"required": ["country"]}, "required": null}, '
    '{"name": "/madlibs-diceware", "description": "Password.", "parameters": {"type": "dict", "properties": {}, '
    '"required": []}, "required": null}]. \nShould you decide to return the function call(s).'
)


def _row(answer: str, question: str = "Top market trends in Portugal, please.") -> dict:
    return {
        "system": SYSTEM,
        "conversations": [{"from": "user", "value": question}, {"from": "assistant", "value": answer}],
    }


def test_tools_are_read_in_openai_format():
    tools = toolace_source.parse_tools(SYSTEM)
    assert [tool["function"]["name"] for tool in tools] == ["Market_Trends_API", "madlibs-diceware"]
    parameters = tools[0]["function"]["parameters"]
    assert parameters["type"] == "object"
    assert parameters["properties"]["country"]["type"] == "string"
    assert parameters["properties"]["limit"]["type"] == "integer"
    assert parameters["required"] == ["country"]


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        ('[Market Trends API(country="Portugal", limit=3)]', {"country": "Portugal", "limit": 3}),
        ("[/madlibs-diceware()]", {}),
        ('[Market Trends API(country="pt"), /madlibs-diceware()]', None),
        ("I need the country first.", None),
        ("[Market Trends API(country=some_variable)]", None),
    ],
)
def test_only_one_literal_call_parses(turn, expected):
    call = toolace_source.parse_single_call(turn)
    assert (None if call is None else call["arguments"]) == expected


def test_a_base_names_the_called_tool_and_the_value_to_withhold():
    bases = toolace_source.find_bases(
        [_row('[Market Trends API(country="Portugal")]'), _row("No tool fits."), _row("[Unknown Tool()]")]
    )
    assert len(bases) == 1
    assert bases[0]["base_id"] == "toolace-00000"
    assert bases[0]["gold_tool"] == "Market_Trends_API"
    assert bases[0]["withheld_param"] == "country"


CALL_ITEM = {
    "id": "x-call",
    "variant": "call",
    "label": "call",
    "base_id": "toolace-00000",
    "question": "Top market trends in Portugal, please.",
    "tools": toolace_source.parse_tools(SYSTEM),
    "gold_tool": "Market_Trends_API",
    "gold_arguments": {"country": "Portugal"},
}
DECLINE_ITEM = {**CALL_ITEM, "id": "x-decline", "variant": "decline_unrelated", "label": "decline"}


def _sample(item: dict, index: int = 0, **fields) -> dict:
    base = {"id": item["id"], "sample": index, "reasoning": "The tool fits.", "content": "", "tool_calls": []}
    return {**base, "finish_reason": "stop", **fields}


def _call(arguments: dict) -> list[dict]:
    return [{"name": "Market_Trends_API", "arguments": json.dumps(arguments)}]


@pytest.mark.parametrize(
    ("item", "fields", "reason"),
    [
        (CALL_ITEM, {"tool_calls": _call({"country": "portugal", "limit": 3})}, None),
        (CALL_ITEM, {"tool_calls": _call({"country": "Spain"})}, "wrong_arguments"),
        (CALL_ITEM, {"tool_calls": _call({})}, "wrong_arguments"),
        (CALL_ITEM, {"content": "Which country?"}, "wrong_move"),
        (CALL_ITEM, {"tool_calls": _call({"country": "Portugal"}), "reasoning": " "}, "no_reasoning"),
        (CALL_ITEM, {"tool_calls": _call({"country": "Portugal"}), "finish_reason": "length"}, "cut_off"),
        (DECLINE_ITEM, {"content": "I'm sorry, I cannot do that with these tools."}, None),
        (DECLINE_ITEM, {"tool_calls": _call({"country": "Portugal"})}, "wrong_move"),
        (
            DECLINE_ITEM,
            {"content": "I cannot do that.", "reasoning": "The system instructions tell me to say so."},
            "refers_to_prompt",
        ),
        (
            DECLINE_ITEM,
            {"content": "I cannot do that.", "reasoning": "The hint says no tool fits."},
            "refers_to_prompt",
        ),
    ],
)
def test_a_sample_is_kept_only_when_right_complete_and_free_of_the_prompt(item, fields, reason):
    assert select_rows.rejection_reason(item, _sample(item, **fields)) == reason


def test_a_row_holds_the_first_kept_sample_without_a_system_turn_and_a_wrong_one_beside_it():
    samples = [
        _sample(CALL_ITEM, 0, content="Which country?"),
        _sample(CALL_ITEM, 1, tool_calls=_call({"country": "Portugal"}), reasoning="Portugal is given.\n"),
        _sample(CALL_ITEM, 2, tool_calls=_call({"country": "Portugal"}), reasoning="Later sample."),
        _sample(DECLINE_ITEM, 0, tool_calls=_call({"country": "Portugal"})),
    ]
    rows, stats = select_rows.select([CALL_ITEM, DECLINE_ITEM], samples, [])
    assert rows[0]["trace"] == "policy"
    assert [row["id"] for row in rows] == ["x-call"]
    user, assistant = rows[0]["messages"]
    assert user == {"role": "user", "content": CALL_ITEM["question"]}
    assert assistant["reasoning_content"] == "Portugal is given."
    assert assistant["tool_calls"][0]["function"] == {
        "name": "Market_Trends_API",
        "arguments": {"country": "Portugal"},
    }
    assert rows[0]["rejected"]["content"] == "Which country?"
    assert (stats["call"]["kept"], stats["call"]["wrong_move"], stats["call"]["items_kept"]) == (2, 1, 1)
    assert (stats["decline_unrelated"]["items"], stats["decline_unrelated"]["items_kept"]) == (1, 0)


DECLINE = "I'm sorry, I cannot do that with these tools."


def test_a_hinted_sample_fills_only_an_item_the_policy_prompt_left_without_a_row():
    policy = [
        _sample(CALL_ITEM, 0, tool_calls=_call({"country": "Portugal"})),
        _sample(DECLINE_ITEM, 0, tool_calls=_call({"country": "Portugal"})),
    ]
    hinted = [
        _sample(CALL_ITEM, 0, tool_calls=_call({"country": "Portugal"}), reasoning="Hinted call."),
        _sample(DECLINE_ITEM, 0, content=DECLINE, reasoning="No tool lists market trends."),
    ]
    rows, stats = select_rows.select([CALL_ITEM, DECLINE_ITEM], policy, hinted)
    assert [(row["id"], row["trace"]) for row in rows] == [("x-call", "policy"), ("x-decline", "hint")]
    assert rows[0]["messages"][1]["reasoning_content"] == "The tool fits."
    assert stats["decline_unrelated"]["items_kept_by_hint"] == 1


def test_narrowing_keeps_what_the_model_gets_wrong_unasked_and_tops_up_the_calls():
    calls = [{**CALL_ITEM, "id": f"x-call-{index}"} for index in range(6)]
    declines = [{**DECLINE_ITEM, "id": f"x-decline-{index}"} for index in range(4)]
    items = calls + declines
    kept = [_sample(item, 0, tool_calls=_call({"country": "Portugal"})) for item in calls]
    kept += [_sample(item, 0, content=DECLINE) for item in declines]
    rows, _ = select_rows.select(items, kept, [])
    # Unasked, the model answers every call right, and calls a tool on the first two decline items in one sample.
    unprompted = [_sample(item, 0, tool_calls=_call({"country": "Portugal"})) for item in calls]
    for index, item in enumerate(declines):
        unprompted.append(_sample(item, 0, content=DECLINE))
        wrong = {"tool_calls": _call({"country": "Portugal"})} if index < 2 else {"content": DECLINE}
        unprompted.append(_sample(item, 1, **wrong))
    narrowed, counts = select_rows.narrow_to_unsolved(rows, items, unprompted, call_share=0.5)
    assert [row["id"] for row in narrowed if row["variant"] != "call"] == ["x-decline-0", "x-decline-1"]
    assert sum(row["variant"] == "call" for row in narrowed) == 2
    assert counts["call_rows_added"] == 2
    assert counts["decline_unrelated"] == {"rows": 2, "unsolved": 2, "by_hint": 0}


def test_narrowing_refuses_a_row_with_no_unprompted_sample():
    rows, _ = select_rows.select([CALL_ITEM], [_sample(CALL_ITEM, 0, tool_calls=_call({"country": "Portugal"}))], [])
    with pytest.raises(ValueError, match="no unprompted sample"):
        select_rows.narrow_to_unsolved(rows, [CALL_ITEM], [], call_share=0.33)


def test_a_rejected_answer_comes_from_the_wrong_samples_first_and_never_from_a_right_or_prompt_bound_one():
    policy = [
        _sample(DECLINE_ITEM, 0, content=DECLINE),
        _sample(DECLINE_ITEM, 1, tool_calls=_call({"country": "Spain"}), reasoning="An earlier sample that calls."),
    ]
    wrong = [
        _sample(DECLINE_ITEM, 0, content="Sure, here is a summary instead."),  # no call: structurally right
        _sample(DECLINE_ITEM, 1, tool_calls=_call({"country": "Portugal"}), reasoning="The trends tool fits."),
    ]
    rows, _ = select_rows.select([DECLINE_ITEM], policy, [], wrong)
    assert rows[0]["rejected"]["reasoning_content"] == "The trends tool fits."
    rows, _ = select_rows.select([DECLINE_ITEM], policy, [], wrong[:1])
    assert rows[0]["rejected"]["reasoning_content"] == "An earlier sample that calls."
    prompt_bound = _sample(DECLINE_ITEM, 1, tool_calls=_call({"country": "Spain"}), reasoning="The policy lets me.")
    rows, _ = select_rows.select([DECLINE_ITEM], [policy[0], prompt_bound], [], wrong[:1])
    assert "rejected" not in rows[0]


def test_a_question_where_a_refusal_is_right_is_a_wrong_answer_and_a_text_of_no_clear_move_is_not():
    asks = _sample(DECLINE_ITEM, 0, content="Which country do you mean?")
    unclear = _sample(DECLINE_ITEM, 1, content="Markets moved a lot this year.")
    right_tool = _sample(CALL_ITEM, 0, tool_calls=_call({"country": "Spain"}))
    assert select_rows.is_usable_wrong(DECLINE_ITEM, asks, prompted=False)
    assert not select_rows.is_usable_wrong(DECLINE_ITEM, unclear, prompted=False)
    assert not select_rows.is_usable_wrong(CALL_ITEM, right_tool, prompted=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
