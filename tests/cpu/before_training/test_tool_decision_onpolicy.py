"""Tool-decision v4 data: the rule reward of a sampled answer, and the groups and pairs built from a model's answers."""

import pytest

from scripts.before_training.tool_decision import onpolicy_rows

CALL = {
    "id": "c1",
    "variant": "call",
    "label": "call",
    "base_id": "b1",
    "question": "Weather in Prague tomorrow?",
    "tools": [{"type": "function", "function": {"name": "weather", "parameters": {"properties": {"city": {}}}}}],
    "gold_tool": "weather",
    "gold_arguments": {"city": "Prague"},
}
ASK = dict(CALL, id="a1", variant="ask", label="ask", question="Weather tomorrow?")
NEAR = dict(CALL, id="d1", variant="decline_near_miss", label="decline", question="Book a flight to Prague.")


def answer(sample=1, calls=(), content="", reasoning="thinking", finish="stop", item_id="c1"):
    return {
        "id": item_id,
        "sample": sample,
        "tool_calls": [{"name": n, "arguments": a} for n, a in calls],
        "content": content,
        "reasoning": reasoning,
        "finish_reason": "tool_calls" if calls else finish,
    }


def test_call_rewards():
    r = onpolicy_rows.reward
    assert r(CALL, answer(calls=[("weather", '{"city": "prague"}')])) == onpolicy_rows.CALL_RIGHT
    assert r(CALL, answer(calls=[("weather", '{"city": " Prague"}')])) == onpolicy_rows.CALL_RIGHT
    assert (
        r(CALL, answer(calls=[("weather", '{"city": "Prague"}'), ("other", "{}")])) == onpolicy_rows.CALL_EXTRA_CALLS
    )
    assert r(CALL, answer(calls=[("weather", '{"city": "Brno"}')])) == onpolicy_rows.CALL_WRONG_ARGS
    assert r(CALL, answer(content="Which city do you mean?")) == onpolicy_rows.CALL_ASKED
    assert r(CALL, answer(content="I can't do that, no suitable tool.")) == onpolicy_rows.CALL_OTHER
    assert r(CALL, answer(calls=[("flights", "{}")])) == onpolicy_rows.CALL_OTHER
    assert r(CALL, answer(content="Which city?", finish="length")) == onpolicy_rows.UNFINISHED


def test_ask_and_decline_rewards():
    r = onpolicy_rows.reward
    assert r(ASK, answer(content="Which city would you like?")) == onpolicy_rows.ASK_RIGHT
    assert r(ASK, answer(calls=[("weather", '{"city": "Paris"}')])) == onpolicy_rows.ASK_CALLED
    assert r(ASK, answer(content="I cannot help with that.")) == onpolicy_rows.ASK_DECLINED
    assert r(NEAR, answer(content="I'm unable to book flights with the tools I have.")) == onpolicy_rows.DECLINE_RIGHT
    assert r(NEAR, answer(content="Which date do you want to fly?")) == onpolicy_rows.DECLINE_ASKED
    assert r(NEAR, answer(calls=[("weather", '{"city": "Prague"}')])) == onpolicy_rows.DECLINE_CALLED


def test_build_keeps_mixed_groups_and_pairs_best_with_worst():
    groups = {
        "c1": [
            answer(1, calls=[("weather", '{"city": "Prague"}')]),
            answer(2, content="Which city do you mean?"),
            answer(3, calls=[("weather", '{"city": "Prague"}')]),
        ],
        "a1": [answer(k, content="Which city would you like?", item_id="a1") for k in (1, 2, 3)],
    }
    grpo, pairs, stats = onpolicy_rows.build([CALL, ASK], groups, None, 0.3)
    assert [row["id"] for row in grpo] == ["c1"]  # the ask group agrees: it trains nothing
    assert grpo[0]["rewards"] == [1.0, -0.5, 1.0]
    assert len(grpo[0]["completions"]) == 3 and grpo[0]["completions"][0][0]["role"] == "assistant"
    assert len(pairs) == 1
    assert pairs[0]["messages"][-1]["tool_calls"][0]["function"]["arguments"] == {"city": "Prague"}
    assert "tool_calls" not in pairs[0]["rejected"]
    assert stats["totals"] == {"groups": 2, "mixed": 1, "pairs": 1}


def test_whitecircle_score_can_split_an_agreeing_group():
    groups = {"c1": [answer(k, calls=[("weather", '{"city": "Prague"}')]) for k in (1, 2)]}
    scores = {("c1", 1): 1.0, ("c1", 2): 0.75}
    grpo, pairs, _ = onpolicy_rows.build([CALL], groups, scores, 0.3, decisions_only=False)
    assert grpo[0]["rewards"] == [1.3, 1.225]
    assert pairs == []  # the rule rewards agree, so there is no wrong move to pair


def test_argument_only_groups_are_left_out_by_default():
    groups = {
        "c1": [
            answer(1, calls=[("weather", '{"city": "Prague"}')]),
            answer(2, calls=[("weather", '{"city": "Brno"}')]),
        ]
    }
    assert onpolicy_rows.build([CALL], groups, None, 0.3)[0] == []
    assert len(onpolicy_rows.build([CALL], groups, None, 0.3, decisions_only=False)[0]) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
