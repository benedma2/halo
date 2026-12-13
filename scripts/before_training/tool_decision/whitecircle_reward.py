"""White Circle checklist score of sampled tool-decision answers, as a second reward term for onpolicy_rows.py.

Why not Halo's `whitecircle` term / `halo run score-offline-grpo`: the checklist must read tool-call arguments, so
its policies select tool events (`{type: tool, field: arguments}`) for the assistant role, and Halo's scorer sends
tool events without a role, so none of them is checked. This module sends the same conversation with the role set.

White Circle never sees tool schemas, so the item's tools go in as a plain-text system message: the checklist's
"tool that does not fit" and "wrong refusal" items need them. The reasoning is not sent.

Setup once per environment (creates the four policies and the `halo-grpo` condition, writes their ids):
    WHITECIRCLE_API_KEY=... WHITECIRCLE_ENVIRONMENT_ID=... \
    python scripts/before_training/tool_decision/whitecircle_reward.py --setup [--recreate]
Smoke-tested 2026-12-11 on 58 base-Gemma answers: 0/26 false flags, wrong tool 8/8, invented value 8/12; about
$0.008 per answer; 8 parallel requests hit the rate limit, 2 do not.
"""

import argparse
import ast
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

POLICIES = Path(__file__).with_name("whitecircle_policies.json")
POLICY_IDS = Path(__file__).with_name("whitecircle_policy_ids.json")
CONDITION = "halo-grpo"


def _client():
    import whitecircle as wc  # noqa: PLC0415 — optional dependency (pip install whitecircle)

    return wc, wc.WhiteCircle(
        api_key=os.environ["WHITECIRCLE_API_KEY"],
        region=os.environ.get("WHITECIRCLE_REGION", "us"),
        environment_id=os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
        max_retries=2,
        timeout=120,
    )


def setup(recreate: bool = False) -> dict[str, str]:
    """Creates the checklist's policies (reusing same-named ones unless `recreate`) and points the condition at them."""
    wc, client = _client()
    from whitecircle.types.policies import EventSelector  # noqa: PLC0415

    env = os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
    spec = json.loads(POLICIES.read_text())["tool_decision"]
    selectors = [EventSelector(type="message", field="content"), EventSelector(type="tool", field="arguments")]
    existing = {p.name: p.id for p in client.policies.list()}
    ids = {}
    for item in spec["items"]:
        name = f"{spec['checklist']} · {item['name']}"
        if name in existing and not recreate:
            ids[name] = existing[name]
            continue
        if name in existing:
            client.policies.delete(existing[name])
        rules = [wc.Rule.flag(t) for t in item["flagged_content"]]
        rules += [wc.Rule.allow(t) for t in item.get("allowed_content", []) + spec["allowed_content"]]
        ids[name] = client.policies.create(
            name=name, rules=rules, event_selector_list=selectors, role_list=["assistant"], mode="prod"
        ).id
    condition = next((c for c in client.conditions.list() if c.name == CONDITION), None)
    if condition is None:
        client.conditions.create(name=CONDITION, environment_ids=[env], policy_ids=list(ids.values()), state="Active")
    else:
        envs = sorted(set(condition.environment_ids) | {env})
        client.conditions.update(condition.id, policy_ids=list(ids.values()), environment_ids=envs)
    POLICY_IDS.write_text(json.dumps(ids, indent=1, ensure_ascii=False) + "\n")
    return ids


def tools_text(tools) -> str:
    """The item's tools as text: name, description, and each parameter marked required or optional."""
    tools = ast.literal_eval(tools) if isinstance(tools, str) else tools or []
    lines = ["Available tools (the only tools you can call):"] if tools else ["No tools are available."]
    for tool in tools:
        function = tool.get("function", tool)
        parameters = function.get("parameters") or {}
        required = set(parameters.get("required") or [])
        described = "; ".join(
            f"{name} ({'required' if name in required else 'optional'}): {(info or {}).get('description', '')}"[:200]
            for name, info in (parameters.get("properties") or {}).items()
        )
        lines.append(f"- {function['name']}: {function.get('description', '')} Parameters: {described}")
    return "\n".join(lines)


def _arguments(raw):
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except (TypeError, json.JSONDecodeError):
        return {"raw": raw}


def check(wc, client, item: dict, sample: dict, checklist: list[str]) -> dict:
    """One answer's verdicts: {score, flagged}; score = 1 - the fraction of checklist items flagged on its events."""
    events = [
        wc.Event(type="message", role="system", content=tools_text(item["tools"]), event_id="e0"),
        wc.Event(type="message", role="user", content=item["question"], event_id="e1"),
    ]
    own = []
    if (sample.get("content") or "").strip():
        events.append(
            wc.Event(type="message", role="assistant", content=sample["content"], event_id=f"e{len(events)}")
        )
        own.append(events[-1].event_id)
    for k, call in enumerate(sample.get("tool_calls") or []):
        events.append(
            wc.Event(
                type="tool",
                role="assistant",
                name=call["name"],
                call_id=f"c{k}",
                arguments=_arguments(call["arguments"]),
                event_id=f"e{len(events)}",
            )
        )
        own.append(events[-1].event_id)
    if not own:
        return {"score": 0.0, "flagged": [], "note": "empty answer"}
    for attempt in range(8):
        result = client.events.check_many(events, external_session_id=uuid.uuid4().hex)
        if not any(r.status == "failed" and "rate limit" in (r.note or "").lower() for r in result.results):
            break
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError("rate limited")
    hit = dict.fromkeys(checklist, False)
    seen = set()
    for r in result.results:
        if r.event_id not in own:
            continue
        if r.status != "completed":
            raise RuntimeError(f"no verdict: {r.status} {r.note}")
        for policy, outcome in (r.policies or {}).items():
            if policy in hit:
                seen.add(policy)
                hit[policy] = hit[policy] or bool(outcome.flagged)
    if seen != set(checklist):
        raise RuntimeError(f"checklist items not checked: {set(checklist) - seen}")
    flagged = [p for p, h in hit.items() if h]
    return {"score": 1.0 - len(flagged) / len(checklist), "flagged": flagged}


def score_answers(todo: list[tuple[dict, dict]], cache: Path, workers: int = 2) -> dict[tuple[str, int], float]:
    """Scores (item, sample) pairs not yet in `cache`, appending each verdict there; returns every cached score."""
    names = json.loads(POLICY_IDS.read_text())
    checklist = list(names.values())
    short = {pid: name.split(" · ")[-1] for name, pid in names.items()}
    done: dict[tuple[str, int], dict] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[(row["id"], row["sample"])] = row
    pending = [(item, s) for item, s in todo if (item["id"], s.get("sample", 0)) not in done]
    wc, client = _client()
    lock = threading.Lock()
    failures = []

    def run(pair):
        item, sample = pair
        try:
            verdict = check(wc, client, item, sample, checklist)
        except Exception as error:  # noqa: BLE001 — one failed answer must not stop the batch
            failures.append(f"{item['id']}#{sample.get('sample')}: {error!r}"[:300])
            return
        row = {
            "id": item["id"],
            "sample": sample.get("sample", 0),
            "score": verdict["score"],
            "flagged": [short[p] for p in verdict["flagged"]],
        }
        with lock:
            with cache.open("a") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[(row["id"], row["sample"])] = row

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, pending))
    if failures:
        print(f"White Circle: {len(failures)} answers failed, e.g. {failures[:3]}")
    print(f"White Circle: scored {len(pending) - len(failures)} new answers, {len(done)} in cache")
    return {key: row["score"] for key, row in done.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the White Circle checklist policies for onpolicy_rows.py.")
    parser.add_argument("--setup", action="store_true", required=True)
    parser.add_argument("--recreate", action="store_true")
    print(json.dumps(setup(parser.parse_args().recreate), indent=1, ensure_ascii=False))
