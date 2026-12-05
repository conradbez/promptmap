"""pm-solve: one round runs every stage, and the next round sees it."""

from __future__ import annotations

import json

import pytest

from promptmap_solve.session import RoundError, Solver


def fake_llm(prompt: str) -> str:
    """Answers by which stage asked, recognised from the JSON shape each prompt requests."""
    if '"questions"' in prompt and "Ask the human" in prompt:
        return json.dumps({"questions": ["q1?", "q2?", "q3?", "q4?"]})
    if '"actions"' in prompt:
        return json.dumps({"answer": "do the thing", "actions": ["call Bob"]})
    if '"next_action"' in prompt:
        return json.dumps({"title": "w", "answer": "a", "next_action": "n", "blocked_on": ""})
    if '"goal"' in prompt:
        return json.dumps({"items": [{"title": "w1", "goal": "g1"}, {"title": "w2", "goal": "g2"}]})
    if '"statement"' in prompt:
        return json.dumps({"statement": "cut churn 10%", "because": "b"})
    if '"finding"' in prompt:
        return json.dumps({"title": "t", "finding": "f", "impact": "large", "confidence": "low"})
    return json.dumps({"items": [{"title": "churn", "why": "w"}, {"title": "price", "why": "w"},
                                 {"title": "onboarding", "why": "w"}]})


class Recorder:
    def __init__(self):
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return fake_llm(prompt)


def test_round_runs_every_stage_and_feeds_the_next(tmp_path):
    llm = Recorder()
    s = Solver(tmp_path, llm_call=llm)
    with pytest.raises(RoundError):
        s.run_round()
    s.set_problem("Customers leave after a month")
    r = s.run_round()
    assert len(r["explore"]) == 3 and len(r["work"]) == 2  # one call per item
    assert r["impact"]["statement"] == "cut churn 10%"
    assert r["questions"] == ["q1?", "q2?", "q3?"]
    assert (tmp_path / "map" / "issues.prompt").exists()

    s.answer(0, ["yes, B2B only", "", "about 200 customers"])
    assert [a["answer"] for a in s.rounds[0]["answers"]] == ["yes, B2B only", "about 200 customers"]

    llm.prompts.clear()
    s.run_round()
    issues_prompt = next(p for p in llm.prompts if "potential issues" in p)
    assert "do the thing" in issues_prompt and "B2B only" in issues_prompt and "call Bob" in issues_prompt
    assert len(s.rounds) == 2


def test_pipeline_files_are_not_overwritten(tmp_path):
    s = Solver(tmp_path)
    s.ensure_pipeline()
    (tmp_path / "map" / "issues.prompt").write_text("mine")
    assert s.ensure_pipeline() == []
    assert (tmp_path / "map" / "issues.prompt").read_text() == "mine"


def test_runner_runs_a_round_in_the_background(tmp_path):
    import time

    from promptmap_solve.session import Runner

    s = Solver(tmp_path, llm_call=fake_llm)
    s.set_problem("p")
    runner = Runner.for_root(tmp_path)
    assert runner.start(s)
    for _ in range(100):
        if not runner.running:
            break
        time.sleep(0.05)
    assert not runner.running and not runner.error
    assert len(s.rounds) == 1 and "questions" in runner.done
