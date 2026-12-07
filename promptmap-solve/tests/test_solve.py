"""pm-solve: the COO allocates, workstreams run double diamonds within budget, spend adds up."""

from __future__ import annotations

import json
import time

import pytest

from promptmap_solve.session import MAX_DEPTH, RoundError, Runner, Solver, fixed_cost, walk

COST = 0.001  # per LLM call


class FakeOrg:
    """Answers by which stage asked, recognised from the JSON each prompt requests."""

    def __init__(self, delegate=True):
        self.delegate = delegate
        self.prompts = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if '"done_when"' in prompt:
            return json.dumps({"ask": "halve first-month churn", "done_when": "d", "assumptions": []})
        if '"share": 0.4' in prompt:
            return json.dumps({"workstreams": [{"title": "onboarding", "brief": "b", "share": 3},
                                               {"title": "pricing", "brief": "b", "share": 1}]})
        if '"questions"' in prompt and "reporting to the CEO" in prompt:
            return json.dumps({"answer": "do the thing", "actions": ["call Bob"],
                               "questions": ["q1?", "q2?", "q3?", "q4?"]})
        if '"delegate"' in prompt:
            subs = [{"title": "sub a", "brief": "b", "share": 0.7}, {"title": "sub b", "brief": "b", "share": 0.3}]
            can = "You may delegate" in prompt and self.delegate
            return json.dumps({"answer": "a", "next_action": "n", "delegate": subs if can else []})
        if '"payoff"' in prompt:
            return json.dumps({"option": "o", "plan": "p", "payoff": "high", "risk": "r"})
        if '"option": "short name"' in prompt:
            return json.dumps({"items": [{"option": "o1", "idea": "i"}, {"option": "o2", "idea": "i"}]})
        if '"problem": "one sentence"' in prompt:
            return json.dumps({"problem": "users never reach first value", "because": "b"})
        if '"finding"' in prompt:
            return json.dumps({"angle": "a", "finding": "f", "confidence": "low"})
        if '"angle": "short name"' in prompt:
            return json.dumps({"items": [{"angle": "users", "question": "q"}, {"angle": "data", "question": "q"},
                                         {"angle": "price", "question": "q"}]})
        raise AssertionError(f"unexpected prompt: {prompt[:200]}")


# One workstream's double diamond: angles, 3 x discover, define, options, 2 x develop, deliver.
WS_CALLS = 1 + 3 + 1 + 1 + 2 + 1


def test_cycle_allocates_runs_double_diamonds_and_reports_spend(tmp_path):
    org = FakeOrg(delegate=False)
    s = Solver(tmp_path, backend=fixed_cost(org, COST))
    with pytest.raises(RoundError):
        s.run_cycle()
    s.set_problem("Customers leave after a month")
    s.set_budget(1.0)
    c = s.run_cycle()

    assert c["coo"]["ask"] == "halve first-month churn"
    onboarding, pricing = c["workstreams"]
    # COO spent 2 calls; it keeps the same again back for its report and shares the rest 3:1.
    assert onboarding["budget"] == pytest.approx((1.0 - 4 * COST) * 0.75)
    assert pricing["budget"] == pytest.approx((1.0 - 4 * COST) * 0.25)
    for w in c["workstreams"]:
        assert w["status"] == "done" and len(w["discover"]) == 3 and len(w["develop"]) == 2
        assert w["define"]["problem"] == "users never reach first value"
        assert w["spent"] == pytest.approx(WS_CALLS * COST)
    assert c["spend"]["coo"] == pytest.approx(3 * COST)  # refine, allocate, summary
    assert c["spend"]["total"] == pytest.approx((3 + 2 * WS_CALLS) * COST)
    assert c["questions"] == ["q1?", "q2?", "q3?"]
    assert (tmp_path / "map" / "workstream" / "deliver.prompt").exists()


def test_managers_delegate_what_is_left_and_stop_at_max_depth(tmp_path):
    s = Solver(tmp_path, backend=fixed_cost(FakeOrg(), COST))
    s.set_problem("p")
    s.set_budget(1.0)
    c = s.run_cycle()
    for w in c["workstreams"]:
        assert [k["title"] for k in w["children"]] == ["sub a", "sub b"]
        left = w["budget"] - w["spent"]
        assert w["children"][0]["budget"] == pytest.approx(left * 0.7)
        assert w["total_spent"] == pytest.approx(3 * WS_CALLS * COST)
    assert max(w["depth"] for w in walk(c["workstreams"])) == MAX_DEPTH
    assert all(not w["children"] for w in walk(c["workstreams"]) if w["depth"] == MAX_DEPTH)
    assert c["workstreams"][0]["children"][1]["path"] == "1.2"


def test_a_tight_budget_funds_fewer_sub_workstreams(tmp_path):
    s = Solver(tmp_path, backend=fixed_cost(FakeOrg(), COST))
    s.set_problem("p")
    # 0.032 to share 3:1: onboarding gets 0.024, spends 0.009 on its own run, and 0.015
    # left pays for one more run at that price; pricing (0.008) runs once and has nothing left.
    s.set_budget(0.036)
    onboarding, pricing = s.run_cycle()["workstreams"]
    assert [k["title"] for k in onboarding["children"]] == ["sub a"] and onboarding["unfunded"] == ["sub b"]
    assert pricing["children"] == [] and pricing["unfunded"] == ["sub a", "sub b"]
    assert pricing["total_spent"] > pricing["budget"]  # overspent: the CFO view shows it


def test_next_cycle_sees_answers_and_actions(tmp_path):
    org = FakeOrg(delegate=False)
    s = Solver(tmp_path, backend=fixed_cost(org, COST))
    s.set_problem("p")
    s.run_cycle()
    s.answer(0, ["yes, B2B only", "", "about 200 customers"])
    assert [a["answer"] for a in s.cycles[0]["answers"]] == ["yes, B2B only", "about 200 customers"]
    org.prompts.clear()
    s.run_cycle()
    refine = next(p for p in org.prompts if '"done_when"' in p)
    assert "do the thing" in refine and "B2B only" in refine and "call Bob" in refine


def test_clear_starts_over_and_keeps_a_copy(tmp_path):
    s = Solver(tmp_path, backend=fixed_cost(FakeOrg(), COST))
    s.set_problem("customers churn after a month")
    s.set_budget(0.05)
    s.run_cycle()
    backup = s.clear()
    assert s.problem == "" and s.cycles == [] and s.budget == 0.05
    assert s.load()["generation"] == 1
    kept = json.loads(backup.read_text())
    assert kept["problem"] == "customers churn after a month" and len(kept["cycles"]) == 1
    assert s.clear() is None  # nothing left to keep
    assert s.load()["generation"] == 2


def test_pipeline_files_are_not_overwritten(tmp_path):
    s = Solver(tmp_path)
    s.ensure_pipeline()
    (tmp_path / "map" / "coo" / "refine.prompt").write_text("mine")
    assert s.ensure_pipeline() == []
    assert (tmp_path / "map" / "coo" / "refine.prompt").read_text() == "mine"


def test_runner_runs_a_cycle_in_the_background(tmp_path):
    s = Solver(tmp_path, backend=fixed_cost(FakeOrg(delegate=False), COST))
    s.set_problem("p")
    runner = Runner.for_root(tmp_path)
    assert runner.start(s)
    for _ in range(200):
        if not runner.running:
            break
        time.sleep(0.05)
    assert not runner.running and not runner.error
    assert len(s.cycles) == 1 and ("COO", "done") in runner.log
