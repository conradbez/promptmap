"""pm-solve: the COO allocates, workstreams run double diamonds within budget, spend adds up."""

from __future__ import annotations

import json
import time

import pytest

from promptmap_solve.session import MAX_DEPTH, RoundError, Runner, Solver, fixed_cost, walk
from promptmap_solve.session import _results_text

COST = 0.001  # per LLM call


class FakeOrg:
    """Answers by which stage asked, recognised from the JSON each prompt requests."""

    def __init__(self, delegate=True, subs=None, questions=None, plan=None):
        self.delegate = delegate
        self.plan = plan
        self.subs = subs
        self.questions = questions
        self.prompts = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if '"done_when"' in prompt:
            return json.dumps({"ask": "halve first-month churn", "done_when": "d", "assumptions": []})
        if '"share": 0.4' in prompt:
            return json.dumps({"workstreams": self.plan or [{"title": "onboarding", "brief": "b", "share": 3},
                                                            {"title": "pricing", "brief": "b", "share": 1}]})
        if '"questions"' in prompt and "reporting to the CEO" in prompt:
            return json.dumps({"answer": "do the thing", "actions": ["call Bob"],
                               "questions": self.questions or ["q1?", "q2?", "q3?", "q4?"]})
        if '"delegate"' in prompt:
            subs = self.subs or [{"title": "sub a", "brief": "b", "share": 0.7},
                                 {"title": "sub b", "brief": "b", "share": 0.3}]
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


# -- build workstreams ---------------------------------------------------------------------------

BUILD_SUBS = [{"title": "cafe count", "brief": "count cafes with a script", "share": 0.6, "kind": "build"},
              {"title": "sub b", "brief": "b", "share": 0.4}]


class FakeBuilder:
    """Stands in for the coding agent: records what it was asked, reports a fixed cost."""

    def __init__(self, cost=0.05, unpriced=0):
        self.cost, self.unpriced = cost, unpriced
        self.calls = []

    def __call__(self, w, ctx, note):
        self.calls.append({"brief": w["brief"], "budget": w["budget"], "manager": ctx.get("manager")})
        return {"output": "412 cafes could host a machine", "files": {"count.py": b"print(412)\n",
                                                                     "data/out.csv": b"n\n412\n"},
                "changes": {"count.py": 11, "data/out.csv": 8}, "deleted": [],
                "diff": "+print(412)\n" * 5000, "cost": self.cost, "n_calls": 7, "unpriced_calls": self.unpriced}


def build_solver(tmp_path, builder, budget=1.0, builds=True, org=None):
    org = org or FakeOrg(subs=BUILD_SUBS)
    s = Solver(tmp_path, backend=fixed_cost(org, COST), builder=builder)
    s.set_problem("how many cafes in Perth could host a vending machine?")
    s.set_budget(budget)
    s.set_builds(builds)
    return s, org


def test_a_manager_can_delegate_a_build(tmp_path):
    builder = FakeBuilder(cost=0.05, unpriced=2)
    s, _ = build_solver(tmp_path, builder)
    c = s.run_cycle()
    onboarding = c["workstreams"][0]
    build = next(k for k in onboarding["children"] if k["kind"] == "build")
    assert build["title"] == "cafe count" and build["status"] == "done"
    # Called once per top-level manager, with its brief, its budget and its manager's work.
    assert len(builder.calls) == 2
    call = next(k for k in builder.calls if k["budget"] == pytest.approx(build["budget"]))
    assert call["brief"] == "count cafes with a script"
    assert call["budget"] == pytest.approx((onboarding["budget"] - onboarding["spent"]) * 0.6)
    assert call["manager"]["problem"] == "users never reach first value"
    assert build["spent"] == build["total_spent"] == pytest.approx(0.05)
    assert build["build"]["n_calls"] == 7
    # The build's cost is in the CFO's totals, and its unpriced calls in the warning.
    assert onboarding["total_spent"] == pytest.approx(2 * WS_CALLS * COST + 0.05)
    assert c["spend"]["total"] == pytest.approx(3 * COST + 2 * (2 * WS_CALLS * COST + 0.05))
    assert c["spend"]["unpriced_calls"] == 4
    assert all(k["kind"] == "think" for k in walk(c["workstreams"]) if k["title"] != "cafe count")


def test_a_build_below_the_minimum_budget_is_not_funded(tmp_path):
    builder = FakeBuilder()
    # onboarding: 0.075 * 0.75 ~ 0.053, own run 0.009, 0.044 left; the build's 60% (0.026)
    # is under 3 runs (0.027): unfunded, and sub b gets all that is left.
    s, _ = build_solver(tmp_path, builder, budget=0.075)
    onboarding = s.run_cycle()["workstreams"][0]
    assert [k["title"] for k in onboarding["children"]] == ["sub b"]
    assert onboarding["unfunded"] == ["cafe count"]
    assert onboarding["children"][0]["budget"] == pytest.approx(onboarding["budget"] - onboarding["spent"])
    assert builder.calls == []


def test_build_output_reaches_the_coo_summary(tmp_path):
    s, org = build_solver(tmp_path, FakeBuilder())
    c = s.run_cycle()
    summary = next(p for p in org.prompts if "reporting to the CEO" in p)
    assert "412 cafes could host a machine" in summary and "builds/cycle-1/1.1" in summary
    assert "412 cafes" in _results_text(c["workstreams"])


def test_build_files_land_in_builds_and_solve_json_keeps_only_sizes_and_diff(tmp_path):
    s, _ = build_solver(tmp_path, FakeBuilder())
    s.run_cycle()
    folder = tmp_path / "builds" / "cycle-1" / "1.1"
    assert (folder / "count.py").read_bytes() == b"print(412)\n"
    assert (folder / "data" / "out.csv").read_text() == "n\n412\n"
    saved = json.loads((tmp_path / "solve.json").read_text())
    b = saved["cycles"][0]["workstreams"][0]["children"][0]["build"]
    assert b["changes"] == {"count.py": 11, "data/out.csv": 8} and b["folder"] == "builds/cycle-1/1.1"
    assert "files" not in b and len(b["diff"]) < 20_100  # capped
    # The next cycle writes its own folder.
    s.run_cycle()
    assert (tmp_path / "builds" / "cycle-2" / "1.1" / "count.py").exists()


def test_with_builds_off_the_deliver_prompt_says_nothing_about_build(tmp_path):
    builder = FakeBuilder()
    s, org = build_solver(tmp_path, builder, builds=False)
    c = s.run_cycle()
    delivers = [p for p in org.prompts if '"delegate"' in p]
    assert delivers and not any("build" in p.lower() for p in delivers)
    assert builder.calls == [] and all(k["kind"] == "think" for k in walk(c["workstreams"]))
    # On: only managers that can delegate are offered it.
    org.prompts.clear()
    s.set_builds(True)
    s.run_cycle()
    offered = [p for p in org.prompts if '"delegate"' in p and '"kind"' in p]
    assert offered and all("You may delegate" in p for p in offered)


def test_a_failing_build_fails_only_its_workstream(tmp_path):
    def broken(w, ctx, note):
        raise RuntimeError("agent crashed")

    s, _ = build_solver(tmp_path, broken)
    c = s.run_cycle()
    build = c["workstreams"][0]["children"][0]
    assert build["status"] == "failed" and "agent crashed" in build["error"]
    assert c["workstreams"][0]["children"][1]["status"] == "done"


def test_the_real_builder_runs_the_coding_agent_within_the_allocation(tmp_path, monkeypatch):
    """map/build/ through promptmap's coding_agent, with mini-swe-agent's LLM scripted."""
    import litellm
    from minisweagent.models import get_model
    from promptmap.executor import mini_swe

    monkeypatch.setenv("PROMPTMAP_AGENT_STEP_CACHE", "off")
    commands = ["echo 'print(412)' > count.py", "python3 count.py",
                "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n412 cafes\\n'"]
    seen = {}

    def fake_query(messages, **kwargs):
        step = len([m for m in messages if m.get("role") == "assistant"])
        seen.setdefault("task", messages[1]["content"])
        return litellm.ModelResponse(model="gpt-4o-mini", choices=[{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "tool_calls": [{"id": f"c{step}", "type": "function", "function": {
                "name": "bash", "arguments": json.dumps({"command": commands[step]})}}]}}],
            usage={"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100})

    real_run = mini_swe.run_mini_swe

    def run_mini_swe(task, call, workdir):
        seen["cost_limit"] = call.spec.config.get("agent_cost_limit")
        seen.setdefault("limits", []).append(float(seen["cost_limit"]))
        return real_run(task, call, workdir)

    def model(name, cfg):
        m = get_model("gpt-4o-mini", cfg)
        m._query = fake_query
        return m

    monkeypatch.setattr(mini_swe, "_agent_model", model)
    monkeypatch.setattr(mini_swe, "run_mini_swe", run_mini_swe)
    org = FakeOrg(subs=[BUILD_SUBS[0]])
    s = Solver(tmp_path, backend=fixed_cost(org, COST), parallel=1)
    s.set_problem("how many cafes?")
    s.set_budget(1.0)
    s.set_builds(True)
    c = s.run_cycle()
    for top in c["workstreams"]:
        build = top["children"][0]
        assert build["status"] == "done", build.get("error")
        assert float(seen["cost_limit"]) > 0
        assert "count cafes with a script" in seen["task"] and "users never reach first value" in seen["task"]
        assert build["build"]["output"].strip() == "412 cafes"
        assert build["build"]["changes"] == {"count.py": 11} and build["build"]["n_calls"] == 3
        assert build["spent"] > 0  # gpt-4o-mini is priced: the agent's calls are metered
        assert (tmp_path / build["build"]["folder"] / "count.py").read_text() == "print(412)\n"
    # Each agent's cost limit is its build's allocation.
    budgets = sorted(t["children"][0]["budget"] for t in c["workstreams"])
    assert sorted(seen["limits"]) == pytest.approx(budgets, rel=1e-4)


# -- browse workstreams --------------------------------------------------------------------------

BROWSE_SUBS = [{"title": "council permits", "brief": "find Perth's footpath vending rules", "share": 0.6,
                "kind": "browse"},
               {"title": "cafe count", "brief": "count cafes", "share": 0.4, "kind": "build"}]


def test_a_manager_can_delegate_a_browse(tmp_path):
    browser = FakeBuilder(cost=0.02)
    builder = FakeBuilder(cost=0.05)
    org = FakeOrg(subs=BROWSE_SUBS)
    s = Solver(tmp_path, backend=fixed_cost(org, COST), builder=builder, browser=browser)
    s.set_problem("p")
    s.set_budget(1.0)
    s.set_browse(True)  # builds stay off: the build ask becomes a think workstream
    c = s.run_cycle()
    browse, other = c["workstreams"][0]["children"]
    assert browse["kind"] == "browse" and browse["status"] == "done" and other["kind"] == "think"
    assert len(browser.calls) == 2 and builder.calls == []
    assert browse["spent"] == pytest.approx(0.02) and "browse" in browse and "build" not in browse
    assert (tmp_path / browse["browse"]["folder"] / "count.py").exists()
    delivers = [p for p in org.prompts if '"delegate"' in p and "You may delegate" in p]
    assert all('"browse"' in p and '"build"' not in p for p in delivers)
    summary = next(p for p in org.prompts if "reporting to the CEO" in p)
    assert "[browse, done]" in summary


def test_the_real_browser_reports_its_spend(tmp_path, monkeypatch):
    """map/browse/ through promptmap's browser_use kind, with browser-use itself stubbed."""
    from promptmap_extra_model_kinds import browser_use_exec

    seen = []

    async def fake(task, options, workspace, secrets=None):
        seen.append((task, options))
        (workspace / "downloads").mkdir()
        (workspace / "downloads" / "rules.pdf").write_bytes(b"%PDF rules")
        return {"text": "Permit needed: https://perth.wa.gov.au", "status": "completed", "error": None,
                "cost": 0.004, "requests": 5}

    monkeypatch.setattr(browser_use_exec, "_exec_agent", fake)
    s = Solver(tmp_path, backend=fixed_cost(FakeOrg(subs=[BROWSE_SUBS[0]]), COST), parallel=1,
               model="openrouter/deepseek/deepseek-v4.1-flash-1017")
    s.set_problem("p")
    s.set_budget(1.0)
    s.set_browse(True)
    c = s.run_cycle()
    w = c["workstreams"][0]["children"][0]
    assert w["status"] == "done", w.get("error")
    assert w["browse"]["output"].startswith("Permit needed") and w["browse"]["n_calls"] == 5
    assert w["spent"] == pytest.approx(0.004) and w["browse"]["changes"] == {"rules.pdf": 10}
    assert (tmp_path / w["browse"]["folder"] / "rules.pdf").read_bytes() == b"%PDF rules"
    task, options = seen[0]
    assert "find Perth's footpath vending rules" in task and options["headless"] is True
    assert options["llm"] == "openrouter:deepseek/deepseek-v4.1-flash-1017" and options["max_steps"] == 20


# -- the CEO's next tasks / requests ---------------------------------------------------------------

REQUESTS = [{"ask": "Which area?", "type": "question", "options": ["Perth GCCSA", "Peel too", "CBD only"]},
            {"ask": "Approve $200 of data?", "type": "task", "options": ["Yes", "No"]},
            "Anything else?"]


def test_requests_carry_options_and_ticks_reach_the_next_cycle(tmp_path):
    org = FakeOrg(delegate=False, questions=REQUESTS)
    s = Solver(tmp_path, backend=fixed_cost(org, COST))
    s.set_problem("p")
    c = s.run_cycle()
    assert c["questions"] == ["Which area?", "Approve $200 of data?", "Anything else?"]
    assert c["question_options"] == [["Perth GCCSA", "Peel too", "CBD only"], ["Yes", "No"], []]
    assert c["question_types"] == ["question", "task", "question"]
    s.answer(0, ["", "but cap it at $150", ""], [["Perth GCCSA", "Peel too"], ["Yes"], []])
    a = s.cycles[0]["answers"]
    assert [x["answer"] for x in a] == ["Perth GCCSA; Peel too", "Yes; but cap it at $150"]
    assert a[1]["picked"] == ["Yes"] and a[1]["note"] == "but cap it at $150"
    org.prompts.clear()
    s.run_cycle()
    refine = next(p for p in org.prompts if '"done_when"' in p)
    assert "Perth GCCSA; Peel too" in refine and "cap it at $150" in refine


def test_answers_without_picks_still_work(tmp_path):
    s = Solver(tmp_path, backend=fixed_cost(FakeOrg(delegate=False), COST))
    s.set_problem("p")
    s.run_cycle()
    s.answer(0, ["yes"])
    assert s.cycles[0]["answers"][0]["answer"] == "yes"


# -- web search ------------------------------------------------------------------------------------


class SearchSpy:
    """A backend that records which prompts asked for web search."""

    def __init__(self, org):
        self.org, self.searched, self.engines = org, [], []

    def __call__(self, prompt, web_search=False):
        if web_search:
            self.searched.append(prompt)
            self.engines.append(web_search)
        return self.org(prompt), 0.5 if web_search else COST, None


def test_web_search_is_off_by_default_and_only_in_discover_when_on(tmp_path):
    spy = SearchSpy(FakeOrg(delegate=False))
    s = Solver(tmp_path, backend=spy)
    s.set_problem("p")
    c = s.run_cycle()
    assert spy.searched == [] and c["spend"]["web_searches"] == 0
    s.set_web_search(True)  # on: exa, the cheaper engine
    assert s.web_search == "exa"
    c = s.run_cycle()
    assert spy.searched and all('"finding"' in p for p in spy.searched)  # discover prompts only
    assert set(spy.engines) == {"exa"}
    assert c["spend"]["web_searches"] == len(spy.searched) == 2 * 3  # 2 workstreams x 3 angles
    # The search's price is in the totals.
    assert c["spend"]["total"] == pytest.approx(6 * 0.5 + (3 + 2 * (WS_CALLS - 3)) * COST)


def test_web_search_engine_setting(tmp_path):
    from promptmap_solve.session import Meter, search_engine

    s = Solver(tmp_path)
    assert s.web_search == ""
    s.set_web_search("native")
    assert s.web_search == "native"
    s.set_web_search("off")
    assert s.web_search == ""
    with pytest.raises(ValueError):
        s.set_web_search("bing")
    assert search_engine(True) == "native"  # what pm-solve 0.3.2 stored
    seen = []

    def backend(prompt, web_search=False):
        seen.append(web_search)
        return "x", 0.1, None

    backend.cache_identity = "m"
    meter = Meter(backend, web_search="exa")
    meter("p", config={"web_search": "True"})
    meter("p", config={})
    assert seen == ["exa", False]
    assert meter.cache_identity_for({"web_search": "True"}) == "m+web_search:exa"


# -- the COO and agents ----------------------------------------------------------------------------

TOP_PLAN = [{"title": "open retailer tabs", "brief": "open the AU listings in Chrome", "share": 0.5, "kind": "build"},
            {"title": "rules", "brief": "b", "share": 0.5, "kind": "think"}]


def test_the_coo_can_hand_work_straight_to_an_agent(tmp_path):
    builder = FakeBuilder(cost=0.05)
    org = FakeOrg(delegate=False, plan=TOP_PLAN)
    s = Solver(tmp_path, backend=fixed_cost(org, COST), builder=builder)
    s.set_problem("p")
    s.set_budget(1.0)
    s.set_builds(True)
    c = s.run_cycle()
    agent, manager = c["workstreams"]
    assert agent["kind"] == "build" and agent["status"] == "done" and agent["depth"] == 1
    assert builder.calls[0]["brief"] == "open the AU listings in Chrome"
    assert manager["kind"] == "think" and manager["status"] == "done"
    allocate = next(p for p in org.prompts if '"share": 0.4' in p)
    assert '"kind"' in allocate and "shell commands on the CEO's own" in allocate


def test_with_agents_off_the_coo_is_told_so_and_cannot_use_them(tmp_path):
    builder = FakeBuilder()
    org = FakeOrg(delegate=False, plan=TOP_PLAN)
    s = Solver(tmp_path, backend=fixed_cost(org, COST), builder=builder)
    s.set_problem("p")
    s.set_budget(1.0)
    c = s.run_cycle()
    assert builder.calls == [] and all(w["kind"] == "think" for w in c["workstreams"])
    summary = next(p for p in org.prompts if "reporting to the CEO" in p)
    assert "No agents are switched on" in summary


def test_a_top_level_agent_below_the_minimum_is_not_funded(tmp_path):
    builder = FakeBuilder()
    plan = [{"title": "tiny build", "brief": "b", "share": 0.001, "kind": "build"},  # $0.001 < 3 x $0.002
            {"title": "rules", "brief": "b", "share": 0.999}]
    s = Solver(tmp_path, backend=fixed_cost(FakeOrg(delegate=False, plan=plan), COST), builder=builder)
    s.set_problem("p")
    s.set_budget(1.0)
    s.set_builds(True)
    c = s.run_cycle()
    assert [w["title"] for w in c["workstreams"]] == ["rules"] and c["coo"]["unfunded"] == ["tiny build"]
    assert builder.calls == []


def test_a_budget_the_coo_uses_up_is_recorded_as_not_run(tmp_path):
    org = FakeOrg(delegate=False)
    s = Solver(tmp_path, backend=fixed_cost(org, 0.05))  # refine + allocate = $0.10
    s.set_problem("p")
    s.set_budget(0.06)
    c = s.run_cycle()
    assert c["not_run"] and c["workstreams"] == [] and "Raise the budget to at least $1.00" in c["summary"]["answer"]
    assert c["spend"]["total"] == pytest.approx(0.10)
    assert not any("reporting to the CEO" in p for p in org.prompts)  # no report paid for
    assert len(s.cycles) == 1
