"""Acceptance criteria A1-A12 from docs/PROMPTMAP_T3_MVP_SPEC.md, against a fake T3.

Assertions are about behaviour: which agent turns were sent (exact counts), into
which thread, what was published, and what was refused.  Not "the output is good".
"""

from __future__ import annotations

import json

import pytest

from promptmap_t3.coordinator import Coordinator
from promptmap_t3.fake import FakeT3
from promptmap_t3.t3_client import Crash, tagged_exec

from conftest import RESPONDERS, edit, env

ALL = ["strategy", "app_spec", "app_build", "marketing", "crm", "integration_review"]
AGENCIES = ("Target customer: individual buyers (freelancers paying with their own card).",
            "Target customer: marketing agencies (teams buying for their clients).")


def pin_no_sales_call(c: Coordinator):
    return c.pin("app_spec", "Onboarding must work without a sales call.",
                 conflicts_with=[r"sales[- ]led", r"requires? a sales call"],
                 checks=[{"name": "no-sales-call", "predicate": {"output": "spec", "not_matches": r"(?i)sales[- ]led|book a (sales )?call"}}])


def thread_ids(c: Coordinator) -> dict[str, str]:
    return {n: b["thread_id"] for n, b in c.state.bindings().items()}


def first_build(c: Coordinator, fake: FakeT3):
    rep = c.build()
    assert rep.outcomes == {n: "published" for n in rep.outcomes}, rep.details
    fake.calls.clear()
    return rep


def test_a1_first_build_binds_six_threads_and_publishes(coord, fake):
    rep = coord.build()
    assert set(rep.outcomes) == set(ALL)
    assert all(v == "published" for v in rep.outcomes.values()), rep.details
    assert len(thread_ids(coord)) == 6 and len(set(thread_ids(coord).values())) == 6
    assert fake.call_counts() == {n: 1 for n in ALL}
    checks = {c["name"]: c["ok"] for n in ALL for c in json.loads(coord.state.current_publication(n)["manifest"])["checks"]}
    assert checks["onboarding-self-service"] and checks["one-segment-everywhere"]
    assert all(s["state"] == "current" for s in coord.status())


def test_a2_pinned_decision_survives_strategy_change(coord, fake, project):
    first_build(coord, fake)
    threads = thread_ids(coord)
    d = pin_no_sales_call(coord)
    edit(project, "map/strategy.md", *AGENCIES)

    rep = coord.build()
    assert all(v == "published" for v in rep.outcomes.values()), rep.details
    # Same threads, new tagged turns appended.
    assert thread_ids(coord) == threads
    spec_call = fake.calls_for("app_spec")[-1]
    assert spec_call.thread_id == threads["app_spec"]
    assert tagged_exec(spec_call.message)
    assert "cause=requirement_changed" in spec_call.message  # the decision itself is a requirement change
    assert d.text in spec_call.message
    assert len(fake.threads[threads["app_spec"]].runs) == 2  # history kept, nothing rewritten
    # The decision's landmark ran and the outputs follow the new strategy.
    pub = coord.state.current_publication("app_spec")
    assert {c["source"] for c in json.loads(pub["manifest"])["checks"]} == {d.id}
    assert "agencies" in json.loads(pub["outputs"])["spec"]
    assert "No sales call" in json.loads(pub["outputs"])["spec"]
    assert 'SEGMENT = "agencies"' in (project / "workspace/app/onboarding.py").read_text()


def test_a2_upstream_only_change_is_tagged_parent_changed(coord, fake, project):
    first_build(coord, fake)
    edit(project, "map/strategy.md", *AGENCIES)
    coord.build()
    assert "cause=parent_changed" in fake.calls_for("app_spec")[-1].message


def test_a3_marketing_only_change_reruns_marketing_and_review(coord, fake, project):
    first_build(coord, fake)
    edit(project, "map/marketing.md", "Write marketing drafts", "Write bold marketing drafts")
    rep = coord.build()
    assert fake.call_counts() == {"marketing": 1, "integration_review": 1}
    assert rep.outcomes["app_build"] == rep.outcomes["crm"] == "reused"


def test_a4_unchanged_rebuild_makes_zero_calls(coord, fake):
    first_build(coord, fake)
    rep = coord.build()
    assert fake.calls == [] and rep.calls == 0
    assert set(rep.outcomes.values()) == {"reused"}


def test_a5_identical_producer_output_skips_consumers(coord, fake, project):
    first_build(coord, fake)
    (project / "map/strategy.md").write_text((project / "map/strategy.md").read_text() + "\n(Reviewed by Sam.)\n")
    rep = coord.build()
    assert fake.call_counts() == {"strategy": 1}
    assert rep.outcomes["strategy"] == "published"
    assert all(rep.outcomes[n] == "reused" for n in ALL[1:])


def test_a6_conflict_with_pinned_decision_blocks_without_dispatch(coord, fake, project):
    first_build(coord, fake)
    d = pin_no_sales_call(coord)
    coord.build()
    fake.calls.clear()
    before = coord.state.current_publication("app_spec")["id"]
    edit(project, "map/strategy.md", "Target customer: individual buyers", "Target customer: individual buyers, with sales-led onboarding")
    # The contradiction lives in strategy's not-yet-built output: preview can only say "pending".
    assert {r.node_id: r for r in coord.preview()}["app_spec"].state == "pending"

    rep = coord.build()
    assert rep.outcomes["strategy"] == "published"
    rows = {r.node_id: r for r in coord.preview()}
    assert rows["app_spec"].state == "blocked" and rows["app_spec"].conflicts[0]["decision_id"] == d.id
    assert rep.outcomes["app_spec"] == "blocked"
    assert d.id in rep.details["app_spec"] and "strategy.brief" in rep.details["app_spec"]
    assert rep.outcomes["app_build"] == "blocked"
    assert "app_spec" not in fake.call_counts() and "app_build" not in fake.call_counts()
    assert coord.state.current_publication("app_spec")["id"] == before
    # Independent branches continue.
    assert rep.outcomes["marketing"] in ("published", "reused") and rep.outcomes["crm"] in ("published", "reused")

    # Resolution is explicit: superseding the decision unblocks it.
    coord.supersede(d.id, "Sales-led onboarding is acceptable for agencies.")
    rep = coord.build()
    assert rep.outcomes["app_spec"] == "published", rep.details


def test_a6_agent_reported_conflict_blocks(coord, fake):
    first_build(coord, fake)
    pin_no_sales_call(coord)
    fake.responders["app_spec"] = lambda call: env({"spec": "x"}, status="blocked", conflicts=[
        {"requirement_source": "strategy.brief", "decision_id": "app_spec-d1", "explanation": "needs a call"}])
    rep = coord.build()
    assert rep.outcomes["app_spec"] == "blocked" and "app_spec-d1" in rep.details["app_spec"]
    assert rep.outcomes["app_build"] == "blocked"
    assert "app_build" not in fake.call_counts()


def test_a7_user_steer_during_execution_supersedes_and_stays_pinnable(coord, fake, project):
    first_build(coord, fake)
    edit(project, "map/strategy.md", *AGENCIES)
    tid = thread_ids(coord)["app_spec"]

    def steer(call):
        if call.node == "app_spec":
            fake.hooks.pop("finished")
            fake.user_message(tid, "Make the free trial 30-day, please.")
    fake.hooks["finished"] = steer

    rep = coord.build()
    assert rep.outcomes["app_spec"] == "superseded"
    assert "user_interaction" in rep.details["app_spec"]
    assert rep.outcomes["app_build"] == "blocked" and "app_build" not in fake.call_counts()
    superseded = coord.state.latest_execution("app_spec")
    assert superseded["state"] == "superseded" and superseded["result"]  # kept for review

    msgs = coord.state.messages("app_spec")
    assert [m["text"] for m in msgs] == ["Make the free trial 30-day, please."]
    rep = coord.build()
    assert rep.outcomes["app_spec"] == "published"
    last = fake.calls_for("app_spec")[-1]
    assert "cause=user_interaction" in last.message and "30-day" in last.message
    assert "30 days" in json.loads(coord.state.current_publication("app_spec")["outputs"])["spec"]

    d = coord.pin("app_spec", message_id=msgs[0]["id"])
    assert d.text == "Make the free trial 30-day, please." and msgs[0]["id"] in d.source


def test_a7_user_turn_running_pauses_dispatch(coord, fake, project):
    first_build(coord, fake)
    fake.user_message(thread_ids(coord)["crm"], "thinking aloud", active=True)
    edit(project, "map/marketing.md", "Write marketing drafts", "Write bold marketing drafts")
    rep = coord.build()
    assert rep.outcomes["marketing"] == "blocked" and "user turn" in rep.details["marketing"]
    assert fake.calls == []
    fake.finish_user_turn(thread_ids(coord)["crm"])
    rep = coord.build()
    assert rep.outcomes["marketing"] == "published"
    assert rep.outcomes["crm"] == "published"  # the user's crm message is a new input


@pytest.mark.parametrize("point", ["delivered", "before_run_saved", "running", "finished"])
def test_a8_restart_after_send_recovers_without_duplicate(project, point):
    fake = FakeT3(dict(RESPONDERS))
    c = Coordinator(project, fake, foreign_wait=0, poll_interval=0)
    first_build(c, fake)
    edit(project, "map/crm.md", "Design the CRM", "Carefully design the CRM")

    def die(call):
        fake.hooks.pop(point)
        raise Crash(point)
    fake.hooks[point] = die
    with pytest.raises(Crash):
        c.build()
    c.close()

    c2 = Coordinator(project, fake, foreign_wait=0, poll_interval=0)
    rep = c2.build()
    assert fake.call_counts() == {"crm": 1}, f"crash at {point} caused a duplicate send"
    assert rep.outcomes["crm"] == "reused"  # recovery published the delivered run's result
    assert c2.state.latest_execution("crm")["state"] == "published"
    c2.close()


def test_a8_crash_before_send_is_sent_once_later(project):
    fake = FakeT3(dict(RESPONDERS))
    c = Coordinator(project, fake, foreign_wait=0, poll_interval=0)
    first_build(c, fake)
    edit(project, "map/crm.md", "Design the CRM", "Carefully design the CRM")
    real_run = fake.run

    def crash_before(sub, on_thread, on_run):
        raise Crash("before send")
    fake.run = crash_before
    with pytest.raises(Crash):
        c.build()
    fake.run = real_run
    c.close()
    c2 = Coordinator(project, fake, foreign_wait=0, poll_interval=0)
    rep = c2.build()
    assert rep.outcomes["crm"] == "published"
    assert fake.call_counts() == {"crm": 1}
    states = [x["state"] for x in c2.state.executions("crm")]
    assert states[-2:] == ["cancelled", "published"]
    c2.close()


def test_a8_lost_output_is_surfaced_not_resent(project):
    fake = FakeT3(dict(RESPONDERS), rereadable_output=False)  # like the t3 CLI
    c = Coordinator(project, fake, foreign_wait=0, poll_interval=0)
    first_build(c, fake)
    edit(project, "map/crm.md", "Design the CRM", "Carefully design the CRM")

    def die(call):
        fake.hooks.pop("finished")
        raise Crash()
    fake.hooks["finished"] = die
    with pytest.raises(Crash):
        c.build()
    c.close()
    c2 = Coordinator(project, fake, foreign_wait=0, poll_interval=0)
    rep = c2.build()
    assert fake.call_counts() == {"crm": 1}
    assert rep.outcomes["crm"] == "failed" and "pm-t3 retry crm" in rep.details["crm"]
    rep = c2.build(retry={"crm"})  # explicit
    assert rep.outcomes["crm"] == "published" and fake.call_counts() == {"crm": 2}
    assert "cause=retry" in fake.calls_for("crm")[-1].message
    c2.close()


def test_a9_child_feedback_applies_next_round_only(coord, fake):
    first_build(coord, fake)
    orig = RESPONDERS["app_build"]

    def with_feedback(call):
        out = orig(call)
        out["feedback"] = [{"to": "app_spec", "proposal": "Support team accounts from day one.",
                            "evidence": "agencies invite colleagues"}]
        return out
    fake.responders["app_build"] = with_feedback
    rep = coord.build(only={"app_build"}, retry=set())
    assert rep.outcomes["app_build"] == "reused"  # nothing changed: no call, no feedback
    with_fp_change = coord.root / "workspace/app/onboarding.py"
    with_fp_change.write_text(with_fp_change.read_text() + "\n# touched\n")
    rep = coord.build()
    assert rep.outcomes["app_build"] == "published"
    # app_build rewrote identical content: the review's inputs did not change (A5).
    assert fake.call_counts() == {"app_build": 1}
    pending = coord.state.feedback("app_spec", "pending")
    assert len(pending) == 1
    assert rep.outcomes["app_spec"] == "reused"  # no reverse edge, no fixed-point loop
    fake.responders["app_build"] = orig

    coord.decide_feedback(pending[0]["id"], accept=True)
    rows = {r.node_id: r for r in coord.preview()}
    assert rows["app_spec"].direct == ["feedback_accepted"]
    fake.calls.clear()
    rep = coord.build()
    assert rep.outcomes["app_spec"] == "published"
    assert "cause=feedback_accepted" in fake.calls_for("app_spec")[0].message
    assert "team" in json.loads(coord.state.current_publication("app_spec")["outputs"])["spec"]


def test_a9_rejected_feedback_is_retained(coord, fake):
    first_build(coord, fake)
    fid = coord.state.add_feedback("ex-x", "app_build", "app_spec", "p", "e")
    coord.decide_feedback(fid, accept=False)
    assert coord.state.feedback("app_spec")[0]["status"] == "rejected"
    assert coord.build().calls == 0


def test_a10_model_change_and_workspace_edit_invalidate(coord, fake, project):
    first_build(coord, fake)
    fake.set_model(thread_ids(coord)["crm"], "codex", "gpt-6")
    (project / "workspace/app/onboarding.py").write_text("SEGMENT = 'x'\n")
    rows = {r.node_id: r for r in coord.preview()}
    assert rows["crm"].direct == ["model_change"]
    assert rows["app_build"].direct == ["workspace_change"]
    assert rows["marketing"].state == "current"
    rep = coord.build()
    assert fake.call_counts() == {"crm": 1, "app_build": 1}  # same outputs: review reused
    assert "cause=model_changed" in fake.calls_for("crm")[0].message
    # The coordinator never switches the model back.
    assert fake.threads[thread_ids(coord)["crm"]].model == "gpt-6"
    assert coord.effective_model(coord.project.nodes["crm"])["model"] == "gpt-6"


@pytest.mark.parametrize("bad", ["invalid", "check", "artifact", "traversal", "unexpected_write"])
def test_a11_bad_result_keeps_candidate_and_blocks_consumers(coord, fake, project, bad):
    first_build(coord, fake)
    old_pub = coord.state.current_publication("app_build")["id"]
    orig = RESPONDERS["app_build"]

    def broken(call):
        out = orig(call)
        if bad == "invalid":
            del out["outputs"]["manifest"]
        elif bad == "check":
            (project / "workspace/app/onboarding.py").write_text(
                'SEGMENT = "agencies"\ndef onboard(u):\n    return {"completed": True, "steps": ["book_sales_call"], "sales_call_required": True}\n')
        elif bad == "artifact":
            out["artifacts"] = ["app/missing.py"]
        elif bad == "traversal":
            out["artifacts"] = ["app/../../promptmap-t3.yml"]
        elif bad == "unexpected_write":
            (project / "workspace/README.md").write_text("surprise")
        return out
    fake.responders["app_build"] = broken
    edit(project, "map/strategy.md", *AGENCIES)
    rep = coord.build()
    assert rep.outcomes["app_build"] == "failed", rep.details
    assert rep.outcomes["integration_review"] == "blocked"
    assert "integration_review" not in fake.call_counts()
    ex = coord.state.latest_execution("app_build")
    assert ex["state"] == "failed" and ex["result"]  # candidate retained for diagnosis
    assert coord.state.current_publication("app_build")["id"] == old_pub
    st = {s["id"]: s for s in coord.status()}
    assert st["app_build"]["state"] == "failed" and st["app_build"]["published"]["execution"] in old_pub
    # Independent branches still ran.
    assert rep.outcomes["marketing"] == "published" and rep.outcomes["crm"] == "published"
    # No automatic retry loop.
    fake.calls.clear()
    assert coord.build().calls == 0 and fake.calls == []


def test_a12_own_writes_do_not_retrigger_but_foreign_edits_do(coord, fake, project):
    first_build(coord, fake)
    edit(project, "map/app_build.md", "Use only the Python standard library.", "Use only the standard library.")
    rep = coord.build()
    assert rep.outcomes["app_build"] == "published"
    fake.calls.clear()
    assert coord.build().calls == 0 and fake.calls == []
    (project / "workspace/app/onboarding.py").write_text((project / "workspace/app/onboarding.py").read_text() + "# hand edit\n")
    rows = {r.node_id: r for r in coord.preview()}
    assert rows["app_build"].direct == ["workspace_change"]


def test_status_shows_thread_link_and_unknown_freshness(coord, fake):
    first_build(coord, fake)
    st = {s["id"]: s for s in coord.status()}
    assert st["crm"]["link"].startswith("https://t3.example/threads/")
    real_read = fake.read

    def offline(tid):
        from promptmap_t3.t3_client import T3Error
        raise T3Error("server unreachable")
    fake.read = offline
    st = {s["id"]: s for s in coord.status()}
    assert st["crm"]["freshness"] == "unknown"
    rep = coord.build()
    assert set(rep.outcomes.values()) == {"blocked"} and fake.calls == []
    fake.read = real_read
