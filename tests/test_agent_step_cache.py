"""The agent step cache: a run cut off mid-way replays its steps on restart."""

from __future__ import annotations

import json

import pytest

from promptmap import agent_step_cache
from promptmap.executor import mini_swe

from tests.test_each_fanout import run_models

#: The scripted agent: look around, write a file, read it back, submit.
COMMANDS = [
    "pwd",
    "echo hi > note.txt",
    "cat note.txt",
    "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nall done\\n'",
]

MODEL = '{{ config(model_type="coding_agent", agent_model="gpt-4o-mini", agent_cost_limit=2) }}write a note'


@pytest.fixture(autouse=True)
def step_cache(tmp_path, monkeypatch):
    path = tmp_path / "agent_steps.db"
    monkeypatch.setenv("PROMPTMAP_AGENT_STEP_CACHE", str(path))
    return path


def _response(step: int):
    import litellm

    return litellm.ModelResponse(
        model="gpt-4o-mini",
        choices=[{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": f"step {step}",
            "tool_calls": [{"id": f"call_{step}", "type": "function", "function": {
                "name": "bash", "arguments": json.dumps({"command": COMMANDS[step]})}}],
        }}],
        usage={"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
    )


def scripted_llm(monkeypatch, *, die_at: int | None = None) -> list[list]:
    """A real litellm-backed agent model whose API call is scripted.

    Returns the list of requests that reached the "API" (cache misses).
    ``die_at`` raises on that live call, as if the run was killed.
    """
    from minisweagent.models import get_model

    live: list[list] = []

    def fake_query(messages, **kwargs):
        step = len([m for m in messages if m.get("role") == "assistant"])
        if die_at is not None and len(live) == die_at:
            raise KeyboardInterrupt("cut off")
        live.append(messages)
        return _response(step)

    def model(name, model_cfg):
        m = get_model(name, model_cfg)
        m._query = fake_query
        return m

    monkeypatch.setattr(mini_swe, "_agent_model", model)
    return live


def test_restart_after_cut_off_replays_steps_word_for_word(monkeypatch):
    first = scripted_llm(monkeypatch, die_at=2)
    with pytest.raises(KeyboardInterrupt):
        run_models({"fix": MODEL})
    assert len(first) == 2  # steps 1 and 2 were paid for, then the run died

    # Restart: a fresh run database, so promptmap's own cache has nothing.
    again = scripted_llm(monkeypatch)
    _, _, results = run_models({"fix": MODEL})

    assert results["fix"].value["output"].strip() == "all done"
    assert results["fix"].value["changes"] == {"note.txt": "hi\n"}
    # Steps 1-2 came from the step cache; only steps 3 and 4 hit the API.
    assert len(again) == 2
    assert [m["content"] for m in again[0] if m.get("role") == "assistant"] == ["step 0", "step 1"]


def test_identical_rerun_makes_no_llm_calls(monkeypatch):
    scripted_llm(monkeypatch)
    run_models({"fix": MODEL})
    again = scripted_llm(monkeypatch)
    _, _, results = run_models({"fix": MODEL})
    assert again == []
    assert results["fix"].value["output"].strip() == "all done"


def test_clear_forgets_steps(monkeypatch):
    scripted_llm(monkeypatch)
    run_models({"fix": MODEL})
    assert agent_step_cache.clear(["other"]) == 0
    assert agent_step_cache.clear(["fix"]) == 4
    again = scripted_llm(monkeypatch)
    run_models({"fix": MODEL})
    assert len(again) == 4


def test_off_switch(monkeypatch):
    monkeypatch.setenv("PROMPTMAP_AGENT_STEP_CACHE", "off")
    scripted_llm(monkeypatch)
    run_models({"fix": MODEL})
    again = scripted_llm(monkeypatch)
    run_models({"fix": MODEL})
    assert len(again) == 4


def test_scratch_dir_is_stable_but_never_shared():
    with agent_step_cache.scratch_dir("pm-test-", "k") as a:
        (a / "left-over").write_text("x")
        with agent_step_cache.scratch_dir("pm-test-", "k") as b:
            assert b != a  # same key while a is in use: a random folder
    with agent_step_cache.scratch_dir("pm-test-", "k") as c:
        assert c == a and not (c / "left-over").exists()


def test_restart_replays_past_output_that_differs_only_in_noise(monkeypatch):
    """A step whose output carries a fresh duration must not end the replay."""
    noisy = 'python3 -c "import time; print(\'1 passed in %.6fs\' % (time.time() % 1))"'
    monkeypatch.setitem(globals(), "COMMANDS", [noisy, *COMMANDS[1:]])
    first = scripted_llm(monkeypatch, die_at=3)
    with pytest.raises(KeyboardInterrupt):
        run_models({"fix": MODEL})
    assert len(first) == 3

    again = scripted_llm(monkeypatch)
    _, _, results = run_models({"fix": MODEL})
    assert results["fix"].value["output"].strip() == "all done"
    # Steps 1-3 replayed although step 1 printed a different time; only step 4 is live.
    assert len(again) == 1


def test_key_still_tells_real_differences_apart():
    def key(observation, command="pytest"):
        return agent_step_cache.step_key("m", [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task at 10:31:07"},
            {"role": "assistant", "content": command},
            {"role": "user", "content": observation},
        ], {})

    assert key("3 passed in 2.74s") == key("3 passed in 0.91s")
    assert key("<x at 0x7f3a9c2b1d40>") == key("<x at 0x7f00deadbeef>")
    assert key("3 passed in 2.74s") != key("2 passed, 1 failed in 2.74s")
    assert key("ok", "sleep 5s") != key("ok", "sleep 10s")  # commands are exact
    task = lambda t: agent_step_cache.step_key("m", [{"role": "system", "content": "s"},
                                                     {"role": "user", "content": t}], {})
    assert task("deadline 10:31:07") != task("deadline 11:00:00")  # the task is exact


def test_normalise_placeholders():
    n = agent_step_cache.normalise
    assert n("-rw-r--r--  1 me  staff  3 Dec  2 10:31 note.txt") == "-rw-r--r--  1 me  staff  3 <time> note.txt"
    assert n("2026-12-02T10:31:07.123Z start") == "<time> start"
    assert n("/tmp/tmpk3j_9x2a/x") == "/tmp/tmp<rand>/x"
    assert n("x (3.2 MB/s) ━━━━━━━━━━ 100%") == "x (<rate>) <bar> 100%"
    assert n("version 2.74, ran 12 tests") == "version 2.74, ran 12 tests"


# -- spend: what the agent's own LLM calls cost ------------------------------------------------


def test_agent_reports_the_cost_of_the_calls_it_made(monkeypatch):
    scripted_llm(monkeypatch)
    _, _, results = run_models({"fix": MODEL})
    out = results["fix"].value
    assert out["n_calls"] == 4 and out["cost"] > 0 and out["unpriced_calls"] == 0


def test_replayed_steps_cost_nothing(monkeypatch):
    scripted_llm(monkeypatch, die_at=2)
    with pytest.raises(KeyboardInterrupt):
        run_models({"fix": MODEL})
    scripted_llm(monkeypatch)
    _, _, results = run_models({"fix": MODEL})
    full = results["fix"].value
    assert full["n_calls"] == 2  # steps 3 and 4; 1-2 came from the step cache
    assert full["cost"] > 0


def test_an_unpriced_model_counts_its_calls_and_uses_the_providers_price(monkeypatch):
    """Not in LiteLLM's table: the provider's usage.cost if given, else 0 and counted."""
    from minisweagent.models import get_model

    priced_by_provider = {0, 1}  # the first two responses carry usage.cost

    def fake_query(messages, **kwargs):
        step = len([m for m in messages if m.get("role") == "assistant"])
        r = _response(step)
        r.model = "nobody/unknown-model"
        if step in priced_by_provider:
            r.usage.cost = 0.01
        return r

    def model(name, model_cfg):
        m = get_model("nobody/unknown-model", model_cfg)
        m._query = fake_query
        return m

    monkeypatch.setattr(mini_swe, "_agent_model", model)
    _, _, results = run_models({"fix": MODEL})
    out = results["fix"].value
    assert out["output"].strip() == "all done"  # unpriced calls do not stop the agent
    assert out["n_calls"] == 4 and out["unpriced_calls"] == 2
    assert out["cost"] == pytest.approx(0.02)


def test_agent_tokens_join_the_run_tally(monkeypatch):
    """coding_agent's tokens count like any LLM call's; its own reuse (a hit) spends none."""
    scripted_llm(monkeypatch)
    storage, _, results = run_models({"fix": MODEL})
    assert results["fix"].value["spent_tokens"] == 4 * 1100
    assert results["fix"].spent_tokens == 4 * 1100

    _, _, again = run_models({"fix": MODEL}, storage=storage)  # coding_agent's own hit
    assert again["fix"].value["cache"] == "hit"
    assert again["fix"].spent_tokens is None
    assert again["fix"].value["spent_tokens"] == 0


def test_replayed_steps_spend_no_tokens(monkeypatch):
    scripted_llm(monkeypatch, die_at=2)
    with pytest.raises(KeyboardInterrupt):
        run_models({"fix": MODEL})
    scripted_llm(monkeypatch)
    _, _, results = run_models({"fix": MODEL})
    assert results["fix"].spent_tokens == 2 * 1100  # steps 3 and 4 only


def test_agent_kind_tokens_join_the_run_tally(monkeypatch):
    scripted_llm(monkeypatch)
    _, _, results = run_models({"fix": MODEL.replace("coding_agent", "agent")})
    assert results["fix"].spent_tokens == 4 * 1100
