"""pm-code: an instruction becomes a warm-start .prompt whose output calls pm tools."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from promptmap.workspace import Workspace
from promptmap_code.session import (DEFAULT_INSTRUCTIONS, MAX_CODING_AGENTS, OUTLINE, PREVIOUS_BLOCK, Session,
                                    cache_check, parse_plan, skill_text, with_skill)

FINAL = """Here is the plan for the todo app.

### coding_agent: build_cli
Create todo.py with add, list and done commands.

### coding_agent: `write_tests`
Add tests/test_todo.py.

### prompt: storage
Decide how tasks are stored.
"""


class FakeLLM:
    """A scripted model: replies in order, recording each prompt and its attached files."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []
        self.files = []

    def __call__(self, prompt, files=None):
        self.prompts.append(prompt)
        self.files.append([getattr(f, "name", str(f)) for f in files or []])
        return self.replies.pop(0) if self.replies else "ok"


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "map").mkdir()
    return Workspace(tmp_path)


def test_parse_plan_reads_headings_and_limits():
    plan = parse_plan(FINAL)
    assert [(c.tool, c.name) for c in plan.calls] == [
        ("coding_agent", "build_cli"), ("coding_agent", "write_tests"), ("prompt", "storage")]
    assert plan.calls[0].text == "Create todo.py with add, list and done commands."
    many = "\n".join(f"## coding_agent: a{i}\ntask {i}" for i in range(MAX_CODING_AGENTS + 1))
    plan = parse_plan(many + "\n## Coding_Agent: a0\nagain")
    assert len(plan.calls) == MAX_CODING_AGENTS
    assert any("more than" in d for d in plan.dropped) and any("twice" in d for d in plan.dropped)
    assert parse_plan("no headings here").calls == []
    # Outputs from chat-era pm-code still work.
    assert parse_plan("### chat: x\ndo x").calls[0].tool == "prompt"
    connect = parse_plan("### connect: a -> b\n### connect: nope").calls
    assert [(c.name, c.target) for c in connect] == [("a", "b")]


def test_a_prompt_is_warm_start_with_instructions_and_previous(ws):
    s = Session(ws)
    s.create_prompt("app", "Build a todo app.")
    src = ws.source("app")
    config = ws.construct().get_config("app")
    assert config.get("warm_start") is True and config.get("promptfiles") == ["pm_code"]
    assert "model_type" not in config
    assert src.rstrip().endswith(PREVIOUS_BLOCK) and OUTLINE in src
    assert (ws.root / "PM_CODE.md").read_text().startswith("# pm-code instructions")
    assert "pm_code: PM_CODE.md" in (ws.root / "promptfiles.yml").read_text()


def test_previous_input_and_output_are_included_without_nesting(ws):
    llm = FakeLLM("FIRST", "SECOND", "THIRD")
    s = Session(ws, llm_call=llm)
    s.create_prompt("app", "Build v1.")
    s.run(["app"])
    assert "<previous_input>" not in llm.prompts[0]
    assert llm.files[0] and llm.files[0][0].endswith("PM_CODE.md")
    ws.set_body("app", ws.source("app").split("}}\n", 1)[1].replace("Build v1.", "Build v2."))
    s.run(["app"])
    assert "Build v2." in llm.prompts[1] and "<previous_output>\nFIRST\n</previous_output>" in llm.prompts[1]
    assert "Build v1." in llm.prompts[1].split("<previous_input>")[1]
    ws.set_body("app", ws.source("app").split("}}\n", 1)[1].replace("Build v2.", "Build v3."))
    s.run(["app"])
    third = llm.prompts[2]
    assert third.count("<previous_input>") == 1 and "SECOND" in third and "FIRST" not in third


def test_unchanged_input_reuses_the_last_answer(ws):
    llm = FakeLLM("FIRST", "SECOND")
    s = Session(ws, llm_call=llm)
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.run(["app"])  # same input: the previous block is new, but the answer is reused
    assert len(llm.prompts) == 1 and ws.output("app") == "FIRST"


def test_cache_check_compares_the_input_above_previous():
    class Prev:
        prompt = "Build.\n\nmap"

    assert cache_check("Build.\n\nmap\n\n<previous_input>\nold\n</previous_input>", Prev)
    assert not cache_check("Build more.\n\nmap\n\n<previous_input>\nold", Prev)
    assert not cache_check("not a pm-code prompt", Prev)


def test_output_creates_children_that_ref_the_prompt(ws):
    s = Session(ws, llm_call=FakeLLM(FINAL))
    s.create_prompt("app", "Build a todo app.")
    s.run(["app"])
    done, _ = s.apply("app")
    assert [(c.label, st) for c, st in done] == [
        ("coding_agent build_cli", "created"), ("coding_agent write_tests", "created"),
        ("prompt storage", "created"), ("connect build_cli -> write_tests", "chained")]  # both write src
    names = {n["name"]: n for n in ws.nodes()}
    assert names["build_cli"]["path"] == "app/build_cli.coding.prompt"
    assert names["storage"]["path"] == "app/storage.chat.prompt"
    assert names["build_cli"]["model_type"] == "coding_agent"
    assert "app" in names["storage"]["depends_on"]
    assert ws.construct().get_config("storage").get("warm_start") is True
    assert ws.source("storage").rstrip().endswith(PREVIOUS_BLOCK)
    assert [st for _, st in s.apply("app")[0]] == ["exists"] * 3


def test_existing_nodes_keep_the_users_edits(ws):
    s = Session(ws, llm_call=FakeLLM(FINAL, FINAL.replace("Create todo.py", "Create app.py")))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.apply("app")
    ws.set_body("build_cli", ws.source("build_cli").split("}}\n", 1)[1] + "\nMy own line.")
    ws.set_body("app", ws.source("app").split("}}\n", 1)[1].replace("Build.", "Build more."))
    s.run(["app"])
    done = {c.name: st for c, st in s.apply("app")[0]}
    assert done["build_cli"] == "updated" and done["storage"] == "exists"
    src = ws.source("build_cli")
    assert "My own line." in src and "Create app.py" in src and "Create todo.py" not in src
    assert src.index("[app]\nCreate app.py") < src.index("[/app]") < src.index(OUTLINE)
    assert [st for _, st in s.apply("app")[0]] == ["exists"] * 3  # replaced once


def test_a_changed_task_replaces_the_parents_section(ws):
    llm = FakeLLM("### prompt: storage\nPick {{ storage }}.", "Use sqlite.",
                  "### prompt: storage\nPick storage for 1M rows.", "Use postgres.")
    s = Session(ws, llm_call=llm)
    s.create_prompt("app", "Build.")
    assert ws.source("app").split("}}\n", 1)[1].startswith("Build.\n\n" + OUTLINE)
    s.build(rounds=5)
    assert ws.source("storage").split("}}\n", 1)[1].startswith(
        "[app]\n{% raw %}Pick {{ storage }}.{% endraw %}\n[/app]\n\n" + OUTLINE)
    ws.set_body("app", ws.source("app").split("}}\n", 1)[1].replace("Build.", "Build big."))
    rounds = []
    s.build(rounds=5, report=lambda i, applied, results: rounds.append([st for _, _, st in applied]))
    assert rounds == [["updated"], ["exists"]]
    chat = ws.source("storage").split("}}\n", 1)[1].split(OUTLINE)[0]
    assert chat.strip() == "[app]\nPick storage for 1M rows.\n[/app]"
    # The child reran on the new task, seeing its previous input and output.
    assert "Pick storage for 1M rows." in llm.prompts[-1] and "Use sqlite." in llm.prompts[-1]
    assert ws.output("storage") == "Use postgres." and len(llm.prompts) == 4  # no stale re-run


def test_sections():
    from promptmap_code.session import section_text, set_section
    body = "[p]\nDo x.\n[/p]\n\nMine.\n\n" + OUTLINE + "\n\nrest"
    new = set_section(body, "p", "Do y.")
    assert new == "[p]\nDo y.\n[/p]\n\nMine.\n\n" + OUTLINE + "\n\nrest"
    assert section_text(new, "p") == "Do y." and section_text(new, "q") is None
    # Missing section: added on top, the person's text kept below it.
    assert set_section("Mine.\n\n" + OUTLINE, "p", "Do x.") == "[p]\nDo x.\n[/p]\n\nMine.\n\n" + OUTLINE + "\n"
    # pm-code 0.3.0 chat turns from the parent and the agent are dropped.
    legacy = "[user:p] Do x.\n\n[agent] did x\n\n[user] Mine.\n\n[user:p] Do y.\n\n" + OUTLINE
    assert set_section(legacy, "p", "Do z.") == "[p]\nDo z.\n[/p]\n\nMine.\n\n" + OUTLINE + "\n"


def test_connect_keeps_the_previous_block_last(ws):
    s = Session(ws, llm_call=FakeLLM(FINAL + "\n### connect: build_cli -> storage\n"))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    done, _ = s.apply("app")
    assert ("connect build_cli -> storage", "connected") in [(c.label, st) for c, st in done]
    src = ws.source("storage")
    assert src.rstrip().endswith(PREVIOUS_BLOCK) and "ref('build_cli.output')" in src
    assert [st for _, st in s.apply("app")[0]][-1] == "unchanged"


def test_connect_between_coding_agents_continues_code(ws):
    reply = "### coding_agent: a\nmake a\n\n### coding_agent: b\nmake b\n\n### connect: a -> b\n"
    s = Session(ws, llm_call=FakeLLM(reply))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    assert ("connect a -> b", "continues code") in [(c.label, st) for c, st in s.apply("app")[0]]
    assert ws.construct().get_config("b").get("inherit_coding_folder") == "a"


def test_an_output_cannot_connect_into_its_own_prompt(ws):
    ws.add_node("notes", "x", {"model_type": "template"})
    s = Session(ws, llm_call=FakeLLM("### connect: notes -> app\n"))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    assert s.apply("app")[0][0][1].startswith("skipped")


def test_build_applies_outputs_until_nothing_changes(ws):
    llm = FakeLLM("### prompt: storage\nPick storage.", "Use sqlite.")
    s = Session(ws, llm_call=llm)
    s.create_prompt("app", "Build.")
    rounds = []
    n = s.build(rounds=5, report=lambda i, applied, results: rounds.append([st for _, _, st in applied]))
    assert n == 2 and rounds == [["created"], ["exists"]]
    assert ws.output("storage") == "Use sqlite." and len(llm.prompts) == 2


def test_build_defaults_to_one_round_and_leaves_the_rest_for_the_next_run(ws):
    llm = FakeLLM("### prompt: storage\nPick storage.", "Use sqlite.")
    s = Session(ws, llm_call=llm)
    s.create_prompt("app", "Build.")
    assert s.build() == 1 and s.pending
    assert ws.output("storage") == "Use sqlite." and len(llm.prompts) == 2
    assert s.build() == 1 and not s.pending and len(llm.prompts) == 2


def test_pm_code_md_carries_the_latest_promptmap_skill(ws):
    skill = skill_text()
    assert skill and "# promptmap" in skill and not skill.startswith("---")
    s = Session(ws, llm_call=FakeLLM("A", "B"))
    s.create_prompt("app", "Build.")
    path = ws.root / "PM_CODE.md"
    assert path.read_text() == with_skill(DEFAULT_INSTRUCTIONS)
    path.write_text(path.read_text().replace(skill, "old skill") + "\nMy rule.\n")
    s.build(rounds=1)
    text = path.read_text()
    assert skill in text and "old skill" not in text and "My rule." in text
    assert text.count("BEGIN promptmap skill") == 1


def test_chat_era_instructions_are_replaced(ws):
    (ws.root / "PM_CODE.md").write_text("# pm-code chat instructions\nold")
    Session(ws).create_prompt("app", "Build.")
    assert (ws.root / "PM_CODE.md").read_text().startswith("# pm-code instructions")


def test_old_chats_become_prompts_with_their_refinements(ws):
    body = (f"Build.\n\n{OUTLINE}\n\nThe chat 'root' that created this node concluded:\n{{{{ ref('notes') }}}}"
            "\n\nInput from notes:\n{{ ref('notes') }}")
    ws.add_node("notes", "x", {"model_type": "template"})
    ws.add_node("old", body, {"model_type": "chat", "chat_instruction_file": "PM_CODE.md"})
    ws.add_node("mine", "My own chat.", {"model_type": "chat"})
    s = Session(ws)
    s.ws.chat_history = lambda name: [{"role": "user", "content": "Use sqlite."},
                                      {"role": "assistant", "content": "ok"}]
    assert s.migrate_chats() == ["old"]
    assert s.migrate_chats() == []
    config = ws.construct().get_config("old")
    assert "model_type" not in config and "chat_instruction_file" not in config
    assert config.get("warm_start") is True
    src = ws.source("old")
    assert "Build.\n\nRefinements, in order (later ones win):\n- Use sqlite." in src
    assert "The prompt 'root'" in src and "Input from notes" in src
    assert src.rstrip().endswith(PREVIOUS_BLOCK)
    assert ws.construct().get_config("mine").get("model_type") == "chat"
    assert [n["name"] for n in s.prompts()] == ["old"]


def test_cli_writes_the_instruction_and_builds(tmp_path, monkeypatch):
    import promptmap_code.session as session_mod
    from promptmap_code import cli

    llm = FakeLLM("### coding_agent: build_cli\nCreate todo.py.")

    class TestSession(session_mod.Session):
        def __init__(self, ws, **kw):
            super().__init__(ws, llm_call=llm)

        def _run(self, select, **kw):  # prompts only: coding agents are not run in tests
            return super()._run([n["name"] for n in self.prompts()], **kw)

    monkeypatch.setattr(session_mod, "Session", TestSession)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    args = ["--root", str(tmp_path), "-m", "anthropic/claude-sonnet-5-5"]
    result = CliRunner().invoke(cli.main, ["build a todo CLI", *args])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "map" / "plan.chat.prompt").read_text().count("build a todo CLI") == 1
    assert (tmp_path / "map" / "plan" / "build_cli.coding.prompt").exists()
    assert "created coding_agent build_cli" in result.output
    again = CliRunner().invoke(cli.main, ["again", *args])
    assert again.exit_code == 2 and "already exists" in again.output
    rebuilt = CliRunner().invoke(cli.main, args)
    assert rebuilt.exit_code == 0 and len(llm.prompts) == 1  # nothing changed: reused


def test_cli_without_prompts_asks_for_an_instruction(tmp_path, monkeypatch):
    from promptmap_code import cli

    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    result = CliRunner().invoke(cli.main, ["--root", str(tmp_path), "-m", "anthropic/claude-sonnet-5-5"])
    assert result.exit_code == 2 and "pm-code \"<what to build>\"" in result.output


def test_cli_needs_a_model(tmp_path, monkeypatch):
    from promptmap_code import cli

    monkeypatch.delenv("PM_CODE_MODEL", raising=False)
    monkeypatch.delenv("MSWEA_MODEL_NAME", raising=False)
    result = CliRunner().invoke(cli.main, ["--root", str(tmp_path)])
    assert result.exit_code == 2 and "no model" in result.output



def test_run_reports_progress(ws):
    import asyncio

    from promptmap.model_types import ModelKind, get_model_kind, register_model_kind, report_progress

    if get_model_kind("stepper_test") is None:
        async def stepper(rendered, call):  # reports steps from a worker thread, like the agent kinds
            def work():
                report_progress(call.spec.name, 2, 5)
                return "POEM"
            return await asyncio.to_thread(work)

        register_model_kind(ModelKind("stepper_test", stepper))
    events = []
    s = Session(ws, progress=lambda *e: events.append(e), llm_call=lambda p: "unused")
    ws.add_node("topic", "cats", {"model_type": "template"})
    ws.add_node("poem", "Poem about:", {"model_type": "stepper_test"})
    ws.connect("topic", "poem")
    assert s.run(["poem"])["poem"] == "POEM"
    assert ("start", "poem", "") in events and ("step", "poem", "2/5") in events
    assert ("done", "poem", "success") in events


def test_cli_progress_printer():
    from promptmap_code.cli import NodeProgress

    p = NodeProgress()
    p("start", "build", "")
    p("step", "build", "3")
    assert p.running == {"build": "step 3"} and p.status is not None
    p("done", "build", "success")
    assert p.running == {} and p.status is None


# -- API keys ----------------------------------------------------------------------

def test_missing_api_keys_knows_openai_like_providers(monkeypatch):
    from promptmap_code.cli import missing_api_keys

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    assert "SARVAM_API_KEY" in missing_api_keys("sarvam/sarvam-m")
    monkeypatch.setenv("SARVAM_API_KEY", "x")
    assert "SARVAM_API_KEY" not in missing_api_keys("sarvam/sarvam-m")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert missing_api_keys("anthropic/claude-sonnet-5-5") == ["ANTHROPIC_API_KEY"]


def test_cli_fails_fast_on_a_missing_key(tmp_path, monkeypatch):
    from promptmap_code import cli

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    result = CliRunner().invoke(cli.main, ["--root", str(tmp_path), "-m", "sarvam/sarvam-m"])
    assert result.exit_code == 2 and "SARVAM_API_KEY" in result.output


def test_cli_loads_the_project_env(tmp_path, monkeypatch):
    import os

    from promptmap_code import cli

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    (tmp_path / ".env").write_text("SARVAM_API_KEY=from-dotenv\n")
    result = CliRunner().invoke(cli.main, ["--root", str(tmp_path), "-m", "sarvam/sarvam-m"])
    assert result.exit_code == 2 and "no pm-code prompts" in result.output
    assert os.environ.pop("SARVAM_API_KEY") == "from-dotenv"


def test_a_new_prompt_is_tagged_chat(ws):
    Session(ws).create_prompt("app", "Build.")
    assert (ws.root / "map" / "app.chat.prompt").is_file()


def test_tag_files_renames_what_pm_code_wrote(ws):
    ws.add_node("plan", f"Plan.\n\n{OUTLINE}\n\n{PREVIOUS_BLOCK}", {"warm_start": True})
    ws.add_coding_agent_node("build", f"Build.\n\n{OUTLINE}\n\n{{{{ ref('plan') }}}}", folder="plan")
    ws.add_node("mine", "My own prompt.")
    s = Session(ws)
    assert sorted(s.tag_files()) == [("plan.prompt", "plan.chat.prompt"),
                                     ("plan/build.prompt", "plan/build.coding.prompt")]
    assert (ws.root / "map" / "mine.prompt").is_file()
    assert s.tag_files() == []
    assert {n["name"] for n in ws.nodes()} == {"plan", "build", "mine"}


def test_tag_files_moves_pmcode_files_to_chat(ws):
    ws.add_node("plan", f"Plan.\n\n{OUTLINE}\n\n{PREVIOUS_BLOCK}", {"warm_start": True}, tag="pmcode")
    assert Session(ws).tag_files() == [("plan.pmcode.prompt", "plan.chat.prompt")]
    assert [n["name"] for n in ws.nodes()] == ["plan"]


def test_pm_code_md_from_0_3_0_loses_the_chat_wording(tmp_path):
    from promptmap_code.session import _NEW_INPUT_BULLET, _OLD_INPUT_BULLET, ensure_instructions
    old = DEFAULT_INSTRUCTIONS.replace(_NEW_INPUT_BULLET, _OLD_INPUT_BULLET)
    (tmp_path / "PM_CODE.md").write_text(old + "\nMy rule.\n", encoding="utf-8")
    ensure_instructions(tmp_path)
    text = (tmp_path / "PM_CODE.md").read_text(encoding="utf-8")
    assert _NEW_INPUT_BULLET in text and "[agent]" not in text and "My rule." in text
    assert "chat" not in DEFAULT_INSTRUCTIONS.lower() and "turn" not in DEFAULT_INSTRUCTIONS.lower()


# -- dropping nodes the plan no longer lists ---------------------------------------------

def test_a_node_left_out_of_the_plan_is_dropped_with_its_children(ws):
    first = "### prompt: storage\nPick storage.\n\n### coding_agent: build\nMake it."
    s = Session(ws, llm_call=FakeLLM(first, "### coding_agent: build\nMake it."))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.apply("app")
    ws.add_node("deep", "{{ ref('storage') }}", folder="app/storage")
    ws.add_node("mine", "My node.\n\n{{ ref('app') }}", folder="app")  # no [app] section: the person's
    ws.connect("storage", "build")
    ws.set_body("app", ws.source("app").split("}}\n", 1)[1].replace("Build.", "Build, no storage."))
    s.run(["app"])
    done = [(c.name, st) for c, st in s.apply("app")[0]]
    assert ("storage", "dropped") in done and ("build", "exists") in done
    names = {n["name"] for n in ws.nodes()}
    assert names == {"app", "build", "mine"}
    assert "ref('storage')" not in ws.source("build")
    dropped = ws.root / ".promptmap" / "dropped" / "app"
    assert (dropped / "storage.chat.prompt").exists() and (dropped / "storage" / "deep.prompt").exists()


def test_an_answer_with_no_nodes_drops_nothing(ws):
    s = Session(ws, llm_call=FakeLLM("### coding_agent: build\nMake it.", "Sorry, I could not plan this."))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.apply("app")
    ws.set_body("app", ws.source("app").split("}}\n", 1)[1].replace("Build.", "Build v2."))
    s.run(["app"])
    assert s.apply("app")[0] == []
    assert "build" in {n["name"] for n in ws.nodes()}


# -- as-built notes go up -------------------------------------------------------------

def test_coding_agents_are_asked_for_as_built_notes(ws):
    s = Session(ws, llm_call=FakeLLM("### coding_agent: build\nMake it."))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.apply("app")
    assert "as-built.md" in ws.source("build")
    assert "[child:<agent>]" in (ws.root / "PM_CODE.md").read_text()


def test_as_built_notes_pass_up_to_every_prompt_above(ws, monkeypatch):
    s = Session(ws, llm_call=FakeLLM("### prompt: storage\nPick.\n\n### coding_agent: build\nMake it.",
                                     "### coding_agent: db\nMake the db."))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.apply("app")
    s.run(["storage"])
    s.apply("storage")
    notes = {"build": "Built cli.py.", "db": "Built db.py with sqlite."}
    monkeypatch.setattr(s, "as_built", lambda name: notes.get(name))
    assert s.pass_up_as_built() == ["storage", "app"]
    app = ws.source("app")
    assert "[child:build]\nBuilt cli.py.\n[/child:build]" in app and "[child:db]\nBuilt db.py" in app
    assert app.index("Build.") < app.index("[child:build]") < app.index(OUTLINE)
    assert "[child:db]" in ws.source("storage") and "[child:build]" not in ws.source("storage")
    assert s.pass_up_as_built() == []  # nothing new
    notes["db"] = "Built db.py with postgres."
    assert s.pass_up_as_built() == ["storage", "app"]
    assert "postgres" in ws.source("app") and "sqlite" not in ws.source("app")
    del notes["build"]
    s.pass_up_as_built()
    assert "[child:build]" not in ws.source("app")


def test_as_built_reads_the_agents_last_change_set(ws):
    import json

    s = Session(ws)
    st = ws._storage()
    run = st.create_run(1)
    st.upsert_model_pending(run, "build", "t", [], "coding_agent")
    out = {"output": "done", "result": None, "changes": {"cli.py": "x", "as-built.md": "  Built cli.py.\n"}}
    st.mark_model_success(run, "build", "p", json.dumps(out))
    assert s.as_built("build") == "Built cli.py."
    assert s.as_built("nothing") is None


# -- steering --------------------------------------------------------------------------

def test_note_adds_the_persons_text_outside_sections(ws):
    s = Session(ws, llm_call=FakeLLM("### coding_agent: build\nMake it."))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.apply("app")
    s.note("build", "Use click, not argparse. {{ not jinja }}")
    src = ws.source("build")
    assert src.index("[/app]") < src.index("Use click") < src.index(OUTLINE)
    assert "{% raw %}" in src


def test_affected_lists_the_node_and_everything_downstream(ws):
    s = Session(ws, llm_call=FakeLLM("### prompt: storage\nPick.\n\n### coding_agent: build\nMake it."))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.apply("app")
    assert s.affected("app")[0] == "app" and set(s.affected("app")) == {"app", "storage", "build"}
    assert s.affected("build") == ["build"]


# -- agent folders ---------------------------------------------------------------------

def test_a_coding_agent_heading_can_name_its_folder():
    plan = parse_plan("### coding_agent: api (api)\nx\n### coding_agent: ui (`./src/ui/`)\ny\n"
                      "### coding_agent: bad (../out)\nz\n### prompt: p (api)\nw\n### coding_agent: all\nv")
    assert [(c.name, c.folder) for c in plan.calls] == [("api", "api"), ("ui", "src/ui"), ("all", "")]
    assert len(plan.dropped) == 2


def test_agents_in_different_folders_run_apart_and_one_folder_runs_in_heading_order(ws):
    reply = ("### coding_agent: core (core-app)\nCore.\n\n### coding_agent: api (api)\nApi.\n\n"
             "### coding_agent: tests (core-app)\nTests.\n\n### coding_agent: docs (src/docs)\nDocs.\n")
    s = Session(ws, llm_call=FakeLLM(reply))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    done = [(c.label, st) for c, st in s.apply("app")[0]]
    get = ws.construct().get_config
    assert get("core").get("project") == "src/core-app" and get("docs").get("project") == "src/docs"
    assert get("tests").get("inherit_coding_folder") == "core"
    assert not get("api").get("inherit_coding_folder") and not get("core").get("inherit_coding_folder")
    assert done.count(("connect core -> tests", "chained")) == 1
    assert [st for _, st in s.apply("app")[0]] == ["exists"] * 4  # stable


def test_a_reordered_folder_rechains_without_a_cycle(ws):
    first = "### coding_agent: a (x)\nA.\n\n### coding_agent: b (x)\nB.\n"
    second = "### coding_agent: b (x)\nB.\n\n### coding_agent: a (x)\nA.\n"
    s = Session(ws, llm_call=FakeLLM(first, second))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.apply("app")
    ws.set_body("app", ws.source("app").split("}}\n", 1)[1].replace("Build.", "Build v2."))
    s.run(["app"])
    done = [(c.label, st) for c, st in s.apply("app")[0]]
    get = ws.construct().get_config
    assert get("a").get("inherit_coding_folder") == "b" and not get("b").get("inherit_coding_folder")
    assert ("connect b -> a", "chained") in done and ("connect a -> b", "unchained") in done


def test_an_explicit_connect_wins_over_heading_order(ws):
    reply = ("### coding_agent: a\nA.\n\n### coding_agent: b (other)\nB.\n\n### coding_agent: c\nC.\n\n"
             "### connect: b -> c\n")
    s = Session(ws, llm_call=FakeLLM(reply))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.apply("app")
    assert ws.construct().get_config("c").get("inherit_coding_folder") == "b"


def test_moving_an_agent_to_another_folder_updates_it(ws):
    s = Session(ws, llm_call=FakeLLM("### coding_agent: a\nA.", "### coding_agent: a (api)\nA."))
    s.create_prompt("app", "Build.")
    s.run(["app"])
    s.apply("app")
    assert ws.construct().get_config("a").get("project") == "src"
    ws.set_body("app", ws.source("app").split("}}\n", 1)[1].replace("Build.", "Build v2."))
    s.run(["app"])
    assert [st for _, st in s.apply("app")[0]] == ["updated"]
    assert ws.construct().get_config("a").get("project") == "src/api"


def test_pm_code_md_from_0_3_3_learns_agent_folders(tmp_path):
    from promptmap_code.session import ensure_instructions
    old = DEFAULT_INSTRUCTIONS.replace("### coding_agent: <name> (<folder>)\n<one self-contained coding task: "
                                       "what to build or change, file paths from its folder>\n",
                                       "### coding_agent: <name>\n<one self-contained coding task: what to build "
                                       "or change, file paths from the code folder>\n")
    assert old != DEFAULT_INSTRUCTIONS
    (tmp_path / "PM_CODE.md").write_text(old, encoding="utf-8")
    ensure_instructions(tmp_path)
    assert "### coding_agent: <name> (<folder>)" in (tmp_path / "PM_CODE.md").read_text(encoding="utf-8")
