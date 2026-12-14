"""The CLI is a thin layer: check it wires through to the coordinator."""

from __future__ import annotations

import json

from click.testing import CliRunner

from promptmap_t3 import cli
from promptmap_t3.fake import FakeT3

from conftest import RESPONDERS, edit


def run(project, *args):
    return CliRunner().invoke(cli.main, ["-C", str(project), *args], catch_exceptions=False)


def test_cli_flow(project, monkeypatch):
    fake = FakeT3(dict(RESPONDERS))
    monkeypatch.setattr(cli, "ADAPTER_FACTORY", lambda root, binary: fake)

    assert "OK: 6 active nodes" in run(project, "validate").output
    out = run(project, "preview").output
    assert "strategy" in out and "initial" in out
    r = run(project, "build")
    assert r.exit_code == 0, r.output
    assert "6 agent call(s)" in r.output
    assert "0 agent call(s)" in run(project, "build").output

    r = run(project, "pin", "app_spec", "Onboarding must work without a sales call.",
            "--conflicts-with", "sales[- ]led", "--forbid", "spec=(?i)sales[- ]led")
    assert "Pinned app_spec-d1" in r.output
    assert (project / "decisions" / "app_spec.yml").read_text().count("without a sales call") == 1

    edit(project, "map/strategy.md", "Target customer: individual buyers", "Target customer: individual buyers, sales-led onboarding")
    r = run(project, "build")
    assert r.exit_code == 1 and json.loads(run(project, "--json", "status").output)
    rows = {x["id"]: x for x in json.loads(run(project, "--json", "status").output)}
    assert rows["app_spec"]["state"] == "blocked"
    assert rows["app_spec"]["conflicts"][0]["decision_id"] == "app_spec-d1"

    r = run(project, "supersede", "app_spec-d1", "Sales-led onboarding is fine.")
    assert "superseded by app_spec-d2" in r.output
    assert run(project, "build").exit_code == 0
    assert run(project, "open", "crm").output.startswith("https://t3.example/threads/")


def test_init_copies_example(tmp_path):
    r = CliRunner().invoke(cli.main, ["init", str(tmp_path / "x")])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "x" / "promptmap-t3.yml").is_file()
    assert not (tmp_path / "x" / ".promptmap").exists()
