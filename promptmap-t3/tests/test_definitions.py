"""Stage 2 exit evidence: validation, revisions, identity, hashing, path safety."""

from __future__ import annotations

import os

import pytest
import yaml

from promptmap_t3.definitions import DefinitionError, load_project
from promptmap_t3.fingerprints import digest
from promptmap_t3.reconcile import sync_revisions
from promptmap_t3.results import ArtifactError, safe_relpath
from promptmap_t3.state import LockedError, State

from conftest import edit


def manifest(project):
    return yaml.safe_load((project / "promptmap-t3.yml").read_text())


def save(project, data):
    (project / "promptmap-t3.yml").write_text(yaml.safe_dump(data, sort_keys=False))


def test_demo_map_is_valid(project):
    p = load_project(project)
    assert p.order.index("strategy") < p.order.index("app_spec") < p.order.index("app_build") < p.order.index("integration_review")


def test_cycle_rejected(project):
    m = manifest(project)
    m["nodes"][0]["inputs"] = ["integration_review.findings"]
    save(project, m)
    with pytest.raises(DefinitionError, match="cycle"):
        load_project(project)


def test_duplicate_and_missing_rejected(project):
    m = manifest(project)
    m["nodes"].append(dict(m["nodes"][0]))
    m["nodes"][1]["inputs"] = ["nope.brief", "strategy.missing_key"]
    save(project, m)
    with pytest.raises(DefinitionError) as e:
        load_project(project)
    text = str(e.value)
    assert "duplicate node id 'strategy'" in text and "missing node" in text and "no output 'missing_key'" in text


def test_reference_to_retired_node_is_an_error(project):
    m = manifest(project)
    next(n for n in m["nodes"] if n["id"] == "crm")["retired"] = True
    save(project, m)
    with pytest.raises(DefinitionError, match="retired node crm"):
        load_project(project)


def test_bad_check_rejected(project):
    m = manifest(project)
    m["nodes"][0]["checks"] = [{"name": "x", "run": "true", "predicate": {"output": "brief", "contains": "a"}}]
    save(project, m)
    with pytest.raises(DefinitionError, match="exactly one of run/predicate"):
        load_project(project)


def test_edits_create_revisions_rename_keeps_identity_revert_appends(project):
    state = State(project / ".promptmap" / "t3")
    sync_revisions(load_project(project), state)
    assert [r["id"] for r in state.revisions("crm")] == ["crm@1"]

    m = manifest(project)
    next(n for n in m["nodes"] if n["id"] == "crm")["label"] = "Customer pipeline design"
    save(project, m)
    assert sync_revisions(load_project(project), state) == []  # a rename is not a new requirement

    edit(project, "map/crm.md", "Design the CRM", "Design the sales CRM")
    assert sync_revisions(load_project(project), state) == ["crm@2"]
    edit(project, "map/crm.md", "Design the sales CRM", "Design the CRM")  # git revert
    assert sync_revisions(load_project(project), state) == ["crm@3"]
    revs = state.revisions("crm")
    assert revs[0]["content_hash"] == revs[2]["content_hash"] != revs[1]["content_hash"]
    assert [r["cause"] for r in revs] == ["initial", "requirement_change", "requirement_change"]
    state.close()


def test_canonical_hash_ignores_key_order():
    assert digest({"a": 1, "b": [1, 2]}) == digest({"b": [1, 2], "a": 1})
    assert digest({"a": 1}) != digest({"a": 2})


def test_second_coordinator_is_refused(project):
    a, b = State(project / ".promptmap" / "t3"), State(project / ".promptmap" / "t3")
    a.acquire_lock()
    with pytest.raises(LockedError):
        b.acquire_lock()
    a.release_lock()
    b.acquire_lock()
    a.close(), b.close()


def test_artifact_paths_cannot_escape(tmp_path):
    ws = tmp_path / "ws"
    (ws / "app").mkdir(parents=True)
    (ws / "app" / "ok.py").write_text("x")
    (tmp_path / "secret").write_text("s")
    os.symlink(tmp_path / "secret", ws / "app" / "link.py")
    assert safe_relpath("app/ok.py", ws).name == "ok.py"
    for bad in ["/etc/passwd", "app/../../secret", "app/link.py", "app/missing.py", "app"]:
        with pytest.raises(ArtifactError):
            safe_relpath(bad, ws)
