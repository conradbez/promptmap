"""Bring runtime state up to date with the files and with T3, without model calls.

- Definitions -> immutable revisions (a revert is a new revision, never a rewind).
- Bound threads -> imported user messages, observed model, foreign activity,
  conversation resets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .definitions import Project
from .fingerprints import digest
from .state import State
from .t3_client import T3Adapter, T3Error, tagged_exec


def revision_content(project: Project, state: State, node_id: str) -> dict:
    content = project.requirements_content(node_id)
    content["accepted_feedback"] = [
        {"id": f["id"], "proposal": f["proposal"]} for f in state.feedback(node_id, "accepted")
    ]
    content["retired"] = project.nodes[node_id].retired
    return content


def _cause(old: dict | None, new: dict) -> str:
    if old is None:
        return "initial"
    causes = []
    if old.get("prompt") != new["prompt"]:
        causes.append("requirement_change")
    if old.get("decisions") != new["decisions"]:
        causes.append("decision_change")
    if old.get("config") != new["config"]:
        causes.append("config_change")
    if old.get("accepted_feedback") != new["accepted_feedback"]:
        causes.append("feedback_accepted")
    if old.get("retired") != new["retired"]:
        causes.append("retired" if new["retired"] else "unretired")
    return "+".join(causes) or "definition_change"


def sync_revisions(project: Project, state: State) -> list[str]:
    """Record a revision for every node whose desired state changed. Returns new revision ids."""
    created = []
    graph_rev = project.graph_revision()
    for node_id in sorted(project.nodes):
        content = revision_content(project, state, node_id)
        h = digest(content)
        latest = state.latest_revision(node_id)
        if latest is not None and latest["content_hash"] == h:
            continue
        old = json.loads(latest["content"]) if latest is not None else None
        created.append(state.add_revision(node_id, content, h, graph_rev, _cause(old, content)))
    return created


@dataclass
class ThreadState:
    node_id: str
    ok: bool = True
    error: str | None = None
    foreign_active: bool = False
    needs_input: bool = False
    reset: bool = False
    imported: list[str] = field(default_factory=list)
    model_changed: bool = False
    link: str | None = None


def owned_runs(state: State) -> set[str]:
    return {r["run_id"] for r in state.executions() if r["run_id"]}


def reconcile_thread(project: Project, state: State, adapter: T3Adapter, node_id: str) -> ThreadState:
    ts = ThreadState(node_id)
    b = state.binding(node_id)
    if b is None:
        return ts
    try:
        snap = adapter.read(b["thread_id"])
    except T3Error as e:
        ts.ok, ts.error = False, str(e)
        return ts
    except KeyError:
        ts.ok, ts.error = False, f"thread {b['thread_id']} not found"
        return ts
    ts.link = snap.link or b["link"]
    if snap.link and snap.link != b["link"]:
        state.db.execute("UPDATE bindings SET link=? WHERE node_id=?", (snap.link, node_id))

    # Rewind/reset: fewer runs than we saw, or imported messages that vanished from a full read.
    seen_ids = {m.id for m in snap.messages}
    known = state.known_message_ids(node_id)
    vanished = snap.messages_complete and bool(known - seen_ids)
    if snap.run_count < b["run_count"] or vanished:
        if not b["reset_detected"]:
            state.db.execute("UPDATE bindings SET reset_detected=1 WHERE node_id=?", (node_id,))
            state.event("reset_detected", f"thread {b['thread_id']} history changed; run `pm-t3 reconcile --accept-reset {node_id}`", node_id)
        ts.reset = True
        return ts
    if b["reset_detected"]:
        ts.reset = True
        return ts

    ours = owned_runs(state)
    for m in snap.messages:
        if m.role != "user" or m.id in known:
            continue
        if tagged_exec(m.text):  # sent by a coordinator, ours or recovered
            continue
        state.import_message(node_id, b["thread_id"], m.id, m.run_id, m.text)
        state.event("user_message", f"{m.id}: {m.text[:80]}", node_id)
        ts.imported.append(m.id)
    state.db.execute("UPDATE bindings SET run_count=? WHERE node_id=?", (snap.run_count, node_id))

    if snap.busy and snap.active_run_id not in ours:
        ts.foreign_active = True
    if snap.pending_requests:
        ts.needs_input = True

    observed = {"provider": snap.provider, "model": snap.model, "options": snap.options or {}}
    cfg = state.node_config(node_id)
    if cfg is None:
        state.set_node_config(node_id, snap.provider, snap.model, snap.options or {}, "bound")
    else:
        current = {"provider": cfg["provider"], "model": cfg["model"], "options": json.loads(cfg["options"])}
        if current != observed and snap.model:
            state.set_node_config(node_id, snap.provider, snap.model, snap.options or {}, "t3-observed")
            state.event("model_changed", f"{current['provider']}/{current['model']} -> {snap.provider}/{snap.model}", node_id)
            ts.model_changed = True
    return ts


def reconcile_all(project: Project, state: State, adapter: T3Adapter) -> dict[str, ThreadState]:
    return {n: reconcile_thread(project, state, adapter, n) for n in project.nodes if state.binding(n)}
