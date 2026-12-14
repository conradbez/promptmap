"""The one scheduler: preview, sequential dispatch, validation, publication, recovery.

Every user-facing action (CLI or map view) goes through :class:`Coordinator`.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .definitions import Check, Decision, DefinitionError, InputRef, Node, Project, load_project, write_decisions
from .fingerprints import digest, diff, matches, scoped, snapshot
from .reconcile import ThreadState, reconcile_all, reconcile_thread, sync_revisions
from .results import (
    ENVELOPE_VERSION,
    ArtifactError,
    envelope_schema,
    outputs_digest,
    run_checks,
    snapshot_artifacts,
    validate_envelope,
)
from .state import NONTERMINAL, State
from .t3_client import Crash, RunOutcome, Submission, T3Adapter, T3Error, tag, tagged_exec

MAX_ATTEMPTS_PER_FINGERPRINT = 3

# Fingerprint components and the rebuild reason each one names.
REASONS = {
    "requirements": "requirement_change",
    "inputs": "upstream_change",
    "messages": "user_interaction",
    "model": "model_change",
    "workspace": "workspace_change",
    "contract": "contract_change",
}


@dataclass
class Evaluation:
    node_id: str
    components: dict
    fingerprint: str
    provenance: dict
    state: str  # current | stale | running | needs_input | blocked | failed | retired | uncertain | unbuilt
    reasons: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "node": self.node_id, "state": self.state, "reasons": self.reasons,
            "blockers": self.blockers, "conflicts": self.conflicts, "fingerprint": self.fingerprint[:12],
        }


@dataclass
class PlanRow:
    node_id: str
    state: str
    direct: list[str]
    affected_by: list[str]
    blockers: list[str]
    conflicts: list[dict]

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class BuildReport:
    outcomes: dict[str, str] = field(default_factory=dict)  # node -> published|reused|blocked|failed|...
    details: dict[str, str] = field(default_factory=dict)
    calls: int = 0
    stopped: bool = False

    def as_dict(self) -> dict:
        return {"outcomes": self.outcomes, "details": self.details, "calls": self.calls, "stopped": self.stopped}


class Coordinator:
    def __init__(self, root: Path | str, adapter: T3Adapter, *, log: Callable[[str], None] | None = None,
                 run_timeout: float = 1800.0, foreign_wait: float = 120.0, poll_interval: float = 3.0):
        self.root = Path(root).resolve()
        self.adapter = adapter
        self.log = log or (lambda s: None)
        self.run_timeout = run_timeout
        self.foreign_wait = foreign_wait
        self.poll_interval = poll_interval
        self.project = load_project(self.root)
        self.state = State(self.project.state_dir)

    # -- loading ------------------------------------------------------------------

    def reload(self) -> Project:
        self.project = load_project(self.root)
        return self.project

    def close(self) -> None:
        self.state.close()

    @property
    def stop_file(self) -> Path:
        return self.project.state_dir / "stop-requested"

    def request_stop(self) -> None:
        self.stop_file.write_text(str(time.time()))

    # -- evaluation -------------------------------------------------------------------

    def effective_model(self, node: Node) -> dict:
        cfg = self.state.node_config(node.id)
        if cfg is not None:
            return {"provider": cfg["provider"], "model": cfg["model"], "options": json.loads(cfg["options"])}
        return node.model.as_dict()

    def consumed(self, ref: InputRef) -> tuple[str | None, object, str | None]:
        """(content digest, content, publication execution id) of one input, or (None, None, None)."""
        pub = self.state.current_publication(ref.node)
        if pub is None:
            return None, None, None
        outputs, arts = json.loads(pub["outputs"]), json.loads(pub["artifacts"])
        if ref.key:
            val = outputs.get(ref.key)
            return digest(val), val, pub["execution_id"]
        if ref.artifact:
            sha = arts.get(ref.artifact)
            if sha is None:
                return None, None, pub["execution_id"]
            path = self.project.state_dir / "artifacts" / pub["execution_id"] / ref.artifact
            return sha, path.read_text(errors="replace"), pub["execution_id"]
        return pub["digest"], {"outputs": outputs, "artifacts": sorted(arts)}, pub["execution_id"]

    def components(self, node_id: str, *, workspace_snap: dict | None = None) -> tuple[dict, dict]:
        node = self.project.nodes[node_id]
        rev = self.state.latest_revision(node_id)
        inputs, prov_inputs = {}, {}
        for ref in node.inputs:
            d, _, ex = self.consumed(ref)
            inputs[str(ref)] = d
            prov_inputs[str(ref)] = ex
        msgs = [[m["id"], digest(m["text"])] for m in self.state.unacknowledged(node_id)]
        ws = None
        if node.workspace_inputs:
            snap = workspace_snap if workspace_snap is not None else snapshot(self.project.workspace)
            ws = digest(scoped(snap, node.workspace_inputs))
        comps = {
            "requirements": rev["content_hash"] if rev else None,
            "inputs": inputs,
            "messages": msgs,
            "model": self.effective_model(node),
            "workspace": ws,
            "contract": ENVELOPE_VERSION,
        }
        prov = {"revision_id": rev["id"] if rev else None, "input_executions": prov_inputs,
                "graph_revision": self.project.graph_revision()}
        return comps, prov

    def detect_conflicts(self, node_id: str) -> list[dict]:
        """Controller-enforced explicit conflicts: a pinned decision's patterns found in a requirement source."""
        node = self.project.nodes[node_id]
        sources: list[tuple[str, str]] = [(f"requirements of {node_id} ({node.prompt})", self.project.prompt_text(node_id))]
        for ref in node.inputs:
            _, content, _ = self.consumed(ref)
            if content is not None:
                sources.append((f"input {ref}", content if isinstance(content, str) else json.dumps(content)))
        for f in self.state.feedback(node_id, "accepted"):
            sources.append((f"accepted feedback {f['id']}", f["proposal"]))
        out = []
        for d in self.project.node_decisions(node_id):
            for pat in d.conflicts_with:
                for name, text in sources:
                    m = re.search(pat, text, re.IGNORECASE)
                    if m:
                        out.append({"decision_id": d.id, "decision": d.text, "requirement_source": name,
                                    "excerpt": text[max(0, m.start() - 60): m.end() + 60].strip()})
        return out

    def evaluate(self, node_id: str, *, workspace_snap: dict | None = None,
                 producer_states: dict[str, str] | None = None) -> Evaluation:
        node = self.project.nodes[node_id]
        if node.retired:
            return Evaluation(node_id, {}, "", {}, "retired")
        comps, prov = self.components(node_id, workspace_snap=workspace_snap)
        fp = digest(comps)
        ev = Evaluation(node_id, comps, fp, prov, "stale")
        pub = self.state.current_publication(node_id)
        latest = self.state.latest_execution(node_id)
        b = self.state.binding(node_id)

        if pub is None:
            ev.reasons.append("initial")
        elif pub["fingerprint"] != fp:
            old = json.loads(pub["manifest"])["components"]
            ev.reasons = [REASONS[k] for k in REASONS if digest(old.get(k)) != digest(comps.get(k))]
            if "requirement_change" in ev.reasons:
                ev.reasons[ev.reasons.index("requirement_change")] = self._requirement_cause(node_id, pub)

        waiting, bad = [], []
        for p in node.producers:
            ps = (producer_states or {}).get(p)
            if ps in ("stale", "unbuilt", "pending", "running"):
                waiting.append(f"waiting for {p} ({ps})")
            elif ps is not None and ps != "current":
                bad.append(f"producer {p} is {ps}")
            elif any(comps["inputs"][str(r)] is None for r in node.inputs if r.node == p):
                bad.append(f"{p} has no published output")
        ev.blockers = bad + waiting
        if b is not None and b["reset_detected"]:
            ev.blockers.append("conversation history changed; run `pm-t3 reconcile --accept-reset`")
        ev.conflicts = self.detect_conflicts(node_id) if not waiting else []

        if latest is not None and latest["state"] in NONTERMINAL:
            ev.state = "uncertain" if latest["uncertain"] else ("needs_input" if latest["state"] == "waiting_input" else "running")
        elif ev.conflicts or bad or (b is not None and b["reset_detected"]):
            ev.state = "blocked"
        elif waiting:
            ev.state = "pending"
        elif pub is not None and pub["fingerprint"] == fp:
            ev.state = "current"
        elif latest is not None and latest["state"] == "failed" and fp in (
                latest["fingerprint"], json.loads(latest["result"] or "{}").get("_fingerprint_after")):
            ev.state = "blocked" if (json.loads(latest["result"] or "{}").get("_blocked")) else "failed"
            ev.blockers.append(f"last attempt {latest['id']}: {latest['error']}")
        elif pub is None and latest is None:
            ev.state = "unbuilt"
        return ev

    def _requirement_cause(self, node_id: str, pub) -> str:
        """Name what changed since the published revision: requirement, decision or feedback."""
        published_rev = json.loads(pub["manifest"])["provenance"]["revision_id"]
        causes: list[str] = []
        after = False
        for r in self.state.revisions(node_id):
            if after:
                causes += r["cause"].split("+")
            if r["id"] == published_rev:
                after = True
        for c in ("feedback_accepted", "decision_change", "requirement_change", "config_change"):
            if c in causes:
                return c
        return "requirement_change"

    def evaluate_all(self) -> dict[str, Evaluation]:
        snap = snapshot(self.project.workspace)
        out: dict[str, Evaluation] = {}
        states: dict[str, str] = {}
        for n in self.project.order:
            ev = self.evaluate(n, workspace_snap=snap, producer_states=states)
            out[n] = ev
            states[n] = ev.state
        for n, x in self.project.nodes.items():
            if x.retired:
                out[n] = Evaluation(n, {}, "", {}, "retired")
        return out

    # -- refresh / preview / status ------------------------------------------------------

    def refresh(self, *, offline: bool = False) -> dict[str, ThreadState]:
        """Reconcile files and (unless offline) bound threads. No model calls."""
        self.reload()
        sync_revisions(self.project, self.state)
        if offline:
            return {}
        return reconcile_all(self.project, self.state, self.adapter)

    def preview(self, *, offline: bool = False) -> list[PlanRow]:
        threads = self.refresh(offline=offline)
        evs = self.evaluate_all()
        direct = {n for n, e in evs.items() if e.state in ("stale", "unbuilt", "failed", "blocked") and (e.reasons or e.conflicts)}
        rows = []
        for n in self.project.order + [n for n in self.project.nodes if self.project.nodes[n].retired]:
            e = evs[n]
            affected = [p for p in self.project.nodes[n].producers
                        if p in direct or p in {r.node_id for r in rows if r.affected_by or r.direct}]
            blockers = list(e.blockers)
            t = threads.get(n)
            if t is not None and not t.ok:
                blockers.append(f"freshness unknown: {t.error}")
            if t is not None and t.foreign_active:
                blockers.append("a user turn is running in this thread")
            rows.append(PlanRow(n, e.state, e.reasons if e.state != "current" else [], affected, blockers, e.conflicts))
        return rows

    def status(self, *, offline: bool = False) -> list[dict]:
        threads = self.refresh(offline=offline)
        evs = self.evaluate_all()
        out = []
        for n, node in self.project.nodes.items():
            e = evs[n]
            b = self.state.binding(n)
            pub = self.state.current_publication(n)
            latest = self.state.latest_execution(n)
            t = threads.get(n)
            out.append({
                "id": n, "label": node.label, "retired": node.retired,
                "state": e.state, "reasons": e.reasons, "blockers": e.blockers, "conflicts": e.conflicts,
                "inputs": [str(i) for i in node.inputs], "consumers": self.project.consumers(n) if not node.retired else [],
                "revision": (self.state.latest_revision(n) or {"id": None})["id"],
                "thread": b["thread_id"] if b else None, "link": (t.link if t and t.link else (b["link"] if b else None)),
                "freshness": "unknown" if (t is not None and not t.ok) else "known",
                "freshness_error": t.error if t is not None and not t.ok else None,
                "model": self.effective_model(node),
                "manifest_model": node.model.as_dict(),
                "decisions": [d.to_yaml() for d in self.project.node_decisions(n, active_only=False)],
                "requirements": self.project.prompt_text(n),
                "messages": [{"id": m["id"], "text": m["text"], "acknowledged_by": m["acknowledged_by"],
                              "pinned_as": m["pinned_as"]} for m in self.state.messages(n)],
                "feedback": [dict(f) for f in self.state.feedback(n)],
                "published": None if pub is None else {
                    "execution": pub["execution_id"], "digest": pub["digest"][:12],
                    "outputs": json.loads(pub["outputs"]), "artifacts": json.loads(pub["artifacts"]),
                    "inputs": json.loads(pub["manifest"])["provenance"]["input_executions"],
                    "checks": json.loads(pub["manifest"]).get("checks", []),
                    "revision": json.loads(pub["manifest"])["provenance"]["revision_id"],
                },
                "latest_execution": None if latest is None else {
                    "id": latest["id"], "state": latest["state"], "cause": latest["cause"],
                    "error": latest["error"], "uncertain": bool(latest["uncertain"]),
                    "decisions_proposed": json.loads(latest["result"] or "{}").get("decisions_proposed", []),
                },
                "executions": [{"id": x["id"], "state": x["state"], "cause": x["cause"], "error": x["error"]}
                               for x in self.state.executions(n)[-8:]],
            })
        return out

    # -- message assembly ----------------------------------------------------------------

    def cause_for(self, ev: Evaluation, retry: bool) -> str:
        if retry:
            return "retry"
        if self.state.binding(ev.node_id) is None or "initial" in ev.reasons:
            return "initial"
        for reason, cause in (("user_interaction", "user_interaction"), ("feedback_accepted", "feedback_accepted"),
                              ("requirement_change", "requirement_changed"), ("decision_change", "requirement_changed"),
                              ("config_change", "requirement_changed"), ("upstream_change", "parent_changed"),
                              ("model_change", "model_changed"), ("workspace_change", "workspace_changed")):
            if reason in ev.reasons:
                return cause
        return "retry"

    def assemble(self, node: Node, exec_id: str, ev: Evaluation, cause: str) -> str:
        p = self.project
        rev = ev.provenance["revision_id"]
        lines = [
            tag(exec_id, node=node.id, rev=rev or "-", cause=cause),
            f"# Promptmap node: {node.label} (`{node.id}`)",
            "",
            "You are one node in a Promptmap dependency map. This thread is this node's persistent conversation;",
            "earlier turns are history. This message carries the node's current state: treat it as authoritative.",
            "",
            "## Why this turn",
            f"- cause: {cause}",
            f"- revision: {rev}",
            f"- changed: {', '.join(ev.reasons) or 'none'}",
            "",
            "## Requirements",
            p.prompt_text(node.id).strip(),
        ]
        fb = self.state.feedback(node.id, "accepted")
        if fb:
            lines += ["", "## Accepted feedback (part of the requirements)"]
            lines += [f"- {f['id']} from {f['source_node']}: {f['proposal']}" for f in fb]
        ds = p.node_decisions(node.id)
        lines += ["", "## Pinned decisions (must be preserved)"]
        if ds:
            for d in ds:
                lines.append(f"- {d.id}: \"{d.text}\"" + (f" (source: {d.source})" if d.source else ""))
        else:
            lines.append("- none")
        lines += ["", "## Inputs (published, immutable)"]
        if not node.inputs:
            lines.append("- none")
        for ref in node.inputs:
            d, content, ex = self.consumed(ref)
            body = content if isinstance(content, str) else json.dumps(content, indent=2, ensure_ascii=False)
            lines += [f"### {ref} (digest {str(d)[:12]}, from execution {ex})", "````", body, "````"]
        msgs = self.state.unacknowledged(node.id)
        if msgs:
            lines += ["", "## Conversation since the last build (from the user, not yet pinned)"]
            lines += [f"- [{m['id']}] {m['text']}" for m in msgs]
        lines += ["", "## Workspace", f"Development workspace: `{p.workspace}`."]
        if node.writes:
            lines.append(f"You may change only files matching: {', '.join(node.writes)} (relative to the workspace).")
        else:
            lines.append("Do not modify any files. Return your work in `outputs`.")
        if node.artifacts:
            lines.append(f"List files you publish in `artifacts` (workspace-relative, matching {', '.join(node.artifacts)}).")
        checks = [c.name for c in node.checks] + [c.name for d in ds for c in d.checks]
        if checks:
            lines.append(f"After you finish, the controller runs these acceptance checks: {', '.join(checks)}.")
        lines += [
            "",
            "## Result",
            "Return the structured result (envelope_version 1):",
            f"- outputs: a string for each of: {', '.join(node.outputs)}",
            "- status: \"ready\", or \"blocked\" if you cannot satisfy the requirements.",
            "- conflicts: if any requirement or input contradicts a pinned decision, do not resolve it yourself:",
            "  return status \"blocked\" and one conflict naming the requirement source and the decision id.",
            f"- feedback: constraints a producer should know about (to: one of {node.producers or ['none']}); never edit them yourself.",
            "- decisions_proposed: decisions you suggest the user pin. They do not take effect unless the user pins them.",
            "- evidence: what you checked. Claims are inspected; they do not replace the acceptance checks.",
        ]
        return "\n".join(lines)

    # -- build -----------------------------------------------------------------------

    def build(self, *, only: set[str] | None = None, retry: set[str] | None = None) -> BuildReport:
        self.state.acquire_lock()
        try:
            return self._build(only=only, retry=retry or set())
        finally:
            self.state.release_lock()

    def _build(self, *, only: set[str] | None, retry: set[str]) -> BuildReport:
        report = BuildReport()
        if self.stop_file.exists():
            self.stop_file.unlink()
        self.reload()
        sync_revisions(self.project, self.state)
        self.recover()
        threads = reconcile_all(self.project, self.state, self.adapter)
        unknown = {n: t.error for n, t in threads.items() if not t.ok}
        if unknown:
            for n in self.project.order:
                report.outcomes[n] = "blocked"
                report.details[n] = "freshness unknown: " + "; ".join(f"{k}: {v}" for k, v in unknown.items())
            return report

        order = list(self.project.order)  # fixed graph snapshot for this round
        states: dict[str, str] = {}
        for n in order:
            if self.stop_file.exists():
                report.stopped = True
                report.outcomes[n], states[n] = "not_run", "stale"
                report.details[n] = "build stopped"
                continue
            if only is not None and n not in only:
                ev = self.evaluate(n, producer_states=states)
                states[n] = ev.state
                continue
            outcome, detail = self._build_node(n, states, retry=n in retry, report=report)
            report.outcomes[n], report.details[n] = outcome, detail
            ev = self.evaluate(n, producer_states=states)
            states[n] = ev.state
            self.log(f"{n}: {outcome}" + (f" ({detail})" if detail else ""))
        return report

    def _build_node(self, n: str, states: dict[str, str], *, retry: bool, report: BuildReport) -> tuple[str, str]:
        ev = self.evaluate(n, producer_states=states)
        if ev.state == "current":
            return "reused", ""
        if ev.state in ("running", "needs_input", "uncertain"):
            return "blocked", f"previous execution is {ev.state}; resolve it first"
        if ev.conflicts:
            c = ev.conflicts[0]
            detail = f"conflict: decision {c['decision_id']} (\"{c['decision']}\") vs {c['requirement_source']}"
            self.state.event("conflict", detail, n)
            return "blocked", detail
        producer_blockers = [b for b in ev.blockers if not b.startswith("last attempt")]
        if ev.state == "pending" or producer_blockers:
            return "blocked", "; ".join(producer_blockers) or "producers are not current"
        if ev.state in ("failed", "blocked") and not retry:
            return ev.state, f"{'; '.join(ev.blockers)} (run `pm-t3 retry {n}`)"
        attempts = [x for x in self.state.executions(n) if ev.fingerprint in (
            x["fingerprint"], json.loads(x["result"] or "{}").get("_fingerprint_after"))]
        if len(attempts) >= MAX_ATTEMPTS_PER_FINGERPRINT:
            return "failed", f"{len(attempts)} attempts with these inputs; change something before retrying"

        # Dispatch pauses while the user drives any bound thread directly.
        threads = self._wait_for_foreign_turns()
        if any(t.foreign_active for t in threads.values()):
            return "blocked", "a user turn is still running in " + ", ".join(k for k, t in threads.items() if t.foreign_active)
        if threads.get(n) and threads[n].reset:
            return "blocked", "conversation history changed"
        ev = self.evaluate(n, producer_states=states)  # user turns may have changed inputs
        if ev.state == "current":
            return "reused", ""
        report.calls += 1
        return self._execute(n, ev, retry=retry)

    def _wait_for_foreign_turns(self) -> dict[str, ThreadState]:
        deadline = time.time() + self.foreign_wait
        while True:
            threads = reconcile_all(self.project, self.state, self.adapter)
            if not any(t.foreign_active for t in threads.values()) or time.time() >= deadline:
                return threads
            time.sleep(self.poll_interval)

    def _execute(self, n: str, ev: Evaluation, *, retry: bool) -> tuple[str, str]:
        node = self.project.nodes[n]
        cause = self.cause_for(ev, retry)
        ws_before = snapshot(self.project.workspace)
        binding = self.state.binding(n)
        prev = self.state.latest_execution(n)
        manifest = {"components": ev.components, "provenance": ev.provenance}
        exec_id = self.state.create_execution(
            node_id=n, revision_id=ev.provenance["revision_id"], cause=cause, fingerprint=ev.fingerprint,
            manifest=manifest, message="", workspace_before=ws_before,
            thread_id=binding["thread_id"] if binding else None,
            retry_of=prev["id"] if retry and prev else None,
        )
        message = self.assemble(node, exec_id, ev, cause)
        self.state.update_execution(exec_id, message=message)
        sub = Submission(
            project=self.project.t3_project, thread_id=binding["thread_id"] if binding else None,
            message=message, title=self.thread_title(node), schema=envelope_schema(node, node.producers),
            model=self.effective_model(node) if binding is None else {}, timeout=self.run_timeout,
        )

        def on_thread(tid: str, link: str | None) -> None:
            self.state.bind(n, self.project.t3_project, tid, link)
            self.state.update_execution(exec_id, thread_id=tid)

        def on_run(rid: str) -> None:
            self.state.update_execution(exec_id, run_id=rid, state="running")

        # "submitted" = this attempt may have reached T3. Recovery never resends a submitted execution.
        self.state.update_execution(exec_id, state="submitted")
        try:
            outcome = self.adapter.run(sub, on_thread, on_run)
        except T3Error as e:
            self.state.update_execution(exec_id, uncertain=1, error=f"delivery uncertain: {e}")
            return "uncertain", f"delivery uncertain: {e} (run `pm-t3 recover`)"
        return self._complete(exec_id, outcome)

    def thread_title(self, node: Node) -> str:
        return f"pm-t3 · {node.label} [{node.id}]"

    def _fail(self, exec_id: str, error: str, *, blocked: bool = False, result: dict | None = None) -> tuple[str, str]:
        res = dict(result or {})
        if blocked:
            res["_blocked"] = True
        ex = self.state.execution(exec_id)
        if ex is not None and ex["node_id"] in self.project.nodes:
            after, _ = self.components(ex["node_id"])
            res["_fingerprint_after"] = digest(after)
        self.state.update_execution(exec_id, state="failed", error=error, result=res or None)
        return ("blocked" if blocked else "failed"), error

    def _complete(self, exec_id: str, outcome: RunOutcome) -> tuple[str, str]:
        ex = self.state.execution(exec_id)
        n = ex["node_id"]
        node = self.project.nodes[n]
        if outcome.run_id and outcome.run_id != ex["run_id"]:
            self.state.update_execution(exec_id, run_id=outcome.run_id)
        if outcome.status == "needs_input":
            self.state.update_execution(exec_id, state="waiting_input")
            return "needs_input", "the agent is waiting for an answer in T3"
        if outcome.status == "unknown":
            self.state.update_execution(exec_id, uncertain=1, error=outcome.error)
            return "uncertain", outcome.error or "run outcome unknown"
        if outcome.status != "completed" or outcome.output is None:
            return self._fail(exec_id, f"run {outcome.status}: {outcome.error or 'no structured output'}")
        env = outcome.output
        # Persist the candidate before judging it: a crash from here on never loses the output.
        self.state.update_execution(exec_id, state="validating", result=env)

        v = validate_envelope(env, node, node.producers)
        if not v.ok:
            return self._fail(exec_id, "invalid result: " + "; ".join(v.problems), result=env)

        ws_before = json.loads(ex["workspace_before"])
        ws_after = snapshot(self.project.workspace)
        changed = diff(ws_before, ws_after)
        unexpected = [c for c in changed if not matches(c, node.writes)]
        if unexpected:
            return self._fail(exec_id, f"unexpected workspace changes outside {node.writes or 'nothing'}: {unexpected[:10]}", result=env)

        for f in env.get("feedback", []):
            self.state.add_feedback(exec_id, n, f["to"], f["proposal"], f["evidence"])

        if v.blocked:
            what = "; ".join(f"{c.get('decision_id')} vs {c.get('requirement_source')}: {c.get('explanation')}" for c in v.conflicts) or "agent reported blocked"
            return self._fail(exec_id, f"blocked: {what}", blocked=True, result=env)

        art_dir = self.project.state_dir / "artifacts" / exec_id
        try:
            arts = snapshot_artifacts(env.get("artifacts", []), node, self.project.workspace, art_dir)
        except ArtifactError as e:
            return self._fail(exec_id, f"artifact rejected: {e}", result=env)

        checks: list[tuple[str, Check]] = [("node", c) for c in node.checks]
        checks += [(d.id, c) for d in self.project.node_decisions(n) for c in d.checks]
        inputs_payload = {}
        for ref in node.inputs:
            _, content, _ = self.consumed(ref)
            inputs_payload[str(ref)] = content
        results = run_checks(checks, outputs=env["outputs"], inputs=inputs_payload, artifact_dir=art_dir,
                             workspace=self.project.workspace, project_root=self.root)
        res = dict(env, _checks=[r.as_dict() for r in results])
        failed = [r for r in results if not r.ok]
        if failed:
            return self._fail(exec_id, "checks failed: " + "; ".join(f"{r.name} [{r.source}]: {r.detail.splitlines()[0] if r.detail else ''}" for r in failed), result=res)

        return self._publish(exec_id, env, arts, results, ws_after)

    def _publish(self, exec_id: str, env: dict, arts: dict, results, ws_after: dict) -> tuple[str, str]:
        ex = self.state.execution(exec_id)
        n = ex["node_id"]
        # Reconcile at the publication boundary.
        self.reload()
        sync_revisions(self.project, self.state)
        threads = reconcile_all(self.project, self.state, self.adapter)
        if any(not t.ok for t in threads.values()):
            self.state.update_execution(exec_id, state="superseded", error="freshness unknown at publication")
            return "superseded", "freshness unknown at publication; result kept for review"
        foreign = [k for k, t in threads.items() if t.foreign_active]
        manifest = json.loads(ex["manifest"])
        expected = manifest["components"]
        now, _ = self.components(n, workspace_snap=ws_after)
        changed = [REASONS[k] for k in ("requirements", "inputs", "messages", "model") if digest(expected.get(k)) != digest(now.get(k))]
        if foreign or changed:
            why = ", ".join(changed + ([f"user turn running in {', '.join(foreign)}"] if foreign else []))
            self.state.update_execution(exec_id, state="superseded", error=f"changed during execution: {why}")
            return "superseded", f"changed during execution: {why}; result kept, not published"

        with self.state.tx():
            for mid, _h in expected["messages"]:
                self.state.db.execute("UPDATE messages SET acknowledged_by=? WHERE id=? AND acknowledged_by IS NULL",
                                      (exec_id, mid))
            post, prov = self.components(n, workspace_snap=ws_after)
            manifest_pub = {"components": post, "provenance": manifest["provenance"],
                            "checks": [r.as_dict() for r in results]}
            self.state.db.execute("UPDATE publications SET current=0 WHERE node_id=? AND current=1", (n,))
            self.state.db.execute(
                "INSERT INTO publications VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (f"pub-{exec_id}", n, exec_id, outputs_digest(env["outputs"], arts), json.dumps(env["outputs"]),
                 json.dumps(arts), digest(post), json.dumps(manifest_pub), time.time()),
            )
            self.state.db.execute(
                "UPDATE executions SET state='published', result=?, updated_at=? WHERE id=?",
                (json.dumps(dict(env, _checks=[r.as_dict() for r in results])), time.time(), exec_id),
            )
            self.state.event("published", exec_id, n)
        return "published", ""

    # -- recovery ---------------------------------------------------------------------

    def recover(self) -> list[tuple[str, str]]:
        """Reconcile every nonterminal execution with T3. Never sends new work."""
        out = []
        for ex in self.state.nonterminal():
            out.append((ex["id"], self._recover_one(ex)))
        return out

    def _recover_one(self, ex) -> str:
        eid, n = ex["id"], ex["node_id"]
        node = self.project.nodes.get(n)
        if ex["state"] == "prepared":
            self.state.update_execution(eid, state="cancelled", error="never sent (coordinator stopped before delivery)")
            return "cancelled"
        if ex["state"] == "validating" and ex["result"]:
            stored = {k: v for k, v in json.loads(ex["result"]).items() if not k.startswith("_")}
            return self._complete(eid, RunOutcome("completed", ex["run_id"], stored))[0]
        try:
            thread_id = ex["thread_id"]
            if thread_id is None and node is not None:
                for tid in self.adapter.find_threads(self.project.t3_project, self.thread_title(node)):
                    snap = self.adapter.read(tid)
                    if any(tagged_exec(m.text) == eid for m in snap.messages if m.role == "user"):
                        thread_id = tid
                        self.state.bind(n, self.project.t3_project, tid, snap.link)
                        self.state.update_execution(eid, thread_id=tid)
                        break
            run_id = ex["run_id"]
            if thread_id is not None and run_id is None:
                snap = self.adapter.read(thread_id)
                run_id = next((m.run_id for m in snap.messages if m.role == "user" and tagged_exec(m.text) == eid), None)
                if run_id is None:
                    if snap.messages_complete and not snap.busy:
                        self.state.update_execution(eid, state="cancelled", error="not delivered (no tagged message in thread)")
                        return "cancelled"
                    self.state.update_execution(eid, uncertain=1, error="delivery cannot be determined; run `pm-t3 resolve`")
                    return "uncertain"
                self.state.update_execution(eid, run_id=run_id, state="running")
            if thread_id is None:
                # Start never produced a findable thread: not delivered.
                self.state.update_execution(eid, state="cancelled", error="not delivered (no thread carries this execution)")
                return "cancelled"
            outcome = self.adapter.wait(thread_id, run_id, self.run_timeout)
        except T3Error as e:
            self.state.update_execution(eid, uncertain=1, error=f"recovery could not reach T3: {e}")
            return "uncertain"
        if outcome.status == "completed" and outcome.output is None:
            return self._fail(eid, f"run {run_id} finished but its structured output could not be recovered "
                                   f"({outcome.error}); see the T3 thread, then `pm-t3 retry {n}`")[0]
        self.state.update_execution(eid, uncertain=0)
        return self._complete(eid, outcome)[0]

    def resolve(self, exec_id: str, how: str) -> None:
        """Operator decision for an uncertain execution: not-delivered (cancel) or abandon (fail)."""
        ex = self.state.execution(exec_id)
        if ex is None or ex["state"] not in NONTERMINAL:
            raise ValueError(f"{exec_id} is not an open execution")
        if how == "not-delivered":
            self.state.update_execution(exec_id, state="cancelled", uncertain=0, error="operator: not delivered")
        elif how == "abandon":
            self.state.update_execution(exec_id, state="failed", uncertain=0, error="operator: abandoned; check the T3 thread")
        else:
            raise ValueError(how)

    def accept_reset(self, node_id: str) -> None:
        b = self.state.binding(node_id)
        if b is None:
            raise ValueError(f"{node_id} has no thread")
        snap = self.adapter.read(b["thread_id"])
        with self.state.tx():
            self.state.db.execute("UPDATE bindings SET reset_detected=0, run_count=? WHERE node_id=?", (snap.run_count, node_id))
            present = {m.id for m in snap.messages}
            for m in self.state.messages(node_id):
                if m["id"] not in present and m["acknowledged_by"] is None:
                    self.state.db.execute("UPDATE messages SET acknowledged_by='reset' WHERE id=?", (m["id"],))
            self.state.event("reset_accepted", "history change accepted", node_id)

    # -- decisions & feedback --------------------------------------------------------------

    def _decisions_file(self, node_id: str) -> list[Decision]:
        return self.project.node_decisions(node_id, active_only=False)

    def pin(self, node_id: str, text: str | None = None, *, message_id: str | None = None,
            conflicts_with: list[str] | None = None, checks: list[dict] | None = None) -> Decision:
        self.reload()
        if node_id not in self.project.nodes:
            raise ValueError(f"no node {node_id}")
        source = None
        if message_id:
            m = self.state.message(message_id)
            if m is None or m["node_id"] != node_id:
                raise ValueError(f"no imported message {message_id} on {node_id}")
            text = text or m["text"]
            source = f"t3 message {message_id} (thread {m['thread_id']})"
        if not text:
            raise ValueError("decision text is required")
        existing = self._decisions_file(node_id)
        ids = {d.id for d in self.project.decisions.values()}
        i = len(existing) + 1
        while f"{node_id}-d{i}" in ids:
            i += 1
        from .definitions import _parse_check

        problems: list[str] = []
        parsed = [c for c in (_parse_check(c, "pin", problems) for c in checks or []) if c]
        if problems:
            raise DefinitionError(problems)
        d = Decision(id=f"{node_id}-d{i}", node=node_id, text=text, source=source,
                     conflicts_with=list(conflicts_with or []), checks=parsed)
        write_decisions(self.root, node_id, existing + [d])
        if message_id:
            self.state.db.execute("UPDATE messages SET pinned_as=? WHERE id=?", (d.id, message_id))
        self.reload()
        sync_revisions(self.project, self.state)
        return d

    def supersede(self, decision_id: str, text: str, *, keep_checks: bool = False) -> Decision:
        self.reload()
        old = self.project.decisions.get(decision_id)
        if old is None or old.status != "active":
            raise ValueError(f"{decision_id} is not an active decision")
        new = self.pin(old.node, text, checks=[{"name": c.name, **({"run": c.run, "timeout": c.timeout} if c.run else {"predicate": c.predicate})} for c in old.checks] if keep_checks else None)
        ds = self._decisions_file(old.node)
        for d in ds:
            if d.id == decision_id:
                d.status, d.replaced_by = "superseded", new.id
        write_decisions(self.root, old.node, ds)
        self.reload()
        sync_revisions(self.project, self.state)
        return new

    def retire_decision(self, decision_id: str) -> None:
        self.reload()
        old = self.project.decisions.get(decision_id)
        if old is None:
            raise ValueError(f"no decision {decision_id}")
        ds = self._decisions_file(old.node)
        for d in ds:
            if d.id == decision_id:
                d.status = "retired"
        write_decisions(self.root, old.node, ds)
        self.reload()
        sync_revisions(self.project, self.state)

    def decide_feedback(self, feedback_id: str, accept: bool) -> None:
        self.state.decide_feedback(feedback_id, "accepted" if accept else "rejected")
        self.reload()
        sync_revisions(self.project, self.state)

    def set_requirements(self, node_id: str, text: str) -> None:
        self.reload()
        node = self.project.nodes[node_id]
        (self.root / node.prompt).write_text(text)
        sync_revisions(self.project, self.state)
