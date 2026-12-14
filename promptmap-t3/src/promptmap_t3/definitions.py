"""Version-controlled definitions: ``promptmap-t3.yml``, ``map/*.md``, ``decisions/*.yml``.

The manifest is the one editable source of dependency information: a node's
``inputs`` list names what it consumes.  Prompt files hold only requirements
text.  Decision files hold deliberately retained decisions (verbatim wording,
optional source reference), never transcripts.

Manifest (version 1)::

    version: 1
    t3:
      project: .                    # T3 project id, or a path inside it
    workspace: workspace            # dedicated development workspace
    defaults:
      model: {provider: claudeAgent, model: claude-haiku-5-5, options: {}}
    nodes:
      - id: strategy                # stable identity; never derived from label/path
        label: Strategy
        prompt: map/strategy.md
        inputs: []                  # "node", "node.output_key" or "node:artifact/path"
        outputs: [brief]            # output keys the node must return (strings)
        writes: []                  # workspace globs the node may change
        artifacts: []               # workspace globs it may publish as artifacts
        workspace_inputs: []        # workspace globs whose content is an input
        checks:                     # user-authored acceptance checks
          - {name: mentions-segment, predicate: {output: brief, matches: "(?i)agenc"}}
          - {name: tests, run: "python -m pytest -q", timeout: 60}
        retired: false
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .fingerprints import digest

MANIFEST = "promptmap-t3.yml"
MANIFEST_VERSION = 1
DECISIONS_VERSION = 1
ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
DECISION_STATUSES = ("active", "superseded", "retired")
PREDICATE_OPS = ("contains", "not_contains", "matches", "not_matches", "equals", "json")


class DefinitionError(ValueError):
    """The definitions are invalid; message lists every problem found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


@dataclass(frozen=True)
class InputRef:
    node: str
    key: str | None = None  # output key
    artifact: str | None = None  # artifact relpath

    @classmethod
    def parse(cls, text: str) -> "InputRef":
        if ":" in text:
            node, art = text.split(":", 1)
            return cls(node=node, artifact=art)
        if "." in text:
            node, key = text.split(".", 1)
            return cls(node=node, key=key)
        return cls(node=text)

    def __str__(self) -> str:
        if self.artifact:
            return f"{self.node}:{self.artifact}"
        if self.key:
            return f"{self.node}.{self.key}"
        return self.node


@dataclass
class Check:
    name: str
    run: str | None = None
    timeout: float = 120.0
    predicate: dict | None = None

    def spec(self) -> dict:
        return {"name": self.name, "run": self.run, "timeout": self.timeout, "predicate": self.predicate}


@dataclass
class Decision:
    id: str
    node: str
    text: str
    status: str = "active"
    source: str | None = None  # T3 message id or a quoted excerpt reference
    replaced_by: str | None = None
    conflicts_with: list[str] = field(default_factory=list)  # regexes over requirement sources
    checks: list[Check] = field(default_factory=list)

    def to_yaml(self) -> dict:
        d: dict[str, Any] = {"id": self.id, "text": self.text, "status": self.status}
        if self.source:
            d["source"] = self.source
        if self.replaced_by:
            d["replaced_by"] = self.replaced_by
        if self.conflicts_with:
            d["conflicts_with"] = list(self.conflicts_with)
        if self.checks:
            d["checks"] = [_check_yaml(c) for c in self.checks]
        return d

    def content(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "conflicts_with": self.conflicts_with,
            "checks": [c.spec() for c in self.checks],
        }


@dataclass
class ModelSpec:
    provider: str | None = None
    model: str | None = None
    options: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"provider": self.provider, "model": self.model, "options": dict(self.options)}


@dataclass
class Node:
    id: str
    label: str
    prompt: str
    inputs: list[InputRef] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    writes: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    workspace_inputs: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    model: ModelSpec = field(default_factory=ModelSpec)
    retired: bool = False

    @property
    def producers(self) -> list[str]:
        seen: list[str] = []
        for ref in self.inputs:
            if ref.node not in seen:
                seen.append(ref.node)
        return seen

    def config(self) -> dict:
        """Everything about the node that affects its work, except the label."""
        return {
            "inputs": [str(i) for i in self.inputs],
            "outputs": list(self.outputs),
            "writes": list(self.writes),
            "artifacts": list(self.artifacts),
            "workspace_inputs": list(self.workspace_inputs),
            "checks": [c.spec() for c in self.checks],
        }


@dataclass
class Project:
    root: Path
    t3_project: str
    workspace: Path
    nodes: dict[str, Node]
    decisions: dict[str, Decision]
    order: list[str]  # topological, active nodes only

    @property
    def state_dir(self) -> Path:
        return self.root / ".promptmap" / "t3"

    def active_nodes(self) -> list[Node]:
        return [self.nodes[n] for n in self.order]

    def node_decisions(self, node_id: str, *, active_only: bool = True) -> list[Decision]:
        ds = [d for d in self.decisions.values() if d.node == node_id]
        if active_only:
            ds = [d for d in ds if d.status == "active"]
        return sorted(ds, key=lambda d: d.id)

    def prompt_text(self, node_id: str) -> str:
        return (self.root / self.nodes[node_id].prompt).read_text()

    def consumers(self, node_id: str) -> list[str]:
        return [n for n in self.order if node_id in self.nodes[n].producers]

    def descendants(self, node_ids: set[str]) -> set[str]:
        out: set[str] = set()
        for n in self.order:  # topological: producers come first
            if n in node_ids:
                continue
            if any(p in node_ids or p in out for p in self.nodes[n].producers):
                out.add(n)
        return out

    def requirements_content(self, node_id: str) -> dict:
        """The desired-state content of a node: what a revision captures."""
        node = self.nodes[node_id]
        return {
            "prompt": self.prompt_text(node_id),
            "config": node.config(),
            "decisions": [d.content() for d in self.node_decisions(node_id)],
        }

    def graph_revision(self) -> str:
        return digest({n: self.nodes[n].config() for n in sorted(self.nodes)} | {"_retired": sorted(n for n, x in self.nodes.items() if x.retired)})


def _check_yaml(c: Check) -> dict:
    d: dict[str, Any] = {"name": c.name}
    if c.run:
        d["run"] = c.run
        d["timeout"] = c.timeout
    if c.predicate:
        d["predicate"] = c.predicate
    return d


def _parse_check(raw: Any, where: str, problems: list[str]) -> Check | None:
    if not isinstance(raw, dict) or not raw.get("name"):
        problems.append(f"{where}: a check needs a name")
        return None
    run, pred = raw.get("run"), raw.get("predicate")
    if bool(run) == bool(pred):
        problems.append(f"{where}: check {raw['name']!r} needs exactly one of run/predicate")
        return None
    if pred is not None:
        if not isinstance(pred, dict) or not (("output" in pred) ^ ("artifact" in pred)):
            problems.append(f"{where}: predicate {raw['name']!r} needs one of output/artifact")
            return None
        ops = [k for k in pred if k in PREDICATE_OPS]
        if len(ops) != 1:
            problems.append(f"{where}: predicate {raw['name']!r} needs exactly one of {', '.join(PREDICATE_OPS)}")
            return None
        for k in ("matches", "not_matches"):
            if k in pred:
                try:
                    re.compile(pred[k])
                except re.error as e:
                    problems.append(f"{where}: predicate {raw['name']!r}: bad regex: {e}")
                    return None
    return Check(name=str(raw["name"]), run=run, timeout=float(raw.get("timeout", 120)), predicate=pred)


def _model(raw: Any, default: ModelSpec) -> ModelSpec:
    if not isinstance(raw, dict):
        return ModelSpec(default.provider, default.model, dict(default.options))
    return ModelSpec(
        raw.get("provider", default.provider),
        raw.get("model", default.model),
        dict(raw.get("options", default.options) or {}),
    )


def load_decisions(root: Path, problems: list[str]) -> dict[str, Decision]:
    out: dict[str, Decision] = {}
    ddir = root / "decisions"
    if not ddir.is_dir():
        return out
    for path in sorted(ddir.glob("*.yml")):
        node_id = path.stem
        data = yaml.safe_load(path.read_text()) or {}
        if data.get("version", DECISIONS_VERSION) != DECISIONS_VERSION:
            problems.append(f"{path.name}: unsupported decisions version {data.get('version')}")
            continue
        for raw in data.get("decisions") or []:
            where = f"{path.name}"
            if not isinstance(raw, dict) or not raw.get("id") or not raw.get("text"):
                problems.append(f"{where}: a decision needs id and text")
                continue
            did = str(raw["id"])
            if did in out:
                problems.append(f"duplicate decision id {did!r}")
                continue
            status = raw.get("status", "active")
            if status not in DECISION_STATUSES:
                problems.append(f"{where}: decision {did}: status must be one of {DECISION_STATUSES}")
            for pat in raw.get("conflicts_with") or []:
                try:
                    re.compile(pat)
                except re.error as e:
                    problems.append(f"{where}: decision {did}: bad conflicts_with regex: {e}")
            checks = [c for c in (_parse_check(c, f"{where} {did}", problems) for c in raw.get("checks") or []) if c]
            out[did] = Decision(
                id=did,
                node=node_id,
                text=str(raw["text"]),
                status=status,
                source=raw.get("source"),
                replaced_by=raw.get("replaced_by"),
                conflicts_with=list(raw.get("conflicts_with") or []),
                checks=checks,
            )
    return out


def write_decisions(root: Path, node_id: str, decisions: list[Decision]) -> Path:
    path = root / "decisions" / f"{node_id}.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": DECISIONS_VERSION, "decisions": [d.to_yaml() for d in decisions]}
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100))
    return path


def topo_order(nodes: dict[str, Node], problems: list[str]) -> list[str]:
    active = {n: x for n, x in nodes.items() if not x.retired}
    order: list[str] = []
    state: dict[str, int] = {}

    def visit(n: str, stack: list[str]) -> None:
        if state.get(n) == 2:
            return
        if state.get(n) == 1:
            cyc = stack[stack.index(n):] + [n]
            problems.append("cycle: " + " -> ".join(cyc))
            return
        state[n] = 1
        for p in active[n].producers:
            if p in active:
                visit(p, stack + [n])
        state[n] = 2
        order.append(n)

    for n in sorted(active):  # sorted: deterministic order across runs
        visit(n, [])
    return order


def load_project(root: Path | str) -> Project:
    root = Path(root).resolve()
    mpath = root / MANIFEST
    if not mpath.is_file():
        raise DefinitionError([f"no {MANIFEST} in {root}"])
    data = yaml.safe_load(mpath.read_text()) or {}
    problems: list[str] = []
    if data.get("version") != MANIFEST_VERSION:
        problems.append(f"{MANIFEST}: version must be {MANIFEST_VERSION}")
    t3 = data.get("t3") or {}
    default_model = _model((data.get("defaults") or {}).get("model"), ModelSpec())
    workspace = (root / str(data.get("workspace", "workspace"))).resolve()

    nodes: dict[str, Node] = {}
    for raw in data.get("nodes") or []:
        if not isinstance(raw, dict) or not raw.get("id"):
            problems.append("every node needs an id")
            continue
        nid = str(raw["id"])
        if not ID_RE.match(nid):
            problems.append(f"node id {nid!r}: use lowercase letters, digits and _")
        if nid in nodes:
            problems.append(f"duplicate node id {nid!r}")
            continue
        prompt = str(raw.get("prompt") or f"map/{nid}.md")
        if not (root / prompt).is_file():
            problems.append(f"node {nid}: prompt file {prompt} not found")
        outputs = [str(o) for o in raw.get("outputs") or []]
        if not outputs:
            problems.append(f"node {nid}: declare at least one output key")
        checks = [c for c in (_parse_check(c, f"node {nid}", problems) for c in raw.get("checks") or []) if c]
        nodes[nid] = Node(
            id=nid,
            label=str(raw.get("label") or nid),
            prompt=prompt,
            inputs=[InputRef.parse(str(i)) for i in raw.get("inputs") or []],
            outputs=outputs,
            writes=[str(g) for g in raw.get("writes") or []],
            artifacts=[str(g) for g in raw.get("artifacts") or []],
            workspace_inputs=[str(g) for g in raw.get("workspace_inputs") or []],
            checks=checks,
            model=_model(raw.get("model"), default_model),
            retired=bool(raw.get("retired", False)),
        )

    for node in nodes.values():
        if node.retired:
            continue
        for ref in node.inputs:
            prod = nodes.get(ref.node)
            if prod is None:
                problems.append(f"node {node.id}: input {ref} names a missing node")
            elif prod.retired:
                problems.append(f"node {node.id}: input {ref} names retired node {ref.node}")
            elif ref.key and ref.key not in prod.outputs:
                problems.append(f"node {node.id}: input {ref}: {ref.node} has no output {ref.key!r}")
            elif ref.artifact and not any(_glob_ok(ref.artifact, g) for g in prod.artifacts):
                problems.append(f"node {node.id}: input {ref}: not a declared artifact of {ref.node}")
            if ref.node == node.id:
                problems.append(f"node {node.id}: consumes itself")

    decisions = load_decisions(root, problems)
    for d in decisions.values():
        if d.node not in nodes:
            problems.append(f"decision {d.id}: node {d.node!r} does not exist")
        if d.replaced_by and d.replaced_by not in decisions:
            problems.append(f"decision {d.id}: replaced_by {d.replaced_by!r} does not exist")

    order = topo_order(nodes, problems)
    if problems:
        raise DefinitionError(problems)
    return Project(
        root=root,
        t3_project=str(t3.get("project", ".")),
        workspace=workspace,
        nodes=nodes,
        decisions=decisions,
        order=order,
    )


def _glob_ok(path: str, glob: str) -> bool:
    from .fingerprints import matches

    return matches(path, [glob])
