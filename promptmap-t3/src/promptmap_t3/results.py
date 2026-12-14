"""The structured result contract, artifact snapshots and acceptance checks.

The model returns an envelope; the controller validates it.  Nothing in the
envelope can authorise publication, change a pinned decision or name a command
to run: checks come only from user-authored definitions.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from .definitions import Check, Node
from .fingerprints import digest, file_digest, matches

ENVELOPE_VERSION = 1
MAX_CHECK_OUTPUT = 4000


def envelope_schema(node: Node, feedback_targets: list[str]) -> dict:
    s = {"type": "string"}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["envelope_version", "status", "outputs", "artifacts", "decisions_proposed", "feedback", "conflicts", "evidence"],
        "properties": {
            "envelope_version": {"type": "integer", "enum": [ENVELOPE_VERSION]},
            "status": {"type": "string", "enum": ["ready", "blocked"]},
            "outputs": {
                "type": "object",
                "additionalProperties": False,
                "required": list(node.outputs),
                "properties": {k: s for k in node.outputs},
            },
            "artifacts": {"type": "array", "items": s},
            "decisions_proposed": {"type": "array", "items": s},
            "feedback": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["to", "proposal", "evidence"],
                    "properties": {
                        "to": {"type": "string", "enum": feedback_targets or ["none"]},
                        "proposal": s,
                        "evidence": s,
                    },
                },
            },
            "conflicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["requirement_source", "decision_id", "explanation"],
                    "properties": {"requirement_source": s, "decision_id": s, "explanation": s},
                },
            },
            "evidence": {"type": "array", "items": s},
        },
    }


@dataclass
class Validated:
    ok: bool
    problems: list[str] = field(default_factory=list)
    blocked: bool = False
    conflicts: list[dict] = field(default_factory=list)


def validate_envelope(env: object, node: Node, feedback_targets: list[str]) -> Validated:
    p: list[str] = []
    if not isinstance(env, dict):
        return Validated(False, ["result is not an object"])
    if env.get("envelope_version") != ENVELOPE_VERSION:
        p.append(f"envelope_version must be {ENVELOPE_VERSION}")
    if env.get("status") not in ("ready", "blocked"):
        p.append("status must be ready or blocked")
    outs = env.get("outputs")
    if not isinstance(outs, dict):
        p.append("outputs must be an object")
    else:
        for k in node.outputs:
            if not isinstance(outs.get(k), str):
                p.append(f"outputs.{k} must be a string")
        extra = set(outs) - set(node.outputs)
        if extra:
            p.append(f"undeclared outputs: {sorted(extra)}")
    for key in ("artifacts", "decisions_proposed", "evidence"):
        v = env.get(key)
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            p.append(f"{key} must be a list of strings")
    fb = env.get("feedback")
    if not isinstance(fb, list):
        p.append("feedback must be a list")
    else:
        for f in fb:
            if not isinstance(f, dict) or not all(isinstance(f.get(k), str) for k in ("to", "proposal", "evidence")):
                p.append("feedback items need to/proposal/evidence strings")
            elif f["to"] not in feedback_targets:
                p.append(f"feedback addressed to {f['to']!r}, not one of this node's producers {feedback_targets}")
    cf = env.get("conflicts")
    if not isinstance(cf, list) or not all(isinstance(c, dict) for c in cf):
        p.append("conflicts must be a list of objects")
        cf = []
    blocked = env.get("status") == "blocked" or bool(cf)
    return Validated(not p, p, blocked, list(cf))


class ArtifactError(ValueError):
    pass


def safe_relpath(rel: str, workspace: Path) -> Path:
    """Resolve an agent-supplied path; reject absolute paths, traversal and symlink escapes."""
    if not rel or rel.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", rel):
        raise ArtifactError(f"{rel!r}: artifact paths must be relative")
    pp = PurePosixPath(rel)
    if any(part in ("..", "") for part in pp.parts) or "\\" in rel:
        raise ArtifactError(f"{rel!r}: path traversal is not allowed")
    ws = workspace.resolve()
    target = (ws / rel)
    real = target.resolve()
    if os.path.commonpath([str(ws), str(real)]) != str(ws):
        raise ArtifactError(f"{rel!r}: resolves outside the workspace")
    if target.is_symlink():
        raise ArtifactError(f"{rel!r}: symlinks are not accepted as artifacts")
    if not real.exists():
        raise ArtifactError(f"{rel!r}: missing")
    if not real.is_file():
        raise ArtifactError(f"{rel!r}: not a regular file")
    return real


def snapshot_artifacts(paths: list[str], node: Node, workspace: Path, dest: Path) -> dict[str, str]:
    """Copy allowlisted artifacts to immutable storage. Returns relpath -> sha256."""
    out: dict[str, str] = {}
    for rel in paths:
        if not matches(rel, node.artifacts):
            raise ArtifactError(f"{rel!r}: not an allowed artifact for {node.id} (allowed: {node.artifacts or 'none'})")
        src = safe_relpath(rel, workspace)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        os.chmod(target, 0o444)
        out[rel] = file_digest(target)
    return out


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    source: str  # "node" or the decision id

    def as_dict(self) -> dict:
        return {"name": self.name, "ok": self.ok, "detail": self.detail, "source": self.source}


def _predicate(check: Check, outputs: dict, artifact_dir: Path) -> CheckResult:
    pred = check.predicate or {}
    if "output" in pred:
        value = outputs.get(pred["output"])
        what = f"output {pred['output']}"
    else:
        path = artifact_dir / pred["artifact"]
        value = path.read_text() if path.is_file() else None
        what = f"artifact {pred['artifact']}"
    if value is None:
        return CheckResult(check.name, False, f"{what} missing", "")
    if "contains" in pred:
        ok = pred["contains"] in value
    elif "not_contains" in pred:
        ok = pred["not_contains"] not in value
    elif "matches" in pred:
        ok = re.search(pred["matches"], value) is not None
    elif "not_matches" in pred:
        m = re.search(pred["not_matches"], value)
        ok = m is None
        if not ok:
            return CheckResult(check.name, False, f"{what} contains forbidden text {m.group(0)!r}", "")
    elif "equals" in pred:
        ok = value == pred["equals"]
    else:  # json: value must parse and have these top-level keys
        try:
            data = json.loads(value)
            ok = all(k in data for k in pred["json"]) if isinstance(data, dict) else False
        except json.JSONDecodeError:
            ok = False
    return CheckResult(check.name, ok, f"{what}: {'pass' if ok else 'fail'}", "")


def run_checks(checks: list[tuple[str, Check]], *, outputs: dict, inputs: dict, artifact_dir: Path,
               workspace: Path, project_root: Path) -> list[CheckResult]:
    results = []
    with tempfile.TemporaryDirectory() as td:
        ctx = Path(td) / "result.json"
        ctx.write_text(json.dumps({"outputs": outputs, "inputs": inputs, "artifact_dir": str(artifact_dir)}))
        for source, check in checks:
            if check.predicate:
                r = _predicate(check, outputs, artifact_dir)
                r.source = source
                results.append(r)
                continue
            env = dict(os.environ, PM_T3_RESULT=str(ctx), PM_T3_WORKSPACE=str(workspace),
                       PM_T3_ARTIFACTS=str(artifact_dir), PM_T3_ROOT=str(project_root))
            try:
                p = subprocess.run(check.run, shell=True, cwd=project_root, env=env, capture_output=True,
                                   text=True, timeout=check.timeout)
                tail = (p.stdout + p.stderr)[-MAX_CHECK_OUTPUT:]
                results.append(CheckResult(check.name, p.returncode == 0, f"exit {p.returncode}\n{tail}".strip(), source))
            except subprocess.TimeoutExpired:
                results.append(CheckResult(check.name, False, f"timed out after {check.timeout}s", source))
    return results


def outputs_digest(outputs: dict, artifacts: dict) -> str:
    return digest({"outputs": outputs, "artifacts": artifacts})
