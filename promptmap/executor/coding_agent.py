"""``coding_agent`` — mini-swe-agent as a pure function: Dir in, patched Dir out, with AST-aware reuse."""

from __future__ import annotations

import asyncio, difflib, hashlib, inspect, json, logging, os, re, shutil, subprocess, tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

from promptmap import agent_step_cache
from promptmap.files import Dir, File, FileOutputError, safe_relpath, select_path, split_model_path
from promptmap.model_types import ModelCall, ModelKind, config_value, register_model_kind
from promptmap.tokens import LLMResult
from . import _ast_diff, mini_swe

log = logging.getLogger("promptmap")
NAME, DEFAULT_THRESHOLD, DEFAULT_MERGE_MAX, DEFAULT_CONTEXT_MAX = "coding_agent", 0.85, 5, 20_000
INPUTS_DIR, PROJECT_INSTRUCTION_FILES, _PROJECT_INSTRUCTIONS_MAX = ".promptmap_inputs", ("AGENTS.md", "CLAUDE.md"), 8000
_IGNORED_DIRS = frozenset({".promptmap", "__pycache__", "node_modules", ".venv", ".pytest_cache", ".mypy_cache"})
_IGNORED_PREFIXES, _NO_INHERIT = (".promptmap_out_", ".promptmap_inputs"), frozenset({"", "false", "none", "no", "off", "0"})
_OPAQUE_PREFIX = b"\xff\xfepromptmap-binary sha256:"
NO_SPEND = {"cost": 0.0, "n_calls": 0, "unpriced_calls": 0, "spent_tokens": 0}
OUTCOME_CONTRACT = "\n\nInspect the workspace and achieve the requested outcome. Modify or create only the files necessary to satisfy the outcome and leave all unrelated files untouched. The workspace is a scratch copy: build and run tests freely."
VERIFY_QUESTION = "On the previous run, this node achieved outcome_goal by applying previous_run_sum_of_changes to its input folder. Since then, the input folder has changed by upstream_input_ast_diff. Does re-applying the node's changes (replayed_changes) on top of the new input still completely satisfy outcome_goal, without the agent having to produce a new diff?"
_FILE_BLOCK = re.compile(r"<<<FILE (?P<path>[^>\n]+)>>>\n(?P<body>.*?)<<<END>>>", re.DOTALL)
_DELETE_LINE = re.compile(r"<<<DELETE (?P<path>[^>\n]+)>>>")
MERGE_INSTRUCTIONS = (
    'You are merging two independent edits to the same files.\n\nGOAL of "your" edit:\n{goal}\n\n'
    "For each file below you get ORIGINAL (what both edits started from), YOURS (the earlier edit made for the goal) "
    "and UPSTREAM (a newer edit made by someone else). Produce the merged file: keep every UPSTREAM change and "
    "re-apply what YOURS changed relative to ORIGINAL so the GOAL still holds.\n\n{files}"
    "Reply with one block per file and nothing else:\n\n<<<FILE path/to/file>>>\n<full merged file content>\n<<<END>>>\n\n"
    "or, if the file should not exist after merging, the single line:\n\n<<<DELETE path/to/file>>>\n"
)


def _text(data: bytes | None) -> str | None:
    if data is None: return None
    try: return data.decode("utf-8")
    except UnicodeDecodeError: return None


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n… [{len(text) - limit} more characters cut]\n"


def _read(tree: Dir, path: str) -> bytes | None:
    return None if (f := tree.entries.get(path)) is None else f.read_bytes()


def _truthy(v: Any) -> bool:
    return v.strip().lower() in {"1", "true", "yes", "on"} if isinstance(v, str) else bool(v)


def _int(v: Any, default: int) -> int:
    return default if v in (None, "") else int(v)


def hashes(tree: Dir) -> dict[str, str]:
    return {p: f.sha256 for p, f in tree.entries.items()}


def changed_paths(before: dict[str, str], after: dict[str, str]) -> set[str]:
    return {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}


def apply_changes(base: Dir, changes: dict[str, bytes], deleted: list[str]) -> Dir:
    dead = set(deleted)
    return Dir({**{p: f for p, f in base.entries.items() if p not in dead}, **changes}, name=base.name)


def snapshot_dir(root: Path, keep: "set[str] | frozenset[str]" = frozenset(), name: str | None = None) -> Dir:
    root = root.resolve()
    kept = {str(d) for p in {PurePosixPath(x).parent.as_posix() for x in keep} for d in [p, *map(str, PurePosixPath(p).parents)]}
    entries: dict[str, bytes] = {}
    for dp, dns, fns in os.walk(root):
        here = Path(dp)
        dns[:] = [d for d in dns if d != ".git" and not d.startswith(_IGNORED_PREFIXES) and (d not in _IGNORED_DIRS or (here / d).relative_to(root).as_posix() in kept)]
        for f in fns:
            p = here / f
            if p.is_file() and not p.is_symlink():
                entries[p.relative_to(root).as_posix()] = p.read_bytes()
    return Dir(entries, name=name or root.name or "tree")


def unified_diff(paths: list[str], old: Callable[[str], bytes | None], new: Callable[[str], bytes | None]) -> str:
    chunks: list[str] = []
    for path in paths:
        a, b = old(path), new(path)
        ta, tb = _text(a), _text(b)
        if (a is not None and ta is None) or (b is not None and tb is None):
            chunks.append(f"Binary file {path} changed\n")
            continue
        lines = difflib.unified_diff((ta or "").splitlines(keepends=True), (tb or "").splitlines(keepends=True), fromfile=f"a/{path}" if a is not None else "/dev/null", tofile=f"b/{path}" if b is not None else "/dev/null")
        chunks.extend(l if l.endswith("\n") else l + "\n" for l in lines)
    return "".join(chunks)


def sum_of_changes(paths: Iterable[str], old: Callable[[str], bytes | None], new: Callable[[str], bytes | None]) -> dict:
    paths = sorted(p for p in paths if old(p) != new(p))
    return {"ast_summary": _ast_diff.summary(_ast_diff.diff_trees(paths, old, new)), "unified_diff": unified_diff(paths, old, new)}


def _render_sum(changes: dict, limit: int) -> str:
    s, d = "\n".join(changes["ast_summary"]) or "(none)", changes["unified_diff"]
    return f"{s}\n\n```diff\n{_clip(d, limit)}```" if d else s


@dataclass(frozen=True)
class Last:
    prompt: str; answer: Any; result: Dir; base_hashes: dict[str, str]
    originals: dict[str, bytes]; changes: dict[str, bytes]; deleted: tuple[str, ...]
    sum_of_changes: dict | None = None; same_template: bool = True; inputs: dict[str, str] = field(default_factory=dict)

    @property
    def owned(self) -> set[str]: return set(self.changes) | set(self.deleted)

    def was(self, path: str) -> bytes | None:
        if path in self.originals: return self.originals[path]
        return None if (path in self.owned or path not in self.base_hashes) else _read(self.result, path)

    def ours(self, path: str) -> bytes | None:
        return None if path in self.deleted else (self.changes[path] if path in self.changes else self.was(path))


def encode_bytes(data: bytes) -> str | dict:
    return t if (t := _text(data)) is not None else {"sha256": hashlib.sha256(data).hexdigest()}


def decode_bytes(value: str | dict, source: Dir | None = None, path: str | None = None) -> bytes:
    if not isinstance(value, dict):
        return value.encode("utf-8")
    sha = value["sha256"]
    f = source.entries.get(path) if source is not None and path is not None else None
    return f.read_bytes() if f is not None and f.sha256 == sha else (_OPAQUE_PREFIX + sha.encode("ascii"))


def last_run(call: ModelCall) -> Last | None:
    prev = getattr(call, "previous", None)
    out = getattr(prev, "output", None)
    if not isinstance(out, dict):
        return None
    base, changes = out.get("base"), out.get("changes")
    if not (isinstance(out.get("result"), Dir) and isinstance(changes, dict) and isinstance(base, dict) and isinstance(base.get("hashes"), dict)):
        return None
    summary = out.get("sum_of_changes")
    return Last(
        prompt=prev.prompt, answer=out.get("output", ""), result=out["result"], base_hashes=dict(base["hashes"]),
        originals={p: decode_bytes(v) for p, v in (base.get("originals") or {}).items()},
        changes={p: decode_bytes(v, out["result"], p) for p, v in changes.items()},
        deleted=tuple(out.get("deleted") or ()),
        sum_of_changes=summary if isinstance(summary, dict) and "ast_summary" in summary else None,
        same_template=getattr(prev, "same_template", True), inputs=dict(out.get("inputs") or {}),
    )


def inherit_from(call: ModelCall) -> str | None:
    cfg = call.spec.config
    if "inherit_coding_folder" in cfg and cfg["inherit_coding_folder"] is not None:
        val = cfg["inherit_coding_folder"]
        return None if (val is False or str(val).strip().lower() in _NO_INHERIT) else str(val)
    from .parser_initial import extract_dependencies
    for name in extract_dependencies(call.spec.source or ""):
        val = call.outputs.get(name)
        if name != call.spec.name and isinstance(val, dict) and isinstance(val.get("result"), Dir):
            return name
    return None


def resolve_base(call: ModelCall) -> Dir:
    if not (name := inherit_from(call)):
        for pf in call.spec.promptfiles_used:
            hit = split_model_path(pf, call.outputs)
            val = call.outputs.get(hit[0]) if hit else None
            if isinstance(val, dict) and isinstance(val.get("result"), Dir):
                log.warning("%s '%s': promptfiles=%r only attaches its files as reference now; to work on that tree, use inherit_coding_folder=%r.", NAME, call.spec.name, pf, pf)
        return Dir({}, name=call.spec.name)
    if (found := split_model_path(str(name), call.outputs)) is None:
        raise FileOutputError(f"{NAME} '{call.spec.name}': inherit_coding_folder={name!r} names no upstream model.")
    val = select_path(call.outputs[found[0]], found[1], str(name))
    if isinstance(val, dict) and isinstance(val.get("result"), Dir):
        val = val["result"]
    if not isinstance(val, Dir):
        raise FileOutputError(f"{NAME} '{call.spec.name}': inherit_coding_folder={name!r} is not a folder (got {type(val).__name__}); point it at a model that returns a Dir.")
    return val


def input_hashes(call: ModelCall) -> dict[str, str]:
    from .agent import input_files
    return {rel: f.sha256 for rel, f in input_files(call)}


def project_instructions(call: ModelCall) -> str:
    proj, flag = call.spec.config.get("project"), call.spec.config.get("project_instructions")
    if not proj or (flag not in (None, "") and not _truthy(flag)):
        return ""
    for name in PROJECT_INSTRUCTION_FILES:
        if (p := Path(proj).expanduser() / name).is_file():
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            if len(text) > _PROJECT_INSTRUCTIONS_MAX:
                text = text[:_PROJECT_INSTRUCTIONS_MAX] + "\n... [truncated]"
            return f"\n\nProject instructions ({name} of the project this code is written into; follow them where they apply to this task):\n<project_instructions>\n{text}\n</project_instructions>"
    return ""


async def text_llm(call: ModelCall, prompt: str) -> str:
    backend = getattr(getattr(getattr(call.llm, "func", None), "__self__", None), "llm_call", None)
    if backend is None:
        return await call.llm(prompt)

    async def run():
        params = inspect.signature(backend).parameters
        kw = {k: v for k, v in (("config", call.spec.config), ("secrets", call.secrets)) if k in params}
        out = await asyncio.to_thread(lambda: backend(prompt, **kw))
        return await out if inspect.isawaitable(out) else out

    return await call.compute(f"{prompt}\x00{NAME}:text_llm", compute=run)


def resolve_classifier(call: ModelCall) -> Callable[[str, str], float] | None:
    from promptmap.llm import client_module_for
    mod = client_module_for(call.spec.path)
    if mod is not None and (found := getattr(mod, "classify_call", None)) is not None:
        return found
    if os.environ.get("TYPESAFE_API_KEY") or "TYPESAFE_API_KEY" in call.secrets:
        from promptmap.classifier import systemone_classifier
        return systemone_classifier(api_key=call.secrets["TYPESAFE_API_KEY"] if "TYPESAFE_API_KEY" in call.secrets else None)
    return None


async def verify(call: ModelCall, goal: str, upstream: dict, previous: dict, replayed: dict) -> float:
    limit = _int(call.spec.config.get("context_max_chars"), DEFAULT_CONTEXT_MAX)
    state = f"outcome_goal:\n{goal}\n\nupstream_input_ast_diff:\n{_render_sum(upstream, limit)}\n\nprevious_run_sum_of_changes:\n{_render_sum(previous, limit)}\n\nreplayed_changes:\n{_render_sum(replayed, limit)}"
    if (classify := resolve_classifier(call)) is not None:
        return float(await asyncio.to_thread(classify, state, VERIFY_QUESTION))
    reply = await text_llm(call, f"{state}\n\nQuestion: {VERIFY_QUESTION}\nAnswer with exactly YES or NO.")
    return 1.0 if str(reply).strip().upper().startswith("YES") else 0.0


def git_merge(original: bytes | None, yours: bytes | None, upstream: bytes | None) -> bytes | None:
    git = shutil.which("git")
    if git is None or yours is None or upstream is None or any(d is not None and _text(d) is None for d in (original, yours, upstream)):
        return None
    with tempfile.TemporaryDirectory(prefix="promptmap-merge-") as tmp:
        paths = []
        for name, data in (("yours", yours), ("original", original or b""), ("upstream", upstream)):
            (p := Path(tmp) / name).write_bytes(data)
            paths.append(str(p))
        try:
            proc = subprocess.run([git, "merge-file", "-p", *paths], capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
    return proc.stdout if proc.returncode == 0 else None


async def merge(call: ModelCall, goal: str, sides: dict[str, tuple]) -> tuple[dict[str, bytes | None], dict[str, str]] | None:
    merged = {p: clean for p, trio in sides.items() if (clean := git_merge(*trio)) is not None}
    by = {p: "git" for p in merged}
    if (rest := {p: trio for p, trio in sides.items() if p not in merged}):
        if any(d is not None and _text(d) is None for trio in rest.values() for d in trio):
            return None
        show = lambda lbl, d, miss: f"--- {lbl} ---\n{miss if d is None else d.decode('utf-8')}\n"
        files = "".join(f"=== {p} ===\n{show('ORIGINAL', rest[p][0], '<file did not exist>')}{show('YOURS', rest[p][1], '<you deleted this file>')}{show('UPSTREAM', rest[p][2], '<upstream deleted this file>')}\n" for p in sorted(rest))
        reply = str(await text_llm(call, MERGE_INSTRUCTIONS.format(goal=goal, files=files)))
        llm_out: dict[str, bytes | None] = {m.group("path").strip(): m.group("body").encode("utf-8") for m in _FILE_BLOCK.finditer(reply)}
        llm_out.update({m.group("path").strip(): None for m in _DELETE_LINE.finditer(reply)})
        if set(llm_out) != set(rest):
            log.info("%s '%s': merge reply did not cover %s", NAME, call.spec.name, sorted(set(rest) - set(llm_out)))
            return None
        merged.update(llm_out)
        by.update({p: "llm" for p in rest})
    return merged, by


def apply_to_project(result: Dir, deleted: Iterable[str], project: str | os.PathLike) -> dict:
    root = Path(project).expanduser()
    root = (Path.cwd() / root if not root.is_absolute() else root).resolve()
    if root.exists() and not root.is_dir():
        raise FileOutputError(f"project={str(project)!r} is a file, not a folder.")
    def _chk(rel: str) -> str:
        rel = safe_relpath(rel)
        if ".git" in rel.split("/"):
            raise FileOutputError(f"project: refusing to touch {rel!r} inside .git.")
        return rel
    written, removed = [], []
    for rel, f in sorted(result.entries.items()):
        target, data = root / _chk(rel), f.read_bytes()
        if target.is_symlink():
            raise FileOutputError(f"project: refusing to write through symlink {rel!r}.")
        if not (target.is_file() and target.read_bytes() == data):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            written.append(rel)
    for rel in sorted(set(deleted)):
        target = root / _chk(rel)
        if rel not in result.entries and target.is_file() and not target.is_symlink():
            target.unlink()
            removed.append(rel)
    if written or removed:
        log.info("%s: wrote %d and deleted %d file(s) in %s", NAME, len(written), len(removed), root)
    return {"path": str(root), "written": written, "deleted": removed}


async def run_coding_agent(rendered: str, call: ModelCall) -> dict:
    out = await _run_coding_agent(rendered, call)
    if (project := call.spec.config.get("project")) and isinstance(out, dict) and isinstance(out.get("result"), Dir):
        out["project"] = apply_to_project(out["result"], out.get("deleted", []), project)
    if (report := getattr(call, "report_cache", None)) is not None and isinstance(out, dict):
        report(out.get("cache", ""))
    return out


async def _run_coding_agent(rendered: str, call: ModelCall) -> dict:
    base, last = resolve_base(call), last_run(call)
    if _truthy(call.spec.config.get("force_refresh")):
        reason = "a refresh was forced"
    elif last is None:
        reason = None
    elif not last.same_template or (last.prompt != rendered and _truthy(config_value(call.spec, "warm_start", True))):
        try:
            upstream = changed_paths(last.base_hashes, hashes(base))
            warm = None if (upstream & last.owned or any(b.startswith(_OPAQUE_PREFIX) for b in last.changes.values())) else await _run_agent(
                rendered, call, last, base, None,
                start=apply_changes(base, dict(last.changes), [p for p in last.deleted if p in base.entries]),
                context=_history_context(call, last, base, rendered=rendered, upstream_set=upstream), verdict="warm",
            )
        except FileOutputError:
            warm = None
        if warm is not None:
            return warm
        reason = "the prompt was edited" if not last.same_template else "the task itself changed"
    elif last.prompt != rendered:
        reason = "the task itself changed"
    elif last.inputs != input_hashes(call):
        reason = "its reference files (promptfiles) changed"
    else:
        try:
            reused = await _try_reuse(rendered, call, last, base)
        except FileOutputError:
            reused = "the files of its previous result are no longer in the blob store"
        if isinstance(reused, dict):
            return reused
        reason = reused
    try:
        return await _run_agent(rendered, call, last, base, reason)
    except FileOutputError:
        return await _run_agent(rendered, call, None, base, reason)


async def _try_reuse(rendered: str, call: ModelCall, last: Last, base: Dir) -> dict | str:
    base_hashes = hashes(base)
    upstream = changed_paths(last.base_hashes, base_hashes)
    current, deleted = dict(last.changes), list(last.deleted)
    finish = lambda v, ch, dl, **ex: {**_shape(call, last.answer, base, apply_changes(base, ch, dl := sorted(p for p in dl if p in base.entries)), ch, dl, v), **NO_SPEND, **ex}
    if not upstream:
        return finish("hit", current, deleted)
    now = lambda p: _read(base, p)
    up_changes = _ast_diff.diff_trees(upstream, last.was, now)
    semantic, collisions = {c.path for c in up_changes if c.semantic}, sorted(upstream & last.owned)
    if not semantic and not collisions:
        return finish("hit", current, deleted)

    new_changes = {p: b for p, b in current.items() if p not in collisions}
    new_deleted = [p for p in deleted if p not in collisions]
    verdict, merged_by, kept_meaning = "replay", {}, False
    if collisions:
        limit = _int(call.spec.config.get("merge_max_files"), DEFAULT_MERGE_MAX)
        if len(collisions) > limit:
            return f"upstream changed {len(collisions)} of the files it had changed (merge limit {limit})"
        res = await merge(call, rendered, {p: (last.was(p), last.ours(p), now(p)) for p in collisions})
        if res is None:
            return f"its changes to {', '.join(collisions)} could not be merged with upstream's"
        merged, merged_by = res
        for p, data in merged.items():
            if data is None:
                if p in base_hashes: new_deleted.append(p)
            elif data != now(p):
                new_changes[p] = data
        verdict = "merged"
        same = lambda p, a, b: (a is b) if (a is None or b is None) else (_ast_diff.analyse(p, a).fingerprint == _ast_diff.analyse(p, b).fingerprint)
        kept_meaning = not (semantic & set(collisions)) and all(same(p, merged[p], last.ours(p)) for p in collisions)

    extra = {"merged_by": merged_by} if merged_by else {}
    if not semantic and kept_meaning:
        return finish(verdict, new_changes, sorted(set(new_deleted)), **extra)

    replayed = sum_of_changes(set(new_changes) | set(new_deleted), now, lambda p: None if p in new_deleted else new_changes.get(p))
    raw_t = call.spec.config.get("jev_cache_threshold")
    threshold = DEFAULT_THRESHOLD if raw_t in (None, "") else float(raw_t)
    if not 0 <= threshold <= 1:
        raise ValueError(f"jev_cache_threshold must be between 0 and 1; got {threshold}.")
    try:
        prev_sum = last.sum_of_changes if last.sum_of_changes is not None else sum_of_changes(last.owned, last.was, last.ours)
        score = await verify(call, rendered, upstream={"ast_summary": _ast_diff.summary(up_changes), "unified_diff": unified_diff(sorted(semantic), last.was, now)}, previous=prev_sum, replayed=replayed)
    except Exception:
        log.warning("%s '%s': verification failed; running the agent", NAME, call.spec.name, exc_info=True)
        return "verifying the reused change failed"
    return finish(verdict, new_changes, sorted(set(new_deleted)), **extra) if score >= threshold else f"the reused change was judged not to hold after upstream's edits (score {score:.2f} < {threshold})"


def _shape(call, output, base: Dir, result: Dir, changes: dict[str, bytes], deleted, verdict) -> dict:
    if call.spec.output_format == "json" and isinstance(output, str):
        from promptmap.executor.run_context import parse_json_output
        output = parse_json_output(output)
    owned = set(changes) | set(deleted)
    return {
        "output": output, "result": result, "changes": {p: encode_bytes(b) for p, b in sorted(changes.items())},
        "deleted": list(deleted),
        "base": {"name": base.name, "hashes": hashes(base), "originals": {p: encode_bytes(f.read_bytes()) for p, f in base.entries.items() if p in owned}},
        "sum_of_changes": sum_of_changes(owned, lambda p: _read(base, p), lambda p: None if p in deleted else changes.get(p)),
        "cache": verdict, "inputs": input_hashes(call),
    }


async def _run_agent(rendered: str, call: ModelCall, last: Last | None, base: Dir, reason: str | None, *, start: Dir | None = None, context: str | None = None, verdict: str = "miss") -> dict:
    from .agent import input_files
    files = input_files(call)
    inputs = {rel: f.sha256 for rel, f in files}
    note = f"\n\nReference files for this task are in {INPUTS_DIR}/ (read them; do not edit them, they are not part of the workspace you hand back):\n" + "\n".join(f"- {INPUTS_DIR}/{p}" for p in sorted(inputs)) if inputs else ""
    task = rendered + OUTCOME_CONTRACT + project_instructions(call) + note + (context if context is not None else _history_context(call, last, base, reason=reason))
    start = base if start is None else start
    key = f"{task}\x00base:{base.sha256}" + (f"\x00start:{start.sha256}" if start is not base else "")
    ran = []

    def work() -> dict:
        ran.append(True)
        with agent_step_cache.scratch_dir("promptmap-coding-agent-", f"{call.spec.name}\x00{key}") as scratch:
            root = start.save(scratch)
            for rel, f in files:
                (t := root / INPUTS_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(f.read_bytes())
            spec = call.spec.derive(config={**call.spec.config, "agent_dir": str(root)})
            raw = _exec_agent(task, call._replace(spec=spec))
            res = json.loads(raw) if isinstance(raw, str) else raw
            res["result"] = snapshot_dir(root, keep=set(start.entries), name=base.name)
            return LLMResult(res, spent_tokens=res.get("spent_tokens"))

    value = await call.compute(key, compute=lambda: asyncio.to_thread(work))
    value = json.loads(value) if isinstance(value, str) else dict(value)
    result: Dir = value["result"]
    base_h, after_h = hashes(base), hashes(result)
    changes = {p: result.entries[p].read_bytes() for p, s in after_h.items() if base_h.get(p) != s}
    deleted = sorted(p for p in base_h if p not in after_h)
    if not ran:
        value.update(NO_SPEND)
    shaped = _shape(call, value.get("output", ""), base, result, changes, deleted, verdict)
    return {**{k: v for k, v in value.items() if k not in shaped}, **shaped}


def _history_context(call: ModelCall, last: Last | None, base: Dir, *, reason: str | None = None, rendered: str | None = None, upstream_set: set[str] | None = None) -> str:
    if last is None:
        return ""
    limit = _int(call.spec.config.get("context_max_chars"), DEFAULT_CONTEXT_MAX)
    if rendered is not None:
        pdiff = "".join(difflib.unified_diff(last.prompt.splitlines(keepends=True), rendered.splitlines(keepends=True), fromfile="previous task", tofile="current task"))
        parts = [
            "\n\n## Continuing from your previous run",
            "You did this task before, from a slightly different prompt. Your previous changes are ALREADY APPLIED in your working directory. Do not redo them: change only what the edited task now asks for, and keep the rest.",
            f"\n### How the task changed\n```diff\n{_clip(pdiff, limit)}```",
        ]
        prev_heading, changed = "\n### Your previous change (already applied)\n", upstream_set or set()
    else:
        parts = [
            "\n\n## Previous attempt",
            f"You worked on this before. It could not simply be reused because {reason or 'it was out of date'}.",
            "Start from your previous change: re-apply what still holds, adapt it to the current workspace, and fix only what no longer works.",
        ]
        prev_heading, changed = "\n### Your previous change (against the workspace you had then)\n", changed_paths(last.base_hashes, hashes(base))
    if last.answer:
        parts.append(f"\n### Your previous answer\n{_clip(last.answer if isinstance(last.answer, str) else json.dumps(last.answer), limit)}")
    prev = last.sum_of_changes if last.sum_of_changes is not None else sum_of_changes(last.owned, last.was, last.ours)
    parts.append(prev_heading + (_render_sum(prev, limit) if prev["ast_summary"] else "(no file changes)"))
    if changed and (up := sum_of_changes(changed, last.was, lambda p: _read(base, p)))["ast_summary"]:
        parts.append("\n### What changed in the workspace since then (not by you)\n" + _render_sum(up, limit))
    return "\n".join(parts) + "\n"


def _exec_agent(task: str, call: ModelCall) -> dict:
    return mini_swe.run_mini_swe(task, call, Path(call.spec.config["agent_dir"]))


KIND = register_model_kind(ModelKind(
    name=NAME, exec_fn=run_coding_agent,
    config_keys=mini_swe.CONFIG_KEYS | {"jev_cache_threshold", "merge_max_files", "context_max_chars", "force_refresh", "warm_start", "project", "inherit_coding_folder", "project_instructions"},
    config_defaults={"warm_start": True, "write_folder": False},
))
