"""``agent`` — mini-swe-agent, text in, text out (files via promptfiles / outputs/)."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

from promptmap import agent_step_cache
from promptmap.files import Dir, File, FileOutputError, Output, iter_files, safe_relpath, select_path, split_model_path
from promptmap.model_types import ModelCall, ModelKind, register_model_kind
from promptmap.tokens import LLMResult

from . import mini_swe

NAME = "agent"

_FILES_NOTE = (
    "\n\nYour working directory is {workdir}.{inputs}\n"
    "To hand files on to the next step, write them into {workdir}/outputs/.\n"
    "When you are done, your final reply is the output passed on to the next step.\n"
)


def input_files(call: ModelCall) -> list[tuple[str, File]]:
    found: list[tuple[str, File]] = []
    run_level = getattr(call, "promptfiles", None) or {}
    for name in call.spec.promptfiles_used:
        hit = split_model_path(name, call.outputs)
        if hit is not None and hit[0] != call.spec.name:
            model, path = hit
            value = select_path(call.outputs[model], path, name)
            found += [(safe_relpath(f"{model}/{rel}"), f) for rel, f in iter_files(value)]
            continue
        if not run_level:
            continue
        if name not in run_level:
            raise FileOutputError(
                f"Model '{call.spec.name}' declares promptfile '{name}' in config "
                f"but it was not provided. Pass it via --promptfile {name}=path or the promptfiles= argument."
            )
        file = _run_level_file(run_level[name])
        found.append((safe_relpath(f"{name}/{file.name}"), file))
    return found


def _run_level_file(handle: Any) -> File:
    if isinstance(handle, (str, Path)) or hasattr(handle, "__fspath__"):
        return File(Path(handle))
    pos = handle.tell() if hasattr(handle, "seek") else None
    try:
        return File(handle)
    finally:
        if pos is not None:
            handle.seek(pos)


async def run_agent(rendered: str, call: ModelCall) -> Any:
    inputs = input_files(call)
    digest = hashlib.sha256("\n".join(f"{p}:{f.sha256}" for p, f in inputs).encode()).hexdigest()
    key = f"{rendered}\x00inputs:{digest}"
    return await call.compute(key, compute=lambda: asyncio.to_thread(_work, rendered, call, inputs, key))


def _work(rendered: str, call: ModelCall, inputs: list[tuple[str, File]], key: str = "") -> Any:
    with agent_step_cache.scratch_dir("promptmap-agent-", f"{call.spec.name}\x00{key}") as workdir:
        for rel, file in inputs:
            target = workdir / "inputs" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(file.read_bytes())
        (workdir / "outputs").mkdir()
        listed = "".join(f"\n  inputs/{rel}" for rel, _ in inputs)
        note = _FILES_NOTE.format(workdir=workdir, inputs=f"\nInput files are in {workdir}/inputs/:{listed}" if inputs else "")
        result = _exec_agent(rendered + note, call, workdir)
        files = _collect(workdir / "outputs")
    text = result["output"]
    return LLMResult(Output(text, files=files) if files else text, spent_tokens=result.get("spent_tokens"))


def _exec_agent(task: str, call: ModelCall, workdir: Path) -> dict:
    return mini_swe.run_mini_swe(task, call, workdir)


def _collect(out_dir: Path) -> list:
    items = []
    for path in sorted(out_dir.iterdir()):
        if path.is_symlink():
            raise FileOutputError(f"outputs/: refusing symlink '{path.name}'.")
        items.append(Dir(path) if path.is_dir() else File(path))
    return items


KIND = register_model_kind(ModelKind(name=NAME, exec_fn=run_agent, config_keys=mini_swe.CONFIG_KEYS))
