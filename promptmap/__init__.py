"""promptmap — dbt-inspired LLM prompt orchestration."""

from __future__ import annotations

import os
from contextlib import nullcontext
from enum import Enum
from pathlib import Path
from typing import Awaitable, Callable, Iterable, Mapping

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
__version__ = "0.9.15"

_LAZY_EXPORTS = {
    "Construct": "promptmap.construct", "file_to_construct": "promptmap.construct", "construct_to_files": "promptmap.construct",
    "export_to_json": "promptmap.construct", "import_from_json": "promptmap.construct", "ModelSpec": "promptmap.model_spec",
    "ModelKind": "promptmap.model_types", "ModelCall": "promptmap.model_types", "model_kind": "promptmap.model_types",
    "register_model_kind": "promptmap.model_types", "get_model_kind": "promptmap.model_types", "known_model_kinds": "promptmap.model_types",
    "rag_kind": "promptmap.rag", "register_rag_kind": "promptmap.rag", "get_rag_kind": "promptmap.rag", "known_rag_kinds": "promptmap.rag",
    "template_function": "promptmap.template_functions", "register_template_function": "promptmap.template_functions",
    "get_template_function": "promptmap.template_functions", "known_template_functions": "promptmap.template_functions",
    "TemplateContext": "promptmap.template_functions", "register_config_keys": "promptmap.executor.parser_initial",
    "known_config_keys": "promptmap.executor.parser_initial", "UnknownConfigKeyWarning": "promptmap.executor.parser_initial",
    "exclude_from_cache_key": "promptmap.executor.run_context", "UnknownModelTypeError": "promptmap.executor.graph",
    "systemone_classifier": "promptmap.classifier", "classifier_cache_check": "promptmap.classifier",
    "PromptModelsDict": "promptmap.types", "PromptFile": "promptmap.types", "StorageBackend": "promptmap.storage.base",
    "Secrets": "promptmap.secrets", "File": "promptmap.files", "Dir": "promptmap.files", "Output": "promptmap.files",
    "BlobStore": "promptmap.files", "MemoryBlobStore": "promptmap.files", "SQLiteBlobStore": "promptmap.files",
    "LLMResult": "promptmap.tokens", "ModelRunResult": "promptmap.executor.executor", "PreviousRun": "promptmap.executor.parser_model",
}
__all__ = [*_LAZY_EXPORTS, "run", "async_run", "get_chat", "ModelStatus", "ModelError", "__version__"]


def __getattr__(name: str):
    if (mod := _LAZY_EXPORTS.get(name)) is None: raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    val = getattr(importlib.import_module(mod), name)
    globals()[name] = val
    return val


class ModelStatus(Enum):
    SKIPPED = "skipped"
    ERROR = "error"


class ModelError:
    def __init__(self, message: str) -> None: self.message = message
    def __str__(self) -> str: return f"error: {self.message}"


def _git_sha(start: Path | None = None) -> str | None:
    try:
        cur = (start or Path.cwd()).resolve()
        for parent in (cur, *cur.parents):
            if not (dot_git := parent / ".git").exists(): continue
            if dot_git.is_file():
                line = dot_git.read_text(encoding="utf-8").strip()
                if not line.startswith("gitdir:"): return None
                git_dir = (parent / line.split(":", 1)[1].strip()).resolve()
            else: git_dir = dot_git
            head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
            if not head.startswith("ref: "): return head[:7] if len(head) >= 7 else None
            ref = head[5:].strip()
            cd = git_dir / "commondir"
            common = (git_dir / cd.read_text(encoding="utf-8").strip()).resolve() if cd.is_file() else git_dir
            for base in (git_dir, common):
                if (rp := base / ref).is_file(): return rp.read_text(encoding="utf-8").strip()[:7]
                if (pk := base / "packed-refs").is_file():
                    for pl in pk.read_text(encoding="utf-8").splitlines():
                        if not pl.startswith(("#", "^")) and len(parts := pl.split(" ", 1)) == 2 and parts[1].strip() == ref:
                            return parts[0][:7]
            return None
    except Exception: return None
    return None


def _check_chat_names(chat_input: dict, chat_reset: list, all_models: dict, running: set[str]) -> None:
    if not chat_input and not chat_reset: return
    from promptmap.model_types import get_model_kind
    for name in [*chat_input, *chat_reset]:
        model = name.split("[", 1)[0]
        if (spec := all_models.get(model)) is None: raise ValueError(f"chat_input/chat_reset names '{name}', but there is no model '{model}'.")
        kind = get_model_kind(spec.model_type)
        if kind is None or not kind.chat: raise ValueError(f"chat_input/chat_reset names '{name}', but '{model}' is not a chat model. Add {{{{ config(model_type=\"chat\") }}}} to it.")
        if name in chat_input and model not in running: raise ValueError(f"chat_input names '{name}', but '{model}' is not part of this run (see select=).")


def _prepare_run(
    map_dir="map", models_from_dict=None, select=None, llm_call=None, rag_call=None, verbose=True,
    promptdata=None, promptfiles=None, validation_dir="validation", storage_backend=None,
    global_instruction=None, blob_store=None, on_model_start=None, on_model_done=None,
    secrets=None, cache_check=None, wrap_refs=True, max_parallel=4, chat_input=None, chat_reset=None,
):
    import time
    from datetime import datetime
    from promptmap.executor.graph import build_dag, build_models_from_dict, load_models
    from promptmap.global_instruction import coerce_global_instruction, resolve_global_instruction
    from promptmap.run_ids import record_run_ids
    from promptmap.types import PromptModelsDict

    if storage_backend is None:
        from promptmap.storage.sqlite import SQLiteStorageBackend
        storage_backend = SQLiteStorageBackend()
    console = None
    if verbose:
        from promptmap.cli.pretty_print import Console
        console = Console(highlight=False, soft_wrap=True)

    storage_backend.init_db()
    if models_from_dict is None:
        from promptmap.llm import try_load_client_module
        try_load_client_module(map_dir)
    raw = models_from_dict.models if isinstance(models_from_dict, PromptModelsDict) else models_from_dict
    all_models = build_models_from_dict(raw) if models_from_dict is not None else load_models(map_dir)

    if select:
        dag, to_run = build_dag(all_models), set(select)
        for name in select: to_run.update(dag.ancestors(name))
        ordered = [all_models[name] for name in to_run if name in all_models]
    else: ordered = list(all_models.values())

    chat_input, chat_reset = dict(chat_input or {}), list(chat_reset or [])
    _check_chat_names(chat_input, chat_reset, all_models, {s.name for s in ordered})

    git_sha = _git_sha() if models_from_dict is None else None
    if llm_call is None:
        if models_from_dict is not None: raise ValueError("llm_call must be provided when using models_from_dict. Inline runs do not auto-load client.py from disk.")
        from promptmap.llm import resolve_llm_call
        llm_call = resolve_llm_call(map_dir)
    if models_from_dict is None:
        if rag_call is None: from promptmap.rag import resolve_rag_call; rag_call = resolve_rag_call(map_dir)
        if blob_store is None: from promptmap.llm import resolve_blob_store; blob_store = resolve_blob_store(map_dir)
        if cache_check is None: from promptmap.llm import resolve_cache_check; cache_check = resolve_cache_check(map_dir)

    global_instruction = coerce_global_instruction(global_instruction) or (resolve_global_instruction(map_dir) if models_from_dict is None else None)
    validators = None
    if validation_dir is not None and models_from_dict is None and os.path.isdir(validation_dir):
        from promptmap.validator import load_validators
        validators = load_validators(validation_dir)
    if (reset := getattr(storage_backend, "reset_chat", None)) is not None:
        for name in chat_reset: reset(name)

    total, ts = len(ordered), lambda: datetime.now().strftime("%H:%M:%S")
    if verbose and console is not None:
        console.print(f"[dim]{ts()}[/dim]  Running with [bold cyan]promptmap[/bold cyan]={__version__}")
        console.print(f"[dim]{ts()}[/dim]  Found [bold]{total}[/bold] prompt model{'s' if total != 1 else ''}" + (f" [dim](select: {sorted(select)})[/dim]" if select else ""))
        if git_sha: console.print(f"[dim]{ts()}[/dim]  git SHA [dim]{git_sha}[/dim]")
        console.print(f"[dim]{ts()}[/dim]")

    completed, started, model_starts = [], [], {}
    def _log(idx: int, verb: str, name: str, badge: str) -> None:
        if verbose and console is not None:
            console.print(f"[dim]{ts()}[/dim]  [bold]{idx} of {total}[/bold] {verb} prompt model [cyan]{name}[/cyan] {'.' * max(2, 50 - len(f'{idx} of {total} {verb} prompt model {name} '))} {badge}")

    def on_start(name: str) -> None:
        started.append(name); model_starts[name] = time.monotonic()
        _log(len(started), "START", name, "[[yellow]RUN[/yellow]]")
        if on_model_start: on_model_start(name)

    def on_done(r) -> None:
        completed.append(r); elapsed = time.monotonic() - model_starts.get(r.model_name, 0)
        if r.status == "success": _log(len(completed), "OK   ", r.model_name, f"[[green]OK{' cached' if r.cached else ''} in {elapsed:.2f}s[/green]]")
        elif r.status == "skipped": _log(len(completed), "SKIP ", r.model_name, "[[yellow]SKIP[/yellow]]")
        else:
            _log(len(completed), "ERR  ", r.model_name, "[[red]ERROR[/red]]")
            if verbose and console is not None: console.print(f"           [dim]{r.error}[/dim]")
        if on_model_done: on_model_done(r)

    def _begin():
        run_id = storage_backend.create_run(model_count=total, git_sha=git_sha)
        record_run_ids(storage_backend, run_id, all_models.values(), ordered, map_dir=map_dir if models_from_dict is None else None, global_instruction=global_instruction, promptdata=promptdata, promptfiles=promptfiles)
        return dict(all_models=all_models, run_id=run_id, ordered_models=ordered, storage_backend=storage_backend, llm_call=llm_call, rag_call=rag_call, on_model_start=on_start, on_model_done=on_done, promptdata=promptdata, promptfiles=promptfiles, validators=validators or None, global_instruction=global_instruction, blob_store=blob_store, secrets=secrets, cache_check=cache_check, wrap_refs=wrap_refs, max_parallel=max_parallel, chat_input=chat_input), run_id

    return _begin, storage_backend, total, console, ts, time.monotonic(), verbose


def _finish_run(results, storage, run_id, total, console, ts, run_start, verbose):
    import time
    from promptmap.files import contains_files
    errors, skipped, successes = sum(r.status == "error" for r in results), sum(r.status == "skipped" for r in results), sum(r.status == "success" for r in results)
    storage.finish_run(run_id, "success" if errors == 0 else ("partial" if successes > 0 else "error"))
    if verbose and console is not None:
        console.print(f"[dim]{ts()}[/dim]\n[dim]{ts()}[/dim]  Finished running {total} prompt model{'s' if total != 1 else ''} in [bold]{time.monotonic() - run_start:.2f}s[/bold]. " + ("[green]Completed successfully[/green]" if errors == 0 else "[red]Completed with errors[/red]"))
        console.print(f"[dim]{ts()}[/dim]  [green]PASS={successes}[/green] [red]ERROR={errors}[/red] [yellow]SKIP={skipped}[/yellow] TOTAL={total}")
    return {r.model_name: (ModelStatus.SKIPPED if r.status == "skipped" else ModelError(r.error or "error") if r.status == "error" else (r.value if (contains_files(r.value) or isinstance(r.value, str)) else r.llm_output)) for r in results}


async def async_run(map_dir: str = "map", models_from_dict=None, select: list[str] | None = None, llm_call: Callable[[str], str | Awaitable[str]] | None = None, rag_call: Callable[..., list] | None = None, verbose: bool = True, promptdata: dict | None = None, promptfiles: dict | None = None, validation_dir: str | None = "validation", storage_backend=None, global_instruction: str | Callable[[], str] | None = None, blob_store=None, on_model_start: Callable[[str], None] | None = None, on_model_done=None, secrets: Mapping[str, str] | None = None, cache_check: Callable[..., bool | Awaitable[bool]] | None = None, wrap_refs: bool | Callable[[str, bool], str] | None = True, max_parallel: int = 4, chat_input: Mapping[str, str] | None = None, chat_reset: Iterable[str] | None = None):
    kw = locals()
    from promptmap.executor.executor import execute_run
    begin, storage, total, console, ts, t0, verb = _prepare_run(**kw)
    with getattr(storage, "transaction", nullcontext)():
        exec_kwargs, run_id = begin()
        return _finish_run(await execute_run(**exec_kwargs), storage, run_id, total, console, ts, t0, verb)


def run(map_dir: str = "map", models_from_dict=None, select: list[str] | None = None, llm_call: Callable[[str], str | Awaitable[str]] | None = None, rag_call: Callable[..., list] | None = None, verbose: bool = True, promptdata: dict | None = None, promptfiles: dict | None = None, validation_dir: str | None = "validation", storage_backend=None, global_instruction: str | Callable[[], str] | None = None, blob_store=None, on_model_start: Callable[[str], None] | None = None, on_model_done=None, secrets: Mapping[str, str] | None = None, cache_check: Callable[..., bool | Awaitable[bool]] | None = None, wrap_refs: bool | Callable[[str, bool], str] | None = True, max_parallel: int = 4, chat_input: Mapping[str, str] | None = None, chat_reset: Iterable[str] | None = None):
    kw = locals()
    from promptmap.executor.executor import execute_run_sync_or_async
    begin, storage, total, console, ts, t0, verb = _prepare_run(**kw)
    with getattr(storage, "transaction", nullcontext)():
        exec_kwargs, run_id = begin()
        return _finish_run(execute_run_sync_or_async(**exec_kwargs), storage, run_id, total, console, ts, t0, verb)


def get_chat(model: str, thread: int | None = None, storage_backend=None) -> list[dict]:
    if storage_backend is None:
        from promptmap.storage.sqlite import SQLiteStorageBackend
        storage_backend = SQLiteStorageBackend()
        storage_backend.init_db()
    return list(lookup(model, thread)) if (lookup := getattr(storage_backend, "get_chat_turns", None)) is not None else []
