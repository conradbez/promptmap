"""Prompt executor — DAG lifecycle with sync fast-path and async parallelism."""

from __future__ import annotations

import json, re
from contextlib import nullcontext
from functools import partial, wraps
from typing import Any, Awaitable, Callable, Mapping

from promptmap.executor.parser_model import _RenderState
from promptmap.executor.run_context import RunContext, parse_json_output
from promptmap.files import BlobStore, contains_files, decode_output, encode_output, persist_files
from promptmap.model_spec import ModelSpec
from promptmap.model_types import ModelCall, ModelKind, get_model_kind, missing_secrets
from promptmap.secrets import MissingSecretsError, Secrets
from promptmap.storage.base import StorageBackend
from promptmap.types import PromptFile

CACHE_LABELS: dict[str, tuple[str, str]] = {
    "cache": ("cached", "cyan"), "cache_check": ("reused · cache_check", "cyan"),
    "hit": ("hit · change re-applied", "cyan"), "replay": ("replay · re-applied + verified", "cyan"),
    "merged": ("merged · re-applied + merged", "cyan"), "warm": ("warm · continued previous run", "magenta"),
    "miss": ("miss · agent ran", "yellow"),
}
DEFAULT_MAX_PARALLEL = 4
_SOLE_REF = re.compile(r"^\s*(?:\{\{\s*config\(.*?\)\s*\}\}\s*)?\{\{\s*ref\(\s*(['\"])(?P<name>[^'\"]+)\1\s*\)\s*\}\}\s*$", re.DOTALL)


class ModelRunResult:
    __slots__ = ("model_name", "status", "prompt_rendered", "llm_output", "error", "execution_ms", "cached", "cache", "prompt_skipped", "spent_tokens", "cache_spent_tokens", "value")

    def __init__(self, model_name: str, status: str, prompt_rendered: str = "", llm_output: str = "", error: str = "", execution_ms: int = 0, cached: bool = False, cache: str = "", prompt_skipped: bool = False, spent_tokens: int | None = None, cache_spent_tokens: int | None = None, value: Any = None) -> None:
        self.model_name, self.status, self.prompt_rendered, self.llm_output = model_name, status, prompt_rendered, llm_output
        self.error, self.execution_ms, self.cached, self.cache = error, execution_ms, cached, cache
        self.prompt_skipped, self.spent_tokens, self.cache_spent_tokens, self.value = prompt_skipped, spent_tokens, cache_spent_tokens, value

    def __repr__(self) -> str: return f"ModelRunResult(model_name={self.model_name!r}, status={self.status!r})"


def _resolve_each(spec: ModelSpec, ctx: RunContext) -> tuple[str, list[dict]] | None:
    if not spec.each: return None
    from promptmap import jsonpath
    name, steps = jsonpath.parse(spec.each)
    label = f"Model '{spec.name}': each='{spec.each}'"
    if jsonpath.WILDCARD not in steps and jsonpath.as_items(val := jsonpath.resolve(ctx.outputs[name], steps, label)) is None:
        raise ValueError(f"{label} does not return a JSON list, it is {jsonpath.describe(val)}. Point the path at a list (e.g. 'model.key[*]'), and make sure the upstream model has output_format='json'.")
    return name, jsonpath.resolve_each(ctx.outputs[name], name, steps, label)


def _store_item(spec: ModelSpec, ctx: RunContext, index: int, rendered: str, state: _RenderState, value: Any) -> None:
    name = f"{spec.name}[{index}]"
    ctx.storage.upsert_model_pending(ctx.run_id, name, spec.source, spec.depends_on, spec.model_type, spec.config)
    persist_files(value, ctx.blobs)
    out = encode_output(value)
    cacheable = state.cache_artifact is not None and state.skip_value is None
    ctx.storage.mark_model_success(ctx.run_id, name, rendered, state.cache_artifact if cacheable else out, cache_key=state.cache_key if cacheable else None, cached=state.calls > 0 and state.cache_hits == state.calls)
    if cacheable and out != state.cache_artifact and (rec := getattr(ctx.storage, "record_validated_output", None)):
        rec(ctx.run_id, name, out)


def _passthrough_files(spec: ModelSpec, ctx: RunContext) -> Any:
    if (m := _SOLE_REF.match(spec.source)) is None: return None
    from promptmap import jsonpath
    name, steps = jsonpath.parse(m.group("name"))
    if name not in ctx.outputs: return None
    val = jsonpath.resolve(ctx.outputs[name], steps, f"ref('{m.group('name')}')")
    return val if contains_files(val) else None


def _finalize_model(spec: ModelSpec, ctx: RunContext, value: Any) -> ModelRunResult:
    if contains_files(value): persist_files(value, ctx.blobs)
    acct = ctx._acct(spec.name)
    state = acct.render_state
    skipped = state is not None and state.skip_value is not None
    if skipped:
        ctx.skipped.add(spec.name)
        if state.skip_downstream: ctx.skip_downstream.add(spec.name)
    if not skipped and isinstance(value, str) and spec.output_format == "json":
        value = parse_json_output(value)

    ctx.outputs[spec.name] = value
    output, rendered = encode_output(value), acct.prompt_text()
    cached_value = output if acct.cache_artifact is None else acct.cache_artifact
    looked_up = state.cache_key if state is not None and state.calls == 1 else None
    label, spent, cache_spent, from_cache = acct.cache_label(), acct.spent_tokens, acct.cache_spent_tokens, acct.served_from_cache
    cache_key = None if spec.each else (looked_up or ctx.cache_key(spec, rendered, ctx.files_for(spec)))

    if hasattr(ctx.storage, "upsert_models_pending"):
        ctx.storage.mark_model_success(ctx.run_id, spec.name, rendered, cached_value, cache_key=cache_key, cached=from_cache, cache_label=label, spent_tokens=spent, cache_spent_tokens=cache_spent)
    else:
        ctx.storage.mark_model_success(ctx.run_id, spec.name, rendered, cached_value, cache_key=cache_key, cached=from_cache)
        if label and (rl := getattr(ctx.storage, "record_cache_label", None)): rl(ctx.run_id, spec.name, label)
        if (spent is not None or cache_spent is not None) and (rt := getattr(ctx.storage, "record_token_usage", None)): rt(ctx.run_id, spec.name, spent_tokens=spent, cache_spent_tokens=cache_spent)

    if not skipped and ctx.validators:
        from promptmap.validator import run_validator
        given = value if contains_files(value) else output
        validated = run_validator(spec.name, ctx.validators, rendered, given)
        if not (contains_files(given) and (validated is given or validated is True)):
            if contains_files(validated): persist_files(validated, ctx.blobs); ctx.outputs[spec.name], output = validated, encode_output(validated)
            elif isinstance(validated, (dict, list)): ctx.outputs[spec.name], output = validated, json.dumps(validated)
            else: text = validated if isinstance(validated, str) else str(validated); ctx.outputs[spec.name], output = text, encode_output(text)

    if output != cached_value and (rec := getattr(ctx.storage, "record_validated_output", None)):
        rec(ctx.run_id, spec.name, output)
    return ModelRunResult(spec.name, "success", rendered, output, execution_ms=acct.elapsed_ms, cached=from_cache, cache=label, prompt_skipped=skipped, value=ctx.outputs[spec.name], spent_tokens=spent, cache_spent_tokens=cache_spent)


def _try_sync(spec: ModelSpec, ctx: RunContext) -> tuple[ModelRunResult | None, tuple[str, _RenderState] | None]:
    kind = get_model_kind(spec.model_type) or get_model_kind("")
    if spec.each:
        if kind.exec_fn is not None: return None, None
        dep_name, rows = _resolve_each(spec, ctx)  # type: ignore[misc]
        ctx._acct(spec.name).note = f"[each over {len(rows)} items from '{spec.each}']"
        values = []
        for idx, row in enumerate(rows):
            r, s = ctx.render(spec, extra_outputs={dep_name: row["value"]}, extra_context={"each": row}, primary=False)
            v: Any = s.skip_value if s.skip_value is not None else (_passthrough_files(spec, ctx) or r)
            if s.skip_value is None and isinstance(v, str) and spec.output_format == "json": v = parse_json_output(v)
            values.append(v); _store_item(spec, ctx, idx, r, s, v)
        return _finalize_model(spec, ctx, values), None
    if kind.exec_fn is None:
        r, s = ctx.render(spec)
        return _finalize_model(spec, ctx, s.skip_value if s.skip_value is not None else (r if (pt := _passthrough_files(spec, ctx)) is None else pt)), None
    if kind.name == "":
        r, s = ctx.render(spec)
        if s.skip_value is not None: return _finalize_model(spec, ctx, s.skip_value), None
        hit, val, _ = ctx.try_exact_cache(r, spec, s)
        return (_finalize_model(spec, ctx, val), None) if hit else (None, (r, s))
    return None, None


async def _produce_one(kind: ModelKind, spec: ModelSpec, ctx: RunContext, rendered: str, state: _RenderState, item: str | None = None) -> Any:
    if kind.exec_fn is None: return rendered if (pt := _passthrough_files(spec, ctx)) is None else pt
    if state.skip_value is not None: return state.skip_value
    overlay, key = state.extra_outputs, item or spec.name
    chat = {"chat_turns": ctx.chat_turns(key), "chat_input": ctx.chat_input_for(key, spec.name), "llm_messages": partial(ctx.call_llm_messages, spec=spec, state=state), "stage_chat": partial(ctx.stage_chat, spec.name, key)} if kind.chat else {}
    call = ModelCall(spec, {**ctx.outputs, **overlay} if overlay else ctx.outputs, partial(ctx.call_llm, spec=spec, state=state), partial(ctx.cached, spec=spec, state=state), secrets=ctx.secrets, _previous_loader=partial(ctx.previous_for, spec), report_cache=partial(ctx.report_cache, spec.name), promptfiles=ctx.promptfiles or {}, **chat)
    return await kind.exec_fn(rendered, call)


async def execute_model(spec: ModelSpec, ctx: RunContext, *, _pre_rendered=None) -> ModelRunResult:
    kind = get_model_kind(spec.model_type) or get_model_kind("")
    try:
        if (fan := _resolve_each(spec, ctx)) is None:
            r, s = _pre_rendered if _pre_rendered is not None else ctx.render(spec)
            value = await _produce_one(kind, spec, ctx, r, s)
        else:
            import asyncio
            dep_name, rows = fan
            ctx._acct(spec.name).note = f"[each over {len(rows)} items from '{spec.each}']"
            renders = [ctx.render(spec, extra_outputs={dep_name: r["value"]}, extra_context={"each": r}, primary=False) for r in rows]
            async def one(i, r, s):
                v = await _produce_one(kind, spec, ctx, r, s, item=f"{spec.name}[{i}]")
                return parse_json_output(v) if (s.skip_value is None and isinstance(v, str) and spec.output_format == "json") else v
            value = list(await asyncio.gather(*(one(i, r, s) for i, (r, s) in enumerate(renders))))
            for i, ((r, s), v) in enumerate(zip(renders, value)): _store_item(spec, ctx, i, r, s, v)
        result = _finalize_model(spec, ctx, value)
    except BaseException:
        ctx.discard_chat(spec.name); raise
    ctx.commit_chat(spec.name)
    return result


def _setup_run(kw: dict) -> tuple[RunContext, Secrets]:
    if (llm_call := kw.get("llm_call")) is None:
        raise ValueError("llm_call must be provided to execute_run(). Use promptmap.llm.resolve_llm_call(map_dir) to auto-discover from settings.yml or client.py.")
    ordered, storage, run_id = kw["ordered_models"], kw["storage_backend"], kw["run_id"]
    sec = kw.get("secrets") if isinstance(kw.get("secrets"), Secrets) else Secrets(kw.get("secrets"))
    if (missing := missing_secrets(ordered, sec)):
        raise MissingSecretsError("Missing secrets for this run: " + ", ".join(f"{n} (model_type {', '.join(sorted(ks))})" for n, ks in sorted(missing.items())) + ". Pass them with secrets={...} or --secret NAME.")
    ctx = RunContext(run_id, storage, llm_call, kw.get("rag_call"), kw.get("promptdata"), kw.get("promptfiles"), kw.get("validators"), kw.get("global_instruction"), kw.get("wrap_refs", True), sec, kw.get("cache_check"), kw.get("blob_store"), dict(kw["all_models"]) if kw.get("all_models") else {m.name: m for m in ordered}, dict(kw.get("chat_input") or {}))
    if kw.get("skipped") is not None: ctx.skipped = kw["skipped"]
    if kw.get("skip_downstream") is not None: ctx.skip_downstream = kw["skip_downstream"]
    for name, raw in (kw.get("preloaded_outputs") or {}).items():
        ctx.outputs[name] = decode_output(raw, ctx.blobs) if isinstance(raw, str) else raw
    if (batch := getattr(storage, "upsert_models_pending", None)) is not None: batch(run_id, ordered)
    else:
        for s in ordered: storage.upsert_model_pending(run_id=run_id, model_name=s.name, prompt_template=s.source, depends_on=s.depends_on, model_type=s.model_type, config=s.config)
    return ctx, sec


def _settle_skipped(spec: ModelSpec, ctx: RunContext, failed: set[str], done: set[str], finish) -> bool:
    if (blocked := [d for d in spec.depends_on if d in failed]):
        ctx.storage.mark_model_skipped(ctx.run_id, spec.name); failed.add(spec.name)
        finish(ModelRunResult(spec.name, "skipped", error=f"Skipped because upstream models failed: {blocked}")); return True
    if (skip_by := [d for d in spec.depends_on if d in ctx.skip_downstream]):
        ctx.storage.mark_model_skipped(ctx.run_id, spec.name); ctx.skip_downstream.add(spec.name); done.add(spec.name)
        finish(ModelRunResult(spec.name, "skipped", error=f"Skipped because upstream models signalled skip_this_and_downstream: {skip_by}")); return True
    return False


def _record_error(ctx: RunContext, spec: ModelSpec, exc: BaseException, failed: set[str], finish) -> None:
    ctx.storage.mark_model_error(ctx.run_id, spec.name, str(exc)); failed.add(spec.name)
    finish(ModelRunResult(spec.name, "error", error=str(exc)))


def _mark_unresolvable(ctx: RunContext, specs: list[ModelSpec], finish) -> None:
    for s in specs:
        ctx.storage.mark_model_error(ctx.run_id, s.name, "Unresolvable dependency (possible cycle)")
        finish(ModelRunResult(s.name, "error", error=f"Unresolvable dependency (possible cycle): {s.depends_on}"))


def execute_run_sync_or_async(**kwargs) -> list[ModelRunResult]:
    ordered, storage = kwargs["ordered_models"], kwargs["storage_backend"]
    if not all((k := (get_model_kind(m.model_type) or get_model_kind(""))) is not None and (k.exec_fn is None or (k.name == "" and not m.each)) for m in ordered):
        import asyncio; return asyncio.run(execute_run(**kwargs))
    from promptmap.secrets import current as _current_secrets
    on_start, on_done = kwargs.get("on_model_start"), kwargs.get("on_model_done")
    with getattr(storage, "transaction", nullcontext)():
        ctx, sec = _setup_run(kwargs)
        tok = _current_secrets.set(sec)
        results, failed, done, pending = [], set(), set(ctx.outputs) | ctx.skip_downstream, list(ordered)
        finish = lambda r: (results.append(r), on_done and on_done(r))
        try:
            while pending:
                progressed, waiting = False, []
                for idx, spec in enumerate(pending):
                    if any(d not in done and d not in failed for d in spec.depends_on): waiting.append(spec)
                    elif _settle_skipped(spec, ctx, failed, done, finish): progressed = True
                    else:
                        if on_start: on_start(spec.name)
                        storage.mark_model_running(ctx.run_id, spec.name)
                        try: res, pre = _try_sync(spec, ctx)
                        except Exception as exc: _record_error(ctx, spec, exc, failed, finish); progressed = True; continue
                        if res is None:
                            import asyncio
                            return results + asyncio.run(_run_async(ctx, [spec, *waiting, *pending[idx + 1:]], failed, done, on_start, on_done, kwargs.get("max_parallel", DEFAULT_MAX_PARALLEL), already_started=spec.name, pre_rendered={spec.name: pre} if pre else None))
                        done.add(spec.name); finish(res); progressed = True
                if not progressed: _mark_unresolvable(ctx, waiting, finish); break
                pending = waiting
        finally:
            _current_secrets.reset(tok)
    return results


async def _run_async(ctx: RunContext, pending: list[ModelSpec], failed: set[str], done: set[str], on_start, on_done, max_parallel: int, already_started: str | None = None, pre_rendered: dict | None = None) -> list[ModelRunResult]:
    import asyncio
    results, limit, running, pre_map = [], max(1, int(max_parallel or 1)), {}, dict(pre_rendered or {})
    finish = lambda r: (results.append(r), on_done and on_done(r))
    try:
        while pending or running:
            changed = True
            while changed:
                changed, waiting = False, []
                for spec in pending:
                    if any(d not in done and d not in failed for d in spec.depends_on): waiting.append(spec)
                    elif _settle_skipped(spec, ctx, failed, done, finish): changed = True
                    elif len(running) >= limit: waiting.append(spec)
                    else:
                        if spec.name == already_started: already_started = None
                        else:
                            if on_start: on_start(spec.name)
                            ctx.storage.mark_model_running(ctx.run_id, spec.name)
                        if spec.name in pre_map:
                            running[asyncio.ensure_future(execute_model(spec, ctx, _pre_rendered=pre_map.pop(spec.name)))] = spec
                        else:
                            try: res, pre = _try_sync(spec, ctx)
                            except Exception as exc: _record_error(ctx, spec, exc, failed, finish); changed = True; continue
                            if res is not None: done.add(spec.name); finish(res)
                            else: running[asyncio.ensure_future(execute_model(spec, ctx, _pre_rendered=pre))] = spec
                        changed = True
                pending = waiting
            if not running: _mark_unresolvable(ctx, pending, finish); break
            finished, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                spec = running.pop(task)
                if (exc := task.exception()) is not None: _record_error(ctx, spec, exc, failed, finish)
                else: done.add(spec.name); finish(task.result())
    finally:
        for t in running: t.cancel()
        if running: await asyncio.gather(*running, return_exceptions=True)
    return results


def _own_context(fn):
    @wraps(fn)
    async def wrapper(*args, **kwargs):
        import asyncio
        return await asyncio.create_task(fn(*args, **kwargs))
    return wrapper


@_own_context
async def execute_run(
    run_id: str, ordered_models: list[ModelSpec], storage_backend: StorageBackend,
    preloaded_outputs: dict[str, str] | None = None, on_model_start: Callable[[str], None] | None = None,
    on_model_done: Callable[[ModelRunResult], None] | None = None, llm_call: Callable[[str], str | Awaitable[str]] | None = None,
    rag_call: Callable[..., list] | None = None, promptdata: dict | None = None, promptfiles: dict[str, PromptFile] | None = None,
    validators: dict | None = None, global_instruction: str | None = None, blob_store: BlobStore | None = None,
    skipped: set[str] | None = None, skip_downstream: set[str] | None = None, secrets: Mapping[str, str] | None = None,
    cache_check: Callable[..., Any] | None = None, wrap_refs: bool | Callable[[str, bool], str] | None = True,
    max_parallel: int = DEFAULT_MAX_PARALLEL, all_models: "Mapping[str, ModelSpec] | None" = None,
    chat_input: "Mapping[str, str] | None" = None,
) -> list[ModelRunResult]:
    from promptmap.secrets import current as _current_secrets
    kw = locals()
    with getattr(storage_backend, "transaction", nullcontext)():
        ctx, sec = _setup_run(kw)
        _current_secrets.set(sec)
        return await _run_async(ctx, list(ordered_models), set(), set(ctx.outputs) | ctx.skip_downstream, on_model_start, on_model_done, max_parallel)
