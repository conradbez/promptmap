"""RunContext — run-wide inputs, rendering, prompt caching, and LLM invocation."""

from __future__ import annotations

import hashlib, json, re, time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from promptmap.executor.parser_model import _RenderState, render_prompt
from promptmap.files import (
    BlobStore, FileOutputError, MemoryBlobStore, blob_store_for, contains_files,
    decode_output, encode_output, iter_files, persist_files, select_path, split_model_path,
)
from promptmap.model_spec import ModelSpec
from promptmap.model_types import config_value, get_model_kind
from promptmap.run_ids import template_hash
from promptmap.secrets import Secrets
from promptmap.storage.base import StorageBackend
from promptmap.tokens import add_tokens, split_usage
from promptmap.types import PromptFile

if TYPE_CHECKING:
    from promptmap.executor.parser_model import PreviousRun

_JSON_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)
_OPT_OUT = frozenset({"false", "none", "no", "off", "0"})
_NON_KEY_CONFIG = frozenset({"cache"})


def exclude_from_cache_key(*keys: str) -> None:
    global _NON_KEY_CONFIG
    _NON_KEY_CONFIG = _NON_KEY_CONFIG | frozenset(keys)


def parse_json_output(raw: str) -> dict | list:
    s = raw.strip()
    if (m := _JSON_FENCE.match(s)): s = m.group(1)
    try: return json.loads(s)
    except json.JSONDecodeError as exc:
        preview = s[:120] + ("..." if len(s) > 120 else "")
        raise ValueError(f"output_format='json' set but response is not valid JSON (at line {exc.lineno}, col {exc.colno}): {exc.msg}\nGot: {preview!r}") from exc


def _files_hash(model_files: list | None) -> str:
    if not model_files: return ""
    d = hashlib.sha256()
    for h in model_files:
        if isinstance(known := getattr(h, "sha256", None), str): d.update(known.encode("ascii")); continue
        try:
            if isinstance(h, (str, Path)): d.update(Path(h).read_bytes())
            else: d.update(h.read()); h.seek(0)
        except Exception: pass
    return d.hexdigest()[:16]


class _ModelAccounting:
    __slots__ = ("rendered", "note", "render_state", "elapsed_ms", "calls", "cache_hits", "approved_hits", "reported_cache", "cache_artifact", "spent_tokens", "cache_spent_tokens")

    def __init__(self) -> None:
        self.rendered: list[str] = []; self.note = ""; self.reported_cache: list[str] = []
        self.render_state = self.cache_artifact = self.spent_tokens = self.cache_spent_tokens = None
        self.elapsed_ms = self.calls = self.cache_hits = self.approved_hits = 0

    @property
    def served_from_cache(self) -> bool: return self.calls > 0 and self.cache_hits == self.calls
    def prompt_text(self) -> str: return f"{self.note}\n" * bool(self.note) + "\n---\n".join(self.rendered)

    def cache_label(self) -> str:
        rep = list(dict.fromkeys(self.reported_cache))
        if rep and rep != ["miss"]: return ", ".join(rep)
        return ("cache_check" if self.approved_hits else "cache") if self.served_from_cache else ", ".join(rep)


class RunContext:
    __slots__ = (
        "run_id", "storage", "llm_call", "rag_call", "promptdata", "promptfiles", "validators",
        "global_instruction", "wrap_refs", "secrets", "cache_check", "blobs", "all_specs", "chat_input",
        "_chat_staged", "outputs", "skipped", "skip_downstream", "_accounting", "_files",
        "_previous_rows", "_previous_failed", "_template_dag", "_llm_sig", "_cfg_json",
    )

    def __init__(
        self, run_id: str, storage: StorageBackend, llm_call: Callable[..., Any],
        rag_call=None, promptdata=None, promptfiles=None, validators=None, global_instruction=None,
        wrap_refs=True, secrets=None, cache_check=None, blobs=None, all_specs=None, chat_input=None,
    ) -> None:
        self.run_id, self.storage, self.llm_call, self.rag_call = run_id, storage, llm_call, rag_call
        self.promptdata, self.promptfiles, self.validators = promptdata, promptfiles, validators
        self.global_instruction, self.wrap_refs, self.cache_check = global_instruction, wrap_refs, cache_check
        self.secrets = Secrets() if secrets is None else secrets
        self.blobs = blobs if blobs is not None else (blob_store_for(storage) or MemoryBlobStore())
        self.all_specs, self.chat_input = {} if all_specs is None else all_specs, {} if chat_input is None else chat_input
        self._chat_staged, self.outputs, self.skipped, self.skip_downstream = {}, {}, set(), set()
        self._accounting, self._files, self._previous_rows, self._previous_failed = {}, {}, {}, set()
        self._template_dag, self._llm_sig, self._cfg_json = None, None, {}

    def _acct(self, name: str) -> _ModelAccounting: return self._accounting.setdefault(name, _ModelAccounting())

    def render(self, spec: ModelSpec, extra_outputs: dict | None = None, primary: bool = True, extra_context: dict | None = None) -> tuple[str, _RenderState]:
        rendered, state = render_prompt(
            spec.source, {**self.outputs, **extra_outputs} if extra_outputs else self.outputs,
            promptdata=self.promptdata, rag_call=self.rag_call, prompt_skipped_models=self.skipped,
            model_name=spec.name, global_instruction=self.global_instruction_for(spec), extra_context=extra_context,
            previous_loader=lambda: self.previous_for(spec), previous_of=self.previous_of,
            wrap_refs=self.wrap_refs_for(spec), no_wrap=tuple(extra_outputs or ()),
            template_context_loader=lambda: self.template_context(spec.name),
        )
        state.extra_outputs = extra_outputs
        acct = self._acct(spec.name)
        acct.rendered.append(rendered)
        if primary: acct.render_state = state
        return rendered, state

    def template_context(self, model: str):
        from promptmap.template_functions import TemplateContext, dag_from_specs
        if self._template_dag is None: self._template_dag = dag_from_specs(self.all_specs)
        return TemplateContext(model=model, specs=self.all_specs, dag=self._template_dag)

    def previous_for(self, spec: ModelSpec) -> PreviousRun | None:
        try:
            row = self._previous_row(spec)
            if row is None and _truthy(config_value(spec, "warm_start", False)):
                if (row := self._previous_row(spec, any_template=True)) is not None:
                    import dataclasses
                    return dataclasses.replace(self._as_previous(spec, row), same_template=False)
            return None if row is None else self._as_previous(spec, row)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("Could not load the previous result of '%s': %s", spec.name, exc)
            return None

    def previous_of(self, name: str) -> PreviousRun | None:
        if (spec := self.all_specs.get(name)) is None: raise ValueError(f"previous_of('{name}') — no model named '{name}'.")
        return self.previous_for(spec)

    def _previous_row(self, spec: ModelSpec, *, any_template: bool = False) -> Any:
        key = (spec.name, any_template)
        if key not in self._previous_rows:
            lookup = getattr(self.storage, "get_previous_result", None)
            row = lookup(spec.name, None if any_template else template_hash(spec.source), self.run_id) if lookup else None
            if row is not None:
                try: ok = row["status"] in (None, "success")
                except (KeyError, IndexError): ok = True
                if not ok: self._previous_failed.add(key); row = None
            self._previous_rows[key] = row
        return self._previous_rows[key]

    def _as_previous(self, spec: ModelSpec, row: Any) -> PreviousRun:
        from promptmap.executor.parser_model import PreviousRun
        out: Any = decode_output(row["llm_output"] or "", self.blobs)
        if isinstance(out, str) and spec.output_format == "json":
            try: out = parse_json_output(out)
            except ValueError: pass
        return PreviousRun(prompt=row["prompt_rendered"] or "", output=out, run_id=row["run_id"])

    async def reusable_previous(self, rendered: str, spec: ModelSpec) -> str | None:
        if self.cache_check is None: return None
        try:
            row = self._previous_row(spec)
            if row is None or row["llm_output_raw"] is None: return None
            previous, raw = self._as_previous(spec, row), row["llm_output_raw"]
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("Could not load the previous result of '%s': %s", spec.name, exc)
            return None
        import inspect
        params = inspect.signature(self.cache_check).parameters
        kw = {k: v for k, v in (("config", spec.config), ("secrets", self.secrets), ("model", spec.name)) if k in params}
        if inspect.iscoroutinefunction(self.cache_check): verdict = await self.cache_check(rendered, previous, **kw)
        else:
            import asyncio
            verdict = await asyncio.get_running_loop().run_in_executor(None, lambda: self.cache_check(rendered, previous, **kw))
            if inspect.isawaitable(verdict): verdict = await verdict
        return raw if verdict else None

    def wrap_refs_for(self, spec: ModelSpec):
        k = get_model_kind(spec.model_type)
        return False if (k is not None and (k.exec_fn is None or not k.accepts_global_instruction)) else self.wrap_refs

    def global_instruction_for(self, spec: ModelSpec) -> str | None:
        if not self.global_instruction: return None
        k = get_model_kind(spec.model_type)
        if (k is not None and not k.accepts_global_instruction) or str(spec.config.get("global_instruction", "")).strip().lower() in _OPT_OUT: return None
        return self.global_instruction

    def chat_turns(self, key: str) -> tuple[dict, ...]:
        return tuple(lookup(key)) if (lookup := getattr(self.storage, "get_chat_turns", None)) is not None else ()

    def chat_input_for(self, key: str, model: str) -> str | None:
        found = self.chat_input.get(key)
        return (self.chat_input.get(model) if found is None and key != model else found) or None

    def stage_chat(self, model: str, key: str, append: list[dict], replace_last: str | None) -> None:
        self._chat_staged.setdefault(model, []).append((key, list(append), replace_last))

    def commit_chat(self, model: str) -> None:
        staged = self._chat_staged.pop(model, [])
        if (commit := getattr(self.storage, "commit_chat_turns", None)) is not None:
            for key, append, replace_last in staged:
                if append or replace_last is not None: commit(key, self.run_id, append, replace_last)

    def discard_chat(self, model: str) -> None: self._chat_staged.pop(model, None)

    def cache_key(self, spec: ModelSpec, rendered: str, files: list | None) -> str:
        id_for = getattr(self.llm_call, "cache_identity_for", None)
        ident = id_for(spec.config) if id_for is not None else getattr(self.llm_call, "cache_identity", None)
        if (cfg_json := self._cfg_json.get(spec.name)) is None:
            cfg_json = self._cfg_json[spec.name] = json.dumps({k: v for k, v in spec.config.items() if k not in _NON_KEY_CONFIG}, sort_keys=True)
        return (f"{ident}\x00" if ident else "") + f"{rendered}\x00{cfg_json}\x00{_files_hash(files)}"

    def try_exact_cache(self, rendered: str, spec: ModelSpec, state: _RenderState | None = None) -> tuple[bool, Any, str]:
        key = self.cache_key(spec, rendered, self.files_for(spec, state))
        if str(spec.config.get("cache", "")).strip().lower() in _OPT_OUT: return False, None, key
        if (get_entry := getattr(self.storage, "get_cached_entry", None)) is not None:
            if (entry := get_entry(key)) is None: return False, None, key
            hit, cached_tokens = entry
        else:
            if (hit := self.storage.get_cached_llm_output(key)) is None: return False, None, key
            lookup = getattr(self.storage, "get_cached_token_usage", None)
            cached_tokens = lookup(key) if lookup is not None else None
        try: value = decode_output(hit, self.blobs, check_blobs=True)
        except FileOutputError: return False, None, key
        acct = self._acct(spec.name)
        acct.calls += 1; acct.cache_hits += 1; acct.cache_artifact = hit if acct.calls == 1 else None
        if state is not None: state.record_call(hit, key, hit=True)
        acct.cache_spent_tokens = add_tokens(acct.cache_spent_tokens, cached_tokens)
        return True, value, key

    async def cached(self, rendered: str, spec: ModelSpec, state: _RenderState | None = None, *, compute: Callable[[], Any], check: bool = False) -> str:
        if state is not None and state.skip_value is not None: return state.skip_value
        is_hit, value, key = self.try_exact_cache(rendered, spec, state)
        if is_hit: return value
        acct = self._acct(spec.name)
        if check and str(spec.config.get("cache", "")).strip().lower() not in _OPT_OUT and getattr(state, "extra_outputs", None) is None:
            if (reused := await self.reusable_previous(rendered, spec)) is not None:
                try: value = decode_output(reused, self.blobs, check_blobs=True)
                except FileOutputError: pass
                else:
                    acct.calls += 1; acct.cache_hits += 1; acct.approved_hits += 1; acct.cache_artifact = reused if acct.calls == 1 else None
                    if state is not None: state.record_call(reused, key, hit=True)
                    return value
        import inspect
        started = time.monotonic()
        result = compute()
        if inspect.isawaitable(result): result = await result
        result, spent = split_usage(result)
        acct.spent_tokens = add_tokens(acct.spent_tokens, spent)
        acct.calls += 1; acct.elapsed_ms += int((time.monotonic() - started) * 1000)
        if contains_files(result): persist_files(result, self.blobs)
        raw = encode_output(result)
        acct.cache_artifact = raw if acct.calls == 1 else None
        if state is not None: state.record_call(raw, key, hit=False)
        return result

    async def call_llm(self, rendered: str, spec: ModelSpec, state: _RenderState | None = None) -> str:
        return await self.cached(rendered, spec, state, compute=lambda: self._invoke_llm(rendered, spec, state), check=True)

    async def call_llm_messages(self, messages: list[dict], spec: ModelSpec, state: _RenderState | None = None) -> str:
        from promptmap.chat_messages import flatten_messages
        return await self.cached("\x00chat\x00" + json.dumps(messages, sort_keys=True, ensure_ascii=False), spec, state, compute=lambda: self._invoke_llm(flatten_messages(messages), spec, state, messages=messages))

    async def _invoke_llm(self, rendered: str, spec: ModelSpec, state: _RenderState | None = None, messages: list[dict] | None = None) -> str:
        import inspect
        if self._llm_sig is None:
            try: params = frozenset(inspect.signature(self.llm_call).parameters)
            except (TypeError, ValueError): params = frozenset()
            self._llm_sig = (params, inspect.iscoroutinefunction(self.llm_call))
        params, is_coro = self._llm_sig
        kw: dict = {}
        if messages is not None and "messages" in params: kw["messages"] = messages
        if (files := self.files_for(spec, state)) and "files" in params: kw["files"] = files
        if "config" in params: kw["config"] = spec.config
        if "secrets" in params: kw["secrets"] = self.secrets
        if is_coro: return await self.llm_call(rendered, **kw)
        import asyncio
        out = await asyncio.get_running_loop().run_in_executor(None, lambda: self.llm_call(rendered, **kw))
        return await out if inspect.isawaitable(out) else out

    def files_for(self, spec: ModelSpec, state: _RenderState | None = None) -> list | None:
        if not spec.promptfiles_used: return None
        overlay = getattr(state, "extra_outputs", None)
        if overlay is None and spec.name in self._files: return self._files[spec.name]
        outputs = {**self.outputs, **overlay} if overlay else self.outputs
        opened: list = []
        for name in spec.promptfiles_used:
            if (up := split_model_path(name, outputs)) is not None and up[0] != spec.name:
                val = select_path(outputs[up[0]], up[1], name)
                found = [f for _, f in iter_files(val)]
                if not found and val not in ([], {}):
                    raise ValueError(f"Model '{spec.name}' attaches promptfile '{name}', but model '{up[0]}' produced no files there.")
                opened.extend(f.open() for f in found)
            elif self.promptfiles:
                if name not in self.promptfiles:
                    raise ValueError(f"Model '{spec.name}' declares promptfile '{name}' in config but it was not provided. Pass it via --promptfile {name}=path or the promptfiles= argument.")
                h = self.promptfiles[name]
                opened.append(open(h, "rb") if isinstance(h, (str, Path)) else h)
        result = opened or None
        if overlay is None: self._files[spec.name] = result
        return result

    def report_cache(self, name: str, verdict: str) -> None:
        if verdict: self._acct(name).reported_cache.append(str(verdict))


def _truthy(value: Any) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"} if isinstance(value, str) else bool(value)
