"""Template rendering — regex fast-path for simple templates + cached Jinja2."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Callable, Collection

from promptmap.files import contains_files

_EXPR_RE = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)
_FAST_CONFIG = re.compile(r"^\s*config\(.*\)\s*$", re.DOTALL)
_FAST_REF = re.compile(r"""^\s*ref\(\s*(['"])([^'"]+)\1\s*\)\s*$""")
_FAST_PD = re.compile(r"""^\s*promptdata\(\s*(['"])([^'"]+)\1\s*\)(?:\s+or\s+(['"])([^'"]*)\3)?\s*$""")
_RENDER_ENV = None


class _ModelContext:
    __slots__ = ("name",)
    def __init__(self, name: str = "") -> None: self.name = name


def __getattr__(name: str):
    if name == "PreviousRun":
        from dataclasses import dataclass
        @dataclass(frozen=True)
        class PreviousRun:
            prompt: str; output: Any; run_id: str = ""; same_template: bool = True
            def __str__(self) -> str: return str(self.output)
        globals()["PreviousRun"] = PreviousRun
        return PreviousRun
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _NoPrevious:
    __slots__ = ()
    def __bool__(self) -> bool: return False
    def __str__(self) -> str: return ""
    __html__ = __str__
    def __repr__(self) -> str: return "NO_PREVIOUS"
    def __getattr__(self, name: str) -> "_NoPrevious":
        if name.startswith("__"): raise AttributeError(name)
        return self
    def __getitem__(self, key: Any) -> "_NoPrevious": return self
    def __iter__(self): return iter(())
    def __len__(self) -> int: return 0
    def __eq__(self, o: object) -> bool: return o is None or isinstance(o, _NoPrevious) or o == ""
    def __hash__(self) -> int: return 0


NO_PREVIOUS = _NoPrevious()


class _RenderState:
    __slots__ = ("skip_value", "skip_downstream", "extra_outputs", "calls", "cache_hits", "cache_artifact", "cache_key")

    def __init__(self) -> None:
        self.skip_value = self.extra_outputs = self.cache_artifact = self.cache_key = None
        self.skip_downstream, self.calls, self.cache_hits = False, 0, 0

    def record_call(self, raw: str, key: str, hit: bool) -> None:
        self.calls += 1; self.cache_hits += hit
        self.cache_artifact, self.cache_key = (raw, key) if self.calls == 1 else (None, None)


class RefText(str):
    wrapped: str
    def __new__(cls, value: str, wrapped: str) -> "RefText":
        obj = super().__new__(cls, value); obj.wrapped = wrapped; return obj


def _finalize(v: Any) -> Any: return v.wrapped if isinstance(v, RefText) else v


def _wrap_ref(wrap_refs, name: str, value: str) -> str:
    return f"{wrap_refs(name, True)}\n{value}\n{wrap_refs(name, False)}" if callable(wrap_refs) else f"[{name}]\n{value}\n[/{name}]"


def _get_env():
    global _RENDER_ENV
    if _RENDER_ENV is None:
        from jinja2 import Environment, StrictUndefined
        _RENDER_ENV = Environment(keep_trailing_newline=True, undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, finalize=_finalize)
    return _RENDER_ENV


@lru_cache(maxsize=2048)
def _compile_template(source: str): return _get_env().from_string(source)


@lru_cache(maxsize=256)
def _global_uses_prompt(source: str) -> bool:
    from jinja2 import meta
    return "prompt" in meta.find_undeclared_variables(_get_env().parse(source))


def _fast_render(source: str, ref_fn: Callable[[str], Any], pd: dict, model_name: str) -> str | None:
    if "{%" in source or "{#" in source or "{{-" in source or "-}}" in source: return None
    if "{{" not in source: return source
    out, pos = [], 0
    for m in _EXPR_RE.finditer(source):
        expr = m.group(1)
        if "{{" in expr or "}}" in expr: return None
        out.append(source[pos:m.start()])
        if _FAST_CONFIG.match(expr): pass
        elif (rm := _FAST_REF.match(expr)): out.append(str(_finalize(ref_fn(rm.group(2)))))
        elif (pm := _FAST_PD.match(expr)):
            val = pd.get(pm.group(2))
            if pm.group(3) is not None: val = val if val else pm.group(4)
            out.append(str(val))
        elif expr.strip() == "model.name": out.append(model_name)
        else: return None
        pos = m.end()
    tail = source[pos:]
    if "{{" in tail or "}}" in tail: return None
    out.append(tail)
    return "".join(out)


def render_prompt(
    template_source: str, model_outputs: dict[str, str], promptdata: dict | None = None,
    rag_call=None, prompt_skipped_models=None, model_name: str = "", global_instruction: str | None = None,
    extra_context: dict | None = None, previous=None, previous_of=None, wrap_refs=None,
    no_wrap: "Collection[str]" = (), template_context=None, *, previous_loader=None, template_context_loader=None,
) -> "tuple[str, _RenderState]":
    _pd, state = promptdata or {}, _RenderState()

    def ref(path: str) -> Any:
        if "." in path or "[" in path:
            from promptmap import jsonpath
            name, steps = jsonpath.parse(path)
        else: name, steps = path, ()
        if name not in model_outputs:
            raise ValueError(f"ref('{path}') — model '{name}' has no output yet. This is likely a missing dependency or execution-order bug.")
        if steps:
            from promptmap import jsonpath
            val = jsonpath.resolve(model_outputs[name], steps, f"ref('{path}')")
        else: val = model_outputs[name]
        return RefText(val, _wrap_ref(wrap_refs, path, val)) if (wrap_refs and isinstance(val, str) and not steps and name not in no_wrap) else val

    if not global_instruction and (fast := _fast_render(template_source, ref, _pd, model_name)) is not None:
        return fast, state

    full_src = template_source + (global_instruction or "")
    def return_list_RAG_results(*args) -> list[str]:
        if rag_call is None: raise RuntimeError("return_list_RAG_results() called but no rag_call was provided to render_prompt.")
        return rag_call(*args)

    if previous is None and previous_loader is not None and "previous" in full_src: previous = previous_loader()
    extra_fns: dict[str, Any] = {}
    if "(" in full_src:
        from promptmap.template_functions import TemplateContext, bound_functions, known_template_functions
        if any(fn in full_src for fn in known_template_functions()):
            extra_fns.update(bound_functions(template_context or (template_context_loader() if template_context_loader else TemplateContext(model=model_name))))
        if "rag_" in full_src:
            from promptmap.rag import template_functions as rag_tf
            extra_fns.update(rag_tf(full_src))

    ctx: dict = {
        "ref": ref, "promptdata": _pd.get, "return_list_RAG_results": return_list_RAG_results,
        "was_skipped": lambda m: m in (prompt_skipped_models or ()), "config": lambda **_: "",
        "model": _ModelContext(name=model_name), "previous": NO_PREVIOUS if previous is None else previous,
        "previous_of": (lambda n: NO_PREVIOUS if (f := (previous_of(n) if previous_of else None)) is None else f),
        **extra_fns, **(extra_context or {}),
    }

    def skip_and_set_to_value(value) -> str:
        if contains_files(value): state.skip_value = value; return str(value)
        state.skip_value = _compile_template(str(value)).render(**{**ctx, "skip_and_set_to_value": lambda nested="": str(nested)})
        return state.skip_value

    def skip_this_and_downstream(value="") -> str:
        state.skip_value = _compile_template(str(value)).render(**{**ctx, "skip_this_and_downstream": lambda nested="": str(nested)})
        state.skip_downstream = True
        return state.skip_value

    ctx["skip_and_set_to_value"], ctx["skip_this_and_downstream"] = skip_and_set_to_value, skip_this_and_downstream
    rendered = _compile_template(template_source).render(**ctx)
    if global_instruction and state.skip_value is None:
        def _ref_unavail(name: str = "") -> str:
            raise ValueError(f"ref('{name}') is not available in a global instruction. Use promptdata() for values that vary between runs.")
        rg = _compile_template(global_instruction).render(**{**ctx, "ref": _ref_unavail, "prompt": rendered})
        if rg.strip():
            rendered = rg if _global_uses_prompt(global_instruction) else rg.rstrip("\n") + "\n\n" + rendered
    return rendered, state
