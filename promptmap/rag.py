"""RAG backends — named retrieval functions (``rag_<name>()``) and legacy ``rag.py::do_RAG``."""

from __future__ import annotations

import importlib.util
import os
import re
from typing import Any, Callable

RagFn = Callable[..., Any]
TEMPLATE_PREFIX = "rag_"
ENTRY_POINT_GROUP = "promptmap.rag_kinds"

_REGISTRY: dict[str, RagFn] = {}
_plugins_loaded = False
_NAME = re.compile(r"^[A-Za-z_]\w*$")
_CALL_PATTERN = re.compile(r"\brag_(\w+)\s*\(")


def load_plugins() -> None:
    global _plugins_loaded
    if _plugins_loaded or os.environ.get("PROMPTMAP_DISABLE_PLUGINS"):
        return
    _plugins_loaded = True
    from importlib.metadata import entry_points

    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            obj = ep.load()
            if callable(obj):
                obj()
        except Exception:
            import logging
            logging.getLogger("promptmap").exception("promptmap RAG plugin %r failed to load", ep.name)


def register_rag_kind(name: str, fn: RagFn) -> RagFn:
    if not _NAME.match(name):
        raise ValueError(f"RAG name {name!r} must be a valid Python identifier.")
    _REGISTRY[name] = fn
    return fn


def rag_kind(name: str):
    return lambda fn: register_rag_kind(name, fn)


def get_rag_kind(name: str) -> RagFn | None:
    load_plugins()
    return _REGISTRY.get(name)


def known_rag_kinds() -> set[str]:
    load_plugins()
    return set(_REGISTRY)


def _as_list(result: Any) -> list:
    return [False] if (result is False or result is None) else ([result] if isinstance(result, str) else list(result))


def template_functions(template_source: str = "") -> dict[str, Callable[..., list]]:
    load_plugins()
    fns = {TEMPLATE_PREFIX + n: (lambda *a, _fn=fn, **kw: _as_list(_fn(*a, **kw))) for n, fn in _REGISTRY.items()}
    for name in _CALL_PATTERN.findall(template_source):
        fns.setdefault(TEMPLATE_PREFIX + name, lambda *a, _n=name, **kw: _unregistered(_n))
    return fns


def _unregistered(name: str):
    raise NameError(
        f"rag_{name}() is not a registered RAG. Known RAGs: {', '.join(sorted(known_rag_kinds())) or '(none)'}. "
        f"Register it with @promptmap.rag_kind('{name}') in rag.py, or install a package that provides it."
    )


def resolve_rag_call(map_dir: str) -> Callable[..., list[str]]:
    candidate = os.path.join(os.path.dirname(map_dir), "rag.py")
    if os.path.isfile(candidate):
        spec = importlib.util.spec_from_file_location("_promptmap_user_rag", candidate)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "do_RAG"):
            return lambda *args, _fn=mod.do_RAG: _as_list(_fn(*args))

    def _missing(*args) -> list[str]:
        raise RuntimeError(
            "return_list_RAG_results() was called but no do_RAG was found.\n"
            "Define 'do_RAG(*args) -> list[str] | str' in rag.py (alongside your map/ directory), "
            "or register a named RAG with @promptmap.rag_kind('name') and call rag_name(...)."
        )

    return _missing
