"""Lazy re-exports for promptmap.executor."""

from __future__ import annotations

_EXPORTS = {
    "execute_model": "promptmap.executor.executor",
    "execute_run": "promptmap.executor.executor",
    "ModelRunResult": "promptmap.executor.executor",
    "RunContext": "promptmap.executor.run_context",
    "parse_json_output": "promptmap.executor.run_context",
    "LLM": "promptmap.executor.builtin_kinds",
    "TEMPLATE": "promptmap.executor.builtin_kinds",
    "AGENT": "promptmap.executor.builtin_kinds",
    "CyclicDependencyError": "promptmap.executor.graph",
    "UnknownModelError": "promptmap.executor.graph",
    "build_dag": "promptmap.executor.graph",
    "build_models_from_dict": "promptmap.executor.graph",
    "build_spec": "promptmap.executor.graph",
    "get_dag_promptdata": "promptmap.executor.graph",
    "get_dag_promptfiles": "promptmap.executor.graph",
    "load_models": "promptmap.executor.graph",
    "render_prompt": "promptmap.executor.parser_model",
    "_RenderState": "promptmap.executor.parser_model",
    "detect_used_promptdata": "promptmap.executor.parser_initial",
    "extract_dependencies": "promptmap.executor.parser_initial",
    "parse_model_config": "promptmap.executor.parser_initial",
    "ModelSpec": "promptmap.model_spec",
    "ModelKind": "promptmap.model_types",
    "ModelCall": "promptmap.model_types",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    val = getattr(importlib.import_module(mod_name), name)
    globals()[name] = val
    return val
