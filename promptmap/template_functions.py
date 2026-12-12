"""Template functions — custom Jinja functions callable from every template."""

from __future__ import annotations

import importlib.util
import logging
import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Mapping

if TYPE_CHECKING:
    from promptmap.executor.graph import DAG
    from promptmap.model_spec import ModelSpec

TemplateFn = Callable[..., Any]
ENTRY_POINT_GROUP = "promptmap.template_functions"
PROJECT_FILE = "jinja_template_functions.py"
RESERVED_NAMES = frozenset({
    "ref", "promptdata", "config", "model", "previous", "previous_of", "each", "prompt",
    "was_skipped", "skip_and_set_to_value", "skip_this_and_downstream", "return_list_RAG_results",
})

_REGISTRY: dict[str, TemplateFn] = {}
_plugins_loaded = False
_builtins_loaded = False
_loaded_files: set[str] = set()
_NAME = re.compile(r"^[A-Za-z_]\w*$")
_CONFIG_CALL = re.compile(r"\{\{-?\s*config\s*\(.*?\)\s*-?\}\}", re.DOTALL)


@dataclass(frozen=True)
class TemplateContext:
    model: str = ""
    specs: Mapping[str, "ModelSpec"] = field(default_factory=dict)
    dag: "DAG | None" = None

    def __post_init__(self) -> None:
        if self.dag is None:
            object.__setattr__(self, "dag", dag_from_specs(self.specs))

    def source(self, name: str) -> str:
        spec = self.specs.get(name)
        return spec.source if spec else ""

    def body_lines(self, name: str, n: int) -> list[str]:
        if n <= 0:
            return []
        text = _CONFIG_CALL.sub("", self.source(name))
        return [line.strip() for line in text.splitlines() if line.strip()][:n]


def dag_from_specs(specs: Mapping[str, "ModelSpec"]) -> "DAG":
    from promptmap.executor.graph import DAG

    dag = DAG()
    dag.add_nodes_from(sorted(specs))
    for name in sorted(specs):
        for dep in sorted(specs[name].depends_on):
            if dep in specs:
                dag.add_edge(dep, name)
    return dag


def _ensure_builtins() -> None:
    global _builtins_loaded
    if not _builtins_loaded:
        _builtins_loaded = True
        import promptmap.org_outline  # noqa: F401


def load_plugins() -> None:
    global _plugins_loaded
    _ensure_builtins()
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
            logging.getLogger("promptmap").exception("promptmap template-function plugin %r failed to load", ep.name)


def register_template_function(name: str, fn: TemplateFn) -> TemplateFn:
    if not _NAME.match(name):
        raise ValueError(f"Template function name {name!r} must be a valid Python identifier.")
    if name in RESERVED_NAMES or name.startswith("rag_"):
        raise ValueError(f"Template function name {name!r} is reserved by promptmap.")
    _REGISTRY[name] = fn
    return fn


def template_function(name: str):
    def decorator(fn: TemplateFn) -> TemplateFn:
        return register_template_function(name, fn)
    return decorator


def get_template_function(name: str) -> TemplateFn | None:
    load_plugins()
    return _REGISTRY.get(name)


def known_template_functions() -> set[str]:
    load_plugins()
    return set(_REGISTRY)


def bound_functions(ctx: TemplateContext) -> dict[str, Callable[..., Any]]:
    load_plugins()
    return {name: (lambda *a, _fn=fn, **kw: _fn(ctx, *a, **kw)) for name, fn in _REGISTRY.items()}


def config_stubs() -> dict[str, Callable[..., str]]:
    load_plugins()
    return {name: (lambda *a, **kw: "") for name in _REGISTRY}


def load_project_file(map_dir: str) -> None:
    candidate = os.path.join(os.path.dirname(os.path.normpath(map_dir)), PROJECT_FILE)
    resolved = os.path.realpath(candidate)
    if resolved in _loaded_files or not os.path.isfile(resolved):
        return
    _loaded_files.add(resolved)
    try:
        spec = importlib.util.spec_from_file_location("_promptmap_user_template_functions", resolved)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:
        logging.getLogger("promptmap").exception("Failed to import %s", resolved)
