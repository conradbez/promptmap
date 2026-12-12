"""Model-kind registry and ModelCall execution handle (zero dataclasses/logging at import)."""

from __future__ import annotations

import contextvars
import os
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from promptmap.secrets import Secrets

if TYPE_CHECKING:
    from typing import Iterable, Mapping
    from promptmap.executor.parser_model import PreviousRun
    from promptmap.model_spec import ModelSpec

_UNSET = object()
_NOOP_CACHE = lambda verdict: None
_NOOP_STAGE = lambda append, replace_last: None


class ModelCall:
    __slots__ = (
        "spec", "outputs", "llm", "compute", "secrets", "previous", "report_cache",
        "promptfiles", "chat_turns", "chat_input", "llm_messages", "stage_chat", "_previous_loader",
    )

    def __init__(
        self, spec: "ModelSpec", outputs: dict[str, Any], llm: Callable[[str], Awaitable[str]],
        compute: Callable[..., Awaitable[Any]], secrets: Secrets | None = None,
        previous: Any = _UNSET, report_cache: Callable[[str], None] = _NOOP_CACHE,
        promptfiles: "Mapping[str, Any] | None" = None, chat_turns: "tuple[dict, ...]" = (),
        chat_input: str | None = None, llm_messages: Any = None,
        stage_chat: Callable = _NOOP_STAGE, _previous_loader: Any = None,
    ) -> None:
        self.spec, self.outputs, self.llm, self.compute = spec, outputs, llm, compute
        self.secrets = Secrets() if secrets is None else secrets
        self.previous, self.report_cache = previous, report_cache
        self.promptfiles = {} if promptfiles is None else promptfiles
        self.chat_turns, self.chat_input, self.llm_messages = chat_turns, chat_input, llm_messages
        self.stage_chat, self._previous_loader = stage_chat, _previous_loader

    def __getattribute__(self, name: str):
        val = object.__getattribute__(self, name)
        if name == "previous" and val is _UNSET:
            loader = object.__getattribute__(self, "_previous_loader")
            val = loader() if loader is not None else None
            object.__setattr__(self, "previous", val)
        return val

    def _replace(self, **changes: Any) -> "ModelCall":
        kw = {k: object.__getattribute__(self, k) for k in self.__slots__}
        kw.update(changes)
        return ModelCall(**kw)


progress_listener: "contextvars.ContextVar[Callable[[str, int, int], None] | None]" = (
    contextvars.ContextVar("promptmap_progress_listener", default=None)
)


def report_progress(model_name: str, step: int, total: int = 0) -> None:
    if (listener := progress_listener.get()) is not None:
        try:
            listener(model_name, step, total)
        except Exception:
            import logging
            logging.getLogger(__name__).debug("progress listener failed", exc_info=True)


ExecFn = Callable[[str, ModelCall], Any]


class ModelKind:
    __slots__ = ("name", "exec_fn", "config_keys", "accepts_global_instruction", "required_secrets", "config_defaults", "chat")

    def __init__(
        self, name: str, exec_fn: ExecFn | None = None, config_keys: frozenset[str] = frozenset(),
        accepts_global_instruction: bool = True, required_secrets: frozenset[str] = frozenset(),
        config_defaults: dict[str, Any] | None = None, chat: bool = False,
    ) -> None:
        self.name, self.exec_fn = name, exec_fn
        self.config_keys = frozenset(config_keys)
        self.accepts_global_instruction = accepts_global_instruction
        self.required_secrets = frozenset(required_secrets)
        self.config_defaults = {} if config_defaults is None else dict(config_defaults)
        self.chat = chat

    def __repr__(self) -> str:
        return f"ModelKind(name={self.name!r}, chat={self.chat!r})"


DEFAULT_MODEL_TYPE = ""
ENTRY_POINT_GROUP = "promptmap.model_kinds"
_REGISTRY: dict[str, ModelKind] = {}
_builtins_loaded = False
_plugins_loaded = False


def _ensure_builtins() -> None:
    global _builtins_loaded
    if not _builtins_loaded:
        _builtins_loaded = True
        import promptmap.executor.builtin_kinds  # noqa: F401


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
            import logging
            logging.getLogger("promptmap").exception("promptmap plugin %r failed to load", ep.name)


def register_model_kind(kind: ModelKind) -> ModelKind:
    _REGISTRY[kind.name] = kind
    return kind


def model_kind(name: str, *, config_keys=None, accepts_global_instruction: bool = True, secrets=None):
    def decorator(fn: ExecFn) -> ExecFn:
        register_model_kind(ModelKind(
            name=name, exec_fn=fn, config_keys=frozenset(config_keys or ()),
            accepts_global_instruction=accepts_global_instruction, required_secrets=frozenset(secrets or ()),
        ))
        return fn
    return decorator


def config_value(spec: "ModelSpec", key: str, default: Any = None) -> Any:
    if key in spec.config:
        return spec.config[key]
    kind = get_model_kind(spec.model_type)
    return kind.config_defaults[key] if (kind is not None and key in kind.config_defaults) else default


def get_model_kind(name: str) -> ModelKind | None:
    _ensure_builtins()
    if (found := _REGISTRY.get(name)) is not None:
        return found
    load_plugins()
    return _REGISTRY.get(name)


def known_model_kinds() -> set[str]:
    load_plugins()
    return {name for name in _REGISTRY if name != DEFAULT_MODEL_TYPE}


def missing_secrets(specs: "Iterable[ModelSpec]", secrets: "Mapping[str, str]") -> dict[str, set[str]]:
    missing: dict[str, set[str]] = {}
    for spec in specs:
        kind = get_model_kind(spec.model_type)
        for name in (kind.required_secrets if kind is not None else ()):
            if name not in secrets:
                missing.setdefault(name, set()).add(spec.model_type)
    return missing


def registered_config_keys(*, load: bool = True) -> set[str]:
    if load:
        load_plugins()
    else:
        _ensure_builtins()
    keys: set[str] = set()
    for kind in _REGISTRY.values():
        keys.update(kind.config_keys)
    return keys
