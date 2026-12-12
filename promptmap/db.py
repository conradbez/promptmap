"""Default SQLite storage accessors used by the CLI and docs code."""

from __future__ import annotations

from promptmap.storage.sqlite import SQLiteStorageBackend, StaleDatabaseError

_DEFAULT_BACKEND = SQLiteStorageBackend()


def backend() -> SQLiteStorageBackend:
    return _DEFAULT_BACKEND


def clear_cache(models: list[str] | None = None, previous: bool = False) -> int:
    from promptmap import agent_step_cache

    agent_step_cache.clear(models)
    return _DEFAULT_BACKEND.clear_cache(models, previous)


def __getattr__(name: str):
    if hasattr(_DEFAULT_BACKEND, name):
        return getattr(_DEFAULT_BACKEND, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
