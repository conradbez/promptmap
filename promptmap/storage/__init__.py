"""Storage backends for promptmap runtime state and caching (lazy exports)."""

from __future__ import annotations

_EXPORTS = {
    "StorageBackend": "promptmap.storage.base",
    "MemoryStorageBackend": "promptmap.storage.memory",
    "SQLiteStorageBackend": "promptmap.storage.sqlite",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if (mod := _EXPORTS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    val = getattr(importlib.import_module(mod), name)
    globals()[name] = val
    return val
