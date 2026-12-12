"""Run-scoped credentials that never leak into templates, caches, storage, or reprs."""

from __future__ import annotations

import contextvars
import os
from typing import Iterable, Iterator, Mapping


class MissingSecretsError(ValueError):
    pass


class Secrets(Mapping[str, str]):
    def __init__(self, values: Mapping[str, str] | None = None):
        self._values = {k: v for k, v in (values or {}).items() if v}

    def __getitem__(self, k: str) -> str:
        try:
            return self._values[k]
        except KeyError:
            raise KeyError(f"secret {k!r} was not passed to this run (secrets={{...}} / --secret {k})") from None

    def __iter__(self) -> Iterator[str]: return iter(self._values)
    def __len__(self) -> int: return len(self._values)
    def __repr__(self) -> str: return f"Secrets({sorted(self._values)})"
    __str__ = __repr__
    def __reduce__(self): raise TypeError("Secrets cannot be pickled")


def parse_secret_flags(specs: Iterable[str], environ: Mapping[str, str] | None = None) -> Secrets:
    environ = os.environ if environ is None else environ
    values: dict[str, str] = {}
    for spec in specs:
        name, sep, value = spec.partition("=")
        name = name.strip()
        if not name:
            raise ValueError("--secret takes NAME=VALUE or NAME, got an empty name")
        if not sep:
            value = environ.get(name, "")
            if not value:
                raise ValueError(f"--secret {name}: environment variable {name} is not set (pass --secret {name}=VALUE, or set it)")
        values[name] = value
    return Secrets(values)


current: "contextvars.ContextVar[Secrets]" = contextvars.ContextVar("promptmap_secrets")


def current_secrets() -> Secrets:
    return current.get(Secrets())
