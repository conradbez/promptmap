"""Paths into model outputs: ``parts.items[0]``, ``sections[*][*]``."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from promptmap.files import Dir, Output

WILDCARD = "*"
_PATH = re.compile(r"^(\w+)((?:\.\w+|\[\d+\]|\[\*\])*)$")
_STEP = re.compile(r"\.(\w+)|\[(\d+|\*)\]")


@lru_cache(maxsize=1024)
def _parse_cached(path: str) -> tuple[str, tuple[str | int, ...]]:
    m = _PATH.match(path.strip())
    if m is None:
        raise ValueError(f"'{path}' is not a valid path. Use model.key, model[0] or model[*].")
    steps = tuple(k if k else (WILDCARD if i == WILDCARD else int(i)) for k, i in _STEP.findall(m.group(2)))
    return m.group(1), steps


def parse(path: str) -> tuple[str, list[str | int]]:
    name, steps = _parse_cached(path)
    return name, list(steps)


def resolve(value: Any, steps: list[str | int], label: str) -> Any:
    if not steps:
        return value
    values, fanned = [value], False
    for step in steps:
        if step == WILDCARD:
            fanned = True
            values = [item for v in values for item in _elements(v, label)]
        else:
            values = [_step(v, step, label) for v in values]
    return values if fanned else values[0]


def resolve_each(value: Any, name: str, steps: list[str | int], label: str) -> list[dict]:
    if WILDCARD not in steps:
        steps = [*steps, WILDCARD]
    rows = [(value, [], [], None)]
    for step in steps:
        nxt = []
        for v, trail, indices, _ in rows:
            if step == WILDCARD:
                for i, item in enumerate(_elements(v, label)):
                    nxt.append((item, [*trail, i], [*indices, i], v))
            else:
                nxt.append((_step(v, step, label), [*trail, step], indices, v))
        rows = nxt
    spell = lambda st: "".join(f"[{s}]" if isinstance(s, int) else f".{s}" for s in st)
    return [{"value": v, "index": n, "indices": idx, "path": name + spell(tr), "parent": par} for n, (v, tr, idx, par) in enumerate(rows)]


def as_items(value: Any) -> list | None:
    return value if isinstance(value, list) else (value.files() if isinstance(value, Dir) else None)


def describe(value: Any) -> str:
    if isinstance(value, dict):
        return f"a dict with keys {sorted(value)}"
    return f"a list of {len(value)}" if isinstance(value, list) else f"a {type(value).__name__}"


def _elements(value: Any, label: str) -> list:
    items = as_items(value)
    if items is None:
        raise ValueError(f"{label}: [*] expects a list, got {describe(value)}.")
    return items


def _step(value: Any, step: str | int, label: str) -> Any:
    if isinstance(step, str) and step.isdigit() and isinstance(value, list):
        step = int(step)
    if isinstance(step, int) and isinstance(value, list) and step < len(value):
        return value[step]
    if isinstance(value, dict) and step in value:
        return value[step]
    if isinstance(value, Output) and step in value.files:
        return value.files[step]
    if isinstance(value, Dir) and step in value.entries:
        return value.entries[step]
    raise ValueError(f"{label}: {f'[{step}]' if isinstance(step, int) else f'.{step}'} not found in {describe(value)}.")
