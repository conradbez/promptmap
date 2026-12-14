"""Canonical hashing, defined once.

Everything that decides "did this change?" goes through :func:`digest`, so two
values that mean the same thing (dict order, tuple vs list) hash the same and
volatile metadata never gets in by accident: callers pass only content.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

# Never part of a workspace manifest: runtime state, VCS data, caches.
WORKSPACE_EXCLUDES = (
    ".promptmap",
    ".git",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".venv",
    ".mypy_cache",
    ".ruff_cache",
)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def digest(value: Any) -> str:
    if isinstance(value, bytes):
        data = value
    elif isinstance(value, str):
        data = value.encode()
    else:
        data = canonical(value).encode()
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _excluded(rel: str) -> bool:
    return any(part in WORKSPACE_EXCLUDES for part in rel.split("/"))


def snapshot(root: Path) -> dict[str, str]:
    """relpath -> sha256 for every regular file under *root* (no symlink following)."""
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root)
        rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")
        dirnames[:] = sorted(d for d in dirnames if d not in WORKSPACE_EXCLUDES)
        for name in sorted(filenames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if _excluded(rel):
                continue
            p = Path(dirpath) / name
            if p.is_symlink():
                out[rel] = "symlink:" + digest(os.readlink(p))
            elif p.is_file():
                out[rel] = file_digest(p)
    return out


def matches(rel: str, globs: Iterable[str]) -> bool:
    for g in globs:
        if fnmatch.fnmatchcase(rel, g):
            return True
        # "app/**" also covers "app/x.py" for fnmatch's single-level "*"
        if g.endswith("/**") and (rel == g[:-3] or rel.startswith(g[:-2])):
            return True
    return False


def scoped(snap: dict[str, str], globs: Iterable[str]) -> dict[str, str]:
    globs = list(globs)
    return {k: v for k, v in snap.items() if matches(k, globs)}


def diff(before: dict[str, str], after: dict[str, str]) -> list[str]:
    keys = set(before) | set(after)
    return sorted(k for k in keys if before.get(k) != after.get(k))
