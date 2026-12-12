"""Content hashes identifying templates, maps, and runs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from promptmap.model_spec import ModelSpec

_TEST_FILE_SUFFIXES = (".testprompt", ".yml", ".yaml")


def template_hash(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def _update(digest: Any, *parts: str) -> None:
    for part in parts:
        data = part.encode()
        digest.update(len(data).to_bytes(8, "big") + data)


def map_hash(models: Iterable[ModelSpec], map_dir: str | Path | None = None, global_instruction: str | None = None) -> str:
    digest = hashlib.sha256()
    for spec in sorted(models, key=lambda s: s.name):
        _update(digest, "model", spec.name, template_hash(spec.source))
    _update(digest, "global", global_instruction or "")
    if map_dir is not None and os.path.isdir(map_dir):
        root = str(map_dir)
        found: list[tuple[str, str]] = []
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if fn.endswith(_TEST_FILE_SUFFIXES):
                    full = os.path.join(dp, fn)
                    rel = os.path.relpath(full, root).replace(os.sep, "/")
                    found.append((rel, full))
        for rel, full in sorted(found):
            with open(full, "rb") as fh:
                _update(digest, "test", rel, hashlib.sha256(fh.read()).hexdigest())
    return digest.hexdigest()


def run_hash(map_id: str, models: Iterable[ModelSpec], promptdata: Mapping[str, Any] | None = None, promptfiles: Mapping[str, Any] | None = None) -> str:
    digest = hashlib.sha256()
    _update(digest, "map", map_id)
    for spec in sorted(models, key=lambda s: s.name):
        _update(digest, "model", spec.name, template_hash(spec.source))
    _update(digest, "promptdata", json.dumps(promptdata or {}, sort_keys=True, default=str))
    for name in sorted(promptfiles or {}):
        _update(digest, "promptfile", name, _file_hash(promptfiles[name]))
    return digest.hexdigest()


def record_run_ids(
    storage: Any, run_id: str, all_models: Iterable[ModelSpec], run_models: Iterable[ModelSpec],
    map_dir: str | Path | None = None, global_instruction: str | None = None,
    promptdata: Mapping[str, Any] | None = None, promptfiles: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    map_id = map_hash(all_models, map_dir, global_instruction)
    run_id_hash = run_hash(map_id, run_models, promptdata, promptfiles)
    if (record := getattr(storage, "record_run_ids", None)) is not None:
        record(run_id, map_hash=map_id, run_hash=run_id_hash)
    return map_id, run_id_hash


def _file_hash(handle: Any) -> str:
    if isinstance(handle, (str, Path)):
        return hashlib.sha256(Path(handle).read_bytes()).hexdigest()
    if isinstance(known := getattr(handle, "sha256", None), str):
        return known
    try:
        pos = handle.tell()
        data = handle.read()
        handle.seek(pos)
    except Exception:
        return repr(handle)
    return hashlib.sha256(data if isinstance(data, bytes) else str(data).encode()).hexdigest()
