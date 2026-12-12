"""Global instruction resolution (global.prompt or run argument)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

GLOBAL_INSTRUCTION_FILENAME = "global.prompt"


def resolve_global_instruction(map_dir: str) -> str | None:
    candidate = os.path.join(os.path.dirname(map_dir), GLOBAL_INSTRUCTION_FILENAME)
    return Path(candidate).read_text(encoding="utf-8") if os.path.isfile(candidate) else None


def coerce_global_instruction(value: "str | Callable[[], str] | None") -> str | None:
    if callable(value):
        value = value()
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"global_instruction must be a string, a callable returning a string, or None — got {type(value).__name__}.")
    return value or None
