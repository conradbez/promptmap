"""Shared type aliases for the promptmap public API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import IO, Union

PromptFile = Union[str, "os.PathLike[str]", "IO[bytes]"]


@dataclass(slots=True)
class PromptModelsDict:
    models: dict[str, str]
