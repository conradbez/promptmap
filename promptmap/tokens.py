"""Token usage wrapper returned by llm_call."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class LLMResult:
    output: Any
    spent_tokens: int | None = None


def split_usage(result: Any) -> tuple[Any, int | None]:
    if isinstance(result, LLMResult):
        try:
            tokens = None if result.spent_tokens is None else int(result.spent_tokens)
        except (TypeError, ValueError):
            tokens = None
        return result.output, tokens
    return result, None


def add_tokens(a: int | None, b: int | None) -> int | None:
    return None if a is None and b is None else (a or 0) + (b or 0)
