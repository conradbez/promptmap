"""ModelSpec — parsed, inert description of one prompt model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_INLINE = Path("<inline>")


class ModelSpec:
    __slots__ = ("name", "source", "path", "model_type", "config", "depends_on", "promptdata_used", "promptfiles_used")

    def __init__(
        self, name: str, source: str, path: Path = _INLINE, model_type: str = "",
        config: dict | None = None, depends_on: list[str] | None = None,
        promptdata_used: list[str] | None = None, promptfiles_used: list[str] | None = None,
    ) -> None:
        self.name, self.source, self.path, self.model_type = name, source, path, model_type
        self.config = {} if config is None else config
        self.depends_on = [] if depends_on is None else depends_on
        self.promptdata_used = [] if promptdata_used is None else promptdata_used
        self.promptfiles_used = [] if promptfiles_used is None else promptfiles_used

    @property
    def output_format(self) -> str: return self.config.get("output_format", "text")
    @property
    def each(self) -> str: return self.config.get("each", "")
    @property
    def output_extension(self) -> str: return self.config.get("output_extension", "md")

    def config_int(self, key: str, default: int) -> int:
        try:
            return int(self.config[key])
        except (KeyError, TypeError, ValueError):
            return default

    def derive(self, **changes: Any) -> "ModelSpec":
        kw = {k: getattr(self, k) for k in self.__slots__}
        kw.update(changes)
        return ModelSpec(**kw)

    def __repr__(self) -> str:
        return f"ModelSpec(name={self.name!r}, model_type={self.model_type!r}, depends_on={self.depends_on!r})"

    def __eq__(self, o: object) -> bool:
        return isinstance(o, ModelSpec) and all(getattr(self, k) == getattr(o, k) for k in self.__slots__)
