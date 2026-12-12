"""Project-root defaults: secrets.yml, promptdata.yml, promptfiles.yml."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

SECRETS_FILE = "secrets.yml"
SECRETS_TEMPLATE_FILE = "secrets-template.yml"
PROMPTDATA_FILE = "promptdata.yml"
PROMPTFILES_FILE = "promptfiles.yml"


class ProjectValuesError(ValueError):
    pass


def load_values(path: str | Path) -> dict[str, str]:
    path = Path(path)
    if not path.is_file():
        return {}
    import yaml
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        raise ProjectValuesError(f"{path} is not valid YAML{f' (line {mark.line + 1})' if mark else ''}") from None
    if doc is None:
        return {}
    if not isinstance(doc, dict):
        raise ProjectValuesError(f"{path} must be a mapping of name: value")
    values: dict[str, str] = {}
    for key, value in doc.items():
        if isinstance(value, (dict, list)):
            raise ProjectValuesError(f"{path}: {key!r} must be a single value, not a {type(value).__name__}")
        if value not in (None, ""):
            values[str(key)] = str(value)
    return values


def render_values_file(keys: Iterable[str], header: str) -> str:
    import yaml
    lines = [f"# {line}" if line else "#" for line in header.splitlines()]
    unique = list(dict.fromkeys(keys))
    if unique:
        lines += [f'{yaml.safe_dump(k).splitlines()[0]}: ""' for k in unique]
    else:
        lines.append("# (no keys found — add name: value lines here)")
    return "\n".join(lines) + "\n"
