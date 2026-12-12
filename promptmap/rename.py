"""``promptmap rename OLD NEW`` — rename a model, its references, and its DB history."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from promptmap.executor.graph import _prompt_name, load_models, prompt_tag

_VALID_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")
_CONFIG_CALL = re.compile(r"\{\{-?\s*config\((.*?)\)\s*-?\}\}", re.DOTALL)
_MODEL_ARGS = re.compile(r"""\b(promptfiles|each|inherit_coding_folder)\s*=\s*(\[[^\]]*\]|'[^']*'|"[^"]*")""")
_SECTION = re.compile(r"^(\s*)(given|expect):\s*(\{.*)?$")


class RenameError(ValueError):
    pass


@dataclass
class RenamePlan:
    old: str
    new: str
    moves: list[tuple[Path, Path]] = field(default_factory=list)
    edits: dict[Path, tuple[str, str]] = field(default_factory=dict)
    retemplate: dict[str, tuple[str, str]] = field(default_factory=dict)


def plan_rename(map_dir: str | Path, old: str, new: str, validation_dir: str | Path = "validation") -> RenamePlan:
    map_dir = Path(map_dir)
    if not _VALID_NAME.match(new):
        raise RenameError(f"'{new}' is not a valid model name: use letters, digits, '_' and '-'.")
    if old == new:
        raise RenameError("The old and new names are the same.")
    models = load_models(map_dir)
    if old not in models:
        raise RenameError(f"No model named '{old}' in {map_dir}/ (see `promptmap ls`).")
    if new in models:
        raise RenameError(f"A model named '{new}' already exists: {models[new].path}.")

    plan = RenamePlan(old=old, new=new)
    src = Path(models[old].path)
    ext = ".prompt.jinja" if src.name.endswith(".prompt.jinja") else src.suffix
    tag = prompt_tag(src)
    dst = src.with_name(f"{new}{f'.{tag}{ext}' if tag else ext}")
    if _prompt_name(dst) != new:
        raise RenameError(f"'{dst.name}' would not be read as model '{new}'.")
    plan.moves.append((src, dst))

    validator = Path(validation_dir) / f"{old}.py"
    if validator.is_file():
        target = validator.with_name(f"{new}.py")
        if target.exists():
            raise RenameError(f"{target} already exists.")
        plan.moves.append((validator, target))

    for name, spec in models.items():
        path = Path(spec.path)
        text = path.read_text(encoding="utf-8")
        if (changed := rewrite_source(text, old, new)) != text:
            plan.edits[path] = (text, changed)
            plan.retemplate[new if name == old else name] = (text, changed)

    for path in sorted(map_dir.rglob("*")):
        if not path.is_file() or path in plan.edits:
            continue
        rewrite = rewrite_source if path.name.endswith(".testprompt") else (rewrite_yaml if path.suffix in (".yml", ".yaml") else None)
        if rewrite is None:
            continue
        text = path.read_text(encoding="utf-8")
        if (changed := rewrite(text, old, new)) != text:
            plan.edits[path] = (text, changed)
    return plan


def apply_rename(plan: RenamePlan) -> None:
    for path, (_, text) in plan.edits.items():
        path.write_text(text, encoding="utf-8")
    for src, dst in plan.moves:
        src.rename(dst)


def rewrite_source(text: str, old: str, new: str) -> str:
    pat = r"""(?P<q>['"])""" + re.escape(old) + r"""(?=(?P=q)|[.\[])"""
    quoted = re.compile(pat)
    text = re.sub(r"(?P<call>\bref\(\s*)" + pat, lambda m: f"{m.group('call')}{m.group('q')}{new}", text)

    def in_config(m: re.Match) -> str:
        args = _MODEL_ARGS.sub(
            lambda a: a.group(0)[: a.start(2) - a.start(0)] + quoted.sub(lambda q: f"{q.group('q')}{new}", a.group(2)),
            m.group(1),
        )
        return m.group(0)[: m.start(1) - m.start(0)] + args + m.group(0)[m.end(1) - m.start(0):]

    return _CONFIG_CALL.sub(in_config, text)


def rewrite_yaml(text: str, old: str, new: str) -> str:
    flow = re.compile(r"(?<=[{,])(\s*)" + re.escape(old) + r"(\s*:)")
    out, sec_ind, child_ind = [], None, None
    for line in text.splitlines(keepends=True):
        stripped, indent = line.strip(), len(line) - len(line.lstrip())
        if sec_ind is not None and stripped and not stripped.startswith("#"):
            if indent <= sec_ind:
                sec_ind = child_ind = None
            else:
                child_ind = indent if child_ind is None else child_ind
                if indent == child_ind:
                    line = re.sub(rf"^(\s*){re.escape(old)}(\s*:)", rf"\g<1>{new}\g<2>", line)
        if (m := _SECTION.match(line.rstrip("\n"))):
            if m.group(3):
                line = line[: m.start(3)] + flow.sub(rf"\g<1>{new}\g<2>", line[m.start(3):])
            else:
                sec_ind, child_ind = len(m.group(1)), None
        out.append(line)
    return "".join(out)
