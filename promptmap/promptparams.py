"""promptparams — named YAML test cases and baseline inheritance for ``promptmap test``."""

from __future__ import annotations

import os, re
from pathlib import Path
from typing import Any

DEFAULT_PATHS, DEFAULT_BASELINE, EXAMPLE_PATH = ("map",), "default", "promptparams.yml.example"
_FILE_KEYS, _BASELINE_KEYS = {"baselines", "cases"}, {"extends", "promptdata", "promptfiles", "given", "expect"}
_CASE_KEYS, _YAML_SUFFIXES, _SCOPED_KEYS = _BASELINE_KEYS | {"name"}, (".yml", ".yaml"), ("given", "expect")


class PromptParamsError(ValueError): """A promptparams file is malformed or its cases cannot be resolved."""


class TestCase:
    __test__ = False
    __slots__ = ("name", "promptdata", "promptfiles", "given", "expect")

    def __init__(self, name: str, promptdata=None, promptfiles=None, given=None, expect=None) -> None:
        self.name, self.promptdata, self.promptfiles, self.given, self.expect = name, {} if promptdata is None else promptdata, {} if promptfiles is None else promptfiles, {} if given is None else given, {} if expect is None else expect

    def __eq__(self, o: object) -> bool: return isinstance(o, TestCase) and all(getattr(self, k) == getattr(o, k) for k in self.__slots__)
    def __repr__(self) -> str: return f"TestCase(name={self.name!r}, promptdata={self.promptdata!r}, given={self.given!r}, expect={self.expect!r})"


def _fast_yaml_scalar(raw: str) -> tuple[bool, Any]:
    s = raw.strip()
    if not s or s in ("null", "~", "Null", "NULL"): return True, None
    if s[0] in ("{", "[", "|", ">", "&", "*", "!", "%", "@", "`") or " #" in s: return False, None
    if s[0] in ("'", '"'):
        return (True, s[1:-1]) if (len(s) >= 2 and s[-1] == s[0] and "\\" not in s and s[0] not in s[1:-1]) else (False, None)
    if s in ("true", "True", "TRUE"): return True, True
    if s in ("false", "False", "FALSE"): return True, False
    if re.fullmatch(r"-?(?:0|[1-9]\d*)", s): return True, int(s)
    if re.fullmatch(r"-?(?:\d+\.\d*|\.\d+)", s): return True, float(s)
    return (False, None) if any(c in s for c in (": ", "\t")) else (True, s)


def _fast_yaml_load(text: str) -> tuple[bool, Any]:
    tokens: list[tuple[int, str]] = []
    for line in text.splitlines():
        if "\t" in line: return False, None
        if not (s := line.lstrip(" ")) or s.startswith("#"): continue
        if s.startswith(("---", "...", "!", "%")): return False, None
        tokens.append((len(line) - len(s), s))
    if not tokens: return True, None

    def parse(idx: int) -> tuple[bool, Any, int]:
        indent, first = tokens[idx]
        if first.startswith("- ") or first == "-":
            items = []
            while idx < len(tokens) and tokens[idx][0] == indent and (tokens[idx][1].startswith("- ") or tokens[idx][1] == "-"):
                rest, item_ind = tokens[idx][1][1:].lstrip(" "), indent + 2; idx += 1
                if not rest:
                    if idx < len(tokens) and tokens[idx][0] > indent:
                        ok, val, idx = parse(idx)
                        if not ok: return False, None, idx
                        items.append(val)
                    else: items.append(None)
                elif ":" in rest and not rest.startswith(("'", '"')):
                    k, sep, v = rest.partition(":")
                    if not sep or (v and not v.startswith(" ")): return False, None, idx
                    d, v = {}, v.strip()
                    if v:
                        ok, sv = _fast_yaml_scalar(v)
                        if not ok: return False, None, idx
                        d[k.strip()] = sv
                    elif idx < len(tokens) and tokens[idx][0] > item_ind:
                        ok, sv, idx = parse(idx)
                        if not ok: return False, None, idx
                        d[k.strip()] = sv
                    else: d[k.strip()] = None
                    if idx < len(tokens) and tokens[idx][0] == item_ind and not tokens[idx][1].startswith("- "):
                        ok, more, idx = parse(idx)
                        if not ok or not isinstance(more, dict): return False, None, idx
                        d.update(more)
                    items.append(d)
                else:
                    ok, sv = _fast_yaml_scalar(rest)
                    if not ok: return False, None, idx
                    items.append(sv)
            return True, items, idx
        mapping: dict[str, Any] = {}
        while idx < len(tokens) and tokens[idx][0] == indent:
            s = tokens[idx][1]
            if s.startswith("- ") or ":" not in s or s.startswith(("'", '"')): return False, None, idx
            k, _, v = s.partition(":")
            if v and not v.startswith(" "): return False, None, idx
            k, v = k.strip(), v.strip(); idx += 1
            if v:
                ok, sv = _fast_yaml_scalar(v)
                if not ok: return False, None, idx
                mapping[k] = sv
            elif idx < len(tokens) and tokens[idx][0] > indent:
                ok, sv, idx = parse(idx)
                if not ok: return False, None, idx
                mapping[k] = sv
            else: mapping[k] = None
        return True, mapping, idx

    ok, val, end = parse(0)
    return (True, val) if (ok and end == len(tokens)) else (False, None)


def find_promptparams_files(paths=None) -> list[Path]: return [f for f, _ in _discover(paths)]


def _discover(paths) -> list[tuple[Path, str | None]]:
    explicit, found = bool(paths), []
    for raw in paths or DEFAULT_PATHS:
        p = Path(raw)
        if p.is_dir():
            found.extend(sorted(((Path(dp) / fn, None if Path(dp) == p else Path(dp).name) for dp, _, fns in os.walk(p) for fn in fns if fn.endswith(_YAML_SUFFIXES)), key=lambda x: x[0]))
        elif p.is_file(): found.append((p, None))
        elif explicit: raise PromptParamsError(f"promptparams path not found: {p}")
    unique: dict[Path, tuple[Path, str | None]] = {}
    for f, scope in found: unique.setdefault(f.resolve(), (f, scope))
    return list(unique.values())


def load_cases(paths=None, models=None) -> list[TestCase]:
    baselines, raw_cases = _load(paths, models)
    resolved, seen = [], {}
    for spec, path, idx in raw_cases:
        name = str(spec.get("name") or f"{path.stem}_{idx}").strip()
        if name in seen: raise PromptParamsError(f"{path}: case name '{name}' is already used in {seen[name]}.")
        seen[name] = path
        resolved.append(build_case(name, spec, baselines, where=f"{path}: case '{name}'"))
    return resolved


def load_baselines(paths=None, models=None) -> dict[str, dict]: return _load(paths, models)[0]


def build_case(name: str, spec: dict, baselines: dict[str, dict], where: str = "") -> TestCase:
    m = _inherit(spec, baselines, where or f"case '{name}'", default=True, chain=())
    return TestCase(name, m["promptdata"], m["promptfiles"], m["given"], m["expect"])


def _load(paths, models) -> tuple[dict[str, dict], list[tuple[dict, Path, int]]]:
    baselines, defined_in, raw_cases, known = {}, {}, [], set(models or ())
    for path, scope in _discover(paths):
        scope, doc = (scope if scope in known else None), _read_yaml(path)
        for name, spec in _mapping(doc.get("baselines"), path, "baselines").items():
            name, spec = str(name), {} if spec is None else spec
            if name in baselines: raise PromptParamsError(f"{path}: baseline '{name}' is already defined in {defined_in[name]}.")
            _check_keys(spec, _BASELINE_KEYS, path, f"baseline '{name}'")
            baselines[name], defined_in[name] = _resolve_paths(_scope(spec, scope), path), path
        cases = doc.get("cases") or []
        if not isinstance(cases, list): raise PromptParamsError(f"{path}: 'cases' must be a list.")
        for idx, spec in enumerate(cases, 1):
            _check_keys(spec, _CASE_KEYS, path, f"case {idx}")
            raw_cases.append((_resolve_paths(_scope(spec, scope), path), path, idx))
    return baselines, raw_cases


def _scope(spec: dict, model: str | None) -> dict:
    return spec if model is None else {**spec, **{k: {model: spec[k]} for k in _SCOPED_KEYS if k in spec}}


def _inherit(spec: dict, baselines: dict[str, dict], where: str, *, default: bool, chain: tuple) -> dict:
    if "extends" in spec:
        p = spec["extends"] or []
        parents = [p] if isinstance(p, str) else list(p)
    elif default and DEFAULT_BASELINE in baselines and DEFAULT_BASELINE not in chain: parents = [DEFAULT_BASELINE]
    else: parents = []
    merged: dict[str, dict] = {"promptdata": {}, "promptfiles": {}, "given": {}, "expect": {}}
    for parent in map(str, parents):
        if parent not in baselines: raise PromptParamsError(f"{where} extends unknown baseline '{parent}' (known: {', '.join(sorted(baselines)) or 'none defined'}).")
        if parent in chain: raise PromptParamsError(f"{where}: baselines extend each other in a loop: {' -> '.join((*chain, parent))}.")
        inh = _inherit(baselines[parent], baselines, where, default=False, chain=(*chain, parent))
        for sec in merged: merged[sec].update(inh[sec])
    for sec in merged:
        for k, v in _mapping(spec.get(sec), where, sec).items():
            if v is None: merged[sec].pop(str(k), None)
            else: merged[sec][str(k)] = v
    return merged


def _read_yaml(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    ok, doc = _fast_yaml_load(text)
    if not ok:
        import yaml
        try: doc = yaml.safe_load(text)
        except yaml.YAMLError as exc: raise PromptParamsError(f"{path}: invalid YAML: {exc}") from exc
    if doc is None: return {}
    if not isinstance(doc, dict): raise PromptParamsError(f"{path}: expected a mapping with 'baselines' and/or 'cases'.")
    _check_keys(doc, _FILE_KEYS, path, "file")
    return doc


def _mapping(value: Any, where: "Path | str", what: str) -> dict:
    if value is None: return {}
    if not isinstance(value, dict): raise PromptParamsError(f"{where}: '{what}' must be a mapping.")
    return value


def _check_keys(spec: Any, allowed: set[str], path: "Path | str", what: str) -> None:
    if not isinstance(spec, dict): raise PromptParamsError(f"{path}: {what} must be a mapping.")
    if (unknown := sorted(set(map(str, spec)) - allowed)):
        raise PromptParamsError(f"{path}: {what} has unknown key(s) {', '.join(unknown)} (allowed: {', '.join(sorted(allowed))}).")


def _resolve_paths(spec: dict, path: Path) -> dict:
    if not (files := _mapping(spec.get("promptfiles"), path, "promptfiles")): return spec
    def resolve(val: Any, name: str) -> str:
        if not isinstance(val, str) or not val: raise PromptParamsError(f"{path}: promptfile '{name}' must be a path or a list of paths.")
        t = Path(val).expanduser()
        t = t if t.is_absolute() else (path.parent / t)
        try: return os.path.relpath(t)
        except ValueError: return str(t)
    return {**spec, "promptfiles": {n: None if v is None else ([resolve(x, n) for x in v] if isinstance(v, list) else resolve(v, n)) for n, v in files.items()}}


def save_case(directory: str | Path, name: str, promptdata: dict[str, Any], promptfiles: dict[str, str | list[str]], extends: list[str] | None = None) -> Path:
    import yaml
    directory = Path(directory)
    target = directory / f"{re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_') or 'case'}.yml"
    if target.exists(): raise PromptParamsError(f"{target} already exists; pick another case name.")
    rel = lambda p: os.path.relpath(Path(p).expanduser().resolve(), directory.resolve())
    case: dict[str, Any] = {"name": name}
    if extends is not None: case["extends"] = extends
    if promptdata: case["promptdata"] = dict(promptdata)
    if promptfiles: case["promptfiles"] = {k: [rel(p) for p in v] if isinstance(v, list) else rel(v) for k, v in promptfiles.items()}
    directory.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump({"cases": [case]}, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def write_example(path: str | Path, promptdata_keys: list[str], promptfiles_keys: list[str]) -> None:
    if not promptdata_keys and not promptfiles_keys: return
    block = (["    promptdata:", *(f"      {k}: <{k}>" for k in promptdata_keys)] if promptdata_keys else []) + (["    promptfiles:", *(f"      {k}: <path/to/{k}>" for k in promptfiles_keys)] if promptfiles_keys else [])
    override = ["    promptdata:", f"      {promptdata_keys[0]}: <another {promptdata_keys[0]}>"] if promptdata_keys else ["    promptfiles:", f"      {promptfiles_keys[0]}: <path/to/another>"]
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(["# Copy to any *.yml in map/ (every one there is combined).", "baselines:", "  default:", *block, "", "cases:", "  - name: Baseline inputs", "  - name: <describe what this case checks>", *override, ""]), encoding="utf-8")
