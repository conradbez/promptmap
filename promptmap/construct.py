"""Construct — in-memory representation of a promptmap project, disk I/O, JSON export, config() editor."""

from __future__ import annotations

import ast, json, re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from promptmap.project_values import PROMPTDATA_FILE, PROMPTFILES_FILE, load_values

_PROMPT_SUFFIXES, _TEST_SUFFIX, JSON_VERSION = (".prompt.jinja", ".prompt"), ".testprompt", 1
_CONFIG_CALL = re.compile(r"\{\{-?\s*config\((?P<args>.*?)\)\s*-?\}\}", re.DOTALL)


@dataclass
class SourceFile:
    path: str
    source: str


@dataclass
class Construct:
    root: Path
    map_dir: str = "map"
    models: dict[str, SourceFile] = field(default_factory=dict)
    tests: dict[str, SourceFile] = field(default_factory=dict)
    promptdata: dict[str, str] = field(default_factory=dict)
    promptfiles: dict[str, str] = field(default_factory=dict)

    @property
    def map_path(self) -> Path: return self.root / self.map_dir

    def specs(self) -> dict:
        from promptmap.executor.graph import _link_promptfile_deps, build_spec
        sources = with_folder_refs({n: f.path for n, f in self.models.items()}, {n: f.source for n, f in self.models.items()})
        return _link_promptfile_deps({n: build_spec(n, sources[n], self.map_path / f.path) for n, f in self.models.items()})

    def expected_promptdata(self) -> list[str]:
        from promptmap.executor.parser_initial import detect_used_promptdata
        return list(dict.fromkeys(k for f in [*self.models.values(), *self.tests.values()] for k in detect_used_promptdata(f.source)))

    def expected_promptfiles(self) -> list[str]:
        from promptmap.executor.graph import get_dag_promptfiles
        return get_dag_promptfiles(self.specs())

    def run_promptdata(self) -> dict[str, str]: return {k: v for k, v in self.promptdata.items() if v not in (None, "")}
    def run_promptfiles(self) -> dict[str, str]: return {k: v for k, v in self.promptfiles.items() if v not in (None, "")}
    def get_config(self, name: str, /) -> dict[str, Any]: return read_config_call(self._model(name).source)

    def set_config(self, name: str, /, **values: Any) -> None:
        f = self._model(name)
        f.source = write_config_call(f.source, values)

    def _model(self, name: str) -> SourceFile:
        try: return self.models[name]
        except KeyError: raise KeyError(f"No model named '{name}'. Models: {', '.join(sorted(self.models))}") from None


def folder_children(paths: dict[str, str]) -> dict[str, list[str]]:
    dirs = {d.as_posix() for rel in paths.values() for d in Path(rel).parents}
    owned = {n: (p if p.name == n else p / n) for n, rel in paths.items() if (p := Path(rel).parent).name == n or (p / n).as_posix() in dirs}
    if not owned: return {}
    by_dir, children = {d.as_posix(): n for n, d in owned.items()}, {o: [] for o in owned}
    for name, rel in sorted(paths.items(), key=lambda kv: (kv[0] in owned, kv[1])):
        owner = by_dir.get((owned[name].parent if name in owned else Path(rel).parent).as_posix())
        if owner is not None and owner != name:
            children[owner].append(name)
    return children


def model_reads(source: str, models: "set[str] | dict") -> set[str]:
    from promptmap.executor.graph import _parse_promptfiles
    from promptmap.executor.parser_initial import extract_dependencies, parse_model_config
    from promptmap.files import split_model_path
    reads, cfg = set(extract_dependencies(source)), parse_model_config(source)
    try: named = list(_parse_promptfiles(cfg))
    except (ValueError, AttributeError): named = []
    if (folder := cfg.get("inherit_coding_folder")): named.append(str(folder))
    for fn in named:
        if (up := split_model_path(fn, models)) is not None: reads.add(up[0])
    return reads


def with_folder_refs(paths: dict[str, str], sources: dict[str, str]) -> dict[str, str]:
    if not (kids_map := folder_children(paths)): return dict(sources)
    deps = {n: model_reads(src, sources) for n, src in sources.items()}

    def reaches(start: str, target: str) -> bool:
        seen, todo = set(), [start]
        while todo:
            if (n := todo.pop()) == target: return True
            if n not in seen: seen.add(n); todo.extend(deps.get(n, ()))
        return False

    out = dict(sources)
    for owner, kids in kids_map.items():
        if (missing := [k for k in kids if k not in deps[owner] and not reaches(k, owner)]):
            deps[owner].update(missing)
            out[owner] = sources[owner].rstrip("\n") + "\n\n" + "\n".join(f"{{{{ ref('{k}') }}}}" for k in missing) + "\n"
    return out


def model_name(path: Path) -> str:
    from promptmap.executor.graph import _prompt_name
    return _prompt_name(path)


def read_map(map_dir: str | Path) -> tuple[dict[str, SourceFile], dict[str, SourceFile]]:
    map_dir = Path(map_dir)
    models, tests = {}, {}
    if not map_dir.exists(): return models, tests
    for p in sorted(map_dir.rglob("*")):
        if not p.is_file(): continue
        if p.name.endswith(_PROMPT_SUFFIXES):
            if (n := model_name(p)) in models:
                raise ValueError(f"Duplicate model name '{n}': found in both '{(map_dir / models[n].path).resolve()}' and '{p.resolve()}'. Model names must be unique across all subdirectories.")
            models[n] = SourceFile(p.relative_to(map_dir).as_posix(), p.read_text(encoding="utf-8"))
        elif p.name.endswith(_TEST_SUFFIX):
            if (n := p.name[:-len(_TEST_SUFFIX)]) in tests:
                raise ValueError(f"Duplicate test name '{n}': found in both '{map_dir / tests[n].path}' and '{p}'. Test names must be unique across all subdirectories.")
            tests[n] = SourceFile(p.relative_to(map_dir).as_posix(), p.read_text(encoding="utf-8"))
    return models, tests


def _read_all_values(path: Path) -> dict[str, str]:
    if not path.is_file(): return {}
    load_values(path)
    import yaml
    return {str(k): "" if v is None else str(v) for k, v in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).items()}


def file_to_construct(root: str | Path = ".", map_dir: str = "map") -> Construct:
    root = Path(root)
    models, tests = read_map(root / map_dir)
    return Construct(root=root, map_dir=map_dir, models=models, tests=tests, promptdata=_read_all_values(root / PROMPTDATA_FILE), promptfiles=_read_all_values(root / PROMPTFILES_FILE))


def _write_if_changed(path: Path, text: str) -> bool:
    if path.is_file() and path.read_text(encoding="utf-8") == text: return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def _values_text(path: Path, values: dict[str, str]) -> str:
    import yaml
    header = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("#"): break
            header.append(line)
    body = yaml.safe_dump(values, sort_keys=False, allow_unicode=True, width=10_000) if values else ""
    return "\n".join(header) + ("\n" if header else "") + body


def construct_to_files(construct: Construct, root: str | Path | None = None) -> list[Path]:
    root = Path(root) if root is not None else construct.root
    map_path = root / construct.map_dir
    changed = [p for f in [*construct.models.values(), *construct.tests.values()] if _write_if_changed(p := map_path / f.path, f.source)]
    for name, vals in ((PROMPTDATA_FILE, construct.promptdata), (PROMPTFILES_FILE, construct.promptfiles)):
        if _read_all_values(p := root / name) != vals and _write_if_changed(p, _values_text(p, vals)):
            changed.append(p)
    return changed


def export_to_json(construct: Construct, *, indent: int | None = 2) -> str:
    return json.dumps({
        "version": JSON_VERSION, "map_dir": construct.map_dir,
        "models": {n: {"path": f.path, "source": f.source} for n, f in construct.models.items()},
        "tests": {n: {"path": f.path, "source": f.source} for n, f in construct.tests.items()},
        "promptdata": dict(construct.promptdata), "promptfiles": dict(construct.promptfiles),
    }, indent=indent, ensure_ascii=False)


def import_from_json(data: str | bytes | dict, root: str | Path = ".") -> Construct:
    doc = json.loads(data) if isinstance(data, (str, bytes)) else data
    if not isinstance(doc, dict): raise ValueError("construct JSON must be an object")
    if (ver := doc.get("version", JSON_VERSION)) != JSON_VERSION:
        raise ValueError(f"construct JSON version {ver} is not supported (expected {JSON_VERSION})")

    def files(key: str, suffix: str) -> dict[str, SourceFile]:
        out: dict[str, SourceFile] = {}
        for name, f in (doc.get(key) or {}).items():
            f = {"source": f} if isinstance(f, str) else f
            if not isinstance(f, dict) or not isinstance(f.get("source"), str): raise ValueError(f"{key}.{name} must have a string 'source'")
            out[name] = SourceFile(f.get("path") or f"{name}{suffix}", f["source"])
        return out

    def values(key: str) -> dict[str, str]:
        if not isinstance(raw := doc.get(key) or {}, dict): raise ValueError(f"{key} must be an object of name: value")
        return {str(k): "" if v is None else str(v) for k, v in raw.items()}

    return Construct(root=Path(root), map_dir=doc.get("map_dir", "map"), models=files("models", ".prompt"), tests=files("tests", _TEST_SUFFIX), promptdata=values("promptdata"), promptfiles=values("promptfiles"))


def _parse_call_args(args: str) -> list[tuple[str, ast.expr, str]]:
    text = f"config({args})"
    call = ast.parse(text, mode="eval").body
    assert isinstance(call, ast.Call)
    return [(kw.arg, kw.value, ast.get_source_segment(text, kw.value) or "") for kw in call.keywords if kw.arg]


def read_config_call(source: str) -> dict[str, Any]:
    if not (m := _CONFIG_CALL.search(source)): return {}
    out: dict[str, Any] = {}
    for k, node, text in _parse_call_args(m.group("args")):
        try: out[k] = ast.literal_eval(node)
        except ValueError: out[k] = text
    return out


def write_config_call(source: str, values: dict[str, Any]) -> str:
    m = _CONFIG_CALL.search(source)
    items = {k: text for k, _, text in _parse_call_args(m.group("args"))} if m else {}
    for k, val in values.items():
        if val is None: items.pop(k, None)
        else: items[k] = ("True" if val else "False") if isinstance(val, bool) else json.dumps(val, ensure_ascii=False)
    call = "{{ config(" + ", ".join(f"{k}={v}" for k, v in items.items()) + ") }}" if items else ""
    if m:
        s, e = m.span()
        if not call and source[e:e + 1] == "\n": e += 1
        return source[:s] + call + source[e:]
    return f"{call}\n{source}" if call else source


def parse_cli_value(raw: str) -> Any:
    try: val = json.loads(raw)
    except ValueError: return raw
    return val if isinstance(val, (bool, int, float, list, dict)) else raw
