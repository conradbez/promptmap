"""Dependency graph for prompt models (pure-Python DAG, no networkx/files/jsonpath at import)."""

from __future__ import annotations

import heapq, json, os, re
from pathlib import Path
from typing import Iterable, Iterator

from promptmap.executor.parser_initial import detect_used_promptdata, extract_dependencies, parse_model_config, warn_unknown_config_keys
from promptmap.model_spec import ModelSpec
from promptmap.model_types import get_model_kind, known_model_kinds

_PROMPT_SUFFIXES = (".prompt.jinja", ".prompt")
_TAGGED = re.compile(r"^(?P<name>.+)\.(?P<tag>[A-Za-z_][A-Za-z0-9_-]*)$")
_EXTRAS_KINDS = {"chat", "execute_python", "agent_multi_harness", "python_modal", "agent_modal", "agent37"}


class UnknownModelTypeError(Exception): """A model asks for a model_type no installed kind provides."""
class CyclicDependencyError(Exception): pass
class UnknownModelError(Exception): pass


class DAG:
    __slots__ = ("_succ", "_pred")

    def __init__(self) -> None: self._succ: dict[str, list[str]] = {}; self._pred: dict[str, list[str]] = {}
    @property
    def nodes(self): return self._succ.keys()
    def __iter__(self) -> Iterator[str]: return iter(self._succ)
    def __contains__(self, n: object) -> bool: return n in self._succ
    def __len__(self) -> int: return len(self._succ)
    def predecessors(self, n: str) -> list[str]: return self._pred[n]
    def successors(self, n: str) -> list[str]: return self._succ[n]
    def in_degree(self, n: str) -> int: return len(self._pred[n])
    def out_degree(self, n: str) -> int: return len(self._succ[n])
    def add_node(self, n: str) -> None: self._succ.setdefault(n, []); self._pred.setdefault(n, [])
    def add_nodes_from(self, ns: Iterable[str]) -> None:
        for n in ns: self.add_node(n)

    def add_edge(self, u: str, v: str) -> None:
        self.add_node(u); self.add_node(v)
        if v not in self._succ[u]: self._succ[u].append(v); self._pred[v].append(u)

    def _walk(self, adj: dict[str, list[str]], n: str) -> set[str]:
        seen, stack = set(), list(adj[n])
        while stack:
            if (cur := stack.pop()) not in seen: seen.add(cur); stack.extend(adj[cur])
        return seen

    def ancestors(self, n: str) -> set[str]: return self._walk(self._pred, n)
    def descendants(self, n: str) -> set[str]: return self._walk(self._succ, n)

    def topological_sort(self) -> list[str]:
        indeg = {n: len(self._pred[n]) for n in self._succ}
        ready, order = [n for n, d in indeg.items() if d == 0], []
        while ready:
            order.append(u := ready.pop())
            for v in self._succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0: ready.append(v)
        return order

    def lexicographical_topological_sort(self) -> list[str]:
        indeg = {n: len(self._pred[n]) for n in self._succ}
        heap = [n for n, d in indeg.items() if d == 0]
        heapq.heapify(heap); order: list[str] = []
        while heap:
            order.append(u := heapq.heappop(heap))
            for v in self._succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0: heapq.heappush(heap, v)
        return order

    def is_acyclic(self) -> bool: return len(self.topological_sort()) == len(self._succ)

    def simple_cycles(self) -> list[list[str]]:
        cycles, state, path = [], {}, []
        def dfs(u: str) -> None:
            state[u] = 1; path.append(u)
            for v in self._succ[u]:
                if (st := state.get(v, 0)) == 1: cycles.append(path[path.index(v):])
                elif st == 0: dfs(v)
            path.pop(); state[u] = 2
        for n in self._succ:
            if state.get(n, 0) == 0: dfs(n)
        return cycles


def _split_model_path(name: str, models: "set[str] | dict") -> tuple[str, list[str]] | None:
    parts = name.split(".")
    for cut in range(len(parts), 0, -1):
        if (head := ".".join(parts[:cut])) in models: return head, parts[cut:]
    return None


def _split_prompt_name(p: Path) -> tuple[str, str | None]:
    name = p.stem
    for suffix in _PROMPT_SUFFIXES:
        if p.name.endswith(suffix): name = p.name[:-len(suffix)]; break
    return (m["name"], m["tag"]) if (m := _TAGGED.match(name)) else (name, None)


def _prompt_name(p: Path) -> str: return _split_prompt_name(p)[0]
def prompt_tag(p: Path) -> str | None: return _split_prompt_name(p)[1]


def _resolve_model_type(config: dict, name: str, path: object = None) -> str:
    mt = config.get("model_type", "")
    if mt and get_model_kind(mt) is None:
        where = f"'{name}'" + (f" ({path})" if path else "")
        hint = 'Install it with: pip install "promptmap[extras]".' if mt in _EXTRAS_KINDS else f"Register it with promptmap.register_model_kind(promptmap.ModelKind('{mt}', your_exec_fn))."
        raise UnknownModelTypeError(f"Model {where}: unknown model_type '{mt}'. Known model types: {', '.join(sorted(known_model_kinds()))}. {hint}")
    return mt


def _parse_promptfiles(config: dict) -> list[str]:
    raw = config.get("promptfiles", "[]")
    return json.loads(raw) if raw.startswith("[") else ([raw] if raw else [])


def build_spec(name: str, source: str, path: Path | None = None, *, config: dict | None = None) -> ModelSpec:
    config = parse_model_config(source) if config is None else config
    warn_unknown_config_keys(config, name, path)
    deps = extract_dependencies(source)
    if config.get("each"):
        from promptmap import jsonpath
        if (up := jsonpath.parse(config["each"])[0]) not in deps: deps.append(up)
    return ModelSpec(name, source, path.resolve() if path is not None else Path("<inline>"), _resolve_model_type(config, name, path), config, deps, detect_used_promptdata(source), _parse_promptfiles(config))


def _link_promptfile_deps(specs: dict[str, ModelSpec]) -> dict[str, ModelSpec]:
    for name, spec in list(specs.items()):
        extra, folder = [], spec.config.get("inherit_coding_folder")
        for fn in [*spec.promptfiles_used, *([str(folder)] if folder else [])]:
            if (up := _split_model_path(fn, specs)) is not None and up[0] != name and up[0] not in spec.depends_on and up[0] not in extra:
                extra.append(up[0])
        if extra: specs[name] = spec.derive(depends_on=[*spec.depends_on, *extra])
    return specs


def load_models(map_dir: str | Path = "map") -> dict[str, ModelSpec]:
    root = Path(map_dir)
    if not root.exists(): raise FileNotFoundError(f"Map directory '{root}' not found. Create it and add *.prompt files.")
    has_subdirs, raw = False, {}
    for dp, dns, fns in os.walk(root):
        if dns: has_subdirs = True
        for fn in sorted(fns):
            if fn.endswith(_PROMPT_SUFFIXES):
                p = Path(dp) / fn
                if p.name == "global.prompt" and p.parent == root: continue
                name, rel = _prompt_name(p), p.relative_to(root).as_posix()
                if name in raw: raise ValueError(f"Duplicate model name '{name}': '{raw[name][0]}' and '{rel}'. Model names must be unique across {root}.")
                raw[name] = (rel, p.read_text(encoding="utf-8"), p)
    if not raw: raise FileNotFoundError(f"No *.prompt / *.prompt.jinja files found in '{root}'.")
    if has_subdirs:
        from promptmap.construct import with_folder_refs
        sources = with_folder_refs({n: r for n, (r, _, _) in raw.items()}, {n: s for n, (_, s, _) in raw.items()})
        return _link_promptfile_deps({n: build_spec(n, sources[n], p) for n, (_, _, p) in raw.items()})
    return _link_promptfile_deps({n: build_spec(n, s, p) for n, (_, s, p) in raw.items()})


def build_models_from_dict(models: dict[str, str]) -> dict[str, ModelSpec]:
    return _link_promptfile_deps({n: build_spec(n, s) for n, s in models.items()})


def build_dag(models: dict[str, ModelSpec]) -> DAG:
    dag = DAG(); dag.add_nodes_from(sorted(models))
    for name in sorted(models):
        for dep in sorted(models[name].depends_on):
            if dep not in models:
                raise UnknownModelError(f"Model '{name}' references ref('{dep}'), but '{dep}.prompt' / '{dep}.prompt.jinja' does not exist in the map directory.")
            dag.add_edge(dep, name)
    if not dag.is_acyclic():
        raise CyclicDependencyError(f"Circular dependency detected among prompt models: {dag.simple_cycles()}")
    return dag


def get_dag_promptdata(models: dict[str, ModelSpec]) -> list[str]:
    return list(dict.fromkeys(v for m in models.values() for v in m.promptdata_used))


def get_dag_promptfiles(models: dict[str, ModelSpec]) -> list[str]:
    return list(dict.fromkeys(v for m in models.values() for v in m.promptfiles_used if (up := _split_model_path(v, models)) is None or up[0] == m.name))
