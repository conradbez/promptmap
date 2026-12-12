"""Semantic file diffs via tree-sitter-language-pack."""

from __future__ import annotations

import hashlib, logging, re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterable

log = logging.getLogger("promptmap")
_DIRECTIVE = re.compile(r"^\s*(?:#!|#\s*(?:type:|noqa|pragma|pylint:|mypy:|fmt:|pyright:|-\*-)|//\s*(?:go:|\+build|@ts-|eslint|nolint|prettier-ignore|#)|/\*\s*(?:eslint|@ts-|prettier-ignore|global)|--\s*noqa)", re.IGNORECASE)
_unloadable: set[str] = set()


def _pack():
    try: import tree_sitter_language_pack; return tree_sitter_language_pack
    except ImportError: return None


def language_for(path: str) -> str | None:
    if (pack := _pack()) is None: return None
    try: lang = pack.detect_language_from_path(path)
    except Exception: return None
    return lang if lang and lang not in _unloadable else None


@dataclass(frozen=True)
class Symbol:
    kind: str; signature: str; fingerprint: str


@dataclass(frozen=True)
class Semantics:
    fingerprint: str; symbols: dict[str, Symbol] | None = None
    @property
    def parsed(self) -> bool: return self.symbols is not None


def analyse(path: str, data: bytes) -> Semantics:
    if (lang := language_for(path)) is not None and (found := _analyse(lang, data)) is not None: return found
    return Semantics(fingerprint="raw:" + hashlib.sha256(data).hexdigest())


@lru_cache(maxsize=4096)
def _analyse(lang: str, data: bytes) -> Semantics | None:
    pack = _pack()
    try: parser = pack.get_parser(lang)
    except Exception as exc: _unloadable.add(lang); log.info("agent: no %s grammar (%s); comparing those files as text", lang, exc); return None
    tree = parser.parse(data)
    if tree.root_node.has_error: return None
    symbols: dict[str, Symbol] = {}
    try:
        res = pack.process(data.decode("utf-8"), pack.ProcessConfig(lang, structure=True))
        _collect(res.structure, "", tree.root_node, data, symbols)
    except Exception: log.debug("agent: no structure for %s", lang, exc_info=True)
    return Semantics(fingerprint=_fingerprint(tree.root_node, data), symbols=symbols)


def _collect(items, prefix: str, root, data: bytes, out: dict[str, Symbol]) -> None:
    for item in items:
        name = qual = f"{prefix}{item.name or '<anonymous>'}"
        n = 2
        while qual in out: qual, n = f"{name}#{n}", n + 1
        node = root.descendant_for_byte_range(item.span.start_byte, item.span.end_byte)
        out[qual] = Symbol(str(item.kind), " ".join((item.signature or "").split()), _fingerprint(node, data) if node is not None else "")
        _collect(item.children or [], f"{qual}.", root, data, out)


def _fingerprint(node, data: bytes) -> str:
    d, stack = hashlib.sha256(), [node]
    while stack:
        if (cur := stack.pop()) is None: d.update(b")"); continue
        text = data[cur.start_byte:cur.end_byte]
        if "comment" in cur.type and not _DIRECTIVE.match(text.decode("utf-8", "replace")): continue
        if cur.child_count == 0: d.update(b"\x00" + text); continue
        d.update(b"(" + cur.type.encode()); stack.append(None); stack.extend(reversed(cur.children))
    return "ast:" + d.hexdigest()


@dataclass
class FileChange:
    path: str; status: str; details: list[str] = field(default_factory=list)
    @property
    def semantic(self) -> bool: return self.status != "format_only"
    def lines(self) -> list[str]:
        head = {"added": "ADDED_FILE", "deleted": "DELETED_FILE", "modified": "MODIFIED_FILE", "format_only": "FORMAT_ONLY (comments/whitespace)", "binary": "BINARY_CHANGED"}[self.status]
        return [f"{self.path}: {head}", *(f"{self.path}: {d}" for d in self.details)]


def _is_text(data: bytes | None) -> bool:
    if data is None: return True
    try: data.decode("utf-8"); return True
    except UnicodeDecodeError: return False


def diff_file(path: str, old: bytes | None, new: bytes | None) -> FileChange:
    if old is None and new is None: raise ValueError(f"{path}: nothing to diff")
    if not _is_text(old) or not _is_text(new): return FileChange(path, "binary")
    if old is None or new is None:
        names = sorted(analyse(path, old if new is None else new).symbols or {})
        return FileChange(path, "added" if old is None else "deleted", [f"{'symbols' if new is not None else 'removed symbols'}: {', '.join(names)}"] if names else [])
    a, b = analyse(path, old), analyse(path, new)
    if a.fingerprint == b.fingerprint: return FileChange(path, "format_only" if old != new else "modified")
    if not (a.parsed and b.parsed): return FileChange(path, "modified", ["TEXT_CHANGED"])
    changes: dict[str, str] = {}
    for name in sorted(a.symbols.keys() | b.symbols.keys()):
        o, n = a.symbols.get(name), b.symbols.get(name)
        if o is None: changes[name] = f"ADDED_SYMBOL {n.kind} {name}: {n.signature}"
        elif n is None: changes[name] = f"REMOVED_SYMBOL {o.kind} {name}: {o.signature}"
        elif o.signature != n.signature: changes[name] = f"SIGNATURE_CHANGED {name}: {o.signature} -> {n.signature}"
        elif o.fingerprint != n.fingerprint: changes[name] = f"BODY_CHANGED {n.kind} {name}"
    rep = list(changes)
    for name in rep:
        if changes[name].startswith("BODY_CHANGED") and any(o.startswith(name + ".") for o in rep): del changes[name]
    return FileChange(path, "modified", list(changes.values()) or ["MODULE_CHANGED (outside any symbol: imports, top-level code, …)"])


def diff_trees(paths: Iterable[str], old: Callable[[str], bytes | None], new: Callable[[str], bytes | None]) -> list[FileChange]:
    return [diff_file(p, old(p), new(p)) for p in sorted(paths) if old(p) != new(p)]


def summary(changes: list[FileChange]) -> list[str]: return [l for c in changes for l in c.lines()]
