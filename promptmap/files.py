"""Files as model outputs — File, Dir, Output, content-addressed BlobStore, wire encoding."""

from __future__ import annotations

import hashlib, io, json, os, re
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import IO, Any, Iterator, Protocol, Union, runtime_checkable

MARKER, ENVELOPE_PREFIX, _TEXT_ESCAPE_PREFIX = "$promptmap", "$promptmap:v1\n", "$promptmap:str\n"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MIME = re.compile(r"[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]*/[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]*")
_MARKER_KEY, _ESCAPED_MARKER_KEY = re.compile(r"\$+promptmap"), re.compile(r"\$\$+promptmap")
_LISTING_LIMIT, _MATERIALIZE_ROOT, _MISSING = 50, None, object()


class FileOutputError(ValueError): """A stored file reference failed validation, or its bytes are missing."""
class BlobMissingError(FileOutputError): """A stored output names a blob the blob store no longer has."""


@runtime_checkable
class BlobStore(Protocol):
    def put(self, sha256: str, data: bytes) -> None: ...
    def get(self, sha256: str) -> bytes: ...
    def exists(self, sha256: str) -> bool: ...


class MemoryBlobStore:
    def __init__(self) -> None: self._blobs: dict[str, bytes] = {}
    def put(self, sha256: str, data: bytes) -> None: self._blobs.setdefault(sha256, bytes(data))
    def get(self, sha256: str) -> bytes: return self._blobs[sha256]
    def exists(self, sha256: str) -> bool: return sha256 in self._blobs


class SQLiteBlobStore:
    """Blobs in a ``blobs`` table; shares connection with SQLiteStorageBackend when attached."""

    def __init__(self, path: str | Path, backend: Any = None) -> None:
        self._path, self._backend = Path(path), backend
        self._ready_key = self._conn = self._conn_key = self._lock = None

    @contextmanager
    def _use_conn(self):
        if self._backend is not None:
            with self._backend.get_conn() as conn:
                if self._ready_key != self._backend._conn_key:
                    conn.execute("CREATE TABLE IF NOT EXISTS blobs (sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL, data BLOB NOT NULL)")
                    self._ready_key = self._backend._conn_key
                yield conn
            return
        import sqlite3, threading
        self._lock = self._lock or threading.RLock()
        with self._lock:
            resolved = str(self._path.resolve())
            try: ino = os.stat(resolved).st_ino
            except FileNotFoundError: ino = -1
            if self._conn is None or self._conn_key != (resolved, ino) or ino == -1:
                if self._conn is not None:
                    try: self._conn.close()
                    except Exception: pass
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._conn = sqlite3.connect(resolved, check_same_thread=False)
                for sql in ("PRAGMA journal_mode=WAL", "PRAGMA synchronous=NORMAL", "CREATE TABLE IF NOT EXISTS blobs (sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL, data BLOB NOT NULL)"):
                    self._conn.execute(sql)
                self._conn.commit()
                self._conn_key = (resolved, os.stat(resolved).st_ino)
            yield self._conn
            self._conn.commit()

    def put(self, sha256: str, data: bytes) -> None:
        import sqlite3
        with self._use_conn() as conn:
            conn.execute("INSERT OR IGNORE INTO blobs (sha256, size, data) VALUES (?, ?, ?)", (sha256, len(data), sqlite3.Binary(data)))

    def get(self, sha256: str) -> bytes:
        with self._use_conn() as conn:
            row = conn.execute("SELECT data FROM blobs WHERE sha256=?", (sha256,)).fetchone()
        if row is None:
            raise KeyError(sha256)
        return bytes(row[0])

    def exists(self, sha256: str) -> bool:
        with self._use_conn() as conn:
            return conn.execute("SELECT 1 FROM blobs WHERE sha256=?", (sha256,)).fetchone() is not None


def blob_store_for(storage: Any) -> BlobStore | None:
    p = getattr(storage, "blob_store", None)
    return None if p is None else (p() if callable(p) else p)


def _sha256(data: bytes) -> str: return hashlib.sha256(data).hexdigest()


def safe_name(name: str) -> str:
    if not isinstance(name, str) or not name or name in {".", ".."} or "/" in name or "\\" in name or len(name) > 255 or any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise FileOutputError(f"Unsafe file name: {name!r}")
    return name


def safe_relpath(path: str) -> str:
    if not isinstance(path, str) or not path or path.startswith("/") or "\\" in path:
        raise FileOutputError(f"Unsafe path in directory: {path!r}")
    for part in path.split("/"):
        safe_name(part)
    return path


def _check_mime(mime: str) -> str:
    if not isinstance(mime, str) or not _MIME.fullmatch(mime): raise FileOutputError(f"Invalid MIME type: {mime!r}")
    return mime


def _check_sha(sha: str) -> str:
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha): raise FileOutputError(f"Invalid sha256: {sha!r}")
    return sha


def _human_size(size: int) -> str:
    val = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024 or unit == "GB": return f"{int(val)} {unit}" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024
    return f"{size} B"


def _materialize_root() -> Path:
    global _MATERIALIZE_ROOT
    if _MATERIALIZE_ROOT is None:
        import tempfile
        _MATERIALIZE_ROOT = Path(tempfile.mkdtemp(prefix="promptmap-files-"))
    return _MATERIALIZE_ROOT


FileSource = Union[bytes, bytearray, str, "os.PathLike[str]", "IO[bytes]"]


class File:
    __slots__ = ("name", "mime", "size", "sha256", "_data", "_store")

    def __init__(self, data: FileSource, name: str | None = None, mime: str | None = None) -> None:
        if isinstance(data, (bytes, bytearray)): raw, dname = bytes(data), "file"
        elif isinstance(data, (str, os.PathLike)): p = Path(data); raw, dname = p.read_bytes(), p.name
        elif hasattr(data, "read"):
            raw = data.read()
            raw = raw.encode("utf-8") if isinstance(raw, str) else raw
            dname = Path(getattr(data, "name", "") or "file").name
        else: raise TypeError(f"promptmap.File() takes bytes, a path, or a binary file object; got {type(data).__name__}.")
        self.name = safe_name(name or dname)
        if mime is None:
            import mimetypes
            mime = mimetypes.guess_type(self.name)[0] or "application/octet-stream"
        self.mime, self.size, self.sha256, self._data, self._store = _check_mime(mime), len(raw), _sha256(raw), raw, None

    @classmethod
    def _stored(cls, sha256: str, name: str, mime: str, size: int, store: BlobStore) -> "File":
        obj = cls.__new__(cls)
        obj.sha256, obj.name, obj.mime = _check_sha(sha256), safe_name(name), _check_mime(mime)
        if not isinstance(size, int) or isinstance(size, bool) or size < 0: raise FileOutputError(f"Invalid file size: {size!r}")
        obj.size, obj._data, obj._store = size, None, store
        return obj

    def read_bytes(self) -> bytes:
        if self._data is not None: return self._data
        if self._store is None: raise FileOutputError(f"File '{self.name}' has no bytes and no blob store.")
        try: data = self._store.get(self.sha256)
        except KeyError: raise BlobMissingError(f"Blob {self.sha256} for file '{self.name}' is missing from the blob store.") from None
        if _sha256(data) != self.sha256: raise FileOutputError(f"Blob {self.sha256} for file '{self.name}' does not match its hash.")
        return data

    @property
    def text(self) -> str: return self.read_bytes().decode("utf-8", errors="replace")
    def open(self) -> "NamedBytesIO": return NamedBytesIO(self.read_bytes(), self.name, sha256=self.sha256, mime=self.mime)
    @property
    def is_image(self) -> bool: return self.mime.startswith("image/")

    @property
    def path(self) -> Path:
        t = _materialize_root() / self.sha256 / self.name
        if not t.exists():
            import stat
            self.save(t.parent)
            t.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        return t

    def save(self, directory: str | Path, name: str | None = None) -> Path:
        t = Path(directory) / safe_name(name or self.name)
        t.parent.mkdir(parents=True, exist_ok=True)
        if t.exists():
            import stat
            t.chmod(stat.S_IWUSR | stat.S_IRUSR)
        t.write_bytes(self.read_bytes())
        return t

    def _persist(self, store: BlobStore) -> None:
        if self._data is not None:
            store.put(self.sha256, self._data)
            self._data, self._store = None, store
        elif self._store is not store and self._store is not None:
            store.put(self.sha256, self.read_bytes())
            self._store = store

    def _manifest(self) -> dict: return {MARKER: "file", "sha256": self.sha256, "name": self.name, "mime": self.mime, "size": self.size}
    def __str__(self) -> str: return f"[file: {self.name} ({self.mime}, {_human_size(self.size)}, sha256:{self.sha256[:12]})]"
    def __repr__(self) -> str: return f"File(name={self.name!r}, mime={self.mime!r}, size={self.size}, sha256={self.sha256[:12]!r})"
    def __eq__(self, o: object) -> bool: return isinstance(o, File) and (self.sha256, self.name, self.mime) == (o.sha256, o.name, o.mime)
    def __hash__(self) -> int: return hash((self.sha256, self.name, self.mime))


class Dir:
    __slots__ = ("name", "entries", "sha256")

    def __init__(self, source: "str | os.PathLike[str] | dict[str, bytes | File]", name: str | None = None) -> None:
        entries: dict[str, File] = {}
        if isinstance(source, dict):
            for rel, val in source.items():
                rel = safe_relpath(str(PurePosixPath(rel)))
                leaf = PurePosixPath(rel).name
                if isinstance(val, File):
                    if val.name == leaf: f = val
                    else:
                        f = File.__new__(File)
                        f.name, f.mime, f.size, f.sha256, f._data, f._store = safe_name(leaf), val.mime, val.size, val.sha256, val._data, val._store
                else:
                    f = File(val, name=leaf)
                entries[rel] = f
            dname = "dir"
        elif isinstance(source, (str, os.PathLike)):
            root = Path(source)
            if not root.is_dir(): raise FileOutputError(f"promptmap.Dir(): '{root}' is not a directory.")
            for p in sorted(root.rglob("*")):
                if p.is_symlink(): raise FileOutputError(f"promptmap.Dir(): refusing symlink '{p}'.")
                if p.is_file(): entries[safe_relpath(p.relative_to(root).as_posix())] = File(p)
            dname = root.resolve().name or "dir"
        else: raise TypeError(f"promptmap.Dir() takes a directory path or a dict of relative path → bytes; got {type(source).__name__}.")
        self.name, self.entries = safe_name(name or dname), dict(sorted(entries.items()))
        self.sha256 = _tree_hash(self.entries)

    @classmethod
    def _stored(cls, name: str, entries: dict[str, File], sha256: str) -> "Dir":
        obj = cls.__new__(cls)
        obj.name, obj.entries, obj.sha256 = safe_name(name), dict(sorted(entries.items())), _check_sha(sha256)
        if _tree_hash(obj.entries) != obj.sha256: raise FileOutputError(f"Directory '{name}' does not match its tree hash.")
        return obj

    def files(self) -> list[File]: return list(self.entries.values())
    def __iter__(self) -> Iterator[File]: return iter(self.entries.values())
    def __len__(self) -> int: return len(self.entries)
    def __getitem__(self, rel: str) -> File: return self.entries[rel]
    @property
    def size(self) -> int: return sum(f.size for f in self.entries.values())

    @property
    def path(self) -> Path:
        t = _materialize_root() / self.sha256 / self.name
        if not t.exists(): self.save(t.parent)
        return t

    def save(self, directory: str | Path) -> Path:
        root = Path(directory) / self.name
        for rel, f in self.entries.items():
            f.save(root.joinpath(*PurePosixPath(rel).parts[:-1]))
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _persist(self, store: BlobStore) -> None:
        for f in self.entries.values(): f._persist(store)

    def _manifest(self) -> dict:
        return {MARKER: "dir", "sha256": self.sha256, "name": self.name, "entries": {rel: {"sha256": f.sha256, "mime": f.mime, "size": f.size} for rel, f in self.entries.items()}}

    def __str__(self) -> str:
        n = len(self.entries)
        lines = [f"[dir: {self.name} ({n} file{'s' if n != 1 else ''}, {_human_size(self.size)}, sha256:{self.sha256[:12]})]"] + [f"  - {rel} ({f.mime}, {_human_size(f.size)})" for rel, f in list(self.entries.items())[:_LISTING_LIMIT]]
        if n > _LISTING_LIMIT: lines.append(f"  - … {n - _LISTING_LIMIT} more")
        return "\n".join(lines)

    def __repr__(self) -> str: return f"Dir(name={self.name!r}, files={len(self.entries)}, sha256={self.sha256[:12]!r})"
    def __eq__(self, o: object) -> bool: return isinstance(o, Dir) and (self.sha256, self.name) == (o.sha256, o.name)
    def __hash__(self) -> int: return hash((self.sha256, self.name))


class Output:
    __slots__ = ("text", "files")

    def __init__(self, text: str = "", files: "list[File | Dir] | dict[str, File | Dir] | None" = None) -> None:
        if not isinstance(text, str): raise TypeError(f"promptmap.Output text must be a str; got {type(text).__name__}.")
        self.text, self.files = text, {}
        for item in (files.values() if isinstance(files, dict) else (files or [])):
            if not isinstance(item, (File, Dir)): raise TypeError(f"promptmap.Output files must be promptmap.File or promptmap.Dir; got {type(item).__name__}.")
            if item.name in self.files: raise FileOutputError(f"promptmap.Output has two files named '{item.name}'.")
            self.files[item.name] = item

    def _persist(self, store: BlobStore) -> None:
        for item in self.files.values(): item._persist(store)

    def __str__(self) -> str:
        h = "\n".join(str(item) for item in self.files.values())
        return (f"{self.text}\n\n{h}" if self.text else h) if h else self.text

    def __repr__(self) -> str: return f"Output(text={self.text[:40]!r}, files={list(self.files)!r})"
    def __eq__(self, o: object) -> bool: return isinstance(o, Output) and (self.text, self.files) == (o.text, o.files)


def _tree_hash(entries: dict[str, File]) -> str:
    d = hashlib.sha256()
    for rel in sorted(entries): d.update(rel.encode("utf-8") + b"\x00" + entries[rel].sha256.encode("ascii") + b"\n")
    return d.hexdigest()


class NamedBytesIO(io.BytesIO):
    def __init__(self, data: bytes, name: str, sha256: str | None = None, mime: str | None = None) -> None:
        super().__init__(data)
        self.name, self.sha256, self.mime = name, sha256, mime


_RICH = (File, Dir, Output)


def contains_files(v: Any) -> bool:
    if isinstance(v, str): return False
    if isinstance(v, _RICH): return True
    if isinstance(v, dict): return any(contains_files(x) for x in v.values())
    return isinstance(v, (list, tuple)) and any(contains_files(x) for x in v)


def iter_files(v: Any, prefix: str = "") -> Iterator[tuple[str, File]]:
    join = lambda lbl: f"{prefix}.{lbl}" if prefix else lbl
    if isinstance(v, File): yield (prefix or v.name), v
    elif isinstance(v, Dir):
        base = prefix or v.name
        for rel, f in v.entries.items(): yield f"{base}/{rel}", f
    elif isinstance(v, Output):
        for n, it in v.files.items(): yield from iter_files(it, join(n) if prefix else n)
    elif isinstance(v, dict):
        for k, it in v.items(): yield from iter_files(it, join(str(k)))
    elif isinstance(v, (list, tuple)):
        for i, it in enumerate(v): yield from iter_files(it, join(str(i)))


def persist_files(v: Any, store: BlobStore) -> None:
    if isinstance(v, _RICH): v._persist(store)
    elif isinstance(v, dict):
        for it in v.values(): persist_files(it, store)
    elif isinstance(v, (list, tuple)):
        for it in v: persist_files(it, store)


def display_text(v: Any) -> str:
    if isinstance(v, Output): return v.text
    if isinstance(v, str): return v
    if isinstance(v, (File, Dir)): return ""
    return json.dumps(to_jsonable(v), indent=2)


def to_jsonable(v: Any) -> Any:
    if isinstance(v, (File, Dir)):
        m = v._manifest(); m["type"] = m.pop(MARKER); return m
    if isinstance(v, Output): return {"type": "output", "text": v.text, "files": {k: to_jsonable(x) for k, x in v.files.items()}}
    if isinstance(v, dict): return {k: to_jsonable(x) for k, x in v.items()}
    return [to_jsonable(x) for x in v] if isinstance(v, (list, tuple)) else v


def encode_output(v: Any) -> str:
    if isinstance(v, str): return _TEXT_ESCAPE_PREFIX + v if v.startswith("$promptmap:") else v
    return ENVELOPE_PREFIX + json.dumps(_to_wire(v), sort_keys=True) if contains_files(v) else json.dumps(v)


def _to_wire(v: Any) -> Any:
    if isinstance(v, (File, Dir)):
        if isinstance(v, File) and v._store is None: raise FileOutputError(f"File '{v.name}' was encoded before being stored.")
        return v._manifest()
    if isinstance(v, Output): return {MARKER: "output", "text": v.text, "files": {n: _to_wire(i) for n, i in v.files.items()}}
    if isinstance(v, dict):
        out = {}
        for k, it in v.items():
            if not isinstance(k, str): raise FileOutputError(f"Output dict keys must be strings; got {k!r}.")
            out["$" + k if _MARKER_KEY.fullmatch(k) else k] = _to_wire(it)
        return out
    return [_to_wire(i) for i in v] if isinstance(v, (list, tuple)) else v


def decode_output(raw: str | None, store: BlobStore | None, check_blobs: bool = False) -> Any:
    if raw is None: return None
    if raw.startswith(_TEXT_ESCAPE_PREFIX): return raw[len(_TEXT_ESCAPE_PREFIX):]
    if not raw.startswith(ENVELOPE_PREFIX): return raw
    if store is None: raise FileOutputError("This output holds files but no blob store is available.")
    try: data = json.loads(raw[len(ENVELOPE_PREFIX):])
    except json.JSONDecodeError as exc: raise FileOutputError(f"Corrupt stored output: {exc}") from exc
    val = _from_wire(data, store)
    if check_blobs:
        for _, f in iter_files(val):
            if not store.exists(f.sha256): raise BlobMissingError(f"Blob {f.sha256} for '{f.name}' is missing.")
    return val


def _from_wire(data: Any, store: BlobStore) -> Any:
    if isinstance(data, list): return [_from_wire(i, store) for i in data]
    if not isinstance(data, dict): return data
    if MARKER not in data:
        return {(k[1:] if _ESCAPED_MARKER_KEY.fullmatch(k) else k): _from_wire(v, store) for k, v in data.items()}
    kind = data.get(MARKER)
    if kind == "file": return File._stored(data.get("sha256"), data.get("name"), data.get("mime"), data.get("size"), store)
    if kind == "dir":
        if not isinstance(raw := data.get("entries"), dict): raise FileOutputError("Stored directory has no entries.")
        entries = {}
        for rel, meta in raw.items():
            rel = safe_relpath(rel)
            if not isinstance(meta, dict): raise FileOutputError(f"Stored directory entry {rel!r} is malformed.")
            entries[rel] = File._stored(meta.get("sha256"), PurePosixPath(rel).name, meta.get("mime"), meta.get("size"), store)
        return Dir._stored(data.get("name"), entries, data.get("sha256"))
    if kind == "output":
        text, files = data.get("text", ""), data.get("files") or {}
        if not isinstance(text, str) or not isinstance(files, dict): raise FileOutputError("Stored output is malformed.")
        items = [_from_wire(i, store) for i in files.values()]
        if not all(isinstance(i, (File, Dir)) for i in items): raise FileOutputError("Stored output lists something that is not a file.")
        return Output(text, files=items)
    raise FileOutputError(f"Unknown stored object type: {kind!r}")


def split_model_path(name: str, model_names: "set[str] | dict") -> tuple[str, list[str]] | None:
    parts = name.split(".")
    for cut in range(len(parts), 0, -1):
        if (head := ".".join(parts[:cut])) in model_names: return head, parts[cut:]
    return None


def select_path(value: Any, path: list[str], label: str) -> Any:
    for step in path:
        if isinstance(value, Output): value = value.files.get(step, _MISSING)
        elif isinstance(value, Dir): value = value.entries.get(step, _MISSING)
        elif isinstance(value, dict): value = value.get(step, _MISSING)
        elif isinstance(value, list) and step.isdigit() and int(step) < len(value): value = value[int(step)]
        else: value = _MISSING
        if value is _MISSING: raise FileOutputError(f"promptfile '{label}': '{step}' not found in the upstream output.")
    return value


def export_files(value: Any, directory: str | Path) -> list[Path]:
    root, written, taken = Path(directory), [], set()
    for label, f in iter_files(value):
        rel = safe_relpath(label) if "/" in label else (safe_name(f"{label.replace('.', '-')}-{f.name}") if f.name in taken else f.name)
        taken.add(rel)
        parts = PurePosixPath(rel).parts
        written.append(f.save(root.joinpath(*parts[:-1]), parts[-1]))
    return written
