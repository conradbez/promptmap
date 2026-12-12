"""Agent step cache: replay mini-swe-agent LLM steps across interrupted runs."""

from __future__ import annotations

import hashlib, json, os, re, shutil, sqlite3, tempfile, time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_MAX_AGE_DAYS, _KEY_VERSION = 30, 2
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
_VOLATILE = [(re.compile(p), r) for p, r in [
    (r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?", "<time>"),
    (_MONTH + r"\s+\d{1,2}\s+(?:\d{1,2}:\d{2}(?::\d{2})?(?:\s+[A-Z]{2,5})?(?:\s+\d{4})?|\d{4})", "<time>"),
    (r"(?<![\d:])\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?(?![\d:])", "<time>"),
    (r"(?<![\w.])\d+(?:\.\d+)?\s?(?:ns|us|µs|ms|s|secs?|seconds?)\b", "<duration>"),
    (r"(?<![\w.])\d+(?:\.\d+)?\s?[kKMGT]?i?B/s\b", "<rate>"),
    (r"\b0x[0-9a-fA-F]{6,}\b", "<addr>"), (r"\btmp[a-z0-9_]{6,}\b", "tmp<rand>"),
    (r"\b(promptmap-(?:coding-)?agent-)[a-z0-9_]{6,}\b", r"\1<rand>"), (r"[━─█▉▊▋▌▍▎▏░▒▓■#=]{8,}", "<bar>"),
]]


def cache_path() -> Path | None:
    ov = os.getenv("PROMPTMAP_AGENT_STEP_CACHE", "").strip()
    if ov.lower() in ("0", "off", "false", "no"): return None
    if ov: return Path(ov).expanduser()
    from promptmap import db
    return db.db_path().parent / "agent_steps.db"


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("CREATE TABLE IF NOT EXISTS agent_steps (key TEXT PRIMARY KEY, model_name TEXT NOT NULL, response TEXT NOT NULL, used_at REAL NOT NULL)")
    return conn


def normalise(text: str) -> str:
    for pat, repl in _VOLATILE: text = pat.sub(repl, text)
    return text


def _normalise_message(msg: Any) -> Any:
    if not isinstance(msg, dict) or msg.get("role") == "assistant": return msg
    c = msg.get("content")
    if isinstance(c, str): return {**msg, "content": normalise(c)}
    if isinstance(c, list): return {**msg, "content": [{**p, "text": normalise(p["text"])} if isinstance(p, dict) and isinstance(p.get("text"), str) else p for p in c]}
    return msg


def step_key(llm_name: str, messages: list, kwargs: dict) -> str:
    blob = json.dumps({"v": _KEY_VERSION, "model": llm_name, "messages": list(messages[:2]) + [_normalise_message(m) for m in messages[2:]], "kwargs": kwargs}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def wrap_query(model: Any, model_name: str) -> None:
    path, query = cache_path(), getattr(model, "_query", None)
    if path is None or query is None: return
    llm_name = str(getattr(getattr(model, "config", None), "model_name", ""))
    with _connect(path) as conn:
        conn.execute("DELETE FROM agent_steps WHERE used_at < ?", (time.time() - _MAX_AGE_DAYS * 86400,))

    def cached_query(messages: list, **kwargs: Any) -> Any:
        key = step_key(llm_name, messages, kwargs)
        with _connect(path) as conn:
            if (row := conn.execute("SELECT response FROM agent_steps WHERE key=?", (key,)).fetchone()) is not None:
                conn.execute("UPDATE agent_steps SET used_at=? WHERE key=?", (time.time(), key))
                import litellm
                return litellm.ModelResponse(**json.loads(row[0]))
        resp = query(messages, **kwargs)
        try: data = json.dumps(resp.model_dump(mode="json"))
        except Exception: return resp
        with _connect(path) as conn:
            conn.execute("INSERT OR REPLACE INTO agent_steps (key, model_name, response, used_at) VALUES (?, ?, ?, ?)", (key, model_name, data, time.time()))
        return resp

    model._query = cached_query


def clear(models: list[str] | None = None) -> int:
    if (path := cache_path()) is None or not path.exists(): return 0
    with _connect(path) as conn:
        if models is None: return conn.execute("DELETE FROM agent_steps").rowcount
        return 0 if not models else conn.execute(f"DELETE FROM agent_steps WHERE model_name IN ({','.join('?' * len(models))})", models).rowcount


@contextmanager
def scratch_dir(prefix: str, key: str) -> Iterator[Path]:
    path = Path(tempfile.gettempdir()) / f"{prefix}{hashlib.sha256(key.encode()).hexdigest()[:16]}"
    lock = None
    try:
        import fcntl
        lock = open(path.with_name(path.name + ".lock"), "w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        if lock is not None: lock.close(); lock = None
    if lock is None: path = Path(tempfile.mkdtemp(prefix=prefix))
    else: shutil.rmtree(path, ignore_errors=True); path.mkdir()
    try: yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
        if lock is not None: lock.close()
