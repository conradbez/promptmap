"""SQLite-backed storage backend with persistent connection, batching, and single-query cache reads."""

from __future__ import annotations

import hashlib, json, os, sqlite3, threading, time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from promptmap.run_ids import template_hash
from promptmap.tokens import add_tokens

if TYPE_CHECKING:
    from promptmap.files import BlobStore

_LATE_COLUMNS = {"llm_output_validated": "TEXT"}
_ADDED_COLUMNS = {
    "model_results": {"spent_tokens": "INTEGER", "cache_spent_tokens": "INTEGER", "template_hash": "TEXT", "cache_label": "TEXT"},
    "runs": {"map_hash": "TEXT", "run_hash": "TEXT"},
}
_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, run_date TEXT NOT NULL, created_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'running', completed_at TEXT, model_count INTEGER NOT NULL DEFAULT 0, git_sha TEXT, map_hash TEXT, run_hash TEXT);
CREATE TABLE IF NOT EXISTS model_results (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(run_id), model_name TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', prompt_template TEXT, template_hash TEXT, prompt_rendered TEXT, prompt_hash TEXT, llm_output TEXT, llm_output_validated TEXT, cached INTEGER NOT NULL DEFAULT 0, started_at TEXT, completed_at TEXT, execution_ms INTEGER, error TEXT, depends_on TEXT NOT NULL DEFAULT '[]', model_type TEXT NOT NULL DEFAULT '', config TEXT NOT NULL DEFAULT '{}', spent_tokens INTEGER, cache_spent_tokens INTEGER, cache_label TEXT);
CREATE INDEX IF NOT EXISTS idx_model_results_run ON model_results (run_id, model_name);
CREATE INDEX IF NOT EXISTS idx_model_results_prompt_hash ON model_results (prompt_hash, completed_at DESC);
CREATE TABLE IF NOT EXISTS test_results (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(run_id), test_name TEXT NOT NULL, status TEXT NOT NULL, prompt_rendered TEXT, llm_output TEXT, error TEXT, started_at TEXT, completed_at TEXT, execution_ms INTEGER);
CREATE INDEX IF NOT EXISTS idx_test_results_run ON test_results (run_id, test_name);
CREATE TABLE IF NOT EXISTS chat_turns (id INTEGER PRIMARY KEY AUTOINCREMENT, model_name TEXT NOT NULL, thread INTEGER NOT NULL DEFAULT 0, idx INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, run_id TEXT);
CREATE INDEX IF NOT EXISTS idx_chat_turns_model ON chat_turns (model_name, thread, idx);
CREATE TABLE IF NOT EXISTS chat_threads (model_name TEXT PRIMARY KEY, thread INTEGER NOT NULL);
"""


def _uuid4() -> str:
    b = bytearray(os.urandom(16))
    b[6], b[8] = (b[6] & 0x0F) | 0x40, (b[8] & 0x3F) | 0x80
    h = b.hex()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


class StaleDatabaseError(RuntimeError): pass


class SQLiteStorageBackend:
    def __init__(self, path: str | Path | None = None, blob_store: "BlobStore | None" = None) -> None:
        self._db_path = Path(path) if path is not None else Path(".promptmap") / "promptmap.db"
        self._blob_store, self._conn, self._conn_key, self._schema_key = blob_store, None, None, None
        self._tx_depth, self._lock, self._started = 0, threading.RLock(), {}

    def db_path(self) -> Path: return self._db_path
    def set_blob_store(self, store: "BlobStore | None") -> None: self._blob_store = store

    def blob_store(self) -> "BlobStore":
        if self._blob_store is None:
            from promptmap.files import SQLiteBlobStore
            self._blob_store = SQLiteBlobStore(self._db_path, backend=self)
        return self._blob_store

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try: self._conn.close()
                except Exception: pass
                self._conn = self._conn_key = self._schema_key = None; self._tx_depth = 0

    def _ensure_conn(self) -> sqlite3.Connection:
        resolved = str(self._db_path.resolve())
        try: ino = os.stat(resolved).st_ino
        except FileNotFoundError: ino = -1
        if self._conn is not None and self._conn_key == (resolved, ino) and ino != -1:
            return self._conn
        if self._conn is not None:
            try: self._conn.close()
            except Exception: pass
            self._conn = self._schema_key = None; self._tx_depth = 0
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(resolved, detect_types=sqlite3.PARSE_DECLTYPES, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "temp_store=MEMORY", "foreign_keys=ON"):
            conn.execute(f"PRAGMA {pragma}")
        self._conn, self._conn_key = conn, (resolved, os.stat(resolved).st_ino)
        return conn

    @contextmanager
    def transaction(self):
        with self._lock: self._ensure_conn(); self._tx_depth += 1
        try:
            yield
            with self._lock:
                if self._tx_depth == 1 and self._conn is not None: self._conn.commit()
        except Exception:
            with self._lock:
                if self._tx_depth == 1 and self._conn is not None: self._conn.rollback()
            raise
        finally:
            with self._lock: self._tx_depth = max(0, self._tx_depth - 1)

    @contextmanager
    def get_conn(self):
        with self._lock:
            conn = self._ensure_conn()
            try:
                yield conn
                if self._tx_depth == 0: conn.commit()
            except Exception:
                if self._tx_depth == 0: conn.rollback()
                raise

    def init_db(self) -> None:
        with self._lock:
            conn = self._ensure_conn()
            if self._schema_key == self._conn_key: return
            uv, sv = conn.execute("PRAGMA user_version").fetchone()[0], conn.execute("PRAGMA schema_version").fetchone()[0]
            if uv > 0 and uv == sv: self._schema_key = self._conn_key; return
            conn.executescript(_SCHEMA_SQL)
            for table, added in _ADDED_COLUMNS.items():
                present = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
                for name, typ in added.items():
                    if name not in present: conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(model_results)")}
            if (missing := {n: t for n, t in _LATE_COLUMNS.items() if n not in cols}):
                alters = " ".join(f"ALTER TABLE model_results ADD COLUMN {n} {t};" for n, t in missing.items())
                raise StaleDatabaseError(f"'{self._db_path}' predates the current schema (missing: {', '.join(sorted(missing))}).\nDelete it:\n    rm {self._db_path}\nOr alter:\n    sqlite3 {self._db_path} \"{alters}\"")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_model_results_template_hash ON model_results (template_hash, model_name, completed_at DESC)")
            conn.execute(f"PRAGMA user_version = {conn.execute('PRAGMA schema_version').fetchone()[0]}")
            conn.commit()
            self._schema_key = self._conn_key

    def _exec(self, sql: str, params=()):
        with self.get_conn() as conn: return conn.execute(sql, params)

    def create_run(self, model_count: int, git_sha: Optional[str] = None) -> str:
        run_id, now = _uuid4(), _now()
        self._exec("INSERT INTO runs (run_id, run_date, created_at, status, model_count, git_sha) VALUES (?, ?, ?, 'running', ?, ?)", (run_id, now[:10], now, model_count, git_sha))
        return run_id

    def record_run_ids(self, run_id: str, map_hash: str, run_hash: str) -> None:
        self._exec("UPDATE runs SET map_hash=?, run_hash=? WHERE run_id=?", (map_hash, run_hash, run_id))

    def finish_run(self, run_id: str, status: str) -> None:
        self._started = {k: v for k, v in self._started.items() if k[0] != run_id}
        self._exec("UPDATE runs SET status=?, completed_at=? WHERE run_id=?", (status, _now(), run_id))

    def get_latest_successful_run(self) -> Optional[sqlite3.Row]:
        return self._exec("SELECT * FROM runs WHERE status IN ('success', 'partial') ORDER BY created_at DESC, rowid DESC LIMIT 1").fetchone()

    def record_test_result(self, run_id: str, r) -> None:
        self._exec("INSERT INTO test_results (run_id, test_name, status, prompt_rendered, llm_output, error, completed_at, execution_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (run_id, r.test_name, r.status, r.prompt_rendered, r.llm_output, r.error or None, _now(), r.execution_ms))

    def get_test_results(self, run_id: str) -> list[sqlite3.Row]:
        return self._exec("SELECT * FROM test_results WHERE run_id=? ORDER BY id", (run_id,)).fetchall()

    def get_model_outputs_from_run(self, run_id: str, model_names: list[str]) -> dict[str, str]:
        if not model_names: return {}
        rows = self._exec(f"SELECT model_name, COALESCE(llm_output_validated, llm_output) AS llm_output FROM model_results WHERE run_id=? AND model_name IN ({','.join('?' * len(model_names))}) AND status='success'", (run_id, *model_names)).fetchall()
        return {r["model_name"]: r["llm_output"] for r in rows}

    def get_cached_entry(self, cache_key: str) -> tuple[str, int | None] | None:
        row = self._exec("SELECT llm_output, spent_tokens, cache_spent_tokens FROM model_results WHERE prompt_hash=? AND status='success' ORDER BY completed_at DESC LIMIT 1", (_hash(cache_key),)).fetchone()
        return None if row is None else (row["llm_output"], add_tokens(row["spent_tokens"], row["cache_spent_tokens"]))

    def get_cached_llm_output(self, cache_key: str) -> Optional[str]: return None if (h := self.get_cached_entry(cache_key)) is None else h[0]
    def get_cached_token_usage(self, cache_key: str) -> int | None: return None if (h := self.get_cached_entry(cache_key)) is None else h[1]

    def get_latest_output(self, model_name: str, run_id: str | None = None) -> Optional[sqlite3.Row]:
        return self._exec("SELECT run_id, llm_output, llm_output_validated, completed_at FROM model_results WHERE model_name=? AND status='success' AND (? IS NULL OR run_id=?) ORDER BY completed_at DESC, id DESC LIMIT 1", (model_name, run_id, run_id)).fetchone()

    def get_previous_result(self, model_name: str, template_hash: str | None, exclude_run_id: str | None = None) -> Optional[sqlite3.Row]:
        return self._exec("SELECT run_id, status, prompt_rendered, COALESCE(llm_output_validated, llm_output) AS llm_output, llm_output AS llm_output_raw FROM model_results WHERE template_hash IS NOT NULL AND (? IS NULL OR template_hash=?) AND model_name=? AND status IN ('success', 'error') AND run_id!=? ORDER BY completed_at DESC, id DESC LIMIT 1", (template_hash, template_hash, model_name, exclude_run_id or "")).fetchone()

    def upsert_model_pending(self, run_id: str, model_name: str, prompt_template: str, depends_on: list[str], model_type: str = "", config: dict | None = None) -> None:
        self._exec("INSERT INTO model_results (run_id, model_name, status, prompt_template, template_hash, depends_on, model_type, config) VALUES (?, ?, 'pending', ?, ?, ?, ?, ?)", (run_id, model_name, prompt_template, template_hash(prompt_template), json.dumps(depends_on), model_type, json.dumps(config or {}, sort_keys=True)))

    def upsert_models_pending(self, run_id: str, specs) -> None:
        rows = [(run_id, s.name, s.source, template_hash(s.source), json.dumps(s.depends_on), s.model_type, json.dumps(s.config or {}, sort_keys=True)) for s in specs]
        with self.get_conn() as conn:
            conn.executemany("INSERT INTO model_results (run_id, model_name, status, prompt_template, template_hash, depends_on, model_type, config) VALUES (?, ?, 'pending', ?, ?, ?, ?, ?)", rows)

    def mark_model_running(self, run_id: str, model_name: str) -> None:
        self._started[(run_id, model_name)] = time.monotonic()
        self._exec("UPDATE model_results SET status='running', started_at=? WHERE run_id=? AND model_name=?", (_now(), run_id, model_name))

    def mark_model_success(self, run_id: str, model_name: str, prompt_rendered: str, llm_output: str, cache_key: str | None = None, cached: bool = False, *, cache_label: str | None = None, spent_tokens: int | None = None, cache_spent_tokens: int | None = None) -> None:
        now, started_mono = _now(), self._started.pop((run_id, model_name), None)
        with self.get_conn() as conn:
            if started_mono is not None: elapsed = int((time.monotonic() - started_mono) * 1000)
            else:
                row = conn.execute("SELECT started_at FROM model_results WHERE run_id=? AND model_name=?", (run_id, model_name)).fetchone()
                elapsed = _elapsed_ms(row["started_at"] if row else None, now)
            conn.execute(
                "UPDATE model_results SET status='success', prompt_rendered=?, prompt_hash=?, llm_output=?, completed_at=?, execution_ms=?, cached=?, cache_label=COALESCE(?, cache_label), spent_tokens=COALESCE(?, spent_tokens), cache_spent_tokens=COALESCE(?, cache_spent_tokens) WHERE run_id=? AND model_name=?",
                (prompt_rendered, _hash(cache_key or prompt_rendered), llm_output, now, elapsed, int(cached), cache_label or None, spent_tokens, cache_spent_tokens, run_id, model_name),
            )

    def record_validated_output(self, run_id: str, model_name: str, output: str) -> None: self._exec("UPDATE model_results SET llm_output_validated=? WHERE run_id=? AND model_name=?", (output, run_id, model_name))
    def record_cache_label(self, run_id: str, model_name: str, label: str) -> None: self._exec("UPDATE model_results SET cache_label=? WHERE run_id=? AND model_name=?", (label, run_id, model_name))
    def record_token_usage(self, run_id: str, model_name: str, spent_tokens: int | None = None, cache_spent_tokens: int | None = None) -> None: self._exec("UPDATE model_results SET spent_tokens=?, cache_spent_tokens=? WHERE run_id=? AND model_name=?", (spent_tokens, cache_spent_tokens, run_id, model_name))

    def mark_model_error(self, run_id: str, model_name: str, error: str) -> None:
        self._started.pop((run_id, model_name), None)
        self._exec("UPDATE model_results SET status='error', completed_at=?, error=? WHERE run_id=? AND model_name=?", (_now(), error, run_id, model_name))

    def mark_model_skipped(self, run_id: str, model_name: str) -> None: self._exec("UPDATE model_results SET status='skipped' WHERE run_id=? AND model_name=?", (run_id, model_name))
    def get_run_results(self, run_id: str) -> list[sqlite3.Row]: return self._exec("SELECT * FROM model_results WHERE run_id=? ORDER BY id", (run_id,)).fetchall()
    def get_latest_runs(self, limit: int = 10) -> list[sqlite3.Row]: return self._exec("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()

    def get_all_run_results(self) -> dict[str, list[sqlite3.Row]]:
        out: dict[str, list[sqlite3.Row]] = {}
        for r in self._exec("SELECT * FROM model_results ORDER BY id").fetchall(): out.setdefault(r["run_id"], []).append(r)
        return out

    def model_has_results(self, model_name: str) -> bool:
        return self._exec("SELECT 1 FROM model_results WHERE model_name=? OR model_name LIKE ? ESCAPE '\\' LIMIT 1", (model_name, _like_prefix(model_name) + "[%")).fetchone() is not None

    def rename_model(self, old: str, new: str, retemplate: dict[str, tuple[str, str]] | None = None) -> int:
        like, old_json, new_json = _like_prefix(old) + "[%", json.dumps(old), json.dumps(new)
        with self.get_conn() as conn:
            moved = conn.execute("UPDATE model_results SET model_name=? WHERE model_name=?", (new, old)).rowcount
            moved += conn.execute("UPDATE model_results SET model_name=? || substr(model_name, ?) WHERE model_name LIKE ? ESCAPE '\\'", (new, len(old) + 1, like)).rowcount
            conn.execute("UPDATE model_results SET depends_on=replace(depends_on, ?, ?) WHERE instr(depends_on, ?) > 0", (old_json, new_json, old_json))
            for name, (before, after) in (retemplate or {}).items():
                conn.execute("UPDATE model_results SET prompt_template=?, template_hash=? WHERE model_name=? AND template_hash=?", (after, template_hash(after), name, template_hash(before)))
            for table in ("chat_turns", "chat_threads"):
                conn.execute(f"UPDATE {table} SET model_name=? WHERE model_name=?", (new, old))
                conn.execute(f"UPDATE {table} SET model_name=? || substr(model_name, ?) WHERE model_name LIKE ? ESCAPE '\\'", (new, len(old) + 1, like))
            return moved

    def clear_cache(self, models: list[str] | None = None, previous: bool = False) -> int:
        sets = "prompt_hash = NULL" + (", template_hash = NULL" if previous else "")
        live = "prompt_hash IS NOT NULL" + (" OR template_hash IS NOT NULL" if previous else "")
        sql, params = f"UPDATE model_results SET {sets} WHERE ({live})", []
        if models is not None:
            if not models: return 0
            sql += f" AND model_name IN ({','.join('?' * len(models))})"; params = list(models)
        return self._exec(sql, params).rowcount

    def chat_thread(self, model_name: str) -> int:
        row = self._exec("SELECT thread FROM chat_threads WHERE model_name=?", (model_name,)).fetchone()
        return row["thread"] if row else 0

    def get_chat_turns(self, model_name: str, thread: int | None = None) -> list[dict]:
        rows = self._exec("SELECT role, content, run_id FROM chat_turns WHERE model_name=? AND thread=? ORDER BY idx", (model_name, self.chat_thread(model_name) if thread is None else thread)).fetchall()
        return [{"role": r["role"], "content": r["content"], "run_id": r["run_id"]} for r in rows]

    def commit_chat_turns(self, model_name: str, run_id: str, append: list[dict], replace_last: str | None = None) -> None:
        thread = self.chat_thread(model_name)
        with self.get_conn() as conn:
            last = conn.execute("SELECT id, idx FROM chat_turns WHERE model_name=? AND thread=? ORDER BY idx DESC LIMIT 1", (model_name, thread)).fetchone()
            next_idx = last["idx"] + 1 if last else 0
            if replace_last is not None and last is not None: conn.execute("UPDATE chat_turns SET content=?, run_id=? WHERE id=?", (replace_last, run_id, last["id"]))
            for off, t in enumerate(append): conn.execute("INSERT INTO chat_turns (model_name, thread, idx, role, content, run_id) VALUES (?, ?, ?, ?, ?, ?)", (model_name, thread, next_idx + off, t["role"], t["content"], run_id))

    def reset_chat(self, model_name: str) -> int:
        with self.get_conn() as conn:
            names = {model_name} | {r["model_name"] for r in conn.execute("SELECT DISTINCT model_name FROM chat_turns WHERE model_name LIKE ? ESCAPE '\\'", (_like_prefix(model_name) + "[%",))}
            new_thread = 0
            for name in sorted(names):
                row = conn.execute("SELECT MAX(t) AS t FROM (SELECT MAX(thread) AS t FROM chat_turns WHERE model_name=? UNION ALL SELECT thread FROM chat_threads WHERE model_name=?)", (name, name)).fetchone()
                thread = (row["t"] if row and row["t"] is not None else -1) + 1
                conn.execute("INSERT INTO chat_threads (model_name, thread) VALUES (?, ?) ON CONFLICT(model_name) DO UPDATE SET thread=excluded.thread", (name, thread))
                if name == model_name: new_thread = thread
            return new_thread


def _like_prefix(text: str) -> str: return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
def _hash(text: str) -> str: return hashlib.sha256(text.encode()).hexdigest()
def _now() -> str: return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _elapsed_ms(started_str: str | None, now_str: str) -> int:
    if not started_str: return 0
    try: return int((datetime.fromisoformat(now_str) - datetime.fromisoformat(started_str)).total_seconds() * 1000)
    except (ValueError, TypeError): return 0
