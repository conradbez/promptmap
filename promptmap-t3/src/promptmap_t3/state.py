"""Runtime state: ``.promptmap/t3/state.sqlite`` plus the project lock.

SQLite is authoritative for execution bindings, publication and recovery.
Definitions (files) are authoritative for desired state; every change seen in
them is recorded here as an immutable revision.
"""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA_VERSION = 1

MIGRATIONS = [
    """
    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE revisions (
        id TEXT PRIMARY KEY, node_id TEXT NOT NULL, seq INTEGER NOT NULL,
        content_hash TEXT NOT NULL, content TEXT NOT NULL,
        graph_revision TEXT NOT NULL, cause TEXT NOT NULL, created_at REAL NOT NULL,
        UNIQUE (node_id, seq)
    );
    CREATE TABLE bindings (
        node_id TEXT PRIMARY KEY, t3_project TEXT NOT NULL, thread_id TEXT NOT NULL,
        link TEXT, run_count INTEGER NOT NULL DEFAULT 0,
        reset_detected INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL
    );
    CREATE TABLE messages (
        id TEXT PRIMARY KEY, node_id TEXT NOT NULL, thread_id TEXT NOT NULL,
        run_id TEXT, text TEXT NOT NULL, imported_at REAL NOT NULL,
        acknowledged_by TEXT, pinned_as TEXT
    );
    CREATE TABLE node_config (
        node_id TEXT PRIMARY KEY, provider TEXT, model TEXT, options TEXT NOT NULL DEFAULT '{}',
        source TEXT NOT NULL, updated_at REAL NOT NULL
    );
    CREATE TABLE executions (
        id TEXT PRIMARY KEY, node_id TEXT NOT NULL, revision_id TEXT NOT NULL,
        attempt INTEGER NOT NULL, retry_of TEXT, cause TEXT NOT NULL,
        fingerprint TEXT NOT NULL, manifest TEXT NOT NULL,
        request_id TEXT NOT NULL UNIQUE, thread_id TEXT, run_id TEXT,
        state TEXT NOT NULL, uncertain INTEGER NOT NULL DEFAULT 0,
        message TEXT NOT NULL, workspace_before TEXT NOT NULL,
        result TEXT, error TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL
    );
    CREATE TABLE publications (
        id TEXT PRIMARY KEY, node_id TEXT NOT NULL, execution_id TEXT NOT NULL UNIQUE,
        digest TEXT NOT NULL, outputs TEXT NOT NULL, artifacts TEXT NOT NULL,
        fingerprint TEXT NOT NULL, manifest TEXT NOT NULL, current INTEGER NOT NULL,
        created_at REAL NOT NULL
    );
    CREATE UNIQUE INDEX one_current_publication ON publications (node_id) WHERE current = 1;
    CREATE TABLE feedback (
        id TEXT PRIMARY KEY, source_execution TEXT NOT NULL, source_node TEXT NOT NULL,
        dest_node TEXT NOT NULL, proposal TEXT NOT NULL, evidence TEXT NOT NULL,
        status TEXT NOT NULL, created_at REAL NOT NULL, decided_at REAL
    );
    CREATE TABLE events (
        seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, node_id TEXT,
        kind TEXT NOT NULL, text TEXT NOT NULL
    );
    """,
]

TERMINAL = ("published", "superseded", "failed", "cancelled")
NONTERMINAL = ("prepared", "submitted", "running", "waiting_input", "validating")
STATES = NONTERMINAL + TERMINAL


class LockedError(RuntimeError):
    pass


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


class State:
    def __init__(self, state_dir: Path):
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "artifacts").mkdir(exist_ok=True)
        (self.dir / "runs").mkdir(exist_ok=True)
        self.db = sqlite3.connect(self.dir / "state.sqlite", isolation_level=None, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self._migrate()
        self._lock_fd: int | None = None

    # -- infrastructure -------------------------------------------------------------

    def _migrate(self) -> None:
        have = self.db.execute("SELECT name FROM sqlite_master WHERE name='meta'").fetchone()
        version = 0
        if have:
            row = self.db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            version = int(row["value"]) if row else 0
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"state.sqlite schema {version} is newer than this pm-t3 ({SCHEMA_VERSION})")
        for i in range(version, SCHEMA_VERSION):
            with self.tx():
                for stmt in MIGRATIONS[i].split(";"):
                    if stmt.strip():
                        self.db.execute(stmt)
                self.db.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)", (str(i + 1),)
                )

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        else:
            self.db.execute("COMMIT")

    def acquire_lock(self) -> None:
        """One coordinator per project: a second build fails instead of racing."""
        if self._lock_fd is not None:
            return
        fd = os.open(self.dir / "coordinator.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise LockedError("another pm-t3 coordinator holds this project's lock")
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        self._lock_fd = fd

    def release_lock(self) -> None:
        if self._lock_fd is not None:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            self._lock_fd = None

    def close(self) -> None:
        self.release_lock()
        self.db.close()

    def event(self, kind: str, text: str, node_id: str | None = None) -> None:
        self.db.execute(
            "INSERT INTO events (at, node_id, kind, text) VALUES (?, ?, ?, ?)", (time.time(), node_id, kind, text)
        )

    def events(self, since: int = 0, limit: int = 500) -> list[dict]:
        rows = self.db.execute("SELECT * FROM events WHERE seq > ? ORDER BY seq LIMIT ?", (since, limit))
        return [dict(r) for r in rows]

    # -- revisions ----------------------------------------------------------------

    def latest_revision(self, node_id: str) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM revisions WHERE node_id=? ORDER BY seq DESC LIMIT 1", (node_id,)
        ).fetchone()

    def revisions(self, node_id: str) -> list[sqlite3.Row]:
        return list(self.db.execute("SELECT * FROM revisions WHERE node_id=? ORDER BY seq", (node_id,)))

    def add_revision(self, node_id: str, content: dict, content_hash: str, graph_revision: str, cause: str) -> str:
        with self.tx():
            row = self.db.execute("SELECT MAX(seq) AS s FROM revisions WHERE node_id=?", (node_id,)).fetchone()
            seq = (row["s"] or 0) + 1
            rid = f"{node_id}@{seq}"
            self.db.execute(
                "INSERT INTO revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (rid, node_id, seq, content_hash, json.dumps(content), graph_revision, cause, time.time()),
            )
            self.event("revision", f"{rid} ({cause})", node_id)
        return rid

    # -- bindings & messages ----------------------------------------------------------

    def binding(self, node_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM bindings WHERE node_id=?", (node_id,)).fetchone()

    def bindings(self) -> dict[str, sqlite3.Row]:
        return {r["node_id"]: r for r in self.db.execute("SELECT * FROM bindings")}

    def bind(self, node_id: str, t3_project: str, thread_id: str, link: str | None) -> None:
        with self.tx():
            self.db.execute(
                "INSERT INTO bindings (node_id, t3_project, thread_id, link, created_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(node_id) DO UPDATE SET thread_id=excluded.thread_id, link=excluded.link, "
                "t3_project=excluded.t3_project",
                (node_id, t3_project, thread_id, link, time.time()),
            )
            self.event("bound", f"thread {thread_id}", node_id)

    def known_message_ids(self, node_id: str) -> set[str]:
        return {r["id"] for r in self.db.execute("SELECT id FROM messages WHERE node_id=?", (node_id,))}

    def import_message(self, node_id: str, thread_id: str, msg_id: str, run_id: str | None, text: str) -> None:
        self.db.execute(
            "INSERT OR IGNORE INTO messages (id, node_id, thread_id, run_id, text, imported_at) VALUES (?, ?, ?, ?, ?, ?)",
            (msg_id, node_id, thread_id, run_id, text, time.time()),
        )

    def unacknowledged(self, node_id: str) -> list[sqlite3.Row]:
        return list(
            self.db.execute(
                "SELECT * FROM messages WHERE node_id=? AND acknowledged_by IS NULL ORDER BY imported_at, id",
                (node_id,),
            )
        )

    def messages(self, node_id: str) -> list[sqlite3.Row]:
        return list(self.db.execute("SELECT * FROM messages WHERE node_id=? ORDER BY imported_at, id", (node_id,)))

    def message(self, msg_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM messages WHERE id=?", (msg_id,)).fetchone()

    # -- model configuration ----------------------------------------------------------------

    def node_config(self, node_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM node_config WHERE node_id=?", (node_id,)).fetchone()

    def set_node_config(self, node_id: str, provider: str | None, model: str | None, options: dict, source: str) -> None:
        self.db.execute(
            "INSERT INTO node_config VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(node_id) DO UPDATE SET "
            "provider=excluded.provider, model=excluded.model, options=excluded.options, "
            "source=excluded.source, updated_at=excluded.updated_at",
            (node_id, provider, model, json.dumps(options or {}, sort_keys=True), source, time.time()),
        )

    # -- executions ------------------------------------------------------------------

    def execution(self, exec_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM executions WHERE id=?", (exec_id,)).fetchone()

    def executions(self, node_id: str | None = None) -> list[sqlite3.Row]:
        if node_id:
            return list(self.db.execute("SELECT * FROM executions WHERE node_id=? ORDER BY created_at", (node_id,)))
        return list(self.db.execute("SELECT * FROM executions ORDER BY created_at"))

    def latest_execution(self, node_id: str) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM executions WHERE node_id=? ORDER BY created_at DESC, rowid DESC LIMIT 1", (node_id,)
        ).fetchone()

    def nonterminal(self) -> list[sqlite3.Row]:
        q = "SELECT * FROM executions WHERE state IN (%s) ORDER BY created_at" % ",".join("?" * len(NONTERMINAL))
        return list(self.db.execute(q, NONTERMINAL))

    def create_execution(self, **kw: Any) -> str:
        eid = new_id("ex")
        now = time.time()
        with self.tx():
            n = self.db.execute("SELECT COUNT(*) AS c FROM executions WHERE node_id=?", (kw["node_id"],)).fetchone()
            self.db.execute(
                "INSERT INTO executions (id, node_id, revision_id, attempt, retry_of, cause, fingerprint, manifest, "
                "request_id, thread_id, state, message, workspace_before, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'prepared', ?, ?, ?, ?)",
                (
                    eid, kw["node_id"], kw["revision_id"], n["c"] + 1, kw.get("retry_of"), kw["cause"],
                    kw["fingerprint"], json.dumps(kw["manifest"]), new_id("req"), kw.get("thread_id"),
                    kw["message"], json.dumps(kw["workspace_before"]), now, now,
                ),
            )
            self.event("prepared", f"{eid} cause={kw['cause']}", kw["node_id"])
        return eid

    def update_execution(self, exec_id: str, **fields: Any) -> None:
        if "state" in fields and fields["state"] not in STATES:
            raise ValueError(fields["state"])
        for k in ("result",):
            if k in fields and not isinstance(fields[k], (str, type(None))):
                fields[k] = json.dumps(fields[k])
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.tx():
            self.db.execute(
                f"UPDATE executions SET {cols}, updated_at=? WHERE id=?", (*fields.values(), time.time(), exec_id)
            )
            if "state" in fields:
                row = self.execution(exec_id)
                self.event(fields["state"], f"{exec_id}" + (f": {fields['error']}" if fields.get("error") else ""), row["node_id"])

    # -- publications -------------------------------------------------------------------

    def current_publication(self, node_id: str) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM publications WHERE node_id=? AND current=1", (node_id,)
        ).fetchone()

    def publications(self, node_id: str) -> list[sqlite3.Row]:
        return list(self.db.execute("SELECT * FROM publications WHERE node_id=? ORDER BY created_at", (node_id,)))

    # -- feedback --------------------------------------------------------------------

    def add_feedback(self, source_execution: str, source_node: str, dest_node: str, proposal: str, evidence: str) -> str:
        fid = new_id("fb")
        self.db.execute(
            "INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, NULL)",
            (fid, source_execution, source_node, dest_node, proposal, evidence, time.time()),
        )
        self.event("feedback", f"{fid} from {source_node}: {proposal[:80]}", dest_node)
        return fid

    def feedback(self, dest_node: str | None = None, status: str | None = None) -> list[sqlite3.Row]:
        q, args = "SELECT * FROM feedback WHERE 1=1", []
        if dest_node:
            q += " AND dest_node=?"
            args.append(dest_node)
        if status:
            q += " AND status=?"
            args.append(status)
        return list(self.db.execute(q + " ORDER BY created_at", args))

    def decide_feedback(self, fid: str, status: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM feedback WHERE id=?", (fid,)).fetchone()
        if row is None:
            raise KeyError(fid)
        if row["status"] != "pending":
            raise ValueError(f"feedback {fid} is already {row['status']}")
        with self.tx():
            self.db.execute("UPDATE feedback SET status=?, decided_at=? WHERE id=?", (status, time.time(), fid))
            self.event(f"feedback_{status}", fid, row["dest_node"])
        return row
