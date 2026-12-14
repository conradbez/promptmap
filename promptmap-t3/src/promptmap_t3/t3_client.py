"""The execution boundary: what pm-t3 needs from T3 Code, and the host-CLI adapter.

Contract verified against ``t3`` v0.1.15 (see promptmap-t3/README.md, "T3
contract"):

- ``t3 thread start <project> <msg> --json`` returns ``threadId`` and ``runId``
  at once; ``--wait`` blocks until the run ends.
- ``t3 thread send <thread> <msg> --output-schema F --wait --json`` returns
  ``runId``, ``status``, ``reply``, ``error`` and the schema-checked ``output``.
  A busy thread queues the message as its next turn.
- ``t3 thread show <thread> --json --messages N`` returns thread state
  (``status``, ``activeRunId``, ``latestRunId``, ``runCount``, provider,
  ``model``, ``pendingRequestCount``, ``link``) and messages carrying ``role``,
  ``runId`` and ``text``, without message ids.
- There is no request-id deduplication and no way to read an earlier run's
  structured output again.  So: every coordinator message carries an execution
  tag, recovery finds a delivered message by that tag, and a run whose output
  was lost is reported as uncertain instead of sent again.
- There is no CLI stop command: stopping a build stops dispatch only.

The spec's first choice was T3's external MCP endpoint; it needs an OAuth
client.  The host CLI drives the same server without OAuth on the machine that
runs it, so it is the first adapter.  An MCP adapter implements this same
:class:`T3Adapter` protocol.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

TAG_RE = re.compile(r"\[pm-t3 exec=(?P<exec>[\w-]+)(?P<rest>[^\]]*)\]")


def tag(exec_id: str, **extra: str) -> str:
    rest = "".join(f" {k}={v}" for k, v in extra.items())
    return f"[pm-t3 exec={exec_id}{rest}]"


def tagged_exec(text: str) -> str | None:
    m = TAG_RE.search(text or "")
    return m.group("exec") if m else None


class T3Error(RuntimeError):
    """A T3 call failed in a way the user must act on (auth, missing capability...)."""


class Crash(BaseException):
    """Test hook: simulates the coordinator process dying (not caught by `except Exception`)."""


@dataclass
class Message:
    id: str  # synthesised: "<runId>#<role><n>", stable while the thread is not rewound
    role: str
    run_id: str | None
    text: str


@dataclass
class ThreadSnapshot:
    thread_id: str
    status: str  # running | completed | failed | stopped | needs_input | ...
    active_run_id: str | None
    latest_run_id: str | None
    run_count: int
    provider: str | None
    model: str | None
    options: dict
    link: str | None
    pending_requests: int
    messages: list[Message]
    messages_complete: bool  # False when only the latest N were returned

    @property
    def busy(self) -> bool:
        return self.active_run_id is not None or self.status in ("running", "starting")


@dataclass
class RunOutcome:
    status: str  # completed | failed | stopped | needs_input | unknown
    run_id: str | None
    output: dict | None = None
    reply: str = ""
    error: str | None = None


@dataclass
class Submission:
    project: str
    thread_id: str | None  # None: start a new thread
    message: str
    title: str
    schema: dict
    model: dict = field(default_factory=dict)
    timeout: float = 1800.0


class T3Adapter(Protocol):
    name: str

    def check(self, project: str) -> dict:
        """Capabilities/version; raises T3Error when a required one is missing."""

    def run(
        self,
        sub: Submission,
        on_thread: Callable[[str, str | None], None],
        on_run: Callable[[str], None],
    ) -> RunOutcome:
        """Deliver *sub* and wait for its run. Calls on_thread/on_run as soon as each is known."""

    def read(self, thread_id: str) -> ThreadSnapshot: ...

    def find_threads(self, project: str, title: str) -> list[str]:
        """Thread ids in *project* with this exact title (recovery after a crashed start)."""

    def wait(self, thread_id: str, run_id: str, timeout: float) -> RunOutcome:
        """Observe an existing run to its end. output is None if it cannot be re-read."""


def number_messages(raw: list[dict]) -> list[Message]:
    counts: dict[tuple[str | None, str], int] = {}
    out = []
    for m in raw:
        run, role = m.get("runId"), m.get("role", "?")
        n = counts.get((run, role), 0)
        counts[(run, role)] = n + 1
        out.append(Message(id=f"{run}#{role[0]}{n}", role=role, run_id=run, text=m.get("text") or ""))
    return out


class CliAdapter:
    """Drives the local T3 server through the ``t3`` host CLI."""

    name = "t3-cli"
    READ_MESSAGES = 400

    def __init__(self, binary: str | None = None, base_dir: str | None = None, cwd: Path | None = None,
                 runs_dir: Path | None = None):
        self.binary = binary or shutil.which("t3") or str(Path.home() / ".t3" / "bin" / "t3")
        self.base_dir = base_dir
        self.cwd = cwd
        self.runs_dir = runs_dir

    # -- plumbing ----------------------------------------------------------------

    def _cmd(self, *args: str) -> list[str]:
        cmd = [self.binary, *args]
        if self.base_dir:
            cmd += ["--base-dir", self.base_dir]
        return cmd

    def _json(self, *args: str, timeout: float = 60) -> dict | list:
        try:
            p = subprocess.run(self._cmd(*args), capture_output=True, text=True, timeout=timeout, cwd=self.cwd)
        except FileNotFoundError:
            raise T3Error(f"t3 CLI not found at {self.binary}; install T3 Code or pass --t3-bin")
        except subprocess.TimeoutExpired:
            raise T3Error(f"t3 {' '.join(args[:2])} timed out after {timeout}s")
        if p.returncode != 0:
            raise T3Error(f"t3 {' '.join(args[:2])} failed ({p.returncode}): {(p.stderr or p.stdout).strip()[-400:]}")
        try:
            return json.loads(p.stdout)
        except json.JSONDecodeError:
            raise T3Error(f"t3 {' '.join(args[:2])}: expected JSON, got {p.stdout[:200]!r}")

    # -- protocol -----------------------------------------------------------------

    def check(self, project: str) -> dict:
        try:
            v = subprocess.run([self.binary, "--version"], capture_output=True, text=True, timeout=20)
        except FileNotFoundError:
            raise T3Error(f"t3 CLI not found at {self.binary}")
        version = (v.stdout or v.stderr).strip()
        caps = {}
        for sub, needed in (("start", "--output-schema"), ("send", "--output-schema"), ("show", "--messages"), ("list", "--project")):
            h = subprocess.run([self.binary, "thread", sub, "--help"], capture_output=True, text=True, timeout=20)
            caps[f"thread {sub}"] = needed in (h.stdout + h.stderr)
        missing = [k for k, ok in caps.items() if not ok]
        if missing:
            raise T3Error(f"{version}: missing required capability: {', '.join(missing)} (need --output-schema, --messages, --project)")
        threads = self._json("thread", "list", "--project", project, "--json")  # server reachable + project known
        return {"adapter": self.name, "version": version, "capabilities": caps, "threads": len(threads)}

    def read(self, thread_id: str) -> ThreadSnapshot:
        d = self._json("thread", "show", thread_id, "--json", "--messages", str(self.READ_MESSAGES))
        t = d.get("thread") or {}
        raw = d.get("messages") or []
        return ThreadSnapshot(
            thread_id=t.get("threadId", thread_id),
            status=t.get("status") or "unknown",
            active_run_id=t.get("activeRunId"),
            latest_run_id=t.get("latestRunId"),
            run_count=int(t.get("runCount") or 0),
            provider=t.get("providerInstanceId"),
            model=t.get("model"),
            options=t.get("modelOptions") or {},
            link=t.get("link"),
            pending_requests=int(t.get("pendingRequestCount") or 0),
            messages=number_messages(raw),
            # The CLI gives no cursor; a full read is proven only when we got fewer than asked.
            messages_complete=len(raw) < self.READ_MESSAGES,
        )

    def find_threads(self, project: str, title: str) -> list[str]:
        rows = self._json("thread", "list", "--project", project, "--json")
        return [r["threadId"] for r in rows if r.get("title") == title]

    def run(self, sub, on_thread, on_run) -> RunOutcome:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(sub.schema, f)
            schema_path = f.name
        try:
            if sub.thread_id is None:
                args = ["thread", "start", sub.project, "-", "--title", sub.title, "--output-schema", schema_path, "--wait", "--json"]
                if sub.model.get("provider") and sub.model.get("model"):
                    args += ["--provider", sub.model["provider"], "--model", sub.model["model"]]
                    for k, v in (sub.model.get("options") or {}).items():
                        args += ["--option", f"{k}={v}"]
            else:
                args = ["thread", "send", sub.thread_id, "-", "--output-schema", schema_path, "--wait", "--json"]
            proc = subprocess.Popen(self._cmd(*args), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, cwd=self.cwd)
            # Watch the thread for our tagged message so the run id is durable before the run ends.
            watcher = _RunWatcher(self, sub, on_thread, on_run)
            watcher.start()
            try:
                out, err = proc.communicate(sub.message, timeout=sub.timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                watcher.stop()
                return RunOutcome("unknown", watcher.run_id, error=f"no result within {sub.timeout}s")
            finally:
                watcher.stop()
            try:
                d = json.loads(out)
            except json.JSONDecodeError:
                return RunOutcome("failed", watcher.run_id, error=(err or out).strip()[-500:] or f"exit {proc.returncode}")
            if d.get("threadId") and not watcher.thread_reported:
                on_thread(d["threadId"], None)
            if d.get("runId") and d["runId"] != watcher.run_id:
                on_run(d["runId"])
            status = d.get("status") or {0: "completed", 1: "failed", 2: "needs_input"}.get(proc.returncode, "unknown")
            if proc.returncode == 2:
                status = "needs_input"
            return RunOutcome(status, d.get("runId"), d.get("output"), d.get("reply") or "", d.get("error"))
        finally:
            os.unlink(schema_path)

    def wait(self, thread_id: str, run_id: str, timeout: float) -> RunOutcome:
        deadline = time.time() + timeout
        while True:
            snap = self.read(thread_id)
            if snap.active_run_id != run_id:
                reply = "\n".join(m.text for m in snap.messages if m.run_id == run_id and m.role == "assistant")
                status = snap.status if snap.latest_run_id == run_id else "completed"
                # The host CLI cannot re-read a finished run's structured output.
                return RunOutcome(status, run_id, None, reply,
                                  "structured output of a finished run cannot be re-read through the t3 CLI")
            if snap.pending_requests:
                return RunOutcome("needs_input", run_id)
            if time.time() > deadline:
                return RunOutcome("unknown", run_id, error="run still active")
            time.sleep(3)


class _RunWatcher(threading.Thread):
    def __init__(self, adapter: CliAdapter, sub: Submission, on_thread, on_run):
        super().__init__(daemon=True)
        self.adapter, self.sub, self.on_thread, self.on_run = adapter, sub, on_thread, on_run
        self.exec_id = tagged_exec(sub.message)
        self.thread_id = sub.thread_id
        self.thread_reported = sub.thread_id is not None
        self.run_id: str | None = None
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()
        self.join(timeout=5)

    def run(self) -> None:
        while not self._stop.wait(2):
            try:
                if self.thread_id is None:
                    ids = self.adapter.find_threads(self.sub.project, self.sub.title)
                    for tid in ids:
                        snap = self.adapter.read(tid)
                        if any(tagged_exec(m.text) == self.exec_id for m in snap.messages if m.role == "user"):
                            self.thread_id = tid
                            self.on_thread(tid, snap.link)
                            self.thread_reported = True
                            break
                    continue
                snap = self.adapter.read(self.thread_id)
                for m in snap.messages:
                    if m.role == "user" and tagged_exec(m.text) == self.exec_id and m.run_id:
                        self.run_id = m.run_id
                        self.on_run(m.run_id)
                        return
            except T3Error:
                continue
