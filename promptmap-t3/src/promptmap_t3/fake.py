"""A deterministic in-memory T3 for tests and offline demos.

It counts every delivered agent turn, keeps per-thread history like T3 does,
and lets tests inject the awkward cases: a user steering mid-run, a model change,
a crash between delivery and the coordinator saving the run id, lost output.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

from .t3_client import Crash, Message, RunOutcome, Submission, ThreadSnapshot, tagged_exec

Responder = Callable[["FakeCall"], dict]

NODE_RE_KEY = "node="


@dataclass
class FakeCall:
    node: str
    thread_id: str
    run_id: str
    message: str
    thread: "FakeThread"


@dataclass
class FakeThread:
    id: str
    project: str
    title: str
    provider: str | None
    model: str | None
    options: dict = field(default_factory=dict)
    messages: list[dict] = field(default_factory=list)  # {"role", "runId", "text"}
    runs: list[str] = field(default_factory=list)
    active_run: str | None = None
    status: str = "idle"
    pending_requests: int = 0
    outputs: dict[str, dict] = field(default_factory=dict)


def node_of(message: str) -> str:
    import re

    m = re.search(r"\[pm-t3 exec=\S+ node=(\w+)", message)
    return m.group(1) if m else "?"


class FakeT3:
    name = "fake"

    def __init__(self, responders: dict[str, Responder] | None = None, *, rereadable_output: bool = True):
        self.responders: dict[str, Responder] = dict(responders or {})
        self.threads: dict[str, FakeThread] = {}
        self.calls: list[FakeCall] = []
        self.hooks: dict[str, Callable[[FakeCall], None]] = {}
        self.rereadable_output = rereadable_output
        self._ids = itertools.count(1)

    # -- test helpers ----------------------------------------------------------------

    def calls_for(self, node: str) -> list[FakeCall]:
        return [c for c in self.calls if c.node == node]

    def call_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.calls:
            out[c.node] = out.get(c.node, 0) + 1
        return out

    def user_message(self, thread_id: str, text: str, *, active: bool = False) -> str:
        """A person typing directly in the T3 thread. active=True leaves the turn running."""
        t = self.threads[thread_id]
        run = self._new_run(t)
        t.messages.append({"role": "user", "runId": run, "text": text})
        if active:
            t.active_run, t.status = run, "running"
        else:
            t.messages.append({"role": "assistant", "runId": run, "text": "Noted."})
        return run

    def finish_user_turn(self, thread_id: str) -> None:
        t = self.threads[thread_id]
        t.messages.append({"role": "assistant", "runId": t.active_run, "text": "Done."})
        t.active_run, t.status = None, "completed"

    def set_model(self, thread_id: str, provider: str, model: str, options: dict | None = None) -> None:
        t = self.threads[thread_id]
        t.provider, t.model, t.options = provider, model, dict(options or {})

    # -- protocol -------------------------------------------------------------------

    def check(self, project: str) -> dict:
        return {"adapter": self.name, "version": "fake", "capabilities": {"all": True}}

    def _new_run(self, t: FakeThread) -> str:
        run = f"run:{t.id}:{len(t.runs) + 1}"
        t.runs.append(run)
        return run

    def run(self, sub: Submission, on_thread, on_run) -> RunOutcome:
        if sub.thread_id is None:
            tid = f"thread-{next(self._ids)}"
            t = FakeThread(tid, sub.project, sub.title, sub.model.get("provider"), sub.model.get("model"),
                           dict(sub.model.get("options") or {}))
            self.threads[tid] = t
        else:
            t = self.threads[sub.thread_id]
        run = self._new_run(t)
        t.messages.append({"role": "user", "runId": run, "text": sub.message})
        call = FakeCall(node_of(sub.message), t.id, run, sub.message, t)
        self.calls.append(call)
        t.active_run, t.status = run, "running"
        self._hook("delivered", call)  # remote accepted; coordinator has not saved anything yet
        if sub.thread_id is None:
            on_thread(t.id, f"https://t3.example/threads/{t.id}")
        self._hook("before_run_saved", call)
        on_run(run)
        self._hook("running", call)  # e.g. user steers / model changes mid-run
        return self._finish(call)

    def _finish(self, call: FakeCall) -> RunOutcome:
        t = call.thread
        responder = self.responders.get(call.node)
        if responder is None:
            out = None
            status, err = "failed", f"no fake responder for {call.node}"
        else:
            try:
                out = responder(call)
                status, err = "completed", None
            except Exception as e:  # responder chose to fail the run
                out, status, err = None, "failed", str(e)
        t.messages.append({"role": "assistant", "runId": call.run_id, "text": "ok" if out else (err or "")})
        if out is not None:
            t.outputs[call.run_id] = out
        t.active_run, t.status = None, status
        self._hook("finished", call)  # output exists remotely; coordinator has not received it
        return RunOutcome(status, call.run_id, out, "ok", err)

    def _hook(self, point: str, call: FakeCall) -> None:
        fn = self.hooks.get(point)
        if fn:
            fn(call)

    def read(self, thread_id: str) -> ThreadSnapshot:
        t = self.threads[thread_id]
        msgs = []
        counts: dict = {}
        for m in t.messages:
            k = (m["runId"], m["role"])
            n = counts.get(k, 0)
            counts[k] = n + 1
            msgs.append(Message(f"{m['runId']}#{m['role'][0]}{n}", m["role"], m["runId"], m["text"]))
        return ThreadSnapshot(
            thread_id=t.id, status=t.status, active_run_id=t.active_run,
            latest_run_id=t.runs[-1] if t.runs else None, run_count=len(t.runs),
            provider=t.provider, model=t.model, options=dict(t.options),
            link=f"https://t3.example/threads/{t.id}", pending_requests=t.pending_requests,
            messages=msgs, messages_complete=True,
        )

    def find_threads(self, project: str, title: str) -> list[str]:
        return [t.id for t in self.threads.values() if t.title == title and t.project == project]

    def wait(self, thread_id: str, run_id: str, timeout: float) -> RunOutcome:
        t = self.threads[thread_id]
        if t.active_run == run_id:
            # The remote run was still going when the coordinator died: let it finish now.
            exec_msg = next(m["text"] for m in t.messages if m["runId"] == run_id and m["role"] == "user")
            call = FakeCall(node_of(exec_msg), t.id, run_id, exec_msg, t)
            out = self._finish(call)
            if not self.rereadable_output:
                return RunOutcome(out.status, run_id, None, out.reply, "structured output cannot be re-read")
            return out
        if self.rereadable_output and run_id in t.outputs:
            return RunOutcome("completed", run_id, t.outputs[run_id], "ok")
        return RunOutcome("completed", run_id, None, "", "structured output cannot be re-read")


__all__ = ["FakeT3", "FakeCall", "Crash", "tagged_exec"]
