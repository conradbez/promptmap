"""
A pm-solve project: a fixed promptmap pipeline run once per round.

One round, as files in ``map/``::

    context ─┬─ issues ─ explore (each issue) ─ impact ─ workstreams ─ work (each workstream) ─ action
             └──────────────────────────── questions (reads every stage) ───────────────────────┘

``explore`` and ``work`` diverge (one LLM call per item); ``impact`` and
``action`` converge.  Each round's answer, actions and the human's answers to
its three questions go into the next round's ``context``.

Rounds live in ``solve.json`` at the project root; the prompts stay plain
``.prompt`` files you can edit, and ``promptmap docs`` shows every run.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

from promptmap.workspace import Workspace

PIPELINE = Path(__file__).with_name("pipeline")
STAGES = ["issues", "explore", "impact", "workstreams", "work", "action", "questions"]
STATE_FILE = "solve.json"


class RoundError(RuntimeError):
    """A stage failed; the message names it."""


class Solver:
    """The project at *root*: its problem, its rounds, and the pipeline that makes them."""

    def __init__(self, root: str | Path = ".", map_dir: str = "map",
                 llm_call: Callable[[str], str] | None = None) -> None:
        self.ws = Workspace(root, map_dir)
        self.root = self.ws.root
        self.llm_call = llm_call
        self.state_path = self.root / STATE_FILE

    # -- state ------------------------------------------------------------------------------

    def load(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"problem": "", "rounds": []}

    def save(self, state: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    @property
    def problem(self) -> str:
        return self.load()["problem"]

    @property
    def rounds(self) -> list[dict[str, Any]]:
        return self.load()["rounds"]

    def set_problem(self, problem: str) -> None:
        """Change the problem.  Earlier rounds stay: they become context for the new wording."""
        state = self.load()
        state["problem"] = problem.strip()
        self.save(state)

    def answer(self, round_index: int, answers: list[str]) -> None:
        """Store the human's answers to round *round_index*'s questions (blank = unanswered)."""
        state = self.load()
        r = state["rounds"][round_index]
        r["answers"] = [{"question": q, "answer": a.strip()}
                        for q, a in zip(r["questions"], answers) if a and a.strip()]
        self.save(state)

    # -- pipeline ---------------------------------------------------------------------------

    def ensure_pipeline(self) -> list[str]:
        """Copy the pipeline's prompts into map/ (never overwrites yours); the files written."""
        target = self.root / self.ws.map_dir
        target.mkdir(parents=True, exist_ok=True)
        written = []
        for src in sorted(PIPELINE.glob("*.prompt")):
            dest = target / src.name
            if not dest.exists():
                shutil.copyfile(src, dest)
                written.append(str(dest.relative_to(self.root)))
        return written

    def history(self) -> list[dict[str, Any]]:
        """What the next round's ``context`` sees of the rounds so far."""
        return [{"impact": r["impact"]["statement"], "answer": r["action"]["answer"],
                 "actions": r["action"].get("actions", []), "answers": r.get("answers", [])}
                for r in self.rounds]

    def run_round(self, on_stage: Callable[[str, str], None] | None = None) -> dict[str, Any]:
        """Run the pipeline once with the problem and history; store and return the round."""
        problem = self.problem
        if not problem:
            raise RoundError("No problem yet: set one first.")
        self.ensure_pipeline()
        kwargs: dict[str, Any] = {"promptdata": {"problem": problem, "history": self.history()}}
        if self.llm_call:
            kwargs["llm_call"] = self.llm_call
        if on_stage:
            kwargs["on_model_start"] = lambda name: on_stage("start", name)
            kwargs["on_model_done"] = lambda res: on_stage("done", getattr(res, "model_name", str(res)))
        results = self.ws.run(**kwargs)
        import promptmap

        failed = {k: v for k, v in results.items() if isinstance(v, promptmap.ModelError)}
        if failed:
            raise RoundError("; ".join(f"{k}: {v.message}" for k, v in failed.items()))
        rnd = {stage: _parse(results.get(stage)) for stage in STAGES}
        rnd["answers"] = []
        rnd["questions"] = (rnd.pop("questions") or {}).get("questions", [])[:3]
        state = self.load()
        state["rounds"].append(rnd)
        self.save(state)
        return rnd


def _parse(value: Any) -> Any:
    """Outputs come back parsed for json models; a string is parsed as a fallback."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value



class Runner:
    """One background round per project, so a page request never waits on the LLM.

    Lives in this module (imported once per process), not in the hstream
    script, which is re-executed on every interaction.
    """

    _lock = __import__("threading").Lock()
    _by_root: dict[str, "Runner"] = {}

    def __init__(self) -> None:
        self.running = False
        self.stage = ""
        self.done: list[str] = []
        self.error = ""

    @classmethod
    def for_root(cls, root: str | Path) -> "Runner":
        key = str(Path(root).resolve())
        with cls._lock:
            return cls._by_root.setdefault(key, cls())

    def start(self, solver: Solver) -> bool:
        """Start a round in a thread; False if one is already running."""
        import threading

        with self._lock:
            if self.running:
                return False
            self.running, self.stage, self.done, self.error = True, "", [], ""

        def on_stage(event: str, name: str) -> None:
            if event == "start":
                self.stage = name
            elif name not in self.done:
                self.done.append(name)

        def work() -> None:
            try:
                solver.run_round(on_stage=on_stage)
            except Exception as exc:  # noqa: BLE001 — shown on the page
                self.error = str(exc)
            finally:
                self.running = False

        threading.Thread(target=work, daemon=True).start()
        return True


__all__ = ["Solver", "Runner", "RoundError", "STAGES", "PIPELINE"]
