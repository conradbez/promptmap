"""
A pm-solve project: an organisation that works a problem in cycles.

- **CEO** (the human): states the problem, sets the cycle's budget (USD of LLM
  spend) and answers three questions after each cycle.
- **COO** (``map/coo/``): refines the ask, splits it into 2-4 workstreams and
  shares the budget between them; at the end, combines their results into the
  cycle's answer, actions and the three questions.
- **Workstream managers** (``map/workstream/``): each runs its own double
  diamond on its brief::

      angles ─► discover (one call per angle) ─► define ─► options ─► develop (one call per option) ─► deliver
      └──────── diamond 1: problem ─────────────────┘    └──────── diamond 2: solution ─────────────────┘

  and may delegate what is left of its budget to sub-workstreams, which run the
  same double diamond (down to :data:`MAX_DEPTH`).
- **CFO**: every LLM call goes through a :class:`Meter`, so each workstream's
  spend (its own and its sub-workstreams') is known and reported per cycle.

Cycles live in ``solve.json`` at the project root; the prompts are plain
``.prompt`` files you can edit, and ``promptmap docs`` shows every run.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from promptmap.workspace import Workspace

PIPELINE = Path(__file__).with_name("pipeline")
STATE_FILE = "solve.json"
STATE_VERSION = 2
DEFAULT_BUDGET = 0.10
MAX_DEPTH = 2  # 1 = the COO's workstreams; 2 = what their managers delegate
WS_STAGES = ["angles", "discover", "define", "options", "develop", "deliver"]

#: An LLM backend for :class:`Meter`: prompt -> (text, cost in USD, tokens or None).
Backend = Callable[[str], "tuple[str, float, int | None]"]


class RoundError(RuntimeError):
    """A stage failed; the message names it."""


# -- spend ------------------------------------------------------------------------------------


def litellm_backend(model: str, timeout: float = 90.0, retries: int = 2) -> Backend:
    """Call *model* through LiteLLM and price each call with LiteLLM's cost table.

    A call that hears nothing for *timeout* seconds is retried (*retries* times):
    with several workstreams in parallel, a stalled connection otherwise holds
    the whole cycle for LiteLLM's default ten minutes.
    """

    def call(prompt: str) -> tuple[str, float, int | None]:
        from promptmap.llm import quiet_litellm

        litellm = quiet_litellm()
        response = litellm.completion(model=model, messages=[{"role": "user", "content": prompt}],
                                      timeout=timeout, num_retries=retries)
        usage = getattr(response, "usage", None)
        try:
            cost = float(litellm.completion_cost(completion_response=response) or 0.0)
        except Exception:  # noqa: BLE001 — not in LiteLLM's price table
            cost = 0.0
        if not cost:
            # Providers such as OpenRouter report the price of the call themselves.
            cost = float(getattr(usage, "cost", None) or 0.0)
        return response.choices[0].message.content, cost, getattr(usage, "total_tokens", None)

    call.cache_identity = model
    return call


def fixed_cost(llm: Callable[[str], str], cost: float = 0.001) -> Backend:
    """A plain ``prompt -> text`` function as a backend at *cost* per call (tests, demos)."""

    def call(prompt: str) -> tuple[str, float, int | None]:
        return llm(prompt), cost, None

    return call


class Meter:
    """An ``llm_call`` for one promptmap run that adds up what its calls cost.

    One Meter per run, so runs going on in parallel threads are counted apart.
    Prompt-cache hits never reach it: they cost nothing.
    """

    def __init__(self, backend: Backend) -> None:
        self.backend = backend
        self.cost = 0.0
        self.calls = 0
        self.unpriced = 0  # calls the backend could not put a price on
        self._lock = threading.Lock()
        if hasattr(backend, "cache_identity"):
            self.cache_identity = backend.cache_identity

    def __call__(self, prompt: str, files: list | None = None, config: dict | None = None):
        from promptmap.tokens import LLMResult

        text, cost, tokens = self.backend(prompt)
        with self._lock:
            self.cost += cost
            self.calls += 1
            self.unpriced += 0 if cost else 1
        return LLMResult(text, spent_tokens=tokens)


# -- the project ------------------------------------------------------------------------------


class Solver:
    """The project at *root*: the CEO's problem, its cycles, and the org that runs them."""

    def __init__(self, root: str | Path = ".", map_dir: str = "map", model: str | None = None,
                 backend: Backend | None = None, parallel: int = 3) -> None:
        self.ws = Workspace(root, map_dir)
        self.root = self.ws.root
        self.model = model
        self.backend = backend
        self.parallel = max(1, parallel)
        self.state_path = self.root / STATE_FILE
        self._save_lock = threading.Lock()
        self.unpriced = 0  # LLM calls in the current cycle with no known price

    # -- state ------------------------------------------------------------------------------

    def load(self) -> dict[str, Any]:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if state.get("version") == STATE_VERSION:
                return state
            # pm-solve 0.1's rounds have another shape: keep them aside, keep the problem.
            self.state_path.rename(self.root / "solve.v1.json")
            state = {"problem": state.get("problem", ""), "budget": DEFAULT_BUDGET, "cycles": []}
        else:
            state = {"problem": "", "budget": DEFAULT_BUDGET, "cycles": []}
        state["version"] = STATE_VERSION
        return state

    def save(self, state: dict[str, Any]) -> None:
        with self._save_lock:
            self.state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    @property
    def problem(self) -> str:
        return self.load()["problem"]

    @property
    def budget(self) -> float:
        return float(self.load()["budget"])

    @property
    def cycles(self) -> list[dict[str, Any]]:
        return self.load()["cycles"]

    def clear(self) -> Path | None:
        """Start over: the problem, cycles and answers go; the budget stays.

        The old state is kept as ``solve.<time>.json`` (None when there was nothing to keep).
        ``generation`` goes up by one, so the dashboard's boxes get fresh keys.
        """
        state = self.load()
        backup = None
        if state["problem"] or state["cycles"]:
            backup = self.root / f"solve.{time.strftime('%Y%m%d-%H%M%S')}.json"
            backup.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        self.save({"problem": "", "budget": state["budget"], "cycles": [], "version": STATE_VERSION,
                   "generation": state.get("generation", 0) + 1})
        return backup

    def set_problem(self, problem: str) -> None:
        """Change the problem.  Earlier cycles stay: they become context for the new wording."""
        state = self.load()
        state["problem"] = problem.strip()
        self.save(state)

    def set_budget(self, budget: float) -> None:
        """The CEO's budget (USD) for each cycle from now on."""
        if budget <= 0:
            raise ValueError("The budget must be more than 0.")
        state = self.load()
        state["budget"] = float(budget)
        self.save(state)

    def answer(self, cycle_index: int, answers: list[str]) -> None:
        """Store the CEO's answers to cycle *cycle_index*'s questions (blank = unanswered)."""
        state = self.load()
        c = state["cycles"][cycle_index]
        c["answers"] = [{"question": q, "answer": a.strip()}
                        for q, a in zip(c["questions"], answers) if a and a.strip()]
        self.save(state)

    # -- pipeline ---------------------------------------------------------------------------

    def ensure_pipeline(self) -> list[str]:
        """Copy the pipeline's prompts into map/ (never overwrites yours); the files written."""
        target = self.root / self.ws.map_dir
        written = []
        for src in sorted(PIPELINE.rglob("*.prompt")):
            dest = target / src.relative_to(PIPELINE)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
                written.append(str(dest.relative_to(self.root)))
        return written

    def history(self) -> list[dict[str, Any]]:
        """What the next cycle sees of the cycles so far."""
        return [{"ask": c["coo"]["ask"], "answer": c["summary"].get("answer", ""),
                 "actions": c["summary"].get("actions", []), "answers": c.get("answers", []),
                 "spent": c["spend"]["total"]} for c in self.cycles]

    def _backend(self) -> Backend:
        if self.backend:
            return self.backend
        if not self.model:
            raise RoundError("No model: pass --model or set settings.yml.")
        return litellm_backend(self.model)

    def _run(self, select: list[str], promptdata: dict, on_model: Callable[[str], None] | None = None,
             ) -> tuple[dict[str, Any], float]:
        """Run *select* (and its upstream) with a fresh Meter; (results, cost in USD)."""
        import promptmap

        meter = Meter(self._backend())
        kwargs: dict[str, Any] = {}
        if on_model:
            kwargs["on_model_start"] = on_model
        # Not Workspace.run: it chdirs around each run, and the working directory is
        # process-wide, so parallel workstreams would undo each other's.  run_cycle
        # moves into the project once instead.
        defaults = self.ws.construct().run_promptdata() or {}
        results = promptmap.run(map_dir=self.ws.map_dir, select=select, llm_call=meter, verbose=False,
                                promptdata={**defaults, **promptdata}, storage_backend=self.ws._storage(),
                                **kwargs)
        failed = {k: v for k, v in results.items() if isinstance(v, promptmap.ModelError)}
        if failed:
            raise RoundError("; ".join(f"{k}: {v.message}" for k, v in failed.items()))
        with self._save_lock:
            self.unpriced += meter.unpriced
        return {k: _parse(v) for k, v in results.items()}, meter.cost

    # -- one cycle --------------------------------------------------------------------------

    def run_cycle(self, on_event: Callable[[str, str], None] | None = None) -> dict[str, Any]:
        """COO allocates, workstreams run their double diamonds, COO reports; store and return it."""
        old = os.getcwd()
        os.chdir(self.root)
        try:
            return self._cycle(on_event)
        finally:
            os.chdir(old)

    def _cycle(self, on_event: Callable[[str, str], None] | None) -> dict[str, Any]:
        state = self.load()
        self.unpriced = 0
        problem, budget = state["problem"], float(state["budget"])
        if not problem:
            raise RoundError("No problem yet: set one first.")
        self.ensure_pipeline()
        note = on_event or (lambda who, what: None)
        base = {"problem": problem, "budget": budget, "history": self.history()}

        note("COO", "refining the ask and allocating")
        out, coo_cost = self._run(["allocate"], base, lambda m: note("COO", m))
        coo = {**out["refine"], "spent": coo_cost}
        plan = [w for w in (out["allocate"] or {}).get("workstreams", []) if isinstance(w, dict)]
        # Keep back what the COO's own report will cost (about what allocating cost).
        to_share = max(budget - 2 * coo_cost, 0.0)
        workstreams = self._fund(plan, to_share, parent_path="", parent_title=None, depth=1)
        coo["allocated"] = [{"title": w["title"], "budget": w["budget"]} for w in workstreams]

        ctx = {**base, "ask": coo["ask"]}
        self._run_level(workstreams, ctx, note)

        note("COO", "writing the report")
        out, summary_cost = self._run(["summary"], {**ctx, "results": _results_text(workstreams)},
                                      lambda m: note("COO", m))
        summary = out["summary"] or {}
        ws_spend = sum(w["total_spent"] for w in workstreams)
        cycle = {
            "budget": budget,
            "coo": coo,
            "workstreams": workstreams,
            "summary": {"answer": summary.get("answer", ""), "actions": summary.get("actions", [])},
            "questions": list(summary.get("questions", []))[:3],
            "answers": [],
            "spend": {"coo": coo_cost + summary_cost, "workstreams": ws_spend,
                      "total": coo_cost + summary_cost + ws_spend, "unpriced_calls": self.unpriced},
        }
        state = self.load()
        state["cycles"].append(cycle)
        self.save(state)
        note("COO", "done")
        return cycle

    @staticmethod
    def _fund(plan: list[dict], amount: float, parent_path: str, parent_title: str | None,
              depth: int) -> list[dict]:
        """Workstreams from a plan of {title, brief, share}: each gets its share of *amount*."""
        shares = [max(float(p.get("share") or 0), 0.0) for p in plan]
        if not sum(shares):
            shares = [1.0] * len(plan)
        total = sum(shares) or 1.0
        out = []
        for i, (p, share) in enumerate(zip(plan, shares), start=1):
            out.append({
                "path": f"{parent_path}.{i}" if parent_path else str(i),
                "title": str(p.get("title") or f"workstream {i}"),
                "brief": str(p.get("brief") or ""),
                "parent": parent_title,
                "depth": depth,
                "budget": amount * share / total,
                "spent": 0.0, "total_spent": 0.0,
                "status": "planned",
                "children": [], "unfunded": [],
            })
        return out

    def _run_level(self, workstreams: list[dict], ctx: dict, note: Callable[[str, str], None]) -> None:
        """Run sibling workstreams in parallel; each runs its own children before returning."""
        if not workstreams:
            return
        with ThreadPoolExecutor(max_workers=self.parallel) as pool:
            for f in [pool.submit(self._run_workstream, w, ctx, note) for w in workstreams]:
                f.result()

    def _run_workstream(self, w: dict, ctx: dict, note: Callable[[str, str], None]) -> None:
        who = f"{w['path']} {w['title']}"
        if w["budget"] <= 0:
            w["status"] = "unfunded"
            note(who, "no budget: skipped")
            return
        w["status"] = "running"
        brief = {k: w[k] for k in ("path", "title", "brief", "parent", "budget")}
        brief["can_delegate"] = w["depth"] < MAX_DEPTH
        try:
            out, cost = self._run(["deliver"], {**ctx, "workstream": brief}, lambda m: note(who, m))
        except RoundError as exc:
            w["status"], w["error"] = "failed", str(exc)
            note(who, f"failed: {exc}")
            return
        w.update({stage: out.get(stage) for stage in WS_STAGES})
        w["spent"] = cost
        w["status"] = "done"
        # Delegate what is left, funding only as many sub-workstreams as it can pay
        # for at about what this manager's own double diamond cost.
        left = w["budget"] - cost
        asks = [d for d in (out.get("deliver") or {}).get("delegate") or [] if isinstance(d, dict)]
        if brief["can_delegate"] and asks and left > 0:
            asks = sorted(asks, key=lambda d: -float(d.get("share") or 0))
            n = min(len(asks), int(left // cost)) if cost > 0 else len(asks)
            w["children"] = self._fund(asks[:n], left, w["path"], w["title"], w["depth"] + 1)
            w["unfunded"] = [d.get("title", "") for d in asks[n:]]
            if w["children"]:
                note(who, f"delegating to {len(w['children'])} sub-workstream(s)")
            self._run_level(w["children"], ctx, note)
        elif asks:
            w["unfunded"] = [d.get("title", "") for d in asks]
        w["total_spent"] = w["spent"] + sum(c["total_spent"] for c in w["children"])
        note(who, f"done (${w['total_spent']:.4f} of ${w['budget']:.4f})")


def _results_text(workstreams: list[dict], indent: str = "") -> str:
    lines = []
    for w in workstreams:
        d = w.get("deliver") or {}
        problem = (w.get("define") or {}).get("problem", "")
        lines.append(f"{indent}- {w['path']} {w['title']} [{w['status']}]: problem: {problem} "
                     f"answer: {d.get('answer', '')} next: {d.get('next_action', '')}")
        if w["children"]:
            lines.append(_results_text(w["children"], indent + "  "))
    return "\n".join(lines)


def walk(workstreams: list[dict]):
    """Every workstream in the tree, parents before children."""
    for w in workstreams:
        yield w
        yield from walk(w.get("children") or [])


def find(workstreams: list[dict], path: str) -> dict | None:
    return next((w for w in walk(workstreams) if w["path"] == path), None)


def _parse(value: Any) -> Any:
    """Outputs come back parsed for json models; a string is parsed as a fallback."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


class Runner:
    """One background cycle per project, so a page request never waits on the LLM.

    Lives in this module (imported once per process), not in the hstream
    script, which is re-executed on every interaction.
    """

    _lock = threading.Lock()
    _by_root: dict[str, "Runner"] = {}

    def __init__(self) -> None:
        self.running = False
        self.log: list[tuple[str, str]] = []
        self.active: dict[str, str] = {}  # who -> what they are doing now
        self.error = ""

    @classmethod
    def for_root(cls, root: str | Path) -> "Runner":
        key = str(Path(root).resolve())
        with cls._lock:
            return cls._by_root.setdefault(key, cls())

    def start(self, solver: Solver) -> bool:
        """Start a cycle in a thread; False if one is already running."""
        with self._lock:
            if self.running:
                return False
            self.running, self.log, self.active, self.error = True, [], {}, ""

        def on_event(who: str, what: str) -> None:
            self.log.append((who, what))
            if what.startswith(("done", "failed", "no budget")):
                self.active.pop(who, None)
            else:
                self.active[who] = what

        def work() -> None:
            try:
                solver.run_cycle(on_event=on_event)
            except Exception as exc:  # noqa: BLE001 — shown on the page
                self.error = str(exc)
            finally:
                self.running = False

        threading.Thread(target=work, daemon=True).start()
        return True


__all__ = ["Solver", "Runner", "Meter", "RoundError", "litellm_backend", "fixed_cost", "walk", "find",
           "PIPELINE", "MAX_DEPTH", "WS_STAGES"]
