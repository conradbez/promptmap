"""
A pm-solve project: an organisation that works a problem in cycles.

- **CEO** (the human): states the problem, sets the cycle's budget (USD of LLM
  spend) and answers the COO's 3 next tasks / requests after each cycle (ticking
  any of the options the COO offers, and writing their own).
- **COO** (``map/coo/``): refines the ask, splits it into 2-4 workstreams and
  shares the budget between them; at the end, combines their results into the
  cycle's answer, actions and the three questions.
- **Workstream managers** (``map/workstream/``): each runs its own double
  diamond on its brief::

      angles ─► discover (one call per angle) ─► define ─► options ─► develop (one call per option) ─► deliver
      └──────── diamond 1: problem ─────────────────┘    └──────── diamond 2: solution ─────────────────┘

  and may delegate what is left of its budget to sub-workstreams, which run the
  same double diamond (down to :data:`MAX_DEPTH`).
- **Build workstreams** (``map/build/``, off unless ``builds`` is on): a manager
  may ask for a sub-workstream of ``kind: build``, run by promptmap's
  ``coding_agent`` (mini-swe-agent), which writes and runs code in a scratch
  folder within its allocation.  Its files land in ``builds/cycle-<n>/<path>/``.
- **Browse workstreams** (``map/browse/``, off unless ``browse`` is on): likewise
  ``kind: browse``, run by promptmap's ``browser_use`` kind (a browser-use agent
  in a real browser) to look things up on live websites; downloads land in the
  same ``builds/`` folders.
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
BUILDS_DIR = "builds"
#: A build is funded only with at least this many times its manager's own run cost:
#: a coding agent makes many calls.
MIN_BUILD_RUNS = 3
BUILD_DIFF_MAX = 20_000  # chars of the build's diff kept in solve.json
#: Workstream kinds run by an agent instead of a manager's double diamond: the
#: solve.json key / setting that turns each on, and what the dashboard calls it.
AGENT_KINDS = {"build": "coding agent", "browse": "browser agent"}
#: The settings that turn each agent kind on (solve.json keys).
KIND_SETTING = {"build": "builds", "browse": "browse"}

#: Runs a build (or browse) workstream: (workstream, promptdata, note) -> {"output",
#: "files": {path: bytes}, "changes": {path: size}, "deleted", "diff", "cost", "n_calls", "unpriced_calls"}.
Builder = Callable[[dict, dict, Callable[[str], None]], dict]

#: An LLM backend for :class:`Meter`: prompt -> (text, cost in USD, tokens or None).  It is
#: called with ``web_search="exa"`` / ``"native"`` for a prompt that may search the web
#: (see :data:`SEARCH_ENGINES`).
Backend = Callable[..., "tuple[str, float, int | None]"]

#: OpenRouter's server-side web search engines, added as
#: ``{"type": "openrouter:web_search", "parameters": {"engine": ...}}`` to the calls of
#: prompts with ``config(web_search=true)`` (the discover step) when the project's web
#: search is on.  Measured with gemini-4-hydrogen (Dec 2026): exa about $0.13 a call
#: (mostly the results' tokens; about $0.06 with deepseek), native about $0.55; a call
#: without search $0.008.
SEARCH_ENGINES = {"exa": "about $0.13 a call", "native": "about $0.55 a call"}


def search_engine(value: Any) -> str:
    """A web search setting as an engine name, "" when off.  True (pm-solve 0.3.2) meant native."""
    if value is True:
        return "native"
    text = str(value or "").strip().lower()
    return text if text in SEARCH_ENGINES else ""


def web_search_tool(engine: str) -> dict:
    return {"type": "openrouter:web_search", "parameters": {"engine": engine}}

from promptmap.executor.parser_initial import register_config_keys  # noqa: E402

register_config_keys("web_search")  # pm-solve's own config() key, read by Meter


class RoundError(RuntimeError):
    """A stage failed; the message names it."""


# -- spend ------------------------------------------------------------------------------------


def litellm_backend(model: str, timeout: float = 90.0, retries: int = 2) -> Backend:
    """Call *model* through LiteLLM and price each call with LiteLLM's cost table.

    A call that hears nothing for *timeout* seconds is retried (*retries* times):
    with several workstreams in parallel, a stalled connection otherwise holds
    the whole cycle for LiteLLM's default ten minutes.
    """

    def call(prompt: str, web_search: "str | bool" = False) -> tuple[str, float, int | None]:
        from promptmap.llm import quiet_litellm

        litellm = quiet_litellm()
        engine = search_engine(web_search)
        extra = {"tools": [web_search_tool(engine)]} if engine else {}
        response = litellm.completion(model=model, messages=[{"role": "user", "content": prompt}],
                                      timeout=timeout if not web_search else max(timeout, 180),
                                      num_retries=retries, **extra)
        usage = getattr(response, "usage", None)
        # What the provider billed (OpenRouter reports it, web search included) first:
        # LiteLLM's table prices only the tokens.
        cost = float(getattr(usage, "cost", None) or 0.0)
        if not cost:
            try:
                cost = float(litellm.completion_cost(completion_response=response) or 0.0)
            except Exception:  # noqa: BLE001 — not in LiteLLM's price table
                cost = 0.0
        return response.choices[0].message.content, cost, getattr(usage, "total_tokens", None)

    call.cache_identity = model
    return call


def fixed_cost(llm: Callable[[str], str], cost: float = 0.001) -> Backend:
    """A plain ``prompt -> text`` function as a backend at *cost* per call (tests, demos)."""

    def call(prompt: str, web_search: "str | bool" = False) -> tuple[str, float, int | None]:
        return llm(prompt), cost, None

    return call


class Meter:
    """An ``llm_call`` for one promptmap run that adds up what its calls cost.

    One Meter per run, so runs going on in parallel threads are counted apart.
    Prompt-cache hits never reach it: they cost nothing.
    """

    def __init__(self, backend: Backend, web_search: "str | bool" = "") -> None:
        self.backend = backend
        # The project's engine ("" = off); a prompt opts in with config(web_search=true).
        self.engine = search_engine(web_search)
        self.cost = 0.0
        self.calls = 0
        self.searches = 0  # calls made with the web search tool
        self.unpriced = 0  # calls the backend could not put a price on
        self._lock = threading.Lock()
        if hasattr(backend, "cache_identity"):
            self.cache_identity = backend.cache_identity
            # A searched answer is not the same as an unsearched one: keep them apart in the cache.
            self.cache_identity_for = lambda config: backend.cache_identity + (
                f"+web_search:{self.engine}" if self._searches(config) else "")

    def _searches(self, config: dict | None) -> bool:
        value = (config or {}).get("web_search")
        return bool(self.engine) and str(value).strip().lower() in {"1", "true", "yes", "on"}

    def __call__(self, prompt: str, files: list | None = None, config: dict | None = None):
        from promptmap.tokens import LLMResult

        search = self._searches(config)
        text, cost, tokens = self.backend(prompt, web_search=self.engine) if search else self.backend(prompt)
        with self._lock:
            self.cost += cost
            self.calls += 1
            self.searches += 1 if search else 0
            self.unpriced += 0 if cost else 1
        return LLMResult(text, spent_tokens=tokens)


# -- the project ------------------------------------------------------------------------------


class Solver:
    """The project at *root*: the CEO's problem, its cycles, and the org that runs them."""

    def __init__(self, root: str | Path = ".", map_dir: str = "map", model: str | None = None,
                 backend: Backend | None = None, parallel: int = 3, builder: Builder | None = None,
                 browser: Builder | None = None) -> None:
        self.ws = Workspace(root, map_dir)
        self.root = self.ws.root
        self.model = model
        self.backend = backend
        self.parallel = max(1, parallel)
        self.state_path = self.root / STATE_FILE
        self._save_lock = threading.Lock()
        self.unpriced = 0  # LLM calls in the current cycle with no known price
        self.builder: Builder = builder or self._build
        self.browser: Builder = browser or self._browse
        self._cycle_no = 0
        self._kinds_on: frozenset[str] = frozenset()
        self._search_engine = ""
        self.searches = 0  # web-search calls in the current cycle
        self._build_names: set[str] = set()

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

    @property
    def builds(self) -> bool:
        """Whether managers may ask for build workstreams (coding agents that run code here)."""
        return bool(self.load().get("builds", False))

    def set_builds(self, on: bool) -> None:
        state = self.load()
        state["builds"] = bool(on)
        self.save(state)

    @property
    def web_search(self) -> str:
        """The engine prompts marked config(web_search=true) (the discover step) search with:
        "exa", "native", or "" (off)."""
        return search_engine(self.load().get("web_search"))

    def set_web_search(self, engine: "str | bool") -> None:
        """Turn web search off ("", False, "off") or on with an engine; True means exa (the cheaper)."""
        if engine is True:
            engine = "exa"
        name = search_engine(engine)
        if engine not in (False, None, "", "off") and not name:
            raise ValueError(f"web search engine must be one of off, {', '.join(SEARCH_ENGINES)}; got {engine!r}.")
        state = self.load()
        state["web_search"] = name
        self.save(state)

    @property
    def browse(self) -> bool:
        """Whether managers may ask for browse workstreams (browser agents on live websites)."""
        return bool(self.load().get("browse", False))

    def set_browse(self, on: bool) -> None:
        state = self.load()
        state["browse"] = bool(on)
        self.save(state)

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
                   "builds": state.get("builds", False), "browse": state.get("browse", False),
                   "web_search": search_engine(state.get("web_search")),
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

    def answer(self, cycle_index: int, answers: list[str], picks: list[list[str]] | None = None) -> None:
        """Store the CEO's answers to cycle *cycle_index*'s requests (blank = unanswered).

        *picks* are the options ticked per request (any number); the stored ``answer``
        is those options then the CEO's own words, so the next cycle reads one text.
        """
        state = self.load()
        c = state["cycles"][cycle_index]
        picks = list(picks or [])
        out = []
        for i, q in enumerate(c["questions"]):
            text = (answers[i] if i < len(answers) else "") or ""
            picked = [p for p in (picks[i] if i < len(picks) else []) if p]
            combined = "; ".join(picked + ([text.strip()] if text.strip() else []))
            if combined:
                out.append({"question": q, "answer": combined, "picked": picked, "note": text.strip()})
        c["answers"] = out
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
             models: dict[str, str] | None = None) -> tuple[dict[str, Any], float]:
        """Run *select* (and its upstream) with a fresh Meter; (results, cost in USD).

        *models* ({name: template source}) runs those models instead of map/'s.
        """
        import promptmap

        meter = Meter(self._backend(), web_search=self._search_engine)
        kwargs: dict[str, Any] = {}
        if on_model:
            kwargs["on_model_start"] = on_model
        if models is not None:
            kwargs["models_from_dict"] = models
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
            self.searches += meter.searches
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
        self._cycle_no = len(state["cycles"]) + 1
        self._kinds_on = frozenset(k for k, key in KIND_SETTING.items() if state.get(key))
        self._search_engine = search_engine(state.get("web_search"))
        self.searches = 0
        self._build_names = set()
        problem, budget = state["problem"], float(state["budget"])
        if not problem:
            raise RoundError("No problem yet: set one first.")
        self.ensure_pipeline()
        note = on_event or (lambda who, what: None)
        # What the team can do, so the COO and managers plan with it (cycle_context.prompt).
        agents = {"build": "build" in self._kinds_on, "browse": "browse" in self._kinds_on,
                  "web_search": self._search_engine}
        base = {"problem": problem, "budget": budget, "history": self.history(), "agents": agents}

        note("COO", "refining the ask and allocating")
        out, coo_cost = self._run(["allocate"], base, lambda m: note("COO", m))
        coo = {**out["refine"], "spent": coo_cost}
        plan = [w for w in (out["allocate"] or {}).get("workstreams", []) if isinstance(w, dict)]
        # Keep back what the COO's own report will cost (about what allocating cost).
        to_share = max(budget - 2 * coo_cost, 0.0)
        if to_share <= 0:
            return self._not_run(state, budget, coo, coo_cost, note)
        # The COO may hand work straight to an agent; one needs at least MIN_BUILD_RUNS
        # times what the COO's own allocation cost.
        workstreams, unfunded = self._fund_with_minimum(plan, to_share, "", None, 1, self._kinds_on,
                                                        MIN_BUILD_RUNS * coo_cost)
        coo["allocated"] = [{"title": w["title"], "budget": w["budget"]} for w in workstreams]
        coo["unfunded"] = [d.get("title", "") for d in unfunded]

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
            **_requests(summary.get("questions")),
            "answers": [],
            "spend": {"coo": coo_cost + summary_cost, "workstreams": ws_spend,
                      "total": coo_cost + summary_cost + ws_spend, "unpriced_calls": self.unpriced,
                      "web_searches": self.searches},
        }
        state = self.load()
        state["cycles"].append(cycle)
        self.save(state)
        note("COO", "done")
        return cycle

    @staticmethod
    def _fund(plan: list[dict], amount: float, parent_path: str, parent_title: str | None,
              depth: int, kinds: frozenset[str] = frozenset()) -> list[dict]:
        """Workstreams from a plan of {title, brief, share, kind}: each gets its share of *amount*.

        ``kind`` is what the item asks for when it is one of *kinds* (the agent kinds
        turned on), else ``think``.
        """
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
                "kind": kind if (kind := str(p.get("kind") or "").strip().lower()) in kinds else "think",
                "spent": 0.0, "total_spent": 0.0,
                "status": "planned",
                "children": [], "unfunded": [],
            })
        return out

    def _fund_with_minimum(self, asks: list[dict], amount: float, path: str, title: str | None, depth: int,
                           kinds: frozenset[str], min_agent: float) -> tuple[list[dict], list[dict]]:
        """:meth:`_fund`, but an agent below *min_agent* goes unfunded (the smallest first),
        which raises the others' share; (funded workstreams, asks left unfunded)."""
        funded, unfunded = list(asks), []
        while True:
            kids = self._fund(funded, amount, path, title, depth, kinds)
            short = [i for i, k in enumerate(kids) if k["kind"] in AGENT_KINDS and k["budget"] < min_agent]
            if not short:
                return kids, unfunded
            unfunded.insert(0, funded.pop(min(short, key=lambda i: kids[i]["budget"])))

    def _not_run(self, state: dict, budget: float, coo: dict, coo_cost: float,
                 note: Callable[[str, str], None]) -> dict[str, Any]:
        """The budget went on the COO's own calls: record that (and its spend), skip the report."""
        need = 10 * coo_cost
        message = (f"Not run: the COO's own calls cost ${coo_cost:.4f} of the ${budget:.4f} budget, which leaves "
                   f"nothing for the workstreams once its report is paid for. Raise the budget to at least "
                   f"${need:.2f} for this model.")
        coo["allocated"], coo["unfunded"] = [], []
        cycle = {"budget": budget, "coo": coo, "workstreams": [], "not_run": True,
                 "summary": {"answer": message, "actions": []}, "questions": [], "question_options": [],
                 "question_types": [], "answers": [],
                 "spend": {"coo": coo_cost, "workstreams": 0.0, "total": coo_cost,
                           "unpriced_calls": self.unpriced, "web_searches": self.searches}}
        state = self.load()
        state["cycles"].append(cycle)
        self.save(state)
        note("COO", f"done: {message}")
        return cycle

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
        if w.get("kind") in AGENT_KINDS:
            self._run_agent(w, ctx, note)
            return
        w["status"] = "running"
        brief = {k: w[k] for k in ("path", "title", "brief", "parent", "budget")}
        brief["can_delegate"] = w["depth"] < MAX_DEPTH
        # Its sub-workstreams are leaves (MAX_DEPTH 2), so an agent is always one of those.
        kinds = self._kinds_on if brief["can_delegate"] else frozenset()
        brief["can_build"], brief["can_browse"] = "build" in kinds, "browse" in kinds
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
            kids, unfunded = self._fund_with_minimum(asks[:n], left, w["path"], w["title"], w["depth"] + 1,
                                                     kinds, MIN_BUILD_RUNS * cost)
            w["children"] = kids
            w["unfunded"] = [d.get("title", "") for d in unfunded + asks[n:]]
            if w["children"]:
                note(who, f"delegating to {len(w['children'])} sub-workstream(s)")
            manager = {"title": w["title"], "problem": (out.get("define") or {}).get("problem", ""),
                       "answer": (out.get("deliver") or {}).get("answer", "")}
            self._run_level(w["children"], {**ctx, "manager": manager}, note)
        elif asks:
            w["unfunded"] = [d.get("title", "") for d in asks]
        w["total_spent"] = w["spent"] + sum(c["total_spent"] for c in w["children"])
        note(who, f"done (${w['total_spent']:.4f} of ${w['budget']:.4f})")

    # -- agent workstreams (build, browse) ---------------------------------------------------

    def _run_agent(self, w: dict, ctx: dict, note: Callable[[str, str], None]) -> None:
        """Run a build (coding agent) or browse (browser agent) workstream.

        Its files go to builds/cycle-<n>/<path>/; what it did is stored under ``w[kind]``.
        """
        who, kind = f"{w['path']} {w['title']}", w["kind"]
        w["status"] = "running"
        note(who, "coding agent building" if kind == "build" else "browser agent browsing")
        run = self.builder if kind == "build" else self.browser
        try:
            out = run(w, ctx, lambda m: note(who, m))
        except Exception as exc:  # noqa: BLE001 — a failed agent fails only this workstream
            w["status"], w["error"] = "failed", str(exc)
            note(who, f"failed: {exc}")
            return
        folder = Path(BUILDS_DIR) / f"cycle-{self._cycle_no}" / w["path"]
        target = self.root / folder
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        for rel, data in (out.get("files") or {}).items():
            dest = (target / rel).resolve()
            if target.resolve() not in dest.parents:
                continue  # a path that would land outside the build folder
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data if isinstance(data, bytes) else str(data).encode("utf-8"))
        diff = str(out.get("diff") or "")
        if len(diff) > BUILD_DIFF_MAX:
            diff = diff[:BUILD_DIFF_MAX] + f"\n… (diff cut at {BUILD_DIFF_MAX} characters)\n"
        output = out.get("output", "")
        w[kind] = {
            "output": output if isinstance(output, str) else json.dumps(output),
            "changes": dict(out.get("changes") or {}),
            "deleted": list(out.get("deleted") or []),
            "diff": diff,
            "folder": folder.as_posix(),
            "n_calls": int(out.get("n_calls") or 0),
        }
        w["spent"] = w["total_spent"] = float(out.get("cost") or 0.0)
        with self._save_lock:
            self.unpriced += int(out.get("unpriced_calls") or 0)
        w["status"] = "done"
        note(who, f"done (${w['total_spent']:.4f} of ${w['budget']:.4f})")

    def _build_name(self, title: str, path: str, prefix: str = "build") -> str:
        """The promptmap model name for an agent: by title, so a later cycle's build of the
        same title continues from this one's files (coding_agent's warm start)."""
        slug = "".join(ch if ch.isalnum() else "_" for ch in title.lower()).strip("_")[:40] or prefix
        name = f"{prefix}_{slug}"
        with self._save_lock:
            if name in self._build_names:  # two builds of one title in a cycle: keep them apart
                name = f"{name}_{path.replace('.', '_')}"
            self._build_names.add(name)
        return name

    def _build(self, w: dict, ctx: dict, on_model: Callable[[str], None]) -> dict:
        """The real builder: map/build/'s prompts, run as promptmap's ``coding_agent``.

        ``config()`` cannot read promptdata, so the allocation goes in as one more
        ``config(agent_cost_limit=...)`` after yours (the last value wins).
        """
        build_dir = self.root / self.ws.map_dir / "build"
        context_src = (build_dir / "build_context.prompt").read_text(encoding="utf-8")
        build_src = (build_dir / "build.prompt").read_text(encoding="utf-8")
        name = self._build_name(w["title"], w["path"])
        extra = {"agent_cost_limit": round(w["budget"], 6)}
        if self.model:
            extra["agent_model"] = self.model
        build_src += "\n{{ config(" + ", ".join(f"{k}={json.dumps(v)}" for k, v in extra.items()) + ") }}\n"
        brief = {k: w[k] for k in ("path", "title", "brief", "parent", "budget")}
        out, meter_cost = self._run([name], {**ctx, "workstream": brief},
                                    on_model, models={"build_context": context_src, name: build_src})
        r = out[name] if isinstance(out.get(name), dict) else {}
        result = r.get("result")
        entries = getattr(result, "entries", {}) or {}
        files = {p: f.read_bytes() for p, f in entries.items()}
        changes = r.get("changes") or {}
        return {
            "output": r.get("output", ""),
            "files": files,
            "changes": {p: len(files[p]) if p in files else 0 for p in changes},
            "deleted": r.get("deleted") or [],
            "diff": (r.get("sum_of_changes") or {}).get("unified_diff", ""),
            # The agent's own calls bypass the Meter (mini-swe-agent calls LiteLLM itself);
            # the Meter has any merge / verify calls coding_agent made through promptmap.
            "cost": float(r.get("cost") or 0.0) + meter_cost,
            "n_calls": int(r.get("n_calls") or 0),
            "unpriced_calls": int(r.get("unpriced_calls") or 0),
        }

    def _browse(self, w: dict, ctx: dict, on_model: Callable[[str], None]) -> dict:
        """The real browser: map/browse/'s prompts, run as promptmap's ``browser_use`` kind.

        pm-solve adds ``config(browser_report_usage=true)`` after yours, so the run reports
        what it cost (browser-use calls its LLM itself: the Meter never sees it).
        browser-use has no cost limit; ``browser_max_steps`` in browse.prompt is the stop.
        """
        browse_dir = self.root / self.ws.map_dir / "browse"
        context_src = (browse_dir / "browse_context.prompt").read_text(encoding="utf-8")
        browse_src = (browse_dir / "browse.prompt").read_text(encoding="utf-8")
        name = self._build_name(w["title"], w["path"], prefix="browse")
        extra: dict[str, Any] = {"browser_report_usage": True}
        if self.model:
            extra["browser_model"] = self.model
        browse_src += "\n{{ config(" + ", ".join(f"{k}={json.dumps(v)}" for k, v in extra.items()) + ") }}\n"
        brief = {k: w[k] for k in ("path", "title", "brief", "parent", "budget")}
        out, meter_cost = self._run([name], {**ctx, "workstream": brief},
                                    on_model, models={"browse_context": context_src, name: browse_src})
        r = out[name] if isinstance(out.get(name), dict) else {"output": str(out.get(name) or "")}
        files: dict[str, bytes] = {}
        for item in r.get("files") or []:
            if hasattr(item, "entries"):  # a downloaded folder
                files.update({f"{item.name}/{p}": f.read_bytes() for p, f in item.entries.items()})
            else:
                files[item.name] = item.read_bytes()
        return {
            "output": r.get("output", ""),
            "files": files,
            "changes": {p: len(b) for p, b in files.items()},
            "cost": float(r.get("cost") or 0.0) + meter_cost,
            "n_calls": int(r.get("n_calls") or 0),
            "unpriced_calls": int(r.get("unpriced_calls") or 0),
        }


def _requests(raw: Any) -> dict[str, list]:
    """The COO's 3 requests as ``questions`` (the text, as before) plus ``question_options``
    (what the CEO can tick) and ``question_types`` (question / task).  Plain strings
    (an older summary.prompt) have no options."""
    questions, options, types = [], [], []
    for item in list(raw or [])[:3]:
        if isinstance(item, dict):
            text = str(item.get("ask") or item.get("question") or "").strip()
            opts = [str(o).strip() for o in item.get("options") or [] if str(o).strip()][:4]
            kind = "task" if str(item.get("type") or "").strip().lower().startswith("task") else "question"
        else:
            text, opts, kind = str(item).strip(), [], "question"
        if text:
            questions.append(text)
            options.append(opts)
            types.append(kind)
    return {"questions": questions, "question_options": options, "question_types": types}


def _results_text(workstreams: list[dict], indent: str = "") -> str:
    lines = []
    for w in workstreams:
        if w.get("kind") in AGENT_KINDS:
            kind = w["kind"]
            b = w.get(kind) or {}
            files = ", ".join(b.get("changes") or {}) or "none"
            made = "built in" if kind == "build" else "downloads in"
            lines.append(f"{indent}- {w['path']} {w['title']} [{kind}, {w['status']}]: brief: {w['brief']} "
                         f"{made} {b.get('folder', '-')} (files: {files}); agent's answer: "
                         f"{(b.get('output') or w.get('error', ''))[:3000]}")
            continue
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
           "PIPELINE", "MAX_DEPTH", "WS_STAGES", "BUILDS_DIR", "MIN_BUILD_RUNS", "Builder", "AGENT_KINDS"]
