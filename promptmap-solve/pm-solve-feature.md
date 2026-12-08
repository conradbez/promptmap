# Feature: build workstreams (coding agents in pm-solve)

Status: **done in pm-solve 0.2.8 / promptmap 0.9.14** (continuing a build by title comes free from coding_agent's warm start; `"continues"` not added). bd issue: `prompt-build-tool-for-LLMs-qjm`.
Written 2026-12-07 against pm-solve 0.2.7 / promptmap's `coding_agent` model kind.
Updated 2026-12-08 to pm-solve 0.3.4: see [What shipped after builds](#what-shipped-after-builds-029-to-034).

## Why

Today every workstream only *thinks*: a manager runs a double diamond of plain
LLM calls (JSON out). Some answers need something *made* to be credible: a
script that pulls the numbers, a prototype, a spreadsheet model, a scraper. A
manager should be able to ask for a **build workstream**: a coding agent
(promptmap's `coding_agent`, mini-swe-agent) that writes and runs code in a
scratch folder, inside the budget the manager hands it, with the CFO seeing what it
cost and the CEO seeing what it made.

## What the user sees

- **COO view**: a build workstream is a bullet like any sub-workstream, marked
  `build`. Its children are the agent's final answer, the files it
  created or changed (names, sizes), and the diff (folded). A link/path to the
  folder on disk: `builds/cycle-<n>/<path>/`.
- **CFO view**: its card shows spend against allocation like any other; the
  breakdown says "coding agent" instead of "own double diamond".
- **Answer / actions**: the COO summary may cite what was built ("see
  builds/cycle-3/1.2/").
- **Next cycle**: a later build workstream with the same title continues from
  the previous cycle's folder instead of starting empty.

## Design

### 1. Managers ask for a build

`pipeline/workstream/deliver.prompt`: each `delegate` item gets a `kind`:

```json
{"title": "...", "brief": "...", "share": 0.5, "kind": "think" | "build"}
```

Wording to add: use `build` only when the brief needs code that *runs*
(data pulls, calculations, a prototype), and say what "done" is (a file, a
number printed, tests passing). Default `think`. Keep `can_delegate` rules.

Sub-workstreams may not delegate (MAX_DEPTH 2), so a build workstream is
always a leaf. The COO's `allocate.prompt` is unchanged at first (top-level
workstreams stay managers); allowing `kind` there is a follow-up.

### 2. A new pipeline: `pipeline/build/`

Copied to `map/build/` like the others (`ensure_pipeline` already uses rglob
and never overwrites).

- `build_context.prompt` (`model_type="template"`): the brief, parent
  manager's defined problem and answer so far, budget, the cycle's problem.
- `build.prompt`:
  ```jinja
  {{ config(model_type="coding_agent", inherit_coding_folder=false,
            agent_cost_limit=promptdata("workstream").budget) }}
  {{ ref('build_context') }}
  Build what the brief asks for in this folder. Run it. Your final output:
  what you built, how to run it, and the result (numbers, findings).
  ```
  Check that `config()` can read `promptdata` (it is Jinja, so it should). If
  not, set the cost limit by writing a `.yml` config or passing it through
  `promptmap.run` config overrides.
- Continuing an earlier cycle's build: find the previous cycle's build
  workstream with the same title. If there is one, give the agent that folder
  as input (`Dir(...)` through a small custom upstream model or
  `inherit_coding_folder` pointing at a template model that returns the
  stored `result`). Ship v1 with empty folders; do continuing as step 6.

### 3. Solver changes (`session.py`)

- `_fund(...)`: keep `kind` on each funded child. A build child needs a
  minimum budget: don't fund a build below about 3× the manager's own run
  cost (agents take many calls); list it as "not funded" like today.
- `_run_workstream(w, ...)`: if `w["kind"] == "build"`, call
  `self._run(["build"], {"workstream": ..., ...})` instead of `WS_STAGES`.
  Store on `w`: `build = {"output", "changes": {path: size}, "deleted",
  "diff" (sum_of_changes.unified_diff, capped ~20k chars), "folder"}`,
  `status`, `own_spent`, `total_spent`.
- Write `result` (the Dir) to `root/builds/cycle-<n>/<path>/` so the user
  can open and run it. Don't put the files in `solve.json` (only sizes, diff).
- `_results_text(...)`: include the build's output so the COO summary sees it.
- `walk`/`find`: unchanged (build workstreams have no children).

### 4. Spend metering: the real work

pm-solve's `Meter` wraps `llm_call`, but **mini-swe-agent calls LiteLLM
itself**, so its calls never reach the Meter: the CFO would show $0.

- In promptmap `executor/mini_swe.py` `run_mini_swe`, return the agent's cost:
  `"cost": agent.model.cost` (mini-swe-agent models count `cost` and
  `n_calls`). Then `executor/coding_agent.py` puts `cost` (and `n_calls`) in
  its output dict. A `hit`/`replay` (no new calls) should report 0 or only
  the new calls' cost.
- pm-solve adds the build's reported `cost` to the meter for that run
  (`own_spent`), so the CFO totals stay right.
- **Unpriced models**: `openrouter/deepseek/deepseek-v4.1-flash-1017` is not in
  LiteLLM's price table. mini-swe-agent's cost tracking may raise or count 0.
  Check its `cost_tracking` setting (`MSWEA_COST_TRACKING=ignore_errors`) and
  read OpenRouter's `usage.cost` from the response if needed, the same way
  `litellm_backend` already falls back to it. Count unpriced agent calls in
  `spend.unpriced_calls` so the CFO warning shows.
- `agent_cost_limit` = the build's allocation. Note the limit is only as good
  as the cost tracking; also set `agent_step_limit` (e.g. 30) as a hard stop.

### 5. Dashboard (`app.py`)

- `ws_node(w)`: for `kind == "build"`, children are "Agent's answer"
  (markdown), "Files" (one line per changed file with size), "Diff"
  (collapsed, in a fenced code block), "Folder: builds/cycle-n/path".
- CFO `spend_drill`: the drilled-in card for a build says "coding agent:
  N calls" in place of the double diamond line.
- `cli.py`: print build outputs and folders in the terminal summary.

### 6. Continue a build next cycle (after v1 works)

See §2. Match by title (or let the manager name an earlier build to
continue: add `"continues": "1.2"` to the delegate item).

## Safety

The agent runs shell commands on the user's machine (mini-swe-agent's
`LocalEnvironment`) in a scratch copy, not the project. That's the same as
pm-code today, but pm-solve runs managers *automatically*. So:
- Off by default: `pm-solve --builds` (and a checkbox in the dashboard,
  stored in `solve.json`) turns build workstreams on. When off, the deliver
  prompt does not offer `kind: build`.
- Say in the README that builds run code locally.

## Tests (`tests/test_solve.py`)

Use a fake: monkeypatch the build step so tests don't need mini-swe-agent.
Simplest is a `Solver(builder=...)` hook that `_run_workstream` calls for
build workstreams (default: the real `_run(["build"])`).

1. A manager that delegates `kind: build` gets a build child; the builder
   is called with its brief and budget; `own_spent` = the cost the builder reports.
2. A build below the minimum budget is listed as not funded.
3. Build output reaches the COO summary prompt (`_results_text`).
4. Files land in `builds/cycle-1/<path>/`; `solve.json` holds only sizes and diff.
5. With builds off, the deliver prompt says nothing about `build`.

Real run: `openrouter/deepseek/deepseek-v4.1-flash-1017` (source `../.env`),
budget 0.10, a problem that needs numbers (e.g. "estimate how many cafés in
Perth could host an outdoor vending machine"), `--builds`. Check the CFO
total matches OpenRouter's usage for the run.

## Done when

- A manager can delegate a build; the agent's files are in `builds/`, its
  answer and diff show in the COO view, its spend in the CFO view.
- Spend for agent calls is metered (not $0), including the unpriced-model case.
- Off unless `--builds` / the checkbox is set.
- Tests above pass; README updated; version bumped (patch), relocked, pushed.

## Files to touch

| File | Change |
| --- | --- |
| `../promptmap/executor/mini_swe.py`, `coding_agent.py` | report `cost`, `n_calls` |
| `src/promptmap_solve/pipeline/workstream/deliver.prompt` | `kind` on delegate items |
| `src/promptmap_solve/pipeline/build/*.prompt` | new |
| `src/promptmap_solve/session.py` | fund/run/store builds, meter agent cost, `builder` hook |
| `src/promptmap_solve/app.py` | build bullets, CFO card text, builds checkbox |
| `src/promptmap_solve/cli.py` | `--builds`, print builds |
| `pyproject.toml` | `mini-swe-agent` dependency (optional extra `builds`?) |
| `tests/test_solve.py`, `README.md` | as above |

## What shipped after builds (0.2.9 to 0.3.4)

### 0.2.9: progress refreshes in place
The dashboard polls with htmx and hstream morphs the page, instead of a full
reload every 3 s. No flash.

### 0.3.0: browse workstreams (browser agents)
- Managers may delegate `"kind": "browse"` (`pm-solve --browse` / **Browse**
  box). promptmap's `browser_use` kind runs it from `map/browse/` on the
  project's model.
- Downloads land in `builds/cycle-<n>/<path>/`; the answer goes to the COO
  report; the CFO card says "browser agent: N calls".
- Build and browse share one path in `session.py` (`_run_agent`, `AGENT_KINDS`).
- extras 0.8.2: `browser_report_usage=true` makes `browser_use` return
  `{output, files, cost, n_calls, unpriced_calls}` (0 from the cache).
  Optional extra: `promptmap-solve[browse]` (Python 3.11+, Chrome/Chromium).
- At most 20 steps (`browser_max_steps`); browser-use has no cost limit, so
  the step cap is the stop.

### 0.3.1: the CEO's 3 next tasks / requests come with options
- `summary.prompt`: each request is a question or a task with 2 to 4 options.
  Cycles store `questions` plus `question_options` / `question_types` (old
  plain strings still load).
- Dashboard: a checkbox per option (tick any number) plus your own words. CLI
  numbers the options (reply `1,3 note`).
- `Solver.answer(..., picks)`: the stored answer is the ticked options, then the note.

### 0.3.2: optional web search in the discover step
- `--web-search` / **Web search** (off by default, kept in `solve.json`).
  Prompts with `config(web_search=true)` send OpenRouter's
  `{"type": "openrouter:web_search", ...}` tool; `discover.prompt` ships with it.
- Spend uses the provider's billed `usage.cost` (search included) over
  LiteLLM's token price. The CFO counts web searches; searched answers cache apart.
- `discover` returns `sources`, linked in the Discover bullets.

### 0.3.3: choice of search engine
- `--web-search off|exa|native` and a dashboard menu. `exa` is the default
  when on (about $0.13 a call); `native` is about $0.55. `solve.json` stores
  the engine (0.3.2's `true` reads as `native`); the cache is keyed per engine.
- A cycle makes about 12 discover calls: about $1.50 with exa, $7 with native.

### 0.3.4: the COO knows and can use agents; "not run" cycles
- `cycle_context` tells the COO and managers which agents are on (a coding
  agent can run shell commands and open pages in the CEO's browser with
  `open <url>`; a browser agent; web search), or that none are. Before this
  the COO answered "no browser tool is attached".
- `allocate` may give a top-level workstream `kind: build` / `browse`, funded
  only at 3x or more the COO's allocation cost. Both levels share
  `_fund_with_minimum`.
- If refine + allocate use up the budget, the cycle is stored as `not_run`
  with the budget it needs ("raise the budget to at least $X"), and the
  report call is skipped.
- A cycle with agents and exa search needs a budget of about $2 to $3.

### Still open
- Not yet checked end to end: a coding agent opening the CEO's Chrome from a
  real cycle (tests use fake agents).
