# promptmap-solve (`pm-solve`)

Work a problem in cycles, run like a small company of LLM prompts on a budget.

- **You are the CEO.** You state the problem, set the budget for each cycle (USD of LLM
  spend), and answer the COO's 3 next tasks / requests after each cycle.
- **The COO** refines your ask, splits it into 2 to 4 workstreams and shares the budget
  between them. At the end of the cycle it combines their results into the answer, the
  actions and 3 next tasks / requests for you, each with options to tick.
- **Each workstream is a manager** who runs their own double diamond on their brief, and
  can hand what is left of their budget to sub-workstreams. Each sub-workstream runs
  the same double diamond.
- **The CFO** reports the spend back to you: what each workstream spent against what it
  was given, and how that splits between its own work and its sub-workstreams.

```bash
pip install promptmap-solve
pm-solve "our B2B SaaS loses 40% of new customers in month one" -m openrouter/deepseek/deepseek-v4.1-flash-1017 -b 0.05
pm-solve          # the next cycle (asks the last cycle's questions first)
pm-solve --ui     # the dashboard: http://127.0.0.1:8000
```

## Where it came from

The first sketch: a loop that diverges and converges twice, with three questions
for the human at the bottom.

![The original sketch: diverge/converge to an impact statement, a single prompt to workstreams, diverge/converge to an answer that loops back, and 3 questions for the human](docs/original-sketch.png)

pm-solve 0.2 keeps that loop and gives each workstream its own double diamond:

```
CEO: problem + budget ──► COO: refine ─► allocate ──┬─► manager 1: double diamond ─┬─► sub-workstream 1.1 …
                                                     ├─► manager 2: double diamond   └─► sub-workstream 1.2 …
                                                     └─► manager 3: double diamond
                          COO: report (answer, actions, 3 requests)   ◄── every manager's delivery
CEO answers ──► next cycle                CFO: spend per workstream ◄── every LLM call, metered
```

One manager's double diamond (`map/workstream/`):

```
angles ─► discover (one call per angle) ─► define ─► options ─► develop (one call per option) ─► deliver
└────────── diamond 1: the problem ─────────────┘    └────────── diamond 2: the solution ───────────┘
```

| File | Who | Output |
| --- | --- | --- |
| `map/coo/cycle_context.prompt` | (template, no LLM call) | problem, budget, earlier cycles and your answers |
| `map/coo/refine.prompt` | COO | refined ask, "done when", assumptions |
| `map/coo/allocate.prompt` | COO | 2 to 4 workstreams with budget shares |
| `map/workstream/ws_context.prompt` | (template) | the manager's brief and budget |
| `map/workstream/angles.prompt`, `discover.prompt` | manager | 3 angles, then one finding per angle |
| `map/workstream/define.prompt` | manager | the one problem to solve |
| `map/workstream/options.prompt`, `develop.prompt` | manager | 3 options, then a plan per option |
| `map/workstream/deliver.prompt` | manager | answer, next action, sub-workstreams to fund |
| `map/coo/summary.prompt` | COO | the cycle's answer, actions, 3 next tasks / requests for the CEO with options |
| `map/build/build_context.prompt`, `build.prompt` | build workstream | a coding agent's brief; it writes and runs code (only with `--builds`) |
| `map/browse/browse_context.prompt`, `browse.prompt` | browse workstream | a browser agent's brief; it looks things up on live websites (only with `--browse`) |

## Budget rules

- If the COO's own calls use up the budget (a dearer model with a small budget), the cycle
  is recorded as "not run" with the budget it needs, and no report is paid for.

- The COO keeps back about what its own allocation cost, to pay for its report, and shares
  the rest by the shares it chose.
- A manager runs their double diamond first. Whatever is left can fund the sub-workstreams
  the manager asked for. It funds only as many as it can pay for, at about what the manager's
  own run cost, biggest share first. The rest are listed as "not funded".
- Sub-workstreams cannot delegate further (`MAX_DEPTH = 2`).
- Spend is measured, not estimated: every call goes through a meter priced with LiteLLM's
  cost table. Prompt-cache hits cost nothing. A workstream can overspend its allocation by
  up to one run, and the CFO view shows that in red.

## Build workstreams (coding agents)

Some answers need something *made*: a script that pulls the numbers, a calculation, a
prototype. With builds on (`pm-solve --builds`, or the **Builds** box in the dashboard;
kept in `solve.json`), a manager may ask for a sub-workstream of `"kind": "build"`. It is
run by promptmap's `coding_agent` (mini-swe-agent), which writes and runs code in an empty
scratch folder:

- **Builds run code on your machine.** The agent runs shell commands (mini-swe-agent's
  local environment) in a scratch copy, not in your project, but nothing stops a command
  from reaching elsewhere. That is why builds are off by default.
- Its files are written to `builds/cycle-<n>/<path>/`, so you can open and run them.
  `solve.json` keeps only the file names and sizes, the diff (cut at 20,000 characters)
  and the agent's answer.
- A build is funded only with at least 3 times its manager's own run cost (agents make
  many calls); smaller ones are listed as "not funded". Its allocation is the agent's cost
  limit (pm-solve adds `config(agent_cost_limit=...)` to `build.prompt` when it runs it),
  and `build.prompt` sets a hard stop of 30 steps.
- The agent calls LiteLLM itself, so its spend comes from promptmap's report of the
  agent's own calls (the provider's price, e.g. OpenRouter's, when LiteLLM has none) and is
  in the CFO's totals. Calls with no price at all count as $0 in the CFO warning.
- The COO can hand work straight to an agent too (a top-level `build` / `browse`
  workstream, funded only with at least 3 times what the COO's own allocation cost), and
  every COO and manager prompt is told which agents are on, so a request such as "open
  these listings in my browser" goes to a coding agent instead of being answered with
  "no browser tool is attached".
- A later cycle's build with the same title continues from the earlier build's files
  (coding_agent's warm start) instead of starting empty.
- The COO's report sees each build's answer and folder, so it can cite what was built.

## Browse workstreams (browser agents)

With browse on (`pm-solve --browse`, or the **Browse** box; needs
`pip install 'promptmap-solve[browse]'`, Python 3.11+, and Chrome or Chromium), a manager
may also ask for `"kind": "browse"`: promptmap's `browser_use` kind runs a
[browser-use](https://github.com/browser-use/browser-use) agent in a real browser, on the
project's model, to find facts on live websites (prices, listings, council rules).

- Headless by default, read only (the prompt tells it not to log in, buy or submit
  forms), at most 20 steps (`browser_max_steps` in `browse.prompt`). browser-use has no
  cost limit, so the step cap is the stop. Set `browser_headless=False` to watch it.
- Search engines usually block automated browsers with a CAPTCHA; the prompt sends the
  agent straight to the site that should hold the answer.
- Funding works like builds (at least 3 times the manager's own run). Downloads land in
  `builds/cycle-<n>/<path>/`; its answer goes to the COO's report.
- Spend: pm-solve adds `config(browser_report_usage=true)`, so the run reports browser-use's
  own `cost_usd` and request count. A model browser-use has no price for (DeepSeek on
  OpenRouter, for one) counts its calls as unpriced in the CFO warning.
- Projects made before pm-solve 0.3.0 keep their old `map/workstream/deliver.prompt`
  (pm-solve never overwrites your prompts): delete it to get the version that offers
  `browse`.

## Web search (discover step)

With web search on (`pm-solve --web-search exa` or `native`, or the **Web search** menu;
off by default, kept in `solve.json`), the discover step's calls carry OpenRouter's
server-side web search tool:

```json
{"type": "openrouter:web_search", "parameters": {"engine": "exa"}}
```

so managers look up current facts and list their sources (linked in the Discover bullets).
Only prompts with `config(web_search=true)` search: `map/workstream/discover.prompt` ships
with it; add it to any other prompt to let that one search too. It needs an OpenRouter model.

Neither engine is free. Measured with `openrouter/google/gemini-4-hydrogen` (Dec 2026):

| | per call |
|---|---|
| no search | about $0.008 |
| `exa` (the default when you turn it on) | about $0.13; most of it the results' tokens (about $0.06 with deepseek) |
| `native` | about $0.55 |

A cycle makes about 12 discover calls, so about $1.50 with exa or $7 with native: raise the
budget. The spend is what OpenRouter bills (search included), and the CFO view counts the
searches. A `discover.prompt` from before pm-solve 0.3.2 has no `web_search=true`: rename
it (pm-solve writes the new one) to use this.

## The dashboard

`pm-solve --ui` serves an [hstream](https://pypi.org/project/hstream/) app. At the top
you are the CEO: the problem (a Web Awesome `<wa-textarea>` in a foldable `<wa-details>` that remembers open or closed in your browser;
it grows with the text) and the budget per cycle. **Clear** (top
right) starts over: it wipes the problem, every cycle and your answers, keeps the budget,
and saves the old state as `solve.<time>.json`. Pick a cycle and a view:

- **COO view**: the refined ask and allocation, the workstreams as read-only dot-dash
  bullets (`hs.outline` from hstream-outline): one bullet per manager with its spend,
  a folded "Double diamond" bullet (brief, discover, define, develop, deliver), then its
  sub-workstreams and any it asked for but could not fund. A build workstream is marked
  `build`: its bullets are the agent's answer, the files it made (with sizes), the diff
  (folded) and its folder. Click a dot to fold or open
  it; folds are kept for that cycle. The answer and actions sit on the right.
- **CFO view**: budget, spend, what is left (or over), and what the COO spent; a card per
  workstream with spend against allocation (a build's card says "coding agent: N calls").
  Double-click a workstream to see its
  breakdown: its own double diamond and each sub-workstream. Spend by cycle sits below.

Below the views are the COO's 3 next tasks / requests for the CEO, each marked
`question` or `task` (approve spend, make a call, share data). Each comes with 2 to 4
options: tick any number of them, and/or write your own answer below. The next cycle
reads the ticked options followed by your words. In the terminal, `pm-solve` lists the
options numbered; reply `1,3`, or `2 but cap it at $150`, or just your own words. (A
`map/coo/summary.prompt` from before pm-solve 0.3.1 asks plain questions with no options:
delete it to get the new one.) "Save answers & run next cycle"
starts the cycle in the background. The page shows who is working on what and updates
in place every 3 s (an htmx poll that hstream morphs into the page, so no flash and no
lost scroll or folds) until the cycle is done.

Cycles and your answers are kept in `solve.json`, and every run is in `.promptmap/`
(`promptmap docs` shows the rendered prompts and outputs). The prompts are copied into
`map/` on first run and never overwritten, so edit them freely.

Model: `--model` (any LiteLLM name, written to `settings.yml`), or the project's
`settings.yml`, or `PM_SOLVE_MODEL`. Keys come from the environment or `.env`.

## hstream-outline (not on PyPI yet)

The bullets come from `hstream-outline`, which is only in the hstream repo so far.
`vendor/hstream_outline-0.1.0-py3-none-any.whl` is built from
`../../hstream/hstream-outline` by `scripts/vendor_outline.sh`. It is a wheel rather
than a path to that folder, because the folder's own uv sources would pull in the local
hstream checkout in place of hstream from PyPI. Once hstream-outline is published,
depend on it by name and delete `vendor/`.
