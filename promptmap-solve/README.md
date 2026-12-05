# promptmap-solve (`pm-solve`)

Work a problem in rounds. Each round is a fixed [promptmap](https://pypi.org/project/promptmap/)
pipeline that spreads out over several prompts and then narrows to one answer (diverge, then converge),
and ends with three questions for you. Your answers and the round's actions feed the next round.

```bash
pip install promptmap-solve
pm-solve "our B2B SaaS loses 40% of new customers in month one" -m openai/gpt-5-mini   # one round
pm-solve          # the next round (asks the last round's questions first)
pm-solve --ui     # the dashboard: http://127.0.0.1:8000
```

## One round

```
            ┌──────────── answer / action loops back as context ─────────────┐
            ▼                                                                │
 issues ─► explore (one call per issue) ─► impact ─► workstreams ─► work (one call per workstream) ─► action
 diverge                                   converge  single          diverge                          converge
            └──────────── every stage ─► questions: 3 questions for the human ┘
```

| Stage | File | Output |
| --- | --- | --- |
| context | `map/context.prompt` (template, no LLM call) | problem + earlier rounds and your answers |
| issues | `map/issues.prompt` | 3 to 5 potential issues and opportunities |
| explore | `map/explore.prompt` (`each=`) | finding, impact and confidence per issue |
| impact | `map/impact.prompt` | one-line impact statement |
| workstreams | `map/workstreams.prompt` | 3 workstreams |
| work | `map/work.prompt` (`each=`) | answer and next action per workstream |
| action | `map/action.prompt` | the round's answer and actions |
| questions | `map/questions.prompt` | 3 questions for you |

The prompts are copied into `map/` on first run and never overwritten, so edit them freely.
Rounds and your answers are kept in `solve.json`; every run is in `.promptmap/`
(`promptmap docs` shows the rendered prompts and outputs).

## The dashboard

`pm-solve --ui` serves an [hstream](https://pypi.org/project/hstream/) app: the problem,
the four stages of the selected round side by side, and the three questions with answer
boxes. "Save answers & run next round" starts the round in the background; the page shows
which stage is running and reloads when the round is done.

Model: `--model` (any LiteLLM name, written to `settings.yml`), or the project's `settings.yml`,
or `PM_SOLVE_MODEL`. Keys come from the environment or `.env`.
