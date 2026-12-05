"""
The pm-solve dashboard: an hstream script (``pm-solve --ui`` serves it).

Reads and writes the project in ``$PM_SOLVE_ROOT`` through :class:`Solver`, so
``solve.json`` and ``map/`` stay the source of truth.  Each interaction reruns
this script top to bottom; a round runs in a background thread
(:class:`Runner`) and the page reloads every 3 s until it is done.
"""

from __future__ import annotations

import html
import os

from hstream import hs

from promptmap_solve.session import STAGES, Runner, Solver

solver = Solver(os.environ.get("PM_SOLVE_ROOT", "."))
model = os.environ.get("PM_SOLVE_MODEL", "")
runner = Runner.for_root(solver.root)

hs.page_asset("""<style>
main.container, .container { max-width: 1500px; }
body { padding: 1rem 2rem; }
.ps-col p { font-size: .9rem; }
.ps-head { display:flex; justify-content:space-between; align-items:baseline; gap:1rem; }
.ps-flow { display:grid; grid-template-columns: repeat(4, 1fr); gap: .75rem; margin: 1rem 0; }
.ps-col { border: 1px solid var(--pico-muted-border-color); border-radius: 10px; padding: .75rem 1rem;
          background: var(--pico-card-background-color); max-height: 460px; overflow-y: auto; }
.ps-col h4 { margin: 0 0 .25rem; font-size: .95rem; }
.ps-tag { font-size: .7rem; text-transform: uppercase; letter-spacing: .06em; color: var(--pico-muted-color); }
.ps-col ol { padding-left: 1.1rem; margin: .5rem 0 0; } .ps-col li { margin-bottom: .5rem; font-size: .9rem; }
.ps-col small { color: var(--pico-muted-color); display:block; }
.ps-big { font-size: 1rem; font-weight: 600; margin-top: .5rem; }
.ps-pill { font-size:.7rem; padding: .05rem .4rem; border-radius: 999px; background: var(--pico-muted-border-color); }
.ps-pill.large { background:#f6c177; color:#000 } .ps-pill.medium { background:#e9e4b8; color:#000 }
.ps-qs { border: 2px solid var(--pico-primary); border-radius: 10px; padding: 1rem; }
.ps-empty { color: var(--pico-muted-color); font-style: italic; }
</style>""")

esc = html.escape


def column(tag: str, title: str, body: str) -> str:
    return f'<div class="ps-col"><div class="ps-tag">{tag}</div><h4>{title}</h4>{body}</div>'


def items(rows: list[str]) -> str:
    return "<ol>" + "".join(f"<li>{r}</li>" for r in rows) + "</ol>" if rows else '<p class="ps-empty">none</p>'


def render_round(r: dict) -> None:
    explore = {e.get("title"): e for e in r.get("explore") or [] if isinstance(e, dict)}
    issues = []
    for it in (r.get("issues") or {}).get("items", []):
        e = explore.get(it.get("title"), {})
        pill = f' <span class="ps-pill {esc(e.get("impact", ""))}">{esc(e.get("impact", ""))}</span>' if e else ""
        detail = esc(e.get("finding") or it.get("why", ""))
        issues.append(f"<b>{esc(it.get('title', ''))}</b>{pill}<small>{detail}</small>")
    impact = r.get("impact") or {}
    work = [f"<b>{esc(w.get('title', ''))}</b><small>{esc(w.get('answer', ''))}</small>"
            f"<small>→ {esc(w.get('next_action', ''))}</small>"
            for w in r.get("work") or [] if isinstance(w, dict)]
    action = r.get("action") or {}
    hs.markdown('<div class="ps-flow">'
                + column("diverge → converge", "Issues & opportunities", items(issues))
                + column("answer", "Impact statement",
                         f'<div class="ps-big">{esc(impact.get("statement", ""))}</div>'
                         f'<small>{esc(impact.get("because", ""))}</small>')
                + column("single → diverge", "Workstreams", items(work))
                + column("converge → loops back", "Answer / action",
                         f'<p>{esc(action.get("answer", ""))}</p>'
                         + items([esc(a) for a in action.get("actions", [])]))
                + "</div>")


# -- header -----------------------------------------------------------------------------------

state = solver.load()
rounds = state["rounds"]
hs.markdown(f'<div class="ps-head"><h2>pm-solve</h2><small>{esc(model)} · {esc(str(solver.root))} · '
            f'{len(rounds)} round{"s" if len(rounds) != 1 else ""}</small></div>')

problem = hs.text_input("Problem", default_value=state["problem"],
                        placeholder="Describe the problem to solve…", key="problem")
if problem.strip() != state["problem"]:
    solver.set_problem(problem)
    state = solver.load()

status = hs.placeholder()

# -- the current round ------------------------------------------------------------------------

if not rounds:
    hs.markdown('<p class="ps-empty">No rounds yet. Write the problem, then run the first round.</p>')
    view = None
else:
    labels = [f"Round {i + 1}" for i in range(len(rounds))]
    pick = hs.select_box(labels, default_value=labels[-1], title="Round", key=f"round_{len(rounds)}")
    view = labels.index(pick)
    render_round(rounds[view])

# -- three questions for the human ------------------------------------------------------------

answers: list[str] = []
if view is not None:
    r = rounds[view]
    given = {a["question"]: a["answer"] for a in r.get("answers", [])}
    with hs.html("section", klass="ps-qs"):
        hs.markdown(f"#### 3 questions for you (round {view + 1})")
        for i, q in enumerate(r.get("questions", [])):
            answers.append(hs.text_input(q, default_value=given.get(q, ""), key=f"a_{view}_{i}"))
        latest = view == len(rounds) - 1
        if not latest:
            hs.markdown("<small>Answers to an earlier round count from the next round you run.</small>")

def show_progress() -> None:
    """While a round runs: which stages are done, and reload in 3 s to look again."""
    steps = " · ".join(f"<b>{st}</b> ✓" if st in runner.done else
                       (f"<b>{st}…</b>" if st == runner.stage else f"<span class='ps-empty'>{st}</span>")
                       for st in STAGES)
    status.markdown(f"<article>Running round {len(rounds) + 1}: {steps}</article>"
                    "<script>setTimeout(() => location.reload(), 3000)</script>")


if runner.running:
    show_progress()
else:
    if runner.error:
        status.markdown(f"<article><b>Last round failed:</b> {esc(runner.error)}</article>")
    label = "Save answers & run next round" if rounds else "Run first round"
    if hs.button(label, full_width=True, key="run"):
        if view is not None:
            solver.answer(view, answers)
        if not solver.problem:
            status.markdown("<article>Write the problem first.</article>")
        elif runner.start(solver):
            show_progress()
    elif view is not None and any(answers):
        solver.answer(view, answers)
