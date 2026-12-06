"""
The pm-solve dashboard: an hstream script (``pm-solve --ui`` serves it).

You are the CEO: set the problem and the budget per cycle, run a cycle, answer
the COO's three questions.  Two views of the selected cycle:

- **COO**: the refined ask and allocation, the workstreams as a <wa-tree> (each manager's double diamond folded
  (discover, define, develop, deliver) with its sub-workstreams, and the answer.
- **CFO**: budget against spend, per workstream; double-click a workstream to
  see the breakdown of its own run and its sub-workstreams.

Reads and writes the project in ``$PM_SOLVE_ROOT`` through :class:`Solver`, so
``solve.json`` and ``map/`` stay the source of truth.  Each interaction reruns
this script; a cycle runs in a background thread (:class:`Runner`) and the page
reloads every 3 s until it is done.
"""

from __future__ import annotations

import html
import os

from hstream import component, hs, wa
from hstream.components.components import _post_url

from promptmap_solve.session import Runner, Solver, find, walk

solver = Solver(os.environ.get("PM_SOLVE_ROOT", "."), model=os.environ.get("PM_SOLVE_MODEL") or None)
runner = Runner.for_root(solver.root)
esc = html.escape


def usd(x: float) -> str:
    return f"${x:,.4f}" if abs(x) < 1 else f"${x:,.2f}"


hs.page_asset("""<style>
main.container, .container { max-width: 1500px; }
body { padding: 1rem 2rem; }
.ps-head { display:flex; justify-content:space-between; align-items:baseline; gap:1rem; }
.ps-row { display:grid; grid-template-columns: 1fr 2.4fr 1fr; gap:.75rem; margin: 1rem 0; align-items:start; }
.ps-col { border:1px solid var(--pico-muted-border-color); border-radius:10px; padding:.75rem 1rem;
          background: var(--pico-card-background-color); }
.ps-col h4 { margin:0 0 .25rem; font-size:.95rem; }
.ps-tag { font-size:.68rem; text-transform:uppercase; letter-spacing:.06em; color:var(--pico-muted-color); }
.ps-col p, .ps-col li { font-size:.88rem; } .ps-col ol, .ps-col ul { padding-left:1.1rem; margin:.4rem 0 0; }
.ps-col small, .ps-card small { color:var(--pico-muted-color); }
.ps-big { font-size:1rem; font-weight:600; margin:.4rem 0; }
.ps-tree { --indent-size: 18px; --indent-guide-width: 1px; --indent-guide-color: var(--pico-muted-border-color);
           margin-top:.4rem; }
.ps-tree wa-tree-item::part(label) { flex:1; min-width:0; white-space:normal; }
.ps-ti-label { display:flex; align-items:center; gap:.5rem; width:100%; font-weight:600; font-size:.92rem; }
.ps-ti-name { flex:1; } .ps-sub { font-weight:400; font-size:.75rem; color:var(--pico-muted-color); }
.ps-ti-detail::part(label) { cursor:default; } .ps-ti-detail { font-weight:400; }
.ps-dd-wrap { padding:.2rem 0 .5rem; width:100%; }
.ps-ti-dd-label { font-size:.85rem; font-weight:400; color:var(--pico-muted-color); }
.ps-ti-dd-label b { font-size:.66rem; text-transform:uppercase; letter-spacing:.05em; margin-right:.35rem; }
.ps-ws-head { display:flex; justify-content:space-between; gap:.5rem; font-weight:600; font-size:.92rem; }
.ps-dd { display:grid; grid-template-columns: repeat(4, 1fr); gap:.4rem; margin-top:.4rem; }
.ps-dd > div { font-size:.8rem; border-left:3px solid var(--pico-muted-border-color); padding-left:.4rem; }
.ps-dd b { display:block; font-size:.66rem; text-transform:uppercase; letter-spacing:.05em; color:var(--pico-muted-color); }
.ps-pill { font-size:.7rem; padding:.05rem .45rem; border-radius:999px; background:var(--pico-muted-border-color);
           font-weight:400; white-space:nowrap; align-self:flex-start; line-height:1.5; }
.ps-pill.over { background:#eb6f92; color:#fff } .ps-pill.ok { background:#9ccfd8; color:#000 }
.ps-qs { border:2px solid var(--pico-primary); border-radius:10px; padding:1rem; }
.ps-tiles { display:grid; grid-template-columns: repeat(4, 1fr); gap:.75rem; margin:1rem 0; }
.ps-tile { border:1px solid var(--pico-muted-border-color); border-radius:10px; padding:.75rem 1rem; }
.ps-tile b { display:block; font-size:1.4rem; } .ps-tile span { font-size:.75rem; color:var(--pico-muted-color); }
.ps-cards { display:grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap:.75rem; }
.ps-card { border:1px solid var(--pico-muted-border-color); border-radius:10px; padding:.75rem 1rem; cursor:zoom-in;
           user-select:none; } .ps-card:hover { border-color: var(--pico-primary); }
.ps-card.leaf { cursor:default; } .ps-card.leaf:hover { border-color: var(--pico-muted-border-color); }
.ps-card.self { border-style:dashed; }
.ps-bar { height:8px; border-radius:4px; background:var(--pico-muted-border-color); overflow:hidden; margin:.4rem 0; }
.ps-bar i { display:block; height:100%; background:var(--pico-primary); } .ps-bar i.over { background:#eb6f92; }
.ps-crumbs { font-size:.9rem; margin:.5rem 0; } .ps-crumbs a { cursor:pointer; }
.ps-empty { color:var(--pico-muted-color); font-style:italic; }
</style>""")


def items(rows: list[str]) -> str:
    return "<ol>" + "".join(f"<li>{r}</li>" for r in rows) + "</ol>" if rows else '<p class="ps-empty">none</p>'


def over(spent: float, budget: float) -> bool:
    return spent > budget * 1.0001


# -- COO view -----------------------------------------------------------------------------------


def spend_pill(w: dict) -> str:
    spent = w.get("total_spent", 0.0)
    return (f'<span class="ps-pill {"over" if over(spent, w["budget"]) else "ok"}">'
            f'{usd(spent)} / {usd(w["budget"])}</span>')


def diamond_html(w: dict) -> str:
    """A finished workstream's double diamond: discover, define, develop, deliver."""
    angles = ", ".join(esc(d.get("angle", "")) for d in w.get("discover") or [] if isinstance(d, dict))
    options = ", ".join(f'{esc(d.get("option", ""))} ({esc(d.get("payoff", ""))})'
                        for d in w.get("develop") or [] if isinstance(d, dict))
    deliver, define = w.get("deliver") or {}, w.get("define") or {}
    return (f'<div class="ps-dd-wrap"><small>{esc(w["brief"])}</small><div class="ps-dd">'
            f'<div><b>Discover</b>{angles}</div>'
            f'<div><b>Define</b>{esc(define.get("problem", ""))}</div>'
            f'<div><b>Develop</b>{options}</div>'
            f'<div><b>Deliver</b>{esc(deliver.get("answer", ""))}<br>→ {esc(deliver.get("next_action", ""))}</div>'
            "</div></div>")


def ws_tree_item(w: dict) -> None:
    """One manager as a <wa-tree-item>: its double diamond (folded), then its sub-workstreams.

    Top-level managers start expanded; what the user folds stays folded across
    reruns (hstream leaves browser-owned attributes alone).
    """
    subs = w.get("children") or []
    note = f' <span class="ps-sub">{len(subs)} sub-workstream{"s" if len(subs) != 1 else ""}</span>' if subs else ""
    with wa.tree_item(expanded=w["depth"] == 1):
        hs.asis(f'<span class="ps-ti-label"><span class="ps-ti-name">{esc(w["path"])} · {esc(w["title"])}</span>'
                f'{note}{spend_pill(w)}</span>')
        if w["status"] == "done":
            problem = (w.get("define") or {}).get("problem", "")
            with wa.tree_item(klass="ps-ti-dd"):
                hs.asis(f'<span class="ps-ti-dd-label"><b>Double diamond</b> {esc(problem)}</span>')
                with wa.tree_item(klass="ps-ti-detail"):
                    hs.asis(diamond_html(w))
        else:
            with wa.tree_item(klass="ps-ti-detail"):
                hs.asis(f'<small>{esc(w["status"])}: {esc(w.get("error") or w.get("brief", ""))}</small>')
        for k in subs:
            ws_tree_item(k)
        if w.get("unfunded"):
            with wa.tree_item(disabled=True, klass="ps-ti-detail"):
                hs.asis(f'<small>Asked for but not funded: {esc(", ".join(w["unfunded"]))}</small>')


def coo_view(c: dict) -> None:
    coo, summary = c["coo"], c["summary"]
    alloc = [f'{esc(a["title"])} <small>{usd(a["budget"])}</small>' for a in coo.get("allocated", [])]
    with hs.html("div", klass="ps-row"):
        hs.asis(f'<div class="ps-col"><div class="ps-tag">COO · refine & allocate</div><h4>Refined ask</h4>'
                f'<div class="ps-big">{esc(coo.get("ask", ""))}</div>'
                f'<small>Done when: {esc(coo.get("done_when", ""))}</small>'
                f'<p><b>Budget {usd(c["budget"])}</b>, allocated to:</p>{items(alloc)}</div>')
        with hs.html("div", klass="ps-col"):
            hs.asis('<div class="ps-tag">managers · a double diamond each</div><h4>Workstreams</h4>')
            with wa.tree(selection="leaf", klass="ps-tree"):
                for w in c["workstreams"]:
                    ws_tree_item(w)
        hs.asis(f'<div class="ps-col"><div class="ps-tag">COO · converge</div><h4>Answer / action</h4>'
                f'<p>{esc(summary.get("answer", ""))}</p>{items([esc(a) for a in summary.get("actions", [])])}</div>')


# -- CFO view -----------------------------------------------------------------------------------


def card_html(w: dict, title: str | None = None, spent: float | None = None, note: str = "") -> str:
    spent = w.get("total_spent", 0.0) if spent is None else spent
    budget = w["budget"]
    pct = min(spent / budget * 100, 100) if budget else 100
    return (f'<div class="ps-ws-head"><span>{esc(title or w["path"] + " · " + w["title"])}</span>'
            f'<span class="ps-pill">{esc(w["status"])}</span></div>'
            f'<div class="ps-bar"><i class="{"over" if over(spent, budget) else ""}" style="width:{pct:.0f}%"></i></div>'
            f'<b>{usd(spent)}</b> <small>of {usd(budget)} allocated</small><br><small>{note}</small>')


@component
def spend_drill(self, workstreams: list[dict], key=None, **kwargs):
    """Spend cards for one level of the workstream tree; double-click a card to open it."""
    focus = find(workstreams, kwargs.get("value") or "") if kwargs.get("value") not in (None, "", "top") else None
    crumbs = [("top", "All workstreams")]
    if focus:
        parts = focus["path"].split(".")
        for i in range(1, len(parts) + 1):
            w = find(workstreams, ".".join(parts[:i]))
            crumbs.append((w["path"], f'{w["path"]} {w["title"]}'))
    with self.tag("div", ("class", "ps-crumbs")):
        for i, (path, label) in enumerate(crumbs):
            if i:
                self.text(" › ")
            if i < len(crumbs) - 1:
                with self.tag("a", ("hx-post", _post_url(key, path))):
                    self.text(label)
            else:
                with self.tag("b"):
                    self.text(label)
    cards: list[tuple[str | None, str, str]] = []  # (path to open or None, html, css class)
    if focus:
        cards.append((None, card_html(focus, f'{focus["title"]}: own double diamond', focus.get("spent", 0.0),
                                      f'the manager\'s {len(focus.get("discover") or [])} angles and '
                                      f'{len(focus.get("develop") or [])} options'), "leaf self"))
    for w in (focus["children"] if focus else workstreams):
        subs = w.get("children") or []
        note = (f'own {usd(w.get("spent", 0.0))} + {len(subs)} sub-workstream{"s" if len(subs) != 1 else ""} '
                f'{usd(w.get("total_spent", 0.0) - w.get("spent", 0.0))}') if subs else "no sub-workstreams"
        if w.get("unfunded"):
            note += f' · {len(w["unfunded"])} asked for, not funded'
        cards.append((w["path"] if subs else None, card_html(w, note=note), "" if subs else "leaf"))
    with self.tag("div", ("class", "ps-cards")):
        for path, body, css in cards:
            attrs = [("class", f"ps-card {css}".strip())]
            if path:
                attrs += [("hx-post", _post_url(key, path)), ("hx-trigger", "dblclick"),
                          ("title", "Double-click for the breakdown")]
            with self.tag("div", *attrs):
                self.asis(body)
    return lambda value: "" if value in (None, "", "top") else value


def cfo_view(c: dict, index: int, cycles: list[dict]) -> None:
    spend = c["spend"]
    left = c["budget"] - spend["total"]
    hs.markdown('<div class="ps-tiles">'
                f'<div class="ps-tile"><span>CEO budget</span><b>{usd(c["budget"])}</b></div>'
                f'<div class="ps-tile"><span>Spent</span><b>{usd(spend["total"])}</b></div>'
                f'<div class="ps-tile"><span>{"Left" if left >= 0 else "Over budget"}</span><b>{usd(abs(left))}</b></div>'
                f'<div class="ps-tile"><span>COO (refine, allocate, report)</span><b>{usd(spend["coo"])}</b></div>'
                "</div>")
    if spend.get("unpriced_calls"):
        hs.markdown(f'<article><b>{spend["unpriced_calls"]} LLM calls had no known price</b> and count as $0: '
                    "LiteLLM's price table does not list this model and the provider reported no cost.</article>")
    hs.spend_drill(c["workstreams"], key=f"cfo_{index}")
    hs.markdown("<small>Double-click a workstream with sub-workstreams to see its breakdown.</small>")
    rows = "".join(f"<tr><td>Cycle {i + 1}</td><td>{usd(k['budget'])}</td><td>{usd(k['spend']['total'])}</td>"
                   f"<td>{usd(k['spend']['coo'])}</td><td>{len(list(walk(k['workstreams'])))}</td></tr>"
                   for i, k in enumerate(cycles))
    hs.markdown("<h4>Spend by cycle</h4><table><thead><tr><th>Cycle</th><th>Budget</th><th>Spent</th>"
                f"<th>COO</th><th>Workstreams run</th></tr></thead><tbody>{rows}</tbody></table>")


# -- page ---------------------------------------------------------------------------------------

state = solver.load()
cycles = state["cycles"]
total = sum(c["spend"]["total"] for c in cycles)
hs.markdown(f'<div class="ps-head"><h2>pm-solve</h2><small>{esc(solver.model or "")} · {esc(str(solver.root))} · '
            f'{len(cycles)} cycle{"s" if len(cycles) != 1 else ""} · {usd(total)} spent</small></div>')

with hs.grid():
    problem = hs.text_input("CEO: problem", default_value=state["problem"],
                            placeholder="Describe the problem to solve…", key="problem")
    budget = hs.number_input("CEO: budget per cycle (USD)", default_value=state["budget"], key="budget")
if problem.strip() != state["problem"]:
    solver.set_problem(problem)
try:
    if budget and float(budget) > 0 and float(budget) != state["budget"]:
        solver.set_budget(float(budget))
except (TypeError, ValueError):
    pass

status = hs.placeholder()

view_cycle = None
if not cycles:
    hs.markdown('<p class="ps-empty">No cycles yet. Write the problem, set a budget, then run the first cycle.</p>')
else:
    labels = [f"Cycle {i + 1}" for i in range(len(cycles))]
    with hs.grid():
        pick = hs.select_box(labels, default_value=labels[-1], title="Cycle", key=f"cycle_{len(cycles)}")
        view = hs.select_box(["COO view", "CFO view"], default_value="COO view", title="View", key="view")
    view_cycle = labels.index(pick)
    if view == "CFO view":
        cfo_view(cycles[view_cycle], view_cycle, cycles)
    else:
        coo_view(cycles[view_cycle])

answers: list[str] = []
if view_cycle is not None:
    c = cycles[view_cycle]
    given = {a["question"]: a["answer"] for a in c.get("answers", [])}
    with hs.html("section", klass="ps-qs"):
        hs.markdown(f"#### 3 questions for the CEO (cycle {view_cycle + 1})")
        for i, q in enumerate(c.get("questions", [])):
            answers.append(hs.text_input(q, default_value=given.get(q, ""), key=f"a_{view_cycle}_{i}"))
        if view_cycle != len(cycles) - 1:
            hs.markdown("<small>Answers to an earlier cycle count from the next cycle you run.</small>")


def show_progress() -> None:
    """While a cycle runs: who is doing what, and reload in 3 s to look again."""
    busy = "".join(f"<li><b>{esc(who)}</b>: {esc(what)}</li>" for who, what in list(runner.active.items()))
    done = sum(1 for _, what in list(runner.log) if what.startswith("done"))
    status.markdown(f"<article>Running cycle {len(cycles) + 1} · {done} finished"
                    f"<ul>{busy or '<li>starting…</li>'}</ul></article>"
                    "<script>setTimeout(() => location.reload(), 3000)</script>")


if runner.running:
    show_progress()
else:
    if runner.error:
        status.markdown(f"<article><b>Last cycle failed:</b> {esc(runner.error)}</article>")
    label = "Save answers & run next cycle" if cycles else "Run first cycle"
    if hs.button(label, full_width=True, key="run"):
        if view_cycle is not None:
            solver.answer(view_cycle, answers)
        if not solver.problem:
            status.markdown("<article>Write the problem first.</article>")
        elif runner.start(solver):
            show_progress()
    elif view_cycle is not None and any(answers):
        solver.answer(view_cycle, answers)
