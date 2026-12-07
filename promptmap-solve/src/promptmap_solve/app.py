"""
The pm-solve dashboard: an hstream script (``pm-solve --ui`` serves it).

You are the CEO: set the problem and the budget per cycle, run a cycle, answer
the COO's 3 next tasks / requests (tick any of its options, or write your own).  Two views of the selected cycle:

- **COO**: the refined ask and allocation, the workstreams as dot-dash bullets (hs.outline; each manager's double diamond folded
  (discover, define, develop, deliver) with its sub-workstreams, and the answer.
- **CFO**: budget against spend, per workstream; double-click a workstream to
  see the breakdown of its own run and its sub-workstreams.

A ``build`` workstream (a coding agent; off unless the "builds" box is ticked)
shows the agent's answer, the files it made, its diff and its folder under
``builds/``.

Reads and writes the project in ``$PM_SOLVE_ROOT`` through :class:`Solver`, so
``solve.json`` and ``map/`` stay the source of truth.  Each interaction reruns
this script; a cycle runs in a background thread (:class:`Runner`) and the page
re-renders in place (htmx poll, no full reload) every 3 s until it is done.
"""

from __future__ import annotations

import html
import os

from hstream import component, hs, wa
from hstream.components.components import _post_url
from hstream.context import triggered_by

from promptmap_solve.session import AGENT_KINDS, Runner, Solver, find, walk

solver = Solver(os.environ.get("PM_SOLVE_ROOT", "."), model=os.environ.get("PM_SOLVE_MODEL") or None)
runner = Runner.for_root(solver.root)
esc = html.escape


def usd(x: float) -> str:
    return f"${x:,.4f}" if abs(x) < 1 else f"${x:,.2f}"


hs.page_asset("""<style>
main.container, .container { max-width: 1500px; }
body { padding: 1rem 2rem; }
.ps-head { display:flex; justify-content:space-between; align-items:center; gap:1rem; }\n.ps-head > div:first-child { display:flex; align-items:baseline; gap:1rem; flex:1; flex-wrap:wrap; }\n.ps-problem { margin-bottom:1rem; }\n.ps-clear { width:auto; margin:0; padding:.3rem .9rem; font-size:.85rem; }
.ps-row { display:grid; grid-template-columns: 1fr 2.4fr 1fr; gap:.75rem; margin: 1rem 0; align-items:start; }
.ps-col { border:1px solid var(--pico-muted-border-color); border-radius:10px; padding:.75rem 1rem;
          background: var(--pico-card-background-color); }
.ps-col h4 { margin:0 0 .25rem; font-size:.95rem; }
.ps-tag { font-size:.68rem; text-transform:uppercase; letter-spacing:.06em; color:var(--pico-muted-color); }
.ps-col p, .ps-col li { font-size:.88rem; } .ps-col ol, .ps-col ul { padding-left:1.1rem; margin:.4rem 0 0; }
.ps-col small, .ps-card small { color:var(--pico-muted-color); }
.ps-big { font-size:1rem; font-weight:600; margin:.4rem 0; }
hs-outline { display:block; margin-top:.4rem; font-size:.9rem; }
.ps-ws-head { display:flex; justify-content:space-between; gap:.5rem; font-weight:600; font-size:.92rem; }
.ps-pill { font-size:.7rem; padding:.05rem .45rem; border-radius:999px; background:var(--pico-muted-border-color);
           font-weight:400; white-space:nowrap; align-self:flex-start; line-height:1.5; }
.ps-pill.over { background:#eb6f92; color:#fff } .ps-pill.ok { background:#9ccfd8; color:#000 }
.ps-qs { border:2px solid var(--pico-primary); border-radius:10px; padding:1rem; }
.ps-ask { margin:.9rem 0 .3rem; } .ps-ask .ps-pill { margin-right:.3rem; }
.ps-opts { display:flex; flex-wrap:wrap; gap:.2rem 1.4rem; margin:.2rem 0 .4rem; }
.ps-opts label { font-size:.9rem; margin:0; }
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


def spend_text(w: dict) -> str:
    spent = w.get("total_spent", 0.0)
    flag = " · over budget" if over(spent, w["budget"]) else ""
    return f'{usd(spent)} of {usd(w["budget"])}{flag}'


def build_children(w: dict) -> list[dict]:
    """An agent workstream's bullets: its answer, its files, its diff (folded, builds only), its folder."""
    b, p = w.get(w.get("kind", "build")) or {}, w["path"]
    sizes = b.get("changes") or {}
    files = "\n".join(f"- `{name}` ({size:,} bytes)" for name, size in sizes.items()) or "_no files_"
    if b.get("deleted"):
        files += "\n" + "\n".join(f"- ~~`{name}`~~ deleted" for name in b["deleted"])
    diff = b.get("diff") or ""
    answer = b.get("output") or "_no answer: it ran out of budget or steps before submitting_"
    nodes = [{"id": f"bo{p}", "title": "Agent's answer", "text": answer},
             {"id": f"bf{p}", "title": f"{'Files' if w.get('kind') == 'build' else 'Downloads'} ({len(sizes)})",
              "text": files}]
    if w.get("kind") == "build":
        nodes.append({"id": f"bd{p}", "title": "Diff", "collapsed": True,
                      "children": [{"id": f"bd{p}x", "title": "unified diff",
                                    "text": f"```diff\n{diff}\n```" if diff else "_none_"}]})
    nodes.append({"id": f"bp{p}", "title": f"Folder: {b.get('folder', '')}  ({b.get('n_calls', 0)} agent calls)"})
    return nodes


def ws_node(w: dict) -> dict:
    """One manager as an outline bullet: its double diamond (collapsed), then its sub-workstreams.

    Top-level managers start open, sub-workstreams start folded; folding a
    bullet in the page is kept for that cycle.
    """
    subs = w.get("children") or []
    count = f" · {len(subs)} sub-workstream{'s' if len(subs) != 1 else ''}" if subs else ""
    kind = f" · {w['kind']}" if w.get("kind") in AGENT_KINDS else ""
    node = {"id": f"ws{w['path']}", "title": f'{w["path"]} · {w["title"]}  ({spend_text(w)}{kind}{count})',
            "collapsed": w["depth"] > 1, "children": []}
    if w["status"] == "done" and w.get("kind") in AGENT_KINDS:
        node["children"] += [{"id": f"br{w['path']}", "title": "Brief", "text": w.get("brief", "")},
                             *build_children(w)]
    elif w["status"] == "done":
        define, deliver = w.get("define") or {}, w.get("deliver") or {}
        def tag(text: str) -> str:
            return f" ({text})" if text and text.strip() not in ("", "payoff") else ""

        def sources(d: dict) -> str:
            urls = [u for u in d.get("sources") or [] if isinstance(u, str) and u.startswith("http")]
            return (" — " + ", ".join(f"[{i}]({u})" for i, u in enumerate(urls, start=1))) if urls else ""

        discover = "\n".join(f'- **{d.get("angle", "")}**{tag(d.get("confidence", ""))}: {d.get("finding", "")}'
                              f'{sources(d)}' for d in w.get("discover") or [] if isinstance(d, dict))
        develop = "\n".join(f'- **{d.get("option", "")}**{tag(d.get("payoff", "") and d["payoff"] + " payoff")}: '
                             f'{d.get("plan", "")}' for d in w.get("develop") or [] if isinstance(d, dict))
        node["children"].append({
            "id": f"dd{w['path']}", "title": "Double diamond", "collapsed": True,
            "children": [
                {"id": f"dd{w['path']}0", "title": "Brief", "text": w.get("brief", "")},
                {"id": f"dd{w['path']}a", "title": "Discover", "text": discover},
                {"id": f"dd{w['path']}b", "title": "Define", "text": define.get("problem", "")
                 + (f'\n\n_{define.get("because", "")}_' if define.get("because") else "")},
                {"id": f"dd{w['path']}c", "title": "Develop", "text": develop},
                {"id": f"dd{w['path']}d", "title": "Deliver", "text": f'{deliver.get("answer", "")}\n\n'
                 f'**Next:** {deliver.get("next_action", "")}'},
            ]})
    else:
        node["children"].append({"id": f"st{w['path']}", "title": f'{w["status"]}: {w.get("error", "")}'.rstrip(": ")})
    node["children"] += [ws_node(k) for k in subs]
    if w.get("unfunded"):
        node["children"].append({"id": f"uf{w['path']}", "title": "Asked for but not funded: "
                                 + ", ".join(w["unfunded"])})
    return node


def coo_view(c: dict, index: int) -> None:
    coo, summary = c["coo"], c["summary"]
    alloc = [f'{esc(a["title"])} <small>{usd(a["budget"])}</small>' for a in coo.get("allocated", [])]
    with hs.html("div", klass="ps-row"):
        hs.asis(f'<div class="ps-col"><div class="ps-tag">COO · refine & allocate</div><h4>Refined ask</h4>'
                f'<div class="ps-big">{esc(coo.get("ask", ""))}</div>'
                f'<small>Done when: {esc(coo.get("done_when", ""))}</small>'
                f'<p><b>Budget {usd(c["budget"])}</b>, allocated to:</p>{items(alloc)}'
                + (f'<small>Asked for but not funded: {esc(", ".join(coo["unfunded"]))}</small>'
                   if coo.get("unfunded") else "") + '</div>')
        with hs.html("div", klass="ps-col"):
            hs.asis('<div class="ps-tag">managers · a double diamond each</div><h4>Workstreams</h4>')
            # Read-only dot-dash bullets; the key is per cycle, so a fold the user makes
            # (posted back as the tree) only ever stands in for that same cycle's tree.
            hs.outline([ws_node(w) for w in c["workstreams"]], readonly=True, key=f"ws_outline_{index}")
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


PROBLEM_FOLD_JS = """<script>
(function () {
  if (window.psProblemFold) return;
  window.psProblemFold = true;
  function apply() {
    document.querySelectorAll('wa-details.ps-problem').forEach(function (d) {
      var saved = localStorage.getItem(d.dataset.foldKey);
      var open = saved === null ? d.dataset.defaultOpen === '1' : saved === '1';
      if (d.open !== open) d.open = open;
    });
  }
  function remember(evt) {
    var d = evt.target;
    if (!d.matches || !d.matches('wa-details.ps-problem')) return;
    localStorage.setItem(d.dataset.foldKey, evt.type === 'wa-show' ? '1' : '0');
  }
  document.addEventListener('wa-show', remember);
  document.addEventListener('wa-hide', remember);
  document.addEventListener('DOMContentLoaded', apply);
  ['htmx:after:swap', 'htmx:afterSwap', 'htmx:after:settle'].forEach(function (e) {
    document.addEventListener(e, apply);
  });
  apply();
})();
</script>"""


@component
def clear_button(self, busy: bool = False, key=None, **kwargs):
    """Top-right "Clear": True only in the run its click started (like hs.button)."""
    attrs = [("type", "button"), ("class", "outline secondary ps-clear"), ("hx-post", _post_url(key, 1)),
             ("hx-confirm", "Clear the problem, every cycle and your answers? "
                            "A copy is kept as solve.<time>.json; the budget stays.")]
    if busy:
        attrs += [("disabled", "disabled"), ("title", "A cycle is running")]
    with self.tag("button", *attrs):
        self.text("Clear")
    return lambda _: triggered_by() == key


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
        if w.get("kind") in AGENT_KINDS:
            note = f'{AGENT_KINDS[w["kind"]]}: {(w.get(w["kind"]) or {}).get("n_calls", 0)} calls'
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
    if spend.get("web_searches"):
        hs.markdown(f'<small>{spend["web_searches"]} discover call(s) searched the web (counted in the spend).</small>')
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
gen = state.get("generation", 0)
with hs.html("div", klass="ps-head"):
    hs.markdown(f'<h2>pm-solve</h2><small>{esc(solver.model or "")} · {esc(str(solver.root))} · '
                f'{len(cycles)} cycle{"s" if len(cycles) != 1 else ""} · {usd(total)} spent</small>')
    if hs.clear_button(busy=runner.running, key="clear") and not runner.running:
        solver.clear()
        hs.markdown("<script>location.reload()</script>")
        state = solver.load()
        cycles, gen = state["cycles"], state["generation"]

first_line = (state["problem"].splitlines() or [""])[0]
summary = "CEO: problem" + (f" · {first_line[:90]}{'…' if len(first_line) > 90 else ''}" if first_line else "")
# Open/closed is the CEO's choice, kept in localStorage per project: the page reloads in full
# while a cycle runs, so a server-side default would re-open it every 3 s.
hs.page_asset(PROBLEM_FOLD_JS)
with wa.details(summary=summary, klass="ps-problem", data_fold_key=f"pm-solve:problem-open:{solver.root}",
                data_default_open="1" if not state["problem"] else "0"):
    problem = wa.textarea(None, default_value=state["problem"], rows=5, resize="auto",
                          placeholder="Describe the problem to solve: context, what you have tried, what done looks like…",
                          key=f"problem_{gen}")
with hs.grid():
    budget = hs.number_input("CEO: budget per cycle (USD)", default_value=state["budget"], key="budget")
    builds = hs.checkbox("Builds: managers may ask for coding agents (they run code on this machine, in builds/)",
                         default_value=bool(state.get("builds", False)), key="builds")
    browse = hs.checkbox("Browse: managers may ask for browser agents (browser-use, on live websites)",
                         default_value=bool(state.get("browse", False)), key="browse")
    engines = {"Web search: off": "", "Web search: exa (about $0.13 a call)": "exa",
               "Web search: native (about $0.55 a call)": "native"}
    current = solver.web_search
    web = hs.select_box(list(engines), default_value=next(k for k, v in engines.items() if v == current),
                        title="Discover step searches the web (raise the budget)", key="web_search_engine")
if engines.get(web, current) != current:
    solver.set_web_search(engines[web] or "off")
if bool(builds) != bool(state.get("builds", False)):
    solver.set_builds(bool(builds))
if bool(browse) != bool(state.get("browse", False)):
    solver.set_browse(bool(browse))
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
        pick = hs.select_box(labels, default_value=labels[-1], title="Cycle", key=f"cycle_{gen}_{len(cycles)}")
        view = hs.select_box(["COO view", "CFO view"], default_value="COO view", title="View", key="view")
    view_cycle = labels.index(pick)
    if view == "CFO view":
        cfo_view(cycles[view_cycle], view_cycle, cycles)
    else:
        coo_view(cycles[view_cycle], view_cycle)

answers: list[str] = []
picks: list[list[str]] = []
if view_cycle is not None:
    c = cycles[view_cycle]
    # An answer saved before options existed has no "note": its whole text is the note.
    given = {a["question"]: a for a in c.get("answers", [])}
    options = c.get("question_options") or []
    types = c.get("question_types") or []
    with hs.html("section", klass="ps-qs"):
        hs.markdown(f"#### 3 next tasks / requests for the CEO (cycle {view_cycle + 1})")
        for i, q in enumerate(c.get("questions", [])):
            saved = given.get(q, {})
            tag = "task" if i < len(types) and types[i] == "task" else "question"
            hs.markdown(f'<div class="ps-ask"><span class="ps-pill">{tag}</span> <b>{esc(q)}</b></div>')
            ticked = []
            with hs.html("div", klass="ps-opts"):
                for j, opt in enumerate(options[i] if i < len(options) else []):
                    if hs.checkbox(opt, default_value=opt in saved.get("picked", []), key=f"o_{gen}_{view_cycle}_{i}_{j}"):
                        ticked.append(opt)
            picks.append(ticked)
            answers.append(wa.textarea(None, default_value=saved.get("note", saved.get("answer", "")), rows=2,
                                       resize="auto", placeholder="Your own answer, or a note on what you ticked",
                                       key=f"a_{gen}_{view_cycle}_{i}"))
        if view_cycle != len(cycles) - 1:
            hs.markdown("<small>Answers to an earlier cycle count from the next cycle you run.</small>")


def show_progress() -> None:
    """While a cycle runs: who is doing what, and look again in 3 s.

    The look again is an htmx post every 3 s (like any click): hstream reruns this
    script and morphs #hs-app in place, so the page does not flash the way a full
    reload does, and folds, scroll and half-typed answers stay.  When the cycle is
    done this element is gone and the polling stops.
    """
    busy = "".join(f"<li><b>{esc(who)}</b>: {esc(what)}</li>" for who, what in list(runner.active.items()))
    done = sum(1 for _, what in list(runner.log) if what.startswith("done"))
    status.markdown(f"<article>Running cycle {len(cycles) + 1} · {done} finished"
                    f"<ul>{busy or '<li>starting…</li>'}</ul></article>"
                    f'<div hidden hx-post="{_post_url("ps_tick", "1")}" hx-trigger="every 3s"></div>')


if runner.running:
    show_progress()
else:
    if runner.error:
        status.markdown(f"<article><b>Last cycle failed:</b> {esc(runner.error)}</article>")
    label = "Save answers & run next cycle" if cycles else "Run first cycle"
    if hs.button(label, full_width=True, key="run"):
        if view_cycle is not None:
            solver.answer(view_cycle, answers, picks)
        if not solver.problem:
            status.markdown("<article>Write the problem first.</article>")
        elif runner.start(solver):
            show_progress()
    elif view_cycle is not None and (any(answers) or any(picks)):
        solver.answer(view_cycle, answers, picks)
