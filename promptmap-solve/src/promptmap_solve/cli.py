"""
``pm-solve`` — work a problem in cycles: the CEO (you) sets a budget, the COO allocates it
to workstream managers who each run a double diamond, the CFO reports the spend.

::

    pm-solve "customers churn after a month" -m openai/gpt-5-mini -b 0.10   # problem + budget, one cycle
    pm-solve                                                                 # the next cycle
    pm-solve --ui                                                   # the hstream dashboard
    pm-solve --builds                         # managers may ask for coding agents (runs code locally)
    pm-solve --browse                         # ... and for browser agents (browser-use, live websites)

The project is the current directory (``--root``): prompts in ``map/``,
cycles in ``solve.json``, runs in ``.promptmap/`` (``promptmap docs`` shows them).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import click


def resolve_model(root: Path, map_dir: str, model: str | None) -> str | None:
    """--model, else the project's settings.yml, else ``PM_SOLVE_MODEL``."""
    if model:
        return model
    from promptmap.llm import litellm_model
    from promptmap.settings import load_settings, resolve_model as from_settings

    try:
        target = from_settings(load_settings(str(root / map_dir)))
    except Exception:  # noqa: BLE001 — a broken settings.yml just means "not from there"
        target = None
    return litellm_model(*target) if target else os.getenv("PM_SOLVE_MODEL") or None


def ensure_settings(root: Path, map_dir: str, model: str) -> None:
    """Write settings.yml for *model* when the project has no LLM backend yet."""
    from promptmap.llm import has_llm_backend

    if not has_llm_backend(str(root / map_dir)) and "/" in model:
        provider, _, name = model.partition("/")
        (root / "settings.yml").write_text(f"provider: {provider}\nmodel: {name}\n", encoding="utf-8")
        click.echo(f"wrote settings.yml ({provider}/{name})")


def serve(root: Path, model: str, port: int, open_browser: bool) -> None:
    """Serve app.py with hstream's Django server on 127.0.0.1:*port*."""
    from django.core.management.utils import get_random_secret_key
    from hstream.run import DJANGO_DIR

    env = {**os.environ, "HS_FILE_TO_RUN": str(Path(__file__).with_name("app.py")),
           "HS_SECRET_KEY": os.environ.get("HS_SECRET_KEY") or get_random_secret_key(),
           "PM_SOLVE_ROOT": str(root), "PM_SOLVE_MODEL": model}
    url = f"http://127.0.0.1:{port}/"
    click.echo(f"pm-solve dashboard: {url}  (Ctrl-C to stop)")
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        subprocess.run([sys.executable, str(DJANGO_DIR / "manage.py"), "runserver", "--noreload",
                        f"127.0.0.1:{port}"], env=env, cwd=root)
    except KeyboardInterrupt:
        pass


def parse_reply(reply: str, options: list[str]) -> tuple[list[str], str]:
    """A CLI reply as (options ticked, own words): leading numbers like ``1,3`` tick options."""
    import re

    m = re.match(r"^\s*(\d+(?:\s*[,\s]\s*\d+)*)\b\s*[:;,-]?\s*(.*)$", reply, re.S) if options else None
    if not m:
        return [], reply
    nums = [int(n) for n in re.findall(r"\d+", m.group(1))]
    if not all(1 <= n <= len(options) for n in nums):
        return [], reply
    return [options[n - 1] for n in dict.fromkeys(nums)], m.group(2).strip()


@click.command()
@click.argument("problem", required=False)
@click.option("--model", "-m", default=None, metavar="PROVIDER/MODEL",
              help="LiteLLM model, written to settings.yml when the project has none.")
@click.option("--budget", "-b", default=None, type=float, metavar="USD",
              help="The CEO's budget per cycle in USD (kept for later cycles; default 0.10).")
@click.option("--root", default=".", type=click.Path(file_okay=False), help="Project folder.")
@click.option("--map-dir", default="map", show_default=True)
@click.option("--ui", is_flag=True, help="Open the dashboard instead of running a cycle here.")
@click.option("--port", default=8000, show_default=True, type=int)
@click.option("--no-browser", is_flag=True, help="With --ui: do not open a browser.")
@click.option("--builds/--no-builds", default=None,
              help="Let managers ask for build workstreams: coding agents that write and RUN code on "
                   "this machine (in builds/). Kept for later cycles; off by default.")
@click.option("--browse/--no-browse", default=None,
              help="Let managers ask for browse workstreams: browser-use agents that look things up on "
                   "live websites (pip install 'promptmap-solve[browse]'). Kept for later cycles; off by default.")
@click.option("--web-search", "web_search", default=None, type=click.Choice(["off", "exa", "native"]),
              help="Let the discover step search the web through OpenRouter's web_search tool: exa (about "
                   "$0.13 a call with gemini-4-hydrogen) or native (about $0.55). Kept for later cycles; off by default.")
def main(problem, model, budget, root, map_dir, ui, port, no_browser, builds, browse, web_search):
    """Set PROBLEM (if given) and run one cycle; with --ui, open the dashboard."""
    from dotenv import load_dotenv

    from promptmap_solve.session import RoundError, Solver, walk

    root_path = Path(root).resolve()
    root_path.mkdir(parents=True, exist_ok=True)
    load_dotenv(root_path / ".env", override=False)
    model_name = resolve_model(root_path, map_dir, model)
    if not model_name:
        raise click.ClickException("no model. Pass --model openai/gpt-5-mini (any LiteLLM model) "
                                   "or add settings.yml.")
    ensure_settings(root_path, map_dir, model_name)
    solver = Solver(root_path, map_dir, model=model_name)
    for path in solver.ensure_pipeline():
        click.echo(f"wrote {path}")
    if problem:
        solver.set_problem(problem)
    if budget is not None:
        solver.set_budget(budget)
    if builds is not None:
        solver.set_builds(builds)
    if browse is not None:
        solver.set_browse(browse)
    if web_search is not None:
        solver.set_web_search(web_search)
    if ui:
        serve(root_path, model_name, port, not no_browser)
        return
    if not solver.problem:
        raise click.ClickException('no problem yet: pm-solve "describe the problem"')
    cycles = solver.cycles
    if cycles and not cycles[-1].get("answers") and cycles[-1].get("questions") and sys.stdin.isatty():
        last = cycles[-1]
        click.echo(f"Cycle {len(cycles)} asked the CEO (option numbers like 1,3 and/or your own words; Enter to skip):")
        texts, picks = [], []
        for i, q in enumerate(last["questions"]):
            opts = (last.get("question_options") or [[]] * 3)[i] if i < len(last.get("question_options") or []) else []
            click.echo(f"  {q}")
            for j, o in enumerate(opts, start=1):
                click.echo(f"     {j}. {o}")
            reply = click.prompt("  >", default="", show_default=False).strip()
            picked, words = parse_reply(reply, opts)
            picks.append(picked)
            texts.append(words)
        solver.answer(len(cycles) - 1, texts, picks)
    click.echo(f"cycle {len(cycles) + 1} · budget ${solver.budget:.4f} · {model_name}"
               + (" · builds on (coding agents run code here)" if solver.builds else "")
               + (" · browse on (browser agents)" if solver.browse else "")
               + (f" · web search: {solver.web_search} (discover step)" if solver.web_search else ""))
    try:
        c = solver.run_cycle(on_event=lambda who, what: click.echo(f"  {who}: {what}"))
    except RoundError as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(f"\nRefined ask: {c['coo'].get('ask', '')}")
    click.echo("Workstreams (spent / allocated):")
    for w in walk(c["workstreams"]):
        indent = "  " * w["depth"]
        if w.get("kind") in ("build", "browse"):
            b = w.get(w["kind"]) or {}
            click.echo(f"{indent}{w['path']} {w['title']} [{w['kind']}]: ${w['total_spent']:.4f} / ${w['budget']:.4f} "
                       f"[{w['status']}] {b.get('folder', w.get('error', ''))}")
            for line in (b.get("output") or "").strip().splitlines()[:8]:
                click.echo(f"{indent}  | {line}")
            continue
        click.echo(f"{indent}{w['path']} {w['title']}: ${w['total_spent']:.4f} / ${w['budget']:.4f} "
                   f"[{w['status']}] {(w.get('deliver') or {}).get('next_action', '')}")
    click.echo(f"Answer: {c['summary'].get('answer', '')}")
    s = c["spend"]
    click.echo(f"CFO: spent ${s['total']:.4f} of ${c['budget']:.4f} (COO ${s['coo']:.4f}, "
               f"workstreams ${s['workstreams']:.4f})"
               + (f", {s['web_searches']} web-search calls" if s.get("web_searches") else ""))
    click.echo("\n3 next tasks / requests for the CEO (answered when you next run pm-solve, or in --ui):")
    for i, q in enumerate(c["questions"]):
        kind = (c.get("question_types") or ["question"] * 3)[i] if i < len(c.get("question_types") or []) else "question"
        click.echo(f"  {'!' if kind == 'task' else '?'} {q}")
        opts = c.get("question_options") or []
        for j, o in enumerate(opts[i] if i < len(opts) else [], start=1):
            click.echo(f"      {j}. {o}")


if __name__ == "__main__":
    main()
