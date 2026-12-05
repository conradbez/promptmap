"""
``pm-solve`` — work a problem in rounds: diverge, converge, ask the human.

::

    pm-solve "customers churn after a month" -m openai/gpt-5-mini   # set the problem, run a round
    pm-solve                                                        # run the next round
    pm-solve --ui                                                   # the hstream dashboard

The project is the current directory (``--root``): prompts in ``map/``,
rounds in ``solve.json``, runs in ``.promptmap/`` (``promptmap docs`` shows them).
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


@click.command()
@click.argument("problem", required=False)
@click.option("--model", "-m", default=None, metavar="PROVIDER/MODEL",
              help="LiteLLM model, written to settings.yml when the project has none.")
@click.option("--root", default=".", type=click.Path(file_okay=False), help="Project folder.")
@click.option("--map-dir", default="map", show_default=True)
@click.option("--ui", is_flag=True, help="Open the dashboard instead of running a round here.")
@click.option("--port", default=8000, show_default=True, type=int)
@click.option("--no-browser", is_flag=True, help="With --ui: do not open a browser.")
def main(problem, model, root, map_dir, ui, port, no_browser):
    """Set PROBLEM (if given) and run one round; with --ui, open the dashboard."""
    from dotenv import load_dotenv

    from promptmap_solve.session import RoundError, Solver

    root_path = Path(root).resolve()
    root_path.mkdir(parents=True, exist_ok=True)
    load_dotenv(root_path / ".env", override=False)
    model_name = resolve_model(root_path, map_dir, model)
    if not model_name:
        raise click.ClickException("no model. Pass --model openai/gpt-5-mini (any LiteLLM model) "
                                   "or add settings.yml.")
    ensure_settings(root_path, map_dir, model_name)
    solver = Solver(root_path, map_dir)
    for path in solver.ensure_pipeline():
        click.echo(f"wrote {path}")
    if problem:
        solver.set_problem(problem)
    if ui:
        serve(root_path, model_name, port, not no_browser)
        return
    if not solver.problem:
        raise click.ClickException('no problem yet: pm-solve "describe the problem"')
    for i, r in enumerate(solver.rounds):
        if not r.get("answers") and r.get("questions") and i == len(solver.rounds) - 1 and sys.stdin.isatty():
            click.echo(f"Round {i + 1} asked (Enter to skip):")
            solver.answer(i, [click.prompt(f"  {q}", default="", show_default=False) for q in r["questions"]])
    click.echo(f"round {len(solver.rounds) + 1} · {model_name}")
    try:
        r = solver.run_round(on_stage=lambda ev, name: ev == "start" and click.echo(f"  {name}…"))
    except RoundError as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(f"\nImpact: {r['impact'].get('statement', '')}")
    for w in r.get("work") or []:
        click.echo(f"  - {w.get('title')}: {w.get('next_action')}")
    click.echo(f"Answer: {r['action'].get('answer', '')}")
    click.echo("\n3 questions for you (answered when you next run pm-solve, or in --ui):")
    for q in r["questions"]:
        click.echo(f"  ? {q}")


if __name__ == "__main__":
    main()
