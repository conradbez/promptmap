"""
``pm-code`` — turn an instruction into a promptmap pipeline and build it.

::

    pm-code "build a todo CLI"   # writes map/plan.chat.prompt, then builds
    pm-code                      # builds the pipeline as the files now say
    pm-code --ui                 # a local page to edit and build it

Every pm-code node is a file: edit a ``.prompt`` to refine it and run again.
A prompt's output calls pm tools with headings (``### coding_agent: x``,
``### prompt: y``, ``### connect: y -> x``); pm-code applies them and runs
again until no output changes the pipeline (see :mod:`promptmap_code.session`).

The project is the current directory (``--root``): nodes go in ``map/``, runs in
``.promptmap/``, and coding_agent nodes write code into ``--code-dir``.
"""

from __future__ import annotations

import json  # noqa: F401  (used by missing_api_keys)
import os
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.markup import escape

console = Console(highlight=False, soft_wrap=True)


def resolve_model_name(root: Path, map_dir: str, model: str | None) -> str | None:
    """--model, else the project's settings.yml, else ``PM_CODE_MODEL`` / ``MSWEA_MODEL_NAME``."""
    if model:
        return model
    from promptmap.llm import litellm_model
    from promptmap.settings import load_settings, resolve_model

    try:
        target = resolve_model(load_settings(str(root / map_dir)))
    except Exception:  # noqa: BLE001 — a broken settings.yml just means "not from there"
        target = None
    if target:
        return litellm_model(*target)
    return os.getenv("PM_CODE_MODEL") or os.getenv("MSWEA_MODEL_NAME") or None


def load_env(root: Path) -> None:
    """Load the project's .env, as ``promptmap run`` does; variables already set win."""
    from dotenv import load_dotenv

    load_dotenv(root / ".env", override=False)


def missing_api_keys(model_name: str) -> list[str]:
    """Environment variables *model_name* needs that are not set (best effort).

    litellm's own check does not know its OpenAI-compatible providers (Sarvam,
    ...), whose key name is in its ``openai_like/providers.json``; both are read.
    Without this a missing key surfaces as a server error that is retried for
    a minute.
    """
    import litellm

    missing: list[str] = []
    try:
        missing += litellm.validate_environment(model=model_name).get("missing_keys") or []
    except Exception:  # noqa: BLE001 — unknown provider: litellm will say so itself
        pass
    provider = model_name.split("/", 1)[0] if "/" in model_name else ""
    try:
        table = json.loads((Path(litellm.__file__).parent / "llms" / "openai_like" / "providers.json").read_text())
        env = (table.get(provider) or {}).get("api_key_env")
        if env and not os.getenv(env) and env not in missing:
            missing.append(env)
    except (OSError, ValueError, AttributeError):
        pass
    return missing


def ensure_project(root: Path, map_dir: str, model_name: str) -> list[str]:
    """Create map/ and, when there is no LLM backend, a settings.yml for *model_name*."""
    notes = []
    (root / map_dir).mkdir(parents=True, exist_ok=True)
    from promptmap.llm import has_llm_backend

    if not has_llm_backend(str(root / map_dir)) and "/" in model_name:
        provider, _, model = model_name.partition("/")
        (root / "settings.yml").write_text(f"provider: {provider}\nmodel: {model}\n", encoding="utf-8")
        notes.append(f"wrote settings.yml (provider: {provider}, model: {model}) for the pipeline's nodes")
    return notes


class NodeProgress:
    """Prints node starts and finishes; a spinner shows the running nodes' agent steps."""

    def __init__(self) -> None:
        import threading

        self.running: dict[str, str] = {}
        self.status = None
        self.lock = threading.Lock()

    def __call__(self, event: str, node: str, detail: str) -> None:
        with self.lock:
            if event == "start":
                self.running[node] = ""
                console.print(f"  [dim]⎿[/dim] [yellow]▶ {escape(node)}[/yellow]")
            elif event == "step":
                self.running[node] = f"step {detail}"
            elif event == "done":
                self.running.pop(node, None)
                colour = "green" if detail.startswith("success") else "yellow" if detail.startswith("skipped") else "red"
                console.print(f"  [dim]⎿[/dim] [{colour}]■ {escape(node)}[/{colour}] [dim]{escape(detail)}[/dim]")
            self._refresh()

    def _refresh(self) -> None:
        if not self.running:
            if self.status is not None:
                self.status.stop()
                self.status = None
            return
        text = "running " + ", ".join(f"{n} {s}".strip() for n, s in self.running.items())
        if self.status is None:
            self.status = console.status(escape(text))
            self.status.start()
        else:
            self.status.update(escape(text))



def _print_round(i: int, applied, results) -> None:
    import promptmap

    for name, value in results.items():
        if isinstance(value, promptmap.ModelError):
            console.print(f"  [red]{escape(name)}: {escape(value.message)}[/red]")
    for prompt, call, status in applied:
        if status in ("unchanged", "exists"):
            continue
        colour = "yellow" if status.startswith("skipped") else "green"
        console.print(f"  [{colour}]{escape(status)}[/{colour}] {escape(call.label)} [dim](from {escape(prompt)})[/dim]")


def build(session, rounds: int) -> None:
    """Run the pipeline and apply the pm tool calls in prompt outputs, *rounds* times at most."""
    try:
        n = session.build(rounds, report=_print_round)
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted.[/yellow]")
        return
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        sys.exit(1)
    if session.pending:
        console.print(f"[yellow]Ran {n} round{'s' if n != 1 else ''}; the changes and as-built notes it passed up "
                      f"are picked up on the next run (pm-code again, or --rounds N to keep going).[/yellow]")
    for node in session.prompts():
        out = session.ws.output(node["name"])
        if out:
            console.print(f"\n[bold]{escape(node['name'])}[/bold] [dim]{escape(session.path(node['name']))}[/dim]\n{escape(out)}")
    console.print(f"\n[dim]Edit the .prompt files in {escape(session.ws.map_dir)}/ to refine, then run pm-code again.[/dim]")


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("instruction", required=False)
@click.option("--name", "-n", default="plan", show_default=True,
              help="The prompt INSTRUCTION is written to (map/<name>.chat.prompt).")
@click.option("--model", "-m", default=None, metavar="PROVIDER/MODEL",
              help="LiteLLM model for the nodes, written to settings.yml when the project has none. "
                   "Default: settings.yml's, then $PM_CODE_MODEL.")
@click.option("--rounds", "-r", default=1, show_default=True, type=click.IntRange(min=1),
              help="Run-and-apply rounds. One round passes as-built notes up for the next run; "
                   "more rounds repeat until nothing changes.")
@click.option("--root", default=".", show_default=True, type=click.Path(file_okay=False),
              help="The promptmap project (map/, settings.yml, .promptmap/).")
@click.option("--map-dir", default="map", show_default=True, help="Directory of .prompt files, under --root.")
@click.option("--code-dir", default="src", show_default=True,
              help="Where coding_agent nodes write their code, relative to --root.")
@click.option("--ui", is_flag=True, help="Open a local page to edit and build the pipeline instead of building now.")
@click.option("--port", default=8765, show_default=True, help="Port for --ui (0 picks a free one).")
@click.option("--no-browser", is_flag=True, help="With --ui: do not open a browser.")
def main(instruction, name, model, rounds, root, map_dir, code_dir, ui, port, no_browser):
    """Turn an instruction into a pipeline of prompts and coding agents, and build it.

    INSTRUCTION becomes map/<name>.chat.prompt.  Without it, pm-code runs the
    existing pipeline: edit the .prompt files to change it.
    """
    from promptmap.workspace import Workspace, WorkspaceError

    from promptmap_code.session import INSTRUCTIONS_FILE, Session, ensure_instructions

    root_path = Path(root).resolve()
    root_path.mkdir(parents=True, exist_ok=True)
    load_env(root_path)
    model_name = resolve_model_name(root_path, map_dir, model)
    if not model_name:
        console.print("[red]Error:[/red] no model. Pass --model anthropic/claude-sonnet-5-5 "
                      "(any LiteLLM name), set $PM_CODE_MODEL, or run `promptmap init`.")
        sys.exit(2)
    missing = missing_api_keys(model_name)
    if missing and not ui:  # the page shows what is missing
        console.print(f"[red]Error:[/red] {escape(model_name)} needs {', '.join(missing)}, which is not set. "
                      f"Add it to {escape(str(root_path / '.env'))} or export it.")
        sys.exit(2)
    for note in ensure_project(root_path, map_dir, model_name):
        console.print(f"[green]{escape(note)}[/green]")

    workspace = Workspace(root_path, map_dir=map_dir, code_dir=code_dir)
    session = Session(workspace, progress=NodeProgress())
    if ensure_instructions(root_path):
        console.print(f"[green]wrote {INSTRUCTIONS_FILE}: the instructions every prompt gets (edit it to change them)[/green]")
    migrated = session.migrate_chats()
    if migrated:
        console.print(f"[green]turned chats into prompts: {escape(', '.join(migrated))}[/green]")
    for old, new in session.tag_files():
        console.print(f"[green]renamed {escape(old)} -> {escape(new)}[/green]")
    console.print(f"[bold]pm-code[/bold] [dim]{escape(model_name)} · map {escape(str(workspace.root / map_dir))} "
                  f"· code {escape(str(workspace.code_dir))}[/dim]")

    if instruction:
        try:
            session.create_prompt(name, instruction)
        except WorkspaceError as exc:
            console.print(f"[red]Error:[/red] {escape(str(exc))} Edit its file to change it, or pass --name.")
            sys.exit(2)
        console.print(f"[green]wrote {escape(session.path(name))}[/green]")
    if ui:
        from promptmap_code.ui import App, serve

        serve(App(session, model=model_name, missing_keys=missing), port=port, open_browser=not no_browser)
        return
    if not instruction and not session.prompts():
        console.print('[red]Error:[/red] no pm-code prompts yet. Run: pm-code "<what to build>" (or pm-code --ui)')
        sys.exit(2)
    build(session, rounds)


if __name__ == "__main__":
    main()
