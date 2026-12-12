"""Scaffold templates and the `promptmap init` Click command."""

from __future__ import annotations

import sys
from pathlib import Path
from promptmap.settings import SETTINGS_FILE

INIT_FILES = {
    "README.md": "# Getting Started\n\n- `settings.yml`: provider + model (LiteLLM)\n- `map/`: prompt models (`*.prompt`) and tests (`*.testprompt`)\n- `validation/`: optional Python validators\n- `outputs/`: generated outputs from `promptmap run`\n\nRun: `promptmap run` or `promptmap run --promptdata topic=\"your topic\"`\n",
    "map/articles.prompt": '{{ config(output_format="json") }}\n{% if promptdata("topic") %}Write a detailed article about: {{ promptdata("topic") }}\n{% else %}Write a detailed article about a fascinating topic of your choice.\n{% endif %}\nReturn only valid JSON:\n{"content": "<markdown>", "author": "<name>", "audience": "<audience>"}\n',
    "map/summaries.prompt": '{{ config(output_format="json") }}\nProduce a concise summary of this article:\n\n{{ ref(\'articles\') }}\n\nReturn only valid JSON:\n{"summaries": [{"title": "<title>", "summary": "<summary>", "key_points": ["<p1>", "<p2>", "<p3>"]}]}\n',
    "map/README.md": "# promptmap models\n\nPlace `*.prompt` models and `*.testprompt` tests here.\n",
    "map/summary_has_bullets.testprompt": "{{ config(gate=False) }}\nDoes the following JSON summaries object contain at least 3 key points in the first summary entry?\n\n{{ ref('summaries') }}\n\nReply with only valid JSON: {\"results\": \"pass\"} or {\"results\": \"fail\"}.\n",
}
_VALIDATION_EXAMPLE = 'def validate(prompt: str, result: str):\n    """Passthrough — replace with your own validation logic."""\n    return result\n'
_VALUES_HEADERS = {
    "secrets": "Secrets for promptmap run / test / serve — read as call.secrets[\"NAME\"].\nKeep out of git; commit secrets-template.yml instead. --secret overrides.",
    "template": "Template for secrets.yml (gitignored): copy it and fill in values.\n  cp secrets-template.yml secrets.yml",
    "data": "Default promptdata() values for promptmap run. --promptdata KEY=VALUE overrides.",
    "files": "Default promptfiles for promptmap run: NAME: path. --promptfile NAME=PATH overrides.",
}


def register_command(main) -> None:
    import click
    from promptmap.cli.pretty_print import console
    from promptmap.cli.vscode import is_running_in_vscode, setup_vscode_associations

    @main.command("init")
    @click.argument("project_name", required=False)
    @click.option("--force", is_flag=True, default=False)
    @click.option("--secrets", "with_secrets", is_flag=True, default=False)
    @click.option("--data", "with_data", is_flag=True, default=False)
    @click.option("--files", "with_files", is_flag=True, default=False)
    @click.option("--map-dir", default="map", show_default=True)
    @click.option("--provider", default=None)
    @click.option("--model", default=None)
    @click.option("--api-key", default=None)
    @click.option("--env", "env_flags", multiple=True, metavar="NAME=VALUE")
    @click.option("--no-interactive", "--nointeractive", "no_interactive", is_flag=True, default=False)
    def init(project_name, force, with_secrets, with_data, with_files, map_dir, provider, model, api_key, env_flags, no_interactive) -> None:
        """Scaffold a starter promptmap project inside PROJECT_NAME/."""
        from promptmap import settings as _settings
        env_values = parse_env_flags(env_flags)
        llm_flags = provider is not None or model is not None or api_key is not None or bool(env_values)
        llm_kw = dict(interactive=not no_interactive and _settings.is_interactive(), api_key=api_key, env_values=env_values)
        kinds = [k for k, on in (("secrets", with_secrets), ("data", with_data), ("files", with_files)) if on]
        if project_name is None and (kinds or llm_flags):
            for k in kinds: init_values_file(console, k, Path("."), Path(map_dir), force)
            if llm_flags: write_settings(console, Path("."), provider, model, **llm_kw)
            return

        project_name = project_name or "generate_articles_example"
        root, created, skipped = Path(project_name), [], []
        for rel, content in {**INIT_FILES, "validation/articles.py": _VALIDATION_EXAMPLE}.items():
            p = root / rel
            if p.exists() and not force: skipped.append(str(p)); continue
            p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content, encoding="utf-8"); created.append(str(p))
        for f in created: console.print(f"  [green]created[/green]  {f}")
        for f in skipped: console.print(f"  [dim]skipped[/dim]  {f}  [dim](use --force to overwrite)[/dim]")
        for k in kinds: init_values_file(console, k, root, root / map_dir, force)
        if force or not (root / SETTINGS_FILE).exists() or llm_flags: write_settings(console, root, provider, model, **llm_kw)
        else: console.print(f"  [dim]skipped[/dim]  {root / SETTINGS_FILE}  [dim](use --provider/--model to change)[/dim]")
        if created: console.print(f"\nRun [bold cyan]cd {project_name} && promptmap run[/bold cyan], or [bold cyan]promptmap run --promptdata topic='your topic'[/bold cyan]")
        if is_running_in_vscode(): setup_vscode_associations(); console.print("  [dim]VS Code detected — configured .vscode/settings.json for .prompt files[/dim]")


def parse_env_flags(pairs) -> dict[str, str]:
    values = {}
    for pair in pairs:
        name, sep, value = pair.partition("=")
        if not sep or not name.strip(): print(f"Error: --env must be NAME=VALUE, got: {pair!r}", file=sys.stderr); sys.exit(1)
        values[name.strip()] = value
    return values


def write_settings(console, root: Path, provider: str | None, model: str | None, *, interactive: bool, api_key: str | None = None, env_values: dict[str, str] | None = None) -> None:
    from promptmap.cli.pretty_print import escape
    from promptmap.settings import setup_llm
    try: notes = setup_llm(root, provider=provider, model=model, interactive=interactive, api_key=api_key, env_values=env_values)
    except ValueError as exc: console.print(f"[red]Error:[/red] {escape(str(exc))}"); sys.exit(1)
    for note in notes: console.print(f"  [green]wrote[/green]  {escape(note)}")


def _values_keys(kind: str, map_dir: Path) -> list[str]:
    if not map_dir.is_dir(): return []
    from promptmap.executor.graph import get_dag_promptdata, get_dag_promptfiles, load_models
    from promptmap.llm import try_load_client_module
    from promptmap.model_types import get_model_kind
    try_load_client_module(str(map_dir))
    models = load_models(str(map_dir))
    if kind == "data": return get_dag_promptdata(models)
    if kind == "files": return get_dag_promptfiles(models)
    keys: dict[str, None] = {}
    for s in models.values():
        if (mk := get_model_kind(s.model_type)) is not None:
            for n in sorted(mk.required_secrets):
                keys[n] = None
    return list(keys)


def _write_values_file(path: Path, keys: list[str], header: str, force: bool) -> tuple[str, list[str]]:
    import yaml
    from promptmap.project_values import render_values_file
    if not path.exists() or force:
        action = "overwrote" if path.exists() else "created"
        path.write_text(render_values_file(keys, header), encoding="utf-8")
        return action, keys
    existing = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    present = {str(k) for k in existing} if isinstance(existing, dict) else set()
    if (missing := [k for k in keys if k not in present]):
        t = path.read_text(encoding="utf-8")
        path.write_text(t + ("" if not t or t.endswith("\n") else "\n") + render_values_file(missing, ""), encoding="utf-8")
        return "updated", missing
    return "unchanged", []


def init_values_file(console, kind: str, root: Path, map_dir: Path, force: bool) -> None:
    from promptmap.cli.pretty_print import escape
    from promptmap.project_values import PROMPTDATA_FILE, PROMPTFILES_FILE, SECRETS_FILE, SECRETS_TEMPLATE_FILE
    try: keys = _values_keys(kind, map_dir)
    except Exception as exc: console.print(f"[red]Error:[/red] could not read models in {map_dir}: {escape(str(exc))}"); sys.exit(1)
    targets = [(SECRETS_TEMPLATE_FILE, "template"), (SECRETS_FILE, "secrets")] if kind == "secrets" else [(PROMPTDATA_FILE if kind == "data" else PROMPTFILES_FILE, kind)]
    for filename, header in targets:
        action, added = _write_values_file(path := root / filename, keys, _VALUES_HEADERS[header], force)
        detail = f" ({', '.join(added)})" if added else ""
        console.print(f"  [{'dim' if action == 'unchanged' else 'green'}]{action}[/{'dim' if action == 'unchanged' else 'green'}]  {escape(str(path))}{escape(detail)}")
    if kind == "secrets":
        gi = root / ".gitignore"
        t = gi.read_text(encoding="utf-8") if gi.exists() else ""
        if SECRETS_FILE not in {l.strip().lstrip("/") for l in t.splitlines()}:
            gi.write_text(f"{t}{'' if not t or t.endswith(chr(10)) else chr(10)}\n# promptmap secrets — never commit\n{SECRETS_FILE}\n", encoding="utf-8")
            console.print(f"  [green]updated[/green]  {escape(str(gi))} ({SECRETS_FILE})")
    if not keys: console.print(f"  [dim]No {kind} keys found in {map_dir}/ — add name: value lines by hand.[/dim]")
