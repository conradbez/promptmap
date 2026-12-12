"""promptmap CLI — zero-Click fast-path dispatcher + full lazy Click group."""

from __future__ import annotations

import os, sys

__version__ = "0.9.16"
_LAZY_SUBCOMMANDS = {
    "test": ("promptmap.cli.test", "Run test prompts against model outputs."),
    "init": ("promptmap.cli.init_files", "Initialise a new promptmap project."),
    "type-hints": ("promptmap.cli.type_hints", "Generate type-hint stubs for validation files."),
    "edit": ("promptmap.cli.edit", "Edit a model's config() block."),
    "chat": ("promptmap.cli.chat", "Chat interactively with a chat model."),
}
_HELP_TEXT = (
    "Usage: promptmap [OPTIONS] COMMAND [ARGS]...\n\n"
    "  promptmap — dbt-inspired LLM prompt orchestration.\n\n"
    "  Models are Jinja2 *.prompt files in map/ that ref() each other; promptmap\n"
    "  runs them in dependency order, caches LLM calls and stores every run.\n\n"
    "Options:\n  --version  Show the version and exit.\n  --help     Show this message and exit.\n\n"
    "Commands:\n"
    "  chat         Chat interactively with a chat model.\n"
    "  clear-cache  Make models start cold on the next run.\n"
    "  docs         Generate a self-contained HTML report of all previous runs.\n"
    "  edit         Edit a model's config() block.\n"
    "  init         Initialise a new promptmap project.\n"
    "  ls           List models, their dependencies and inputs.\n"
    "  rename       Rename a model: its file, its references and its history.\n"
    "  run          Execute all prompt models in dependency order.\n"
    "  serve        Serve the docs report and a web/HTTP model runner.\n"
    "  show-result  Print the stored output for one model.\n"
    "  show-runs    Show recent run history.\n"
    "  test         Run test prompts against model outputs.\n"
    "  type-hints   Generate type-hint stubs for validation files.\n\n"
    "  Run `promptmap COMMAND --help` for a command's options.\n"
)


def _load_dotenv_fast(path=None) -> None:
    if not os.path.isfile(env_file := str(path) if path is not None else ".env"):
        return
    try:
        with open(env_file, encoding="utf-8") as fh:
            for line in fh:
                s = line.strip().removeprefix("export ").strip()
                if not s or s.startswith("#") or "=" not in s: continue
                k, _, v = s.partition("=")
                k, v = k.strip(), v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'): v = v[1:-1]
                if k: os.environ.setdefault(k, v)
    except OSError: pass


def _fail(msg: str, prefix: str = "Error") -> None:
    from promptmap.cli.pretty_print import err_console, escape
    err_console.print(f"[red]{prefix}:[/red] {escape(msg)}" if prefix else escape(msg))
    sys.exit(1)


def _parse_kv_flags(items: tuple[str, ...], flag: str, fmt: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item: _fail(f"{flag} must be {fmt}, got: {item!r}")
        k, _, v = item.partition("=")
        out[k] = v
    return out


def configure_llm_or_exit(map_dir: str, provider: str | None, model: str | None, *, no_interactive: bool = False, api_key: str | None = None, env_flags: tuple[str, ...] = ()) -> None:
    from promptmap.llm import has_llm_backend
    if not (provider is not None or model is not None or api_key is not None or bool(env_flags)):
        if has_llm_backend(map_dir) or no_interactive: return
        from promptmap import settings as _settings
        if not _settings.is_interactive(): return
        from promptmap.cli.pretty_print import console
        console.print("[yellow]No LLM configured[/yellow] (no settings.yml or client.py). Pick one:")
    from pathlib import Path
    from promptmap import settings as _settings
    from promptmap.cli.init_files import parse_env_flags
    from promptmap.cli.pretty_print import console, escape
    root = Path(map_dir).resolve().parent
    try:
        notes = _settings.setup_llm(root, provider=provider, model=model, interactive=not no_interactive and _settings.is_interactive(), api_key=api_key, env_values=parse_env_flags(env_flags), current=_settings.load_settings(map_dir), validate_provider=False)
    except Exception as exc:
        _fail(str(exc))
    for note in notes: console.print(f"  [dim]{escape(note)}[/dim]")
    _load_dotenv_fast(root / ".env")
    console.print()


def use_client_blob_store(map_dir: str) -> None:
    from promptmap import db
    from promptmap.llm import resolve_blob_store
    try: store = resolve_blob_store(map_dir)
    except TypeError as exc: _fail(str(exc))
    if store is not None: db.set_blob_store(store)


def init_db_or_exit() -> None:
    from promptmap import db
    from promptmap.cli.pretty_print import err_console
    from promptmap.storage.sqlite import StaleDatabaseError
    try: db.init_db()
    except StaleDatabaseError as exc:
        err_console.print("[red]Outdated promptmap database:[/red]")
        err_console.print(str(exc), soft_wrap=True, highlight=False)
        sys.exit(1)


def _secrets_or_exit(flags: tuple[str, ...]):
    from promptmap.secrets import Secrets
    if not flags and not os.path.isfile("secrets.yml"): return Secrets()
    from promptmap.project_values import SECRETS_FILE, load_values
    from promptmap.secrets import parse_secret_flags
    _load_dotenv_fast()
    try: return Secrets({**load_values(SECRETS_FILE), **parse_secret_flags(flags)})
    except ValueError as exc: _fail(str(exc))


def _write_folder(spec) -> bool:
    from promptmap.model_types import config_value
    v = config_value(spec, "write_folder", True)
    return v.strip().lower() not in {"false", "0", "no", "off", ""} if isinstance(v, str) else bool(v)


def _serve_docs_files(app, files_dir) -> None:
    import mimetypes, re
    from pathlib import Path
    from fastapi import HTTPException
    from fastapi.responses import FileResponse
    from promptmap.docs import PREVIEW_MIMES
    from promptmap.files import FileOutputError, safe_name
    root = Path(files_dir)

    @app.get("/files/{sha256}/{name}", include_in_schema=False)
    def docs_file(sha256: str, name: str):
        try: safe_name(name)
        except FileOutputError: raise HTTPException(status_code=404) from None
        path = root / sha256 / name
        if not re.fullmatch(r"[0-9a-f]{64}", sha256) or not path.is_file(): raise HTTPException(status_code=404)
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        inline = mime in PREVIEW_MIMES
        return FileResponse(path, media_type=mime if inline else "application/octet-stream", headers={"Content-Disposition": "inline" if inline else "attachment", "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox", "X-Content-Type-Options": "nosniff"})


def _scan_testprompts(map_dir: str) -> dict[str, str]:
    found: dict[str, str] = {}
    if not os.path.isdir(map_dir): return found
    for dp, _, fns in os.walk(map_dir):
        for fn in sorted(fns):
            if fn.endswith(".testprompt"):
                name = fn[:-11]
                if name in found: raise ValueError(f"Duplicate test name '{name}' in '{map_dir}'.")
                with open(os.path.join(dp, fn), encoding="utf-8") as fh: found[name] = fh.read()
    return found


def _run_pipeline(
    map_dir: str = "map", select: tuple[str, ...] = (), no_color: bool = False, promptdata: tuple[str, ...] = (),
    secret_flags: tuple[str, ...] = (), promptfiles: tuple[str, ...] = (), validation_dir: str = "validation",
    clear_cache: bool = False, global_instruction_path: str | None = None, wrap_refs: bool = True, threads: int = 4,
    provider: str | None = None, model: str | None = None, api_key: str | None = None, env_flags: tuple[str, ...] = (),
    no_interactive: bool = False,
) -> None:
    from pathlib import Path
    from promptmap import _git_sha, db
    from promptmap.cli import pretty_print
    from promptmap.cli.pretty_print import Console
    from promptmap.executor.executor import execute_run_sync_or_async
    from promptmap.executor.graph import CyclicDependencyError, UnknownModelError, UnknownModelTypeError, build_dag, get_dag_promptdata, load_models
    from promptmap.files import contains_files, display_text, export_files
    from promptmap.llm import resolve_cache_check, resolve_classify_call, resolve_llm_call, resolve_test_judge, try_load_client_module
    from promptmap.rag import resolve_rag_call
    from promptmap.run_ids import record_run_ids
    from promptmap.secrets import MissingSecretsError

    c = Console(highlight=not no_color)
    configure_llm_or_exit(map_dir, provider, model, no_interactive=no_interactive, api_key=api_key, env_flags=env_flags)
    if clear_cache:
        init_db_or_exit()
        n = db.clear_cache()
        c.print(f"  [yellow]Cache cleared[/yellow] ({n} entr{'ies' if n != 1 else 'y'} invalidated)\n")

    promptdata_vars, file_promptfiles = {}, {}
    if os.path.isfile("promptdata.yml") or os.path.isfile("promptfiles.yml"):
        from promptmap.project_values import PROMPTDATA_FILE, PROMPTFILES_FILE, load_values
        try:
            promptdata_vars = {k: v for k, v in load_values(PROMPTDATA_FILE).items() if v not in (None, "")}
            file_promptfiles = {k: v for k, v in load_values(PROMPTFILES_FILE).items() if v not in (None, "")}
        except ValueError as exc: _fail(str(exc))
        for label, vals in ((PROMPTDATA_FILE, promptdata_vars), (PROMPTFILES_FILE, file_promptfiles)):
            if vals: c.print(f"  [dim]{label}: {', '.join(vals)}[/dim]")

    promptdata_vars.update(_parse_kv_flags(promptdata, "--promptdata", "KEY=VALUE"))
    secrets = _secrets_or_exit(secret_flags)
    promptfile_paths = {**file_promptfiles, **_parse_kv_flags(promptfiles, "--promptfile", "NAME=PATH")}
    promptfiles_dict: dict = {}
    for k, val in promptfile_paths.items():
        try: promptfiles_dict[k] = open(val, "rb")
        except OSError as exc: _fail(f"Cannot open promptfile '{val}': {exc}")

    init_db_or_exit()
    try:
        try_load_client_module(map_dir)
        all_models = load_models(map_dir)
    except (FileNotFoundError, UnknownModelTypeError) as exc: _fail(str(exc))
    use_client_blob_store(map_dir)
    try: dag = build_dag(all_models)
    except (CyclicDependencyError, UnknownModelError) as exc: _fail(str(exc), "Dependency error")

    if select:
        for name in select:
            if name not in all_models: _fail(f"'{name}'", "Unknown model")
        to_run = set(select)
        for name in select: to_run.update(dag.ancestors(name))
        ordered = [all_models[name] for name in to_run]
    else:
        ordered = list(all_models.values())

    gates = {}
    if (testprompts := _scan_testprompts(map_dir)):
        from promptmap.gates import gate_reads, is_gate
        run_names = {m.name for m in ordered}
        try: gates = {n: src for n, src in testprompts.items() if is_gate(src) and set(gate_reads(n, src, all_models)) <= run_names}
        except UnknownModelError as exc: _fail(str(exc), "Dependency error")
        except ValueError as exc: _fail(str(exc))

    git_sha = _git_sha()
    def _fail_run(msg: str, prefix: str = "Error") -> None:
        db.finish_run(db.create_run(model_count=len(ordered), git_sha=git_sha), "error")
        _fail(msg, prefix)

    try:
        llm_call, rag_call, cache_check = resolve_llm_call(map_dir), resolve_rag_call(map_dir), resolve_cache_check(map_dir)
        if global_instruction_path: global_instruction = Path(global_instruction_path).read_text(encoding="utf-8")
        elif os.path.isfile(os.path.join(map_dir, "global.prompt")) or os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(map_dir)), "global.prompt")):
            from promptmap.global_instruction import resolve_global_instruction
            global_instruction = resolve_global_instruction(map_dir)
        else: global_instruction = None
    except Exception as exc: _fail_run(str(exc), "Backend resolution error")

    validators = {}
    if os.path.isdir(validation_dir):
        from promptmap.validator import load_validators
        try: validators = load_validators(validation_dir)
        except AttributeError as exc: _fail_run(str(exc), "Validation config error")
        if (orphan := [v for v in validators if v not in all_models]):
            _fail_run(f"validation files have no matching model: {orphan}\nRename or remove them to match a .prompt file.")

    if validators: c.print(f"  Validators: {sorted(validators)}\n")
    if global_instruction: c.print(f"  Global instruction: [cyan]{global_instruction_path or 'global.prompt'}[/cyan]\n")
    dag_pd = get_dag_promptdata(all_models)
    if promptdata_vars: c.print(f"  promptdata() set : {list(promptdata_vars)}")
    if (missing_pd := [v for v in dag_pd if v not in promptdata_vars]): c.print(f"  [yellow]Warning: promptdata() vars not provided: {missing_pd}[/yellow]")
    if dag_pd or promptdata_vars: c.print()

    on_start, on_done = pretty_print.make_run_callbacks(c, [], total=len(ordered))
    run_kwargs = dict(storage_backend=db, on_model_start=on_start, on_model_done=on_done, llm_call=llm_call, rag_call=rag_call, promptdata=promptdata_vars or None, promptfiles=promptfiles_dict or None, validators=validators or None, global_instruction=global_instruction, secrets=secrets, cache_check=cache_check, wrap_refs=wrap_refs, max_parallel=threads, all_models=all_models)
    gated = None
    with db.transaction():
        run_id = db.create_run(model_count=len(ordered), git_sha=git_sha)
        pretty_print.print_run_header(c, run_id, ordered, select, git_sha)
        record_run_ids(db, run_id, all_models.values(), ordered, map_dir=map_dir, global_instruction=global_instruction, promptdata=promptdata_vars, promptfiles=promptfiles_dict)
        try:
            if gates:
                import asyncio
                from promptmap.gates import execute_gated_run, gate_upstream
                try: judge, classify_call = resolve_test_judge(map_dir), resolve_classify_call(map_dir)
                except Exception as exc: db.finish_run(run_id, "error"); _fail(str(exc), "Backend resolution error")
                on_t_start, on_t_done = pretty_print.make_test_callbacks(c, [], total=len(gates))
                gate_models = gate_upstream(gates, all_models, dag)
                rem = sum(1 for m in ordered if m.name not in gate_models)
                gated = asyncio.run(execute_gated_run(run_id=run_id, ordered_models=ordered, gates=gates, gate_models=gate_models, on_gates_start=lambda first: pretty_print.print_gates_header(c, gates, first), on_test_start=on_t_start, on_test_done=on_t_done, on_gates_done=lambda res: pretty_print.print_gates_done(c, res, rem), judge=judge, classify_call=classify_call, test_promptfiles=promptfile_paths or None, **run_kwargs))
                all_results = gated.model_results
            else:
                all_results = execute_run_sync_or_async(run_id=run_id, ordered_models=ordered, **run_kwargs)
        except (EnvironmentError, MissingSecretsError) as exc:
            db.finish_run(run_id, "error"); _fail(str(exc), "Configuration error")

        errors = sum(1 for r in all_results if r.status == "error")
        successes = sum(1 for r in all_results if r.status == "success")
        gate_failed = gated is not None and bool(gated.blocked or not gated.gates_passed)
        db.finish_run(run_id, "error" if gate_failed else ("success" if errors == 0 else ("partial" if successes > 0 else "error")))

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    written: list[str] = []
    for r in all_results:
        if r.status == "success" and r.llm_output:
            val = r.value
            if contains_files(val):
                import shutil
                fdir = outputs_dir / r.model_name
                if fdir.is_dir(): shutil.rmtree(fdir)
                if _write_folder(all_models[r.model_name]): export_files(val, fdir)
                text = display_text(val)
            else:
                text = val if isinstance(val, str) else r.llm_output
            if text:
                (outputs_dir / f"{r.model_name}.{all_models[r.model_name].config.get('output_extension', 'md')}").write_text(text, encoding="utf-8")
            written.append(r.model_name)

    pretty_print.print_run_summary(c, all_results, outputs_dir, written, run_id)
    if gate_failed: pretty_print.print_gate_failure(c, gated); sys.exit(1)
    if errors: sys.exit(1)
    if os.path.isdir(validation_dir):
        try:
            from promptmap.cli.type_hints import generate_stubs
            generate_stubs(validation_dir)
        except Exception: pass


def _run_ls(map_dir: str = "map") -> None:
    from promptmap.cli import pretty_print
    from promptmap.cli.pretty_print import console
    from promptmap.executor.graph import CyclicDependencyError, UnknownModelError, UnknownModelTypeError, load_models
    from promptmap.llm import try_load_client_module
    try: try_load_client_module(map_dir); models = load_models(map_dir)
    except (FileNotFoundError, CyclicDependencyError, UnknownModelError, UnknownModelTypeError) as exc: _fail(str(exc), "")
    console.print(pretty_print.models_table(list(models.values())))


def _run_docs(map_dir: str = "map", output: str = ".promptmap/docs/index.html", open_browser: bool = False) -> None:
    from pathlib import Path
    from promptmap import db
    from promptmap.cli.pretty_print import console
    from promptmap.docs import generate_docs
    from promptmap.executor.graph import load_models
    from promptmap.llm import try_load_client_module
    init_db_or_exit()
    all_runs = db.get_latest_runs(limit=10_000)
    run_results = db.get_all_run_results() if all_runs else {}
    models = None
    try: try_load_client_module(map_dir); models = load_models(map_dir)
    except Exception: pass
    use_client_blob_store(map_dir)
    output_path = Path(output)
    generate_docs(runs=list(all_runs), run_results=run_results, models=models, output_path=output_path, blob_store=db.blob_store())
    console.print(f"[green]Docs generated:[/green] [bold]{output_path}[/bold]")
    if open_browser:
        import webbrowser; webbrowser.open(output_path.resolve().as_uri())


def _run_show_runs(limit: int = 10) -> None:
    from promptmap import db
    from promptmap.cli import pretty_print
    from promptmap.cli.pretty_print import console
    init_db_or_exit()
    rows = db.get_latest_runs(limit)
    console.print(pretty_print.runs_table(rows) if rows else "[dim]No runs recorded yet. Run `promptmap run` first.[/dim]")


def _build_click_main():
    import click

    class _LazyGroup(click.Group):
        def list_commands(self, ctx): return sorted(set(super().list_commands(ctx)) | set(_LAZY_SUBCOMMANDS))
        def get_command(self, ctx, cmd_name):
            if (cmd := super().get_command(ctx, cmd_name)) is not None: return cmd
            if (entry := _LAZY_SUBCOMMANDS.get(cmd_name)) is None: return None
            import importlib
            importlib.import_module(entry[0]).register_command(self)
            return super().get_command(ctx, cmd_name)
        def format_commands(self, ctx, formatter):
            rows, limit = [], formatter.width - 6 - max((len(n) for n in self.list_commands(ctx)), default=0)
            for name in self.list_commands(ctx):
                if name in self.commands and not self.commands[name].hidden: rows.append((name, self.commands[name].get_short_help_str(limit)))
                elif name in _LAZY_SUBCOMMANDS: rows.append((name, _LAZY_SUBCOMMANDS[name][1]))
            if rows:
                with formatter.section("Commands"): formatter.write_dl(rows)

    @click.group(cls=_LazyGroup, name="promptmap", epilog="Run `promptmap COMMAND --help` for a command's options.")
    @click.version_option(__version__, prog_name="promptmap")
    def group() -> None:
        """promptmap — dbt-inspired LLM prompt orchestration."""

    @group.command("run")
    @click.option("--map-dir", default="map", show_default=True)
    @click.option("--select", "-s", multiple=True, metavar="MODEL")
    @click.option("--no-color", is_flag=True, default=False)
    @click.option("--promptdata", multiple=True, metavar="KEY=VALUE")
    @click.option("--secret", "secret_flags", multiple=True, metavar="NAME=VALUE")
    @click.option("--promptfile", "promptfiles", multiple=True, metavar="NAME=PATH")
    @click.option("--validation-dir", default="validation", show_default=True)
    @click.option("--clear-cache", is_flag=True, default=False)
    @click.option("--global-instruction", "global_instruction_path", default=None, metavar="PATH", type=click.Path(exists=True, dir_okay=False))
    @click.option("--wrap-refs/--no-wrap-refs", default=True)
    @click.option("--threads", "-t", default=4, show_default=True, type=click.IntRange(min=1))
    @click.option("--provider", default=None)
    @click.option("--model", default=None)
    @click.option("--api-key", default=None)
    @click.option("--env", "env_flags", multiple=True, metavar="NAME=VALUE")
    @click.option("--no-interactive", "--nointeractive", "no_interactive", is_flag=True, default=False)
    def run_cmd(**kw):
        """Execute all prompt models in dependency order."""
        _run_pipeline(**kw)

    @group.command("ls", short_help="List models, their dependencies and inputs.")
    @click.option("--map-dir", default="map", show_default=True)
    def ls_cmd(map_dir: str): _run_ls(map_dir)

    @group.command("show-runs")
    @click.option("--limit", default=10, show_default=True)
    def show_runs_cmd(limit: int): _run_show_runs(limit)

    @group.command("clear-cache", short_help="Make models start cold on the next run.")
    @click.argument("models", nargs=-1, metavar="[MODEL]...")
    @click.option("--all", "all_models", is_flag=True)
    @click.option("--keep-previous", is_flag=True)
    @click.option("--chat", "reset_chat", is_flag=True)
    def clear_cache_cmd(models, all_models, keep_previous, reset_chat):
        from promptmap import db
        from promptmap.cli.pretty_print import console
        if bool(models) == all_models: raise click.UsageError("Name one or more models, or pass --all (not both).")
        if reset_chat and all_models: raise click.UsageError("--chat needs the chat models named, not --all.")
        init_db_or_exit()
        changed = db.clear_cache(None if all_models else list(models), previous=not keep_previous)
        console.print(f"  [yellow]Cleared {'prompt cache' if keep_previous else 'prompt cache and previous results'}[/yellow] for {'all models' if all_models else ', '.join(models)} ({changed} row{'s' if changed != 1 else ''})")
        if not changed and models: console.print("  [dim]Nothing to clear: already cleared, or never run (check `promptmap ls`).[/dim]")
        if reset_chat:
            for n in models: db.reset_chat(n)
            console.print(f"  [yellow]Started a new conversation[/yellow] for {', '.join(models)}")

    @group.command("rename", short_help="Rename a model: its file, its references and its history.")
    @click.argument("old")
    @click.argument("new")
    @click.option("--map-dir", default="map", show_default=True)
    @click.option("--validation-dir", default="validation", show_default=True)
    @click.option("--dry-run", is_flag=True)
    @click.option("--force", is_flag=True)
    def rename_cmd(old, new, map_dir, validation_dir, dry_run, force):
        from promptmap import db
        from promptmap.cli.pretty_print import console
        from promptmap.rename import RenameError, apply_rename, plan_rename
        try: plan = plan_rename(map_dir, old, new, validation_dir)
        except (RenameError, FileNotFoundError) as exc: raise click.ClickException(str(exc))
        init_db_or_exit()
        if db.model_has_results(new) and not force: raise click.ClickException(f"The run database already has results for '{new}'. Pass --force to merge the two histories.")
        for src, dst in plan.moves: console.print(f"  {'Would move' if dry_run else 'Moved'}   {src} [dim]→[/dim] {dst}")
        for p in plan.edits: console.print(f"  {'Would edit' if dry_run else 'Edited'}  {p} [dim](references to {old})[/dim]")
        if dry_run: console.print(f"  Would move the run history of [bold]{old}[/bold] to [bold]{new}[/bold].\n  [dim]Nothing changed (--dry-run).[/dim]"); return
        apply_rename(plan)
        moved = db.rename_model(old, new, plan.retemplate)
        console.print(f"  [green]Renamed[/green] [bold]{old}[/bold] → [bold]{new}[/bold] ({moved} stored result{'s' if moved != 1 else ''} moved)")

    @group.command("show-result", short_help="Print the stored output for one model.")
    @click.argument("model_name")
    @click.option("--run-id", default=None)
    @click.option("--show", type=click.Choice(["output", "prompt", "all"]), default="output", show_default=True)
    @click.option("--map-dir", default="map", show_default=True)
    @click.option("--save-files", "save_files", default=None, metavar="DIR")
    def show_result_cmd(model_name, run_id, show, map_dir, save_files):
        from promptmap import db
        from promptmap.cli.pretty_print import console, err_console, format_duration
        from promptmap.files import FileOutputError, contains_files, decode_output, display_text, export_files, iter_files
        init_db_or_exit(); use_client_blob_store(map_dir)
        with db.get_conn() as conn:
            row = conn.execute("SELECT * FROM model_results WHERE run_id=? AND model_name=?" if run_id else "SELECT mr.* FROM model_results mr JOIN runs r ON r.run_id = mr.run_id WHERE mr.model_name = ? ORDER BY r.created_at DESC, r.rowid DESC LIMIT 1", (run_id, model_name) if run_id else (model_name,)).fetchone()
        if not row: _fail(f"No result found for model '{model_name}'.", "")
        console.rule(f"[bold]{model_name}[/bold] — run [dim]{row['run_id']}[/dim]")
        console.print(f"Status      : {row['status']}\nExecution   : {format_duration(row['execution_ms'])}")
        if show in ("prompt", "all"): console.rule("[dim]Rendered prompt[/dim]"); console.print(row["prompt_rendered"] or "")
        stored = row["llm_output_validated"] or row["llm_output"]
        try: value = decode_output(stored, db.blob_store())
        except FileOutputError as exc: err_console.print(f"[red]Cannot read stored files:[/red] {exc}"); value = stored
        if show in ("output", "all"):
            console.rule("[dim]LLM output[/dim]")
            if contains_files(value):
                if (t := display_text(value)): console.print(t, markup=False, highlight=False)
                console.rule("[dim]Files[/dim]")
                for label, f in iter_files(value): console.print(f"{label}  [dim]{f.mime}, {f.size} bytes, sha256:{f.sha256[:12]}[/dim]")
            else: console.print(value or "", markup=False, highlight=False)
        if save_files:
            if not contains_files(value): _fail(f"Model '{model_name}' produced no files in this run.", "")
            for p in export_files(value, save_files): console.print(f"[green]saved[/green] {p}")
        if row["error"]: console.rule("[red]Error[/red]"); console.print(row["error"])

    @group.command("docs")
    @click.option("--map-dir", default="map", show_default=True)
    @click.option("--output", default=".promptmap/docs/index.html", show_default=True)
    @click.option("--open", "open_browser", is_flag=True, default=False)
    def docs_cmd(map_dir, output, open_browser): _run_docs(map_dir, output, open_browser)

    @group.command("serve", short_help="Serve the docs report and a web/HTTP model runner.")
    @click.option("--map-dir", default="map", show_default=True)
    @click.option("--validation-dir", default="validation", show_default=True)
    @click.option("--host", default="127.0.0.1", show_default=True)
    @click.option("--port", default=8000, show_default=True)
    @click.option("--docs-output", default=".promptmap/docs/index.html", show_default=True)
    @click.option("--secret", "secret_flags", multiple=True, metavar="NAME=VALUE")
    def serve_cmd(map_dir, validation_dir, host, port, docs_output, secret_flags):
        import threading, time, webbrowser
        from pathlib import Path
        from promptmap.cli.pretty_print import console
        _load_dotenv_fast()
        try: import uvicorn; from promptmap.server.app import create_app
        except ImportError as exc: _fail(str(exc))
        app = create_app(map_dir=map_dir, validation_dir=validation_dir, secrets=_secrets_or_exit(secret_flags))
        test_url, docs_path = f"http://{host}:{port}/run", Path(docs_output)
        if docs_path.exists():
            from fastapi.responses import HTMLResponse
            html_content = docs_path.read_text(encoding="utf-8")
            @app.get("/docs-report", response_class=HTMLResponse)
            def docs_report(): return html_content
            _serve_docs_files(app, docs_path.parent / "files")
            docs_url = f"http://{host}:{port}/docs-report"
            console.print(f"[dim]Docs report:[/dim] {docs_url}\n[dim]Test runner: [/dim] {test_url}")
        else:
            docs_url = test_url; console.print(f"[dim]No docs file found at {docs_output}, opening test runner.[/dim]")
        console.print(f"[bold cyan]promptmap serve[/bold cyan] → http://{host}:{port}")
        threading.Thread(target=lambda: (time.sleep(0.8), webbrowser.open(docs_url)), daemon=True).start()
        uvicorn.run(app, host=host, port=port)

    return group


class _LazyCLI:
    name, _group = "promptmap", None
    def _get(self):
        if self._group is None: self._group = _build_click_main()
        return self._group
    def __getattr__(self, attr: str): return getattr(self._get(), attr)
    def __call__(self, *args, **kwargs):
        if not args and not kwargs:
            argv = sys.argv[1:]
            if argv in ([], ["--help"]): sys.stdout.write(_HELP_TEXT); return 0
            if argv == ["--version"]: sys.stdout.write(f"promptmap, version {__version__}\n"); return 0
            if argv == ["ls"]: _run_ls(); return 0
            if argv == ["run"]: _run_pipeline(); return 0
            if argv == ["docs"]: _run_docs(); return 0
            if argv == ["show-runs"]: _run_show_runs(); return 0
            if argv == ["test"]: from promptmap.cli.test import _run_test; _run_test(); return 0
        return self._get()(*args, **kwargs)


main = _LazyCLI()
