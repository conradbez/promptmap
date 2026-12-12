"""promptmap test — run *.testprompt tests and YAML case expectations against model outputs."""

from __future__ import annotations

import os, sys
from pathlib import Path


def _run_test(
    map_dir: str = "map", run_id: str | None = None, no_color: bool = False,
    promptparams_paths: tuple[str, ...] = (), case_filters: tuple[str, ...] = (),
    check_latest: bool = False, promptdata: tuple[str, ...] = (), promptfiles: tuple[str, ...] = (),
    extends: tuple[str, ...] = (), save_case_name: str | None = None,
    judge: str | None = None, secret_flags: tuple[str, ...] = (),
) -> None:
    from promptmap import _git_sha, db
    from promptmap.cli import _fail, _parse_kv_flags, _secrets_or_exit, init_db_or_exit, pretty_print, use_client_blob_store
    from promptmap.cli.pretty_print import Console
    from promptmap.executor.executor import execute_run_sync_or_async
    from promptmap.executor.graph import CyclicDependencyError, UnknownModelError, build_dag, get_dag_promptdata, get_dag_promptfiles, load_models
    from promptmap.executor.parser_initial import detect_used_promptdata
    from promptmap.llm import resolve_classify_call, resolve_llm_call, resolve_test_judge, try_load_client_module
    from promptmap.promptparams import EXAMPLE_PATH, PromptParamsError, build_case, load_baselines, load_cases, save_case, write_example
    from promptmap.rag import resolve_rag_call
    from promptmap.run_ids import record_run_ids
    from promptmap.secrets import MissingSecretsError
    from promptmap.tester import execute_tests, load_tests

    c, secrets = Console(highlight=not no_color), _secrets_or_exit(secret_flags)
    init_db_or_exit()
    try: tests = load_tests(map_dir); try_load_client_module(map_dir); all_models = load_models(map_dir)
    except (ValueError, FileNotFoundError) as exc: _fail(str(exc))

    use_client_blob_store(map_dir)
    try:
        llm_call, rag_call = resolve_llm_call(map_dir), resolve_rag_call(map_dir)
        judge, classify_call = judge or resolve_test_judge(map_dir), resolve_classify_call(map_dir)
        if os.path.isfile(os.path.join(map_dir, "global.prompt")) or os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(map_dir)), "global.prompt")):
            from promptmap.global_instruction import resolve_global_instruction
            global_instruction = resolve_global_instruction(map_dir)
        else: global_instruction = None
    except Exception as exc: _fail(str(exc), "Backend resolution error")

    dag_pd = list(dict.fromkeys([*get_dag_promptdata(all_models), *(k for src in tests.values() for k in detect_used_promptdata(src))]))
    dag_pf = get_dag_promptfiles(all_models)
    try:
        write_example(Path(EXAMPLE_PATH), dag_pd, dag_pf)
        if dag_pd or dag_pf: c.print(f"  [dim]promptparams example written → {EXAMPLE_PATH}[/dim]\n")
    except Exception: pass

    inline_data, inline_files = _parse_kv_flags(promptdata, "--promptdata", "KEY=VALUE"), _parse_kv_flags(promptfiles, "--promptfile", "NAME=PATH")
    inline = bool(inline_data or inline_files)
    if save_case_name is not None and not inline: _fail("--save-case requires at least one --promptdata or --promptfile to record as a new case.")
    if extends and not inline: _fail("--extends applies to inline --promptdata/--promptfile params.")

    promptparams_paths = promptparams_paths or (map_dir,)
    inline_spec = {"promptdata": inline_data, "promptfiles": inline_files, **({"extends": list(extends)} if extends else {})}
    try:
        if inline: cases = [build_case(save_case_name or "inline", inline_spec, load_baselines(promptparams_paths, all_models), where="inline params")]
        elif check_latest: cases = []
        else: cases = _filter_cases(load_cases(promptparams_paths, all_models), case_filters)
    except PromptParamsError as exc: _fail(str(exc), "promptparams error")

    if case_filters and not cases and not inline and not check_latest: _fail(f"no promptparams case matches {', '.join(case_filters)}.")
    if not tests and not any(case.expect for case in cases):
        c.print(f"[yellow]No tests found.[/yellow] Create *.testprompt files in '{map_dir}' or add expect to YAML cases."); return

    if not cases:
        if run_id:
            with db.get_conn() as conn: target_run = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if not target_run: _fail(f"Run '{run_id}' not found.")
        else:
            if (target_run := db.get_latest_successful_run()) is None: _fail("No previous successful run found.\nRun promptmap run first, then promptmap test.")
        model_outputs = db.get_model_outputs_from_run(target_run["run_id"], list(all_models))
        pretty_print.print_test_header(c, map_dir, tests, target_run)
        test_results: list = []
        on_start, on_done = pretty_print.make_test_callbacks(c, test_results, total=len(tests))
        with db.transaction():
            execute_tests(run_id=target_run["run_id"], tests=tests, model_outputs=model_outputs, storage_backend=db, on_test_start=on_start, on_test_done=on_done, llm_call=llm_call, judge=judge, classify_call=classify_call, secrets=secrets)
        pretty_print.print_test_summary(c, test_results, target_run)
        if any(r.status in ("fail", "error") for r in test_results): sys.exit(1)
        return

    c.print("  promptparams : [dim]inline --promptdata/--promptfile[/dim] (1 case)\n" if inline else f"  promptparams : {len(cases)} case{'s' if len(cases) != 1 else ''}\n")
    try: build_dag(all_models)
    except (CyclicDependencyError, UnknownModelError) as exc: _fail(str(exc), "Dependency error")

    ordered_models, git_sha, all_test_results, any_run_errors = list(all_models.values()), _git_sha(), [], False
    for idx, case in enumerate(cases, 1):
        c.rule(f"[bold]Case {idx}/{len(cases)}[/bold] — {case.name}")
        if (inputs := [f"{k}={v}" for k, v in case.promptdata.items()] + [f"{k}={v}" for k, v in case.promptfiles.items()]):
            c.print(f"  [dim]{_truncate(', '.join(inputs))}[/dim]")
        if (unknown := sorted(set(case.given) - set(all_models))): _fail(f"case '{case.name}' gives {', '.join(unknown)}, which is not a model.")
        if (unknown_exp := sorted(set(case.expect) - set(all_models))): _fail(f"case '{case.name}' expects unknown model(s): {', '.join(unknown_exp)}")
        if case.given: c.print(f"  [dim]given: {', '.join(case.given)}[/dim]")

        case_models = models_for_case(ordered_models, case.given)
        on_m_start, on_m_done = pretty_print.make_run_callbacks(c, [], total=len(case_models))
        with db.transaction():
            row_run_id = db.create_run(model_count=len(case_models), git_sha=git_sha)
            record_run_ids(db, row_run_id, all_models.values(), case_models, map_dir=map_dir, global_instruction=global_instruction, promptdata=case.promptdata, promptfiles=case.promptfiles)
            try:
                run_results = execute_run_sync_or_async(run_id=row_run_id, ordered_models=case_models, preloaded_outputs=case.given or None, storage_backend=db, on_model_start=on_m_start, on_model_done=on_m_done, llm_call=llm_call, rag_call=rag_call, promptdata=case.promptdata or None, promptfiles=case.promptfiles or None, global_instruction=global_instruction, secrets=secrets)
            except MissingSecretsError as exc: db.finish_run(row_run_id, "error"); _fail(str(exc), "Configuration error")
            run_errors = sum(r.status == "error" for r in run_results)
            any_run_errors = any_run_errors or bool(run_errors)
            db.finish_run(row_run_id, "success" if not run_errors else "partial")
            model_outputs = {**case.given, **{r.model_name: r.llm_output for r in run_results if r.status == "success" and r.llm_output}}
            row_tests: list = []
            on_start, on_done = pretty_print.make_test_callbacks(c, row_tests, total=len(tests) + len(case.expect))
            execute_tests(run_id=row_run_id, tests=tests, model_outputs=model_outputs, storage_backend=db, on_test_start=on_start, on_test_done=on_done, llm_call=llm_call, promptdata=case.promptdata or None, promptfiles=case.promptfiles or None, param_label=case.name, expect=case.expect, secrets=secrets, judge=judge, classify_call=classify_call)
        all_test_results.extend(row_tests)
        passed, failed_row = sum(r.status == "pass" for r in row_tests), sum(r.status in ("fail", "error") for r in row_tests)
        c.print(f"  [{'red' if failed_row else 'green'}]{passed}/{len(row_tests)} passed[/{'red' if failed_row else 'green'}]\n")

    total_passed, total_failed = sum(r.status == "pass" for r in all_test_results), sum(r.status in ("fail", "error") for r in all_test_results)
    c.rule("[bold]Overall[/bold]")
    col = "red" if total_failed else "green"
    c.print(f"  [{col}]{total_passed}/{len(all_test_results)} passed across {len(cases)} case{'s' if len(cases) != 1 else ''}[/{col}]")
    if save_case_name is not None:
        try: saved = save_case(map_dir, save_case_name, inline_data, inline_files, extends=list(extends) or None)
        except PromptParamsError as exc: _fail(str(exc))
        c.print(f"  [dim]saved case '{save_case_name}' → {saved}[/dim]")
    if total_failed or any_run_errors: sys.exit(1)


def register_command(main) -> None:
    import click
    @main.command("test", short_help="Run test prompts against model outputs.")
    @click.option("--map-dir", default="map", show_default=True)
    @click.option("--run-id", default=None)
    @click.option("--no-color", is_flag=True, default=False)
    @click.option("--promptparams", "promptparams_paths", multiple=True, metavar="PATH")
    @click.option("--case", "case_filters", multiple=True, metavar="NAME")
    @click.option("--check-latest", is_flag=True, default=False)
    @click.option("--promptdata", "promptdata", multiple=True, metavar="KEY=VALUE")
    @click.option("--promptfile", "promptfiles", multiple=True, metavar="NAME=PATH")
    @click.option("--extends", "extends", multiple=True, metavar="BASELINE")
    @click.option("--save-case", "save_case_name", default=None, metavar="NAME")
    @click.option("--secret", "secret_flags", multiple=True, metavar="NAME=VALUE")
    @click.option("--judge", type=click.Choice(["llm", "classifier"]), default=None)
    def test(**kw) -> None: _run_test(**kw)


def _filter_cases(cases: list, patterns: tuple[str, ...]) -> list:
    if not patterns: return cases
    from fnmatch import fnmatchcase
    low = [p.lower() for p in patterns]
    return [c for c in cases if any(fnmatchcase(c.name.lower(), p) for p in low)]


def models_for_case(ordered_models: list, given: dict) -> list:
    if not given: return list(ordered_models)
    children: dict[str, list[str]] = {m.name: [] for m in ordered_models}
    for m in ordered_models:
        for dep in m.depends_on: children.setdefault(dep, []).append(m.name)
    kept: dict[str, bool] = {}
    def keep(name: str) -> bool:
        if name not in kept:
            kept[name] = False
            kept[name] = name not in given and (not children.get(name) or any(keep(ch) for ch in children[name]))
        return kept[name]
    return [m for m in ordered_models if keep(m.name)]


def _truncate(text: str, limit: int = 160) -> str: return text if len(text) <= limit else text[:limit - 1] + "…"
