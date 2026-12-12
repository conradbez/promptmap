"""Lightweight ANSI console and display helpers for the promptmap CLI (no rich/executor import)."""

from __future__ import annotations

import re, sys
from typing import Any, Callable


def __getattr__(name: str):
    if name == "Path":
        from pathlib import Path
        globals()["Path"] = Path
        return Path
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


CACHE_LABELS: dict[str, tuple[str, str]] = {
    "cache": ("cached", "cyan"), "cache_check": ("reused · cache_check", "cyan"),
    "hit": ("hit · change re-applied", "cyan"), "replay": ("replay · re-applied + verified", "cyan"),
    "merged": ("merged · re-applied + merged", "cyan"), "warm": ("warm · continued previous run", "magenta"),
    "miss": ("miss · agent ran", "yellow"),
}
_ANSI = {"bold": "\x1b[1m", "dim": "\x1b[2m", "red": "\x1b[31m", "green": "\x1b[32m", "yellow": "\x1b[33m", "cyan": "\x1b[36m", "magenta": "\x1b[35m", "grey50": "\x1b[90m", "bold cyan": "\x1b[1;36m", "bold red": "\x1b[1;31m", "bold yellow": "\x1b[1;33m"}
_TAG_RE = re.compile(r"(?<!\\)\[(/?[a-z0-9 ]+)\]")
_STATUS_STYLES = {"success": "green", "error": "red", "partial": "yellow", "running": "cyan"}


def escape(text: str) -> str: return text.replace("[", r"\[")


def _render_markup(text: str, color: bool) -> str:
    def repl(m: re.Match) -> str:
        t = m.group(1)
        if t.startswith("/"): return "\x1b[0m" if color else ""
        return (_ANSI[t] if color else "") if t in _ANSI else m.group(0)
    return _TAG_RE.sub(repl, text).replace(r"\[", "[")


class Console:
    def __init__(self, *, stderr: bool = False, highlight: bool = True, style: str = "", soft_wrap: bool = True, file=None) -> None:
        self._file, self._stderr, self._highlight, self._style = file, stderr, highlight, style

    @property
    def file(self): return self._file if self._file is not None else (sys.stderr if self._stderr else sys.stdout)
    @property
    def is_terminal(self) -> bool: return hasattr(f := self.file, "isatty") and f.isatty()

    def print(self, text: object = "", *, end: str = "\n", markup: bool = True, highlight: bool = True, soft_wrap: bool = True) -> None:
        s, color = str(text), self._highlight and self.is_terminal
        if markup: s = _render_markup(s, color)
        if self._style and color and self._style in _ANSI: s = f"{_ANSI[self._style]}{s}\x1b[0m"
        f = self.file; f.write(s + end); f.flush()

    def rule(self, title: str = "") -> None:
        if not title: self.print("─" * 60, markup=False); return
        pad = max(2, (58 - len(_render_markup(title, False))) // 2)
        self.print(f"{'─' * pad} {title} {'─' * pad}")


console, err_console = Console(), Console(stderr=True, style="bold red")


def format_duration(ms: float | int | None) -> str:
    ms = max(float(ms or 0), 0.0)
    if int(ms + 0.5) < 1000: return f"{int(ms + 0.5)} ms"
    s = int(ms / 1000 + 0.5)
    return f"{s} s" if s < 60 else f"{int(ms / 60_000 + 0.5)} min"


def print_run_header(c, run_id: str, ordered: list, select: tuple[str, ...], git_sha: str | None) -> None:
    c.rule("[bold cyan]promptmap run[/bold cyan]")
    c.print(f"  Run ID   : [dim]{run_id}[/dim]\n  Models   : {len(ordered)}" + (f"  [dim](select: {sorted(select)})[/dim]" if select else "") + (f"\n  Git SHA  : [dim]{git_sha}[/dim]" if git_sha else "") + "\n")


def step_bar(step: int, total: int, width: int = 20) -> str:
    sq = lambda d, t: " ".join(["[bold]■[/bold]"] * d + ["[grey50]■[/grey50]"] * t)
    if total <= 0: return f"{sq(min(step, width), 0)} [dim]{step} steps[/dim]"
    blocks = min(total, width)
    filled = min(blocks, round(step * blocks / total))
    return f"{sq(filled, blocks - filled)} [dim]{step}/{total}[/dim]"


def cache_label(cache: str) -> str:
    return "" if not cache else " [dim]·[/dim] " + ", ".join(f"[{col}]{txt}[/{col}]" for v in cache.split(", ") for txt, col in [CACHE_LABELS.get(v, (v, "cyan"))])


def make_run_callbacks(c, results: list, total: int) -> tuple[Callable[[str], None], Callable[[Any], None]]:
    from promptmap.model_types import progress_listener
    running, bars, shown = {}, {}, [False]

    def clear() -> None:
        if shown[0]: f = getattr(c, "file", sys.stdout); f.write("\r\x1b[2K"); f.flush(); shown[0] = False

    def draw() -> None:
        clear()
        if c.is_terminal and running:
            c.print(f"  [dim]running:[/dim] {' [dim]·[/dim] '.join(f'[bold]{n}[/bold]' + (' ' + b if b else '') for n, b in running.items())} ", end="")
            shown[0] = True

    def on_start(name: str) -> None: running[name] = ""; draw()

    def on_progress(name: str, step: int, limit: int) -> None:
        bars[name] = step_bar(step, limit)
        if name in running: running[name] = bars[name]; draw()

    def on_done(r) -> None:
        results.append(r); running.pop(r.model_name, None); bar = bars.pop(r.model_name, ""); clear()
        line = f"  [{len(results)}/{total}] [bold]{r.model_name}[/bold] … " + (f"{bar} " if bar and not c.is_terminal else "")
        if r.status == "success": c.print(f"{line}[green]OK[/green] [dim]({format_duration(r.execution_ms)})[/dim]{cache_label(getattr(r, 'cache', ''))}")
        elif r.status == "skipped": c.print(f"{line}[yellow]SKIPPED[/yellow]")
        else: c.print(f"{line}[red]ERROR[/red]\n    [dim]{r.error}[/dim]")
        draw()

    progress_listener.set(on_progress)
    return on_start, on_done


def print_run_summary(c, all_results: list, outputs_dir, written: list[str], run_id: str) -> None:
    s, e, sk = sum(r.status == "success" for r in all_results), sum(r.status == "error" for r in all_results), sum(r.status == "skipped" for r in all_results)
    c.print(); c.rule()
    rows = [("Done    :", f"[green]{s}[/green] succeeded")]
    if e: rows.append(("        :", f"[red]{e}[/red] errored"))
    if sk: rows.append(("        :", f"[yellow]{sk}[/yellow] skipped"))
    counts: dict[str, int] = {}
    for r in all_results:
        if r.status == "success":
            for v in (getattr(r, "cache", "") or "ran").split(", "): counts[v] = counts.get(v, 0) + 1
    if set(counts) - {"ran"}:
        order = ["ran", "cache", "cache_check", "hit", "replay", "merged", "warm", "miss"]
        rows.append(("Cache   :", " · ".join(f"{counts[v]} {v}" for v in sorted(counts, key=lambda v: (order.index(v) if v in order else len(order), v)))))
    used, saved = [r.spent_tokens for r in all_results if r.spent_tokens is not None], [r.cache_spent_tokens for r in all_results if r.cache_spent_tokens is not None]
    if used or saved: rows.append(("Tokens  :", f"{sum(used):,} used [dim]· {sum(saved):,} from cache[/dim]"))
    if written: rows.append(("Outputs :", f"[dim]{outputs_dir}/[/dim]  {', '.join(written)}"))
    from promptmap import db
    for k, v in [*rows, ("Run ID  :", f"[dim]{run_id}[/dim]"), ("DB      :", f"[dim]{db.db_path()}[/dim]")]:
        c.print(f"  {k} {v}")


def print_gates_header(c, gates: dict, first: list) -> None: c.print(f"  Gates    : {', '.join(sorted(gates))} [dim](run first, after {len(first)} upstream model{'s' if len(first) != 1 else ''})[/dim]\n")
def print_gates_done(c, gated, remaining: int) -> None:
    if gated.gates_passed and not gated.blocked: c.print(f"\n  [green]Gates passed[/green]" + (f" — running the remaining {remaining} model{'s' if remaining != 1 else ''}" if remaining else "") + "\n")


def print_gate_failure(c, gated) -> None:
    failed = [r.test_name for r in gated.gate_results if r.status != "pass"]
    c.print(f"  [red]Pipeline stopped[/red] — {escape(f'gate failed: {chr(44).join(failed)}' if failed else 'a model the gates read errored')}")
    if gated.blocked: c.print(f"  [dim]Not run: {', '.join(sorted(gated.blocked))}[/dim]")


def print_test_header(c, map_dir: str, tests: dict, target_run: dict) -> None:
    c.rule("[bold cyan]promptmap test[/bold cyan]")
    c.print(f"  Map dir    : [dim]{map_dir}[/dim]\n  Tests      : {len(tests)}\n  Using run  : [dim]{target_run['run_id']}[/dim]  ({target_run['run_date']})\n")


def make_test_callbacks(c, test_results: list, total: int) -> tuple[Callable[[str], None], Callable]:
    def on_start(name: str) -> None: c.print(f"  [{len(test_results) + 1}/{total}] [bold]{escape(name)}[/bold] … ", end="")
    def on_done(r) -> None:
        test_results.append(r)
        sc = f"P(yes)={r.score:.2f}, " if r.score is not None else ""
        if r.status == "pass": c.print(f"[green]PASS[/green] [dim]({sc}{format_duration(r.execution_ms)})[/dim]")
        elif r.status == "fail" and r.score is not None: c.print(f"[red]FAIL[/red] [dim]({sc}{format_duration(r.execution_ms)})[/dim]")
        elif r.status == "fail": c.print(f"[red]FAIL[/red]\n    {escape(r.error) if r.judge == 'assertion' else f'LLM returned: [dim]{r.llm_output!r}[/dim]'}")
        else: c.print(f"[red]ERROR[/red]\n    [dim]{r.error}[/dim]")
    return on_start, on_done


def print_test_summary(c, test_results: list, target_run: dict) -> None:
    p, f, e = sum(r.status == "pass" for r in test_results), sum(r.status == "fail" for r in test_results), sum(r.status == "error" for r in test_results)
    c.print(); c.rule(); c.print(f"  Passed  : [green]{p}[/green]")
    if f: c.print(f"  Failed  : [red]{f}[/red]")
    if e: c.print(f"  Errors  : [red]{e}[/red]")
    c.print(f"  Run ID  : [dim]{target_run['run_id']}[/dim]")


def _box_table(title: str, headers: list[str], rows: list[list[str]]) -> str:
    plain = lambda s: _render_markup(s, False)
    w = [max(len(h), *(len(plain(r[i])) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    sep = lambda l, m, r: l + m.join("─" * (n + 2) for n in w) + r
    row = lambda cells: "│ " + " │ ".join(c + " " * (w[i] - len(plain(c))) for i, c in enumerate(cells)) + " │"
    return "\n".join([title, sep("╭", "┬", "╮"), row(headers), sep("├", "┼", "┤"), *(row(r) for r in rows), sep("╰", "┴", "╯")])


def models_table(ordered: list) -> str:
    return _box_table("Prompt Models", ["#", "Model", "Depends on", "promptdata() used", "File"], [[str(i), f"[bold cyan]{m.name}[/bold cyan]", ", ".join(m.depends_on) or "[dim]—[/dim]", ", ".join(m.promptdata_used) or "[dim]—[/dim]", f"[dim]{m.path}[/dim]"] for i, m in enumerate(ordered, 1)])


def runs_table(rows: list) -> str:
    ts = lambda s: str(s)[:19].replace("T", " ") if s else "—"
    return _box_table("Recent Runs", ["Run ID", "Date", "Status", "Models", "Created at", "Completed at"], [[f"[dim]{r['run_id']}[/dim]", r["run_date"] or "—", f"[{_STATUS_STYLES[r['status']]}]{r['status']}[/{_STATUS_STYLES[r['status']]}]" if r["status"] in _STATUS_STYLES else r["status"], str(r["model_count"]), ts(r["created_at"]), ts(r["completed_at"])] for r in rows])
