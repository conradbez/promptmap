"""``pm-t3``: the command line over :class:`~promptmap_t3.coordinator.Coordinator`."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Callable

import click

from . import __version__
from .coordinator import Coordinator
from .definitions import DefinitionError, load_project
from .state import LockedError
from .t3_client import CliAdapter, T3Adapter, T3Error

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "agency-pivot"

# Tests swap this for a fake T3.
ADAPTER_FACTORY: Callable[[Path, str | None], T3Adapter] = lambda root, binary: CliAdapter(
    binary=binary, cwd=root, runs_dir=root / ".promptmap" / "t3" / "runs"
)

STATE_STYLE = {
    "current": "green", "stale": "yellow", "pending": "yellow", "unbuilt": "yellow", "running": "cyan",
    "needs_input": "magenta", "blocked": "red", "failed": "red", "uncertain": "red", "retired": "bright_black",
}


def _coord(ctx: click.Context) -> Coordinator:
    root = ctx.obj["root"]
    try:
        return Coordinator(root, ADAPTER_FACTORY(root, ctx.obj["t3_bin"]), log=lambda s: click.echo(f"  {s}"))
    except DefinitionError as e:
        raise click.ClickException("invalid definitions:\n  - " + "\n  - ".join(e.problems))


def _state(s: str) -> str:
    return click.style(s, fg=STATE_STYLE.get(s, None))


def _out(ctx: click.Context, data, text: Callable[[], None]) -> None:
    if ctx.obj["json"]:
        click.echo(json.dumps(data, indent=2, default=str))
    else:
        text()


@click.group()
@click.version_option(__version__, prog_name="pm-t3")
@click.option("--project", "-C", "root", type=click.Path(file_okay=False, path_type=Path), default=".",
              help="Folder holding promptmap-t3.yml.")
@click.option("--t3-bin", default=None, help="Path to the t3 CLI (default: on PATH, else ~/.t3/bin/t3).")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output.")
@click.pass_context
def main(ctx: click.Context, root: Path, t3_bin: str | None, as_json: bool) -> None:
    """Promptmap nodes as persistent T3 Code threads, with pinned decisions and incremental rebuilds."""
    ctx.obj = {"root": root.resolve(), "t3_bin": t3_bin, "json": as_json}


@main.command()
@click.argument("dest", type=click.Path(file_okay=False, path_type=Path))
def init(dest: Path) -> None:
    """Copy the six-node demonstration map (agency pivot) into DEST."""
    if dest.exists() and any(dest.iterdir()):
        raise click.ClickException(f"{dest} is not empty")
    shutil.copytree(EXAMPLE, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".promptmap", "__pycache__"))
    click.echo(f"Created {dest}. Next: edit {dest}/promptmap-t3.yml (t3.project, model), then `pm-t3 -C {dest} doctor`.")


@main.command()
@click.pass_context
def validate(ctx: click.Context) -> None:
    """Check the definitions offline (cycles, missing nodes, duplicate ids, schemas)."""
    try:
        p = load_project(ctx.obj["root"])
    except DefinitionError as e:
        raise click.ClickException("invalid definitions:\n  - " + "\n  - ".join(e.problems))
    click.echo(f"OK: {len(p.order)} active nodes, {len(p.decisions)} decisions. Order: {' -> '.join(p.order)}")


@main.command()
@click.pass_context
def doctor(ctx: click.Context) -> None:
    """Check T3 is reachable and offers what pm-t3 needs. Launches no agent."""
    c = _coord(ctx)
    try:
        info = c.adapter.check(c.project.t3_project)
    except T3Error as e:
        raise click.ClickException(str(e))
    _out(ctx, info, lambda: click.echo(f"OK: {info['version']} via {info['adapter']}; project {c.project.t3_project!r} "
                                          f"reachable; capabilities: {', '.join(k for k, v in info['capabilities'].items() if v)}"))


@main.command()
@click.option("--offline", is_flag=True, help="Do not read T3 (thread state shown as last known).")
@click.pass_context
def status(ctx: click.Context, offline: bool) -> None:
    """Node states, rebuild reasons, decisions, feedback and thread links."""
    c = _coord(ctx)
    rows = c.status(offline=offline)

    def text() -> None:
        for r in rows:
            head = f"{_state(r['state']):<20} {r['id']:<20} {r['label']}"
            if r["freshness"] == "unknown":
                head += click.style("  freshness unknown", fg="red")
            click.echo(head)
            for k in ("reasons", "blockers"):
                if r[k]:
                    click.echo(f"    {k}: {'; '.join(r[k])}")
            for cf in r["conflicts"]:
                click.echo(click.style(f"    conflict: {cf['decision_id']} \"{cf['decision']}\" vs {cf['requirement_source']}", fg="red"))
            active = [d for d in r["decisions"] if d["status"] == "active"]
            for d in active:
                click.echo(f"    pinned {d['id']}: {d['text']}")
            unpinned = [m for m in r["messages"] if not m["pinned_as"] and not m["acknowledged_by"]]
            if unpinned:
                click.echo(f"    {len(unpinned)} new message(s) from T3 (see `pm-t3 messages {r['id']}`)")
            pend = [f for f in r["feedback"] if f["status"] == "pending"]
            for f in pend:
                click.echo(click.style(f"    feedback {f['id']} from {f['source_node']}: {f['proposal']}", fg="magenta"))
            if r["link"]:
                click.echo(f"    open in T3: {r['link']}")
    _out(ctx, rows, text)


@main.command()
@click.option("--offline", is_flag=True)
@click.pass_context
def preview(ctx: click.Context, offline: bool) -> None:
    """What a build would do, and why. Makes no model calls."""
    c = _coord(ctx)
    rows = c.preview(offline=offline)

    def text() -> None:
        for r in rows:
            line = f"{_state(r.state):<20} {r.node_id:<20}"
            if r.state == "current":
                line += " reuse"
            elif r.direct:
                line += " changed: " + ", ".join(r.direct)
            if r.affected_by:
                line += f"  (potentially affected by {', '.join(r.affected_by)}; runs only if its inputs change)"
            click.echo(line)
            for b in r.blockers:
                click.echo(f"    {b}")
            for cf in r.conflicts:
                click.echo(click.style(f"    conflict: {cf['decision_id']} \"{cf['decision']}\" vs {cf['requirement_source']}: …{cf['excerpt']}…", fg="red"))
    _out(ctx, [r.as_dict() for r in rows], text)


def _report(ctx: click.Context, rep) -> None:
    def text() -> None:
        click.echo(f"{rep.calls} agent call(s)." + (" Stopped." if rep.stopped else ""))
    _out(ctx, rep.as_dict(), text)
    if any(v in ("failed", "blocked", "uncertain", "superseded", "needs_input") for v in rep.outcomes.values()):
        ctx.exit(1)


@main.command()
@click.option("--node", "nodes", multiple=True, help="Build only these nodes (their producers must be current).")
@click.option("--timeout", default=1800.0, show_default=True, help="Seconds to wait for one agent run.")
@click.pass_context
def build(ctx: click.Context, nodes: tuple[str, ...], timeout: float) -> None:
    """Run one round in dependency order; unchanged nodes are reused."""
    c = _coord(ctx)
    c.run_timeout = timeout
    try:
        rep = c.build(only=set(nodes) or None)
    except LockedError as e:
        raise click.ClickException(str(e))
    _report(ctx, rep)


@main.command()
@click.argument("nodes", nargs=-1, required=True)
@click.pass_context
def retry(ctx: click.Context, nodes: tuple[str, ...]) -> None:
    """Explicitly retry failed or blocked NODES (a bounded, linked new attempt)."""
    c = _coord(ctx)
    try:
        rep = c.build(retry=set(nodes))
    except LockedError as e:
        raise click.ClickException(str(e))
    _report(ctx, rep)


@main.command()
@click.pass_context
def stop(ctx: click.Context) -> None:
    """Stop the running build after its current node. Does not touch T3 turns or files."""
    c = _coord(ctx)
    c.request_stop()
    click.echo("Stop requested: no new node will be dispatched. The current agent turn (if any) is left to finish in T3.")


@main.command()
@click.pass_context
def recover(ctx: click.Context) -> None:
    """Reconcile interrupted executions with T3. Never sends new work."""
    c = _coord(ctx)
    c.state.acquire_lock()
    try:
        res = c.recover()
    finally:
        c.state.release_lock()
    _out(ctx, res, lambda: [click.echo(f"{e}: {s}") for e, s in res] or click.echo("nothing to recover"))


@main.command()
@click.argument("execution")
@click.option("--not-delivered", "how", flag_value="not-delivered", help="You checked T3: the message never arrived.")
@click.option("--abandon", "how", flag_value="abandon", help="Give up on it (it may have run; check the thread).")
@click.pass_context
def resolve(ctx: click.Context, execution: str, how: str | None) -> None:
    """Decide an execution whose delivery is uncertain."""
    if not how:
        raise click.UsageError("pass --not-delivered or --abandon")
    c = _coord(ctx)
    try:
        c.resolve(execution, how)
    except ValueError as e:
        raise click.ClickException(str(e))
    click.echo(f"{execution}: {how}")


@main.command()
@click.option("--accept-reset", "reset_node", default=None, help="Accept a rewound/reset conversation for this node.")
@click.pass_context
def reconcile(ctx: click.Context, reset_node: str | None) -> None:
    """Import new user messages and model changes from T3 now."""
    c = _coord(ctx)
    if reset_node:
        c.accept_reset(reset_node)
    threads = c.refresh()
    for n, t in threads.items():
        bits = []
        if not t.ok:
            bits.append(f"unreachable: {t.error}")
        if t.imported:
            bits.append(f"{len(t.imported)} new message(s)")
        if t.model_changed:
            bits.append("model changed")
        if t.foreign_active:
            bits.append("user turn running")
        if t.reset:
            bits.append("history reset: needs --accept-reset")
        click.echo(f"{n}: {', '.join(bits) or 'up to date'}")


@main.command()
@click.argument("node")
@click.pass_context
def messages(ctx: click.Context, node: str) -> None:
    """Messages you wrote in NODE's T3 thread (pin one with `pm-t3 pin NODE --message ID`)."""
    c = _coord(ctx)
    c.refresh()
    rows = [dict(m) for m in c.state.messages(node)]

    def text() -> None:
        for m in rows:
            flag = f"pinned as {m['pinned_as']}" if m["pinned_as"] else ("used" if m["acknowledged_by"] else "new")
            click.echo(f"{m['id']}  [{flag}]\n    {m['text']}")
    _out(ctx, rows, text)


def _checks(forbid: tuple[str, ...], require: tuple[str, ...], run: tuple[str, ...]) -> list[dict]:
    out = []
    for i, f in enumerate(forbid):
        key, _, rx = f.partition("=")
        out.append({"name": f"forbid-{key}-{i + 1}", "predicate": {"output": key, "not_matches": rx}})
    for i, f in enumerate(require):
        key, _, rx = f.partition("=")
        out.append({"name": f"require-{key}-{i + 1}", "predicate": {"output": key, "matches": rx}})
    for i, cmd in enumerate(run):
        out.append({"name": f"run-{i + 1}", "run": cmd})
    return out


@main.command()
@click.argument("node")
@click.argument("text", required=False)
@click.option("--message", "message_id", help="Pin a message imported from the node's T3 thread (keeps its wording).")
@click.option("--conflicts-with", multiple=True, help="Regex: a requirement or input matching it conflicts with this decision.")
@click.option("--forbid", multiple=True, metavar="OUTPUT=REGEX", help="Landmark: OUTPUT must not match REGEX.")
@click.option("--require", multiple=True, metavar="OUTPUT=REGEX", help="Landmark: OUTPUT must match REGEX.")
@click.option("--check-run", multiple=True, metavar="CMD", help="Landmark: a local command that must exit 0.")
@click.pass_context
def pin(ctx, node, text, message_id, conflicts_with, forbid, require, check_run) -> None:
    """Pin a durable decision on NODE (verbatim TEXT, or --message ID)."""
    c = _coord(ctx)
    if message_id:
        c.refresh()
    try:
        d = c.pin(node, text, message_id=message_id, conflicts_with=list(conflicts_with),
                  checks=_checks(forbid, require, check_run))
    except (ValueError, DefinitionError) as e:
        raise click.ClickException(str(e))
    click.echo(f"Pinned {d.id} on {node}: {d.text}")


@main.command()
@click.argument("decision")
@click.argument("text")
@click.option("--keep-checks", is_flag=True, help="Carry the old decision's landmark checks over.")
@click.pass_context
def supersede(ctx, decision, text, keep_checks) -> None:
    """Replace DECISION with TEXT (the old one is kept, marked superseded)."""
    c = _coord(ctx)
    try:
        d = c.supersede(decision, text, keep_checks=keep_checks)
    except ValueError as e:
        raise click.ClickException(str(e))
    click.echo(f"{decision} superseded by {d.id}: {d.text}")


@main.command("retire-decision")
@click.argument("decision")
@click.pass_context
def retire_decision(ctx, decision) -> None:
    """Stop applying DECISION (kept on file as retired)."""
    c = _coord(ctx)
    try:
        c.retire_decision(decision)
    except ValueError as e:
        raise click.ClickException(str(e))
    click.echo(f"{decision} retired")


@main.command()
@click.option("--all", "show_all", is_flag=True, help="Include accepted and rejected feedback.")
@click.pass_context
def feedback(ctx, show_all) -> None:
    """Feedback children sent to their producers."""
    c = _coord(ctx)
    rows = [dict(f) for f in c.state.feedback(status=None if show_all else "pending")]
    _out(ctx, rows, lambda: [click.echo(f"{f['id']} [{f['status']}] {f['source_node']} -> {f['dest_node']}: "
                                        f"{f['proposal']}\n    evidence: {f['evidence']}") for f in rows]
         or click.echo("no pending feedback"))


@main.command()
@click.argument("feedback_id")
@click.pass_context
def accept(ctx, feedback_id) -> None:
    """Accept feedback: it joins its node's requirements from the next build."""
    c = _coord(ctx)
    try:
        c.decide_feedback(feedback_id, True)
    except (KeyError, ValueError) as e:
        raise click.ClickException(str(e))
    click.echo(f"{feedback_id} accepted; applies on the next build")


@main.command()
@click.argument("feedback_id")
@click.pass_context
def reject(ctx, feedback_id) -> None:
    """Reject feedback (kept on record)."""
    c = _coord(ctx)
    try:
        c.decide_feedback(feedback_id, False)
    except (KeyError, ValueError) as e:
        raise click.ClickException(str(e))
    click.echo(f"{feedback_id} rejected")


@main.command("open")
@click.argument("node")
@click.pass_context
def open_(ctx, node) -> None:
    """Print NODE's T3 thread link (as T3 returned it)."""
    c = _coord(ctx)
    b = c.state.binding(node)
    if b is None:
        raise click.ClickException(f"{node} has no thread yet; it gets one on its first build")
    click.echo(b["link"] or b["thread_id"])


@main.command()
@click.option("--port", default=8765, show_default=True)
@click.option("--no-browser", is_flag=True)
@click.pass_context
def ui(ctx, port, no_browser) -> None:
    """Local map view (127.0.0.1 only)."""
    from .ui import serve

    serve(ctx.obj["root"], lambda: ADAPTER_FACTORY(ctx.obj["root"], ctx.obj["t3_bin"]), port=port, open_browser=not no_browser)


if __name__ == "__main__":
    sys.exit(main())
