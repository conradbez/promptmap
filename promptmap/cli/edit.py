"""``promptmap edit`` — change promptdata, config() or template text from the CLI."""

from __future__ import annotations

import shlex, sys
import click
from promptmap.construct import Construct, construct_to_files, file_to_construct, parse_cli_value


def config_keys_for(construct: Construct, model: str) -> list[str]:
    from promptmap.executor.parser_initial import _BUILTIN_CONFIG_KEYS, _extra_config_keys
    from promptmap.model_types import get_model_kind
    kind = get_model_kind(str(construct.get_config(model).get("model_type", "")))
    return sorted(set(_BUILTIN_CONFIG_KEYS) | (set(kind.config_keys) if kind else set()) | _extra_config_keys)


def _split_pairs(pairs: tuple[str, ...], flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair: raise click.UsageError(f"{flag} must be KEY=VALUE, got: {pair!r}")
        k, _, v = pair.partition("=")
        out[k.strip()] = v
    return out


def _promptdata_keys(c: Construct) -> list[str]: return list(dict.fromkeys([*c.expected_promptdata(), *c.promptdata]))


def _edit_template_in_editor(c: Construct, model: str) -> None:
    f = c.models[model]
    if (edited := click.edit(f.source, extension=".prompt.jinja" if f.path.endswith(".prompt.jinja") else ".prompt", require_save=True)) is not None:
        f.source = edited


def register_command(main) -> None:
    @main.command("edit", short_help="Edit promptdata, a model's config() or its template.")
    @click.argument("model", required=False)
    @click.option("--map-dir", default="map", show_default=True)
    @click.option("--config", "--set", "config_pairs", multiple=True, metavar="KEY=VALUE")
    @click.option("--unset", "unset_keys", multiple=True, metavar="KEY")
    @click.option("--template-file", "template_file", type=click.File("r", encoding="utf-8"), default=None, metavar="PATH")
    @click.option("--template", "edit_template", is_flag=True)
    @click.option("--promptdata", "promptdata_pairs", multiple=True, metavar="KEY=VALUE")
    @click.option("-i", "--interactive", is_flag=True)
    def edit(model, map_dir, config_pairs, unset_keys, template_file, edit_template, promptdata_pairs, interactive) -> None:
        """Edit the project, then write changed files back."""
        from promptmap.llm import try_load_client_module
        try: try_load_client_module(map_dir); c = file_to_construct(".", map_dir)
        except ValueError as exc: click.echo(f"Error: {exc}", err=True); sys.exit(1)
        if model is not None and model not in c.models:
            click.echo(f"Error: no model named '{model}'. Models: {', '.join(sorted(c.models))}", err=True); sys.exit(1)
        if model is None and (config_pairs or unset_keys or edit_template or template_file):
            raise click.UsageError("--config, --unset, --template and --template-file need a MODEL.")

        flagged = bool(config_pairs or unset_keys or edit_template or template_file or promptdata_pairs)
        expected = set(c.expected_promptdata())
        for k, v in _split_pairs(promptdata_pairs, "--promptdata").items():
            if k not in expected: click.echo(f"note: no model reads promptdata('{k}').", err=True)
            c.promptdata[k] = v

        if model is not None:
            known = set(config_keys_for(c, model))
            changes = {**{k: parse_cli_value(v) for k, v in _split_pairs(config_pairs, "--config").items()}, **{k: None for k in unset_keys}}
            for k in changes:
                if k not in known: click.echo(f"note: '{k}' is not a config() key promptmap acts on for '{model}'. Known keys: {', '.join(sorted(known))}", err=True)
            if changes: c.set_config(model, **changes)
            if template_file is not None: c.models[model].source = template_file.read()
            if edit_template: _edit_template_in_editor(c, model)

        if not flagged:
            if not interactive:
                if model is None:
                    keys = _promptdata_keys(c)
                    click.echo("promptdata (promptdata.yml):")
                    for l in ([f"  {k} = {c.promptdata.get(k, '')!r}" for k in keys] or ["  (no promptdata() keys in this map)"]): click.echo(l)
                    click.echo("Models:")
                    for n, f in c.models.items(): click.echo(f"  {n}  ({c.map_dir}/{f.path})")
                    click.echo(f"\nuse\n    promptmap edit --promptdata {keys[0] if keys else 'KEY'}=VALUE\n    promptmap edit MODEL                  (show a model's config() and how to change it)")
                else:
                    from promptmap.executor.parser_initial import detect_used_promptdata
                    f, cur = c.models[model], c.get_config(model)
                    click.echo(f"config() of '{model}':  ({c.map_dir}/{f.path})")
                    for l in ([f"  {k} = {v!r}" for k, v in cur.items()] or ["  (no config() call)"]): click.echo(l)
                    click.echo(f"Known keys: {', '.join(config_keys_for(c, model))}")
                    if (reads := detect_used_promptdata(f.source)): click.echo("Reads promptdata: " + ", ".join(f"{k}={c.promptdata.get(k, '')!r}" for k in reads))
                    m = shlex.quote(model)
                    click.echo(f'\nuse\n    promptmap edit {m} --config KEY=VALUE        (VALUE is JSON if it parses: true, 3, ["a"])\n    promptmap edit {m} --unset KEY\n    promptmap edit {m} --template-file PATH      (\'-\' reads stdin)')
                    if reads: click.echo(f"    promptmap edit --promptdata {reads[0]}=VALUE")
                return
            if model is None:
                if not (keys := _promptdata_keys(c)): click.echo("No promptdata() keys in this map.")
                else:
                    click.echo("promptdata (Enter keeps the current value, '-' clears it):")
                    for k in keys:
                        cur = c.promptdata.get(k, "")
                        val = click.prompt(f"  {k}", default=cur, show_default=bool(cur))
                        c.promptdata[k] = "" if val == "-" else val
            else:
                known, cur = config_keys_for(c, model), c.get_config(model)
                click.echo(f"config() of '{model}':")
                for k, v in cur.items(): click.echo(f"  {k} = {v!r}")
                click.echo(f"Known keys: {', '.join(known)}")
                while (key := click.prompt("Key to set (Enter to finish)", default="", show_default=False).strip()):
                    if key not in known: click.echo(f"  note: '{key}' is not a key promptmap acts on for this model.")
                    d = cur.get(key)
                    raw = click.prompt(f"  {key} ('-' removes)", default="" if d is None else str(d), show_default=d is not None)
                    c.set_config(model, **{key: None if raw == "-" else parse_cli_value(raw)})
                    cur = c.get_config(model)
                if click.confirm("Edit the template text?", default=False): _edit_template_in_editor(c, model)

        changed = construct_to_files(c)
        for p in changed: click.echo(f"  wrote  {p}")
        if not changed: click.echo("  no changes")
