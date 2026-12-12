"""Python API to edit, run, and inspect a promptmap workspace."""

from __future__ import annotations

import contextlib, json, os, re
from pathlib import Path
from typing import Any, Iterator

from promptmap.construct import Construct, SourceFile, construct_to_files, file_to_construct

_VALID_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")
_CONFIG_CALL = re.compile(r"\{\{-?\s*config\((?P<args>.*?)\)\s*-?\}\}\n?", re.DOTALL)
BUILTIN_JINJA = {
    "ref": "ref('name') — another node's output; makes this node depend on it. ref('name.key') picks a JSON key.",
    "promptdata": "promptdata('key') — a run-time value from promptdata.yml or --promptdata.",
    "config": "{{ config(key=value, ...) }} — node settings (model_type, model, each, inherit_coding_folder, ...).",
    "model": "model.name — this node's name.",
    "previous": "{{ previous }} — this node's last successful output (empty on first run). previous.output / previous.prompt.",
    "previous_of": "previous_of('name') — another node's last successful output from an earlier run (no dependency).",
    "each": "{{ each }} — current item when config(each='upstream') fans out over a list.",
    "was_skipped": "was_skipped('name') — true when that node was skipped in this run.",
    "skip_and_set_to_value": "{{ skip_and_set_to_value('text') }} — skip the LLM call and use 'text' as output.",
    "skip_this_and_downstream": "{{ skip_this_and_downstream() }} — skip this node and all dependents.",
    "return_list_RAG_results": "return_list_RAG_results(query) — results from the project's rag.py.",
}


class WorkspaceError(ValueError): """An edit that cannot be made as asked."""


def split_config(source: str) -> tuple[str, str]:
    m = _CONFIG_CALL.search(source)
    return (m.group(0), source[:m.start()] + source[m.end():]) if m else ("", source)


@contextlib.contextmanager
def _chdir(path: Path) -> Iterator[None]:
    old = Path.cwd()
    os.chdir(path)
    try: yield
    finally: os.chdir(old)


class Workspace:
    def __init__(self, root: str | Path = ".", map_dir: str = "map", code_dir: str | Path = "src") -> None:
        self.root, self.map_dir, self.code_dir = Path(root).resolve(), map_dir, (Path(root).resolve() / code_dir).resolve()

    def construct(self) -> Construct:
        from promptmap.llm import try_load_client_module
        try_load_client_module(str(self.root / self.map_dir))
        return file_to_construct(self.root, self.map_dir)

    def nodes(self, prefix: str | None = None) -> list[dict[str, Any]]:
        c = self.construct()
        specs, want = c.specs() if c.models else {}, (prefix or "").rstrip("*")
        return [{"name": n, "path": f.path, "model_type": (specs[n].model_type if n in specs else "") or "llm", "depends_on": sorted(specs[n].depends_on) if n in specs else []} for n, f in sorted(c.models.items(), key=lambda kv: kv[1].path) if not want or f.path.startswith(want)]

    def source(self, name: str) -> str: return self.construct()._model(name).source

    def output(self, name: str, run_id: str | None = None) -> str | None:
        if (row := self._storage().get_latest_output(name, run_id)) is None: return None
        from promptmap.files import _TEXT_ESCAPE_PREFIX, ENVELOPE_PREFIX
        text = row["llm_output_validated"] or row["llm_output"] or ""
        if text.startswith(_TEXT_ESCAPE_PREFIX): return text[len(_TEXT_ESCAPE_PREFIX):]
        if text.startswith(ENVELOPE_PREFIX): text = text[len(ENVELOPE_PREFIX):]
        try: val = json.loads(text)
        except ValueError: return text
        if isinstance(val, dict) and "changes" in val and "result" in val:
            return json.dumps({"output": val.get("output", ""), "changed_files": sorted(val.get("changes") or {}), "deleted": val.get("deleted") or [], "cache": val.get("cache"), "project": val.get("project")}, indent=2, default=str)
        return text

    def chat_history(self, name: str) -> list[dict]:
        from promptmap import get_chat
        return get_chat(name, storage_backend=self._storage())

    def jinja_functions(self) -> dict[str, str]:
        from promptmap.llm import try_load_client_module
        from promptmap.template_functions import get_template_function, known_template_functions, load_project_file
        try_load_client_module(str(self.root / self.map_dir))
        with contextlib.suppress(Exception): load_project_file(str(self.root / self.map_dir))
        out = dict(BUILTIN_JINJA)
        for name in sorted(known_template_functions()):
            doc = (getattr(get_template_function(name), "__doc__", None) or "").strip().split("\n\n")[0]
            out[name] = " ".join(doc.split()) or "(registered template function; no docstring)"
        return out

    def add_node(self, name: str, body: str, config: dict[str, Any] | None = None, folder: str = "", tag: str | None = None) -> Path:
        from promptmap.construct import write_config_call
        if not _VALID_NAME.match(name or ""): raise WorkspaceError(f"'{name}' is not a valid node name: use letters, digits, '_' and '-'.")
        c = self.construct()
        if name in c.models: raise WorkspaceError(f"A node named '{name}' already exists: {c.models[name].path}.")
        folder = folder.strip("/")
        if ".." in Path(folder).parts: raise WorkspaceError("folder must stay inside the map directory.")
        if tag is not None and not re.match(r"^[A-Za-z_][A-Za-z0-9_-]*$", tag): raise WorkspaceError(f"'{tag}' is not a valid tag: use letters, digits, '_' and '-'.")
        path = f"{folder}/{f'{name}.{tag}.prompt' if tag else f'{name}.prompt'}" if folder else (f"{name}.{tag}.prompt" if tag else f"{name}.prompt")
        c.models[name] = SourceFile(path, write_config_call(body.rstrip() + "\n", {k: v for k, v in (config or {}).items() if v is not None}))
        construct_to_files(c)
        return c.map_path / path

    def add_chat_node(self, name: str, request: str, chat_instruction: str | None = None, folder: str = "") -> Path:
        return self.add_node(name, request, {"model_type": "chat", "chat_instruction": chat_instruction}, folder)

    def add_coding_agent_node(self, name: str, task: str, inherit_coding_folder: str | None = None, folder: str = "", tag: str | None = None) -> Path:
        if inherit_coding_folder: self._require_coding_agent(inherit_coding_folder)
        return self.add_node(name, task, {"model_type": "coding_agent", "project": self._project_path(), "inherit_coding_folder": inherit_coding_folder}, folder, tag)

    def _project_path(self) -> str:
        rel = os.path.relpath(self.code_dir, self.root)
        return "." if rel == "." else Path(rel).as_posix()

    def set_body(self, name: str, body: str) -> None:
        c = self.construct()
        f = c._model(name)
        f.source = split_config(f.source)[0] + body.rstrip() + "\n"
        construct_to_files(c)

    def set_config(self, name: str, **values: Any) -> None:
        c = self.construct()
        c.set_config(name, **values)
        construct_to_files(c)

    def insert_jinja(self, name: str, jinja: str, position: str = "end") -> None:
        if position not in ("start", "end"): raise WorkspaceError("position must be 'start' or 'end'.")
        c = self.construct()
        f = c._model(name)
        call, body = split_config(f.source)
        f.source = call + (f"{jinja}\n{body}" if position == "start" else f"{body.rstrip()}\n\n{jinja}\n")
        from jinja2 import Environment, TemplateSyntaxError
        try: Environment().parse(f.source)
        except TemplateSyntaxError as exc: raise WorkspaceError(f"'{name}' would not parse as Jinja: {exc}") from None
        construct_to_files(c)

    def connect(self, upstream: str, downstream: str, as_folder: bool = False, label: str | None = None) -> str:
        c = self.construct()
        down = c._model(downstream)
        c._model(upstream)
        if upstream == downstream: raise WorkspaceError("A node cannot depend on itself.")
        if as_folder:
            if c.get_config(downstream).get("model_type") != "coding_agent": raise WorkspaceError(f"as_folder needs a coding_agent downstream; '{downstream}' is not one.")
            self._require_coding_agent(upstream, c)
            c.set_config(downstream, inherit_coding_folder=upstream)
            added = f'inherit_coding_folder="{upstream}"'
        else:
            target = f"{upstream}.output" if c.get_config(upstream).get("model_type") == "coding_agent" else upstream
            added = f"{label or f'Input from {upstream}'}:\n{{{{ ref('{target}') }}}}"
            call, body = split_config(down.source)
            down.source = f"{call}{body.rstrip()}\n\n{added}\n"
        from promptmap.executor.graph import CyclicDependencyError, build_dag
        try: build_dag(c.specs())
        except CyclicDependencyError as exc: raise WorkspaceError(f"That would make a cycle: {exc}") from None
        construct_to_files(c)
        return added

    def rename(self, old: str, new: str) -> None:
        from promptmap.rename import RenameError, apply_rename, plan_rename
        with _chdir(self.root):
            try: plan = plan_rename(self.map_dir, old, new)
            except RenameError as exc: raise WorkspaceError(str(exc)) from None
            storage = self._storage()
            if storage.model_has_results(new): raise WorkspaceError(f"The run database already has results for '{new}'.")
            apply_rename(plan)
            storage.rename_model(old, new, plan.retemplate)

    def run(self, select: list[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        import promptmap
        c = self.construct()
        kwargs.setdefault("promptdata", c.run_promptdata() or None)
        kwargs.setdefault("verbose", False)
        with _chdir(self.root):
            return promptmap.run(map_dir=self.map_dir, select=select or None, storage_backend=self._storage(), **kwargs)

    def chat(self, name: str, message: str, **kwargs: Any) -> Any:
        return self.run([name], chat_input={name: message}, **kwargs).get(name)

    def _storage(self):
        from promptmap.storage.sqlite import SQLiteStorageBackend
        s = SQLiteStorageBackend(self.root / ".promptmap" / "promptmap.db")
        s.init_db()
        return s

    def _require_coding_agent(self, name: str, c: Construct | None = None) -> None:
        c = c or self.construct()
        c._model(name)
        if c.get_config(name).get("model_type") != "coding_agent":
            raise WorkspaceError(f"'{name}' is not a coding_agent node, so it has no code folder to inherit.")
