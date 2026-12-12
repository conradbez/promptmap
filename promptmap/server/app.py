"""FastAPI application factory for the promptmap server."""

from __future__ import annotations

import html as _html, json, re
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote

try:
    from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
    from fastapi.responses import HTMLResponse, Response
    from jinja2 import Environment, FileSystemLoader
    from pydantic import BaseModel
except ImportError as exc:
    raise ImportError("promptmap.server requires FastAPI and uvicorn: pip install fastapi uvicorn") from exc

import promptmap
from promptmap.files import FileOutputError, NamedBytesIO, contains_files, safe_name, to_jsonable

_TEMPLATES = Environment(loader=FileSystemLoader(str(Path(__file__).parent.parent / "html_templates")), autoescape=True)


class RunResponse(BaseModel):
    outputs: dict[str, Any]
    errors: list[str] = []


def _with_urls(v: Any) -> Any:
    if isinstance(v, dict):
        out = {k: _with_urls(x) for k, x in v.items()}
        if out.get("type") == "file" and "sha256" in out: out["url"] = f"/blobs/{out['sha256']}?name={quote(str(out.get('name', 'file')))}"
        if out.get("type") == "dir" and isinstance(out.get("entries"), dict):
            for rel, e in out["entries"].items(): e["url"] = f"/blobs/{e['sha256']}?name={quote(rel.rsplit('/', 1)[-1])}"
        return out
    return [_with_urls(x) for x in v] if isinstance(v, list) else v


def _serialise(outputs: dict) -> tuple[dict[str, Any], list[str]]:
    ser, errs = {}, []
    for n, v in outputs.items():
        if isinstance(v, promptmap.ModelStatus): ser[n] = v.value; errs.append(f"{n}: {v.value}")
        elif contains_files(v): ser[n] = _with_urls(to_jsonable(v))
        else: ser[n] = v
    return ser, errs


def create_app(map_dir: str = "map", validation_dir: str = "validation", secrets: Mapping[str, str] | None = None) -> FastAPI:
    try:
        from promptmap.executor.graph import get_dag_promptdata, get_dag_promptfiles, load_models
        from promptmap.llm import try_load_client_module
        try_load_client_module(map_dir)
        _m = load_models(map_dir)
        dag_pd, dag_pf, model_names = get_dag_promptdata(_m), get_dag_promptfiles(_m), list(_m)
    except Exception:
        dag_pd, dag_pf, model_names = [], [], []

    app = FastAPI(title="promptmap server", description="Run promptmap prompt models via HTTP.", version=promptmap.__version__)

    @app.get("/blobs/{sha256}", summary="Download a file a model produced")
    def get_blob(sha256: str, name: str = "file") -> Response:
        if not re.fullmatch(r"[0-9a-f]{64}", sha256): raise HTTPException(status_code=400, detail="Invalid sha256.")
        try: fn = safe_name(name)
        except FileOutputError: fn = "file"
        from promptmap.llm import resolve_blob_store
        from promptmap.storage.sqlite import SQLiteStorageBackend
        try: data = (resolve_blob_store(map_dir) or SQLiteStorageBackend().blob_store()).get(sha256)
        except KeyError: raise HTTPException(status_code=404, detail="No such blob.") from None
        return Response(content=data, media_type="application/octet-stream", headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(fn)}", "X-Content-Type-Options": "nosniff"})

    @app.post("/run", response_model=RunResponse, summary="Run models (form + file upload)")
    async def run_endpoint(promptdata: str | None = Form(None), select: str | None = Form(None), file: UploadFile | None = File(None)) -> RunResponse:
        try: pd = json.loads(promptdata) if promptdata else None
        except json.JSONDecodeError as exc: return RunResponse(outputs={}, errors=[f"promptdata is not valid JSON: {exc}"])
        try: sel = json.loads(select) if select else None
        except json.JSONDecodeError as exc: return RunResponse(outputs={}, errors=[f"select is not valid JSON: {exc}"])
        pf = {"file": NamedBytesIO(await file.read(), file.filename)} if file else None
        try: outputs = await promptmap.async_run(map_dir=map_dir, select=sel, promptdata=pd, promptfiles=pf, validation_dir=validation_dir, verbose=False, secrets=secrets)
        except Exception as exc: return RunResponse(outputs={}, errors=[str(exc)])
        ser, errs = _serialise(outputs)
        return RunResponse(outputs=ser, errors=errs)

    @app.get("/run", response_class=HTMLResponse, include_in_schema=False)
    def test_ui() -> str:
        return _TEMPLATES.get_template("run.html").render(dag_promptdata=dag_pd, dag_promptfiles=dag_pf, model_names=model_names)

    @app.post("/run/execute", response_class=HTMLResponse, include_in_schema=False)
    async def test_run(request: Request) -> str:
        form = await request.form()
        pd = {k: str(form[f"pd_{k}"]) for k in dag_pd if form.get(f"pd_{k}")}
        pf = {n: NamedBytesIO(await up.read(), up.filename) for n in dag_pf if (up := form.get(f"pf_{n}")) and getattr(up, "filename", None)}
        try: outputs = await promptmap.async_run(map_dir=map_dir, select=[s for s in form.getlist("select") if s] or None, promptdata=pd or None, promptfiles=pf or None, validation_dir=validation_dir, verbose=False, secrets=secrets)
        except Exception as exc: return f"<article><p><mark>&#9888; {_html.escape(str(exc))}</mark></p></article>"
        ser, errs = _serialise(outputs)
        parts = ["<h6>Model outputs</h6>"]
        for mn, out in ser.items():
            shown = str(outputs[mn]) if contains_files(outputs.get(mn)) else out
            c = f"<ins>{_html.escape(str(shown))}</ins>" if isinstance(out, str) and out.startswith("error") else _html.escape(str(shown))
            parts.append(f"<article><header><strong>{_html.escape(mn)}</strong></header><pre><code>{c}</code></pre></article>")
        parts.extend(f"<article><p><mark>&#9888; {_html.escape(err)}</mark></p></article>" for err in errs)
        return "\n".join(parts) if parts else "<p><em>No outputs.</em></p>"

    return app
