"""promptmap docs — pure-Python HTML report generator (zero Jinja2/urllib at import)."""

from __future__ import annotations

import html as _html
import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from promptmap.cli.pretty_print import CACHE_LABELS
from promptmap.files import BlobStore, FileOutputError, contains_files, decode_output, display_text, iter_files

if TYPE_CHECKING:
    from promptmap.model_spec import ModelSpec

_FULL_LIMIT = 20000
STATUS_COLOURS = {"success": "#22c55e", "error": "#ef4444", "partial": "#f59e0b", "running": "#3b82f6", "pass": "#22c55e", "fail": "#ef4444", "skipped": "#a3a3a3", "pending": "#a3a3a3"}
PREVIEW_MIMES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp", "image/avif", "image/bmp", "image/svg+xml"})
_TAG_COLOURS = {"cyan": "#0891b2", "magenta": "#a21caf", "yellow": "#b45309"}
_esc = _html.escape

_CSS = (
    "section{margin-top:var(--pico-spacing)}h2{font-size:1.2em;font-weight:600;margin-bottom:var(--pico-spacing)}"
    ".badge{color:#fff;padding:2px 8px;border-radius:4px;font-size:.8em;font-weight:600}.detail-row{display:none}"
    ".detail-inner{padding:var(--pico-spacing);background:var(--pico-card-sectioning-background-color)}"
    ".num{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;color:var(--pico-muted-color);font-size:.9em}"
    ".token-note{padding:.5em .75em;border-left:3px solid #f59e0b;background:var(--pico-card-sectioning-background-color)}"
    ".type-chip{font-family:var(--pico-font-family-monospace);font-size:.78em;padding:1px 7px;border-radius:4px;background:var(--pico-code-background-color);color:var(--pico-code-color);white-space:nowrap}"
    ".config-cell{font-family:var(--pico-font-family-monospace);font-size:.78em;color:var(--pico-muted-color);max-width:200px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}"
    ".output-cell{font-size:.85em;max-width:260px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}.output-cell[data-content]{cursor:pointer}.output-cell[data-content]:hover{text-decoration:underline}"
    ".tag{display:inline-block;margin-left:6px;padding:1px 8px;border-radius:999px;font-size:.72em;font-weight:600;border:1px solid var(--pico-muted-border-color);color:var(--pico-muted-color)}"
    "#modal-body{max-height:65vh;overflow:auto}#modal-body pre{white-space:pre-wrap}#modal-body img.full{max-width:100%;height:auto;display:block;margin:0 auto}"
    ".file-strip{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.file-cell{display:flex;align-items:flex-start;gap:4px}"
    ".file-strip.collapsible{max-height:46px;overflow:hidden}.file-strip.collapsible.expanded{max-height:none}"
    ".file-more{all:unset;cursor:pointer;padding:0 6px;line-height:44px;color:var(--pico-primary);font-weight:700;white-space:nowrap}"
    ".file-thumb{width:44px;height:44px;object-fit:cover;border-radius:4px;border:1px solid var(--pico-muted-border-color);cursor:zoom-in;background:var(--pico-code-background-color)}"
    ".file-chip{display:inline-flex;align-items:center;gap:4px;font-size:.75em;padding:2px 8px;border-radius:4px;border:1px solid var(--pico-muted-border-color);white-space:nowrap;max-width:180px;overflow:hidden;text-overflow:ellipsis;text-decoration:none}"
    ".file-chip.missing{color:var(--pico-del-color);border-style:dashed}.gallery{display:grid;gap:var(--pico-spacing);grid-template-columns:repeat(auto-fill,minmax(180px,1fr))}"
    ".gallery article{margin:0;padding:0;overflow:hidden}.gallery .preview{height:140px;display:flex;align-items:center;justify-content:center;background:var(--pico-code-background-color);cursor:zoom-in}"
    ".gallery .preview img{max-width:100%;max-height:140px;object-fit:contain}.gallery .preview .mime{font-family:var(--pico-font-family-monospace);font-size:.8em;color:var(--pico-muted-color);cursor:default}"
    ".gallery .meta{padding:8px 10px;font-size:.8em}.gallery .meta .name{font-weight:600;overflow-wrap:anywhere}.gallery .meta small{color:var(--pico-muted-color);display:block}"
)

_SCRIPT = (
    "mermaid.initialize({startOnLoad:true,theme:'neutral'});var modal=document.getElementById('content-modal');"
    "function openContent(c){document.getElementById('modal-title').textContent=c.dataset.title||'';document.getElementById('modal-body').innerHTML=DOMPurify.sanitize(marked.parse(c.dataset.content||''));modal.showModal();}"
    "function openImage(el){document.getElementById('modal-title').textContent=el.dataset.title||'';var b=document.getElementById('modal-body');b.replaceChildren();"
    "var i=Object.assign(document.createElement('img'),{className:'full',src:el.dataset.href,alt:el.dataset.title||''}),a=Object.assign(document.createElement('a'),{href:el.dataset.href,download:'',textContent:'Download'}),p=document.createElement('p');p.style.textAlign='center';p.appendChild(a);b.append(i,p);modal.showModal();}"
    "modal.addEventListener('click',function(e){if(e.target===modal)modal.close();});"
    "var obs=new ResizeObserver(function(es){es.forEach(function(e){var s=e.target,m=s.nextElementSibling;if(m&&!s.classList.contains('expanded'))m.hidden=s.scrollHeight<=s.clientHeight+1;});});"
    "document.querySelectorAll('.file-strip.collapsible').forEach(function(s){obs.observe(s);});"
    "function toggleStrip(e,b){e.stopPropagation();b.textContent=b.previousElementSibling.classList.toggle('expanded')?'less':'…';}"
    "function toggleDetail(id){var r=document.getElementById('detail-'+id);if(r)r.style.display=getComputedStyle(r).display==='none'?'table-row':'none';}"
)


def _mermaid_dag(models: dict[str, "ModelSpec"], file_models: set[str] | None = None) -> str:
    file_models = file_models or set()
    lines = ["graph LR"] + [f'    {n.replace("-", "_")}[/"{n} 📎"/]:::files' if n in file_models else f"    {n.replace('-', '_')}[{n}]" for n in sorted(models)]
    for name, m in sorted(models.items()):
        dst, attached = name.replace("-", "_"), {f.split(".")[0] for f in m.promptfiles_used}
        lines.extend(f"    {d.replace('-', '_')} {'-. files .->' if d in attached else '-->'} {dst}" for d in m.depends_on)
    if file_models:
        lines.append("    classDef files fill:#e0f2fe,stroke:#0284c7")
    return "\n".join(lines)


def _human_size(size: int) -> str:
    val = float(size)
    for unit in ("B", "KB", "MB"):
        if val < 1024 or unit == "MB":
            return f"{int(val)} {unit}" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024
    return f"{size} B"


def _badge(status: str) -> str:
    return f'<span class="badge" style="background:{STATUS_COLOURS.get(status, "#6b7280")}">{_esc(status)}</span>'


def _tok(n: int | None) -> str:
    return f"{n:,}" if n is not None else "—"


def _cache_tags(label: str | None, cached: bool) -> list[dict]:
    if not label:
        return [{"text": "cached", "colour": _TAG_COLOURS["cyan"], "verdict": "cache"}] if cached else []
    return [{"text": txt, "colour": _TAG_COLOURS.get(c, c), "verdict": v} for v in label.split(", ") for txt, c in [CACHE_LABELS.get(v, (v, "cyan"))]]


def _file_strip_html(files: list[dict]) -> str:
    items = [
        f'<span class="file-chip missing" title="{_esc(f["label"])} — blob missing from the store">⚠ {_esc(f["name"])}</span>' if f["missing"] else
        f'<img class="file-thumb" src="{_esc(f["href"])}" alt="{_esc(f["name"])}" loading="lazy" title="{_esc(f["label"])} · {_esc(f["mime"])} · {_esc(f["size"])}" onclick="openImage(this)" data-title="{_esc(f["label"])}" data-href="{_esc(f["href"])}">' if f["preview"] else
        f'<a class="file-chip" href="{_esc(f["href"])}" download="{_esc(f["name"])}" title="{_esc(f["label"])} · {_esc(f["mime"])} · {_esc(f["size"])} · sha256:{_esc(f["sha"])}">📄 {_esc(f["name"])}</a>'
        for f in files
    ]
    return f'<div class="file-cell"><div class="file-strip collapsible">{"".join(items)}</div><button type="button" class="file-more" hidden onclick="toggleStrip(event, this)" title="Show all {len(files)} files">…</button></div>'


def generate_docs(runs: list, run_results: dict, models: dict | None, output_path: Path, blob_store: BlobStore | None = None) -> None:
    root, exported = output_path.parent, {}
    col = lambda row, name: row[name] if name in (row.keys() if hasattr(row, "keys") else row) else None
    total = lambda vals: sum(k) if (k := [v for v in vals if v is not None]) else None

    def describe_files(value) -> list[dict]:
        from urllib.parse import quote
        out = []
        for label, f in iter_files(value):
            key = (f.sha256, f.name)
            if key not in exported:
                target = root / "files" / f.sha256 / f.name
                try:
                    if not target.exists():
                        f.save(target.parent)
                    exported[key] = f"files/{f.sha256}/{quote(f.name)}"
                except FileOutputError:
                    exported[key] = None
            href = exported[key]
            out.append({"label": label, "name": f.name, "mime": f.mime, "size": _human_size(f.size), "sha": f.sha256[:12], "href": href, "missing": href is None, "preview": href is not None and f.mime in PREVIEW_MIMES})
        return out

    def _result(r) -> dict:
        raw = col(r, "llm_output_validated") or r["llm_output"]
        try: value = decode_output(raw, blob_store)
        except FileOutputError: value = raw
        files = describe_files(value) if contains_files(value) else []
        text = display_text(value) if files else (value if isinstance(value, str) else "")
        inp = r["prompt_rendered"] or ""
        try:
            cfg = json.loads(col(r, "config") or "{}")
            cfg.pop("model_type", None)
            cfg_str = ", ".join(f"{k}={v}" for k, v in sorted(cfg.items()))
        except (TypeError, ValueError):
            cfg_str = ""
        tags = _cache_tags(col(r, "cache_label"), bool(col(r, "cached")))
        return {
            "model_name": r["model_name"], "model_type": col(r, "model_type") or "prompt", "config": cfg_str,
            "status": r["status"] or "—", "execution_ms": r["execution_ms"], "error": r["error"] or "",
            "input": inp[:_FULL_LIMIT], "input_preview": inp[:200], "output": (text or "")[:_FULL_LIMIT],
            "output_preview": (text or "")[:200], "files": files, "cache_tags": tags,
            "tokens_used": col(r, "spent_tokens"), "tokens_cached": col(r, "cache_spent_tokens"),
        }

    runs_data = []
    for run in runs:
        rid = run["run_id"]
        results = [_result(r) for r in run_results.get(rid, []) if col(r, "model_type") != "test"]
        used, from_cache = total(r["tokens_used"] for r in results), total(r["tokens_cached"] for r in results)
        dur = "—"
        if run["created_at"] and run["completed_at"]:
            try: dur = f"{int((datetime.fromisoformat(run['completed_at']) - datetime.fromisoformat(run['created_at'])).total_seconds())}s"
            except Exception: pass
        runs_data.append({
            "run_id": rid, "short_id": rid[:8] + "…", "status": run["status"] or "—", "model_count": run["model_count"] or 0,
            "created": (run["created_at"] or "")[:19].replace("T", " "), "duration": dur, "results": results,
            "tokens_used": used, "tokens_cached": from_cache, "tokens_cold": total([used, from_cache]),
        })

    latest = runs_data[0] if runs_data else None
    latest_files = [{**f, "model_name": r["model_name"]} for r in (latest["results"] if latest else []) for f in r["files"]]
    file_models = {r["model_name"] for r in (latest["results"] if latest else []) if r["files"]}
    tokens_reported = any(r["tokens_used"] is not None or r["tokens_cached"] is not None for r in runs_data)

    rows_html: list[str] = []
    for run in runs_data:
        rid = _esc(run["run_id"])
        rows_html.append(
            f'<tr onclick="toggleDetail(\'{rid}\')" style="cursor:pointer"><td style="font-family:monospace;font-size:0.85em">{_esc(run["short_id"])}</td>'
            f'<td>{_badge(run["status"])}</td><td style="text-align:right">{run["model_count"]}</td>'
            f'<td style="color:var(--pico-muted-color);font-size:0.9em">{_esc(run["created"])}</td><td style="color:var(--pico-muted-color);font-size:0.9em">{_esc(run["duration"])}</td>'
            f'<td class="num">{_tok(run["tokens_used"])}</td><td class="num">{_tok(run["tokens_cached"])}</td><td class="num">{_tok(run["tokens_cold"])}</td></tr>'
        )
        if run["results"]:
            sub = []
            for r in run["results"]:
                tags = "".join(f'<span class="tag cache-tag" data-cache="{_esc(t["verdict"])}" style="color:{_esc(t["colour"])};border-color:{_esc(t["colour"])}">{_esc(t["text"])}</span>' for t in r["cache_tags"])
                in_a = f' onclick="openContent(this)" data-title="{_esc(r["model_name"])} — input" data-content="{_esc(r["input"])}"' if r["input"] else ""
                out_a = f' onclick="openContent(this)" data-title="{_esc(r["model_name"])} — output" data-content="{_esc(r["output"])}"' if r["output"] else ""
                out_td = f'<td class="output-cell">{_esc(r["error"])}</td>' if r["error"] else f'<td class="output-cell"{out_a}>{_esc(r["output_preview"]) or ("—" if not r["files"] else "")}</td>'
                ms = f"{r['execution_ms']} ms" if r["execution_ms"] is not None else "—"
                files_td = _file_strip_html(r["files"]) if r["files"] else '<span style="color:var(--pico-muted-color)">—</span>'
                sub.append(
                    f'<tr><td style="font-family:monospace">{_esc(r["model_name"])}</td><td><span class="type-chip">{_esc(r["model_type"])}</span></td>'
                    f'<td class="config-cell">{_esc(r["config"]) or "—"}</td><td style="white-space:nowrap">{_badge(r["status"])}{tags}</td>'
                    f'<td style="color:var(--pico-muted-color);white-space:nowrap">{_esc(ms)}</td>'
                    f'<td class="num">{_tok(r["tokens_used"])}</td><td class="num">{_tok(r["tokens_cached"])}</td>'
                    f'<td class="output-cell"{in_a}>{_esc(r["input_preview"]) or "—"}</td>{out_td}<td>{files_td}</td></tr>'
                )
            rows_html.append(
                f'<tr id="detail-{rid}" class="detail-row"><td colspan="8" style="padding:0"><div class="detail-inner"><table style="margin-bottom:0">'
                f'<thead><tr><th>Model</th><th>Type</th><th>Config</th><th>Status</th><th>Time</th><th style="text-align:right">Tokens</th><th style="text-align:right">From cache</th><th>Input</th><th>Output preview</th><th>Files</th></tr></thead>'
                f'<tbody>{"".join(sub)}</tbody></table></div></td></tr>'
            )
    if not rows_html:
        rows_html.append('<tr><td colspan="8" style="text-align:center;color:var(--pico-muted-color)">No runs recorded yet. Run <code>promptmap run</code> first.</td></tr>')

    dag_html = f'<section><h2>Model DAG</h2><article><div class="mermaid" style="overflow:auto">{_mermaid_dag(models, file_models)}</div></article></section>' if models else ""
    note_html = '<p class="token-note"><small><strong>Token usage is not being reported.</strong> Return <code>promptmap.LLMResult(text, spent_tokens=…)</code> from <code>llm_call</code> in <code>client.py</code> to track token usage (the default LiteLLM backend does this automatically).</small></p>' if runs_data and not tokens_reported else ""
    files_html = ""
    if latest_files and latest:
        cards = []
        for f in latest_files:
            if f["preview"]:
                prev = f'<div class="preview" onclick="openImage(this)" data-title="{_esc(f["model_name"])} — {_esc(f["label"])}" data-href="{_esc(f["href"])}"><img src="{_esc(f["href"])}" alt="{_esc(f["name"])}" loading="lazy"></div>'
            else:
                prev = f'<div class="preview"><span class="mime">{"⚠ missing" if f["missing"] else _esc(f["mime"])}</span></div>'
            extra = f' · {_esc(f["label"])}' if f["label"] != f["name"] else ""
            dl = "" if f["missing"] else f'<a href="{_esc(f["href"])}" download="{_esc(f["name"])}">Download</a>'
            cards.append(f'<article>{prev}<div class="meta"><div class="name">{_esc(f["name"])}</div><small><code>{_esc(f["model_name"])}</code>{extra}</small><small>{_esc(f["size"])} · sha256:{_esc(f["sha"])}</small>{dl}</div></article>')
        files_html = f'<section><details class="files-section"><summary><strong>Files</strong> <small style="color:var(--pico-muted-color)">— {len(latest_files)} from latest run {_esc(latest["short_id"])}</small></summary><div class="gallery">{"".join(cards)}</div></details></section>'

    doc = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1.0"/>'
        '<title>promptmap docs</title><link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@picocss/pico@2/css/pico.min.css">'
        '<script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script><script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script><script src="https://cdn.jsdelivr.net/npm/dompurify@3/dist/purify.min.js"></script>'
        f'<style>{_CSS}</style></head><body><nav class="container-fluid" style="position:sticky;top:0;z-index:999;border-bottom:1px solid var(--pico-muted-border-color);background:var(--pico-background-color)">'
        '<ul><li><a href="https://github.com/conradbez/promptmap"><strong>promptmap</strong></a></li></ul><ul><li><a href="/run">Run</a></li><li><a href="/docs-report" aria-current="page">Docs</a></li><li><a href="/docs" target="_blank">API docs ↗</a></li></ul></nav>'
        f'<main class="container"><hgroup><h1>promptmap docs</h1><p>promptmap run history &mdash; generated {datetime.now().strftime("%Y-%m-%d %H:%M")}</p></hgroup>'
        f'{dag_html}<section><h2>Run History</h2><p><small>Click a row to expand model details.</small></p>{note_html}'
        '<figure><table><thead><tr><th>Run ID</th><th>Status</th><th style="text-align:right">Models</th><th>Started</th><th>Duration</th><th style="text-align:right">Tokens used</th><th style="text-align:right">From cache</th><th style="text-align:right">Est. cold start</th></tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></figure></section>{files_html}</main>'
        '<dialog id="content-modal"><article style="max-width:min(900px,90vw)"><header><button aria-label="Close" rel="prev" onclick="modal.close()"></button><strong id="modal-title"></strong></header>'
        f'<div id="modal-body"></div></article></dialog><script>{_SCRIPT}</script></body></html>'
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
