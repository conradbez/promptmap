"""
``pm-code --ui``: a small local web page for a pm-code project.

The files stay the source of truth: the page reads the tree from ``map/`` and
every edit writes a ``.prompt`` file, so the project is a plain promptmap
folder whether you use the page, your editor, or both.

- One project: the folder pm-code was started in.  No auth: the server binds
  to 127.0.0.1 and refuses requests from other origins.
- Two node kinds: chat (a pm-code prompt) and coding (a coding agent).
- No settings: the model comes from settings.yml, the key from the
  environment or ``.env``; the page only shows them.

API (JSON)::

    GET    /api/tree                 project info, nodes, build state
    POST   /api/node                 {name, kind, text, parent?, folder?}: add a node (yours)
    PUT    /api/node/<name>          {text}: replace the text above the map line
    DELETE /api/node/<name>          drop it (moved to .promptmap/dropped/)
    POST   /api/build                {rounds?}: build in the background (default 1 round)
    GET    /api/events?since=<n>     build log from event n on
"""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from promptmap.workspace import WorkspaceError, split_config

from promptmap_code.session import OUTLINE, Session, section_text, split_chat

PAGE = Path(__file__).with_name("static") / "index.html"


class BuildState:
    """One build at a time, and its log."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.events: list[dict] = []
        self.active: set[str] = set()

    def add(self, kind: str, text: str, node: str = "") -> None:
        with self.lock:
            self.events.append({"i": len(self.events), "t": time.time(), "kind": kind, "node": node, "text": text})

    def since(self, n: int) -> list[dict]:
        with self.lock:
            return self.events[n:]


class App:
    """The project behind the page: a :class:`Session` and its build state."""

    def __init__(self, session: Session, model: str = "", missing_keys: list[str] | None = None) -> None:
        self.session = session
        self.ws = session.ws
        self.model = model
        self.missing_keys = missing_keys or []
        self.build = BuildState()
        self.session.progress = self._progress

    # -- reading --------------------------------------------------------------------------

    def tree(self) -> dict[str, Any]:
        c = self.ws.construct()
        nodes = self.ws.nodes()
        prompts = {n["name"] for n in self.session.prompts()} if c.models else set()
        out = []
        for n in nodes:
            name = n["name"]
            source = c._model(name).source
            body = split_config(source)[1]
            if name in prompts:
                kind = "chat"
            elif n["model_type"] == "coding_agent" and OUTLINE in body:
                kind = "coding"
            else:
                continue
            folder = PurePosixPath(n["path"]).parent.name
            parent = folder if folder in prompts and folder in n["depends_on"] and folder != name else None
            config = c.get_config(name)
            text, _ = split_chat(body)
            out.append({
                "name": name,
                "kind": kind,
                "path": f"{self.ws.map_dir}/{n['path']}",
                "parent": parent,
                "owned": bool(parent and section_text(body, parent) is not None),
                "depends_on": n["depends_on"],
                "inherits": config.get("inherit_coding_folder") or None,
                "folder": config.get("project") if kind == "coding" else None,
                "text": text,
                "output": self.ws.output(name),
                "as_built": self.session.as_built(name) if kind == "coding" else None,
                "running": name in self.build.active,
            })
        return {
            "root": str(self.ws.root),
            "map_dir": self.ws.map_dir,
            "code_dir": str(self.ws.code_dir),
            "model": self.model,
            "missing_keys": self.missing_keys,
            "building": self.build.running,
            "events": len(self.build.events),
            "nodes": out,
        }

    # -- editing --------------------------------------------------------------------------

    def _no_build(self) -> None:
        if self.build.running:
            raise Conflict("A build is running; edit when it finishes.")

    def add(self, data: dict) -> dict:
        self._no_build()
        name, kind = str(data.get("name", "")).strip(), data.get("kind")
        text, parent = str(data.get("text", "")).strip(), data.get("parent") or None
        if kind not in ("chat", "coding"):
            raise BadRequest("kind must be 'chat' or 'coding'.")
        if not name or not text:
            raise BadRequest("A node needs a name and some text.")
        if parent is None:
            if kind != "chat":
                raise BadRequest("A top-level node is a chat.")
            self.session.create_prompt(name, text)
        else:
            self.session.add_child(parent, name, kind, text, folder=str(data.get("folder") or ""))
        return {"ok": True, "path": self.session.path(name)}

    def edit(self, name: str, data: dict) -> dict:
        self._no_build()
        text = str(data.get("text", ""))
        body = split_config(self.ws.source(name))[1]
        _, rest = split_chat(body)
        new = f"{text.strip()}\n\n{rest}".rstrip() + "\n" if rest else text.strip() + "\n"
        if new != body:
            self.ws.set_body(name, new)
        return {"ok": True}

    def drop(self, name: str) -> dict:
        self._no_build()
        return {"ok": True, "dropped": self.session.drop(name)}

    # -- building -------------------------------------------------------------------------

    def start_build(self, rounds: int = 1) -> dict:
        with self.build.lock:
            if self.build.running:
                raise Conflict("A build is already running.")
            self.build.running = True
        threading.Thread(target=self._build, args=(rounds,), daemon=True).start()
        return {"ok": True}

    def _build(self, rounds: int) -> None:
        import promptmap

        self.build.add("build", f"build started ({rounds} round{'s' if rounds != 1 else ''} at most)")

        def report(i, applied, results):
            for name, value in results.items():
                if isinstance(value, promptmap.ModelError):
                    self.build.add("error", value.message, name)
            for prompt, call, status in applied:
                if status not in ("unchanged", "exists"):
                    self.build.add("tool", f"{status} {call.label} (from {prompt})", prompt)
            self.build.add("round", f"round {i} done")

        try:
            n = self.session.build(rounds, report=report)
            done = f"{n} round{'s' if n != 1 else ''}"
            note = f"ran {done}; changes and as-built notes passed up are picked up on the next build" \
                if self.session.pending else f"done in {done}; nothing left to change"
            self.build.add("build", note)
        except Exception as exc:  # noqa: BLE001 — shown on the page
            self.build.add("error", f"build failed: {exc}")
        finally:
            self.build.active.clear()
            self.build.running = False

    def _progress(self, event: str, node: str, detail: str) -> None:
        if event == "start":
            self.build.active.add(node)
            self.build.add("start", "running", node)
        elif event == "done":
            self.build.active.discard(node)
            self.build.add("done", detail, node)


class BadRequest(Exception):
    status = HTTPStatus.BAD_REQUEST


class Conflict(Exception):
    status = HTTPStatus.CONFLICT


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "pm-code"

        def log_message(self, *args) -> None:  # quiet
            pass

        # -- plumbing ---------------------------------------------------------------------

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: Any, status: int = 200) -> None:
            self._send(status, json.dumps(value, default=str).encode(), "application/json")

        def _same_origin(self) -> bool:
            """Refuse writes from other sites: a page elsewhere must not drive this server."""
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if origin and urlparse(origin).netloc != host:
                return False
            return (self.headers.get("Content-Type") or "").startswith("application/json")

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            try:
                value = json.loads(self.rfile.read(length))
            except ValueError:
                raise BadRequest("The body is not JSON.") from None
            if not isinstance(value, dict):
                raise BadRequest("The body must be a JSON object.")
            return value

        def _handle(self, fn) -> None:
            try:
                self._json(fn())
            except (BadRequest, Conflict) as exc:
                self._json({"error": str(exc)}, exc.status)
            except WorkspaceError as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def _write(self, fn) -> None:
            if not self._same_origin():
                self._json({"error": "Send JSON from the pm-code page."}, HTTPStatus.FORBIDDEN)
                return
            self._handle(fn)

        def _node_name(self, path: str) -> str:
            return unquote(path[len("/api/node/"):])

        # -- routes -----------------------------------------------------------------------

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/tree":
                self._handle(app.tree)
            elif url.path == "/api/events":
                since = int((parse_qs(url.query).get("since") or ["0"])[0] or 0)
                self._handle(lambda: {"building": app.build.running, "events": app.build.since(since)})
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/node":
                self._write(lambda: app.add(self._body()))
            elif path == "/api/build":
                self._write(lambda: app.start_build(max(1, int(self._body().get("rounds") or 1))))
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_PUT(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/node/"):
                self._write(lambda: app.edit(self._node_name(path), self._body()))
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/node/"):
                self._write(lambda: app.drop(self._node_name(path)))
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def serve(app: App, port: int = 8765, open_browser: bool = True) -> None:
    """Serve the page on 127.0.0.1:*port* until Ctrl-C (0 picks a free port)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"pm-code ui: {url}  (Ctrl-C to stop)", flush=True)
    if open_browser:
        import webbrowser

        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["App", "make_handler", "serve"]
