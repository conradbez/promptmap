"""``pm-t3 ui``: a local map view over the same Coordinator the CLI uses.

- Binds 127.0.0.1 only; refuses foreign Origin/Host headers; every mutating
  request needs the per-process token embedded in the page.
- Chat, visuals and model controls stay in T3: nodes link out with the link T3
  returned.
- Edits during a build are versioned commands (files + revisions); the running
  round keeps its graph snapshot.

API (JSON)::

    GET  /api/status?live=1     nodes (live=1 reconciles with T3 first)
    GET  /api/preview           planned work and reasons (no model calls)
    GET  /api/events?since=N    event log
    POST /api/build             {retry?: [node]}  one round in the background
    POST /api/stop
    POST /api/requirements      {node, text}
    POST /api/pin               {node, text?, message_id?, conflicts_with?: [re], forbid?: [re on first output]}
    POST /api/supersede         {decision, text}
    POST /api/retire            {decision}
    POST /api/feedback          {id, accept: bool}
"""

from __future__ import annotations

import json
import secrets
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

from .coordinator import Coordinator
from .definitions import DefinitionError
from .state import LockedError
from .t3_client import T3Adapter

PAGE = Path(__file__).with_name("static") / "index.html"


class App:
    def __init__(self, root: Path, adapter_factory: Callable[[], T3Adapter]):
        self.root = root
        self.adapter_factory = adapter_factory
        self.token = secrets.token_urlsafe(24)
        self.build_thread: threading.Thread | None = None
        self.last_report: dict | None = None
        self.lock = threading.Lock()

    def coord(self) -> Coordinator:
        return Coordinator(self.root, self.adapter_factory())

    def building(self) -> bool:
        return self.build_thread is not None and self.build_thread.is_alive()

    def start_build(self, retry: list[str]) -> None:
        with self.lock:
            if self.building():
                raise LockedError("a build is already running")

            def work() -> None:
                c = self.coord()
                try:
                    self.last_report = c.build(retry=set(retry)).as_dict()
                except Exception as e:  # surfaced in the page, not swallowed
                    self.last_report = {"error": str(e)}
                    c.state.event("build_error", str(e))
                finally:
                    c.close()

            self.build_thread = threading.Thread(target=work, daemon=True)
            self.build_thread.start()


def make_handler(app: App, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {f"http://{h}" for h in allowed_hosts}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:  # quiet
            pass

        def _send(self, code: int, body: object, ctype: str = "application/json") -> None:
            data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(data)

        def _guard(self, mutating: bool) -> bool:
            if self.headers.get("Host") not in allowed_hosts:
                self._send(HTTPStatus.FORBIDDEN, {"error": "bad host"})
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin not in allowed_origins:
                self._send(HTTPStatus.FORBIDDEN, {"error": "bad origin"})
                return False
            if mutating:
                if self.headers.get("X-PM-T3-Token") != app.token:
                    self._send(HTTPStatus.FORBIDDEN, {"error": "missing or wrong token"})
                    return False
                if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                    self._send(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "JSON only"})
                    return False
            return True

        def do_GET(self) -> None:
            if not self._guard(False):
                return
            url = urlparse(self.path)
            q = parse_qs(url.query)
            try:
                if url.path == "/":
                    html = PAGE.read_text().replace("__TOKEN__", app.token)
                    return self._send(200, html.encode(), "text/html; charset=utf-8")
                c = app.coord()
                try:
                    if url.path == "/api/status":
                        live = q.get("live", ["0"])[0] == "1"
                        rows = c.status(offline=not live)
                        return self._send(200, {"nodes": rows, "order": c.project.order, "building": app.building(),
                                                "last_report": app.last_report, "workspace": str(c.project.workspace)})
                    if url.path == "/api/preview":
                        return self._send(200, [r.as_dict() for r in c.preview()])
                    if url.path == "/api/events":
                        return self._send(200, c.state.events(int(q.get("since", ["0"])[0])))
                finally:
                    c.close()
                self._send(404, {"error": "not found"})
            except DefinitionError as e:
                self._send(422, {"error": "invalid definitions", "problems": e.problems})
            except Exception as e:
                self._send(500, {"error": str(e)})

        def do_POST(self) -> None:
            if not self._guard(True):
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 1_000_000:
                    return self._send(413, {"error": "too large"})
                body = json.loads(self.rfile.read(n) or b"{}")
                path = urlparse(self.path).path
                if path == "/api/build":
                    app.start_build(list(body.get("retry") or []))
                    return self._send(202, {"ok": True})
                c = app.coord()
                try:
                    if path == "/api/stop":
                        c.request_stop()
                    elif path == "/api/requirements":
                        c.set_requirements(body["node"], body["text"])
                    elif path == "/api/pin":
                        node = body["node"]
                        checks = []
                        if body.get("forbid"):
                            out = c.project.nodes[node].outputs[0]
                            checks = [{"name": f"forbid-{i + 1}", "predicate": {"output": out, "not_matches": rx}}
                                      for i, rx in enumerate(body["forbid"])]
                        d = c.pin(node, body.get("text") or None, message_id=body.get("message_id"),
                                  conflicts_with=body.get("conflicts_with") or [], checks=checks)
                        return self._send(200, {"ok": True, "decision": d.id})
                    elif path == "/api/supersede":
                        d = c.supersede(body["decision"], body["text"], keep_checks=bool(body.get("keep_checks")))
                        return self._send(200, {"ok": True, "decision": d.id})
                    elif path == "/api/retire":
                        c.retire_decision(body["decision"])
                    elif path == "/api/feedback":
                        c.decide_feedback(body["id"], bool(body["accept"]))
                    else:
                        return self._send(404, {"error": "not found"})
                finally:
                    c.close()
                self._send(200, {"ok": True})
            except LockedError as e:
                self._send(409, {"error": str(e)})
            except DefinitionError as e:
                self._send(422, {"error": "invalid definitions", "problems": e.problems})
            except (KeyError, ValueError) as e:
                self._send(400, {"error": str(e)})
            except Exception as e:
                self._send(500, {"error": str(e)})

    return Handler


def serve(root: Path, adapter_factory: Callable[[], T3Adapter], *, port: int = 8765, open_browser: bool = True) -> None:
    app = App(Path(root).resolve(), adapter_factory)
    app.coord().close()  # fail fast on invalid definitions
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app, port))
    url = f"http://127.0.0.1:{port}/"
    print(f"pm-t3 map view: {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
