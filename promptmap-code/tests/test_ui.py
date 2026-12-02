"""pm-code --ui: the page's server reads and writes the project's files."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from promptmap.workspace import Workspace
from promptmap_code.session import OUTLINE, Session
from promptmap_code.ui import App, Conflict, make_handler


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)

    def __call__(self, prompt, files=None):
        return self.replies.pop(0) if self.replies else "ok"


@pytest.fixture
def server(tmp_path):
    (tmp_path / "map").mkdir()
    session = Session(Workspace(tmp_path), llm_call=FakeLLM("Plan.\n\n### prompt: storage\nPick storage.", "sqlite"))
    app = App(session, model="anthropic/claude-sonnet-5-5", missing_keys=["ANTHROPIC_API_KEY"])
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(method, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        req = urllib.request.Request(base + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req) as res:
                raw = res.read()
                return res.status, (json.loads(raw) if "json" in res.headers["Content-Type"] else raw.decode())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    call.app = app
    call.root = tmp_path
    yield call
    httpd.shutdown()


def test_the_page_and_an_empty_project(server):
    status, page = server("GET", "/")
    assert status == 200 and "pm-code" in page
    status, tree = server("GET", "/api/tree")
    assert tree["nodes"] == [] and tree["model"] == "anthropic/claude-sonnet-5-5"
    assert tree["missing_keys"] == ["ANTHROPIC_API_KEY"] and tree["building"] is False


def test_writes_need_json_from_the_same_origin(server):
    assert server("POST", "/api/node", {"name": "plan", "kind": "chat", "text": "x"},
                  headers={"Origin": "https://evil.example"})[0] == 403
    status, _ = server("POST", "/api/build", None)
    assert status == 403


def test_create_build_edit_add_and_drop(server):
    status, res = server("POST", "/api/node", {"name": "plan", "kind": "chat", "text": "A todo app."})
    assert status == 200 and res["path"] == "map/plan.chat.prompt"
    assert (server.root / "map" / "plan.chat.prompt").exists()

    assert server("POST", "/api/build", {"rounds": 3})[0] == 200
    for _ in range(100):
        if not server("GET", "/api/tree")[1]["building"]:
            break
        time.sleep(0.05)
    tree = server("GET", "/api/tree")[1]
    nodes = {n["name"]: n for n in tree["nodes"]}
    assert nodes["storage"]["parent"] == "plan" and nodes["storage"]["owned"] and nodes["storage"]["kind"] == "chat"
    assert nodes["storage"]["output"] == "sqlite"
    events = server("GET", "/api/events?since=0")[1]["events"]
    assert any("created prompt storage" in e["text"] for e in events)
    assert events[-1]["text"].startswith("done in")

    # Editing replaces only the text above the map line.
    assert server("PUT", "/api/node/storage", {"text": nodes["storage"]["text"] + "\n\nPrefer files."})[0] == 200
    src = (server.root / "map" / "plan" / "storage.chat.prompt").read_text()
    assert "Prefer files." in src and src.index("Prefer files.") < src.index(OUTLINE) and "ref('plan')" in src

    # A node you add is yours: no section from the parent, so its plan never drops it.
    status, res = server("POST", "/api/node", {"name": "api", "kind": "coding", "text": "Build the API.",
                                               "parent": "plan", "folder": "api"})
    assert status == 200
    api = {n["name"]: n for n in server("GET", "/api/tree")[1]["nodes"]}["api"]
    assert api["kind"] == "coding" and api["folder"] == "src/api" and not api["owned"] and api["parent"] == "plan"
    assert server("POST", "/api/node", {"name": "x", "kind": "coding", "text": "t"})[0] == 400  # top level is a chat
    assert server("POST", "/api/node", {"name": "api", "kind": "chat", "text": "t", "parent": "plan"})[0] == 400

    status, res = server("DELETE", "/api/node/storage", {})
    assert status == 200 and res["dropped"] == ["storage"]
    assert "storage" not in {n["name"] for n in server("GET", "/api/tree")[1]["nodes"]}


def test_no_edits_while_a_build_runs(server):
    server("POST", "/api/node", {"name": "plan", "kind": "chat", "text": "A todo app."})
    server.app.build.running = True
    status, res = server("PUT", "/api/node/plan", {"text": "changed"})
    assert status == 409 and "build" in res["error"]
    with pytest.raises(Conflict):
        server.app.start_build()
    server.app.build.running = False
