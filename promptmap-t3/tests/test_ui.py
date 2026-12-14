"""Map view: local-only guards and that actions reach the coordinator."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from promptmap_t3.fake import FakeT3
from promptmap_t3.ui import App, make_handler

from conftest import RESPONDERS


@pytest.fixture
def server(project):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    fake = FakeT3(dict(RESPONDERS))
    app = App(project, lambda: fake)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app, port))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}", app, fake
    httpd.shutdown()
    httpd.server_close()


def call(url, path, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, headers=headers or {}, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_page_and_guards(server):
    url, app, fake = server
    code, page = call(url, "/")
    assert code == 200 and app.token.encode() in page
    code, _ = call(url, "/api/pin", {"node": "crm", "text": "x"}, {"Content-Type": "application/json"})
    assert code == 403  # no token
    code, _ = call(url, "/api/pin", {"node": "crm", "text": "x"},
                   {"Content-Type": "application/json", "X-PM-T3-Token": app.token, "Origin": "http://evil.example"})
    assert code == 403
    code, _ = call(url, "/api/status", headers={"Host": "evil.example"})
    assert code == 403


def test_build_and_pin_through_the_page(server, project):
    url, app, fake = server
    h = {"Content-Type": "application/json", "X-PM-T3-Token": app.token}
    assert call(url, "/api/build", {}, h)[0] == 202
    for _ in range(100):
        if not app.building():
            break
        time.sleep(0.05)
    assert app.last_report and set(app.last_report["outcomes"].values()) == {"published"}, app.last_report
    code, body = call(url, "/api/status")
    nodes = {n["id"]: n for n in json.loads(body)["nodes"]}
    assert all(n["state"] == "current" for n in nodes.values())
    assert nodes["crm"]["link"]
    code, body = call(url, "/api/pin", {"node": "crm", "text": "Keep the CRM to five fields."}, h)
    assert code == 200 and json.loads(body)["decision"] == "crm-d1"
    code, body = call(url, "/api/preview")
    rows = {r["node_id"]: r for r in json.loads(body)}
    assert rows["crm"]["direct"] == ["decision_change"]
