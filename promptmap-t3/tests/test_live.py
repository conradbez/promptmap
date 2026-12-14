"""Opt-in live check against a running T3 Code server: PM_T3_LIVE=1 uv run pytest tests/test_live.py

Bounded: one node (strategy), one agent turn, then an unchanged rebuild that must make zero calls.
Runs in promptmap-t3/.live/ (gitignored) so the thread's T3 project is this repository.
Creates one visible "pm-t3 · Strategy [strategy]" thread.
"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import pytest

from promptmap_t3.coordinator import Coordinator
from promptmap_t3.t3_client import CliAdapter

from conftest import EXAMPLE

pytestmark = [pytest.mark.live, pytest.mark.skipif(os.environ.get("PM_T3_LIVE") != "1", reason="set PM_T3_LIVE=1")]


def test_one_live_node_binds_publishes_and_reuses():
    root = Path(__file__).resolve().parents[1] / ".live" / f"pytest-{uuid.uuid4().hex[:8]}"
    shutil.copytree(EXAMPLE, root, ignore=shutil.ignore_patterns(".promptmap", "__pycache__"))
    adapter = CliAdapter(cwd=root)
    adapter.check(".")
    c = Coordinator(root, adapter, run_timeout=600)
    try:
        rep = c.build(only={"strategy"})
        assert rep.outcomes["strategy"] == "published", rep.details
        assert rep.calls == 1
        b = c.state.binding("strategy")
        snap = adapter.read(b["thread_id"])
        assert snap.run_count == 1 and any("[pm-t3 exec=" in m.text for m in snap.messages)
        rep = c.build(only={"strategy"})
        assert rep.calls == 0 and rep.outcomes["strategy"] == "reused"
    finally:
        c.close()
