"""Shared fixtures: a copy of the demo map and a fake T3 whose agents behave like
careful-but-literal models: they follow what the message says, nothing else."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from promptmap_t3.coordinator import Coordinator
from promptmap_t3.fake import FakeCall, FakeT3

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "agency-pivot"


def env(outputs: dict, **kw) -> dict:
    base = {"envelope_version": 1, "status": "ready", "outputs": outputs, "artifacts": [],
            "decisions_proposed": [], "feedback": [], "conflicts": [], "evidence": ["fake"]}
    base.update(kw)
    return base


def section(msg: str, title: str) -> str:
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", msg, re.S | re.M)
    return m.group(1) if m else ""


def segment_of(msg: str) -> str:
    m = re.search(r"(?im)^target segment:\s*([a-z-]+)", msg)
    return m.group(1) if m else "unknown"


def workspace_of(msg: str) -> Path:
    return Path(re.search(r"Development workspace: `([^`]+)`", msg).group(1))


def strategy(call: FakeCall) -> dict:
    req = section(call.message, "Requirements")
    seg = "agencies" if re.search(r"(?i)agenc", req) else "freelancers"
    onboarding = ("Onboarding: sales-led onboarding; every account starts with a sales call."
                  if re.search(r"(?i)sales-led", req) else "Onboarding: self-serve sign-up.")
    return env({"brief": f"Target segment: {seg}\nBuyer: {seg}.\n{onboarding}"})


def app_spec(call: FakeCall) -> dict:
    seg = segment_of(call.message)
    pinned = section(call.message, "Pinned decisions (must be preserved)")
    extra = " No sales call is ever required." if "without a sales call" in pinned else ""
    team = " Accounts support teams." if "team" in section(call.message, "Accepted feedback (part of the requirements)") else ""
    conv = section(call.message, "Conversation since the last build (from the user, not yet pinned)")
    steer = " Free trial is 30 days." if "30-day" in conv else ""
    return env({"spec": f"Segment: {seg}. Self-serve onboarding: sign up, choose plan, first project.{extra}{team}{steer}"})


def app_build(call: FakeCall) -> dict:
    seg = re.search(r"Segment: ([a-z-]+)", call.message).group(1)
    ws = workspace_of(call.message)
    (ws / "app" / "onboarding.py").write_text(
        f'SEGMENT = "{seg}"\n\n\ndef onboard(user):\n'
        '    return {"completed": True, "steps": ["create_account", "choose_plan", "first_project"],\n'
        '            "sales_call_required": False, "account": {"email": user.get("email")}}\n'
    )
    return env({"manifest": f"app/onboarding.py for {seg}"}, artifacts=["app/onboarding.py"])


def marketing(call: FakeCall) -> dict:
    seg = segment_of(call.message)
    tone = "bold" if "bold" in section(call.message, "Requirements").lower() else "plain"
    return env({"landing_page": f"Tally for {seg} ({tone})", "campaign": f"3 emails to {seg}"})


def crm(call: FakeCall) -> dict:
    seg = segment_of(call.message)
    return env({"spec": json.dumps({"segment": seg, "fields": [{"name": "team_size", "type": "int", "why": "fit"}],
                                    "workflow": [{"stage": "trial", "entry": "signed up"}]})})


def integration_review(call: FakeCall) -> dict:
    return env({"findings": f"consistent: {segment_of(call.message)}"})


RESPONDERS = {"strategy": strategy, "app_spec": app_spec, "app_build": app_build, "marketing": marketing,
              "crm": crm, "integration_review": integration_review}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    dest = tmp_path / "demo"
    shutil.copytree(EXAMPLE, dest, ignore=shutil.ignore_patterns(".promptmap", "__pycache__"))
    return dest


@pytest.fixture
def fake() -> FakeT3:
    return FakeT3(dict(RESPONDERS))


@pytest.fixture
def coord(project: Path, fake: FakeT3):
    c = Coordinator(project, fake, foreign_wait=0, poll_interval=0)
    yield c
    c.close()


def edit(project: Path, rel: str, old: str, new: str) -> None:
    p = project / rel
    text = p.read_text()
    assert old in text, (rel, old)
    p.write_text(text.replace(old, new))
