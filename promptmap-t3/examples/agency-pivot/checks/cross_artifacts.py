"""Landmark: every deliverable targets the segment the strategy brief names."""
import json
import os
import re
import sys
from pathlib import Path

ctx = json.loads(Path(os.environ["PM_T3_RESULT"]).read_text())
inputs = ctx["inputs"]
m = re.search(r"(?im)^target segment:\s*([a-z-]+)", inputs["strategy.brief"])
if not m:
    print("FAIL: strategy brief names no target segment")
    sys.exit(1)
segment = m.group(1).lower()
stem = segment.rstrip("s")


def mentions(text: str) -> bool:
    return stem in text.lower()


problems = []
if not mentions(inputs["app_spec.spec"]):
    problems.append("app spec does not name the segment")
if not mentions(json.dumps(inputs["marketing"])):
    problems.append("marketing drafts do not name the segment")
crm = json.loads(inputs["crm.spec"])
if not mentions(str(crm.get("segment", ""))):
    problems.append(f"CRM segment is {crm.get('segment')!r}")
app = inputs["app_build:app/onboarding.py"]
app_seg = re.search(r"SEGMENT\s*=\s*['\"]([^'\"]+)", app)
if not app_seg or not mentions(app_seg.group(1)):
    problems.append(f"app SEGMENT is {app_seg.group(1) if app_seg else None!r}")
if problems:
    print(f"FAIL ({segment}): " + "; ".join(problems))
    sys.exit(1)
print(f"PASS: all deliverables target {segment}")
