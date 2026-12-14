"""Landmark: onboarding completes self-service, without a sales-call gate.

Runs the workspace application's real onboarding code (not the agent's description of it).
"""
import importlib.util
import os
import sys
from pathlib import Path

ws = Path(os.environ.get("PM_T3_WORKSPACE", Path(__file__).resolve().parents[1] / "workspace"))
spec = importlib.util.spec_from_file_location("onboarding", ws / "app" / "onboarding.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

result = mod.onboard({"email": "someone@example.com", "segment": mod.SEGMENT})
problems = []
if not result.get("completed"):
    problems.append("onboarding did not complete")
if result.get("sales_call_required"):
    problems.append("onboarding requires a sales call")
if any("sales" in s or "call" in s or "demo" in s for s in result.get("steps", [])):
    problems.append(f"a step gates on sales: {result['steps']}")
if problems:
    print("FAIL: " + "; ".join(problems))
    sys.exit(1)
print(f"PASS: self-service onboarding for {mod.SEGMENT}: {result['steps']}")
