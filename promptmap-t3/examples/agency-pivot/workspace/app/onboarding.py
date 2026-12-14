"""Tally onboarding (demo application; pm-t3's app_build node rewrites this file)."""

SEGMENT = "freelancers"


def onboard(user: dict) -> dict:
    steps = ["create_account", "choose_plan", "track_first_hour"]
    return {
        "completed": True,
        "steps": steps,
        "sales_call_required": False,
        "account": {"email": user.get("email"), "type": "single_user"},
    }
