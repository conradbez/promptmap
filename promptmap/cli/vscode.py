import json
import os
from pathlib import Path


def is_running_in_vscode() -> bool:
    return os.environ.get("TERM_PROGRAM") == "vscode"


def setup_vscode_associations() -> None:
    path = Path(".vscode") / "settings.json"
    path.parent.mkdir(exist_ok=True)
    try:
        settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except json.JSONDecodeError:
        settings = {}
    assoc = settings.setdefault("files.associations", {})
    assoc.update({"*.prompt": "jinja", "*.prompt.jinja": "jinja", "*.testprompt": "jinja"})
    path.write_text(json.dumps(settings, indent=4), encoding="utf-8")
