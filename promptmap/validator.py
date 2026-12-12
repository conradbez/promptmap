"""Per-model Python validators from validation/<model>.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable


def load_validators(validation_dir: str | Path) -> dict[str, Callable[[str, str], Any]]:
    vdir = Path(validation_dir)
    if not vdir.exists():
        return {}
    validators: dict[str, Callable[[str, str], Any]] = {}
    for py_file in sorted(vdir.glob("*.py")):
        model_name = py_file.stem
        spec = importlib.util.spec_from_file_location(f"promptmap_validator_{model_name}", py_file)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"promptmap_validator_{model_name}"] = module
        spec.loader.exec_module(module)
        if not hasattr(module, "validate"):
            raise AttributeError(f"Validation file '{py_file}' must define a 'validate(prompt: str, result: str) -> Any' function.")
        validators[model_name] = module.validate
    return validators


def run_validator(model_name: str, validators: dict[str, Callable[[str, str], Any]], prompt: str, result: str) -> Any:
    validator = validators.get(model_name)
    if validator is None:
        return result
    try:
        validated = validator(prompt, result)
    except Exception as exc:
        raise ValueError(f"Validator for '{model_name}' raised an exception: {exc}") from exc
    if validated is False:
        raise ValueError(f"Validator for '{model_name}' returned False — output did not pass validation.")
    return validated
