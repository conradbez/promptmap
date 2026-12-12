"""Classifier judging and cache_check helper for promptmap."""

from __future__ import annotations

import json
import os
from typing import Callable

JUDGES = ("llm", "classifier")
DEFAULT_THRESHOLD = 0.5
SEPARATOR = "---"
ClassifyCall = Callable[[str, str], float]

CACHE_QUESTION = (
    "The same prompt template was filled in with different input data. Is the "
    "previous answer still a good answer to the new prompt, so that asking again is not worth it?"
)


def split_question(rendered: str) -> tuple[str, str]:
    lines = rendered.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == SEPARATOR:
            q, s = "\n".join(lines[:i]).strip(), "\n".join(lines[i + 1:]).strip()
            if not q:
                raise ValueError("Classifier test has no question above the '---' line.")
            if not s:
                raise ValueError("Classifier test has nothing to judge below the '---' line.")
            return q, s
    raise ValueError("Classifier test needs a '---' line: the question goes above it and the text to judge below it.")


def parse_judge(value: str, where: str) -> str:
    if value not in JUDGES:
        raise ValueError(f"{where}: judge must be one of {', '.join(JUDGES)}; got {value!r}.")
    return value


def parse_threshold(value: str | None) -> float:
    if value is None:
        return DEFAULT_THRESHOLD
    try:
        t = float(value)
    except ValueError:
        raise ValueError(f"threshold must be a number between 0 and 1; got {value!r}.") from None
    if not 0 <= t <= 1:
        raise ValueError(f"threshold must be between 0 and 1; got {t}.")
    return t


def systemone_classifier(
    model: str | None = None, base_url: str | None = None, api_key: str | None = None, timeout: float = 30.0,
) -> ClassifyCall:
    base = (base_url or os.environ.get("TYPESAFE_BASE_URL") or "https://api.typesafe.ai").rstrip("/")
    model = model or os.environ.get("TYPESAFE_DEFAULT_MODEL") or "jev-latest"
    key = api_key if api_key is not None else os.environ.get("TYPESAFE_API_KEY")

    def classify_call(state: str, question: str) -> float:
        import urllib.error
        import urllib.request

        body = json.dumps({"model": model, "state": state, "questions": {"pass": {"type": "noul", "instructions": question}}}).encode()
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        req = urllib.request.Request(f"{base}/v1/systemone", data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{base}/v1/systemone returned {exc.code}: {exc.read().decode(errors='replace')[:500]}") from None
        try:
            return float(data["answers"]["pass"]["noul"])
        except (KeyError, TypeError, ValueError):
            raise RuntimeError(f"Unexpected /v1/systemone response: {data!r}"[:500]) from None

    return classify_call


def classifier_cache_check(classify_call: ClassifyCall, threshold: float = DEFAULT_THRESHOLD, question: str = CACHE_QUESTION) -> Callable:
    threshold = parse_threshold(str(threshold))

    def cache_check(prompt: str, previous) -> bool:
        state = f"PREVIOUS PROMPT:\n{previous.prompt}\n\nNEW PROMPT:\n{prompt}\n\nPREVIOUS ANSWER:\n{previous.output}"
        return float(classify_call(state, question)) >= threshold

    return cache_check
