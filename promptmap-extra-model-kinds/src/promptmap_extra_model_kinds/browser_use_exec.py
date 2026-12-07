"""
``browser_use`` — hand the rendered prompt to a `browser-use`_ agent, which does
the task in a real browser and replies with what it found.  Text in, text out.

.. _browser-use: https://github.com/browser-use/browser-use

Defaults: a **local** Chromium (a fresh temporary profile, deleted afterwards)
in a **visible window**, so you can watch it work.  Both can be changed per
model in ``config()``, or for the whole project in settings.yml::

    {{ config(model_type="browser_use", browser_headless=True) }}
    {{ config(model_type="browser_use", browser_cloud=True) }}   # BROWSER_USE_API_KEY

    # settings.yml
    browser_use:
      headless: true      # no window (CI, servers)
      cloud: false        # true: a Browser Use Cloud browser instead of a local one
      model: low          # an alias, provider/model, or a Pydantic AI string

Config keys (each overrides settings.yml's ``browser_use:`` block):

``browser_model``         the LLM driving the browser: a settings.yml alias
                          (``"low"``), ``provider/model`` as in settings.yml, or a
                          Pydantic AI string (``"openai:gpt-4o"``).  Defaults to
                          settings.yml's own provider/model; with neither,
                          browser-use's default (``bu-fast``, BROWSER_USE_API_KEY).
``browser_cloud``         True: a Browser Use Cloud browser.  Default False (local).
``browser_headless``      True: no window.  Default False (a visible window).  On
                          Linux with no display it runs headless anyway.
``browser_max_steps``     step cap for the agent (default 100).
``browser_allowed_domains``  list of domains the browser may visit
                          (``"example.com"``, ``"*.example.org"``).
``browser_report_usage``  True: the output is ``{"output": text, "files": [...],
                          "cost": USD, "n_calls": model requests,
                          "unpriced_calls": requests with no known price}``
                          instead of plain text, for a caller that budgets the
                          spend (browser-use calls its LLM itself, so promptmap's
                          llm_call never sees it).  0 when the result came from
                          the cache.  Default False.

``PROMPTMAP_BROWSER_HEADLESS=1`` / ``PROMPTMAP_BROWSER_CLOUD=1`` set the
defaults from the environment (e.g. headless in CI) below config() and
settings.yml.

Anything the browser downloads becomes this model's files.  Results go
through the prompt cache, keyed on the task and the resolved model and
browser, so an unchanged task does not re-run.

Needs ``pip install "promptmap[browser]"`` (browser-use, pinned exactly) and,
for a local browser, Chrome, Chromium or Edge installed.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from promptmap.model_types import ModelCall, ModelKind, register_model_kind

NAME = "browser_use"

CONFIG_KEYS = frozenset({
    "browser_model",
    "browser_cloud",
    "browser_headless",
    "browser_max_steps",
    "browser_allowed_domains",
    "browser_report_usage",
})

#: settings.yml block holding project-wide defaults.
SETTINGS_KEY = "browser_use"

#: LiteLLM provider name -> Pydantic AI's (browser-use 1.0 takes its strings).
_PYDANTIC_AI_PROVIDER = {
    "gemini": "google-gla",
    "vertex_ai": "google-vertex",
    "xai": "grok",
    "together_ai": "together",
    "azure": "azure",
}

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}


def _flag(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"{name} must be true or false, not {value!r}.")


def _setting(call_config: dict, project: dict, key: str, env: str | None = None, default: Any = None) -> Any:
    """config(browser_<key>) > settings.yml browser_use.<key> > $env > default."""
    if call_config.get(f"browser_{key}") is not None:
        return call_config[f"browser_{key}"]
    if project.get(key) is not None:
        return project[key]
    if env and os.environ.get(env) is not None:
        return os.environ[env]
    return default


def pydantic_ai_model(name: str, settings: dict) -> str:
    """*name* as a browser-use (Pydantic AI) model string.

    A settings.yml alias or ``provider/model`` (LiteLLM names, as in
    settings.yml) becomes ``provider:model``; a ``provider:model`` string is
    kept; a bare model name takes settings.yml's provider.
    """
    from promptmap.settings import model_aliases, resolve_model

    aliases = model_aliases(settings)
    if name in aliases:
        return _to_pydantic_ai(*aliases[name])
    head = name.split("/", 1)[0]
    if ":" in head:
        return name  # already 'openai:gpt-4o'
    if "/" in name:
        return _to_pydantic_ai(*name.split("/", 1))
    target = resolve_model(settings, model=name)
    return _to_pydantic_ai(*target) if target else name


def _to_pydantic_ai(provider: str, model: str) -> str:
    model = model[len(provider) + 1:] if model.startswith(provider + "/") else model
    return f"{_PYDANTIC_AI_PROVIDER.get(provider, provider)}:{model}"


def resolve_options(call: ModelCall) -> dict:
    """Model, browser and limits for this call, from config(), settings.yml and the environment."""
    from promptmap.settings import resolve_model, settings_for

    settings = settings_for(call.spec.path)
    project = settings.get(SETTINGS_KEY) or {}
    if not isinstance(project, dict):
        raise ValueError(f"settings.yml: '{SETTINGS_KEY}' must be a mapping like 'headless: true'.")
    config = call.spec.config

    model_name = _setting(config, project, "model")
    if model_name:
        llm = pydantic_ai_model(str(model_name), settings)
    else:
        default = resolve_model(settings)
        llm = _to_pydantic_ai(*default) if default else None

    cloud = _flag(_setting(config, project, "cloud", "PROMPTMAP_BROWSER_CLOUD", False), "browser_cloud")
    headless = _flag(_setting(config, project, "headless", "PROMPTMAP_BROWSER_HEADLESS", False), "browser_headless")
    if not cloud and not headless and not _has_display():
        headless = True  # nowhere to open a window: run anyway rather than fail
    domains = _setting(config, project, "allowed_domains")
    if isinstance(domains, str):  # config() values arrive as text; a list as JSON
        import json

        text = domains.strip()
        domains = json.loads(text) if text.startswith("[") else [d.strip() for d in text.split(",") if d.strip()]
    return {
        "llm": llm,
        "cloud": cloud,
        "headless": None if cloud else headless,
        "max_steps": int(_setting(config, project, "max_steps", default=100)),
        "allowed_domains": list(domains) if domains else None,
        "report_usage": _flag(config.get("browser_report_usage", False), "browser_report_usage"),
    }


def _has_display() -> bool:
    """False only on Linux/BSD with neither X11 nor Wayland (Docker, CI, SSH)."""
    if sys.platform in ("darwin", "win32"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


async def run_browser_use(rendered: str, call: ModelCall) -> Any:
    options = resolve_options(call)
    # The resolved choices join the key: repointing an alias, or switching
    # local/cloud, is a miss.  Headless is left out — same task, same answer.
    key = (
        f"{rendered}\x00browser_use:{options['llm']}|cloud={options['cloud']}"
        f"|steps={options['max_steps']}|domains={options['allowed_domains']}"
    )
    ran = []  # set when the browser really runs (not served from the prompt cache)

    async def work():
        ran.append(True)
        return await _work(rendered, call, options)

    value = await call.compute(key, compute=work)
    if options.get("report_usage") and isinstance(value, dict) and not ran:
        value = {**value, "cost": 0.0, "n_calls": 0, "unpriced_calls": 0}
    return value


async def _work(rendered: str, call: ModelCall, options: dict) -> Any:
    from promptmap.files import Dir, File, FileOutputError, Output

    with tempfile.TemporaryDirectory(prefix="promptmap-browser-") as tmp:
        result = await _exec_agent(rendered, options, Path(tmp), call.secrets)
        files = []
        downloads = Path(tmp) / "downloads"
        if downloads.is_dir():
            for path in sorted(downloads.iterdir()):
                if path.is_symlink():
                    raise FileOutputError(f"downloads/: refusing symlink '{path.name}'.")
                files.append(Dir(path) if path.is_dir() else File(path))  # bytes read now
    if result.get("text") is None:
        raise RuntimeError(
            f"browser_use '{call.spec.name}' did not finish ({result.get('status')}): "
            f"{result.get('error') or 'no answer'}"
        )
    text = result["text"]
    if options.get("report_usage"):
        requests = int(result.get("requests") or 0)
        cost = result.get("cost")
        return {"output": text, "files": files, "cost": float(cost or 0.0), "n_calls": requests,
                # browser-use leaves cost_usd None when it knows no price for the model
                "unpriced_calls": requests if cost is None else 0}
    return Output(text, files=files) if files else text


async def _exec_agent(task: str, options: dict, workspace: Path, secrets=None) -> dict:
    """Run browser-use and return its answer — a seam for tests."""
    # Same hygiene as the default LiteLLM backend: no telemetry (browser-use's
    # includes the URLs visited) and no logging setup of its own, unless the
    # user asked for them.
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
    os.environ.setdefault("BROWSER_USE_SETUP_LOGGING", "false")
    try:
        from browser_use import Agent, Browser
    except ImportError as exc:
        raise ImportError(
            "model_type='browser_use' needs browser-use: "
            "pip install 'promptmap[browser]' (or 'promptmap-extra-model-kinds[browser]')."
        ) from exc

    browser_kwargs: dict[str, Any] = {}
    if options["allowed_domains"]:
        browser_kwargs["allowed_domains"] = options["allowed_domains"]
    if options["cloud"]:
        browser = Browser("cloud", **browser_kwargs)
    else:
        browser = Browser("chromium", headless=bool(options["headless"]), **browser_kwargs)
    agent_kwargs: dict[str, Any] = {"browser": browser, "workspace": workspace}
    if options["llm"]:
        agent_kwargs["llm"] = _chat_model(options["llm"], secrets)
    agent = Agent(task, **agent_kwargs)
    try:
        history = await agent.run(max_steps=options["max_steps"])
    finally:
        try:
            await agent.close()
        except Exception:
            pass
    usage = getattr(history, "usage", None) or {}
    return {
        "text": history.final_result(),
        "status": getattr(history, "status", None),
        "error": getattr(history, "error", None),
        "cost": getattr(history, "cost_usd", None),
        "requests": usage.get("requests", 0) if isinstance(usage, dict) else 0,
    }


#: Pydantic AI provider prefix -> (browser-use Chat class, key variables it reads).
_KEYED_CHAT = {
    "openai": ("ChatOpenAI", ("OPENAI_API_KEY",)),
    "anthropic": ("ChatAnthropic", ("ANTHROPIC_API_KEY",)),
    "google-gla": ("ChatGoogle", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
}


def _chat_model(llm: str, secrets) -> Any:
    """*llm* as browser-use takes it, carrying a key from run(secrets=...) when one is given.

    Otherwise the model string itself: browser-use reads the provider's key
    from the environment (or .env), as LiteLLM does.
    """
    provider, _, model = llm.partition(":")
    if provider in _KEYED_CHAT and secrets:
        cls_name, names = _KEYED_CHAT[provider]
        key = next((secrets[n] for n in names if n in secrets), None)
        if key:
            import browser_use

            return getattr(browser_use, cls_name)(model, api_key=key)
    return llm


#: A browser agent, text in, text out.
KIND = register_model_kind(ModelKind(name=NAME, exec_fn=run_browser_use, config_keys=CONFIG_KEYS))
