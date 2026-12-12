"""Project settings (settings.yml, model aliases, provider/model interactive setup, .env)."""

from __future__ import annotations

import json, os, re, sys
from collections import Counter
from functools import cache
from pathlib import Path

SETTINGS_FILE, ALIASES_KEY = "settings.yml", "aliases"
_LITELLM_MODELS_FILE = "model_prices_and_context_window_backup.json"
_CHAT_MODES, _MAX_SHOWN = {"chat", "responses"}, 30
_ALTERNATIVES = {frozenset({"GOOGLE_API_KEY", "GEMINI_API_KEY"}): "GEMINI_API_KEY"}


def settings_path(map_dir: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(map_dir)), SETTINGS_FILE)


def load_settings(map_dir: str) -> dict:
    if not os.path.isfile(path := settings_path(map_dir)):
        return {}
    import yaml
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a mapping like 'provider: openai'.")
    return data


def settings_for(model_path: Path) -> dict:
    if not (model_path := Path(model_path)).is_file():
        return {}
    for parent in model_path.resolve().parents:
        if (cand := parent / SETTINGS_FILE).is_file():
            import yaml
            data = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            return data if isinstance(data, dict) else {}
    return {}


def model_aliases(settings: dict) -> dict[str, tuple[str, str]]:
    raw = settings.get(ALIASES_KEY) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{SETTINGS_FILE}: '{ALIASES_KEY}' must be a mapping like 'low: openai/gpt-4o-mini'.")
    aliases: dict[str, tuple[str, str]] = {}
    for name, val in raw.items():
        if isinstance(val, dict): provider, model = str(val.get("provider") or ""), str(val.get("model") or "")
        elif isinstance(val, str) and "/" in val: provider, model = val.split("/", 1)
        else: provider, model = "", ""
        if not provider.strip() or not model.strip():
            raise ValueError(f"{SETTINGS_FILE}: alias '{name}' needs a provider and a model, e.g. '{name}: openai/gpt-4o-mini' or '{name}: {{provider: openai, model: gpt-4o-mini}}'.")
        aliases[str(name)] = (provider.strip(), model.strip())
    return aliases


def resolve_model(settings: dict, provider: str | None = None, model: str | None = None) -> tuple[str, str] | None:
    aliases = model_aliases(settings)
    if model and str(model) in aliases:
        return aliases[str(model)]
    dm, dp = str(settings.get("model") or ""), str(settings.get("provider") or "")
    if not model and dm in aliases:
        return (str(provider) if provider else aliases[dm][0]), aliases[dm][1]
    p, m = str(provider or dp), str(model or dm)
    return (p, m) if p and m else None


def save_settings(root: Path, provider: str, model: str) -> Path:
    import yaml
    path = Path(root) / SETTINGS_FILE
    data = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}
    data.update(provider=provider, model=model)
    hdr = "# LLM used by `promptmap run` when there is no client.py (called via LiteLLM).\n# Optional aliases: aliases: {low: openai/gpt-4o-mini}\n"
    path.write_text(hdr + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@cache
def _provider_models() -> dict[str, list[str]]:
    import importlib.util
    spec = importlib.util.find_spec("litellm")
    if spec is None or not spec.submodule_search_locations:
        return {}
    try:
        prices = json.loads((Path(next(iter(spec.submodule_search_locations))) / _LITELLM_MODELS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    models: dict[str, set[str]] = {}
    for name, info in prices.items():
        if isinstance(info, dict) and info.get("mode") in _CHAT_MODES and "*" not in name and (p := info.get("litellm_provider")):
            models.setdefault(p, set()).add(name[len(p) + 1:] if name.startswith(p + "/") else name)
    return {p: sorted(names) for p, names in sorted(models.items())}


def supported_providers() -> list[str]: return list(_provider_models())
def provider_models(provider: str) -> list[str]: return list(_provider_models().get(provider, []))
def is_interactive() -> bool: return sys.stdin.isatty()


def is_known_provider(provider: str) -> bool:
    if provider in _provider_models(): return True
    import litellm
    return provider in litellm.provider_list


def filter_options(options: list[str], query: str) -> list[str]:
    words = query.lower().split()
    return [o for o in options if all(w in o.lower() for w in words)]


def _prompt_text(label: str, options: list[str]) -> str:
    if label == "Provider" and "anthropic" in options: ex = "anthropic"
    else:
        words = Counter(m.group() for o in options if (m := re.match(r"[a-z]+", o.rsplit("/", 1)[-1].lower())) and len(m.group()) > 2)
        ex = words.most_common(1)[0][0] if words else ""
    return f"{label} (type to filter, e.g. {ex})" if ex else f"{label} (type to filter)"


def _live_choose(label: str, options: list[str], allow_custom: bool, accept=None) -> str:
    import click, questionary
    from prompt_toolkit.completion import Completer, Completion

    class _Words(Completer):
        def get_completions(self, doc, _):
            t = doc.text_before_cursor
            for opt in filter_options(options, t)[:200]: yield Completion(opt, start_position=-len(t))

    def validate(text: str):
        t = text.strip()
        if not t or t in options or (accept is not None and accept(t)): return True
        m = filter_options(options, t)
        return True if (len(m) == 1 or (allow_custom and not m)) else (f"{len(m)} matches, pick one with ↑↓" if m else f"Unknown {label.lower()}")

    ans = questionary.autocomplete(_prompt_text(label, options), choices=options, completer=_Words(), validate=validate, validate_while_typing=False, complete_while_typing=True).ask()
    if ans is None: raise click.Abort()
    ans = ans.strip()
    return m[0] if (ans and ans not in options and len(m := filter_options(options, ans)) == 1) else ans


def choose(label: str, options: list[str], allow_custom: bool, accept=None) -> str:
    import click
    if options and sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM") != "dumb":
        return _live_choose(label, options, allow_custom, accept)

    if not options:
        return click.prompt(label, default="", show_default=False).strip()
    shown = options
    while True:
        for i, opt in enumerate(shown[:_MAX_SHOWN], 1): click.echo(f"  {i:>3}. {opt}")
        if len(shown) > _MAX_SHOWN: click.echo(f"  ... {len(shown) - _MAX_SHOWN} more")
        ans = click.prompt(_prompt_text(label, options), default="", show_default=False).strip()
        if not ans: return ""
        if ans.isdigit() and 1 <= int(ans) <= min(len(shown), _MAX_SHOWN): return shown[int(ans) - 1]
        if ans in options or (accept is not None and accept(ans)): return ans
        matches = filter_options(options, ans)
        if len(matches) == 1 and click.confirm(f"Use {matches[0]}?", default=True): return matches[0]
        if len(matches) > 1: click.echo(f"{len(matches)} matches for '{ans}':"); shown = matches; continue
        if allow_custom and not matches and click.confirm(f"No match. Use '{ans}' anyway?", default=False): return ans
        click.echo("No match."); shown = options


def ask_provider() -> str: return choose("Provider", supported_providers(), allow_custom=False, accept=is_known_provider)
def ask_model(provider: str) -> str: return choose("Model", provider_models(provider), allow_custom=True)


def setup_llm(root: Path, *, provider: str | None = None, model: str | None = None, interactive: bool = False, api_key: str | None = None, env_values: dict[str, str] | None = None, current: dict | None = None, validate_provider: bool = True) -> list[str]:
    current = current or {}
    if provider is not None:
        provider = provider.strip().lower()
        if provider and validate_provider and not is_known_provider(provider):
            raise ValueError(f"unknown provider '{provider}'. Choose one of: {', '.join(supported_providers())}")
    elif current.get("provider"): provider = str(current["provider"])
    else: provider = ask_provider() if interactive else ""

    if model is None:
        if current.get("model") and current.get("provider") == provider: model = str(current["model"])
        elif interactive and provider: model = ask_model(provider)
        else: model = ""
    model = model.strip()
    path = save_settings(root, provider, model)
    notes = [f"{path}: " + (f"{provider}/{model}" if provider and model else "blank — set provider and model before running")]

    values = dict(env_values or {})
    if api_key:
        names = provider_env_vars(provider, model) if provider else []
        if not names:
            raise ValueError(f"can't tell which variable --api-key is for provider '{provider or '(none)'}'; use --env NAME=VALUE instead.")
        values[next((n for n in names if "KEY" in n), names[0])] = api_key
    env_path = Path(root) / ".env"
    for name, value in values.items():
        _set_env_line(env_path, name, value)
        notes.append(f"{env_path}: {name}")
    if values: _gitignore_env(Path(root))
    if provider: notes += ensure_env_keys(root, provider, model, ask=interactive)
    return notes


def provider_env_vars(provider: str, model: str) -> list[str]:
    from unittest import mock
    from promptmap.llm import litellm_model, quiet_litellm
    try:
        with mock.patch.dict(os.environ, clear=True):
            names = quiet_litellm().validate_environment(litellm_model(provider, model))["missing_keys"]
    except Exception:
        return []
    for group, keep in _ALTERNATIVES.items():
        if group <= set(names):
            names = [n for n in names if n not in group or n == keep]
    return list(dict.fromkeys(names))


def _read_env(path: Path) -> dict[str, str]:
    if not path.is_file(): return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip().removeprefix("export ").strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip().strip("'\"")
    return out


def _set_env_line(path: Path, name: str, value: str) -> None:
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        bare = line.strip().removeprefix("export ").strip()
        if "=" in bare and bare.split("=", 1)[0].strip() == name:
            lines[i] = f"{name}={value}"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return
    path.write_text(f"{text}{'' if not text or text.endswith(chr(10)) else chr(10)}{name}={value}\n", encoding="utf-8")


def ensure_env_keys(root: Path, provider: str, model: str, ask: bool) -> list[str]:
    path, notes = Path(root) / ".env", []
    for name in provider_env_vars(provider, model):
        existing = _read_env(path)
        if existing.get(name) or os.environ.get(name): continue
        value = ""
        if ask:
            import click
            if click.confirm(f"Paste your {name} now? (or add it to .env later)", default=False):
                value = click.prompt(name, default="", show_default=False, hide_input=True).strip()
        if value or name not in existing:
            _set_env_line(path, name, value)
            notes.append(f"{path}: {name}" + ("" if value else " (blank — fill it in before running)"))
    if notes: _gitignore_env(Path(root))
    return notes


def _gitignore_env(root: Path) -> None:
    path = root / ".gitignore"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if ".env" not in {line.strip().lstrip("/") for line in text.splitlines()}:
        path.write_text(f"{text}{'' if not text or text.endswith(chr(10)) else chr(10)}.env\n", encoding="utf-8")
