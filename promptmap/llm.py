"""LLM backend resolution: client.py override or default LiteLLM via settings.yml."""

from __future__ import annotations

import importlib.util, os
from pathlib import Path
from types import ModuleType
from typing import Callable

CLIENT_FILENAME = "client.py"
_module_cache: dict[str, ModuleType] = {}


def client_path(map_dir: str) -> str: return os.path.join(os.path.dirname(map_dir), CLIENT_FILENAME)


def _load_client_file(candidate: str) -> ModuleType:
    resolved = os.path.realpath(candidate)
    if resolved not in _module_cache:
        spec = importlib.util.spec_from_file_location("_promptmap_user_client", candidate)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _module_cache[resolved] = mod
    return _module_cache[resolved]


def load_client_module(map_dir: str) -> ModuleType | None:
    return _load_client_file(c) if os.path.isfile(c := client_path(map_dir)) else None


def client_module_for(model_path: Path) -> ModuleType | None:
    if not model_path.is_file(): return None
    for parent in model_path.resolve().parents:
        if (cand := parent / CLIENT_FILENAME).is_file(): return _load_client_file(str(cand))
    return None


def try_load_client_module(map_dir: str) -> ModuleType | None:
    if os.path.isfile(os.path.join(os.path.dirname(os.path.normpath(map_dir)), "jinja_template_functions.py")):
        from promptmap.template_functions import load_project_file
        load_project_file(map_dir)
    try: return load_client_module(map_dir)
    except Exception: return None


def resolve_llm_call(map_dir: str) -> Callable[[str], str]:
    if (mod := load_client_module(map_dir)) is not None and hasattr(mod, "llm_call"): return mod.llm_call
    from promptmap.settings import SETTINGS_FILE, load_settings, model_aliases, resolve_model
    settings = load_settings(map_dir)
    if (target := resolve_model(settings)): return litellm_llm_call(*target, aliases=model_aliases(settings))
    if mod is not None:
        raise AttributeError(f"{client_path(map_dir)} was found but does not define an 'llm_call(prompt: str) -> str' function, and {SETTINGS_FILE} sets no provider and model.")
    raise FileNotFoundError(f"No LLM configured: {SETTINGS_FILE} (provider + model) or client.py (llm_call) is needed next to your map/ directory. Run `promptmap init --provider <name> --model <name>` to write settings.yml.")


def has_llm_backend(map_dir: str) -> bool:
    if (mod := try_load_client_module(map_dir)) is not None and hasattr(mod, "llm_call"): return True
    from promptmap.settings import load_settings, resolve_model
    try: return resolve_model(load_settings(map_dir)) is not None
    except Exception: return True


def _file_block(f) -> dict:
    import base64, mimetypes
    name, data = os.path.basename(getattr(f, "name", "file")), f.read()
    if isinstance(data, str): return {"type": "text", "text": f"--- {name} ---\n{data}"}
    mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
    if mime.startswith("text/") or mime in ("application/json", "application/octet-stream"):
        try: return {"type": "text", "text": f"--- {name} ---\n{data.decode('utf-8')}"}
        except UnicodeDecodeError: pass
    url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    return {"type": "image_url", "image_url": {"url": url}} if mime.startswith("image/") else {"type": "file", "file": {"file_data": url, "filename": name}}


def quiet_litellm():
    import litellm
    litellm.telemetry, litellm.turn_off_message_logging, litellm.suppress_debug_info = False, True, True
    litellm.success_callback, litellm.failure_callback = [], []
    return litellm


def litellm_model(provider: str, model: str) -> str:
    return model if model.startswith(provider + "/") else f"{provider}/{model}"


def litellm_llm_call(provider: str, model: str, aliases: dict[str, tuple[str, str]] | None = None, api_key: str | None = None) -> Callable:
    default_target, aliases = litellm_model(provider, model), dict(aliases or {})

    def target_for(cfg: dict | None) -> str:
        cfg = cfg or {}
        chosen = str(cfg.get("model") or "")
        if chosen in aliases: return litellm_model(*aliases[chosen])
        return litellm_model(str(cfg.get("provider") or provider), chosen or model) if (cfg.get("provider") or chosen) else default_target

    def llm_call(prompt: str, files: list | None = None, config: dict | None = None, messages: list[dict] | None = None):
        from promptmap.tokens import LLMResult
        if messages:
            sent = [dict(m) for m in messages]
            if files:
                first = next(i for i, m in enumerate(sent) if m["role"] == "user")
                sent[first]["content"] = [{"type": "text", "text": sent[first]["content"]}] + [_file_block(f) for f in files]
        else:
            sent = [{"role": "user", "content": ([{"type": "text", "text": prompt}] + [_file_block(f) for f in files]) if files else prompt}]
        resp = quiet_litellm().completion(model=target_for(config), messages=sent, **({"api_key": api_key} if api_key else {}))
        return LLMResult(resp.choices[0].message.content, spent_tokens=getattr(getattr(resp, "usage", None), "total_tokens", None))

    llm_call.__name__, llm_call.cache_identity = f"litellm_{provider}", default_target
    llm_call.cache_identity_for = lambda cfg: target_for(cfg) if str((cfg or {}).get("model") or "") in aliases else default_target
    return llm_call


def resolve_blob_store(map_dir: str):
    mod = try_load_client_module(map_dir)
    if (provider := getattr(mod, "blob_store", None) if mod is not None else None) is None: return None
    import inspect
    from promptmap.files import BlobStore
    store = provider() if (inspect.isfunction(provider) or inspect.isclass(provider)) else provider
    if not isinstance(store, BlobStore): raise TypeError(f"{client_path(map_dir)}: blob_store must provide put(), get() and exists(); got {type(store).__name__}.")
    return store


def resolve_cache_check(map_dir: str) -> Callable[..., bool] | None:
    return getattr(m, "cache_check", None) if (m := load_client_module(map_dir)) is not None else None


def resolve_classify_call(map_dir: str) -> Callable[[str, str], float] | None:
    return getattr(m, "classify_call", None) if (m := load_client_module(map_dir)) is not None else None


def resolve_test_judge(map_dir: str) -> str:
    if (judge := getattr(m, "test_judge", None) if (m := load_client_module(map_dir)) is not None else None) is None: return "llm"
    from promptmap.classifier import parse_judge
    return parse_judge(judge, f"{client_path(map_dir)} test_judge")
