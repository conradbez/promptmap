"""Static analysis of .prompt files — fast AST/regex path with Jinja2 fallback."""

from __future__ import annotations

import ast, json, re, warnings

_REF_PATTERN = re.compile(r"""\bref\(\s*['"](\w+)(?:[.\[][^'"]*)?['"]\s*\)""")
_PROMPTDATA_PATTERN = re.compile(r"""\bpromptdata\(\s*['"](\w+)['"]\s*\)""")
_COMMENT_RE = re.compile(r"\{#.*?#\}", re.DOTALL)
_CONFIG_BLOCK = re.compile(r"\{\{-?\s*config\((.*?)\)\s*-?\}\}", re.DOTALL)
_BUILTIN_CONFIG_KEYS = frozenset({"output_format", "output_extension", "promptfiles", "model_type", "global_instruction", "each", "cache", "warm_start", "write_folder", "provider", "model"})
_JINJA_NAMES = {"true": True, "false": False, "none": None, "True": True, "False": False, "None": None}
_extra_config_keys: set[str] = set()
_CONFIG_ENV = None


class UnknownConfigKeyWarning(UserWarning): pass


def register_config_keys(*keys: str) -> None: _extra_config_keys.update(keys)


def known_config_keys(*, load_plugins: bool = True) -> set[str]:
    from promptmap.model_types import registered_config_keys
    return set(_BUILTIN_CONFIG_KEYS) | registered_config_keys(load=load_plugins) | _extra_config_keys


def warn_unknown_config_keys(config: dict, model_name: str, path: object = None) -> list[str]:
    if not config or all(k in known_config_keys(load_plugins=False) for k in config):
        return []
    known = known_config_keys(load_plugins=True)
    if not (unknown := [k for k in config if k not in known]):
        return []
    import difflib
    where, sorted_known = f"'{model_name}'" + (f" ({path})" if path else ""), sorted(known)
    for key in unknown:
        close = difflib.get_close_matches(key, sorted_known, n=1, cutoff=0.6)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        warnings.warn(f"Model {where}: config() key '{key}' is not recognised by promptmap and has no effect.{hint} Known keys: {', '.join(sorted_known)}. If a custom llm_call consumes it, call promptmap.register_config_keys('{key}') to silence this.", UnknownConfigKeyWarning, stacklevel=3)
    return unknown


class _Empty:
    def __str__(self): return ""
    def __repr__(self): return ""
    def __bool__(self): return False
    def __len__(self): return 0
    def __iter__(self): return iter(())
    def __getattr__(self, _): return _Empty()
    def __getitem__(self, _): return _Empty()


def extract_dependencies(src: str) -> list[str]:
    return list(dict.fromkeys(m.group(1) for m in _REF_PATTERN.finditer(src))) if "ref(" in src else []


def detect_used_promptdata(src: str) -> list[str]:
    return list(dict.fromkeys(m.group(1) for m in _PROMPTDATA_PATTERN.finditer(src))) if "promptdata(" in src else []


def _eval_jinja_literal(node: ast.AST):
    if isinstance(node, ast.Constant): return node.value
    if isinstance(node, ast.Name) and node.id in _JINJA_NAMES: return _JINJA_NAMES[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)) and isinstance(val := _eval_jinja_literal(node.operand), (int, float)):
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [_eval_jinja_literal(e) for e in node.elts]
        return items if isinstance(node, ast.List) else tuple(items)
    if isinstance(node, ast.Dict):
        return {_eval_jinja_literal(k): _eval_jinja_literal(v) for k, v in zip(node.keys, node.values) if k is not None}
    raise ValueError("non-literal")


def _fast_extract_config(source: str) -> dict[str, str] | None:
    clean = _COMMENT_RE.sub("", source) if "{#" in source else source
    if "{%" in clean: return None
    if not (matches := list(_CONFIG_BLOCK.finditer(clean))): return {}
    captured: dict[str, str] = {}
    for m in matches:
        try:
            call = ast.parse(f"config({m.group(1)})", mode="eval").body
            if not isinstance(call, ast.Call) or call.args: return None
            for kw in call.keywords:
                if kw.arg is None: return None
                v = _eval_jinja_literal(kw.value)
                captured[kw.arg] = json.dumps(v) if isinstance(v, (list, dict)) else str(v)
        except Exception: return None
    return captured


def extract_jinja_config(template_source: str) -> dict[str, str]:
    if "config(" not in template_source: return {}
    if (fast := _fast_extract_config(template_source)) is not None: return fast
    global _CONFIG_ENV
    if _CONFIG_ENV is None:
        from jinja2 import Environment, Undefined
        _CONFIG_ENV = Environment(keep_trailing_newline=True, undefined=Undefined, trim_blocks=True, lstrip_blocks=True)
    from promptmap.template_functions import config_stubs
    captured: dict[str, str] = {}
    def _config(**kw) -> str:
        for k, v in kw.items(): captured[k] = json.dumps(v) if isinstance(v, (list, dict)) else str(v)
        return ""
    rag_stubs = {}
    if "rag_" in template_source:
        from promptmap.rag import _CALL_PATTERN
        rag_stubs = {f"rag_{n}": (lambda *a, **kw: []) for n in dict.fromkeys(_CALL_PATTERN.findall(template_source))}
    ctx = {"config": _config, "ref": lambda *a, **kw: _Empty(), "promptdata": lambda *a, **kw: None, "return_list_RAG_results": lambda *a, **kw: [], "was_skipped": lambda *a, **kw: False, "previous": None, "previous_of": lambda *a, **kw: None, "skip_and_set_to_value": lambda value="": "", "skip_this_and_downstream": lambda value="": "", **config_stubs(), **rag_stubs}
    try: _CONFIG_ENV.from_string(template_source).render(**ctx)
    except Exception: pass
    return captured


parse_model_config = extract_jinja_config
