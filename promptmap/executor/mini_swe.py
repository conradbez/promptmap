"""mini-swe-agent harness shared by agent and coding_agent kinds."""

from __future__ import annotations

import json, os, time
from pathlib import Path
from promptmap import agent_step_cache
from promptmap.model_types import ModelCall, report_progress
from promptmap.tokens import add_tokens

CONFIG_KEYS = frozenset({"agent_model", "agent_step_limit", "agent_cost_limit"})
SUBMIT_COMMAND = r'''printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n%s\n' "<your final output>"'''
_BARE_SUBMIT = "`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`"
_SUBMIT_INSTRUCTION = f"\n\nWhen you are done, submit your final output (the answer to pass on to the next\nstep): COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT on the first line, the output after\nit.  Use this command on its own, never chained with && or ; to another command\n(finish writing and checking files first):\n\n    {SUBMIT_COMMAND}\n"
_BUDGET_TEMPLATE = "\n{%- if step_limit or cost_limit %}\n<budget>{%- if step_limit %} Step {{ n_model_calls }} of {{ step_limit }} ({{ step_limit - n_model_calls }} left).{% endif %}{%- if cost_limit %} ${{ '%.2f' % model_cost }} of ${{ '%.2f' % cost_limit }} spent.{% endif %}{%- if step_limit and step_limit - n_model_calls <= 1 %} Your next response is your last: submit your final output now.{%- else %} Submit your final output before you run out; work cut off by a limit is lost.{% endif %}\n</budget>\n{%- endif %}"


def run_mini_swe(task: str, call: ModelCall, workdir: Path) -> dict:
    os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
    try:
        import yaml
        from minisweagent import package_dir
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.environments.local import LocalEnvironment
    except ImportError as exc:
        raise ImportError(f'model_type="{call.spec.model_type}" needs mini-swe-agent: pip install mini-swe-agent') from exc
    from promptmap.llm import quiet_litellm
    quiet_litellm()
    step_limit = call.spec.config_int("agent_step_limit", 0)

    class _Agent(DefaultAgent):
        def query(self) -> dict:
            msg = super().query()
            report_progress(call.spec.name, self.n_calls, step_limit)
            return msg

    defaults = submit_with_output(yaml.safe_load((package_dir / "config" / "default.yaml").read_text()))
    model = _agent_model(agent_model_name(call.spec), defaults["model"] | {"observation_template": defaults["model"]["observation_template"] + _BUDGET_TEMPLATE})
    spend = meter_model(model)
    agent_step_cache.wrap_query(model, call.spec.name)
    agent = _Agent(model, LocalEnvironment(cwd=str(workdir), **defaults["environment"]), **defaults["agent"] | {"step_limit": step_limit, "cost_limit": float(call.spec.config.get("agent_cost_limit", 3.0))})
    t0 = time.monotonic()
    result = agent.run(task + _SUBMIT_INSTRUCTION)
    return {"output": result.get("submission", ""), "logs": json.loads(json.dumps(agent.messages, default=str)), "time_run": round(time.monotonic() - t0, 3), "cost": round(spend.cost, 8), "n_calls": spend.calls, "unpriced_calls": spend.unpriced, "spent_tokens": spend.tokens}


class Spend:
    def __init__(self) -> None: self.cost, self.calls, self.unpriced, self.tokens, self.fresh = 0.0, 0, 0, None, False


def meter_model(model) -> Spend:
    spend = Spend()
    query, price = getattr(model, "_query", None), getattr(model, "_calculate_cost", None)
    if query is None or price is None: return spend
    if (cfg := getattr(model, "config", None)) is not None and hasattr(cfg, "cost_tracking"):
        try: cfg.cost_tracking = "ignore_errors"
        except Exception: pass

    def fresh_query(messages, **kw):
        resp = query(messages, **kw); spend.fresh = True; return resp

    def priced(response) -> dict:
        fresh, spend.fresh = spend.fresh, False
        if not fresh: return {"cost": 0.0}
        try: cost = float((price(response) or {}).get("cost") or 0.0)
        except Exception: cost = 0.0
        if cost <= 0:
            usage = getattr(response, "usage", None)
            cost = float((usage.get("cost") if isinstance(usage, dict) else getattr(usage, "cost", None)) or 0.0)
        spend.calls += 1; spend.cost += cost; spend.unpriced += 0 if cost > 0 else 1
        spend.tokens = add_tokens(spend.tokens, _usage_tokens(response))
        return {"cost": cost}

    model._query, model._calculate_cost = fresh_query, priced
    return spend


def _usage_tokens(response) -> int | None:
    if (usage := getattr(response, "usage", None)) is None: return None
    get = usage.get if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    total = get("total_tokens")
    if not total:
        parts = [get("prompt_tokens"), get("completion_tokens")]
        total = sum(int(x) for x in parts if x) if any(parts) else None
    try: return None if total is None else int(total)
    except (TypeError, ValueError): return None


def submit_with_output(defaults: dict) -> dict:
    out = {s: dict(v) if isinstance(v, dict) else v for s, v in defaults.items()}
    for sec, key in (("agent", "instance_template"), ("agent", "system_template"), ("model", "format_error_template")):
        if isinstance(t := out.get(sec, {}).get(key), str): out[sec][key] = t.replace(_BARE_SUBMIT, f"`{SUBMIT_COMMAND}`")
    return out


def agent_model_name(spec) -> str | None:
    if spec.config.get("agent_model"): return resolve_alias(spec, str(spec.config["agent_model"]))
    from promptmap.llm import litellm_model
    from promptmap.settings import resolve_model, settings_for
    target = resolve_model(settings_for(spec.path)) if getattr(spec, "path", None) else None
    return litellm_model(*target) if target is not None else (os.getenv("MSWEA_MODEL_NAME") or None)


def resolve_alias(spec, name: str | None) -> str | None:
    if not name: return name
    from promptmap.llm import litellm_model
    from promptmap.settings import model_aliases, settings_for
    aliases = model_aliases(settings_for(spec.path))
    return litellm_model(*aliases[name]) if name in aliases else name


def _agent_model(name: str | None, model_cfg: dict):
    from minisweagent.models import get_model
    return get_model(name, model_cfg)
