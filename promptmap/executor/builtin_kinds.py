"""Built-in model kinds ("", template, agent, coding_agent) with lazy agent imports."""

from __future__ import annotations

from typing import Any

from promptmap.model_types import ModelCall, ModelKind, register_model_kind

_MINI_SWE_KEYS = frozenset({"agent_model", "agent_step_limit", "agent_cost_limit"})


async def call_the_llm(rendered: str, call: ModelCall) -> Any:
    return await call.llm(rendered)


async def _lazy_agent(rendered: str, call: ModelCall) -> Any:
    from promptmap.executor.agent import run_agent
    return await run_agent(rendered, call)


async def _lazy_coding_agent(rendered: str, call: ModelCall) -> Any:
    from promptmap.executor.coding_agent import run_coding_agent
    return await run_coding_agent(rendered, call)


LLM = ModelKind(name="", exec_fn=call_the_llm)
TEMPLATE = ModelKind(name="template", exec_fn=None, accepts_global_instruction=False)
AGENT = ModelKind(name="agent", exec_fn=_lazy_agent, config_keys=_MINI_SWE_KEYS)
CODING_AGENT = ModelKind(
    name="coding_agent",
    exec_fn=_lazy_coding_agent,
    config_keys=_MINI_SWE_KEYS | {
        "jev_cache_threshold", "merge_max_files", "context_max_chars", "force_refresh",
        "warm_start", "project", "inherit_coding_folder", "project_instructions",
    },
    config_defaults={"warm_start": True, "write_folder": False},
)

from promptmap.model_types import _REGISTRY

for _kind in (LLM, TEMPLATE, AGENT, CODING_AGENT):
    if _kind.name not in _REGISTRY:
        register_model_kind(_kind)
