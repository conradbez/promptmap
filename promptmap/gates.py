"""Gate tests — *.testprompt tests that guard ``promptmap run`` unless ``config(gate=False)``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from promptmap.executor.executor import ModelRunResult, execute_run
from promptmap.executor.graph import DAG, UnknownModelError, _parse_promptfiles
from promptmap.executor.parser_initial import extract_dependencies, parse_model_config
from promptmap.files import split_model_path
from promptmap.model_spec import ModelSpec
from promptmap.storage.base import StorageBackend
from promptmap.tester import TestResult, execute_tests, load_tests


def is_gate(source: str) -> bool:
    return parse_model_config(source).get("gate", "true").strip().lower() not in ("false", "0", "no")


def load_gates(map_dir: str | Path = "map") -> dict[str, str]:
    return {name: src for name, src in load_tests(map_dir).items() if is_gate(src)}


def gate_reads(name: str, source: str, models: dict[str, ModelSpec]) -> list[str]:
    reads = extract_dependencies(source)
    for fn in _parse_promptfiles(parse_model_config(source)):
        up = split_model_path(fn, models)
        if up is not None and up[0] not in reads:
            reads.append(up[0])
    unknown = [m for m in reads if m not in models]
    if unknown:
        raise UnknownModelError(f"Gate test '{name}' references {', '.join(unknown)}, which is not a model.")
    return reads


def gate_upstream(gates: dict[str, str], models: dict[str, ModelSpec], dag: DAG) -> set[str]:
    needed: set[str] = set()
    for name, src in gates.items():
        for model in gate_reads(name, src, models):
            needed.add(model)
            needed |= dag.ancestors(model)
    return needed


@dataclass
class GatedRunResult:
    model_results: list[ModelRunResult] = field(default_factory=list)
    gate_results: list[TestResult] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)

    @property
    def gates_passed(self) -> bool:
        return all(r.status == "pass" for r in self.gate_results)


async def execute_gated_run(
    run_id: str,
    ordered_models: list[ModelSpec],
    gates: dict[str, str],
    gate_models: set[str],
    storage_backend: StorageBackend,
    llm_call: Callable,
    on_gates_start: Callable[[list[ModelSpec]], None] | None = None,
    on_test_start: Callable[[str], None] | None = None,
    on_test_done: Callable[[TestResult], None] | None = None,
    on_gates_done: Callable[[GatedRunResult], None] | None = None,
    judge: str = "llm",
    classify_call: Callable[[str, str], float] | None = None,
    test_promptfiles: dict[str, str] | None = None,
    **run_kwargs,
) -> GatedRunResult:
    first = [m for m in ordered_models if m.name in gate_models]
    rest = [m for m in ordered_models if m.name not in gate_models]
    skipped: set[str] = set()
    skip_downstream: set[str] = set()

    if on_gates_start:
        on_gates_start(first)
    first_results = await execute_run(
        run_id=run_id, ordered_models=first, storage_backend=storage_backend,
        llm_call=llm_call, skipped=skipped, skip_downstream=skip_downstream, **run_kwargs,
    )
    result = GatedRunResult(model_results=list(first_results))
    result.gate_results = execute_tests(
        run_id=run_id, tests=gates,
        model_outputs={r.model_name: r.llm_output for r in first_results if r.status == "success" and r.llm_output},
        storage_backend=storage_backend, on_test_start=on_test_start, on_test_done=on_test_done,
        llm_call=llm_call, promptdata=run_kwargs.get("promptdata"), promptfiles=test_promptfiles,
        judge=judge, classify_call=classify_call, secrets=run_kwargs.get("secrets"),
    )
    if not result.gates_passed or any(r.status == "error" for r in first_results):
        result.blocked = [m.name for m in rest]
    if on_gates_done:
        on_gates_done(result)
    if result.blocked:
        return result

    result.model_results += await execute_run(
        run_id=run_id, ordered_models=rest, storage_backend=storage_backend, llm_call=llm_call,
        preloaded_outputs={r.model_name: r.value for r in first_results if r.status == "success"},
        skipped=skipped, skip_downstream=skip_downstream, **run_kwargs,
    )
    return result
