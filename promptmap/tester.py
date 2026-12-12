"""promptmap test runner — executes *.testprompt tests and YAML case expectations."""

from __future__ import annotations

import json, os, time
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Mapping

from promptmap.executor.parser_initial import parse_model_config
from promptmap.executor.parser_model import render_prompt
from promptmap.promptparams import TestCase
from promptmap.secrets import Secrets
from promptmap.storage.base import StorageBackend

TEST_SUFFIX, TEST_ROW_TYPE = ".testprompt", "test"


class TestResult:
    __slots__ = ("test_name", "status", "prompt_rendered", "llm_output", "error", "execution_ms", "param_label", "judge", "score")

    def __init__(self, test_name: str, status: str, prompt_rendered: str = "", llm_output: str = "", error: str = "", execution_ms: int = 0, param_label: str = "", judge: str = "llm", score: float | None = None) -> None:
        self.test_name, self.status, self.prompt_rendered, self.llm_output = test_name, status, prompt_rendered, llm_output
        self.error, self.execution_ms, self.param_label, self.judge, self.score = error, execution_ms, param_label, judge, score

    def __repr__(self) -> str: return f"TestResult(test_name={self.test_name!r}, status={self.status!r})"


def load_tests(map_dir: str | Path = "map") -> dict[str, str]:
    root = Path(map_dir)
    if not root.is_dir(): return {}
    tests: dict[str, str] = {}
    for dp, _, fns in os.walk(root):
        for fn in sorted(fns):
            if fn.endswith(TEST_SUFFIX):
                p = Path(dp) / fn
                if p.stem in tests: raise ValueError(f"Duplicate test name '{p.stem}' in '{root}'.")
                tests[p.stem] = p.read_text(encoding="utf-8")
    return tests


def _parse_pass(llm_output: str) -> bool:
    t = llm_output.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        t = "\n".join(lines[1:-1] if len(lines) > 2 else lines).strip()
    try: data = json.loads(t)
    except (json.JSONDecodeError, ValueError): return False
    return isinstance(data, dict) and data.get("results") == "pass"


def _open_test_files(source: str, model_outputs: dict, promptfiles: dict[str, str | list[str]] | None) -> list | None:
    from promptmap.executor.graph import _parse_promptfiles
    from promptmap.files import iter_files, select_path, split_model_path
    open_run = lambda v: [open(p, "rb") for p in (v if isinstance(v, list) else [v])]
    if not (declared := _parse_promptfiles(parse_model_config(source))):
        return [f for v in promptfiles.values() for f in open_run(v)] if promptfiles else None
    opened: list = []
    for name in declared:
        if (up := split_model_path(name, model_outputs)) is not None:
            if not (found := [f for _, f in iter_files(select_path(model_outputs[up[0]], up[1], name))]):
                raise ValueError(f"Test attaches promptfile '{name}', but model '{up[0]}' produced no files there.")
            opened.extend(f.open() for f in found)
        elif not promptfiles or name not in promptfiles:
            raise ValueError(f"Test declares promptfile '{name}' in config but it is neither a model nor a provided promptfile. Pass it via --promptfile {name}=path.")
        else: opened.extend(open_run(promptfiles[name]))
    return opened or None


def _store_verdict(storage, run_id, name, source, rendered, output, cache_key) -> None:
    storage.upsert_model_pending(run_id, name, source, [], model_type=TEST_ROW_TYPE)
    storage.mark_model_success(run_id, name, rendered, output, cache_key=cache_key)


def _parsed_json(v):
    if isinstance(v, str) and v.lstrip()[:1] in ("{", "["):
        try: return json.loads(v)
        except ValueError: pass
    return v


def _invoke_llm(rendered: str, llm_call: Callable, files: list | None = None, secrets: Secrets | None = None) -> str:
    import inspect
    from promptmap.tokens import split_usage
    params, kw = inspect.signature(llm_call).parameters, {}
    if files and "files" in params: kw["files"] = files
    if "secrets" in params: kw["secrets"] = secrets if secrets is not None else Secrets()
    return split_usage(llm_call(rendered, **kw))[0]


def _run_classifier_test(run_id: str, display_name: str, label: str, rendered: str, config: dict, storage: StorageBackend, classify_call) -> TestResult:
    from promptmap.classifier import parse_threshold, split_question
    from promptmap.executor.graph import _parse_promptfiles
    if classify_call is None: raise ValueError("Test is classifier-judged but client.py defines no 'classify_call(state, question) -> float'. See promptmap.systemone_classifier().")
    if _parse_promptfiles(config): raise ValueError('Classifier tests cannot attach promptfiles; judge this test with judge="llm".')
    threshold = parse_threshold(config.get("threshold"))
    question, state = split_question(rendered)
    cache_key = "\x00".join(("classifier", question, state))
    if (cached := storage.get_cached_llm_output(cache_key)) is not None: output, ms = cached, 0
    else:
        t0 = time.monotonic()
        output, ms = json.dumps({"p_yes": float(classify_call(state, question))}), int((time.monotonic() - t0) * 1000)
        _store_verdict(storage, run_id, display_name, rendered, rendered, output, cache_key)
    score = json.loads(output)["p_yes"]
    return TestResult(display_name, "pass" if score >= threshold else "fail", rendered, output, execution_ms=ms, param_label=label, judge="classifier", score=score)


def execute_tests(
    run_id: str, tests: dict[str, str], model_outputs: dict[str, str], storage_backend: StorageBackend,
    on_test_start: Callable[[str], None] | None = None, on_test_done: Callable[[TestResult], None] | None = None,
    llm_call: Callable[[str], str] | None = None, cases: list[TestCase] | None = None,
    promptdata: dict | None = None, promptfiles: dict[str, str | list[str]] | None = None,
    param_label: str = "", judge: str = "llm", classify_call: Callable[[str, str], float] | None = None,
    expect: dict | None = None, secrets: Mapping[str, str] | None = None,
) -> list[TestResult]:
    if judge != "llm":
        from promptmap.classifier import parse_judge
        parse_judge(judge, "execute_tests")
    secrets = secrets if isinstance(secrets, Secrets) else Secrets(secrets)
    if tests and llm_call is None and judge == "llm":
        raise ValueError("llm_call must be provided to execute_tests(). Use promptmap.llm.resolve_llm_call(map_dir).")
    from promptmap.expectations import mismatches
    from promptmap.files import FileOutputError, blob_store_for, decode_output
    blobs = blob_store_for(storage_backend)

    def _dec(raw):
        if not isinstance(raw, str): return raw
        try: return _parsed_json(decode_output(raw, blobs))
        except FileOutputError: return raw

    decoded = {n: _dec(v) for n, v in model_outputs.items()}
    work = [(f"{tn}[{c.name}]", c.name, tests[tn], c.promptdata or None, c.promptfiles or None) for tn in sorted(tests) for c in cases] if cases else [(f"{tn}[{param_label}]" if param_label else tn, param_label, tests[tn], promptdata, promptfiles) for tn in sorted(tests)]
    results: list[TestResult] = []
    with getattr(storage_backend, "transaction", nullcontext)():
        for label, exps in ([(c.name, c.expect) for c in cases] if cases else [(param_label, expect or {})]):
            for model, expected in exps.items():
                name = f"expect.{model}" + (f"[{label}]" if label else "")
                if on_test_start: on_test_start(name)
                fails = mismatches(decoded[model], expected, model) if model in decoded else [f"{model}: missing model output"]
                status = "fail" if fails else "pass"
                res = TestResult(name, status, json.dumps(expected, ensure_ascii=False), json.dumps({"results": status, "reason": "\n".join(fails)}), "\n".join(fails), param_label=label, judge="assertion")
                storage_backend.record_test_result(run_id, res); results.append(res)
                if on_test_done: on_test_done(res)
        for dname, label, source, pd, pf in work:
            if on_test_start: on_test_start(dname)
            try:
                rendered, _ = render_prompt(source, decoded, promptdata=pd, model_name=dname)
                config = parse_model_config(source)
                if "judge" in config:
                    from promptmap.classifier import parse_judge
                    tj = parse_judge(config["judge"], f"Test '{dname}'")
                else: tj = judge
                if tj == "classifier": res = _run_classifier_test(run_id, dname, label, rendered, config, storage_backend, classify_call)
                else:
                    if llm_call is None: raise ValueError("Test is LLM-judged but no llm_call was provided.")
                    files = _open_test_files(source, decoded, pf)
                    if files: from promptmap.executor.run_context import _files_hash; ck = rendered + "\x00" + _files_hash(files)
                    else: ck = rendered
                    if (cached := storage_backend.get_cached_llm_output(ck)) is not None: out, ms = cached, 0
                    else:
                        t0 = time.monotonic()
                        out, ms = _invoke_llm(rendered, llm_call, files, secrets), int((time.monotonic() - t0) * 1000)
                        _store_verdict(storage_backend, run_id, dname, source, rendered, out, ck)
                    res = TestResult(dname, "pass" if _parse_pass(out) else "fail", rendered, out, execution_ms=ms, param_label=label)
            except Exception as exc: res = TestResult(dname, "error", error=str(exc), param_label=label)
            storage_backend.record_test_result(run_id, res); results.append(res)
            if on_test_done: on_test_done(res)
    return results
