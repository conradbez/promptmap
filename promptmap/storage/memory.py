"""In-memory storage backend for browser and test environments."""

from __future__ import annotations

import hashlib
import json
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any

from promptmap.run_ids import template_hash
from promptmap.tokens import add_tokens


class MemoryStorageBackend:
    def __init__(self) -> None:
        from promptmap.files import MemoryBlobStore
        self._runs: dict[str, dict[str, Any]] = {}
        self._results: dict[str, dict[str, dict[str, Any]]] = {}
        self._tests: dict[str, list[dict[str, Any]]] = {}
        self._cache: dict[str, str] = {}
        self._cache_rows: dict[str, dict[str, Any]] = {}
        self._chat_turns: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self._chat_threads: dict[str, int] = {}
        self._blob_store = MemoryBlobStore()

    def blob_store(self): return self._blob_store
    def transaction(self): return nullcontext()
    def init_db(self) -> None: return None

    def create_run(self, model_count: int, git_sha: str | None = None) -> str:
        run_id, now = str(uuid.uuid4()), _now()
        self._runs[run_id] = {
            "run_id": run_id, "run_date": now[:10], "created_at": now, "status": "running",
            "completed_at": None, "model_count": model_count, "git_sha": git_sha, "map_hash": None, "run_hash": None,
        }
        self._results[run_id], self._tests[run_id] = {}, []
        return run_id

    def record_run_ids(self, run_id: str, map_hash: str, run_hash: str) -> None:
        self._runs[run_id].update({"map_hash": map_hash, "run_hash": run_hash})

    def finish_run(self, run_id: str, status: str) -> None:
        self._runs[run_id].update({"status": status, "completed_at": _now()})

    def get_latest_successful_run(self) -> dict[str, Any] | None:
        matches = [r for r in self._runs.values() if r["status"] in {"success", "partial"}]
        return max(enumerate(matches), key=lambda ir: (ir[1]["created_at"], ir[0]))[1] if matches else None

    def record_test_result(self, run_id: str, r: Any) -> None:
        self._tests[run_id].append({
            "run_id": run_id, "test_name": r.test_name, "status": r.status,
            "prompt_rendered": r.prompt_rendered, "llm_output": r.llm_output,
            "error": r.error or None, "completed_at": _now(), "execution_ms": r.execution_ms,
        })

    def get_test_results(self, run_id: str) -> list[dict[str, Any]]:
        return list(self._tests.get(run_id, []))

    def get_model_outputs_from_run(self, run_id: str, model_names: list[str]) -> dict[str, str]:
        want = set(model_names)
        return {n: r.get("llm_output_validated") or r["llm_output"] for n, r in self._results.get(run_id, {}).items() if n in want and r["status"] == "success"}

    def get_cached_llm_output(self, cache_key: str) -> str | None:
        return self._cache.get(_prompt_hash(cache_key))

    def get_cached_token_usage(self, cache_key: str) -> int | None:
        row = self._cache_rows.get(_prompt_hash(cache_key))
        return None if row is None else add_tokens(row.get("spent_tokens"), row.get("cache_spent_tokens"))

    def get_previous_result(self, model_name: str, template_hash: str | None, exclude_run_id: str | None = None) -> dict[str, Any] | None:
        matches = [
            row for rid, res in self._results.items() if rid != exclude_run_id
            for row in res.values()
            if row.get("model_name") == model_name and row.get("template_hash") is not None
            and (template_hash is None or row.get("template_hash") == template_hash)
            and row.get("status") in ("success", "error")
        ]
        if not matches:
            return None
        _, row = max(enumerate(matches), key=lambda ir: (ir[1]["completed_at"], ir[0]))
        return {"run_id": row["run_id"], "status": row["status"], "prompt_rendered": row.get("prompt_rendered"), "llm_output": row.get("llm_output_validated") or row.get("llm_output"), "llm_output_raw": row.get("llm_output")}

    def upsert_model_pending(self, run_id: str, model_name: str, prompt_template: str, depends_on: list[str], model_type: str = "", config: dict | None = None) -> None:
        self._results[run_id][model_name] = {
            "run_id": run_id, "model_name": model_name, "status": "pending",
            "prompt_template": prompt_template, "template_hash": template_hash(prompt_template),
            "prompt_rendered": None, "prompt_hash": None, "llm_output": None, "llm_output_validated": None,
            "cached": False, "started_at": None, "completed_at": None, "execution_ms": None, "error": None,
            "depends_on": json.dumps(depends_on), "model_type": model_type,
            "config": json.dumps(config or {}, sort_keys=True),
            "spent_tokens": None, "cache_spent_tokens": None, "cache_label": None,
        }

    def mark_model_running(self, run_id: str, model_name: str) -> None:
        self._results[run_id][model_name].update({"status": "running", "started_at": _now()})

    def mark_model_success(self, run_id: str, model_name: str, prompt_rendered: str, llm_output: str, cache_key: str | None = None, cached: bool = False) -> None:
        row = self._results.setdefault(run_id, {}).setdefault(model_name, {})
        now, started, elapsed = _now(), row.get("started_at"), 0
        if started:
            try:
                elapsed = int((datetime.fromisoformat(now) - datetime.fromisoformat(started)).total_seconds() * 1000)
            except ValueError:
                pass
        h = _prompt_hash(cache_key or prompt_rendered)
        row.update({"status": "success", "prompt_rendered": prompt_rendered, "prompt_hash": h, "llm_output": llm_output, "completed_at": now, "execution_ms": elapsed, "cached": cached})
        self._cache[h], self._cache_rows[h] = llm_output, row

    def record_token_usage(self, run_id: str, model_name: str, spent_tokens: int | None = None, cache_spent_tokens: int | None = None) -> None:
        self._results.setdefault(run_id, {}).setdefault(model_name, {}).update({"spent_tokens": spent_tokens, "cache_spent_tokens": cache_spent_tokens})

    def record_validated_output(self, run_id: str, model_name: str, output: str) -> None:
        self._results.setdefault(run_id, {}).setdefault(model_name, {})["llm_output_validated"] = output

    def record_cache_label(self, run_id: str, model_name: str, label: str) -> None:
        self._results.setdefault(run_id, {}).setdefault(model_name, {})["cache_label"] = label

    def mark_model_error(self, run_id: str, model_name: str, error: str) -> None:
        self._results[run_id][model_name].update({"status": "error", "completed_at": _now(), "error": error})

    def mark_model_skipped(self, run_id: str, model_name: str) -> None:
        self._results[run_id][model_name]["status"] = "skipped"

    def get_run_results(self, run_id: str) -> list[dict[str, Any]]:
        return list(self._results.get(run_id, {}).values())

    def model_has_results(self, model_name: str) -> bool:
        return any(n == model_name or n.startswith(model_name + "[") for r in self._results.values() for n in r)

    def rename_model(self, old: str, new: str, retemplate: dict[str, tuple[str, str]] | None = None) -> int:
        hashes = {n: (template_hash(a), template_hash(b), b) for n, (a, b) in (retemplate or {}).items()}
        moved, old_json = 0, json.dumps(old)
        rename = lambda s: (new + s[len(old):]) if (s == old or s.startswith(old + "[")) else None
        for res in self._results.values():
            for n in list(res):
                if (target := rename(n)) is not None:
                    row = res.pop(n)
                    row["model_name"] = target
                    res[target] = row
                    moved += 1
            for row in res.values():
                if isinstance(deps := row.get("depends_on"), str) and old_json in deps:
                    row["depends_on"] = json.dumps([new if d == old else d for d in json.loads(deps)])
                if (ba := hashes.get(row.get("model_name"))) and row.get("template_hash") == ba[0]:
                    row["template_hash"], row["prompt_template"] = ba[1], ba[2]
        for n, t in list(self._chat_turns):
            if (target := rename(n)) is not None:
                self._chat_turns[(target, t)] = self._chat_turns.pop((n, t))
        for n in list(self._chat_threads):
            if (target := rename(n)) is not None:
                self._chat_threads[target] = self._chat_threads.pop(n)
        return moved

    def chat_thread(self, model_name: str) -> int: return self._chat_threads.get(model_name, 0)

    def get_chat_turns(self, model_name: str, thread: int | None = None) -> list[dict]:
        return [dict(t) for t in self._chat_turns.get((model_name, self.chat_thread(model_name) if thread is None else thread), [])]

    def commit_chat_turns(self, model_name: str, run_id: str, append: list[dict], replace_last: str | None = None) -> None:
        turns = self._chat_turns.setdefault((model_name, self.chat_thread(model_name)), [])
        if replace_last is not None and turns:
            turns[-1] = {**turns[-1], "content": replace_last, "run_id": run_id}
        turns.extend({"role": t["role"], "content": t["content"], "run_id": run_id} for t in append)

    def reset_chat(self, model_name: str) -> int:
        names = {model_name} | {n for n, _ in self._chat_turns if n.startswith(model_name + "[")}
        new_thread = 0
        for n in sorted(names):
            self._chat_threads[n] = max([t for m, t in self._chat_turns if m == n] + [self._chat_threads.get(n, -1)]) + 1
            if n == model_name:
                new_thread = self._chat_threads[n]
        return new_thread

    def clear_cache(self, models: list[str] | None = None, previous: bool = False) -> int:
        want, changed = None if models is None else set(models), 0
        for res in self._results.values():
            for row in res.values():
                if want is not None and row.get("model_name") not in want:
                    continue
                if row.get("prompt_hash") is None and not (previous and row.get("template_hash") is not None):
                    continue
                self._cache.pop(row.get("prompt_hash"), None)
                self._cache_rows.pop(row.get("prompt_hash"), None)
                row["prompt_hash"] = None
                if previous:
                    row["template_hash"] = None
                changed += 1
        return changed

    def get_latest_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        return sorted(reversed(list(self._runs.values())), key=lambda r: r["created_at"], reverse=True)[:limit]


def _now() -> str: return datetime.now(timezone.utc).isoformat(timespec="milliseconds")
def _prompt_hash(cache_key: str) -> str: return hashlib.sha256(cache_key.encode()).hexdigest()
