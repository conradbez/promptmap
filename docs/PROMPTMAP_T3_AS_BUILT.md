# Promptmap with T3 Code: as built

Companions: [MVP specification](PROMPTMAP_T3_MVP_SPEC.md) (behavior, A1–A12), [implementation plan](PROMPTMAP_T3_IMPLEMENTATION_PLAN.md) (intended order). This document records what `promptmap-t3` 0.1.0 actually is, stage by stage, and where it departs from the plan. Operating instructions are in [promptmap-t3/README.md](../promptmap-t3/README.md).

Built on branch `docs/promptmap-t3-mvp`, commit `3287671`, 2026-12-14. Tracked as beads `prompt-build-tool-for-LLMs-bx6` (closed).

## Summary

| | Plan | As built |
| --- | --- | --- |
| Package | `promptmap-t3`, `pm-t3` CLI, local map view | Same: `promptmap-t3/`, hatchling, deps `click` and `pyyaml` only |
| T3 adapter | T3 external MCP API | **Host CLI** (`~/.t3/bin/t3` v0.1.15) behind a `T3Adapter` protocol |
| Scheduler | One sequential coordinator, no T3 Workflows | Same |
| State | SQLite, transactions, project lock | Same: `.promptmap/t3/state.sqlite`, schema v1, `fcntl` lock |
| Reuse of core Promptmap | Reuse parsing/DAG validation where possible | **None**: the package has its own manifest loader and graph validation |
| Demo | Six nodes, executable landmarks | Same: `examples/agency-pivot` |
| Evidence | A1–A12 deterministic, live demo | 39 deterministic tests pass; A1, A2, A4 also confirmed live |

## Departures from the plan

1. **Host CLI instead of MCP.** The external MCP endpoint needs an OAuth client. The `t3 thread` CLI drives the same server with no sign-in, so it became the first adapter. Consequences:
   - `pm-t3` must run on the same machine as the T3 server.
   - There is no request deduplication. Every message carries an execution tag (`[pm-t3 exec=… node=… rev=… cause=…]`), and recovery finds a delivered message by its tag instead of resending.
   - A finished run's structured output cannot be read again. If the coordinator dies after the run finishes but before saving the output, the execution fails with an explicit note and waits for `pm-t3 retry`. It is never resent automatically.
   - There is no cancel command, so `stop` only prevents further dispatch. The running turn finishes.
   - Messages have no ids. pm-t3 synthesises `runId#role n`.
   - Follow-up: `prompt-build-tool-for-LLMs-41k` (MCP adapter on the same protocol).
2. **No shared code with core Promptmap.** The manifest (`promptmap-t3.yml`), `map/*.md` prompts and `decisions/<node>.yml` are a separate format, and graph validation is reimplemented in `definitions.py`. Core Promptmap and pm-code are untouched, so their regression suites were not affected.
3. **Contract fixtures.** Stage 1 asked for captured, sanitised fixtures. The contract was probed by hand against a disposable thread, and the findings are recorded as a table in the README. The test suite runs against an in-memory `FakeT3` that implements the observed contract, not against replayed fixtures.
4. **Retries are explicit.** No automatic retry: `pm-t3 retry` creates a linked attempt, at most 3 per input fingerprint.

## Stage by stage

### Stage 1: T3 integration contract

Probed `t3` v0.1.15 with a disposable thread in this repo's T3 project (claudeAgent, `claude-haiku-5-5`).

| Operation | Finding |
| --- | --- |
| Launch | `thread start <project> - --json` returns `threadId`, `runId` immediately |
| Continue | `thread send` appends to the same thread; history is preserved across turns |
| Structured output | `--output-schema F --wait --json` returns `output`, `status`, `reply`, `runId`, `error` |
| Read | `thread show --json --messages N`: status, `activeRunId`, `latestRunId`, `runCount`, provider, model, `pendingRequestCount`, `link`, messages (`role`, `runId`, `text`) |
| Questions | `--wait` exits 2; `pendingRequestCount` > 0 |
| Dedup, re-read output, cancel | Not available |

Exit evidence: two tagged turns in one thread with history kept (live probe and every live round); run association by tag and `runId`; A8 tests show uncertain delivery never creates a second dispatch.

Built: `t3_client.py` (`T3Adapter`, `CliAdapter` with a watcher thread that reports thread/run ids before the run finishes), `doctor` for version and capability checks.

### Stage 2: Durable project state

Built: `definitions.py`, `state.py`, `fingerprints.py`.

- Manifest v1 and decisions v1 with explicit version fields. Stable node ids, independent of prompt paths.
- Inputs are `node` (all outputs), `node.key` (one output) or `node:path` (a published artifact).
- Validation rejects cycles, duplicate ids, missing nodes or outputs, references to retired nodes and malformed checks.
- SQLite tables: meta, revisions, bindings, messages, node_config, executions, publications (one current per node, enforced by a unique index), feedback, events.
- A fingerprint has six components, each mapped to a rebuild reason: requirements revision, consumed input digests, unacknowledged user messages, effective model, scoped `workspace_inputs` hash and output contract. Timestamps and titles are excluded.
- After a run, the node's own workspace writes are folded into the stored fingerprint so they do not retrigger it (A12).
- `.promptmap/` and `.live/` are gitignored.

Offline commands: `validate`, `status --offline`, `preview`.

### Stage 3: One persistent node end to end

Built: `init`, `status`, `build --node`, `results.py`.

- An execution row is written as `prepared` before any T3 call, then `submitted`, `running`, `validating`, and finally `published`, `failed`, `superseded` or `cancelled`. `waiting_input` covers provider questions.
- First execution binds a thread; later ones send to it.
- The assembled message contains the tag, requirements, active decisions verbatim, immutable inputs and provenance. Controller metadata stays outside the model's envelope.
- Publication gates, in order: valid envelope; no workspace change outside `writes`; artifacts allowlisted, inside the workspace, no traversal, no symlinks; no agent-reported block or conflict; node checks and decision landmarks pass (commands run with a timeout and `PM_T3_*` env vars); fresh reconciliation shows nothing changed.
- Published artifacts are copied read-only to `.promptmap/t3/artifacts/<exec>/`.

Exit evidence: A2 (decision survives revision, same thread), A6 (controller and agent conflict layers), A11 (five bad-result variants: invalid envelope, failed check, missing artifact, path traversal, unexpected write).

### Stage 4: Incremental DAG execution

Built: `Coordinator.preview`, `build`, `evaluate_all`.

- Preview separates directly changed nodes from potentially affected descendants, with reasons, and makes no model calls.
- Each node's fingerprint is resolved after its producers publish, so a producer that republishes identical content does not wake consumers.
- Consumers of failed, blocked or stale producers block; independent branches continue.
- `stop` writes a stop file the round checks between nodes.

Exit evidence: A1, A3, A4, A5, A12 with exact agent-call counts from `FakeT3`.

### Stage 5: Human interaction and feedback

Built: `reconcile.py`, decision and feedback commands.

- Untagged user messages in a node's thread are imported and become part of the fingerprint until a run uses them.
- A user turn running in the thread pauses dispatch for that node.
- A thread that was rewound (fewer runs or missing messages) blocks its node until `reconcile --accept-reset`.
- A model change seen in T3 is adopted, never reverted, and invalidates the node.
- `pin` (from text or a message id), `supersede`, `retire-decision`. Old decisions stay on file.
- Feedback from a child is stored as pending; `accept` creates a revision of the destination node for the next round; `reject` keeps the record.

Exit evidence: A7 (steer during a run supersedes the result and stays pinnable; running user turn pauses dispatch), A9 (feedback applies next round only; rejected feedback retained), A10 (model change and workspace edit invalidate).

### Stage 6: Recovery and failure

Built: `recover`, `resolve EXEC --not-delivered|--abandon`, `retry`.

- Crash points injected by `FakeT3` hooks: before send, after delivery, before the run id is saved, while running, after the run finished.
- On restart the lock is reacquired and every nonterminal execution is reconciled: a delivered message is found by its tag and observed, never resent; a run whose output is lost fails with a note; an execution whose delivery cannot be decided is marked `uncertain` for the operator.
- No workspace changes are undone automatically.

Exit evidence: A8 (four crash points, no duplicate dispatch; crash before send is sent exactly once later; lost output surfaced, not resent).

Not exercised: auth expiry and unavailable provider are reported as `T3Error` failures, but there are no dedicated tests for them.

### Stage 7: Map view and live demonstration

Built: `ui.py` and `static/index.html`, `examples/agency-pivot`.

- Stdlib HTTP server on 127.0.0.1. Host and Origin are checked; every POST needs a per-session token header and a JSON content type.
- Shows outline, node state, reasons, decisions, feedback, conflicts, event log and the thread link exactly as T3 returned it. Actions: preview, build, stop, edit requirements, pin, supersede, retire, accept/reject feedback.
- Demo: strategy, app_spec, app_build (writes `workspace/app/**`), marketing, crm, integration_review. Landmarks: `checks/onboarding_selfserve.py` runs the app's `onboard()` and requires self-service completion with no sales step; `checks/cross_artifacts.py` checks segment and terminology across app, marketing and CRM.

Live acceptance record (2026-12-14, `t3` v0.1.15, claudeAgent, `claude-haiku-5-5`, local workspace only):

| Round | Result | Agent calls |
| --- | --- | --- |
| 1, first build | 4 published. app_build failed its onboarding landmark (its `onboard()` needed data the check did not pass); candidate kept, integration_review blocked | 5 |
| 2, demo prompt states the check's call contract | app_build and integration_review published, both landmarks pass (A1) | 2 |
| 3, unchanged | All reused (A4) | 0 |
| 4, pin "no sales call", strategy individuals → agencies | All six reran in their existing threads; decision landmark passed; app, spec, marketing and CRM target agencies (A2) | 6 |

The round-1 failure was in the demo prompt, which the example now fixes. Not run live: the conflicting-strategy change (A6), the restart scenario (A8) and the remaining criteria. They are covered only by the deterministic suite.

## Verification

```sh
cd promptmap-t3 && uv run pytest -q     # 39 passed, 1 skipped (live)
PM_T3_LIVE=1 uv run pytest -m live      # opt-in: one node against real T3
```

| File | Covers |
| --- | --- |
| `tests/test_acceptance.py` | A1–A12 and variants, with exact call counts |
| `tests/test_definitions.py` | Manifest, decisions, graph validation, revisions |
| `tests/test_cli.py` | Offline CLI commands |
| `tests/test_ui.py` | Local binding, origin and token checks, API |
| `tests/test_live.py` | One strategy node in a disposable `.live/pytest-*` copy |

## Known limits

- One machine, one user, one project, one node running at a time.
- Publication is not atomic across T3 and pm-t3: a message sent right after the last read is caught on the next reconciliation.
- History is read from the latest 400 messages per thread.
- Unexpected-write detection is detection, not a sandbox.
- `preview` cannot predict conflicts in upstream output that does not exist yet.
- No exactly-once guarantee for remote side effects; the demo has none.

## Open follow-ups (beads)

| Id | Work |
| --- | --- |
| `prompt-build-tool-for-LLMs-41k` | MCP adapter (OAuth) implementing `T3Adapter`: dedup, re-readable output, cancel |
| `prompt-build-tool-for-LLMs-99j` | Cancel coordinator-owned runs on `stop` |
| `prompt-build-tool-for-LLMs-7tf` | Replace synthesised message ids with real ones |
