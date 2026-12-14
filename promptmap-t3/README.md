# promptmap-t3 (`pm-t3`)

A Promptmap dependency map whose nodes are persistent [T3 Code](https://github.com/pingdotgg/t3code) threads.
You change a requirement, see what it affects, and rebuild only that, without losing the decisions you
pinned along the way or the conversations behind them.

Behaviour: [MVP specification](../docs/PROMPTMAP_T3_MVP_SPEC.md). Build order: [implementation plan](../docs/PROMPTMAP_T3_IMPLEMENTATION_PLAN.md). What was built: [as built](../docs/PROMPTMAP_T3_AS_BUILT.md).

## Quick start

```sh
uv sync                                  # in promptmap-t3/
uv run pm-t3 init my-map                 # copy the six-node demo (agency pivot)
cd my-map                                # must sit inside a T3 Code project
uv run pm-t3 doctor                      # T3 reachable? required capabilities? (no agent)
uv run pm-t3 preview                     # what would run, and why (no model calls)
uv run pm-t3 build                       # one round, in dependency order
uv run pm-t3 status                      # states, reasons, decisions, "open in T3" links
uv run pm-t3 ui                          # local map view on 127.0.0.1:8765
```

Then the demonstration:

```sh
# Pin a local decision, with a conflict pattern and a landmark check.
pm-t3 pin app_spec "Onboarding must work without a sales call." \
  --conflicts-with 'sales[- ]led' --forbid 'spec=(?i)sales[- ]led|book a (sales )?call'
# Change the strategy: individuals -> agencies.
sed -i '' 's/individual buyers (freelancers paying with their own card)/marketing agencies (teams buying for their clients)/' map/strategy.md
pm-t3 preview && pm-t3 build             # same threads, new tagged turns, the decision still holds
pm-t3 build                              # nothing changed: zero agent calls
```

Requires the `t3` host CLI (`~/.t3/bin/t3`) talking to a running T3 Code server on the same machine.

## What is where

| Path | What | In Git |
| --- | --- | --- |
| `promptmap-t3.yml` | Nodes: stable ids, prompt file, inputs, outputs, writable/artifact globs, checks, model | yes |
| `map/*.md` | Each node's requirements | yes |
| `decisions/<node>.yml` | Pinned decisions: verbatim text, source message, status, conflict patterns, landmark checks | yes |
| `workspace/` | The dedicated development workspace agents work in | yes (it's your app) |
| `.promptmap/t3/state.sqlite` | Revisions, thread bindings, executions, publications, feedback, events | no |
| `.promptmap/t3/artifacts/<execution>/` | Immutable, read-only copies of published artifacts | no |

Inputs are `node` (all outputs), `node.key` (one output) or `node:path` (a published artifact).
Downstream nodes only ever see immutable published values, never a live thread or a mutable file.

## Commands

| Command | Does |
| --- | --- |
| `validate` | Offline definition check: cycles, duplicates, missing nodes/outputs, retired references, bad checks |
| `doctor` | Version and capability check against T3; launches nothing |
| `status [--offline]` | Per node: state, reasons, blockers, conflicts, decisions, new messages, feedback, thread link |
| `preview` | Directly changed nodes and potentially affected descendants, with reasons; no model calls |
| `build [--node N]` | One sequential round; reuses every node whose input fingerprint is unchanged |
| `retry N…` | Explicit, bounded (3 per input set), linked new attempt for a failed or blocked node |
| `stop` | No further dispatch this round; the running T3 turn is left to finish |
| `recover` / `resolve EXEC --not-delivered\|--abandon` | Reconcile interrupted executions; decide uncertain ones |
| `reconcile [--accept-reset N]` | Import new user messages and model changes now; accept a rewound thread |
| `messages N` | Messages you typed in N's T3 thread |
| `pin N TEXT` / `pin N --message ID` | Pin a decision (options: `--conflicts-with RE`, `--forbid OUT=RE`, `--require OUT=RE`, `--check-run CMD`) |
| `supersede D TEXT` / `retire-decision D` | Replace or stop a decision; the old one stays on file |
| `feedback` / `accept F` / `reject F` | Feedback children sent upward; acceptance applies on the next round |
| `open N` | N's thread link, as T3 returned it |
| `ui` | Map view (outline, node detail, pin/supersede/feedback, preview, build, stop, event log) |

## How a build decides what runs

A node's fingerprint covers its current requirements revision (prompt, config, active decisions,
accepted feedback), the content digest of every consumed input, user messages not yet used, the
effective model, and the content of its `workspace_inputs`. Timestamps, titles and labels are excluded.
If the fingerprint equals the published one, the node is reused with no agent call. Producers publish
first, so a producer that reruns but publishes identical content does not wake its consumers.

Each dispatch appends one tagged message (`[pm-t3 exec=… node=… rev=… cause=…]`) to the node's
thread. Causes: `initial`, `parent_changed`, `user_interaction`, `feedback_accepted`,
`requirement_changed`, `model_changed`, `workspace_changed`, `retry`. History is never rewritten.

A result is published only if:

1. The envelope is valid.
2. Every artifact is an allowlisted, regular, in-workspace file.
3. No workspace file outside the node's `writes` globs changed.
4. The agent reported no conflict.
5. Every node check and decision landmark passes.
6. A fresh reconciliation shows nothing changed while the node was running.

Otherwise the candidate is kept for diagnosis. The old output stays visible but is marked stale, and consumers block. Independent branches continue.

Two layers detect conflicts. The controller checks a pinned decision's `conflicts_with` patterns
against the node's requirements, consumed inputs and accepted feedback, and blocks before dispatch.
The agent is also asked to return `status: blocked` with a named conflict. The second layer is the
agent's own judgment and can miss a conflict.

## T3 contract (Stage 1 findings)

Verified against `t3` v0.1.15 on 2026-12-14:

| Need | Host CLI behaviour | pm-t3 response |
| --- | --- | --- |
| Launch / continue | `thread start` returns `threadId` and `runId` immediately. `thread send` appends to the same thread and history is kept | One thread per node, bound on first run |
| Structured output | `--output-schema F --wait --json` returns `output`, `status`, `reply`, `runId` | Versioned envelope schema per node |
| Read | `thread show --json --messages N`: status, `activeRunId`, `runCount`, provider/model, `link`, messages with `role`/`runId`/`text` | Message ids are synthesised as `runId#role n` |
| Request dedup | None | Every message carries the execution tag. Recovery finds a delivered message by its tag and never resends a `submitted` execution |
| Re-read a finished run's output | Not possible | A run whose output was lost in a crash fails with an explicit note, then `pm-t3 retry` |
| Cancel a run | No CLI command | `stop` stops dispatch only |
| Change model | Only at thread start, or by the user in T3 | A model change seen in T3 is adopted (never reverted) and invalidates the node |
| Questions / approvals | `--wait` exits 2; `pendingRequestCount` | `needs_input` state; answer in T3 |

The spec's first choice was T3's external MCP endpoint. That needs an OAuth client. The host CLI
drives the same server without OAuth, as long as pm-t3 runs on the same machine, so it is the
first adapter. An MCP adapter can implement the same `T3Adapter` protocol (`t3_client.py`).

## Known limits

- One machine, one user, one project, and one node run at a time. No parallel worktrees, no
  automatic merges and no automatic replanning.
- Publication is not atomic across T3 and pm-t3. A message sent just after the last read is
  caught on the next reconciliation, and the affected work is invalidated then.
- Message history comes from the latest 400 messages per thread. A thread that is rewound or
  reset blocks its node until `reconcile --accept-reset`.
- Detecting unexpected workspace writes is detection, not a sandbox. T3 and provider permissions
  are the enforcement boundary.
- `preview` can't predict conflicts in upstream output that doesn't exist yet. The build blocks
  the node when the output appears.
- Recovery never promises exactly-once remote side effects. The demo has none: it writes local
  files only.

## Acceptance record (live, 2026-12-14)

Setup: `t3` v0.1.15, provider `claudeAgent`, model `claude-haiku-5-5`, demo map, local workspace only.

| Round | What happened | Agent calls |
| --- | --- | --- |
| 1, first build | strategy, app_spec, crm and marketing published. app_build **failed** its executable landmark: its `onboard()` needed timer data the check did not supply. Its candidate was kept, and integration_review was blocked. app_spec sent feedback upward on its own (left pending) | 5 |
| 2, after making the check's call contract explicit in `map/app_build.md` | app_build published (landmark PASS), integration_review published (cross-artifact landmark PASS), the rest reused (A1) | 2 |
| 3, unchanged | All six reused (A4) | 0 |
| 4, pin "Onboarding must work without a sales call", then strategy individuals → agencies | Preview: strategy `requirement_change`, app_spec `decision_change`, others potentially affected. Build: all six re-ran **in their existing threads** (same thread ids, new tagged turns). The decision's landmark passed, onboarding stayed self-service (`['sign_up']`), and app `SEGMENT`, app spec, marketing and CRM all target agencies (A2) | 6 |

Not exercised live: A3, A5–A12. They are covered by the deterministic suite. The round-1 failure
was in the demo prompt, not in pm-t3: pm-t3 reported it, kept the candidate and blocked the review.

## Tests

`uv run pytest` runs the deterministic suite (A1–A12, definitions, CLI, map view) against an
in-memory fake T3 that counts every agent turn. It needs no credentials and no live agent.
