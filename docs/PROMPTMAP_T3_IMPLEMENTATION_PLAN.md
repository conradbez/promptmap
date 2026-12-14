# Promptmap with T3 Code: MVP implementation plan

Companion: [MVP specification](PROMPTMAP_T3_MVP_SPEC.md). The specification defines behavior and acceptance criteria A1–A12; this document defines implementation order and verification.

This is the engineering sequence `promptmap-t3` 0.1.0 was built in; it is not a completion tracker. Implementation status and follow-up work belong in beads. Stage 1's contract findings, the adapter choice (host CLI instead of MCP) and known limits are recorded in [promptmap-t3/README.md](../promptmap-t3/README.md); what was actually built, stage by stage, is in [as built](PROMPTMAP_T3_AS_BUILT.md).

## Implementation approach

Add an optional `promptmap-t3` Python package alongside `promptmap-code`. Keep Promptmap's existing execution paths working unchanged. Use the existing graph/parser abstractions where they fit, but give interactive T3 execution its own coordinator and durable state: a live thread cannot honestly be modeled as the existing pure directory-to-directory coding agent.

The initial package exposes a `pm-t3` CLI and a small local map view. It uses T3's external MCP API, not a new provider driver. T3 remains the conversation UI. There is one scheduler; defer T3 Workflows until the execution boundary has been proven.

Proposed module boundaries:

| Module | Responsibility |
| --- | --- |
| `definitions.py` | Manifest, prompt/decision files, graph validation, immutable revisions |
| `state.py` | SQLite migrations, transactions, bindings, executions, publications, project lock |
| `fingerprints.py` | Canonical inputs, workspace baselines, content equality |
| `t3_client.py` | MCP session/auth integration, capability discovery, thread operations |
| `reconcile.py` | Message cursors, direct user activity, model/workspace change detection |
| `coordinator.py` | Preview, sequential dispatch, recovery, cancellation, publication gates |
| `results.py` | Envelope validation, artifact snapshots, acceptance checks |
| `cli.py` and `ui.py` | User actions over the same application service |

These paths are proposed names inside `promptmap-t3/src/promptmap_t3/`, not existing files.

## Stage 1: Verify the T3 integration contract

Before building the scheduler, create a minimal adapter probe against a disposable T3 project. Record server version and available capabilities. Confirm launch, continued sends, read pagination, exact run association, structured output retrieval, configuration reads, and cancellation behavior.

Exercise reconnect after a successful send whose response was lost. Establish the scope and lifetime of request deduplication for both launch and send. Do not assume an optional `clientRequestId` field alone guarantees safe replay. Identify how a prepared execution can recover its run identity after a crash.

Also verify direct user-message provenance, model/options changes, provider questions, and the distinction between turn completion and settled workspace changes. Determine which state can be read atomically and document the cross-system race described in the specification.

Deliverable: a narrow client interface, captured sanitized contract fixtures, and compatibility diagnostics. Do not persist auth tokens in fixtures. If required operations are unavailable, stop at a concrete compatibility finding rather than build against private database layouts.

Exit evidence: a thread receives two tagged turns with preserved history; its structured result is associated with the correct run; delivery uncertainty cannot create an unobserved duplicate execution.

## Stage 2: Define durable project state

Implement the manifest and decision schemas with explicit version fields. Reuse Promptmap prompt parsing and DAG validation where possible. Require stable node IDs independent of display names and paths. The manifest owns output contracts, workspace scope, models, and artifact edges; avoid two editable sources of the same dependency information. Initially restrict dependency expressions to whole outputs or declared named artifacts.

Build SQLite migrations for revisions, bindings, executions, publications, feedback, and reconciliation cursors. Retain immutable input manifests and candidate results. Use transactions for state transitions and publication; use a process lock to reject a second coordinator.

Define canonical hashing once. Exclude volatile metadata, include relevant configuration and source content, and distinguish provenance revisions from consumed-content equality. Track accepted post-run workspace baselines so successful writes do not invalidate themselves. Scope the demo workspace manifest explicitly rather than hashing dependencies, caches, and `.promptmap` runtime data.

Deliverable: offline commands to validate definitions and inspect state without contacting a model. Add ignore rules for runtime data and credential locations.

Exit evidence: graph cycles and duplicate IDs are rejected; file edits create revisions; equivalent content hashes identically; a rename retains identity; a Git revert adds a revision without deleting history.

## Stage 3: Implement one persistent node end to end

Implement `pm-t3 init`, `status`, and a single-node `build` over the adapter and state store. CLI names are proposed and must be documented as they ship.

Persist a prepared execution and request ID before network I/O. Bind first execution to a T3 thread; continue it for later revisions. Assemble tagged input with requirements, pinned decisions, immutable dependencies, and provenance. Keep model-supplied values separate from controller-owned execution metadata.

Request the versioned result envelope, validate it, snapshot allowlisted artifacts, and execute declared acceptance checks with deadlines. Capture command exit status and evidence. Reconcile and compare the expected revision before transactional publication. Require provider questions to remain visible as waiting-input states.

Deliverable: one node can revise a local artifact without replacing its thread or losing its decision. No graph scheduler is necessary yet.

Exit evidence: A2 at single-node scale, plus A6 and A11. A failed attempt leaves the previous publication inspectable but stale. A malicious or malformed artifact path never escapes the configured workspace.

## Stage 4: Add incremental DAG execution

Implement `preview` as a pure plan over reconciled state. Separate directly stale nodes from potentially affected descendants. Resolve each node's fingerprint after its producers publish, so unchanged producer content does not force consumer execution.

Execute a fixed graph snapshot sequentially. Block consumers of failed, conflicting, or stale producers while allowing independent branches to proceed. Record why every node ran or was reused. Ensure references resolve to immutable published values, never a live thread or mutable output path.

Implement local build cancellation without stopping unrelated T3 turns. Keep topology edits pending for the next round. Do not add parallelism or automatic replanning in this stage.

Deliverable: CLI execution of the six-node example, with inspectable planned and actual work.

Exit evidence: A1, A3, A4, A5, and A12 using a deterministic fake T3 adapter. Verify exact agent-call counts and workspace baselines, not only final prose.

## Stage 5: Reconcile human interaction and feedback

Import direct user messages using persisted cursors and message IDs. Detect conversation resets/rewinds or missing cursor history and require explicit reconciliation rather than silently treating unseen content as processed. Poll only within bounded coordinator activity; reconcile on refresh and before every execution/publication boundary.

Provide decision pin/supersede/retire operations with source references. Preserve user wording. Imported conversation remains distinguishable from active decisions. A direct user turn pauses dispatch; settled changes create a new desired revision. Record the effective model and options rather than silently restoring previous settings.

Implement feedback records and accept/reject operations. Acceptance creates a destination-node revision for the next build. Detect explicit result conflicts and require user resolution before publication. Neither the model nor the controller automatically supersedes a pinned decision.

Deliverable: the user can steer in T3, return to the map, pin that steer, and rebuild with visible provenance.

Exit evidence: A7, A9, and A10. A model change during a run or a new user message during validation prevents a known stale result from publishing. A change detected after publication invalidates that publication and affected work on reconciliation.

## Stage 6: Prove recovery and failure behavior

Inject crashes before send, after remote acceptance, before saving the returned run ID, during output retrieval, and immediately before/after publication. On restart, reacquire the project lock and reconcile every nonterminal execution.

Resume observation of an existing run. Reuse verified request identity for uncertain transport delivery; where the server cannot resolve uncertainty safely, expose an operator decision without sending new work. Explicit retries create a linked new attempt only after the previous attempt's status is resolved.

Exercise auth expiry, unavailable provider, timeout, manual stop, invalid schema, failed acceptance checks, unexpected workspace edits, and node retirement. Do not undo workspace changes automatically. Block on unsupported required capabilities with precise diagnostics.

Deliverable: recovery behavior and documented limits, with no claim of exactly-once remote side effects.

Exit evidence: A8 plus failure variants of A7/A11; no duplicated accepted publication, no dependent dispatch from a known superseded result, and no cancellation of a foreign user turn.

## Stage 7: Add the map view and complete the live demonstration

Build a local outline/dependency view over the same application service as the CLI. Reuse patterns from [pm-code's UI](../promptmap-code/src/promptmap_code/ui.py), but avoid coupling it to `Session.build()` or its current in-memory build state. Reuse the local-only binding and origin restrictions; include request validation and protection for mutating actions.

Expose node state, revision, input/output versions, rebuild reasons, decisions, feedback, conflicts, and an Open in T3 action. Show the returned thread link without inventing a URL format. Keep chat rendering, inline visuals, and model controls in T3. Make unknown freshness visible when reconciliation fails.

Allow definition/decision edits while a build is active through versioned commands; do not mutate the active graph snapshot. Preview and Build are distinct actions. Show proposed versus actual work as upstream results settle.

Provide the demonstration map with a tiny executable application, marketing drafts, CRM JSON specification, and deterministic landmarks. The onboarding landmark must inspect executable behavior, such as successful self-service completion without a sales-call gate. Cross-artifact checks should verify the selected customer segment and compatible terminology in all deliverables.

Run the individual-to-agency change, conflicting strategy change, unchanged rebuild, and restart scenarios against one recorded T3/provider configuration. A second provider is an optional compatibility check, not a release requirement or automatic fallback.

Deliverable: runnable example, setup/operation instructions, known compatibility limits, and a short acceptance record naming the installed T3 version, provider, results, and any failures. Production services remain untouched.

Exit evidence: A1–A12 are covered by deterministic tests; the live demonstration confirms thread interaction, structured results, code execution, and preserved decisions on the supported configuration.

## Verification strategy

Use deterministic unit tests for revision transitions, hashing, dependency invalidation, and decision supersession. Use a fake T3 service for integration tests that count sends and simulate delayed, duplicate, missing, and out-of-order responses. Use adapter contract fixtures for server field shapes and pagination, and a small opt-in live suite for actual harness behavior.

The critical assertions are behavioral: zero calls for unchanged work; no execution of unaffected branches; no publication of a known stale candidate; preserved decisions after revision; and recovery without blind duplicate dispatch. Avoid tests that merely mirror data-class implementation.

Run the existing core and pm-code regression suites when shared modules change. New-package tests must run without credentials or live agents by default. Live runs must have explicit invocation, bounded attempts/time, and a disposable workspace. Documentation-only changes require link and whitespace checks, not model calls.

## Relationship to existing code

- [pm-code Session](../promptmap-code/src/promptmap_code/session.py) supplies precedents for parent ownership, user notes, affected nodes, and next-round feedback. Reuse semantics, not mutable section replacement as the sole history store.
- [Workspace](../promptmap/workspace.py) and [graph construction](../promptmap/executor/graph.py) supply discovery and graph behavior. Extend shared APIs only when the new package needs a stable public boundary.
- [Model-kind registry](../promptmap/model_types.py) may eventually expose T3 nodes to generic Promptmap execution. It is not the first integration step because synchronous execution/cache semantics need reconciliation with a live interactive session.
- [Coding-agent execution](../promptmap/executor/coding_agent.py) remains the existing scratch-directory backend. Do not reuse its patch replay cache for T3's independently mutable workspace without a separate design.
- [Promptmap architecture](ARCHITECTURE.md) documents existing contracts; verify current source when implementation begins.

## Sequencing and release boundary

Stages 1–4 establish the executable core. Stages 5–6 establish the product's main promise and recovery guarantees. Stage 7 makes those behaviors usable and demonstrates the complete loop. Do not substitute a polished graph for the decision-preservation and stale-result tests.

The release boundary is the local, sequential six-node demonstration with documented compatibility. Native T3 UI work, automatic graph generation, multiple environments, parallel integration, and live CRM/marketing actions require subsequent specifications. Track implementation slices and discoveries in beads.
