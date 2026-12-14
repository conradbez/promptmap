# Promptmap with T3 Code: MVP specification

Status: implemented in [`promptmap-t3`](../promptmap-t3/README.md) 0.1.0 (`pm-t3`). Deviations from this text are listed in that README under "T3 contract" and "Known limits"; the main one is that the first adapter drives T3 through its host CLI rather than the external MCP endpoint.

Companion: [implementation plan](PROMPTMAP_T3_IMPLEMENTATION_PLAN.md).

## Purpose

An industry change can invalidate an application's product assumptions, marketing, and CRM design together. Today the reasoning behind those systems is scattered across conversations. Rebuilding requires finding those conversations, reconstructing decisions, and manually coordinating changes.

Promptmap should retain the user's map of the business and the intuition expressed while building it. T3 Code supplies the conversations and agent execution. The user changes a requirement, sees its consequences, and rebuilds affected outputs without losing local decisions or the history behind them.

The MVP must prove: **a user steer survives an upstream strategy change, remains inspectable, and governs the rebuilt result.** It must also preserve the landmarks in [Promptmap's motivation](../motivation.md): expectations that check the map against reality.

## Product scope

The MVP supports one user, one local T3 environment, one Promptmap project, and one explicitly configured DAG. All nodes have persistent identities and ordinary, user-accessible T3 threads. Execution is sequential, with one coordinator and at most one coordinator-owned agent turn active at a time.

Included:

- Requirement edits at any node, with provenance and retained revisions.
- Opening any node's T3 conversation, including its native visuals and model controls.
- Importing user messages from those conversations and explicitly pinning durable decisions.
- A dependency outline with node state, rebuild reasons, published results, and thread links.
- Incremental rebuilds using versioned outputs and exact input fingerprints.
- Structured results, explicit conflicts, and local acceptance checks.
- Upward feedback proposals applied in a subsequent user-initiated round.
- Recovery after coordinator interruption, without blindly repeating a send.
- A sample that changes a small application, marketing drafts, and a CRM specification together.

Excluded:

- A T3 fork, a replacement chat renderer, or a native T3 graph editor.
- Agent-created graph topology, automatic node deletion, or automatic recursive replanning.
- Multiple machines, multiple users, parallel worktrees, or automatic branch merging.
- Production deployments, campaign sends, CRM record mutations, and database migrations.
- Arbitrary import of an entire old chat collection; users may attach selected decision excerpts.
- Guaranteed deterministic LLM output or guaranteed preservation of all provider-native context.
- T3 Workflows integration in the first implementation. There is one execution scheduler.

The broader product can rebuild live business systems later. This MVP produces reviewable local artifacts and executable application changes in a dedicated workspace.

## Demonstration map

| Node | Published output | Consumes |
| --- | --- | --- |
| Strategy | Customer and positioning brief | User's business requirements |
| App specification | Onboarding and account requirements | Strategy brief |
| App build | Application artifact manifest and verification evidence | App specification |
| Marketing | Landing-page and campaign drafts | Strategy brief |
| CRM design | Qualification fields and workflow specification | Strategy brief |
| Integration review | Cross-artifact findings and landmark results | All five outputs |

The initial strategy targets individual buyers. The user pins “onboarding must work without a sales call” at the app specification node, then changes the target customer to agencies at the strategy node. The rebuild updates affected outputs while preserving that decision. A second change that explicitly requires sales-led onboarding produces a visible conflict instead of silently discarding the decision.

## User experience

### Set up

The user selects an existing local T3 environment, its project, a dedicated development workspace, and a provider/model available there. Setup validates capabilities without launching an agent. A supplied example creates the demonstration map; users can edit its definitions in files.

Promptmap creates a thread only when a node first executes. A node keeps its thread across normal rebuilds. Renaming its display label does not change its identity or create a new thread.

### Inspect and steer

The local map view displays dependencies and states: current, stale, running, needs input, blocked, failed, or retired. Selecting a node shows current requirements, pinned decisions, incoming output versions, published output, recent execution reasons, and an “Open in T3” link returned by T3.

Users can edit requirements or pin, supersede, and retire decisions in this view. Every decision retains its original wording and optional source message reference. Decisions apply to their node; propagation to other nodes requires an explicit dependency or a decision on a shared ancestor.

Users can converse normally in T3. Reconciliation imports new user messages with their T3 message IDs and marks the node changed. Imported messages are available to subsequent turns; pinning is the explicit action that guarantees inclusion in every future assembled input. Agent suggestions never silently become user decisions. The view distinguishes unpinned conversation from durable decisions.

MVP reconciliation runs on refresh, before planning, before dispatch, and before publication, with bounded polling while a build is active. Instant synchronization is not promised. While disconnected, freshness is unknown and execution/publication is blocked.

### Preview and rebuild

“Preview rebuild” performs no model calls. It identifies directly changed nodes and potentially affected descendants, with reasons such as requirement change, decision change, upstream output change, model change, or workspace change.

“Build” runs one round in dependency order. Descendants are initially potentially stale; they execute only if their resolved input fingerprint changes. If an upstream node publishes identical consumed content, downstream work is reused. A run with unchanged inputs, configuration, workspace, and reconciled conversation state makes zero agent calls.

Upstream updates append a new message to the same thread. Messages identify the cause (`initial`, `parent_changed`, `user_interaction`, `feedback_accepted`, `model_changed`, or `retry`), node revision, changed inputs, and decisions to preserve. They never rewrite historical messages.

### Resolve feedback and conflicts

Children return feedback addressed to a parent, with evidence and a proposed requirement change. Feedback does not create a reverse execution edge. The parent displays it as pending; accepting it creates a new parent revision for the next round. Rejection is also retained. No automatic fixed-point loop runs in the MVP.

When requirements conflict with a pinned decision, the result is blocked and names both sources. The user changes the requirement or explicitly supersedes the decision. Explicit conflicts are enforced by the controller; semantic conflict detection remains an agent-assisted judgment and must not be advertised as infallible.

## Ownership and integration boundaries

**Promptmap owns** node identities, graph definitions, decisions, revisions, input manifests, rebuild planning, acceptance checks, and publication of outputs.

**T3 owns** conversation rendering/history, provider sessions, execution permissions, model availability, agent processes, and workspace/checkpoint operations. Promptmap uses authenticated public interfaces and never edits T3's database or provider history files.

**The provider owns** its effective context and native capabilities. Retaining a visible transcript is not equivalent to retaining every earlier token in the model context.

The first adapter was specified to use T3's external MCP endpoint; as shipped it uses T3's host CLI (`t3 thread …`) against the same server, which needs no OAuth client on the server machine. Both implement the same adapter boundary. It uses thread launch/send/read/wait/configure capabilities as available, with exact run IDs, request IDs, and structured output schemas. Authentication is completed using T3's supported setup; secrets are never written to map files or Git. Missing required capabilities fail setup with a specific explanation rather than falling back to an unrelated harness.

A future host-CLI adapter or T3 Workflows backend can implement the same execution boundary. Neither is required for MVP delivery.

## Persistent model

| Entity | Required information |
| --- | --- |
| Node definition | Stable ID, label, prompt path, input edges, output schema, model selection, workspace scope, acceptance checks |
| Decision | Stable ID, node ID, verbatim text, source message/excerpt, active/superseded/retired status, replacement ID |
| Node revision | Immutable requirements and active decisions, graph/config revision, creation cause |
| Thread binding | Environment ID, project ID, node ID, thread ID, thread link, reconciliation cursor |
| Execution | Execution ID, input fingerprint, request ID, exact T3 run ID, state, timestamps, output/error |
| Published output | Node ID, execution ID, immutable payload/artifacts, content digest, accepted input manifest |
| Feedback | Source execution, destination node, proposal, evidence, pending/accepted/rejected status |

Version-controlled definitions live in `map/` plus a proposed `promptmap-t3.yml` manifest and `decisions/` directory. Runtime state lives in `.promptmap/t3/state.sqlite`, with immutable artifact snapshots below `.promptmap/t3/artifacts/`. Runtime state and credentials are excluded from Git. Decision files contain only deliberately retained excerpts, not whole transcripts or secret-bearing tool logs.

Definitions are authoritative for desired state; SQLite is authoritative for execution bindings, publication, and recovery. Importing file edits creates immutable revisions. Reverting Git creates a new desired revision; it does not rewind execution history or undo workspace changes. Moving a project to another environment requires explicit rebinding; local IDs are not assumed portable.

## Execution and invalidation rules

1. Reconcile definitions, direct user messages, model configuration, and workspace state before calculating work.
2. Reject cycles, missing nodes/outputs, duplicate IDs, invalid schemas, and overlapping active builds before dispatch.
3. Resolve edges to immutable published output payloads or named artifacts. Never feed an entire mutable upstream transcript into a dependency.
4. Fingerprint the assembled requirements, active decisions, consumed content digests, unacknowledged user-message IDs/content, selected provider/model/options, schema/check versions, and relevant workspace inputs. Timestamps and thread titles are excluded. Upstream revision IDs are retained for provenance but do not force execution when consumed content is identical.
5. Persist the execution and stable request ID before sending. Retry transport failures with the same identity only when the adapter's deduplication behavior has been verified.
6. Wait for the specific execution's required structured output and settled workspace work. An acknowledgement, turn-end notification, or latest assistant message alone is insufficient.
7. Validate output shape, artifact paths and hashes, declared conflicts, and configured acceptance checks. Copy accepted artifacts into immutable storage.
8. Reconcile again. Publish in a local transaction only if the expected revision and input manifest still match and no known foreign turn is active. Otherwise retain the result as superseded without releasing descendants.
9. Record consumed user messages as acknowledged and establish the accepted post-execution workspace baseline. This prevents the node's own completed turn or file edits from causing an endless rebuild.
10. Propagate content changes only through declared edges. Failed or blocked producers block affected consumers; independent branches may continue.

T3 and Promptmap do not share an atomic transaction. A user can send a message immediately after the last remote read. Any subsequently observed change invalidates the publication and affected in-flight executions. The MVP guarantees rejection of known stale results and eventual reconciliation, not globally atomic publication across both systems. All outputs remain local and reviewable.

The graph snapshot is fixed for a round. Definition edits during execution are recorded, invalidate affected executions, and apply on the next build; they do not silently splice new nodes into the active schedule.

## Structured result contract

Each node returns a versioned envelope with `status` (`ready` or `blocked`), `outputs`, `artifacts`, `decisions_proposed`, `feedback`, `conflicts`, and `evidence`. Controller-owned execution IDs and input manifests are attached outside the model's trusted output. The model cannot authorize its own publication or change a pinned decision.

Artifacts use relative, allowlisted workspace paths. The controller rejects traversal, symlink escapes, missing files, and unexpected artifact types. Structured output and machine-readable test results are authoritative; prose such as “all tests passed” is evidence to inspect, not a substitute for checks.

Acceptance checks are explicitly configured local commands or deterministic output predicates. Commands are user-authored project configuration, never taken directly from an agent result. They run with deadlines and bounded captured output. LLM judgments may supplement checks but cannot substitute for the demonstrated landmark assertions.

## Workspace and model behavior

All agents operate in a dedicated development workspace, never an automatically chosen production checkout. Only the app-build node is allowed by the MVP's task contract to change application code; other nodes produce structured drafts. The controller detects unexpected workspace changes and blocks publication. This is detection, not a security sandbox: T3/provider permissions remain the enforcement boundary.

Execution is serialized. When a user starts a turn directly in any bound thread, coordinator dispatch pauses until that turn settles and its changes are reconciled. Unknown concurrent writers or changes outside declared ownership block publication for review. There is no automatic merge or filesystem rollback.

Model selection is stored per node. An observed T3 model/options change creates a configuration revision and invalidates the node. The coordinator never silently switches it back. Cross-provider continuation is allowed only where the installed T3 capabilities support it; otherwise the node is blocked with an explicit rebind/reset action. A fresh session receives current requirements, decisions, published outputs, and provenance references; the old transcript remains accessible.

## Failure and recovery

Execution states are `prepared`, `submitted`, `running`, `waiting_input`, `validating`, `published`, `superseded`, `failed`, and `cancelled`. Node freshness and execution lifecycle are separate: a node may retain an old published output while a new attempt fails.

After restart, the coordinator acquires the project lock and reconciles prepared/submitted executions with T3 using durable request/run identities. It resumes observing an existing run. If delivery cannot be determined safely, it pauses for resolution instead of issuing a new request ID. Recovery never promises exactly-once external side effects.

Permission prompts and provider questions appear as needs-input states and remain in T3. Auth expiry, unavailable models, malformed output, and missing artifacts block or fail the node with actionable reasons. Retries are explicit, bounded attempts; no automatic model fallback or unbounded repair loop is included.

Stopping a build prevents new dispatch and requests cancellation only for coordinator-owned work. It does not cancel unrelated user turns, undo code, or delete conversations. Retiring a node preserves all revisions and history; remaining references to a retired node are validation errors.

## Acceptance criteria

| ID | Scenario | Required observation |
| --- | --- | --- |
| A1 | First demonstration build | Six bound threads and accepted outputs; application checks execute successfully |
| A2 | Pin a local decision, then change strategy | New tagged turns in existing threads; decision still present and enforced by its landmark check |
| A3 | Change marketing-only requirements | Marketing and affected integration review rerun; app and CRM calls remain unchanged |
| A4 | Rebuild without changes | Zero agent calls; current outputs reused |
| A5 | Producer reruns with identical consumed content | Downstream execution is skipped unless another input changed |
| A6 | Parent requirement contradicts pinned decision | Node blocks with both sources; no new publication or dependent execution |
| A7 | User steers during execution | Observed old-revision result is superseded; new steer remains available and pinnable |
| A8 | Restart after send, before saving its response | Existing run is recovered, or uncertainty is surfaced; no blind duplicate send |
| A9 | Child reports implementation constraint | Parent shows pending feedback; acceptance changes the next round only |
| A10 | User changes model or edits relevant workspace input | Change appears in preview and invalidates the appropriate node |
| A11 | Invalid result, failed check, or missing artifact | Candidate is retained for diagnosis; old output is labeled stale; consumers block |
| A12 | App build modifies its own declared outputs | Next unchanged build makes zero calls; unexpected edits still invalidate/block |

## Reference baseline

Architecture research used T3 source commit `f0ecceace4647a94321216ba0c5c0bad7a3a7853`. Implementation must record the installed version and validate actual capabilities; the source snapshot is not a compatibility guarantee.

- [T3 architecture](https://github.com/pingdotgg/t3code/blob/f0ecceace4647a94321216ba0c5c0bad7a3a7853/docs/internals/01_architecture.md)
- [External MCP integration](https://github.com/pingdotgg/t3code/blob/f0ecceace4647a94321216ba0c5c0bad7a3a7853/docs/user/outside-agents.md)
- [Thread API contracts](https://github.com/pingdotgg/t3code/blob/f0ecceace4647a94321216ba0c5c0bad7a3a7853/packages/contracts/src/orchestratorMcp.ts)
- [T3 Workflows, deferred backend](https://github.com/pingdotgg/t3code/blob/f0ecceace4647a94321216ba0c5c0bad7a3a7853/docs/user/workflows.md)
- [Existing pm-code semantics](../promptmap-code/README.md)

This is an unofficial integration. Any future redistributed T3 fork needs separate consideration of upstream branding requirements.
