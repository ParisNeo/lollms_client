---
name: Lollms Agentic Execution
description: Run multi-round agents — round budget, done semantics, sub-agent delegation, orchestration, and workflow graphs.
author: ParisNeo
version: 1.0.0
category: lollms_client/orchestration
tags: [lollms_client, agentic, orchestration, sub-agent, orchestration, workflow]
visibility: loadable
modifiable: true
---

# Lollms Agentic Execution

**When to use this skill**
- A task needs many tool rounds rather than one generation.
- You want to fan work out to specialist sub-agents.
- You need a deterministic multi-step pipeline instead of a free-running agent.

Verified against `lollms_agentic/`, `lollms_workflow/` and the round loop of
`ChatMixin.chat()`.

---

## 1. The round loop

`discussion.chat(...)` **is** an agent loop. Each round:

```text
1. render prompt (system + skills + tools doctrine + digest)
2. generation
3. parse stream for tags: <artifact>, <tool>, <agent>, <delegate>, <done/>
4. dispatch / execute
5. append a result envelope to the virtual history
6. repeat until <done/> or the round budget is exhausted
```

Budget: `max_nb_rounds` (default `20`). `<= 0` or `inf` means unbounded until the
model emits `<done/>` — the loop warns loudly when you do that.

```python
result = discussion.chat(
    "Audit the repo, fix the failing test, and report.",
    max_nb_rounds=40,
    context_compaction_threshold=0.75,
)
```

`<done/>` on its own line is the only legal termination. A prose-only round is
non-compliant and earns a correction envelope, not an exit.

---

## 2. What keeps a loop healthy

The loop carries a per-turn progress record that is re-injected every round:

```text
[TURN PROGRESS TRACKER]
You have completed 3 action(s) in this turn:
1. Tool Call (Round 1): tool_list_files → ✅ Success
2. Tool Call (Round 2): tool_read_file → ✅ Success
3. Artifact Created (Round 3): report.md
…
```

Plus, when older rounds age out of the action window, a
`[COMPLETED ACTIONS DIGEST]` preserves the facts and re-execution recipes while
releasing the raw transcripts. You do not build these — they are automatic — but
you should not fight them: the workspace, not the transcript, is the source of
truth mid-turn.

### When the loop gets stuck

Escalating guards act in this order: duplicated call → soft shake (temperature
bump + `[SYSTEM PERTURBATION]`) → hard break. Repeated **identical rounds are
pruned from the virtual history** so the model cannot keep copying its own
repeated output, and the round budget is not decremented by the prune.

---

## 3. Sub-agents

Inside a turn the model can delegate with the `<agent>` tag:

```text
<agent name="worker" system_prompt="You are a SQL expert" max_rounds="8">
<task>
Write and validate the aggregation query.
</task>
<context_files>schema.sql</context_files>
</agent>
```

Rules the dispatcher enforces:

- instructions **must** be wrapped in literal `<task>…</task>`,
- plain-text markers like `=== TASK ===` are not parsed,
- `<context_files>` gives the specialist workspace files,
- after delegating, the model stops; the report arrives next round.

`SubAgentSpawner` governs this: `can_spawn()`, `spawn()`, `set_depth()`,
`reset_turn()`, `cancel_active_child()`. Depth and count are bounded — a worker
cannot spawn unbounded workers.

Programmatically:

```python
from lollms_client.lollms_agentic.sub_agent_spawner import run_sub_agent
```

---

## 4. Two personas

| Mode | Flag | Behaviour |
|---|---|---|
| Worker (default) | — | executes with tools and artefacts |
| Orchestrator | `orchestrator_persona=True` | delegation-only: **no** tool grammar, writes structurally refused |

```python
result = discussion.chat(
    "Coordinate the migration across the three services.",
    orchestrator_persona=True,
    max_nb_rounds=30,
)
```

The orchestrator prompt shows a plain-language worker capability catalogue and
routes work through `<delegate>` / `<agent>`. A tool call from that persona is
refused by the dispatcher with a correction — it is a structural guarantee, not a
prompt request.

`orchestrator_mode=True` is the separate, broader orchestration switch.

---

## 5. Workflows (deterministic graphs)

When "let the model decide the path" is unacceptable, use the workflow engine:

```python
from lollms_client import Workflow, WorkflowNode, WorkflowEngine, NodeType

workflow = Workflow(name="review")
workflow.add_node(WorkflowNode(id="plan", node_type=NodeType.AGENT, config={...}))
workflow.add_node(WorkflowNode(id="review", node_type=NodeType.AGENT, config={...}))

engine = WorkflowEngine(client)
result = engine.run(workflow)
```

These symbols are **lazily loaded** through the package's PEP 562 `__getattr__`
to avoid a circular import at bootstrap — importing them from `lollms_client`
works, but do not move that import above the logging initialisation block.

Bundled factories: `create_file_organizer_workflow()`,
`create_dual_model_review_workflow()`. A guard failure raises
`GuardViolationError`.

---

## 6. Diagnosis output

```python
result = discussion.chat("…", verbose=True)
print(result["ai_message"].metadata["tool_calls"])
print(result["ai_message"].metadata["turn_status"])
print(result["ai_message"].metadata.get("ended_on_unresolved_failure"))
```

`metadata` also carries `virtual_history`, `artefacts_modified`, `sources` and
`sub_agent_runs`. `debug_export=True` additionally dumps the exact per-round
prompt into `<workspace>/_debug_dumps/`.

Useful statuses: `completed`, `cancelled`, `loop_break`, `max_rounds`,
`empty_response`, `conversation_error`.

---

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Turn ends after one reply with no work done | model emitted prose, no `<done/>`, round 1 shortcut | pass `enforce_end_tag=True` |
| "Stuck" repeating itself | no forward progress | the shake/prune engages; change the task framing or lower `max_nb_rounds` |
| Budget exhausted before finishing | task genuinely needs more rounds | raise `max_nb_rounds` **and** lower the compaction threshold |
| Orchestrator refuses to call tools | by design | delegate instead of calling |
| Sub-agent report is empty | malformed `<agent>` (no `<task>`) | use literal `<task>…</task>` |
| Loop never terminates | `max_nb_rounds=0` / `inf` and no `<done/>` | keep a finite budget |
| Workflow imports fail | imported too early during bootstrap | import from `lollms_client` normally, after package import |

## Deep References
Load these from the repository when you need exhaustive detail:
- `src/lollms_client/lollms_agentic/README.md` — orchestrator, runner, worker internals
- `docs/AGENT_INTROSPECTION.md` — self-inspection APIs an agent can use
- `docs/flags/orchestrator_mode.md`, `docs/flags/orchestrator_persona.md`
