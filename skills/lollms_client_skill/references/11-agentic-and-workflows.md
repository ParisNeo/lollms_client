
# 11 — Agentic execution, sub-agents and workflows

## What "agentic" means here

`lollms_client` agents run a **multi-round loop**: each round the model may emit
tool calls and/or artefact tags, the runtime executes them, and the model is
called again until the agent emits the completion marker.

### `<done/>` — the turn terminator

A turn ends only when the model emits `<done/>`. A round that stops writing
without `<done/>` is **corrected** (a virtual history message reminds the model
to continue or finish), not silently accepted. This is the single most common
source of "the agent loops forever" confusion.

- `enforce_end_tag=True` makes the requirement explicit in the prompt and
  corrects prose-only rounds harder.
- The runtime auto-balances an unclosed `<processing>` block at end-of-turn so a
  stuck spinner cannot persist forever.

## Round budget

The agent is bounded by a round budget (default is finite). When the budget is
exhausted, the loop stops and returns the partial result. Tune the budget for
long tasks; do not set it to unlimited unless the host enforces its own deadline.

## Orchestration

`lollms_agentic/` provides:

- `AgenticTypes` (`agentic_types.py`) — the agent/plan/task data model.
- `orchestrator.py` — plan → delegate → aggregate.
- `runner.py` — the execution loop.
- `worker.py` — a single agent worker.
- `spinoff_tools.py` — tools an agent may call to spawn a sub-agent.
- `sub_agent_spawner.py` — the sub-agent factory used by personalities.
- `prompts.py` — the canonical agentic prompt sections.

Enable orchestrator behaviour per call with `orchestrator_mode=True` (and
optionally `orchestrator_persona="..."`).

## Sub-agents

`SubAgentSpawner` (exported from the package) creates child agents that run a
delegated task and return a result to the parent. Rules:

- each sub-agent gets its own discussion and a fresh context;
- a sub-agent has no memory of the parent's branch unless you pass context;
- the **one-owner rule** for toolset editing: a sub-agent must not stage edits
  to a toolset the parent is editing.

## Workflows

`lollms_workflow/` provides a node-graph engine:

```python
from lollms_client import (
    Workflow, WorkflowNode, WorkflowEdge, NodeType, WorkflowStatus,
    GuardType, WorkflowContext, WorkflowEngine, GuardViolationError,
    create_file_organizer_workflow, create_dual_model_review_workflow,
)
```

- `WorkflowNode` — a unit of work (an LLM call, a tool call, a branch).
- `WorkflowEdge` — transitions between nodes.
- `GuardType` — preconditions that must hold before traversing an edge.
- `WorkflowEngine` — runs the graph, tracks `WorkflowStatus`.
- `GuardViolationError` — raised when a guard blocks traversal.

Two ready-made workflows are exported: `create_file_organizer_workflow()` and
`create_dual_model_review_workflow()`.

## Tips for reliable agentic runs

1. Always pass `enforce_end_tag=True` when you require a clean stop.
2. Keep the tool surface small per round — large advertised tool schemas eat the
   context budget (see `05-context-and-tokens.md`).
3. Use the workspace (artefacts) as the agent's scratchpad instead of keeping
   large outputs in the message history.
4. Prefer a binding with `native_tools_enabled` for strong tool callers.
5. Give the agent a clear success criterion in the system prompt.

## Deep References

- `src/lollms_client/lollms_agentic/README.md`
- `src/lollms_client/lollms_workflow/workflow_engine.py`
- `docs/flags/enforce_end_tag.md`
- `docs/flags/orchestrator_mode.md`
- `docs/flags/orchestrator_persona.md`
