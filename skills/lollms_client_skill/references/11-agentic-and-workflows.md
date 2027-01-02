
# 11 — Agentic execution, sub-agents and workflows

## What is an agent?

An **agent is a personality attached to a specific model**:

- the **personality** — `LollmsPersonality` + its handbag (`SOUL.md`, skills,
  toolsets, memory, security profile) — is the behaviour and context layer;
- the **model** — the `LollmsClient`'s active LLM binding + model profile — is
  the reasoning engine that emits the text and tool calls.

The *same* personality on a different model is a *different* agent. Below,
"agentic" describes what that personality+model pair **does** — the multi-round
tool-calling loop.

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

## Multi-agent harness (`lollms_agentic/harness.py`, `model_ranking.py`)

`build_harness(personality, client, config, …)` returns a `MultiAgentHarness`
when `config.enable_multi_agent_mode` is True **and** the ranking is active.
**Single-agent is the default** — `enable_multi_agent_mode` defaults to `False`
in both CLI (`CodeAgentConfig`) and GUI (`GuiPrefs`); use `--multi-agent` to opt
in and `--single-agent` / `LOLLMS_CODE_SINGLE_AGENT=1` to force it off.

### Model ranking: behaviour axes

Each `ModelCapability` carries three derived axes used for selection:
`intelligence`, `speed`, `cost_score` (plus `purposes`, a dict over
`PURPOSE_KEYS` that all start at 0.5 and can be set/locked by the operator).

- `cfg.most_intelligent()` → the **orchestrator** (or `orchestrator_model` /
  `harness_model` when explicitly set).
- `cfg.best_worker(tier="fastest" | "cheapest")` → atomic worker jobs.
- `cfg.best_for_purpose("coding")` → purpose-aware role routing
  (`PURPOSE_ROLE_MAP` maps planner/coder/… onto purpose keys).
- `cfg.next_tier_up(after)` → escalation target.
- `cfg.ranked()` respects `manual_rank`: `(manual_rank if pinned else ∞, rank,
  -pertinence)`. `set_manual_rank / move_manual / clear_manual_ranks` pin and
  any of `set_manual_rank`, `move_manual`, `edit_model`, `set_purpose`
  **re-activate a revoked config** (`mode = "active"`).

### The enabled subset

`ModelCapability.enabled` (default True) marks whether the harness may DRAW a
model. `ModelRankingConfig.active_models()` is the ONLY pool used by
`best_for`, `resolve_model`, `is_active` and `MultiAgentHarness._model_catalog`.
A disabled model stays visible in the ranking table but is never picked; an
explicitly named disabled model is refused.

### Orchestrator ↔ worker contract

- The orchestrator emits `<harness_directive>` with `<action>spawn|finish</action>`.
- Workers must **stage** their work and end with `<report>…</report>` +
  `<done/>` (a missing report is re-prompted once with `max_nb_rounds=1`;
  still missing → the orchestrator gets `[WORKER REPORT MISSING — worker_N]`
  and must decide the next move).
- After a worker's report the orchestrator reviews it and answers
  `<action>accept</action>` or `<action>refuse</action><reason>…</reason>`.
  A **refuse** seeds `_escalate_seed`, so the next spawn is escalated via
  `next_tier_up(...)` to a stronger model.
- Prompts are single-source truth in `lollms_agentic/prompts.py`.

### Observability

- `ma_log_to_file` → `SessionLogger` writes the whole run (system prompts, task
  prompts, rounds, tool calls) to `<workspace>/.lollms/logs/multi_agent_*.log`.
- `ma_show_prompts` → prints the exact system/task prompt each worker receives.
- `enrich_with_internet(capabilities, llm_call, verbose=True, on_log=None)` asks
  an LLM for capability facts (ctx_size, vision, reasoning, purposes) and
  narrates its progress; respects `purposes_locked`.

## Tips for reliable agentic runs

1. Always pass `enforce_end_tag=True` when you require a clean stop.
2. Keep the tool surface small per round — large advertised tool schemas eat the
   context budget (see `05-context-and-tokens.md`).
3. Use the workspace (artefacts) as the agent's scratchpad instead of keeping
   large outputs in the message history.
4. Prefer a binding with `native_tools_enabled` for strong tool callers.
5. Give the agent a clear success criterion in the system prompt.

## lollms-code defaults & recent behaviour

- **Single-agent is the default.** `CodeAgentConfig.enable_multi_agent_mode =
  False`; CLI `--multi-agent` opts in, `--single-agent` / `LOLLMS_CODE_SINGLE_AGENT=1`
  force it off after the JSON config is restored.
- **Auto personality select** (`enable_auto_personality_select`, default False):
  mounts `personality_tools` so the agent can list and switch to a more suitable
  personality. Toggled in the *Sub-Agent Delegation* CLI menu and in the GUI
  settings page; the runtime handle is `client._lollms_code_runtime`.
- **The retired `lollms-app-builder` app was folded into `lollms-code`** — its
  drone id and console script are gone (`drone_workspace.py` still migrates a
  legacy `.lollms_app_builder` folder).
- **Worker/main stream filter**: tool and report blocks are suppressed from the
  prose stream by `ReportStreamFilter`; the renderer must flush its tail.

## Deep References

- `src/lollms_client/lollms_agentic/README.md`
- `src/lollms_client/lollms_workflow/workflow_engine.py`
- `docs/flags/enforce_end_tag.md`
- `docs/flags/orchestrator_mode.md`
- `docs/flags/orchestrator_persona.md`
