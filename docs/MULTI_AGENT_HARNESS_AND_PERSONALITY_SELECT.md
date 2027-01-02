
# Multi-Agent Harness, Model Ranking & Auto Personality Select

This document describes the multi-agent collaboration engine
(`lollms_agentic/`) and the agent-selection capabilities added to `lollms-code`.

## 1. Model ranking — behaviour axes

Every configured LLM model profile is probed into a `ModelCapability`
(`lollms_agentic/model_ranking.py`) that carries three **behaviour axes**:

| Axis | Meaning |
| :--- | :--- |
| `intelligence` | reasoning/reasoner-class strength (planner / reasoner roles) |
| `speed` | latency class (prefers fast, small models) |
| `cost_score` | inverse of the per-1M-token cost (1.0 = free) |

On top of the axes each model has a **purpose vector** (`PURPOSE_KEYS`:
`planner`, `coder`, `reasoner`, `vision`, `tool`, `summarizer`, `text`,
`security`, `scouting`). Every purpose starts at **0.5** and is filled by
derivation and (optionally) internet enrichment; the operator can set or lock
any of them (`set_purpose(key, value|None)` / `purposes_locked`).

### Selection policy

| Need | API |
| :--- | :--- |
| Orchestrator — the most intelligent model | `ModelRankingConfig.most_intelligent()` (or the explicit `orchestrator_model` / `harness_model`) |
| Atomic worker — fastest / cheapest | `best_worker(tier="fastest" \| "cheapest")` |
| Role routing by purpose | `best_for_purpose("coding")` (via `PURPOSE_ROLE_MAP`) |
| Escalation after a refusal | `next_tier_up(after=cap)` |

### Enabled subset

`ModelCapability.enabled` (default `True`) marks whether the harness may **draw**
a model. `ModelRankingConfig.active_models()` is the ONLY pool that
`best_for`, `resolve_model`, `is_active` and `MultiAgentHarness._model_catalog`
use — a disabled model stays visible in the ranking table but is never picked,
and an explicitly named disabled model is refused. Toggle per model or with
*Enable all* / *Exclude all*.

### Manual ranking

- `set_manual_rank(alias, position_or_None)` — pin a model to a fixed rank.
- `move_manual(alias, ±1)` — nudge a pin.
- `clear_manual_ranks()` — drop every pin.
- `ranked()` orders by `(manual_rank if set else ∞, rank, -pertinence)`; a pin
  always wins over the automatic order and survives `reprocess_config`.
- **Any manual action** (`set_manual_rank`, `move_manual`, `edit_model`,
  `set_purpose`) **re-activates** a revoked configuration.

### Internet enrichment

`enrich_with_internet(capabilities, llm_call, sources=None, max_models=40,
verbose=True, on_log=None)` asks an LLM for missing capability facts
(context size, vision, video, tools, cost, reasoning class, purposes) and
narrates its progress. Locked purposes are never overwritten.

## 2. Orchestrator ↔ worker contract

- The orchestrator emits a `<harness_directive>` with
  `<action>spawn|finish</action>`.
- A worker **stages** its work, then ends with `<report>…</report>` +
  `<done/>`. A missing report is re-prompted once (`max_nb_rounds=1`); if it is
  still missing the orchestrator is told
  `[WORKER REPORT MISSING — worker_N]` and must decide.
- After a worker's report the orchestrator reviews it and answers
  `<action>accept</action>` or `<action>refuse</action><reason>…</reason>`.
  A **refuse** escalates the next spawn to a stronger model via
  `next_tier_up(...)`.
- Prompts are single-source truth in `lollms_agentic/prompts.py`.

## 3. Single-agent is the default

`enable_multi_agent_mode` defaults to `False` in `CodeAgentConfig` (CLI) and
`GuiPrefs` (GUI). Use `--multi-agent` to opt in and `--single-agent` or
`LOLLMS_CODE_SINGLE_AGENT=1` to force it off (the env override wins after the
persisted `config.json` is restored).

## 4. Observability

| Option | Effect |
| :--- | :--- |
| `ma_log_to_file` | `SessionLogger` writes the whole run (system prompts, task prompts, rounds, tool calls) to `<workspace>/.lollms/logs/multi_agent_*.log` |
| `ma_show_prompts` | prints the exact system/task prompt each worker receives |

## 5. Auto Personality Select

An opt-in capability (`enable_auto_personality_select`, default `False`) that
lets the agent **pick a more suitable personality** for the task.

When enabled, the `personality_tools` LCP library is mounted and the agent
gains `tool_list_personalities` and
`tool_select_personality(personality_name, reason)`.

- Toggle: CLI `--config` → **Sub-Agent Delegation** → *🎭 Auto Personality
  Select*; GUI settings → *Auto Personality Select* switch.
- The session's `config` + `personality` are exposed to tools through the
  host-attached runtime handle
  `client._lollms_code_runtime = {"config": …, "personality": …}`, refreshed
  whenever the personality is swapped (startup, `/persona`, `/zoo`,
  `/workspace`, the settings zoo menu).
- The switch reuses `ZooManager.activate_persona_in_session(...)`.

## 6. Stream hygiene

`<tool …>…</tool>` and `<report>…</report>` blocks are rendered by the tool /
report panels, never printed from the prose stream. Anything that streams
model output funnels through
`lollms_agentic.harness.ReportStreamFilter` and **flushes its lookahead tail at
end-of-round** (the filter holds back up to `len("<report") - 1` trailing
characters while checking for an opener — skipping the flush silently crops the
end of every round).

## 7. Profile ↔ binding resolution

- `binding_profile_name` (preferred) or `binding_alias` keys into the binding
  profiles. A `binding_alias` that accidentally names **another profile**
  inherits its sibling's binding — but a nonsensical pairing (a LOCAL
  `llama_cpp*` binding for a remote, non-`.gguf` model name) is **refused**,
  rebound to a remote binding when one exists, and the correction is
  **persisted** into the effective YAML (`_autoheal_profile_binding_alias`).
