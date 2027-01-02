# 🏛️ Lollms Agentic: Two-Tier Orchestrator/Worker Doctrine

The `lollms_agentic` package implements the **Two-Tier Execution Doctrine** for the LoLLMS framework. It structurally separates high-level cognitive coordination from atomic tool execution into two isolated agent tiers.

---

## 🎯 1. Core Architectural Separation

```
                       User Request
                            │
                            ▼
              ┌───────────────────────────┐
              │    ORCHESTRATOR TIER      │
              │  (Persistent Context)     │
              │  • PLAN                   │
              │  • DELEGATE               │
              │  • VERIFY (Inspector)     │
              └─────────────┬─────────────┘
                            │
             Delegates task │ Returns plain-data
             + context files│ report envelope
                            ▼
              ┌───────────────────────────┐
              │       WORKER TIER         │
              │   (Disposable Context)    │
              │  • Tool Execution         │
              │  • Artifact Writes        │
              │  • File Edits / Patches   │
              └───────────────────────────┘
```

### A. The Orchestrator Tier
- **Coordination Only**: The Orchestrator plans, delegates, and verifies. It has **no tool-call grammar and no direct file-writing authority** in its context window.
- **Structural Immunity**: Because the Orchestrator's prompt contains zero tool syntax, it is structurally impossible for it to hallucinate or misfire tool executions.
- **Dual-View Context**:
  - **Model View**: The Orchestrator sees the verbatim coordination history: its own `<plan>` steps, `<delegate>` blocks, `<verify>` judgements, and incoming `[WORKER REPORT]` envelopes.
  - **User/UI View**: The user sees natural conversational summaries along with structured execution events (`MSG_TYPE_WORKER_SPAWN_START/END`) or processing blocks.

### B. The Worker Tier
- **Disposable Execution Sandbox**: Each worker is a short-lived sub-agent instantiated to perform a single atomic unit of work.
- **Minimal Context**: The worker receives only the specific task description and the contents of explicitly assigned files (`WORKER_TASK_TEMPLATE`). It has no prior conversation history.
- **Full Tool Doctrine**: The worker has access to the full execution toolset (Python execution, shell commands, file writing, database queries).
- **Clean Termination**: The worker wraps its findings in a `<report>...</report>` envelope and terminates with `<done/>`. Its transient execution context is immediately discarded upon completion.

---

## 📋 2. Orchestration Grammar & Verbs

The Orchestrator communicates through four specific verbs:

### 1. PLAN (`<plan>`)
Emits a numbered checklist of atomic steps required to accomplish the user's goal. This roadmap is automatically tracked in `progress.md`:
```xml
<plan>
1. Inspect dataset structure and identify missing fields
2. Write data processing script to clean records
3. Execute script and verify output CSV
</plan>
```

### 2. DELEGATE (`<delegate>`)
Hands a single atomic step to a specialist worker, specifying the task, the files it needs, and (optionally) a per-worker reasoning effort:
```xml
<delegate effort="70">
<task>
Write a Python script 'clean_data.py' that loads 'raw_data.csv', removes null values in the 'age' column, and saves to 'cleaned_data.csv'.
</task>
<context_files>
raw_data.csv
</context_files>
</delegate>
```

The optional `effort` attribute pins that one worker's reasoning effort on the **unified 0–100 scale** (or as a token). Omit it and the worker inherits the orchestrator's run-level effort. See *§5. Standardized Reasoning Effort (0–100)* below.

Specialist sub-agents can also be spawned with known reasoning effort or dynamic effort scaling using `tool_spinoff_agent`:
```json
<tool>{
  "name": "tool_spinoff_agent",
  "parameters": {
    "agent_name": "MathSpecialist",
    "task": "Prove convergence of the loss function",
    "effort": "high",
    "dynamic_effort": false
  }
}</tool>
```

### 3. VERIFY (`<verify>`)
Dispatches an independent **Inspector Worker** to verify ground truth in the workspace (checking file existence, running tests, or inspecting outputs) rather than trusting self-reported claims:
```xml
<verify step="2">
Inspector confirmed 'clean_data.py' exists, executes without errors, and produced 'cleaned_data.csv' with 0 nulls.
</verify>
```

### 4. FINISH (`<done/>`)
When all plan steps are marked complete in `progress.md`, the Orchestrator delivers its final conversational response to the user and terminates:
```xml
All data cleaning tasks have been completed and verified. The cleaned dataset is ready in 'cleaned_data.csv'.

<done/>
```

---

## ⚡ 5. Standardized Reasoning Effort (0–100)

Every layer of the agentic stack now speaks ONE effort scale: an integer
**0–100** that is banded onto the canonical effort vocabulary and then
projected onto whatever tiers each model actually supports.

| Score band | Canonical effort |
| :--- | :--- |
| `0` | `none` (reasoning off) |
| `1–19` | `minimal` |
| `20–39` | `low` |
| `40–69` | `medium` |
| `70–94` | `high` |
| `95–100` | `max` |

The mapping lives in `LollmsLLMBinding` (`lollms_llm_binding.py`):
`effort_score_to_string()`, `effort_string_to_score()`,
`coerce_effort_value()`. Both `normalize_reasoning_effort()` and
`translate_reasoning_effort()` accept an `int`, a numeric string (`"70"`), or a
token (`"high"`), and project the result onto the model's
`supported_reasoning_efforts`. So `reasoning_effort=70` and
`reasoning_effort="high"` are equivalent, and `reasoning_effort=0` disables
reasoning.

### Who can set it
- **The caller / UI** — pass `reasoning_effort=<0-100 or token>` to
  `chat(…)` / `generate_from_messages(…)`.
- **The model, dynamically** — with `dynamic_effort=True` the model emits
  `<effort level="60"/>` (numeric or token) and the next round adopts it.
- **The multi-agent harness** — `MultiAgentHarness.reasoning_effort` (seeded
  from `prefs.reasoning_effort`) is the run-level default forwarded to the
  orchestrator turn and every spawned worker.
- **The orchestrator, per-worker** — a harness directive
  `<harness_directive><effort>70</effort>…</harness_directive>` or a
  `<delegate effort="70">` / `<delegate effort="high">` attribute overrides the
  run-level default for that single worker. `OrchestratorAgent` accepts
  `reasoning_effort=` at construction and forwards it to its own generation
  and to `WorkerAgent.run(…, reasoning_effort=…)`.

Resolution precedence: per-worker override → run-level harness/orchestrator
effort → the model binding's own default.

---

## 🧠 Model Ranking — behaviour axes & selection policy

`lollms_agentic/model_ranking.py` scores every configured model profile on three
**behaviour axes** — `intelligence`, `speed`, `cost_score` — plus a per-purpose
vector (`PURPOSE_KEYS`: planner, coder, reasoner, vision, tool, summarizer,
text, security, scouting; each starts at 0.5 and may be set/locked).

**Selection policy**

| Need | API |
| :--- | :--- |
| Orchestrator (most intelligent) | `ModelRankingConfig.most_intelligent()` |
| Atomic worker (fastest / cheapest) | `best_worker(tier="fastest" \| "cheapest")` |
| Role routing by purpose | `best_for_purpose("coding")` |
| Escalation after a refusal | `next_tier_up(after=cap)` |

**Enabled subset** — `ModelCapability.enabled` (default True);
`ModelRankingConfig.active_models()` is the only pool used by `best_for`,
`resolve_model`, `is_active` and `MultiAgentHarness._model_catalog`.

**Manual rank** — `set_manual_rank(alias, pos|None)`, `move_manual(alias, ±n)`,
`clear_manual_ranks()`; pins always beat the automatic order and survive
`reprocess_config`. Any manual action re-activates a revoked config.

**Worker contract** — workers stage their work, report with
`<report>…</report>` + `<done/>`, and the orchestrator reviews the report and
answers `<action>accept</action>` or `<action>refuse</action><reason>…</reason>`
(a refusal seeds escalation to a stronger model).

**Observability** — `lollms_agentic/session_log.py::SessionLogger` writes the
full session to `<workspace>/.lollms/logs/multi_agent_*.log`; `ma_show_prompts`
exposes each worker's exact system/task prompt.

## 📦 3. Storage & Versioning Integration

The two-tier engine operates seamlessly across both LoLLMS discussion sessions and standalone personality agents:

| Environment | Versioning Strategy | File Handling |
| :--- | :--- | :--- |
| **`LollmsDiscussion`** | `disable_artefact_versioning=False` | Database-backed history with `.versions/` snapshots and `.lam` logical twins. |
| **`LollmsPersonality`** | `disable_artefact_versioning=True` | Direct live workspace filesystem operations with Git integration. |

---

## 🚀 4. Python API Example

```python
from lollms_client import LollmsClient
from lollms_client.lollms_agentic import AgenticRunner
from lollms_client.lollms_personality import LollmsPersonality

client = LollmsClient(llm_binding_name="ollama", llm_binding_config={"model_name": "qwen2.5-coder:7b"})
personality = LollmsPersonality(
    name="LeadArchitect",
    workspace_path="./workspace",
    lollms_client=client
)

# Run via two-tier agentic mode
response = personality.chat(
    prompt="Analyze sales.csv and produce a quarterly report summary in report.md",
    orchestrator_mode=True
)

print(response["response"])
```