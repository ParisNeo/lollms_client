# lollms_code — Autonomous CLI Coding Agent

A production-grade CLI tool that turns a single prompt into a full autonomous
coding session. Built on `lollms_client`'s high-grade Agent system.

## Features

- **Autonomous Loops**: Write → Test → Fix → Repeat, all from one prompt
- **Persistent Skills**: Creates SKILL.md files that survive across sessions
- **Episodic Memory**: Remembers what worked and what didn't
- **Sub-Agent Delegation**: Spawns focused child agents for complex tasks
- **Model Switching**: Adapts model mid-task for optimal performance
- **Workspace Isolation**: Each project gets its own sandbox
- **Intelligent Context**: Auto-injects workspace files, skills, and memories
- **Interactive REPL**: Multi-turn conversational mode for iterative work
- **Image Pasting**: `/paste` attaches a clipboard screenshot or image file to the next prompt

## Installation

```bash
pip install lollms_client[app]
```

## Quick Start

```bash
# Single-prompt autonomous mode
lollms-code "Implement a REST API client with retry logic"

# Interactive REPL mode with dynamic effort scaling
lollms-code -i --dynamic-effort

# Single prompt with fixed high reasoning effort
lollms-code --effort high "Prove the convergence of the algorithm"

# Unbounded autonomous mode (Infinite reasoning steps)
lollms-code --max-steps 0 "Perform long-horizon refactor across entire codebase"

# Target a specific project
lollms-code --workspace ./myproject "add unit tests for all modules"

# Point to a custom Handbag (specialized persona, custom tools, skills, memory)
lollms-code --handbag ./my_handbags/security_auditor "audit the authentication flow"
lollms-code -hb ./my_handbags/data_scientist -i

# Use a specific model
lollms-code --model qwen3:32b "refactor the database layer"
```

## Configuration: Universal Two-Tier Profiles

`lollms_code` uses the unified **Two-Tier Profile Architecture**:

1. **Connection Layer (`*_BINDINGS_*`)**: Defines server engines (Ollama, OpenAI, vLLM, etc.)
2. **Execution Layer (`*_PROFILES_*`)**: Defines models, vision flags, and routing profiles referencing a binding

### Embedded Configuration Wizard Architecture (Calling App Ownership)

When the provider wizard is invoked inside `lollms_code` (`lollms-code --config`):
- It runs in **Embedded Mode (`standalone=False`)**.
- The low-level wizard does not save prematurely to disk; it mutates configuration mappings in-memory and returns cleanly with `↩ Back to Agent Config`.
- The parent application (`lollms_code`) owns the saving lifecycle: when you select `💾 Save & Apply All Settings`, both the provider profiles (`config.yaml`) and the agent settings (`config.json`) are committed to disk atomically.

Configuration is automatically resolved from:
1. CLI arguments (`--profile`, `--model`, `--binding`, `--host`, `--api-key`)
2. `~/.lollms_client/config.yaml` or `~/.lollms-client/.env` (Config Wizard)
3. Local `.env` files in the workspace
4. `~/.lollms_client/lollms_code/config.json`

### Profile Example (`~/.lollms_client/config.yaml`)

```yaml
llm:
  bindings:
    local_ollama:
      binding_name: ollama
      host_address: http://localhost:11434
    cloud_openai:
      binding_name: openai
      service_key: sk-...
  profiles:
    coder:
      binding_alias: local_ollama
      model_name: qwen2.5-coder:7b
      forced_context_size: 32768
      is_default: true
    gpt4o:
      binding_alias: cloud_openai
      model_name: gpt-4o
      vision_enabled: true
```

### CLI Profile Selection

```bash
# Use a specific profile declared in your configuration
lollms-code --profile gpt4o "Refactor the authentication module"

# Run with full shell/Python autonomy or auto-approved safe mode
lollms-code --shell-autonomy full_access "Run system maintenance scripts"
lollms-code --auto-approve-python "Build and run integration tests"

# Quick override of model on the active profile
lollms-code --model llama3.2:3b "Write a quick test"
```

## How It Works

```
User Prompt
    │
    ▼
┌──────────────────────────────┐
│  1. Pre-Turn Hydration        │
│     • Memory decay + pull    │
│     • Skills context inject  │
│     • Workspace files scan   │
│     • Tool discovery         │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│  2. Autonomous Reasoning Loop  │
│  ┌────────────────────────┐  │
│  │ LLM generates via       │  │
│  │ _AgentStreamState       │  │
│  │ (intercepts <tool>,     │  │
│  │  <done/>)               │  │
│  └──────────┬─────────────┘  │
│             │                │
│    ┌────────┴───────┐       │
│    ▼                ▼       │
│  <tool>          <done/>    │
│    │                │       │
│  Execute         Break ✓    │
│  Inject result             │
│  Continue loop             │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│  3. Post-Turn Processing      │
│     • Strip thinking blocks   │
│     • Process memory tags     │
│     • Save episodic memory    │
│     • Create/update skills    │
│     • Return result dict      │
└──────────────────────────────┘
```

## Artefact Operation Metadata (CLI & GUI)

Every file the agent writes or edits is reported with an **operation** so you can
tell an in-place edit apart from a fresh file or an overwrite at a glance. Both
the CLI renderer and the GUI artefact cards surface the same four fields, which
originate from the `<processing type="artefact" ...>` tag:

| Field | Values | Meaning |
| :--- | :--- | :--- |
| `operation` | `create` \| `replace` \| `patch` | New file from scratch (`create`), full-body overwrite of an existing file (`replace`), or surgical SEARCH/REPLACE edit (`patch`). |
| `is_patch` | `true` \| `false` | Convenience boolean, `true` iff `operation == "patch"`. |
| `target_exists` | `true` \| `false` | Whether a file/artefact with this title already existed when the write started. |
| `artifact_type` | `code` \| `document` \| `note` \| … | The declared type of the artefact. |

What you see while streaming:

- **CLI** — a single-line marker (`🆕 Creating` / `♻️ Replacing` / `✏️ Patching`) followed by a boxed summary showing `File`, `Operation`, and `Status`.
- **GUI** — the artefact card's title verb switches between **Writing** (create), **Replacing** (overwrite), and **Patching** (edit), with matching icons/colors; on completion it reads **Created** / **Replaced** / **Patched**.

## Skills (Cross-Session Learning)

The agent automatically creates SKILL.md files after completing non-trivial
tasks. These persist in `~/.lollms_hub/lollms_code/skills/` and are loaded
in future sessions.

```bash
# List learned skills
lollms-code --list-skills
```

## Interactive Mode Commands

| Command | Description |
|---|---|
| `exit` / `quit` | Exit the REPL |
| `/effort [level]` | Inspect or switch reasoning effort (`none`, `low`, `medium`, `high`, `dynamic`, `default`) |
| `skills` | List all learned skills |
| `clear` | Clear conversation history |
| `models` | List available models for switching |
| `/shell` | Toggle shell & Python execution autonomy (`safe` vs `full_access`) |
| `/files` | List loaded workspace context files |
| `/clear-files` | Unload all files from active context |

---

## ⚡ Dynamic Reasoning Effort & Fast GUI Control

`lollms_code` provides full control over reasoning/thinking effort for models that support cognitive reasoning (e.g. OpenAI o-series, DeepSeek-R1, QwQ):

- **Fast Effort Selector (GUI)**: Situated directly in the top status header of the desktop UI. Switch between `Model Default`, `Off (none)`, `Low`, `Med`, `High`, and `Dynamic (Auto)` instantly without leaving the chat.
- **Dynamic Effort Escalation (`<effort level="..."/>`)**: When `--dynamic-effort` is active (or set to `Dynamic` in the GUI), the agent always begins at `none` (fast execution) and can climb on demand to `low`, `medium`, or `high` via `<effort level="none|low|medium|high"/>`.
- **Sub-Agent Effort Conditioning**: Master agents delegating via `tool_spinoff_agent` can pass a known effort level (`effort="high"`, or any unified **0–100** score such as `effort=70`) or enable sub-agent dynamic effort (`dynamic_effort=True`). In the multi-agent harness/orchestrator the orchestrator can also pin a worker's effort per delegation — `<delegate effort="70">` / `<harness_directive><effort>70</effort>` — and the harness carries a run-level `reasoning_effort` (from `prefs.reasoning_effort`). Effort is a unified 0–100 scale (`0`→`none`, `1–19`→`minimal`, `20–39`→`low`, `40–69`→`medium`, `70–94`→`high`, `95–100`→`max`) mapped onto each model's `supported_reasoning_efforts`.

---

## ⚠️ Infinite Reasoning Rounds Mode (`--max-steps 0`)

By setting `--max-steps 0` (or `0` in GUI settings), the agent operates in **Unbounded Autonomous Mode**:
- The reasoning loop continues indefinitely until the agent explicitly emits `<done/>` or the user presses Stop/Ctrl+C.
- **Safety Warning**: Unbounded execution can consume substantial token and API budgets if the model loops. Always monitor execution closely when operating in infinite mode!


### Shell interpreter choice

The shell tool can execute through a specific interpreter — set **Shell kind**
in `lollms-code --config` → *Shell & Code Execution Policies*, the GUI settings,
or `--shell cmd|powershell|pwsh|bash|sh` (default `auto` = cmd on Windows, sh
elsewhere). The active shell — with its syntax rules — is announced to the agent
both in the environment context and in `tool_execute_shell_command_prompt()`.

## Security Modes & Confirmation Architecture

- **Safe Mode vs Full Access**:
  - `safe` mode allows full data processing, math, data science, plotting, and workspace file editing while blocking potentially harmful actions (uncontrolled process spawning via `subprocess` or `os.system` escapes).
  - `full_access` mode allows unrestricted shell and system process execution.
- **UI vs CLI Confirmation**:
  - **GUI Mode (`lollms-code gui`)**: Confirmation requests are handled seamlessly in the browser/native window via a NiceGUI modal authorization dialog with code preview and line counts. No console prompts are displayed.
  - **CLI Mode (`lollms-code -i` / single prompt)**: When running in a terminal TTY, an interactive ASCIIColors prompt displays the code preview with `[y]es / [n]o / [a]lways / [v]iew` options.
  - **`--auto-approve-python`**: Bypass confirmation prompts for headless automation runs.

## 🤝 Multi-Agent Collaboration Mode

A specialized orchestration mode where a **harness agent** routes each prompt to
the cheapest sufficient strategy and, for complex work, runs a full
multi-agent collaboration across your ranked models.

**Where to configure it**

| Surface | Location |
| :--- | :--- |
| **CLI** | `lollms-code --config` → **🤝 Multi-Agent Collaboration (Mode: OFF)** (right under *Sub-Agents & Delegation*) |
| **GUI** | Settings → **Multi-Agent Mode** (left sidebar, under *Agent & System*) |

**Single-agent is the default.** `enable_multi_agent_mode` defaults to `False`
in both `CodeAgentConfig` and `GuiPrefs`. Flip it with the menu toggle, opt in
from the command line with `--multi-agent`, and force it off with
`--single-agent` or `LOLLMS_CODE_SINGLE_AGENT=1` (the env override wins after
the persisted `config.json` is restored).

The CLI sub-menu offers: toggle mode, spawn/reprocess model ranking, revoke /
re-activate, active-model subset, harness + orchestrator model aliases, manual
ranking, round budgets, internet enrichment, show ranked models, export, import.

### 🛡 Security: orchestrator-validated, never a human prompt

Workers run unattended, so they **never** ask the human to authorize an action
(that would hang the turn). Instead the harness routes every confirm request to
`MultiAgentHarness._orchestrator_confirm_handler`, which:

- asks the orchestrator model to judge the action (`ALLOW | reason` / `REJECT | reason`),
- falls back to a deterministic policy (blocks `rm -rf`/`mkfs`, privilege
  escalation, interactive pagers such as `more`/`less`/`vim`, `curl … | sh`,
  reverse shells) when no model is reachable,
- appends every verdict to a **Security Audit** trail (`SecurityAudit`).

Each harness result carries `audit: {total, allowed, rejected, entries}`, which
the CLI renders as a `🛡 Security Audit` table at the end of the turn.

| Budget | Meaning |
| :--- | :--- |
| Orchestrator rounds | max rounds the orchestrator itself may take |
| Default worker rounds | max rounds each spawned worker gets (`<extend rounds="N"/>` can raise it) |
| Max agents per turn | how many workers the orchestrator may spawn |
| Global round budget | **total** rounds across all agents — the runaway backstop |


### 1. Stage the model ranking (Settings → *Multi-Agent Mode*)

- **Spawn models ranking** — probes every configured LLM model profile
  (context size from `assets/models_ctx_sizes.json` + declared params, VLM /
  video / tool support, reasoning class, relative cost) and ranks them with a
  per-role score (`planner`, `coder`, `reasoner`, `vision`, `tool`,
  `summarizer`).
- **Internet enrichment (opt-in)** — one LLM call completes missing capability
  data (ctx, vision, video, tools, cost) before ranking.
- **Editable** — every capability of every model can be overridden in the table;
  overrides are tagged `manual` and survive a *Reprocess*.
- **Harness / orchestrator model** — pick the alias used by the router and the
  orchestrator (defaults to the top-ranked planner).
- **Revoke / Reprocess / Export / Import** — the strategy lives in
  `~/.lollms_client/lollms_code/multi_agent_ranking.json`; it can be revoked
  (kept but ignored), reprocessed, or moved between machines as JSON.

### 1b. Behaviour axes, enabled subset, manual rank

Every ranked model exposes three selection axes — **intelligence**, **speed**
and **cost** — plus a per-purpose vector (`planner`, `coder`, `reasoner`,
`vision`, `tool`, `summarizer`, `text`, `security`, `scouting`), all starting at
0.5 and editable/lockable by the operator.

| Policy | Chosen by |
| :--- | :--- |
| Orchestrator | `most_intelligent()` (or the explicit `orchestrator_model` / `harness_model`) |
| Atomic worker | `best_worker(tier="fastest" \| "cheapest")` |
| Role route | `best_for_purpose("coding")` (purpose → role map) |
| Escalation | `next_tier_up(previous_worker)` |

- **Enabled subset** — each model has an `Include` switch (`ModelCapability.enabled`).
  Disabled models stay visible in the table but are never drawn by
  `best_for` / `resolve_model` / `_model_catalog`; `is_active` is False when no
  model is enabled. Toggle it per model, or with *Enable all* / *Exclude all*
  (CLI: 🎯 Active Models).
- **Manual rank** — 📌 pin any model to a fixed position (`set_manual_rank`),
  nudge it (`move_manual`), or clear pins. A pin ALWAYS wins over the automatic
  order and survives a *Reprocess*. Any manual action (pin, move, edit a
  capability, set a purpose) also **re-activates** a revoked ranking.

### 2. Turn it on

Flip **Enable Multi-Agent Collaboration Mode** (plus the round budgets:
orchestrator rounds, worker rounds, max agents per turn, global round budget).
Then every prompt is routed:

| Route | When | What happens |
| :--- | :--- | :--- |
| `direct` | question / chat, no workspace work | the regular agent loop answers |
| `single_worker` | one atomic task | one specialized worker (best model for the role) executes it |
| `orchestrator` | multi-step / multi-file / multi-tool work | an orchestrator plans, delegates atomic tasks to workers, validates, and loops |

### 3. Orchestration contract

- **Findings index** — every worker report is indexed by id (`F1`, `F2`, …).
  The orchestrator passes findings to workers **by id**; content is only
  expanded into the worker's prompt on demand — no rewriting.
- **Round budgets** — each worker gets a round budget. A worker that runs out
  can emit `<extend rounds="N"/>` together with its partial report; the
  orchestrator may grant extra rounds (bounded).
- **Validation gate** — the orchestrator must finish with
  `validated=true` plus `tests` / `edge_cases` notes; an unvalidated finish is
  bounced back for a validation pass while rounds remain.
- **Control block** — the orchestrator replies with one
  `<harness_directive>{…}</harness_directive>` JSON object per turn
  (`spawn` | `finish`). Malformed replies fall back to a deterministic step so
  the turn never dies.
- **Staging + accept / refuse** — a worker stages its work and reports
  `<report>…</report>`. The orchestrator reviews the report and test results and
  answers `<action>accept</action>` or `<action>refuse</action><reason>…</reason>`.
  A **refuse** escalates the next spawn to a stronger model via
  `next_tier_up(...)`; a missing report is re-prompted once, then reported to
  the orchestrator as `[WORKER REPORT MISSING — worker_N]`.
- **Session log & prompt visibility** — `ma_log_to_file` writes the whole run
  (system prompts, task prompts, rounds, tool calls) to
  `<workspace>/.lollms/logs/multi_agent_*.log`; `ma_show_prompts` prints the
  exact system/task prompt each worker receives.
- **Stream hygiene** — `<tool …>…</tool>` and `<report>…</report>` blocks are
  hidden from the prose stream by `ReportStreamFilter` (they are surfaced by
  the tool / report panels instead).

Programmatic entry points:

```python
from lollms_client.lollms_agentic import (
    build_ranking_config, save_config, load_config,
    build_harness, MultiAgentHarness,
)
```

## 🎭 Auto Personality Select

An opt-in capability (`enable_auto_personality_select`, default **False**) that
lets the agent choose a more suitable personality for the task at hand.

When enabled, the `personality_tools` LCP library is mounted and the agent
gains:

| Tool | Effect |
| :--- | :--- |
| `tool_list_personalities` | lists installed personalities (scope, category, description, which is ACTIVE) |
| `tool_select_personality(personality_name, reason)` | switches the running session to that personality |

**Where to toggle**

| Surface | Location |
| :--- | :--- |
| **CLI** | `lollms-code --config` → **🤖 Sub-Agent Delegation** → *🎭 Auto Personality Select* |
| **GUI** | Settings → the model-switching group → *Auto Personality Select* switch |

Implementation notes: the session's `config` + `personality` are exposed to
tools through a host-attached runtime handle (`client._lollms_code_runtime =
{"config": config, "personality": personality}`), refreshed whenever the
personality is swapped (startup, `/persona`, `/zoo`, `/workspace`, the settings
zoo menu). The switch itself reuses
`ZooManager.activate_persona_in_session(...)`.

## Return Value

The `chat()` method returns a structured dictionary:

```python
{
    "response": str,              # Final text response
    "tool_calls": [...],          # All tool calls made
    "tool_results": [...],        # Raw tool results
    "rounds": int,                # Total reasoning rounds
    "workspace_changes": [...],   # Files created/modified
    "was_cancelled": bool,        # Cancellation status
    "skills_created": [...],      # New skills this turn
    "skills_updated": [...],      # Updated skills this turn
    "sub_agents_spawned": int,    # Child agent count
    "model_switches": [...],      # Model switches made
}
```