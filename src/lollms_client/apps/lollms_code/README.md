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
- **Sub-Agent Effort Conditioning**: Master agents delegating via `tool_spinoff_agent` can pass a known effort level (`effort="high"`) or enable sub-agent dynamic effort (`dynamic_effort=True`).

---

## ⚠️ Infinite Reasoning Rounds Mode (`--max-steps 0`)

By setting `--max-steps 0` (or `0` in GUI settings), the agent operates in **Unbounded Autonomous Mode**:
- The reasoning loop continues indefinitely until the agent explicitly emits `<done/>` or the user presses Stop/Ctrl+C.
- **Safety Warning**: Unbounded execution can consume substantial token and API budgets if the model loops. Always monitor execution closely when operating in infinite mode!

## Security Modes & Confirmation Architecture

- **Safe Mode vs Full Access**:
  - `safe` mode allows full data processing, math, data science, plotting, and workspace file editing while blocking potentially harmful actions (uncontrolled process spawning via `subprocess` or `os.system` escapes).
  - `full_access` mode allows unrestricted shell and system process execution.
- **UI vs CLI Confirmation**:
  - **GUI Mode (`lollms-code gui`)**: Confirmation requests are handled seamlessly in the browser/native window via a NiceGUI modal authorization dialog with code preview and line counts. No console prompts are displayed.
  - **CLI Mode (`lollms-code -i` / single prompt)**: When running in a terminal TTY, an interactive ASCIIColors prompt displays the code preview with `[y]es / [n]o / [a]lways / [v]iew` options.
  - **`--auto-approve-python`**: Bypass confirmation prompts for headless automation runs.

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