---
name: Lollms Client Architecture Map
description: Module-by-module map of lollms_client so you import from the right subpackage and extend the library in the right place.
author: ParisNeo
version: 1.0.0
category: lollms_client/foundation
tags: [lollms_client, architecture, modules, imports, bindings, discussions, personality]
visibility: loadable
modifiable: true
---

# Lollms Client Architecture Map

**When to use this skill**
- You are about to write code and need to know which module owns the capability.
- You are extending the library and need to know where a new file belongs.
- An import path is unclear or you suspect a circular-import trap.

---

## 1. Layered view

```text
┌──────────────────────────────────────────────────────────────────┐
│ APPLICATIONS      apps/lollms_code  apps/lollms_shell            │
│                   apps/lollms_bot   apps/lollms_config           │
├──────────────────────────────────────────────────────────────────┤
│ ORCHESTRATION     lollms_personality   lollms_agentic            │
│                   lollms_workflow                                │
├──────────────────────────────────────────────────────────────────┤
│ CONVERSATION      lollms_discussion  lollms_memory               │
│                   lollms_artefact    lollms_history              │
├──────────────────────────────────────────────────────────────────┤
│ BINDINGS          llm_  tti_  tts_  stt_  ttm_  ttv_  rag_       │
│                   tools_  connection_   (each = plugin folders)  │
├──────────────────────────────────────────────────────────────────┤
│ TRANSPORT         HTTP servers, provider APIs, local runtimes    │
└──────────────────────────────────────────────────────────────────┘
                          ▲
                  lollms_core.LollmsClient  (the facade over all layers)
```

`LollmsClient` (`lollms_core.py`) is the single facade. Everything above is
reachable through it; bindings are plugins loaded by name.

---

## 2. Subpackage table

| Path under `src/lollms_client/` | Responsibility | What an app usually imports |
|---|---|---|
| `lollms_core.py` | `LollmsClient` facade, profile dataclasses | `LollmsClient`, `LollmsBindingProfile`, `LollmsModelProfile` |
| `lollms_types.py` | Message-type enum | `MSG_TYPE` |
| `lollms_llm_binding.py` | LLM binding base + manager | `LollmsLLMBinding`, `LollmsLLMBindingManager` |
| `lollms_tools_binding.py` | Tool binding base + manager | `LollmsToolBinding`, `LollmsTOOLBindingManager` |
| `lollms_connection_binding.py` | Outbound messaging bindings | `LollmsConnectionBinding`, `ConnectionSendResult` |
| `lollms_bindings_utils.py` | Binding discovery helpers | `list_bindings`, `get_binding_desc` |
| `lollms_config.py`, `lollms_config_simple.py`, `lollms_config_cli_env.py` | Config objects and env/CLI resolution | `get_client_from_env` |
| `lollms_utilities.py` | Prompt shaping helpers | `PromptReshaper` |
| `lollms_discussion/` | Conversation tree, DB, chat loop, compression | `LollmsDiscussion`, `LollmsMessage`, `LollmsDataManager` |
| `lollms_memory/` | Long-term and failure memory | `LollmsMemoryManager`, `MemoryConfig`, `FailureMemory` |
| `lollms_personality/` | Personas, handbags, skills, agent state, tools manager | `LollmsPersonality`, `Agent`, `Handbag`, `Skill`, `SkillsManager`, `ToolsManager` |
| `lollms_artefact/` | Artefact store, import/export, data files | artefact classes via `LollmsClient` |
| `lollms_history/` | Conversation history persistence | history helpers |
| `lollms_agentic/` | Orchestrator, runners, sub-agent spawning | `LollmsClient` agentic entry points |
| `lollms_workflow/` | Declarative workflow graph engine | `Workflow`, `WorkflowEngine`, `WorkflowNode` (lazy-loaded) |
| `llm_bindings/` | 20+ LLM provider plugins | selected by `binding_name` |
| `tti_bindings/` | Text-to-image plugins | selected by `binding_name` |
| `tts_bindings/` | Text-to-speech plugins | selected by `binding_name` |
| `stt_bindings/` | Speech-to-text plugins | selected by `binding_name` |
| `ttm_bindings/` | Text-to-music plugins | selected by `binding_name` |
| `ttv_bindings/` | Text-to-video plugins | selected by `binding_name` |
| `rag_bindings/` | Retrieval-augmented generation stores | selected by `binding_name` |
| `tools_bindings/` | `lcp` (Lollms tool protocol) and `mcp` | selected by `binding_name` |
| `connection_bindings/` | discord, slack, telegram, whatsapp, webhooks, fastapi | selected by `binding_name` |
| `apps/` | Ready-made CLIs and GUIs | `lollms-code`, `lollms-shell`, `lollms-bot` |

---

## 3. Import cheat-sheet

```python
# Facade + profiles
from lollms_client import LollmsClient, LollmsBindingProfile, LollmsModelProfile

# Conversation
from lollms_client import LollmsDiscussion, LollmsMessage, LollmsDataManager

# Memory
from lollms_client import LollmsMemoryManager, MemoryConfig, FailureMemory

# Personality / skills / tools
from lollms_client import (
    LollmsPersonality, Agent, AgentRole, RAGDataSource,
    CapabilityFlags, SkillsManager, Skill, Handbag,
    SubAgentSpawner, ModelSwitcher, BindingToolsBuilder, ToolsManager,
)

# Binding introspection
from lollms_client import list_bindings, get_binding_desc
from lollms_client import LollmsLLMBinding, LollmsLLMBindingManager
from lollms_client import LollmsToolBinding, LollmsTOOLBindingManager
from lollms_client import LollmsConnectionBinding, LollmsConnectionBindingManager

# Messaging + prompt shaping
from lollms_client import MSG_TYPE, PromptReshaper

# Workflows (lazily loaded via module __getattr__)
from lollms_client import Workflow, WorkflowEngine, WorkflowNode, WorkflowStatus
```

`__init__.py` deliberately imports logging configuration **before** anything
else and routes workflow symbols through a PEP 562 `__getattr__` to avoid a
circular import during package bootstrap. Never move a top-level import above
the logging initialisation block.

---

## 4. Binding plugin contract

Every binding is a directory holding a `description.yaml` (metadata + accepted
parameters) and an `__init__.py` (the implementation), registered by its folder
name:

```text
src/lollms_client/llm_bindings/
    ollama/          __init__.py  description.yaml
    openai/          __init__.py  description.yaml
    llama_cpp_server/__init__.py  description.yaml  zoo.yaml
```

`description.yaml` separates two audiences:

- `global_input_parameters` — transport/auth (`host_address`, `service_key`,
  `verify_ssl_certificate`, …). These belong to the **binding profile**.
- `model_input_parameters` — per-model behaviour (`model_name`,
  `vision_enabled`, `native_tools_enabled`, …). These belong to the **model
  profile**.

It also carries `compatible_backends` and `advisory` lists. Treat the file as
the authoritative spec for a binding; never guess a config key.

Discover availability at runtime:

```python
from lollms_client import list_bindings, get_binding_desc

print(list_bindings("llm"))
print(get_binding_desc("llm", "ollama"))
```

---

## 5. Where to add code

| You need to… | Put it in |
|---|---|
| Talk to a new LLM/vision/audio provider | a new folder under the matching `*_bindings/` with `description.yaml` + `__init__.py` |
| Add a facade method used by all apps | `lollms_core.py` on `LollmsClient`, delegating to the binding |
| Change conversation behaviour (prompt, tools, compression) | `lollms_discussion/_mixin_*.py` |
| Add a tool capability | `tools_bindings/lcp/default_tools/<tool_name>/TOOLS.py` |
| Add a persona/skill system feature | `lollms_personality/` |
| Add a shipped CLI/GUI | `apps/` |
| Add a graph primitive | `lollms_workflow/` |

Keep new code small and single-purpose: `lollms_discussion` is split into
`_mixin_chat`, `_mixin_prompt`, `_mixin_memory`, `_mixin_compression`,
`_mixin_branch`, `_mixin_history`, `_mixin_delegation`, `_mixin_web`,
`_mixin_workshop`, `_mixin_core`, `_mixin_utils` — follow that pattern rather
than growing one file.

---

## 6. Data and runtime artefacts

- `lollms_data_folder` (constructor argument) is the client-wide root; defaults
  to `<package_dir>/data` and is created on construction, then forwarded to
  every binding instance.
- Discussions persist to SQLite when a database path is supplied to
  `LollmsDiscussion`; in-memory discussions need no file.
- `system_dir` (via `system_dir`/`lollms_system_path`/`cwd` kwargs) roots
  workspace-relative file access.
- Model files live under the models directory and are addressed by **basename**
  (see `lollms_models_and_servers`).

---

## 7. Routing

- Provider list & config keys → `lollms_bindings_catalog`
- Model download / servers / mmproj → `lollms_models_and_servers`
- Chat tree, branching, compression, flags → `lollms_discussion`
- Personas, handbags, skills, memory → `lollms_personality`
- Tool calling (`lcp`, `mcp`) → `lollms_lcp`, `lollms_mcp`
- Agentic loops & orchestration → `lollms_agentic`
- Workflow graphs → `lollms_workflow`
