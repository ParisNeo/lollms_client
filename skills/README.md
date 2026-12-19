
# lollms_client — Agent Skill Library

A documentation-derived skill library that teaches an LLM or coding agent how to
build applications with [`lollms_client`](../README.md).

Every skill follows the same contract, so any agent that understands
`SKILL.md` frontmatter can use the whole library.

## Skill format

```
<slug>/
├── SKILL.md          # required — YAML frontmatter + dense body
└── references/       # optional — verbatim source material
```

```yaml
---
name: Human Readable Title
description: One action-oriented sentence, under 200 characters.
author: ParisNeo
version: 1.0.0
category: lollms_client/…
tags: [lollms_client, …]
visibility: loadable      # visible | loadable | searchable
modifiable: true          # absent ⇒ treated as read-only
---
```

- **`visible`** — body is embedded in the prompt immediately.
- **`loadable`** — the agent sees name + description and calls `tool_load_skill`.
- **`searchable`** — hidden until `tool_search_skills` finds it.
- **`modifiable`** — must be declared; absent means read-only (the loader injects
  an explicit `modifiable: false`).

Only `lollms_client_docs_index` is `visible`; everything else is `loadable` to
keep the prompt small.

## Skills

| Slug | Covers |
|---|---|
| `lollms_client_docs_index` | routing table — **start here** |
| `lollms_quickstart` | install, two-tier client, first generate, first chat, app skeleton |
| `lollms_architecture` | module map, import cheat-sheet, where to add code |
| `lollms_bindings_catalog` | every binding per modality + how to read `description.yaml` |
| `lollms_binding_commands` | `description.yaml` tiers, command contract, wizard/GUI runners |
| `lollms_models_and_servers` | GGUF install, shards, quant subfolders, mmproj, local servers |
| `lollms_discussion` | message tree, branching, `chat()` result dict, workspaces, persistence |
| `lollms_chat_flags` | every `chat()` boolean flag and its real default |
| `lollms_context_and_tokens` | token counting, compaction/compression gates, budget hygiene |
| `lollms_artefacts_and_workspace` | artefact tags, visibility tiers, patching, workspace modes |
| `lollms_memory` | memory tiers, `mem_*` tags, episodic policy, dream cycles |
| `lollms_personality_and_handbags` | `LollmsPersonality`, `Handbag`, `SOUL.md`, persona RAG |
| `lollms_skills` | authoring and loading `SKILL.md`, visibility, skill tools |
| `lollms_tool_calling` | XML tool grammar, two tiers, anti-loop guards, `<done/>` |
| `lollms_lcp` | LCP binding, mounting vs admission, session flags, toolset families |
| `lollms_toolsets` | `TOOLS.py` conventions, staging editor, `tool_maker` |
| `lollms_mcp` | MCP servers as a tool binding, security, hooks |
| `lollms_sandbox_and_resources` | sandbox allowlist, timeouts, autonomy levels, VRAM |
| `lollms_agentic` | round loop, sub-agents, orchestrator persona, workflows |
| `lollms_media_and_speech` | TTI/TTS/STT/TTM/TTV calls and their gating flags |
| `lollms_apps_and_mesh` | `lollms-code`, `lollms-shell`, `lollms-bot`, mesh runtime |
| `lollms_phenix_daemon` | shared daemon, port registry, IPC, music services |

## Unchanged domain skills

These predate this library and are not lollms_client API documentation; they are
kept as-is: `artifacts_and_patching`, `assumption_fixing_and_rapid_execution`,
`async_multi_agent_coordination`, `bibliography_and_research`,
`cognitive_memory`, `deep_websearch_and_extraction`, `desktop_automation`,
`document_analysis_and_extraction`, `docx_mastery`, `file_organization`,
`fullstack_development`, `git_workflow_mastery`, `latex_mastery`,
`multimodal_parsing`, `pptx_mastery`, `proactive_partner_bridge`,
`skill_rsi_toolsmith`, `text_generation`, `xlsx_mastery`.

## Using the library

Point the `SkillsManager` at this folder:

```python
from lollms_client import LollmsPersonality

personality = LollmsPersonality.from_handbag(client, "my_handbag")   # reads my_handbag/skills/
```

or register it explicitly:

```python
from lollms_client import Handbag

handbag = Handbag("my_handbag")
handbag.register_skills_dir("skills")
```

The loader indexes the directory slug as an alias, so `tool_load_skill("lollms_lcp")`
and `tool_load_skill("Lollms LCP Tool Bindings")` both resolve.

## Provenance

Each skill's body is distilled from the corresponding documentation in this
repository. The `## Deep References` section of every skill names the exact
upstream files (for example `docs/lcp/10_TOOLSET_AUTHORING_GUIDE.md`), so the
agent can load the authoritative source when the condensed body is not enough.
Regenerate a skill whenever its source documentation changes.
