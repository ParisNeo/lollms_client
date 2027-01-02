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
category: lollms_client/…      # API skills  |  domain/…  # non-API skills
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

> **Layout note.** Skills are stored in a **flat** `skills/<slug>/SKILL.md`
> layout — the loader (`SkillsManager._scan_directory`) reads only direct
> children of the skills root, so do **not** nest skills into category folders.
> The `category` frontmatter field carries the grouping (`lollms_client/*` for
> API-doc skills, `domain/*` for general domain skills).

The library has two namespaces:

- **`lollms_client/*`** — API documentation for the `lollms_client` framework.
- **`domain/*`** — general-purpose domain skills (documents, engineering,
  research, automation, agentic, memory, content).

## lollms_client API skills

| Slug | Skill | Covers |
|---|---|---|
| `lollms_apps_and_mesh` | Lollms Apps and Mesh | Use the shipped applications (lollms-code, lollms-shell, lollms-bot) and the mesh runtime... |
| `lollms_memory` | Lollms Memory System | Wire working, deep and archived memory into a turn — memory manager, mem_* tags, episodic... |
| `lollms_artefacts_and_workspace` | Lollms Artefacts and Workspace | Create and manage workspace files through artefact tags — types, visibility levels,... |
| `lollms_chat_flags` | Lollms Chat Turn Flags | Reference for every chat() boolean flag and its default — artefact, memory, media, office,... |
| `lollms_context_and_tokens` | Lollms Context and Token Budget | Measure tokens, size images, export wire-format context, and tune the compaction and... |
| `lollms_discussion` | Lollms Discussion and Chat | Drive stateful conversations with LollmsDiscussion — message tree, branching, chat() result... |
| `lollms_streaming_modes` | Lollms Streaming Modes (EventMode) | The four EventMode streaming contracts — how to pick one and build a renderer that branches... |
| `lollms_architecture` | Lollms Client Architecture Map | Module-by-module map of lollms_client so you import from the right subpackage and extend... |
| `lollms_binding_commands` | Lollms Binding Commands & description.yaml | Read a binding's description.yaml to discover global params, per-model params, and runnable... |
| `lollms_bindings_catalog` | Lollms Client Bindings Catalog | Pick and configure any LLM, image, speech, music, video, RAG, tools, or connection binding... |
| `lollms_client_docs_index` | Lollms Client Documentation Index | Entry point for the lollms_client skill library — routes any task to the right skill slug... |
| `lollms_client_skill` | Lollms Client (Master Skill) | One self-contained skill for building on lollms_client — a master SKILL.md routing over 16 topic references (17 files) under references/... |
| `lollms_models_and_servers` | Lollms Model Installation and Local Servers | Install GGUF models from Hugging Face or the zoo, handle quant subfolders and split shards,... |
| `lollms_profile_commands` | Lollms Profile Commands & Rich Command Schema | Use the cross-binding profile-commands system — profile-scoped commands, dynamic... |
| `lollms_quickstart` | Lollms Client Quickstart | Install lollms_client, build a client with binding and model profiles, then run a first... |
| `lollms_phenix_daemon` | Phenix Shared Daemon | Drive the Phenix shared modality daemon — port registry, IPC contract, API surface, and... |
| `lollms_media_and_speech` | Lollms Media and Speech | Generate images, video, music and speech, transcribe audio, and query a VLM — with the... |
| `mozart_ai_ttm` | Mozart AI Text-to-Music | Generate complete songs, inpaint passages, and create stem loops with the Mozart AI TTM... |
| `lollms_agentic` | Lollms Agentic Execution | Run multi-round agents — round budget, done semantics, sub-agent delegation, orchestration,... |
| `lollms_personality_and_handbags` | Lollms Personalities and Handbags | Build a persona with LollmsPersonality and a handbag folder — SOUL.md, tools, skills, RAG... |
| `lollms_skills` | Lollms Skills System | Author and load SKILL.md skills — frontmatter contract, visibility tiers, references... |
| `lollms_sandbox_and_resources` | Lollms Sandbox and Resources | Configure code execution safely — sandbox module allowlist, timeouts, autonomy levels,... |
| `lollms_lcp` | Lollms LCP Tool Bindings | Use the LCP tool protocol — create the binding, mount toolsets, gate by session flags,... |
| `lollms_mcp` | Lollms MCP Integration | Connect Model Context Protocol servers as a tool binding — server manifests, security... |
| `lollms_tool_calling` | Lollms Tool Calling | The exact tool-call wire format, the two calling tiers, the tool_result envelope, and every... |
| `lollms_toolsets` | Authoring LCP Toolsets | Write and edit an LCP toolset — TOOLS.py conventions, description.yaml, sandbox rules,... |

## Domain skills

| Slug | Skill | Covers |
|---|---|---|
| `assumption_fixing_and_rapid_execution` | Assumption Fixing and Rapid Execution | This skill codifies a self-correction protocol to eliminate redundant assumptions, reduce... |
| `async_multi_agent_coordination` | Asynchronous Multi-Instance Spawning and Coordination | Patterns and Python implementations for spawning multiple asynchronous worker instances,... |
| `proactive_partner_bridge` | Proactive Partner Bridge Server | Architecture and usage guide for the Couples Counselor Bridge Server — multi-platform... |
| `skill_rsi_toolsmith` | Skill RSI & Toolsmith Self-Improvement | Self-improvement workflow for SKILL.md files: read → modify → test → (test agent) → commit |
| `desktop_automation` | Desktop Automation | Vision-driven desktop automation loop for inspecting screens, locating UI elements, typing,... |
| `file_organization` | Autonomous File Organization | Four-phase autonomous methodology for scanning directories, building classes.md and... |
| `artifacts_and_patching` | Lollms Artifacts and Surgical Patching | Teaches the model how to formulate strategic <coding_plan> blocks, apply... |
| `text_generation` | Lollms Text Generation | Guides the model on performing basic text generation, counting tokens, detokenizing lists,... |
| `document_analysis_and_extraction` | Document Analysis and Extraction | In-depth workflow for extracting text, tables, schemas, and applying corrections or... |
| `docx_mastery` | DOCX Document Creation, Styling, and Annotation Mastery | Comprehensive guide to creating, styling, editing, and annotating professional Microsoft... |
| `latex_mastery` | LaTeX Document Writing, Scientific Typesetting, and Autonomous Compilation Mastery | Comprehensive guide to writing publication-grade LaTeX (.tex) documents, equations, TikZ... |
| `multimodal_parsing` | Lollms Multimodal Document and Image Parsing | Teaches how to import, parse, and process PDF, DOCX, PPTX, and image files using... |
| `pptx_mastery` | PPTX Presentation Design, Template Cloning, and python-pptx Mastery | Comprehensive guide to designing, creating, cloning, and updating professional 16:9... |
| `xlsx_mastery` | XLSX Spreadsheet Modeling, Financial Dashboards, and openpyxl Mastery | Comprehensive guide to designing, creating, calculating, formatting, and charting... |
| `fullstack_development` | Full-Stack Development | Architecture, conventions, and implementation workflows for full-stack systems, backend... |
| `git_workflow_mastery` | Git Workflow Mastery | Safe, professional Git workflow guidelines, branch isolation, and uncommitted change... |
| `cognitive_memory` | Lollms Cognitive Persistent Memory | Teaches the model about the persistent tiered memory system (Level 1 Working, Level 2 Deep,... |
| `bibliography_and_research` | Bibliography and Research | Methodology for searching academic papers, extracting citations, structuring... |
| `deep_websearch_and_extraction` | Deep Web Search and Extraction | Protocol for multi-source web searches, page content scraping, evidence corroboration, and... |
| `harness_report` | Harness Self-Critique and Report | Critique the agent harness you are running inside and file a structured report of its bugs, waste, and prompt defects so maintainers can recursively improve it. |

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
