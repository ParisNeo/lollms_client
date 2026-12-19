---
name: Lollms Client Documentation Index
description: Entry point for the lollms_client skill library — routes any task to the right skill slug in one hop.
author: ParisNeo
version: 1.0.0
category: lollms_client/foundation
tags: [lollms_client, index, routing, skills]
visibility: visible
modifiable: true
---

# Lollms Client Documentation Index

This library teaches an LLM how to build applications with `lollms_client`.
Every skill is dense and self-contained; load only the one you need.

## Routing table

| Task | Load this skill |
|---|---|
| Install, build a client, first chat | `lollms_quickstart` |
| Which module owns a capability, where to add code | `lollms_architecture` |
| Choose a provider / find its config keys | `lollms_bindings_catalog` |
| Read a binding's description.yaml, discover & run its commands | `lollms_binding_commands` |
| Download GGUF models, run llama.cpp, bind vision projectors | `lollms_models_and_servers` |
| Multi-turn conversation, branching, persistence | `lollms_discussion` |
| Which `chat()` flag to flip, and its default | `lollms_chat_flags` |
| Context overflow, token counting, compression | `lollms_context_and_tokens` |
| Choose an `EventMode` and build a streaming renderer | `lollms_streaming_modes` |
| Write/edit workspace files via artefact tags | `lollms_artefacts_and_workspace` |
| Long-term memory, `mem_*` tags, dream cycles | `lollms_memory` |
| Personas, handbags, `SOUL.md`, persona RAG | `lollms_personality_and_handbags` |
| Author or load `SKILL.md` skills | `lollms_skills` |
| Tool-call wire format, anti-loop guards | `lollms_tool_calling` |
| Mount toolsets, session flags, LCP binding | `lollms_lcp` |
| Write or edit a toolset (`TOOLS.py`) | `lollms_toolsets` |
| Connect MCP servers | `lollms_mcp` |
| Bound code execution, sandbox allowlist, VRAM | `lollms_sandbox_and_resources` |
| Multi-round agents, sub-agents, workflows | `lollms_agentic` |
| Images, speech, music, video, vision queries | `lollms_media_and_speech` |
| Shipped apps and the mesh swarm runtime | `lollms_apps_and_mesh` |
| Phenix shared daemon, ports, IPC | `lollms_phenix_daemon` |

## The three facts that cause most bugs

1. **Client construction uses two tiers.** `llm_binding_profiles` (how to reach the
   engine) and `llm_model_profiles` (which model), with exactly one
   `is_default: True`. Unknown kwargs such as `binding_profiles=` are swallowed
   silently — see `lollms_quickstart`.
2. **`chat()` returns a dict, and `LollmsDiscussion` has no `system_prompt`
   argument.** Use `discussion.system_prompt = "…"` and
   `result["ai_message"].content` — see `lollms_discussion`.
3. **Turns end only on `<done/>`.** Prose-only rounds are corrected, not accepted —
   see `lollms_agentic` and `lollms_tool_calling`.

## Feature flags are opt-in

`enable_code_execution`, `allow_dynamic_tools`, `auto_approve_python`,
`enable_computer_use` and all four memory flags default to **`False`**. Full
table in `lollms_chat_flags`.
