
---
name: Lollms Client (Master Skill)
description: Build any application on lollms_client — master index over 15 on-demand reference files covering clients, bindings, chat, tools, memory, media and apps.
author: ParisNeo
version: 1.1.0
category: lollms_client/foundation
tags: [lollms_client, index, master-skill, references, lollms-code]
visibility: loadable
modifiable: true
---

# Lollms Client — Master Skill

This is the **single, self-contained skill for building anything on `lollms_client`**.
Its body is a map. The deep material lives in `references/` as separate files that
you pull in *on demand* — never load all of them, load the one that answers your
question.

## How to use this skill

1. Read the **Routing table** below and pick the 1–3 reference files you need.
2. Call `tool_read_skill_reference(title="Lollms Client (Master Skill)", path="0X-....md")`.
3. Write code only after you have read the conservative facts in the reference.
4. Every reference ends with a **Deep References** section naming the upstream
   repository docs — load those only if the condensed content is not enough.

> Reference files are plain Markdown. Paths are POSIX-relative to `references/`.

---

## Routing table

| Your task | Read this reference file |
|---|---|
| First working script, client construction, API-surface tour | `00-overview.md` |
| Profiles, lazy binding, switching models/modalities, `save_config()`, env vars | `01-client-and-profiles.md` |
| Profile ↔ binding resolution, `binding_alias` traps, local/remote pairing guard, autoheal | `01-client-and-profiles.md` |
| Which provider to choose, its name + config keys, per-modality bindings | `02-bindings-catalog.md` |
| `LollmsDiscussion`, `chat()` result dict, branching, persistence, regeneration | `03-discussion-and-chat.md` |
| Every `chat()` boolean flag, defaults, which ones are opt-in, recipes | `04-chat-flags.md` |
| Token counting, context zones, `get_context_status`, compression | `05-context-and-tokens.md` |
| `EventMode` contracts, building a streaming renderer, warm-up events | `06-streaming.md` |
| Workspace files via artefact tags, visibility levels, sync, patching | `07-artefacts-workspace.md` |
| Tiered memory, `mem_*` tags, episodic memory, dream cycle, RAG pre-hydration | `08-memory.md` |
| `LollmsPersonality`, handbags, `SOUL.md`, skills system, creating skills | `09-personality-skills.md` |
| Tool-call wire format, LCP binding, toolsets, MCP servers, tool admission | `10-tools-lcp-mcp.md` |
| Built-in tool libraries (`models_tools`, `personality_tools`, …), stream block filter, error notice rules | `10-tools-lcp-mcp.md` |
| Multi-round agents, `<done/>`, sub-agents, orchestration, workflows | `11-agentic-and-workflows.md` |
| Multi-agent harness: model ranking axes, enabled subset, manual rank, accept/refuse + escalation, session log | `11-agentic-and-workflows.md` |
| Images, video, music, TTS, STT, live streaming STT, VLM queries | `12-media-and-speech.md` |
| Sandbox allowlist, execution timeouts, secrets subsystem, secure MCP, ops | `13-sandbox-secrets-ops.md` |
| Shell jobs: autopromote + poll contract, console code-page decoding | `13-sandbox-secrets-ops.md` |
| Shipped apps (`lollms-code`, `lollms-shell`, `lollms-bot`), mesh swarm, drones | `14-apps-and-mesh.md` |
| lollms-code defaults: single-agent default, auto personality select, retired apps | `14-apps-and-mesh.md` |
| Pick the smallest example that matches a task | `15-examples-cookbook.md` |

---

## The ten facts that cause most bugs

1. **Two-tier profiles.** `llm_binding_profiles` (how to reach the engine) +
   `llm_model_profiles` (which model, exactly one `is_default: True`). Unknown
   kwargs like `binding_profiles=` are swallowed silently by `**kwargs`.
2. **`chat()` returns a dict**, not a string — read `result["ai_message"].content`.
3. **`LollmsDiscussion(client)` has no `system_prompt=` argument.** Assign
   `discussion.system_prompt = "…"` after construction.
4. **Feature flags are opt-in.** `enable_code_execution`, `allow_dynamic_tools`,
   `enable_memory`, `enable_computer_use`, `enable_powerpoint`, `enable_excel`,
   `enable_word` and friends all default to `False`.
5. **Agentic turns end only on `<done/>`.** A prose-only round is corrected, not
   accepted.
6. **Tool calls are XML.** `<tool name="…">…</tool>` with one child tag per
   parameter, body verbatim. `tool_result` is the envelope you return.
7. **A binding's `description.yaml` is the contract.** `global_input_parameters`
   go in `binding_config`; `model_input_parameters` go in the model profile.
8. **`SkillsManager` reads only direct children** of the skills root — skills are
   flat, `skills/<slug>/SKILL.md`. `references/` inside a skill is first-class and
   read on demand via `tool_read_skill_reference`.
9. **Secrets are pointers, never literals.** Use a `SecretRef`; resolve at the
   boundary; never log a resolved value.
10. **Count tokens before you grow the prompt.** `get_context_status()` tells you
    the zones; `compress_context()` folds the branch when you cross the budget.

---

## Minimal verified client (copy-paste anchor)

```python
from lollms_client import LollmsClient, LollmsDiscussion

client = LollmsClient(
    llm_binding_profiles={
        "local": {
            "binding_name": "ollama",
            "binding_config": {"host_address": "http://localhost:11434"},
        },
    },
    llm_model_profiles={
        "default": {
            "binding_profile_name": "local",
            "model_name": "llama3.1:8b",
            "is_default": True,
        },
    },
)

discussion = LollmsDiscussion(client)
discussion.system_prompt = "You are a concise engineering companion."
result = discussion.chat("Explain Python generators in two sentences.")
print(result["ai_message"].content)
```

---

## Reference map (what lives where)

| File | Size | One-line summary |
|---|---|---|
| `00-overview.md` | core | Install, the two entry points, API surface tour, failure table |
| `01-client-and-profiles.md` | core | Profile dataclasses, lazy instantiation, switching, config persistence |
| `02-bindings-catalog.md` | core | Every LLM / TTI / TTS / STT / TTM / TTV / RAG / tools / connection binding |
| `03-discussion-and-chat.md` | core | Message tree, `chat()` contract, branching, persistence, regeneration |
| `04-chat-flags.md` | core | Complete boolean flag table + defaults + cross-flag gotchas |
| `05-context-and-tokens.md` | core | `get_context_status()`, zones, image tokens, compression state |
| `06-streaming.md` | core | `EventMode`, callbacks, renderer skeleton, warm-up events |
| `07-artefacts-workspace.md` | feature | Artefact tag grammar, visibility levels, sync, storage |
| `08-memory.md` | feature | Working/deep/archived tiers, `mem_*` tags, dream cycle |
| `09-personality-skills.md` | feature | Handbags, `SOUL.md`, `LollmsPersonality`, `SkillsManager` |
| `10-tools-lcp-mcp.md` | feature | Wire format, two tiers, LCP mount, toolset authoring, MCP |
| `11-agentic-and-workflows.md` | feature | Round budget, `<done/>`, sub-agents, `WorkflowEngine` |
| `12-media-and-speech.md` | feature | Image, video, music, TTS, STT + live streaming STT, VLM |
| `13-sandbox-secrets-ops.md` | ops | Sandbox allowlist, timeouts, secrets, tenant context |
| `14-apps-and-mesh.md` | ops | `lollms-code`, `lollms-shell`, `lollms-bot`, mesh, drones |
| `15-examples-cookbook.md` | recipes | Runnable snippets indexed by goal |

---

## Deep References

- `README.md` — package overview and install matrix
- `docs/` — 43 topic documents (the upstream source of every reference here)
- `docs/flags/` — one document per `chat()` boolean flag
- `docs/lcp/` — the 12-part LCP documentation series
- `docs/phenix_docs/` — shared modality daemon documentation
- `skills/` — the flat per-topic skill library (smaller, single-topic skills)
