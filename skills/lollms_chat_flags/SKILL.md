---
name: Lollms Chat Turn Flags
description: Reference for every chat() boolean flag and its default — artefact, memory, media, office, tools, security, and persona switches.
author: ParisNeo
version: 1.0.0
category: lollms_client/conversation
tags: [lollms_client, chat, flags, configuration, artefacts, memory, security]
visibility: loadable
modifiable: true
---

# Lollms Chat Turn Flags

**When to use this skill**
- You must enable or disable a capability for a single turn.
- You need the exact default so you do not accidentally arm code execution.
- A feature "does nothing" and you suspect it was never switched on.

Source of truth: `docs/flags/README.md` and `docs/CHAT_BOOLEAN_FLAGS.md`,
reconciled against `ChatMixin.chat()`.

> **⚠️ Kwarg-only flags**: a handful of documented flags are NOT declared
> parameters of `chat()` — they are absorbed by `**kwargs` and forwarded to the
> binding/downstream resolver: `stream`, `clean_reasoning_at_save`,
> `list_available_models`, the media video/music/speech toggles
> (`enable_generate_video`, `enable_edit_video`, `enable_generate_music`,
> `enable_edit_music`, `enable_synthesize_speech`), and the RSI flags
> (`enable_toolsmith`, `enable_skillmaker`). They still work when passed as
> keyword arguments. `ChatMixin.chat()`'s declared signature is the single source
> of truth.

---

## 1. Mental model

Every capability is a **per-turn keyword argument** of `discussion.chat(...)`.
Nothing is global: the same discussion can run a safe turn and then a
code-executing turn.

Defaults are conservative. In particular `enable_code_execution`,
`allow_dynamic_tools`, `enable_computer_use` and all four
memory flags default to **`False`**. (The old `auto_approve_python` boolean was
**removed** — silence Python prompts via an all-`True` `python_family_permissions`
dict, or drop the sandbox with `python_autonomy_level="full_access"`.)

```python
result = discussion.chat(
    "Summarise this repo",
    enable_artefacts=True,
    enable_memory=False,
    enable_code_execution=False,
)
```

---

## 2. Core loop

| Flag | Default | Effect |
|---|---|---|
| `stream` | `False` | stream tokens through `streaming_callback` |
| `enforce_end_tag` | `False` | require `<done/>` from round 1 |
| `dynamic_effort` | `False` | adapt `reasoning_effort` per round via `<effort level="..."/>` (token or 0–100 int) |
| `verbose` | `False` | per-round telemetry (independent of `debug`) |
| `list_available_models` | `False` | expose the model catalogue |
| `remove_thinking_blocks` | `True` | strip `<think>` blocks from the saved message |

`max_nb_rounds` (default `20`) is the agentic budget; `<= 0` or `inf` means
unbounded until `<done/>`.

---

## 3. Artefacts (workspace files)

| Flag | Default | Parent |
|---|---|---|
| `enable_artefacts` | `True` | — |
| `auto_activate_artefacts` | `True` | `enable_artefacts` |
| `enable_notes` | `True` | `enable_artefacts` |
| `enable_skills` | `True` | `enable_artefacts` |
| `enable_inline_widgets` | `False` | `enable_artefacts` |
| `enable_forms` | `False` | `enable_artefacts` |
| `enable_books` | `False` | `enable_artefacts` |
| `forward_artefact_chunks` | `False` | — |
| `enable_in_message_status` | `False` | — |

Turning `enable_artefacts=False` also withholds artefact doctrine and the tool
execution/termination protocol — the model gets no XML action grammar at all.

---

## 4. Media generation

| Flag | Default | Parent | Gate |
|---|---|---|---|
| `enable_image_generation` | `True` | `enable_artefacts` | TTI binding |
| `enable_image_editing` | `None` → follows image generation | `enable_artefacts` | TTI binding |
| `enable_generate_video` | `False` | — | TTV binding |
| `enable_edit_video` | `False` | — | TTV binding |
| `enable_generate_music` | `False` | — | TTM binding |
| `enable_edit_music` | `False` | — | TTM binding |
| `enable_synthesize_speech` | `False` | — | TTS binding |

Without the corresponding modality binding, the tag is never taught and the
capability is reported `False` (`tti_available`).

---

## 5. Memory

| Flag | Default | Parent |
|---|---|---|
| `enable_memory` | `False` | — |
| `enable_episodic_memory` | `False` | `enable_memory` |
| `enable_auto_dream` | `False` | `enable_memory` |
| `enable_deep_memory_pulling` | `False` | `enable_memory` |

All four default to `False` so a bare `chat()` never silently persists
conversation content. Enabling `enable_memory` without a `memory_manager` uses
the discussion's own manager if one exists.

---

## 6. Knowledge and search

| Flag | Default | Effect |
|---|---|---|
| `prehydrate_rag` | `True` | pull RAG context before generating |
| `web_search` / `internet_search` | `False` | run a web search pre-hydration |
| `compact_workspace_tree` | `False` | suppress inline tree; expose `tool_show_workspace_tree` |

---

## 7. Tools and security

| Flag | Default | Security weight |
|---|---|---|
| `enable_data_tools` | `True` | contextual scan |
| `enable_code_execution` | `False` | **arbitrary code execution** |
| `allow_dynamic_tools` | `False` | **code execution** (tools from artefacts) |
| `enable_vlm_query` | `False` | vision fallback only |
| `enable_computer_use` | `False` | **desktop control**, vision-gated |
| `enable_powerpoint` / `enable_word` / `enable_excel` | `False` | per-format toolset |
| `enable_pdf` | `False` | auto-admitted when a `.pdf` is present |
| `enable_powerbi` | `False` | auto-admitted on `.bim`/`.tmdl`/`.pbip` |
| `enable_outlook` | `False` | auto-admitted on `.eml`/`.ics`/`.vcf` |
| `enable_office_files` | `False` | **deprecated** umbrella for the four office flags |
| `enable_toolset_editing` | `False` | requires an LCP binding |
| `enable_skill_editing` | `False` | requires an LCP binding |
| `suppress_images` | `False` | negative polarity — withholds pixels |
| `enable_toolsmith` | `False` | `tool_run_test_agent`, `tool_commit_toolset` |
| `enable_skillmaker` | `False` | `tool_run_skill_test_agent`, `tool_commit_skill` |

Companion non-boolean parameters read from the same call:

```python
discussion.chat(
    "…",
    builtin_tools_activation_list=["tool_read_file"],
    toolset_editing_paths=["tools/"],
    skill_editing_paths=["skills/"],
    shell_autonomy_level="safe",     # "safe" | escalated levels
    python_autonomy_level="safe",
    confirm_handler=my_confirm,      # called before risky operations
)
```

`enable_computer_use` is **structurally** gated: if the active model has no
vision capability the mount is silently skipped, because the
screenshot→act→verify loop needs to see the screen.

---

## 8. Personas and diagnostics

| Flag | Default | Effect |
|---|---|---|
| `orchestrator_mode` | `False` | delegation-oriented orchestration |
| `orchestrator_persona` | `False` | delegation-only persona: no tool grammar, writes refused |
| `debug` | `False` | mounts the debug toolset |
| `debug_export` | `False` | dumps the full prompt per round to `_debug_dumps/` |

`verbose` (core loop) is separate from `debug`: `debug` changes the toolset,
`verbose` only changes logging.

---

## 9. Safe-by-default recipe

```python
from lollms_client import LollmsClient, LollmsDiscussion

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
)
discussion = LollmsDiscussion(client)

answer = discussion.chat(
    "Describe the risks of shell access for an LLM agent.",
    enable_artefacts=False,
    enable_memory=False,
    enable_code_execution=False,
    prehydrate_rag=False,
)["ai_message"].content
print(answer)
```

## Deep References
Load these from the repository when you need exhaustive detail:
- `docs/CHAT_BOOLEAN_FLAGS.md` — the master table: every flag, default, gate and interaction
- `docs/flags/README.md` — the per-flag routing index
- `docs/flags/<flag_name>.md` — a dedicated deep page per flag
- `docs/DISCUSSION_RESTRICTION_DEFAULTS.md` — restriction defaults applied per discussion
