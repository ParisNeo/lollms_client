
# 04 — `chat()` boolean flags: defaults, categories, gotchas

The flag surface is split into **three layers**: client-level defaults, per-call
kwargs, and discussion-scoped restriction defaults. Every flag below is
documented individually in `docs/flags/<name>.md`.

## The rule that trips people up

**Most features are opt-in and default to `False`.** In particular:
`enable_code_execution`, `allow_dynamic_tools`, `enable_memory`,
`enable_episodic_memory`, `enable_deep_memory_pulling`, `enable_auto_dream`,
`enable_computer_use`, `enable_powerpoint`, `enable_excel`, `enable_word`,
`enable_powerbi`, `enable_outlook`, `enable_pdf`, `enable_skills`,
`enable_toolset_editing`, `enable_skill_editing`, `enable_forms`,
`enable_notes`, `enable_books`, `web_search`.

## Category tables

### Core loop
| Flag | Default | Effect |
|---|---|---|
| `stream` | `False` | stream the response through the callback |
| `enforce_end_tag` | `False` | require `<done/>` to end an agentic turn |
| `debug` | `False` | verbose lifecycle logging |
| `debug_export` | `False` | dump prompt/response round files to `_debug_dumps/` |

### Artefacts (workspace files)
| Flag | Default | Effect |
|---|---|---|
| `enable_artefacts` | `True` | accept artefact tags and write workspace files |
| `auto_activate_artefacts` | `True` | files written this session are immediately readable next round |
| `forward_artefact_chunks` | `False` | emit incremental artefact chunks to the UI |

### Memory
| Flag | Default | Effect |
|---|---|---|
| `enable_memory` | `False` | master switch for persistent memory |
| `enable_episodic_memory` | `False` | persist turns as episodes (needs `enable_memory`) |
| `enable_deep_memory_pulling` | `False` | retrieve deep memories before the turn |
| `enable_auto_dream` | `False` | run the dream/consolidation cycle after the turn |

### Knowledge & search
| Flag | Default | Effect |
|---|---|---|
| `web_search` / `internet_search` | `False` | allow the model to search the web |
| `prehydrate_rag` | `False` | pre-load relevant RAG chunks before generation |
| `list_available_models` | `False` | let the model enumerate installed models |
| `suppress_images` | `False` | drop images from the prompt |
| `tool_result_images` | `False` | inject images returned by tools |

### Tools & security
| Flag | Default | Effect |
|---|---|---|
| `allow_dynamic_tools` | `False` | allow the model to define new tools at runtime via artefact `type="tool"` |
| `enable_code_execution` | `False` | mount the code-execution tools |
| `enable_computer_use` | `False` | mount the vision-gated computer-use tool |
| `enable_toolset_editing` | `False` | let the agent stage edits to a toolset (`+ toolset_editing_paths`) |
| `enable_skill_editing` | `False` | let the agent edit SKILL.md files (`+ skill_editing_paths`) |
| `authorized_folders` | `None` | sandbox allowlist of folders (see `13-sandbox-secrets-ops.md`) |

### Media & office
| Flag | Default | Effect |
|---|---|---|
| `enable_image_generation` | `True` | allow image generation when a TTI binding is configured |
| `enable_image_editing` | `True` | allow image editing |
| `enable_media_generation` | `True` | umbrella for `enable_generate_video`, `enable_edit_video`, `enable_generate_music`, `enable_edit_music`, `enable_synthesize_speech` |
| `enable_pdf` | `False` | mount PDF tools |
| `enable_word` | `False` | mount word/document tools |
| `enable_excel` | `False` | mount excel tools (formulas only) |
| `enable_powerpoint` | `False` | mount powerpoint tools |
| `enable_powerbi` | `False` | mount powerbi tools (DAX measures only) |
| `enable_outlook` | `False` | mount outlook tools (real `.eml`/`.ics`, not previews) |
| `enable_office_files` | `False` | DEPRECATED — use the per-software flags |
| `enable_vlm_query` | `False` | allow querying a vision-language model |
| `enable_data_tools` | `False` | mount data-query tools |
| `enable_forms` | `False` | allow the model to emit interactive forms |
| `enable_notes` | `False` | allow the notes subsystem |
| `enable_books` | `False` | allow the books subsystem |
| `enable_inline_widgets` | `False` | allow inline UI widgets |
| `enable_in_message_status` | `False` | emit status lines inside the message |

### Personas, skills, orchestration
| Flag | Default | Effect |
|---|---|---|
| `enable_skills` | `False` | mount the skills system and its tools |
| `orchestrator_mode` | `False` | enable orchestrator-style planning |
| `orchestrator_persona` | `None` | persona used for the orchestrator |

## Documents for removed/renamed flags

- `auto_approve_python` — **removed**. Split into two axes; see
  `docs/flags/auto_approve_python.md` for migration.
- `clean_reasoning_at_save` — **removed/renamed**; see its doc.

## Cross-flag interactions and gotchas

- `enable_episodic_memory` and `enable_deep_memory_pulling` do nothing unless
  `enable_memory=True`.
- `enable_computer_use` is gated on a vision-capable binding; without one the
  tool is not advertised.
- `enable_toolset_editing` + `toolset_editing_paths` — the target toolset must
  live in a folder layout, and there is a one-owner rule (sub-agents must not
  stage the same toolset).
- `enable_skill_editing` requires `skill_editing_paths` for external skills.
- `allow_dynamic_tools` registers a tool from an artefact of `type="tool"`; the
  prompt refreshes, no reload needed.
- `web_search` yields `sources` entries in the `chat()` result.

## Quick recipes

```python
# Memory-enabled research session
res = discussion.chat("Summarise the state of the art.", enable_memory=True,
                      enable_episodic_memory=True, web_search=True)

# Agent that may write and run code, inside an allowlisted folder
res = discussion.chat("Write and run a script that counts words.",
                      enable_code_execution=True,
                      authorized_folders=["/path/to/project"])

# Office task
res = discussion.chat("Build a Q3 deck.", enable_powerpoint=True)
# -> result["artefacts"] holds "presentation.pptx"
```

## Deep References

- `docs/CHAT_BOOLEAN_FLAGS.md` — full reference with code for every flag
- `docs/flags/README.md` — conventions and categories
- `docs/flags/<flag_name>.md` — one document per flag (49 files)
