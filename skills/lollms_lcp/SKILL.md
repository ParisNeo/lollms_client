---
name: Lollms LCP Tool Bindings
description: Use the LCP tool protocol — create the binding, mount toolsets, gate by session flags, execute on demand, and inspect what the model gets.
author: ParisNeo
version: 1.0.0
category: lollms_client/tools
tags: [lollms_client, lcp, toolsets, tool-binding, session-flags, mounting]
visibility: loadable
modifiable: true
---

# Lollms LCP Tool Bindings

**When to use this skill**
- You need real tools (files, shell, SQL, office, web, media) available to a model.
- You must control *which* toolset is mounted and *when*.
- A tool exists on disk but never reaches the model.

Verified against `src/lollms_client/tools_bindings/lcp/` and `docs/lcp/`.

---

## 1. What LCP is

LCP (Lollms Client Protocol) is a **local tool protocol**: a folder of toolsets,
each a directory containing `TOOLS.py` (and optionally `description.yaml`).
A toolset exposes plain Python functions named `tool_*`.

```text
tools_bindings/lcp/default_tools/
├── execute_python/        description.yaml  TOOLS.py  sandbox_kernel.py
├── workspace_tools/       description.yaml  TOOLS.py
├── excel_tools/           description.yaml  TOOLS.py
├── git_manager/           TOOLS.py
├── websearch/             description.yaml  TOOLS.py
└── … (~40 shipped toolsets)
```

---

## 2. Attaching the binding

```python
from lollms_client import LollmsClient

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
    tools_binding_name="lcp",
)
```

Directly, when you need control over the folder:

```python
from lollms_client.tools_bindings.lcp import LCPBinding

binding = LCPBinding()                 # packaged default_tools
binding = LCPBinding(tools_folder_path="my_tools")
client.attach_tool_binding(binding)    # or pass tools_binding_name on the client
```

`tools_binding_name` is the **only** modality that is not part of the two-tier
profile system yet; `tools_binding_profiles` exists but the direct name/config is
the supported path.

---

## 3. Mounting and admission

Two separate steps, and this is the #1 source of confusion:

1. **Mount** — make the toolset discoverable.
2. **Admit** — put it into the per-turn tool registry the model may call.

```python
binding.mount_tool_library("workspace_tools")
binding.mount_tool_library_if_absent("git_manager")

specs = binding.to_chat_tool_specs(
    discussion_instance=discussion,
    lollms_client_instance=client,
)
print(sorted(specs))                    # exactly what the model will see

tools = binding.discover_tools()
print(len(tools))
```

`chat()` performs admission itself from flags — you rarely call
`to_chat_tool_specs` by hand unless you are building a custom host.

### Session flags are a fail-closed gate

Office and media tool families refuse to mount unless their flag is live on the
binding for this turn:

```python
binding.set_session_flags({
    "enable_powerpoint": True,
    "enable_word": True,
    "enable_excel": True,
    "enable_pdf": True,
    "enable_powerbi": True,
    "enable_outlook": True,
    "enable_image_editing": True,
})
```

If the flags are missing you get `0 tool specs` and the doctrine is withheld by
design (the loop logs `Office library '…' produced 0 tool specs despite its
flag — session-flag propagation failed`). `chat()` delivers these flags itself
when you pass the matching `enable_*` arguments; set them manually only when you
mount outside `chat()`.

---

## 4. Executing a tool

```python
result = binding.execute_tool(
    "tool_read_file",
    {"path": "README.md"},
    lollms_client_instance=client,
    discussion_instance=discussion,
)
print(result)
```

The executor inspects `execute_tool`'s signature and injects
`lollms_client_instance`, `discussion_instance` and `tool_context` only when they
are declared (or via `**kwargs`).

During a turn the loop additionally: changes the working directory to the
discussion's `workspace_data_path`, snapshots the workspace before/after for
file-writing tools, and registers any created files as artefacts.

---

## 5. Enabling tools per turn

```python
discussion.chat(
    "Rebuild the workbook and commit it.",
    tools=["tool_read_file", "tool_write_file"],   # or a dict of specs
    enable_excel=True,
    enable_data_tools=True,
    builtin_tools_activation_list=["tool_show_workspace_tree"],
)
```

Relevant `chat()` switches: `enable_data_tools` (default `True`),
`enable_code_execution` (default `False`), `enable_computer_use` (vision-gated),
the six office/media flags, `allow_dynamic_tools`, `tolerance_level`
(`"strict"` / `"lenient"`).

---

## 6. Shipped toolset families

| Family | Toolsets |
|---|---|
| Workspace / files | `workspace_tools`, `file_organizer`, `as_is_document_tools`, `document_editor`, `inspect_text`, `markdown_tools` |
| Code execution | `execute_python`, `execute_multi_file_service`, `execute_python_data_query` |
| Data | `execute_sql_query`, `execute_sparql_query`, `semantic_data_engineer`, `excel_tools`, `powerbi_tools` |
| Office | `word_tools`, `powerpoint_tools`, `outlook_tools` |
| Web / knowledge | `websearch`, `vlm_query` |
| Media | `image_editing_tools`, `video_editing_tools`, `tts_tools`, `stt_tools`, `ttm_tools`, `ttv_tools`, `song_tools` |
| Dev / VCS | `git_manager`, `toolset_editor`, `toolset_staging`, `skill_editor`, `skill_maker`, `tool_maker` |
| System | `system_shell`, `computer_use`, `debug_toolset`, `models_tools`, `connection_tools` |

Toolset names are folder names under `default_tools/`.

---

## 7. Debugging "the tool never appears"

Run this exact sequence — it isolates each stage:

```python
from lollms_client.tools_bindings.lcp import LCPBinding

binding = LCPBinding()
print("discovered:", len(binding.discover_tools()))       # 1. on disk?
binding.mount_tool_library_if_absent("workspace_tools")
specs = binding.to_chat_tool_specs()                       # 2. admitted?
print("specs:", sorted(specs))
```


| Stage | If empty | Cause |
|---|---|---|
| `discover_tools()` | the toolset is not under the binding's folder | wrong `tools_folder_path` |
| `to_chat_tool_specs()` | the toolset is not mounted | `mount_tool_library` |
| specs empty for an office family | session flags missing | `set_session_flags` |
| specs present but the model never calls | no `<tool>` tag emitted | see `lollms_tool_calling` |

---

## 8. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `no tools binding is configured on the client` | client built without `tools_binding_name` | add `tools_binding_name="lcp"` |
| Tools counted but never called | doctrine absent | ensure `enable_artefacts` is not `False` (it gates the action protocol) |
| Office tools refuse to mount | fail-closed session flag gate | pass the `enable_*` flag through `chat()` |
| `Tool '<x>' has no callable` | a spec with no implementation | fix/replace the toolset |
| Tool writes land outside the workspace | tool ignores the CWD contract | resolve paths from `tool_context` / relative CWD |
| Second identical call blocked | anti-loop guard | change parameters (see `lollms_tool_calling`) |
| `compact_workspace_tree=True` but no tree tool | `workspace_tools` unavailable | check the LCP binding is present; the loop logs an explicit error |

## Deep References
Load these from the repository when you need exhaustive detail:
- `docs/lcp/00_OVERVIEW.md` … `docs/lcp/10_TOOLSET_AUTHORING_GUIDE.md` — the full protocol
- `docs/lcp/04_LIBRARY_CATALOG.md` — every shipped toolset documented
- `docs/lcp/03_SESSION_FLAGS_GATING.md` — the fail-closed flag gate
- `src/lollms_client/tools_bindings/lcp/README.md` — binding README with examples
