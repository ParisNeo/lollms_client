---
name: Lollms Personalities and Handbags
description: Build a persona with LollmsPersonality and a handbag folder — SOUL.md, tools, skills, RAG sources, memory, and how to chat through it.
author: ParisNeo
version: 1.0.0
category: lollms_client/orchestration
tags: [lollms_client, personality, handbag, agent, SOUL, persona, rag]
visibility: loadable
modifiable: true
---

# Lollms Personalities and Handbags

**When to use this skill**
- You need a persistent persona with its own prompt, tools and knowledge.
- You want a portable, folder-based agent definition.
- Several discussions must share one identity and memory.

Verified against `lollms_personality/lollms_personality.py`,
`lollms_personality/handbag.py` and `docs/PERSONALITIES_AND_HANDBAGS.md`.

---

## 1. The two halves

| Concept | Class | Responsibility |
|---|---|---|
| Memory-config / behavior | `LollmsPersonality` | system prompt, tools, RAG data sources, skills, memory, chat loop |
| Folder on disk | `Handbag` | the portable definition: `SOUL.md`, manifest, tools, docs, skills |

A handbag is just a directory. A personality is the runtime object built from it.

```python
from lollms_client import LollmsClient
from lollms_client.lollms_personality.lollms_personality import LollmsPersonality

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
)

personality = LollmsPersonality.from_handbag(client, "my_handbag")
reply = personality.chat("Who are you and what can you do?")
print(reply)
```

---

## 2. Handbag layout

```text
my_handbag/
├── handbag.yaml          # manifest: name, tools, rag, skills, mcp servers
├── SOUL.md               # the persona's system prompt / identity
├── tools/                # optional: LCP-style toolsets
├── docs/                 # optional: documents ingested into RAG
└── skills/               # optional: SKILL.md folders
```

`Handbag` responsibilities (real methods):

| Method | Purpose |
|---|---|
| `_resolve_manifest_path()` / `_load_manifest()` | read `handbag.yaml` |
| `skills_dir()` / `builtin_skills()` / `register_skills_dir(d)` | skill discovery |
| `_load_tools()` | toolset discovery |
| `_load_rag_files()` / `_load_extra_knowledge_bases()` | document ingestion |
| `normalize_extra_knowledge_bases()` | validate/canonicalise KB entries |
| `has_documents()` / `add_document(path)` | document bookkeeping |
| `enabled_mcp_servers()` / `register_mcp_server(...)` / `mcp_manifest_summary()` | MCP integration |
| `create_memory_manager()` | the persona's own memory |
| `create_structure()` | scaffold a new handbag |
| `global_memory_db_path()` | location of the shared memory DB |

Scaffold one instead of hand-writing it:

```python
from lollms_client import Handbag

Handbag.create_structure("my_handbag")
```

---

## 3. SOUL.md

`SOUL.md` is the persona's identity document. `PersonalityBundle.parse_soul_md`
parses it, so it is the authoritative source for the system prompt. Keep it
factual and short: role, tone, constraints, and what the agent must never do.

A handbag with no `SOUL.md` still loads, but the persona has no identity.

---

## 4. Data sources and RAG

```python
personality.add_data_source(path_or_url, name="handbook")
personality.list_data_sources()
personality.get_data_source("handbook")
personality.has_data                    # True when sources exist
personality.has_rag_databases
personality.ensure_data_vectorized()    # build/refresh the index
```

Query it directly, or let the chat loop pre-hydrate automatically:

```python
result = personality.query_data("What is the refund policy?")
print(result["success"], result.get("sources"))
```

`personality.build_rag_tools()` produces the unified RAG tool family
(`tool_query_rag`, `tool_read_rag_document`, `tool_list_rag_documents`,
`tool_expand_rag_context`) so the model can search deliberately instead of
relying on pre-hydration.

---

## 5. Tools and skills

```python
personality.attach_tool_binding(lcp_binding)
personality.tools                       # the active tool binding
personality.tool_specs                  # chat-ready specs
personality.list_tools()                # flat names
personality.list_tools_structured()     # grouped metadata
personality.refresh_tools_and_skills()

personality.builtin_skills
personality.extra_skills
personality.list_skills()
personality.list_skills_structured()
personality.get_skills_by_source()
```

`SkillsManager` is what injects ACTIVE/AVAILABLE skills into the prompt — see
the `lollms_skills` skill.

---

## 6. Chatting

```python
personality.chat("Draft a release note for v2.")                    # → str
personality.generate("Summarise this")                              # → str
personality.generate_structured(schema)                             # → structured
personality.generate_with_tools("Find the latest invoice", tools)   # → dict
personality.generate_with_tools_sync(...)                           # sync variant
personality.cancel_generation()
personality.clear_conversation()
personality.save_history_to_disk(); personality.load_history_from_disk()
```

Or hand the persona to a discussion turn — that is how tools, skills, memory and
RAG all get wired at once:

```python
from lollms_client import LollmsDiscussion

discussion = LollmsDiscussion(client)
result = discussion.chat("Plan the migration.", personality=personality)
print(result["ai_message"].content)
```

`LollmsPersonality.chat()` also accepts `session_profile`-style per-turn
controls through the same flag surface as `LollmsDiscussion.chat()`.

---

## 7. Serialisation

```python
data = personality.to_dict()
clone = LollmsPersonality.from_dict(client, data)

bundle = PersonalityBundle.export_bundle(personality, "bundle.zip")
PersonalityBundle.import_bundle(client, "bundle.zip")
```

`personality` is truthy only when it is real; `NullPersonality` exists as the
safe no-op fallback so callers never need `None` checks.

---

## 8. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Persona has no identity | no `SOUL.md` in the handbag | add one; it is the system prompt source |
| Tools never fire | no tool binding attached | `attach_tool_binding(lcp)` or configure `tools_binding_name="lcp"` on the client |
| RAG answers are empty | documents not vectorised | `ensure_data_vectorized()` before querying |
| Memory not independent from the discussion | discussion passed no persona memory | `create_memory_manager()` on the handbag, or set `personality.memory_manager` |
| Skills never appear in the prompt | skills folder not registered | `handbag.register_skills_dir(path)` |
| `from_handbag` returns a stub | directory has no manifest | add `handbag.yaml` |

## Deep References
Load these from the repository when you need exhaustive detail:
- `docs/PERSONALITIES_AND_HANDBAGS.md` — full handbag/persona specification
- `src/lollms_client/lollms_personality/README.md` — personality, skills, tools internals
