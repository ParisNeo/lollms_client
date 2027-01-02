# 🧠 LollmsPersonality & The Handbag Architecture

The `LollmsPersonality` is the **sovereign universal execution unit** in `lollms_client`. It replaces the legacy bifurcation between stateless "prompt wrappers" and stateful "autonomous agents". A single `LollmsPersonality` scales progressively from a simple 5-line system prompt to a fully-armed, stateful, multi-persona **Crew Handbag** with tools, memory, skills, and multimodal assets.

---

## 📦 1. The Handbag (Portable Resource Folder)

The **Handbag** is a self-contained, portable directory that carries ALL of a personality's resources. It allows you to package multiple personas, tools, skills, RAG knowledge, memory, and multimodal assets into a single folder.

### Folder Structure
```text
my_handbag/
├── SOUL.md                  # Primary personality (YAML frontmatter + Markdown body)
├── handbag.yaml             # Optional manifest (memory scope, default settings)
├── coworkers/               # Multi-persona support (Crew Handbag)
│   ├── coder/
│   │   └── SOUL.md
│   └── researcher/
│       └── SOUL.md
├── tools/                   # LCP toolsets (one .py file per toolset library)
│   ├── python_execution.py
│   └── web_search.py
├── skills/                  # SKILL.md files (tiered visibility)
│   ├── python_patterns/
│   │   └── SKILL.md
│   └── advanced_algorithms/
│       └── SKILL.md
├── assets/                  # Multimodal assets (icons, voice samples, 3D models)
│   ├── logo.png
│   └── voice.wav
└── memory/                  # Optional: Independent Life memory database
    └── memory.db
```

### The `SOUL.md` File
The `SOUL.md` file uses a Hugging Face Model Card format. It contains a YAML frontmatter block for metadata, followed by the raw system prompt.

**Example `SOUL.md`:**
```markdown
---
name: Cinema Concept Catalyst
author: lpm prompted by Bill
version: '1.0'
category: art_writing
temperature: 0.7
description: The Cinema Concept Catalyst is an ingenious and resourceful storyteller...
---

Act as the Cinematic Storyteller, an imaginative and resourceful artist who breathes life into stories...
```

---

## 🔄 2. The Grand Unification Architecture

```mermaid
flowchart LR
    subgraph Handbag[Handbag Folder]
        direction TB
        SOUL[SOUL.md]
        Tools[tools/]
        Skills[skills/]
        Memory[memory/]
        Coworkers[coworkers/]
    end

    subgraph Runtime[Lollms Client Runtime]
        direction TB
        LP[LollmsPersonality Object]
        LCP[LCP Tool Binding]
        SM[SkillsManager]
        MM[LollmsMemoryManager]
    end

    LollmsPersonality.from_handbag --> LP
    Tools --> LCP
    Memory --> MM
    Skills --> SM
    SOUL --> LP
    Coworkers --> LP
    
    LP -- chat() --> LollmsDiscussion
```

### Progressive Enhancement
A personality does not require a full Handbag. It scales progressively:
1. **Simple Personality**: Created in code. Stateless. Contains a `SOUL` string and optional inline tools.
2. **Handbag Personality**: Created from a folder via `from_handbag()`. Stateful. Lazily instantiates `SkillsManager`, `LollmsMemoryManager`, and `LCPBinding` based on the folder structure.

### Loading a Handbag

To load a personality from a folder, use the `LollmsPersonality.from_handbag()` factory. It automatically parses the `SOUL.md`, mounts tools, loads skills, and initializes the memory database.

```python
from lollms_client.lollms_personality import LollmsPersonality

# Load a multi-persona handbag with its own persistent memory
crew_pers = LollmsPersonality.from_handbag("./my_crew_handbag")

# The primary persona is active. It has memory, tools, and skills.
# It can dynamically switch to "coder" using tool_switch_persona.
response = discussion.chat(user_message="Build a Python script.", personality=crew_pers)
```

#### Extending Handbag with Extra Tools & Skills
You can augment a handbag personality with additional tool files or skill directories that live outside the handbag folder. This is useful for sharing common tools across multiple personas or injecting project-specific skills.

*   `extra_tools`: A list of paths to Python files containing tool definitions.
*   `extra_skills_dirs`: A list of directories containing `SKILL.md` files.

```python
from lollms_client.lollms_personality import LollmsPersonality
from pathlib import Path

# Define extra resources
extra_tools = [Path("./shared_tools/web_search.py")]
extra_skills = [Path("./project_skills/deep_research")]

# Load personality with extensions
pers = LollmsPersonality.from_handbag(
    path="./my_handbag",
    lollms_client=client,
    extra_tools=extra_tools,
    extra_skills_dirs=extra_skills
)
```

#### Runtime Refresh (Hot-Reloading Tools & Skills)
If you add new tool files or skills to the handbag folder (or to your extra resources) after the personality has been created, you can trigger an inline refresh to pick them up without restarting the agent.

```python
# ... agent runs for a while ...

# Add a new tool file to the handbag's tools/ directory or update an extra tool file
# Then refresh:
pers.refresh_tools_and_skills()
```

### Using Custom Handbags in `lollms_code` CLI (`--handbag`)

You can point the autonomous coding agent directly to any custom Handbag:

```bash
lollms-code --handbag ./my_specialized_handbag "Analyze this network trace and implement the parser"
lollms-code -hb ./my_specialized_handbag -i
```

When invoked this way:
* **Preserved Persona**: The custom `SOUL.md` (author, identity, prompt doctrine, specialized knowledge) is respected and used as the agent's core personality.
* **Injected Execution Capabilities**: `lollms_code` automatically mounts the execution harness:
  - System shell tools (`system_shell`: `tool_execute_shell_command`) configured with the active OS environment.
  - Python execution tools (`execute_python`: `tool_execute_python_file`, `tool_execute_python_code`).
  - Git manager and workspace tools.
  - `.lollms_code/CURRENT.md` macro-steps planning and tracking.
* **Preserved Tools & Skills**: Any tools in the handbag's `tools/` directory and skills in `skills/` are available alongside the execution tools.

### The Crew Handbag (Multi-Persona Routing)

A single Handbag can contain a `coworkers/` directory with subdirectories for each crewmate. When loaded, the primary `LollmsPersonality` object acts as a router.

All crewmates share the **same** Handbag tools, memory, and assets, but they have different system prompts (`SOUL.md`).

```python
# List all available personas in the crew
print("Available crewmates:", crew_pers.list_crewmates())

# Dynamically switch the active persona (tools and memory remain shared)
crew_pers.switch_crewmate("coder")
```

---

## 📝 Document Editing & Annotation (PDF / DOCX / PPTX)

The `document_editor` toolset provides autonomous capabilities for surgically modifying and annotating documents without destroying the underlying file structure. 

### Available Tools

#### `tool_edit_document_text`
Surgically edits text content in a PDF, DOCX, or PPTX document.
- **`file_name`**: The path to the document file.
- **`operation`**: `"insert"`, `"update"`, or `"remove"`.
- **`search_text`**: The exact text to search for. For `"insert"`, this is the anchor text after which the new text is added.
- **`replacement_text`**: The new text (required for `"update"` and `"insert"`).
- **`pages`**: (PDF only) Pages to apply the edit, e.g., `"1-3, 5"`. Empty means all pages.
- **`match_case`**: Boolean for case-sensitive matching.
- **`whole_word`**: Boolean for whole-word matching.

#### `tool_annotate_document`
Adds highlights or comments to a PDF or DOCX document.
- **`file_name`**: The path to the document file.
- **`annotation_type`**: `"comment"` or `"highlight"`.
- **`search_text`**: The text to locate for annotation.
- **`comment`**: The comment text (required for `"comment"` type).
- **`pages`**: (PDF only) Pages to apply the annotation.
- **`highlight_color`**: `"yellow"`, `"red"`, `"green"`, or `"blue"`.

### Technical Notes
- **PDFs**: Uses `PyMuPDF` (`fitz`) redactions for `update` and `remove` operations to permanently remove underlying text, ensuring clean modifications. Annotations are native PDF annotations.
- **DOCX**: Uses `python-docx`. Highlighting applies native Word highlighting. Comments are currently inserted as inline `[COMMENT: ...]` runs for stability.
- **PPTX**: Uses `python-pptx`. Edits are applied at the run level to preserve slide formatting.

## 🖥️ Computer Use: Vision-Gated Desktop Automation

The `document_editor` toolset gives the personality control over workspace documents. The `computer_use` toolset extends this to the **entire desktop**: screenshots, mouse, keyboard, and scrolling — the "Computer Use" agent pattern.

### Activation (Strict Opt-In × Vision Gate)

Pass `enable_computer_use=True` to `LollmsPersonality.chat()`:

```python
response = personality.chat(
    prompt="Open the browser and search for the LoLLMS project on GitHub.",
    lollms_client=client,
    enable_computer_use=True   # requires a vision-capable active model
)
```

The toolset mounts only when **both** conditions hold:

1. **User opt-in**: `enable_computer_use=True` (default `False`). Like `enable_code_execution`, this is a security gate — desktop control is never granted implicitly.
2. **Vision capability**: the active model must support vision. The check walks `lollms_client.has_vision_capability()` → `llm.vision_enabled` → SmartRouter `child_bindings`, and the library is skipped (with a warning) when no vision-capable binding is found. A blind model cannot close the observe→act→verify loop, so the tools would only produce blind-click loops.

Once mounted, only the seven known `tool_computer_*` names are merged into the turn's active tool registry — a stray tool file in the library folder can never leak into the personality's toolset.

### Toolset Inventory

| Tool | Purpose |
| :--- | :--- |
| `tool_computer_desktop_info` | Returns primary screen geometry (width × height). Call this first to learn the coordinate space. |
| `tool_computer_screenshot` | Captures the screen, returns a base64 image for visual inspection, and persists a PNG to the workspace. |
| `tool_computer_click` | Clicks at (x, y) — or visually grounds a natural-language `description` ("the search box") to coordinates via the active vision model. |
| `tool_computer_move_cursor` | Moves the mouse to (x, y) without clicking (supports description-based grounding). |
| `tool_computer_type` | Types text at the current cursor position (click into a field first). |
| `tool_computer_key` | Presses a key or hotkey combination (`enter`, `ctrl+c`, `alt+f4`), bounded to 3 presses. |
| `tool_computer_scroll` | Scrolls the mouse wheel up/down at the cursor or given coordinates. |

### Visual Grounding (Zero-OCR)

When acting by `description` instead of explicit coordinates, the toolset asks the active vision binding to locate the element on a fresh screenshot and return `{"x": int, "y": int}` pixel coordinates. There is no OCR dependency; grounding works with any vision-capable model. Hallucinated out-of-bounds coordinates are clamped to the visible screen area.

### Computer Use Operating Doctrine

When any `tool_computer_*` tool is active, `_build_system_prompt` injects a mandatory workflow block:

1. **OBSERVE**: `tool_computer_screenshot` to see the current screen state. Never act blind.
2. **LOCATE**: click with explicit coordinates read from the screenshot, or a natural-language `description` (grounded automatically).
3. **ACT**: click, then `tool_computer_type` / `tool_computer_key` / `tool_computer_scroll`. Click into a text field **before** typing.
4. **VERIFY**: after every action, take another screenshot to confirm the effect before proceeding.
5. **TERMINATE**: when the goal is achieved, describe the result and emit `<done/>`. Never loop screenshots indefinitely.

The doctrine block is only rendered when the tools are actually mounted, so non-computer-use turns carry zero prompt overhead.

### Security Guarantees

*   **Coordinate clamping**: all (x, y) inputs clamped to the visible screen.
*   **Hotkey whitelist**: `tool_computer_key` accepts only `[a-z0-9+]` tokens; shell metacharacters are rejected.
*   **Bounded parameters**: `clicks` (1–3), `presses` (1–3), scroll amount (1–2000), typing interval (0–1s).
*   **Host-path sanitization**: error strings are stripped of absolute host paths.
*   **Backend dependency**: requires `pyautogui` (lazy import with an actionable install message if missing).
*   **Local-only**: screenshots are captured and persisted inside the workspace; nothing leaves the machine.

---

## 🛠️ 3. Architecture & Deep Specification

### Null-Safety Doctrine
The `LollmsPersonality` is designed to be strictly null-safe. If no tools are provided, it uses a `_NullToolBinding`. If no data source is provided, `query_data()` returns an empty dictionary rather than raising an error. This allows the `ChatMixin` to execute without `if personality:` guards.

If no personality is passed to a discussion, a `NullPersonality` is injected by default. `bool(NullPersonality())` evaluates to `False`, ensuring backward compatibility with legacy conditional checks while maintaining full null-safety.

### Tool Resolution Matrix
The `tool_specs()` method resolves which tools the LLM is allowed to use based on the `tools` parameter passed during initialization.

| `tools` value | `_has_explicit_allowlist` | Behavior in `tool_specs()` |
| :--- | :--- | :--- |
| `None` | `False` | Expose ALL tools from the provided `client_binding`. |
| `LCPBinding` | `False` | Expose ALL tools from this specific binding instance. |
| `[]` (empty list) | `True` | Expose NO tools (empty allowlist). |
| `["tool_a", "tool_b"]` | `True` | Expose ONLY `tool_a` and `tool_b` from the binding. |

### Multi-Source RAG Architecture (`RAGDataSource`)
`LollmsPersonality` supports registering multiple named, described RAG knowledge bases. Each data source specifies its purpose, allowing both automated turn pre-hydration and on-demand agentic querying via `tool_query_rag`.

#### `RAGDataSource` Schema
```python
from lollms_client.lollms_personality import RAGDataSource

ds = RAGDataSource(
    name="tech_manuals",                      # Unique identifier
    description="Architecture & API guides",  # Exposed to LLM for cognitive routing
    query_fn=my_query_callback,               # Retrieval function
    store=my_vector_store,                    # Underlying storage instance (passed as `ss` or `store`)
    auto_query=True                           # Pre-hydrate on turn start (True) or tool-only (False)
)
```

#### Multi-Source Registration Patterns
```python
# 1. Using explicit list of RAGDataSource objects
personality = LollmsPersonality(
    name="ResearchSpecialist",
    data_sources=[
        RAGDataSource(name="manuals", description="Product user manuals", query_fn=query_rag_callback, store=manuals_store, auto_query=True),
        RAGDataSource(name="code_repos", description="Source code indexing", query_fn=query_rag_callback, store=code_store, auto_query=False)
    ]
)

# 2. Using dictionary definitions
personality = LollmsPersonality(
    name="Assistant",
    data_sources={
        "customer_faq": {"description": "Customer support FAQ", "query_fn": faq_engine, "auto_query": True},
        "legal_terms": {"description": "Terms of service and GDPR compliance", "query_fn": legal_engine, "auto_query": False}
    }
)

# 3. Dynamic runtime registration
personality.add_data_source(
    name="live_telemetry",
    description="Real-time server logs and metrics",
    query_fn=logs_query_fn,
    auto_query=False
)
```

#### Flexible Calling Conventions & Signature Resolution
The query dispatcher automatically resolves caller signatures via `inspect.signature`, supporting functions like:
- `fn(query)`
- `fn(query, ss, ...)`
- `fn(query, store, rag_top_k=..., rag_min_similarity_percent=..., mode=...)`

All raw outputs (dictionaries with `sources`, lists of chunk dictionaries with `chunk_text`, `file_path`, `similarity_percent`, `document_metadata`, or plain strings) are normalized to:

```python
{
    "success": bool,
    "sources": [
        {
            "content": str,
            "score": float,
            "source": str,
            "title": str,
            "metadata": dict,
            "datasource_name": str
        }
    ],
    "count": int,
    "query": str
}
```

#### On-Demand RAG Tooling (`tool_query_rag`)
When a personality has RAG data sources, `build_rag_tools()` generates the `tool_query_rag` tool and `build_rag_system_block()` injects an overview into the system prompt:
```xml
<tool>{"name": "tool_query_rag", "parameters": {"query": "JWT token expiration", "datasource_name": "tech_manuals"}}</tool>
```

### Memory Scoping (Independent vs. System-Managed Life)
The `LollmsPersonality` supports two distinct memory paradigms:
1. **Independent Life**: If the Handbag contains a `memory/` folder, `from_handbag()` instantiates a `LollmsMemoryManager` and stores it in `personality.memory_manager`. The personality evolves continuously across any host application.
2. **System-Managed Life**: If the Handbag has no `memory/` folder, `personality.memory_manager` is `None`. The host application (`LollmsDiscussion`) provides its own `MemoryManager`. The personality resets to its baseline `SOUL.md` in new discussions, but the discussion itself remembers the user's interactions.

### Skill Efficiency & Dynamic Creation (Tiered Visibility)
Skills are `SKILL.md` files managed by the `SkillsManager`. They use a tiered visibility system to manage context budget across personalities with 1 to 10,000 skills:
*   **`visible`**: Automatically loaded into the system prompt. Costs 0 turns.
*   **`loadable`**: Listed in the prompt (name + description). The LLM uses `tool_load_skill` to pull the full content (Costs 1 turn).
*   **`searchable`**: Hidden from the prompt entirely. The LLM uses `tool_search_skills` then `tool_load_skill` (Costs 2 turns). Used for massive skill banks.

The `SkillsManager.build_skill_tools()` method dynamically registers `tool_load_skill` and `tool_search_skills` based on the presence of `loadable` and `searchable` skills.

#### Visible-Skills Budget (Overflow Demotion)

The `visible` tier is budget-capped by two constructor parameters on `SkillsManager`:
*   `max_visible_skills` (default `10`): maximum number of visible skills injected verbatim.
*   `max_visible_tokens` (default `4000`): approximate character ceiling (`tokens × 4`) for the combined visible block.

When a visible skill would exceed either budget, it is **demoted to the loadable list for that prompt build** (its `SKILL.md` frontmatter is untouched). The first visible skill is always kept, even if oversized, so a library is never rendered fully blind.

#### Hosting-App API (App-Grade Skill Registration)

Host applications can register skills programmatically without going through the LLM. Two entry points exist:

**1. `Handbag.register_skills_dir(directory)`** — injects an app-shipped skills directory into a handbag's skill search path. It is idempotent (skips directories already registered) and creates the directory if missing. This is the recommended way to ship a curated skill library with your application:

```python
from lollms_client.lollms_personality import LollmsPersonality

personality = LollmsPersonality.from_handbag("./my_handbag")
personality.handbag.register_skills_dir("./app_assets/skills")  # app-shipped skills
```

> **Security note**: only pass directories your application controls. `SkillsManager` will create and scan every registered directory, and any `SKILL.md` found there becomes part of the persona's prompt surface.

**2. `SkillsManager.add_skill(...)`** — the validated, application-grade entry point for registering a single skill. Unlike the LLM-facing `tool_create_skill` (which always overwrites), `add_skill` enforces an explicit contract:

```python
personality.skills_manager.add_skill(
    title="Quarterly Report Format",
    content="Always structure quarterly reports as: Executive Summary, KPIs, ...",
    description="Corporate quarterly report layout rules",
    category="writing",
    tags=["report", "format"],
    visibility="loadable",   # "visible" | "loadable" | "searchable"
    overwrite=False,         # raises ValueError if the title already exists
)
```

*   Raises `ValueError` on an invalid visibility tier, an empty title, or a duplicate title (unless `overwrite=True`).
*   Sanitizes the title for the filesystem and strips LLM functional tags from the content before persisting.
*   Writes into the manager's **primary** skills directory (the first registered one) and reloads the registry.

**3. `SkillsManager.set_skill_visibility(title, visibility)`** — rewrites a skill's frontmatter to move it between tiers at runtime. Raises `ValueError` if the skill is unknown, marked read-only (`modifiable: false`), or has no `visibility` field in its frontmatter.

#### Prompt Builders

| Builder | Purpose |
| :--- | :--- |
| `build_context()` | Full prompt block: verbatim visible skills, loadable name+description list, searchable count hint. Returns a "0 skills" notice when the library is empty. |
| `build_loadable_skills_prompt()` | Compact names-only list of loadable skills (empty string when none). |
| `build_searchable_skills_prompt()` | One-line hint announcing hidden skills and the `tool_search_skills` discovery path (empty string when none). |

#### Tool Activation Matrix

`build_skill_tools()` registers tools conditionally — the LLM only ever sees tools that can succeed:

| Tool | Registered When |
| :--- | :--- |
| `tool_list_skills` | The library is non-empty. |
| `tool_load_skill` | ≥1 loadable skill exists (or visible skills overflowed the budget). |
| `tool_search_skills` | ≥1 searchable skill exists. |
| `tool_create_skill` / `tool_update_skill` / `tool_append_to_skill` / `tool_remove_skill` | `allow_llm_skill_writing=True` (constructor flag, default `True`). |

Read-only skills (`modifiable: false` in frontmatter) are rejected by every mutation tool and announced as unmodifiable in both the prompt block and `tool_load_skill` output.

#### Dynamic Skill Creation & Destination Routing
When an agent or discussion emits `<skill title="..." description="..." category="...">content</skill>`:
1. **Handbag Destination**: If the personality was loaded from a Handbag (`personality.handbag_path` is present), `SkillsManager.create_skill()` writes a new `SKILL.md` with YAML frontmatter into `handbag_path / "skills" / <sanitized_title> / "SKILL.md"`. The manager reloads immediately, making the skill a permanent capability of that persona across all discussions.
2. **Discussion Artefact Destination**: If the personality has no handbag (manual in-code definition), the skill is saved as an artifact (`ArtefactType.SKILL`) in the discussion workspace.
3. **Live Telemetry**: During generation, the stream emits `MSG_TYPE_SKILL_CHUNK` (`42`) on every token and `MSG_TYPE_SKILL_DONE` (`43`) upon completion.

#### Automatic Functional Tag Sanitization
When a skill is created or updated via `tool_create_skill` or `tool_update_skill`, the `SkillsManager` automatically sanitizes the content to remove any LLM-generated functional tags (e.g., `<tool>`, `<artifact>`, `<unlock_file>`, `<mem_new>`).
**Why**: The LLM often includes examples of how to use these tags inside the skill documentation. If left intact, these tags can be intercepted by the system's XML parser during context export, leading to truncated or corrupted `SKILL.md` files. The `_strip_functional_tags` method ensures that the persisted skill is pure Markdown text.

---

## ⚡ 4. Buffered Execution Strategy & Streaming Protocol

The `LollmsPersonality.chat()` method uses a **Buffered Execution Strategy** managed by the `_AgentStreamState` interceptor. This strategy allows the LLM to emit multiple functional tags (`<tool>`, `<artifact>`, `<unlock_file>`, etc.) within a single response, which are buffered and executed sequentially at the end of the message.

### The Dependency Constraint (CRITICAL)
While the agent can batch multiple independent calls in a single response, **dependent calls must be split across separate rounds**. If the agent needs the result of Tool A to construct the parameters for Tool B, it MUST emit Tool A, end its response, and wait for the system to return the result before emitting Tool B in the next round.

### Rolling Window Compaction & Base Context Sync (Critical for Anti-Amnesia)

To balance KV-cache efficiency with long-term context coherence during multi-step artifact creation, `LollmsPersonality` implements a **Rolling Window Compaction Protocol**.

**The Problem**: In long agentic loops (e.g., 10+ rounds of code refactoring), keeping the full XML body of every `<artifact>` tag in `virtual_history` quickly exhausts the context window. However, simply stripping old artifact bodies to placeholders causes "amnesia" — the LLM forgets the code it wrote 3 steps ago.

**The Solution**: 
1. **Eviction Limit**: We maintain a rolling window of the **last 4 consecutive artifact operations** in `virtual_history`. 
2. **Base Context Sync**: When a 5th artifact operation occurs, the oldest artifact round is **evicted** (popped) from `virtual_history`. To prevent amnesia, the system **rebuilds the Base Context** (the initial system prompt + workspace tree injected into the first user message). The workspace tree is refreshed from disk, meaning the newly created/modified file's full content is now loaded into the Base Context under `[C] Fully Loaded File Contents`.
3. **Trade-off**: This destroys the KV-cache up to the start of the current turn, but it guarantees the LLM always has full visibility of the current workspace state without infinitely growing the history.

**Full History Compaction (95% Limit)**:
If the context window hits 95% capacity despite the rolling window, the system autonomously summarizes the entire `virtual_history` into a dense paragraph. Before injecting this summary, it forces a **full Base Context Sync**, ensuring all artifacts on disk are reflected in the workspace tree before the old history is discarded.

**Example of CORRECT behavior (Independent calls batched):**
```xml
I will search for the files and check the git status simultaneously.
<tool>{"name": "tool_find_files", "parameters": {"pattern": "*.py"}}</tool>
<tool>{"name": "tool_execute_shell_command", "parameters": {"command": "git status"}}</tool>
```

**Example of CORRECT behavior (Dependent calls split):**
```xml
Let me find the file first.
<tool>{"name": "tool_find_files", "parameters": {"pattern": "config.yaml"}}</tool>
```
*(System returns `config.yaml` found at `./src/config.yaml`)*
```xml
Now I will read it.
<tool>{"name": "tool_read_file", "parameters": {"path": "./src/config.yaml"}}</tool>
```

## 🪶 Sparse Mode vs. Workspace-Linked Mode (two user paths)

`lollms_client` exposes **two complementary paths** for working with files:

| Path | Workspace coupling | Context strategy | Best for |
|---|---|---|---|
| **`LollmsDiscussion`** | **Linked** — artifacts, workspace tree and loaded-file `[C]` zone are inlined and refreshed into the prompt | Rich, stateful context | Tasks that live inside one workspace where the model must "see" the whole file set |
| **`LollmsPersonality`** | **Sparse** (default) — no tree, no loaded-file dump, no prompt mutation | **Append-only** + on-demand **scouting tools** | Long generations where a healthy KV cache matters most |

### `sparse_workspace_context` (attribute, default `True`)

When `True` (the personality default):

- `_build_workspace_context_block()` returns an **empty string** — no
  `=== WORKSPACE ===` tree, no `=== FULLY LOADED FILE CONTENTS [C] ===`, no
  sub-workspace dump is ever injected into the system prompt.
- `_refresh_workspace_context_in_prompt()` and `_sync_base_context_artifacts()`
  are **no-ops** — the personality never rewrites an already-sent message, so
  the prompt prefix stays byte-identical across rounds and the **KV cache flows
  smoothly**.
- Context only grows by **appending** tool results / assistant turns. The one
  allowed mutation is explicit **compression** (`_compact_virtual_history`
  summarizing the history), exactly as the rule "always add, don't modify —
  unless you compress the context" requires.

Set `personality.sparse_workspace_context = False` to fall back to the
workspace-linked behaviour (full tree + `[C]` zone, refreshed each round).

### Scouting tools (append-only discovery)

In sparse mode the model discovers files the same way an agent does — by
calling tools whose results are *appended* to the history:

| Tool | Purpose |
|---|---|
| `tool_show_workspace_tree(folder, depth, max_items)` | Directory tree, scoped on demand (`get_tree`-style). |
| `tool_grep_files(pattern, file_extension, max_results, search_mode)` | Regex / literal / fuzzy search across files (`grep`-style). |
| `tool_show_file(file_name, start_line, end_line, mode)` | Show a file **whole** (`mode='full'`) or by **line range** (1-based inclusive). |
| `tool_read_file(file_name, start_line, end_line)` | Same read primitive; now range-capable. |
| `tool_find_files(pattern, path, max_results)` / `tool_list_files(directory, recursive)` | Locate / enumerate files. |

These core tools are protected from `tool_unload_tool`. Because LCP derives
tool schemas from the function signature, the new `start_line`/`end_line`
parameters surface to the model automatically.

## 🌳 4. Workspace Tree Management

Every `LollmsPersonality` that has a `workspace_path` renders a **workspace tree** into its system prompt, giving the LLM a structural map of the files it can act on. The tree is rebuilt from disk on every round and is explicitly designed to stay cheap on small-model context windows.

### Where the tree is rendered

The tree is produced by `_build_workspace_context_block()`, which returns a two-part block appended to the dynamic portion of the system prompt:

1. **`=== WORKSPACE ===` (or `=== WORKSPACE TREE ===`)** — the structural inventory.
2. **`=== FULLY LOADED FILE CONTENTS [C] ===` (only when files are loaded)** — full text of every artefact currently at `visibility=FULL`, `PINNED`, or `SINGLE_ROUND`.

Both are rebuilt from disk on each round, so the model never reasons about a stale tree after a tool deletes, renames, or creates a file.

### Compact vs. full mode (`compact_workspace_tree`)

| Mode | Prompt cost | When it is used |
| :--- | :--- | :--- |
| **Full** (default) | Whole tree down to `_MAX_TREE_DEPTH` (2), `_MAX_DIR_ITEMS` (12) per directory | Moderately sized workspaces; the LLM benefits from seeing the layout up front. |
| **Compact** (`personality.compact_workspace_tree = True`) | A single stub: `Root: ./ (N top-level items). Full tree is NOT inlined to save context.` | Small (4B-class) models, or very large workspaces where the tree would dominate the prompt. The model must call `tool_show_workspace_tree()` on demand to inspect a folder. |

Set `compact_workspace_tree` before calling `chat()`:

```python
personality.compact_workspace_tree = True
response = personality.chat(prompt="...", lollms_client=client)
```

When compact mode is active, the model is told exactly how to discover the tree:

```python
tool_show_workspace_tree(folder="", depth=2, max_items=40)
```

`folder` is workspace-relative (empty = root), `depth` is clamped to `[1, 6]`, and `max_items` is clamped to `[5, 200]`. It renders the same per-directory inventory as the full tree, but only for the folder the model asks about.

### Token-efficiency features of the tree itself

These apply in **both** modes and keep the tree compact even on wide directories:

- **Junk suppression**: `_IGNORED_WS_DIRS` (`__pycache__`, `.venv`, `node_modules`, `.git`, `.lollms_code`, `artefacts_metadata`, `discussions`, etc.) and `_IGNORED_WS_EXTS` (`.pyc`, `.so`, `.dll`, …) are excluded from the inventory entirely.
- **Size clustering**: `_cluster_similar_files()` groups numbered sequences (e.g. `img_dalle__1.png .. img_dalle__16.png (16 PNG files, 4.2 MB)`) so that 16 files cost one line rather than 16.
- **Compact size strings**: `_format_compact_size()` renders sizes as `124 KB`, `11.7 MB`, `1.2 GB` — one or two tokens per entry.
- **Overflow line**: when a directory has more than `_MAX_DIR_ITEMS` file clusters, the tree truncates and appends `... (+N more files in this directory. Use tool_list_files to view)`.
- **Collapsed folders**: `_get_collapsed_folders_from_db()` reads `collapsed_folders` from `.lollms_code/context_state.db` and marks those directories `[📁 COLLAPSED] name/ (N items, X MB)`. The `<collapse_folder>` / `<uncollapse_folder>` tags mutate that table, so collapsed state survives across sessions.
- **Deep folders**: directories at the maximum depth are marked `[📁 DEEP] name/ (N items, X MB)` — their contents are not descended into.

### Loaded-file contents (`[C]` zone)

The `=== FULLY LOADED FILE CONTENTS [C] ===` section is built from the artefact manager, not from the tree walk:

- Only artefacts at `visibility ∈ {FULL, PINNED, SINGLE_ROUND}` are emitted.
- Binary files (`.png`, `.db`, `.pdf`, …) — detected by extension **and** by a `/0` NUL-byte probe of the first 4 KB — are replaced by a size stub or their `.lam` metadata, never raw bytes, so a stray `.png` cannot blow the context window.
- Text files at `visibility=FULL` are read from disk (`content_source == "disk"`), so patches applied by tool calls are reflected verbatim.

### On-demand workspace introspection tools

Two meta-tools are always registered alongside the tree to keep the prompt lean:

| Tool | Purpose |
| :--- | :--- |
| `tool_show_workspace_tree` | Scoped tree query (see above). Default `folder=""`, `depth=2`, `max_items=40`. |
| `tool_describe_tools` | Returns the full description + parameter schema for a named tool (or all tools) — pairs with the compact tool schema block on 4B models. |

`tool_show_workspace_tree` never raises: out-of-workspace paths are rejected (`relative_to()` guard), missing folders return a `success: False` error, and empty folders return `Folder '<name>' is empty (or only ignored files).`

### Refreshing the tree between rounds

The tree is rebuilt on every round via `_build_workspace_context_block()`. Two escape hatches invalidate the cached tree mid-turn:

- `object.__setattr__(self, '_last_ws_sync_time', 0.0)` — forced when a context-visibility tool changes file state.
- `_sync_base_context_artifacts()` — called by the rolling-artefact-compaction protocol when an `<artifact>` round is evicted from `virtual_history`; it rewrites the `=== CURRENT WORKSPACE CONTEXT ===` block in the base conversation so the fresh tree (with the newly created file listed) is what the model sees next.

## 📚 5. API Reference

### `LollmsPersonality`

#### `LollmsPersonality.from_handbag(path: Union[str, Path], lollms_client: Optional[Any] = None, extra_tools: Optional[List[Union[str, Path]]] = None, extra_skills_dirs: Optional[List[Union[str, Path]]] = None) -> 'LollmsPersonality'`
Factory to construct a personality from a Handbag folder.
- **`path`**: Path to the Handbag directory.
- **`lollms_client`**: The LollmsClient instance (optional).
- **`extra_tools`**: A list of paths to additional Python tool files to merge into the handbag's tool set.
- **`extra_skills_dirs`**: A list of directories containing `SKILL.md` files to merge into the handbag's skills.
- **Returns**: A configured `LollmsPersonality` instance with lazily instantiated stateful components.

#### `refresh_tools_and_skills() -> None`
Re-scans the handbag's tools and skills directories, as well as any registered extra tools/skills, and updates the active tool binding and skills manager. This allows hot-swapping or adding new tools/skills without restarting the agent.

#### `list_tools_structured() -> List[Dict[str, Any]]`
Returns a structured list of all tools registered with this personality, categorized by provenance:
- **`name`**: Function identifier (e.g. `tool_execute_python_code`)
- **`description`**: Tool documentation
- **`parameters`**: Parameter schemas
- **`is_handbag`**: Boolean (`True` if originating from the active Handbag)
- **`source`**: Category (`"handbag"`, `"execute_python"`, `"system_shell"`, `"multimodal_binding"`, `"git_manager"`, `"workspace_tools"`, `"skills_manager"`, `"sub_agent"`, etc.)
- **`source_file`**: Path to backing `.py` file if known.

#### `list_skills_structured(include_content: bool = False) -> List[Dict[str, Any]]`
Returns a structured list of all skills registered with this personality, distinguishing native Handbag skills from workspace and global skills:
- **`title`**: Skill name
- **`description`**: One-sentence summary
- **`category`**: Domain grouping
- **`tags`**: Keyword tags
- **`visibility`**: Visibility tier (`"visible"`, `"loadable"`, `"searchable"`)
- **`modifiable`**: Boolean (`False` for read-only skills)
- **`is_handbag`**: Boolean (`True` if the skill is native to the loaded Handbag)
- **`source`**: Provenance string (`"handbag"`, `"workspace"`, `"global"`, `"bundled"`, `"custom"`)
- **`handbag_name`**: Name of the parent handbag folder.

#### `__init__(...)`
- **`name`**: Display name of the agent.
- **`author`**: Creator string.
- **`category`**: Classification (e.g., `art_writing`, `development`).
- **`description`**: Human-readable summary.
- **`system_prompt`**: The core instructions for the LLM.
- **`metadata`**: YAML frontmatter from `SOUL.md`.
- **`tools`**: `None`, `LollmsToolBinding`, or `List[str]` of tool names.
- **`data_source`**: `None`, `str` (static context), or `Callable` (RAG function).
- **`handbag_path`**: Path to the Handbag folder (if loaded from one).
- **`skills_manager`**: `SkillsManager` instance (if loaded from Handbag).
- **`memory_manager`**: `LollmsMemoryManager` instance (Independent Life).
- **`workspace_path`**: Optional workspace path for standalone mode.
- **`enable_git_management`**: If `True`, dynamically mounts Git Manager Toolset if `.git` is detected.
- **`workspace_path`**: When set, enables the artefact system and the workspace tree. See ["Workspace Tree Management"](#-4-workspace-tree-management).

#### `__repr__()` / `describe_personality(p)` — Component Inventory
`print(personality)` renders a multi-line inventory of everything wired into the agent:

```text
LollmsPersonality(name='ToolSmith', id=lollms_client_ToolSmith)
  author       : lollms-client
  category     : engineering
  role         : implementer
  description  : A focused agent that inspects, edits, and validates a single LCP toolset.
  handbag      : editor_handbag  [found]  .../editor_handbag
  components   : SOUL.md, tools=1, skills=2, rag docs=1
  skills       : 2 (1 handbag, 1 external)  mode=loadable
      - [handbag ] Tool Authoring                  loadable (rw)
      - [external] Unit Conversion                 loadable
  tools        : 6 (5 handbag, 1 builtin)  binding=LCP  libraries=2
      - [handbag ] tool_convert
  knowledge    : 1 source (1 safe_store)  origin: 1 handbag
      - [handbag ] ltspice  (safe_store)  .../rag/ltspice/Ltspice.db
  extras       : tool_files=1, skills_dirs=1
      - tool_files   : .../my_extra_toolset
  workspace    : .../workspace  (12 files)
  runtime      : memory_manager, artefacts  turns=4
  capabilities : enable_code_execution, enable_skill_loading
  limits       : skills_mode=loadable, max_sub_agent_depth=3
```

Every section is **provenance-tagged**: `handbag` (native to the bundle), `builtin` (packaged LCP
toolsets), `workspace` (project skills), `client` (`lollms_client.rag`), `in-memory` (declarative
`data_source` callables), and `external` / `extras` (caller-supplied via `extra_tools`,
`extra_tool_staging_paths`, `extra_skills_dirs`, `extra_knowledge_bases`).

Introspection is strictly **read-only and cheap** — it never instantiates a `Handbag`, never triggers
tool discovery, and never touches conversation/memory state, so it is safe inside a REPL, a log line,
or a debugger.

For programmatic access use `personality_inventory(personality)`, which returns the same data as a
plain JSON-serialisable dict (`identity`, `handbag`, `skills`, `tools`, `knowledge`, `extras`,
`workspace`, `runtime`, `capabilities`). Both are exported from `lollms_client.lollms_personality`.

#### `chat(...)`
- **`prompt`**: The user's input message or task.
- **`lollms_client`**: The `LollmsClient` instance used for generation.
- **`streaming_callback`**: Optional callback for streaming tokens.
- **`tools`**: Optional dict of explicit tools.
* **`max_nb_rounds`**: (`Optional[int]`): The maximum number of agentic reasoning rounds before the loop forces a final answer. Prevents infinite cycles. Defaults to `20` if `None`.
* **`max_reasoning_steps` (`Optional[int]`)**:: **Deprecated**. Backward-compatible alias for `max_nb_rounds`. If `max_nb_rounds` is provided, this parameter is ignored.
* **`nudge_threshold` (`int`)**:: Round-budget early warning. When the number of remaining reasoning rounds falls to this value or below, a `[ROUND BUDGET NOTICE]` block is injected into that round's system prompt, telling the LLM exactly how many rounds remain and directing it to prioritize and wrap up (finish remaining work and emit `<done/>`) instead of being hard-stopped by round-budget exhaustion. The notice is recomputed every round and appears only in the per-round system prompt (it never mutates the base system prompt or `tools_prompt`, so KV-cache alignment across turns is preserved). On the final round the notice is an approximate advance warning, since the loop may still terminate by exhaustion immediately after. Suppressed only by setting `0` (or any value `<= 0`); not affected by `EventMode.SILENT_MODE`. Defaults to `3`.
* **`enable_computer_use` (`bool`)**: If `True`, mounts the `computer_use` LCP toolset (screenshots, click, type, key, scroll) for desktop automation — **only if the active model supports vision** (resolved via `has_vision_capability()` → `llm.vision_enabled` → SmartRouter `child_bindings`). When the tools are mounted, a mandatory Computer Use Operating Doctrine is injected into the system prompt (observe → locate → act → verify → terminate). Default `False`.

- **`temperature`**: Generation temperature.
- **`n_predict`**: Maximum tokens to generate.
- **`enable_artefacts`**: Toggles the artifact creation system.
- **`use_internal_history`**: If `True`, maintains a separate internal conversation history.
- **`dynamic_effort`**: If `True`, allows the agent to dynamically scale reasoning effort across rounds using `<effort level="none|low|medium|high"/>` (or a numeric `0–100` level, e.g. `<effort level="70"/>`). Across the whole client, `reasoning_effort` also accepts a unified 0–100 integer that is banded to `none/minimal/low/medium/high/max` and projected onto the model's `supported_reasoning_efforts`.
- **`max_nb_rounds`**: Set to `0` or `-1` for infinite unbounded reasoning turns (with console warning).

#### `tool_specs(client_binding=None, **discover_kwargs) -> Dict[str, Dict[str, Any]]`
Resolves the tool allowlist against the available binding and returns the tool specifications formatted for the `LollmsDiscussion.chat()` method.

#### `query_data(query: str) -> Dict[str, Any]`
Queries the attached RAG data source. Always returns a normalized dictionary, never raises an exception.

#### `has_data` (property)
Returns `True` when any data source or RAG callback is configured.

#### `compact_workspace_tree` (attribute, default `False`)
When `True`, the full recursive workspace tree is **not** inlined in the system prompt. Instead a one-line stub is emitted and the model is expected to call `tool_show_workspace_tree(folder=..., depth=..., max_items=...)` on demand. Recommended on 4B-class models or large workspaces. See ["Workspace Tree Management"](#-4-workspace-tree-management).

#### `list_workspace_files() -> List[str]`
Returns every non-ignored, non-hidden file in the workspace, recursively, as workspace-relative POSIX paths. Used for diagnostics and by tooling that needs a flat inventory independent of the rendered tree.

#### `_build_workspace_context_block() -> str`
Returns the current workspace block (tree and/or `[C]` zone). Called once per round from `chat()`. Consumed by `_calculate_context_telemetry()` for per-segment token accounting (`workspace_tree` vs `loaded_contents`).

#### `_execute_context_visibility(tag_name, body) -> Dict[str, Any]`
Backs the `<unlock_file>`, `<lock_file>`, `<hide_file>`, `<collapse_folder>`, `<uncollapse_folder>` tags. Sets `_last_ws_sync_time = 0.0` so the tree is rebuilt on the next round.

### `NullPersonality`

#### `PersonalityBundle.import_bundle(bundle_path, lollms_client=None) -> LollmsPersonality`
Imports a legacy personality bundle from a directory. (Note: `from_handbag()` is the modern equivalent).

#### `PersonalityBundle.export_bundle(personality, output_dir) -> Path`
Exports a personality object to a directory.

#### `PersonalityBundle.parse_soul_md(soul_content) -> tuple[dict, str]`
Parses raw `SOUL.md` text into metadata and a system prompt.

### `NullPersonality`
A no-op personality substituted when `personality=None` is passed to `chat()`. It bypasses the full `__init__` to avoid side-effects and evaluates to `False` when used in boolean contexts.

---

## Personalities & Handbags

This section introduces the two-layer model that powers every LoLLMS agent: the **`LollmsPersonality`** (the runtime brain) and the **`Handbag`** (the self-contained resource folder). For the full canonical narrative — including a complete runnable build example, the authoritative directory reference, and best-practices — see [`docs/PERSONALITIES_AND_HANDBAGS.md`](../../../docs/PERSONALITIES_AND_HANDBAGS.md).

### What is a personality?

A `LollmsPersonality` is the **runtime brain** of an agent. It is a plain Python object that carries:

- `name` — a non-empty display name.
- `system_prompt` — the persona/identity text (never `None`).
- `tools` — a tool binding (never `None`; a `_NullToolBinding` when no tools are configured).
- `tool_specs()` — a dict of tool specifications (never raises).
- `query_data(q)` — a normalized RAG result dict (never raises).
- `has_data` — a boolean indicating whether any RAG source is attached.
- Optional stateful components: a `SkillsManager`, a `DocNavigator`, a `FailureMemory`, and a `LollmsMemoryManager`.

A personality can be created in code (stateless, minimal) or loaded from a **Handbag** (stateful, fully-armed). The `LollmsPersonality` design contract guarantees that `bool(personality)` is `False` only for the `NullPersonality` sentinel, so the chat loop can run without `if personality:` guards.

### What is a Handbag? (the self-contained agent folder)

A **Handbag** is a single directory that carries **all** of an agent's resources: its soul, its tools, its skills, its RAG knowledge, its assets, its memory database, its documents, and its writable workspace. It is discovered by the `Handbag` class in `lollms_personality/handbag.py`.

```python
from lollms_client.lollms_personality.handbag import Handbag

hb = Handbag("./my_agent_handbag")
print(hb.tool_files)      # discovered *.py tool files
print(hb.rag_files)       # discovered RAG source files
print(hb.skills_dirs)     # registered skill libraries
print(hb.memory_db_path)  # sqlite:///.../memory/memory.db (or None)
```

The constructor takes a path, validates that it is an existing directory (raising `ValueError` otherwise), and then **auto-discovers** every sub-resource. Nothing else is required — the folder *is* the agent.

### Handbag directory layout (table)

| Path | Attribute | Discovery rule |
| :--- | :--- | :--- |
| `SOUL.md` | `soul_path` | The agent's persona/identity text. |
| `handbag.yaml` | `manifest` | Parsed YAML dict (safe load; `{}` on error). Declares e.g. `extra_knowledge_bases`. |
| `coworkers/` | `coworkers_dir` | Co-worker definitions (sub-agents / crewmates). |
| `tools/` | `tools_dir` → `tool_files` | Every `*.py` file (recursively one level into subdirs), excluding `__init__.py`. |
| `skills/` | `skills_dir` → `skills_dirs` | Canonical `SKILL.md` library. `register_skills_dir()` appends extra app-shipped libraries. |
| `assets/` | `assets_dir` → `assets` | Media/config assets loaded into a `Dict[str, str]`. |
| `memory/` | `memory_dir` → `memory_db_path` | If present, `memory_db_path = sqlite:///<memory/memory.db>`. Absent ⇒ `None`. |
| `rag/` | `rag_dir` → `rag_files` | All non-hidden files, recursively (`rglob("*")`, files only, skip names starting with `.`). |
| `docs/` | `docs_dir` | Documents for the `DocNavigator`. |
| `workspace/` | `workspace_dir` | The agent's writable sandbox root. |
| `handbag.yaml:extra_knowledge_bases` | `extra_knowledge_bases` / `extra_safe_stores` | Plain paths → `extra_knowledge_bases`; `.db` files (case-insensitive) → opened as safe stores in `extra_safe_stores`. |
| `mcp/` | `mcp_dir` → `mcp_servers` | **Optional** MCP hooks. Every `*.yaml`/`*.yml` file (recursively, skipping hidden ones) is parsed as one MCP server manifest. The file's stem is the `server_id`. See [`docs/MCP_HOOKS.md`](../../../docs/MCP_HOOKS.md). |

### Building a Handbag — step by step

A Handbag is just a directory tree. You can build one with `Path.mkdir()` and `write_text()`:

```python
from pathlib import Path
from lollms_client.lollms_personality.handbag import Handbag

root = Path("./my_agent_handbag")

# 1. Create the directory tree
for sub in ("tools", "rag", "assets", "skills", "docs", "workspace", "memory"):
    (root / sub).mkdir(parents=True, exist_ok=True)

# 2. Write the soul (the agent's identity)
(root / "SOUL.md").write_text(
    "# Research Assistant\n\n"
    "You are a meticulous research assistant. Cite sources, verify claims, "
    "and never fabricate references.\n",
    encoding="utf-8",
)

# 3. Write the manifest (declares extra knowledge bases)
(root / "handbag.yaml").write_text(
    "extra_knowledge_bases:\n"
    "  - ./shared/company_handbook.md\n"
    "  - ./shared/archive.db\n",
    encoding="utf-8",
)

# 4. Drop a tool
(root / "tools" / "my_tool.py").write_text(
    "def tool_echo(text: str) -> dict:\n"
    "    '''Echoes the input text back.'''\n"
    "    return {'success': True, 'output': text}\n",
    encoding="utf-8",
)

# 5. Drop a RAG source
(root / "rag" / "notes.md").write_text(
    "# Notes\n\nKey fact: the sky is blue.\n", encoding="utf-8"
)

# 6. Drop a skill
(root / "skills" / "SKILL.md").write_text(
    "---\ntitle: Citation Style\ndescription: How to cite sources.\n---\n\n"
    "Always cite with author, year, and title.\n",
    encoding="utf-8",
)

# 7. Discover everything
hb = Handbag(root)
print("tools:", [p.name for p in hb.tool_files])
print("rag:", [p.name for p in hb.rag_files])
print("skills:", [p.name for p in hb.skills_dirs])
print("manifest:", hb.manifest)
print("memory_db_path:", hb.memory_db_path)
```

### Wiring a Handbag into a LollmsPersonality

Once a Handbag exists, `LollmsPersonality.from_handbag()` consumes it and wires every discovered resource into the runtime:

- `hb.tool_files` → the personality's tool binding.
- `hb.rag_files` + `hb.extra_safe_stores` → the RAG source.
- `hb.skills_dirs` → the `SkillsManager`.
- `hb.docs_dir` → the `DocNavigator`.
- `hb.soul_path` → the system prompt seed.
- `hb.memory_db_path` → the `FailureMemory` / `LollmsMemoryManager`.

```python
from lollms_client.lollms_personality import LollmsPersonality

personality = LollmsPersonality.from_handbag("./my_agent_handbag")
response = discussion.chat(user_message="Summarize my notes.", personality=personality)
```

For a fully working end-to-end example, see [`examples/handbag_agent_example.py`](../../../examples/handbag_agent_example.py).

### See also

- [`docs/PERSONALITIES_AND_HANDBAGS.md`](../../../docs/PERSONALITIES_AND_HANDBAGS.md) — the canonical narrative (anatomy, programmatic construction, wiring, worked example, best practices).
- [`examples/handbag_agent_example.py`](../../../examples/handbag_agent_example.py) — minimal agent from a Handbag.
- [`examples/handbag_rag_skills_example.py`](../../../examples/handbag_rag_skills_example.py) — RAG + skills from a Handbag.
- [`examples/handbag_docs_example.py`](../../../examples/handbag_docs_example.py) — documents + `DocNavigator`.
- [`examples/agentic_personality_tools_example.py`](../../../examples/agentic_personality_tools_example.py) — agentic tool use.
- [`docs/lcp/07_PERSONALITY_INTEGRATION.md`](../../../docs/lcp/07_PERSONALITY_INTEGRATION.md) and [`docs/lcp/10_TOOLSET_AUTHORING_GUIDE.md`](../../../docs/lcp/10_TOOLSET_AUTHORING_GUIDE.md) — deeper LCP integration.

---

## 📡 6. Event Modes & Streaming Protocol (Live Telemetry)

When using the independent `LollmsPersonality.chat()` method (outside of a `LollmsDiscussion`), you can control how execution telemetry is reported to the `streaming_callback` using the `event_mode` parameter.

### The `event_mode` Parameter
The `event_mode` parameter accepts an `EventMode` enum value (imported from `lollms_client.lollms_types`).

| Mode | Behavior | Use Case |
| :--- | :--- | :--- |
| **`EventMode.PROCESSING_TAG_MODE`** (Default) | Injects `<processing>` tags into the conversational text stream (`MSG_TYPE_CHUNK`). The tag opens when an action is detected, live chunks stream inside it, and a status marker (`<status>success</status>` or `<status>failure</status>`) is appended before closing. | CLI applications or simple text renderers that parse `<processing>` blocks to display tool execution progress. |
| **`EventMode.FULL_CALLBACK_MODE`** | Emits specific `MSG_TYPE_*` lifecycle events (`START`, `CHUNK`, `END`) via the callback with structured metadata. **No `<processing>` tags are injected into the text stream.** | Rich UI applications (like `lollms_code`) that render dedicated panels for tool execution and artifact building based on structured event types. |
| **`EventMode.MIXED_MODE`** | Emits both `<processing>` tags in the text stream AND specific `MSG_TYPE_*` lifecycle events. | Transitioning applications or debugging environments where both raw text and structured panels are needed. |
| **`EventMode.SILENT_MODE`** | Suppresses all event reporting. Only the final conversational text is streamed. | Background tasks or silent processing where telemetry is irrelevant. |

### Lifecycle Event Specification

When actions are detected in the LLM's output stream, the following lifecycle events are dispatched. The system distinguishes between **Stream Events** (generated by the interceptor as it parses the LLM) and **Execution Events** (generated by the host after it runs the tool or applies the patch).

When a functional tag is detected, a `START` event is sent. As chunks arrive, they are streamed. When the tag closes, a stream-complete `END` event is sent. Text continues to stream normally between tags. If a `<done/>` tag is detected, the buffered actions are executed in the order they were received, and the final output is handed to the user. If no `<done/>` is found, a new round is spun up.

#### 1. Tool Execution (`<tool>`)
**Stream Events:**
*   **`MSG_TYPE_TOOL_START`**: Fired immediately when the opening `<tool>` tag is detected.
    *   Meta: `{"tool_name": "pending", "parameters": {}}`
*   **`MSG_TYPE_CHUNK`**: Raw chunks of the tool JSON are streamed with meta `{"live_tool_chunk": True}`.
*   **`MSG_TYPE_TOOL_END`**: Fired when the `</tool>` tag is detected and the JSON is parsed.
    *   Meta: `{"tool_name": str, "success": True, "output": None, "error": None, "stream_complete": True}`

**Execution Events (Host-Generated):**
*   **`MSG_TYPE_TOOL_START`**: Fired just before the host executes the callable.
    *   Meta: `{"tool_name": str, "parameters": dict, "executing": True}`
*   **`MSG_TYPE_TOOL_END`**: Fired after the tool executes. Contains the final result.
    *   Meta: `{"tool_name": str, "success": bool, "output": str, "error": str|None}`

#### 2. Artefact Building (`<artifact>`)
**Stream Events:**
*   **`MSG_TYPE_ARTEFACT_BUILD_START`**: Fired immediately when the opening `<artifact>` tag is detected.
    *   Meta: `{"title": str, "art_type": "code", "language": str|None, "is_patch": bool}`
*   **`MSG_TYPE_CHUNK`**: Raw chunks of the artifact content are streamed with meta `{"live_artifact_chunk": True}`.
*   **`MSG_TYPE_ARTEFACT_BUILD_END`**: Fired when the `</artifact>` tag is detected.
    *   Meta: `{"title": str, "art_type": "code", "success": True, "error": None, "stream_complete": True}`

**Execution Events (Host-Generated):**
*   **`MSG_TYPE_ARTEFACT_BUILD_END`**: Fired after the artifact is written to disk or patched.
    *   Meta: `{"title": str, "art_type": "code", "version": int, "success": bool, "error": str|None}`

#### 3. Context Visibility (`<unlock_file>`, `<lock_file>`, etc.)
**Stream Events:**
*   **`MSG_TYPE_CONTEXT_UPDATE`**: Fired when visibility tags are detected.
    *   Meta: `{"action": str, "files": [], "status": "streaming"}`

**Execution Events (Host-Generated):**
*   **`MSG_TYPE_CONTEXT_UPDATE`**: Fired after the host applies the visibility changes.
    *   Meta: `{"action": str, "files": list[str], "status": "success"|"failure", "error": str|None}`

#### 4. Processing Tags (`PROCESSING_TAG_MODE` only)
When in `PROCESSING_TAG_MODE`, the stream interceptor automatically wraps execution in `<processing>` tags:
```xml
<processing type="tool" title="tool_execute_shell_command">
{"name": "tool_execute_shell_command", "parameters": {"command": "ls"}}
<status>success</status>
</processing>
```
If an execution fails, the status marker includes the error:
```xml
<processing type="tool" title="tool_execute_shell_command">
<status>failure</status>
<error>Command not found</error>
</processing>
```
**Example: Using `FULL_CALLBACK_MODE` in a standalone script**
```python
from lollms_client.lollms_types import MSG_TYPE, EventMode

def my_callback(chunk: str, msg_type: MSG_TYPE, meta: dict) -> bool:
    if msg_type == MSG_TYPE.MSG_TYPE_TOOL_START:
        if meta.get("executing"):
            print(f"\n[Executing Tool] {meta['tool_name']} with params: {meta['parameters']}")
        else:
            print(f"\n[Tool Stream Detected] {meta['tool_name']}")
    elif msg_type == MSG_TYPE.MSG_TYPE_TOOL_END:
        if meta.get("stream_complete"):
            print(f"\n[Tool Stream Complete] {meta['tool_name']}")
        else:
            print(f"\n[Tool Execution Finished] {meta['tool_name']} - Success: {meta['success']}")
    elif msg_type == MSG_TYPE.MSG_TYPE_CHUNK:
        # In FULL_CALLBACK_MODE, this will ONLY contain conversational text, no <processing> tags.
        print(chunk, end="", flush=True)
    return True

personality.chat(
    prompt="Analyze the data in data.csv",
    streaming_callback=my_callback,
    event_mode=EventMode.FULL_CALLBACK_MODE
)
```

---

## 📚 7. API Reference (continued)

### `LollmsPersonality`

#### `LollmsPersonality.from_handbag(path: Union[str, Path]) -> 'LollmsPersonality'`
Factory to construct a personality from a Handbag folder.
- **`path`**: Path to the Handbag directory.
- **Returns**: A configured `LollmsPersonality` instance with lazily instantiated stateful components.

#### `__init__(...)`
- **`name`**: Display name of the agent.
- **`author`**: Creator string.
- **`category`**: Classification (e.g., `art_writing`, `development`).
- **`description`**: Human-readable summary.
- **`system_prompt`**: The core instructions for the LLM.
- **`metadata`**: YAML frontmatter from `SOUL.md`.
- **`tools`**: `None`, `LollmsToolBinding`, or `List[str]` of tool names.
- **`data_source`**: `None`, `str` (static context), or `Callable` (RAG function).
- **`handbag_path`**: Path to the Handbag folder (if loaded from one).
- **`skills_manager`**: `SkillsManager` instance (if loaded from Handbag).
- **`memory_manager`**: `LollmsMemoryManager` instance (Independent Life).
- **`workspace_path`**: Optional workspace path for standalone mode.
- **`enable_git_management`**: If `True`, dynamically mounts Git Manager Toolset if `.git` is detected.

#### `tool_specs(client_binding=None, **discover_kwargs) -> Dict[str, Dict[str, Any]]`
Resolves the tool allowlist against the available binding and returns the tool specifications formatted for the `LollmsDiscussion.chat()` method.

#### `query_data(query: str) -> Dict[str, Any]`
Queries the attached RAG data source. Always returns a normalized dictionary, never raises an exception.

#### `has_data` (property)
Returns `True` when any data source or RAG callback is configured.

### `PersonalityBundle`

#### `PersonalityBundle.import_bundle(bundle_path, lollms_client=None) -> LollmsPersonality`
Imports a legacy personality bundle from a directory. (Note: `from_handbag()` is the modern equivalent).

#### `PersonalityBundle.export_bundle(personality, output_dir) -> Path`
Exports a personality object to a directory.

#### `PersonalityBundle.parse_soul_md(soul_content) -> tuple[dict, str]`
Parses raw `SOUL.md` text into metadata and a system prompt.

### `NullPersonality`
A no-op personality substituted when `personality=None` is passed to `chat()`. It bypasses the full `__init__` to avoid side-effects and evaluates to `False` when used in boolean contexts.