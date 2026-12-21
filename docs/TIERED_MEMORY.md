
# Tiered Persistent Memory (Global / Personality / Project)

Context compression must never destroy the current task's objectives or the
important findings gathered during a session. LollmsClient therefore ships a
**three-tier persistent memory**, available identically in **both** chat paths
(`LollmsPersonality` and `LollmsDiscussion`).

## The three tiers

| Scope | What it stores | Where it lives |
|---|---|---|
| `global` | System-wide knowledge: **user name, preferences, intimate knowledge** | `<data_dir>/memory/global_memory.db` |
| `personality` | The persona's **accumulated experience** (cross-platform / cross-user lessons learned over time) | handbag memory DB, or `<data_dir>/memory/personality_<owner>.db` |
| `project` | **Project-bound findings** — durable facts about the current workspace, retained for future sessions | `<workspace>/.lollms_code/episodic_memory.db` |

`<data_dir>` defaults to `$LOLLMS_DATA_DIR` (or `~/.lollms`).

Each scope is an independent SQLite store managed by `LollmsMemoryManager`
(levels: working / deep / archived / episodic). They are composed by a small
façade, `TieredMemory`.

## Quick start

```python
from lollms_client import TieredMemory, SCOPE_GLOBAL, SCOPE_PERSONALITY, SCOPE_PROJECT

tm = TieredMemory(workspace_path="/path/to/project",
                  personality_db_path="/path/to/handbag/memory.db")

# 1) global — who the user is
tm.remember("The user's name is Saif", scope=SCOPE_GLOBAL, tags=["identity"], importance=1.0)

# 2) personality — a lesson that holds across projects/users
tm.remember("On Windows, lock files before reinstalling a binary", scope=SCOPE_PERSONALITY, tags=["windows"])

# 3) project — a durable finding about this repo
tm.save_finding("The build tool is `make`, not ninja", scope=SCOPE_PROJECT, tags=["build"])

# Pin the CURRENT TASK OBJECTIVES so compression can never lose them
tm.set_objectives(["Move the zoo to a shared installer", "Keep KV cache healthy"])

# Ready-to-inject system prompt blocks (objectives + top memories + query hits)
block = tm.build_context_blocks("build setup")
print(block)
```

## How the model saves findings

The model can persist a finding at any moment with one XML tag (both chat paths
handle and strip it):

```xml
<finding scope="project" tags="architecture,decision" importance="0.9">
The event bus must stay append-only until compression.
</finding>
```

Persist the current objective with the reserved `objective` tag:

```xml
<finding scope="project" tags="objective">
Implement the three-tier memory and wire it into both chat paths.
</finding>
```

`TieredMemory` also exposes `parse_finding_tags(text)` / `strip_finding_tags(text)`
for programmatic use.

In addition, `LollmsPersonality` exposes two tools:

| Tool | Purpose |
|---|---|
| `tool_save_finding(content, scope, tags, importance)` | Persist a finding (or the objective, when `tags="objective"`). |
| `tool_recall_memory(query, scope, top_k)` | Search the tiered memory (empty query lists the most important). |

## Hydrate-once, then recall on demand

Memory is **hydrated exactly once per discussion** — from the *first* user
prompt — and then frozen:

1. On the first user turn, the discussion runs the deep-memory pull
   (`LollmsMemoryManager.auto_pull_deep_memories`) and builds the tiered
   `build_context_blocks(first_prompt)` snapshot.
2. That snapshot is stored (`_hydrated_memory_block` /
   `_tiered_hydrated_block`) and re-injected **verbatim** on every later turn
   (KV-cache-stable, never re-searched).
3. Afterwards it is **the model's choice** what to recall:
   `<mem_search query="...">` (also searches the global/personality/project
   tiers, results tagged `[scope]`), `<mem_load id="...">`, and in
   `LollmsPersonality` the `tool_recall_memory` tool.

```python
# discussion: hydrate from the first prompt
discussion.chat("How does the build work in this repo?")   # hydrates once
discussion.chat("And what about tests?")                    # no auto-search;
#                                                           # model may emit <mem_search>
```

`_memory_pre_turn` still applies decay/budget every turn — only the automatic
query-based retrieval is limited to the first turn.

## Compression-safety guarantee

`build_context_blocks()` **always** includes:

1. the persisted **ACTIVE TASK OBJECTIVES** (project scope, tag `objective`), and
2. the **highest-importance memories** of every scope (not only semantic hits).

After a context compaction the objectives block is re-attached to the summary
and to the system prompt, so the current task objective survives verbatim.

## Using it from `LollmsDiscussion`

```python
discussion.save_finding("Routes are registered in src/api/router.py", scope="project")
discussion.set_objectives(["Add the /export endpoint"])
```

`_build_memory_context_block()` (used by `_inject_memory_into_messages`) and
`_process_memory_tags()` (which parses `<finding>` tags) already call into the
tiered façade.

## Using it from `LollmsPersonality`

The personality creates `personality._tiered_memory` automatically (project
scope — its workspace; personality scope — the handbag DB when attached).
`_build_system_prompt()` injects the tiered blocks and the `<finding>` grammar,
and the chat loop persists any `<finding>` tag found in the assistant text
(idempotently, so re-runs never duplicate).

## Hydrate once, then recall on demand

Both chat paths hydrate memory **once**, from the user's first prompt, and freeze
the resulting block (KV-cache-stable). After that, automatic query-based retrieval
does **not** run again — the model chooses what to recall.

| Path | Hydration point | Recall on demand |
|---|---|---|
| `LollmsDiscussion` | `hydrate_memory_once(user_message)` on the first turn (`_memory_hydrated` flag) | `<mem_search query="…" />`, `<mem_load id="…" />` |
| `LollmsPersonality` | chat-start hook right after `_current_chat_prompt` is set (fresh conversation = `_conversation` empty) | `tool_recall_memory(...)`, `<mem_search>` |

## Hashtag-structured memories

Every tag is normalised to a `#lower_snake` hashtag:

```python
tm.remember("Prefers tabs over spaces", scope="global", tags=["Coding Style"])
# -> tags: '#coding_style'
tm.remember("The user's name is Saif #identity")   # hashtags are auto-extracted
```

`normalize_tag`, `normalize_tags` and `extract_hashtags` are exported helpers.

## Pumping — always-relevant memories

Some memories must always surface (user name, identity, coding style, pinned
facts). Marking them as **pumped** floors their importance at `0.95` and adds a
`+0.35` rank boost (`PUMP_BOOST`) on every search, so they outrank ordinary hits.

```python
tm.remember("The user's name is Saif", scope="global", tags=["user_name"], pump=True)
tm.pump(memory_id, scope="global")      # add #pinned + floor importance
tm.unpump(memory_id, scope="global")
```

Pump tags (`PUMP_TAGS`): `#identity`, `#user_name`, `#coding_style`,
`#preference`, `#pinned`, `#always`, `#objective`, `#core`. Passing any of them
(including inside the text as a hashtag) marks the memory as pumped.

Ranking is pump-aware in `search()`, `search_graph()` and
`build_context_blocks()`; the candidate pool also always includes pumped records
(semantic `query()` token matching alone is brittle — e.g. `user's` never
matches `user`).

## Graph connections + graph-crossing search

Memories can be linked and traversed:

```python
tm.link(id_a, id_b, relationship_type="PART_OF", weight=1.0, scope="project")
tm.related(id_a, depth=2, scope="project")                  # BFS, each node carries _depth
tm.search_graph("router", scope="project", top_k=5, hops=1) # seed hits + neighbors
```

`search_graph` scores each node by `importance + pump boost`, decayed with graph
distance, and tags results with `_depth` and `_score`.

## SPARQL-subset recall

`tm.sparql(query, scope="all", limit=50)` runs a deliberately small SPARQL subset
over the memory ontology (`subject` / `predicate` / `object`, falling back to
`content`):

```sparql
SELECT ?s ?p ?o WHERE {
  ?s RELATED_TO ?o .
  FILTER(CONTAINS(?o, "router"))
} LIMIT 20
```

Supported: triple patterns (bare/quoted/`?var` terms), `FILTER(CONTAINS(?var, "text"))`,
`LIMIT n`. In both chat paths the same modes are reachable through the tools/tags:
`tool_recall_memory(query, mode="graph"|"sparql")`, or prefixes `graph:` /
`sparql:` in a `<mem_search query="…">` tag.

## Storage layout

```
$LOLLMS_DATA_DIR/memory/global_memory.db                # global
$LOLLMS_DATA_DIR/memory/personality_<owner>.db          # personality (fallback)
<handbag>/memory.db                                     # personality (when attached)
<workspace>/.lollms_code/episodic_memory.db             # project
```

## Troubleshooting

- **A memory isn't found**: `LollmsMemoryManager.query()` tokenises the *query*
  but not the stored content; the façade's `get_objectives()` therefore uses
  `list_all()` + a tag filter. Prefer `list_all`/tag filters for exact matches.
- **Stores fail to open**: the façade logs a warning and returns `None`; chat
  turns keep working.
