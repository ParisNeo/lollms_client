
# 08 — Memory: tiers, `mem_*` tags, episodic, dream cycle

## Three tiers

| Tier | Class / scope | Lifetime | Purpose |
|---|---|---|---|
| Working | `LollmsMemoryManager` (working block) | the turn/session | short-horizon state the model refers to now |
| Deep | `TieredMemory` (`SCOPE_PERSONALITY`, `SCOPE_PROJECT`, `SCOPE_GLOBAL`) | persistent | facts the persona must remember across sessions |
| Archived | episodic memory (`enable_episodic_memory`) | persistent, searchable | turns persisted as episodes for later retrieval |

Scopes exported at package level:

```python
from lollms_client import SCOPE_GLOBAL, SCOPE_PERSONALITY, SCOPE_PROJECT
```

- `SCOPE_PERSONALITY` — belongs to the persona; travels with the handbag.
- `SCOPE_PROJECT` — belongs to the project (workspace).
- `SCOPE_GLOBAL` — cross-project, user-level.

## The `mem_*` tags

The model writes memory through tags in its output:

```xml
<mem add="fact">The client prefers dark mode.</mem>
<mem search="theme">What did the client say about styling?</mem>
```

- `add` — persist a fact into the deep memory (scope determined by the tier the
  session is bound to).
- `search` — recall from deep memory.
- Other verbs are documented in `docs/TIERED_MEMORY.md`.

Pumping (boosting retrieval) uses `PUMP_TAGS` / `PUMP_BOOST`:

```python
from lollms_client import PUMP_TAGS, PUMP_BOOST, is_pumped
```

## Flag wiring

- `enable_memory` — **master switch** (default `False`). Everything below is a
  no-op without it.
- `enable_episodic_memory` — persist each turn as an episode for later search.
- `enable_deep_memory_pulling` — pre-fetch relevant deep memories before the turn.
- `enable_auto_dream` — after the turn, run a background consolidation cycle.

## The dream cycle

When `enable_auto_dream=True`, after the turn the memory subsystem runs
consolidation: aging weak memories, merging duplicates, writing summaries. The
report is returned as `result["dream_report"]`.

## Memory reports

`result["memory_report"]` explains what the memory layer did this turn:
retrieved entries, added entries, skipped entries. Inspect it when a memory
feature appears to do nothing.

## RAG vs memory

- **RAG** (`query_rag`, `rag_bindings/safe_store`) — retrieves from a knowledge
  base of documents.
- **Memory** — retrieves from the assistant's own remembered facts and episodes.

`prehydrate_rag=True` pre-loads relevant RAG chunks before the turn; RAG hits
appear in `result["sources"]`.

## Helper functions

```python
from lollms_client import (
    TieredMemory, parse_finding_tags, strip_finding_tags,
    build_finding_instructions,
    normalize_tag, normalize_tags, extract_hashtags, is_pumped,
)
```

## Deep References

- `docs/TIERED_MEMORY.md`
- `docs/MEMORY_AREAS_AND_MULTI_USER.md`
- `src/lollms_client/lollms_memory/README.md`
- `src/lollms_client/lollms_tiered_memory.py`
- `docs/flags/enable_memory.md`
- `docs/flags/enable_episodic_memory.md`
- `docs/flags/enable_deep_memory_pulling.md`
- `docs/flags/enable_auto_dream.md`
- `docs/flags/prehydrate_rag.md`
