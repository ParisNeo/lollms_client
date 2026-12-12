---
name: Lollms Memory System
description: Wire working, deep and archived memory into a turn — memory manager, mem_* tags, episodic saving, dream consolidation, and budget enforcement.
author: ParisNeo
version: 1.0.0
category: lollms_client/cognition
tags: [lollms_client, memory, episodic, dream, rag, persistence, tokens]
visibility: loadable
modifiable: true
---

# Lollms Memory System

**When to use this skill**
- The assistant must remember facts across turns or sessions.
- You need to inspect, budget, or consolidate stored memories.
- You are debugging why memory "does nothing" (it is off by default).

Verified against `src/lollms_client/lollms_memory/`, `lollms_history/` and the
memory branches of `ChatMixin.chat()`.

---

## 1. Memory is OFF by default

All four memory flags default to `False`:

| Flag | Default | What it unlocks |
|---|---|---|
| `enable_memory` | `False` | the memory manager + memory system instructions |
| `enable_episodic_memory` | `False` | saving each substantial turn as an episodic memory |
| `enable_deep_memory_pulling` | `False` | auto-pull relevant deep memories before generating |
| `enable_auto_dream` | `False` | consolidation ("dream") cycle at end of turn |

A bare `discussion.chat(...)` never persists conversation content.

```python
result = discussion.chat(
    "Remember that my project is called Aurora.",
    enable_memory=True,
    enable_episodic_memory=True,
)
```

---

## 2. The manager

```python
from lollms_client import LollmsMemoryManager, MemoryConfig, FailureMemory

manager = LollmsMemoryManager(config=MemoryConfig())
discussion = LollmsDiscussion(client, memory_manager=manager)
```

`MemoryConfig` carries the budget/policy knobs; `FailureMemory` records failed
tool-call signatures so identical failures can be recognised across rounds
(the chat loop clears it at the start of every turn).

Resolution order inside `chat()` when `enable_memory=True`:

1. `personality.memory_manager` (the persona owns an "independent life"),
2. the discussion's own manager,
3. the `memory_manager=` argument,
4. `discussion.memory_manager`.

If none exists, memory instructions are simply not injected.

### Per-turn lifecycle

When memory is enabled the loop runs, in order:

```text
manager.apply_decay()                       # decay old importance
manager.auto_pull_deep_memories(user_msg)   # only if enable_deep_memory_pulling
manager.enforce_budget(token_counter=...)   # trim to fit the context
```

`enforce_budget` is passed the client's own `count_tokens`, so trimming uses the
real tokenizer when one is reachable.

---

## 3. The `mem_*` XML tags

Memory operations are **XML tags, not tools**. Wrapping them in `<tool>` blocks
is explicitly blocked with a corrective message.

| Tag | Purpose |
|---|---|
| `<mem_new importance="0.8">content</mem_new>` | create a memory |
| `<mem_update id="ID">content</mem_update>` | rewrite a memory |
| `<mem_tag id="ID" />` | mark a memory as used |
| `<mem_load id="ID" />` | promote a deep memory into working memory |
| `<mem_delete id="ID" />` | delete a memory |
| `<mem_search query="terms" />` | search archived tiers |
| `<mem_rel source="ID" target="ID" type="TYPE" />` | link two memories |

`<mem_search>` is executed immediately (highest priority in the round) and its
results are injected back as a `[MEMORY SEARCH RESULTS …]` block. Duplicate
searches for the same `query::level` inside one turn are blocked.

---

## 4. Tiers

| Level | Name | Role |
|---|---|---|
| 1 | Working | always in context, smallest budget |
| 2 | Deep | promoted on demand via `<mem_load>` |
| 3 | Archived | searchable via `<mem_search>` |

`manager.query(text=..., top_k=5, level=2)` restricts to one tier;
omitting `level` searches across tiers.

---

## 5. Episodic saving policy

With `enable_episodic_memory=True` a turn is saved only when it is **substantial**:

- total user+assistant length > 200 characters, **or**
- at least one tool call ran, **or**
- at least one artefact was produced.

Pure greetings (`hi`, `thanks`, `ok`, `yes`) with no tool/artefact activity are
skipped. This prevents flooding the store with noise.

---

## 6. Dream consolidation

```python
discussion.chat("…", enable_memory=True, enable_auto_dream=True)
# result["dream_report"] holds the consolidation outcome
```

The dream cycle runs after the turn is committed and needs the client (it uses
the LLM to summarise/merge memories).

---

## 7. Inspection and reset

```python
discussion.wipe_all_memories()          # clear discussion-scoped memories
manager.apply_decay()
results = manager.query(text="aurora", top_k=10)
```

---

## 8. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Nothing is remembered | `enable_memory` left at its `False` default | Pass `enable_memory=True` (and `enable_episodic_memory=True` for automatic saving) |
| Greetings vanish | episodic policy skips trivial turns | Expected — add substance or write an explicit `<mem_new>` |
| `mem_*` tag rejected | Wrapped in `<tool>{…}</tool>` | Emit the tag directly; memory tags are never tools |
| Same search repeated forever | model re-emits `<mem_search>` | The loop blocks duplicate `query::level` and tells the model to answer |
| Context keeps overflowing | no budget enforcement | supply a manager so `enforce_budget(token_counter=client.count_tokens)` runs |
| `dream_report` is `None` | `enable_auto_dream` off or no manager | enable both |

## Deep References
Load these from the repository when you need exhaustive detail:
- `src/lollms_client/lollms_memory/README.md` — memory manager, tiers, decay, RAG integration
- `src/lollms_client/lollms_history/README.md` — conversation history persistence
- `docs/flags/enable_memory.md`, `docs/flags/enable_episodic_memory.md`
- `docs/flags/enable_deep_memory_pulling.md`, `docs/flags/enable_auto_dream.md`
