---
name: Lollms Context and Token Budget
description: Measure tokens, size images, export wire-format context, and tune the compaction and compression thresholds so turns never overflow.
author: ParisNeo
version: 1.0.0
category: lollms_client/conversation
tags: [lollms_client, context, tokens, compression, compaction, budget]
visibility: loadable
modifiable: true
---

# Lollms Context and Token Budget

**When to use this skill**
- A turn dies with a server disconnect or a truncated prompt.
- You need to know how full the context is before generating.
- You are tuning when the library compacts or compresses history.

Verified against `LollmsClient.count_tokens` / `get_ctx_size` and the context
gates inside `ChatMixin.chat()`.

---

## 1. Counting tokens

```python
n = client.count_tokens("The quick brown fox jumps over the lazy dog.")
ctx = client.get_ctx_size()
```

Behaviour worth knowing:

- results are cached in memory per `(len, hash)` pair,
- if the tokenizer round-trip fails once, the client stops retrying and falls
  back to `len(text) // 4` for the rest of the process,
- `client.enable_fast_token_estimate()` / `disable_fast_token_estimate()` toggle
  a purely local estimate (useful in CLI mode to avoid network chatter),
- `count_tokens` raises `RuntimeError("LLM binding not initialized.")` when no LLM
  binding exists yet.

### Images

`client.count_image_tokens(...)` gives the image cost. Each profile also carries
an `image_token_cost` (default `256`), declared on the binding or model profile.

---

## 2. What the agent actually sees

Export the exact wire context at any time:

```python
messages = discussion.export(
    format_type="openai_chat",
    branch_tip_id=discussion.active_branch_id,
    suppress_system_prompt=False,
    suppress_images=False,
    virtual_history=None,
    debug=False,
    system_prompt_override=None,
)
```

`sugar: suppress_system_prompt=True` and `suppress_images=True` are the two
cheapest ways to shrink a prompt for a smoke test.

---

## 3. Two independent gates

`chat()` exposes two thresholds, both expressed as a fraction of the budget:

| Parameter | Default | Runs | Behaviour |
|---|---|---|---|
| `context_compaction_threshold` | `0.85` | LLM-based *Fast Compactor* | locks chosen files to the tree and replaces history with a summary |
| `context_compression_threshold` | `0.95` | deterministic pass | image cap → file unload → chunked history fold |

Both accept a percentage too: values `> 1.0` are divided by 100.

```python
discussion.chat(
    "Refactor the parser module.",
    max_nb_rounds=30,
    context_compaction_threshold=0.80,
    context_compression_threshold=0.92,
)
```

Notes:

- compaction is skipped while a mimicry-correction envelope is the last history
  entry (compressing it away would re-trigger the loop),
- both need `len(virtual_history) > 4` to be worth running,
- after a fold the in-memory `virtual_history` is replaced so the next round
  reads the compressed wire context, not the original.

---

## 4. Manual compression

```python
report = discussion.compress_context(
    threshold=0.95,
    force=False,
    strategy="auto",           # "auto" chooses the cheapest effective pass
    branch_tip_id=discussion.active_branch_id,
    summarize_fn=None,          # supply one if history folding is required
    callback=None,
)
print(report["status"])         # "applied" when something was freed
print(report.get("freed_chars"), report.get("message_count"), report.get("chunk_count"))
```

Without a `summarize_fn` the deterministic passes can still run; history folding
needs one.

---

## 5. Budget hygiene that actually helps

1. **Keep pinned artefacts few.** Every `PINNED` artefact is inlined every round.
2. **Prefer `TREE_UNLOCKABLE` + `<unlock_file>`** for large files.
3. **Cap tool output.** The loop already spills oversized tool text to
   `tool_output_<tool>_<round>.log` and returns a pointer instead of the payload.
4. **Compact the workspace tree** with `compact_workspace_tree=True` so the model
   calls `tool_show_workspace_tree` on demand instead of receiving the tree.
5. **Raise `max_nb_rounds` only with the thresholds lowered**, otherwise a long
   agentic run will cross 0.85 mid-task.

```python
discussion.chat(
    "Audit this repository",
    compact_workspace_tree=True,
    max_nb_rounds=40,
    context_compaction_threshold=0.75,
    prehydrate_rag=False,        # skip RAG pre-hydration to save room
)
```

---

## 6. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Context suddenly "resets" mid-task | compaction fired at 0.85 and summarised history | lower `max_nb_rounds`, or raise the threshold |
| Prompt far bigger than expected | pinned/FULL artefacts | demote to tree visibility |
| `count_tokens` throws | no LLM binding yet | build the client's default model profile first |
| Estimates wildly off | fast local estimate enabled | `client.disable_fast_token_estimate()` |
| History keeps growing despite compression | `len(virtual_history) <= 4` or no `summarize_fn` | supply a summarizer, let more rounds accumulate |
| Server disconnects near the end of long turns | threshold too close to 1.0 | `context_compression_threshold=0.90` |

## Deep References
Load these from the repository when you need exhaustive detail:
- `docs/CONTEXT_COMPRESSION.md` — the deterministic compression passes
- `docs/CONTEXT_TOKEN_REPORTING.md` — per-round token telemetry
- `docs/IMAGE_TOKEN_ACCOUNTING.md` — how image tokens are charged
