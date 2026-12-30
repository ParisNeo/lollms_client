
# Context Compression

As a discussion grows, the number of messages and the volume of pinned files /
images loaded into the model's window increase until they exceed the model's
context size. **Context compression** is the process of shrinking the *active
branch* of a discussion — summarizing old history and/or unloading heavy
artefacts — so the conversation can continue without hitting the context limit.

This document explains how compression works in `LoLLMS` and how to trigger it
programmatically, mirroring the ergonomics of `get_context_status`.

---

## 1. Concepts

| Term | Meaning |
|------|---------|
| **Context status** | A snapshot of how full the model window currently is: total characters, tokens estimate, usage ratio, and the model's max context size. Returned by `get_context_status(model=..., personality=...)`. |
| **Usage ratio** | `current_context_chars / (max_context_tokens * 4)`. Compression fires when this crosses a threshold (default **0.95**). |
| **Active branch** | The chain of messages ending at a given *branch tip id*. Compression only touches the active branch, never sibling branches. |
| **Compressor** | The pure planner (`ContextCompressor`) that decides what to unload and how much the history must shrink to reach a target. |
| **Compression marker** | A persisted record (branch tip, chunk count, synopsis hash) that keeps a compression result valid across reloads and lets the engine skip re-compressing an already-folded branch. |

### What gets compressed

The planner (`strategy="auto"`, the default) frees space in this priority order,
weighting each source by how much it occupies:

1. **Pinned files** — workspace / RAG files pinned into the context are unloaded
   (largest first) if their budget can be reclaimed.
2. **Images** — image references attached to the branch are dropped.
3. **History** — the oldest half of the branch history is **folded**: the oldest
   messages are replaced by a single synthetically summarized note.

`strategy="files"` restricts compression to file/image unloading only (history is
left intact). `strategy="history"` folds history only.

> **Note:** History folding *requires* a working summarizer backend. Without one
> the pass degrades gracefully to file/image unloading only.

---

## 2. Quick start — one call, like `get_context_status`

The simplest way to compress is `compress_context_with(...)`, which takes the
same `model` + `personality` pair as `get_context_status` and performs the
summarization **internally** using the discussion's own LLM binding
(`self.lollmsClient`). No summarizer function has to be supplied.

```python
from lollms_client import LollmsClient

client = LollmsClient("ollama", model_name="qwen2.5:7b")
discussion = client.create_discussion()

# ... the conversation grows over many turns ...

# Inspect how full the window is first (mirrors get_context_status):
status = discussion.get_context_status(
    model="qwen2.5:7b",
    personality="default",
)
print(status)
# {'usage_ratio': 0.97, 'tokens': 7800, 'max_tokens': 8192, ...}

# Compress the active branch using this discussion's own LLM, regardless of
# the current usage ratio (force=True is the default for the _with variant):
result = discussion.compress_context_with(
    model="qwen2.5:7b",
    personality="default",
)
print(result)
# {
#   'status': 'applied',
#   'strategy': 'auto',
#   'freed_chars': 14230,
#   'original_chars': 31200,
#   'projected_chars': 16970,
#   'message_count': 12,        # messages folded into the synopsis
#   'chunk_count': 3,           # summary chunks merged
#   'marker': {...},            # persisted compression marker
#   'dropped_files': [...],
#   'dropped_images': [...],
# }
```

---

## 3. Threshold-driven compression (`compress_context`)

`compress_context(...)` is the lower-level entry point. It only acts when the
usage ratio is **at or above** `threshold` (default `0.95`) unless `force=True`.
Like `compress_context_with`, it now auto-builds a summarizer from the bound
client when `summarize_fn` is omitted, so passing `model`/`personality` alone is
enough.

```python
result = discussion.compress_context(
    model="qwen2.5:7b",
    personality="default",
    threshold=0.9,      # fire a bit earlier
    strategy="auto",
    # summarize_fn=None → auto-built from self.lollmsClient
)
if result["status"] == "skipped":
    print("Still under threshold:", result["usage_ratio"])
```

You normally **do not** call this yourself — the chat loop calls it
automatically before building the prompt when the context is over threshold
(see §5). Call it directly when you want to force a pre-emptive compaction.

### Return value

| Key | Meaning |
|-----|---------|
| `status` | `'applied'`, `'skipped'`, `'failed'`, or `'noop'`. |
| `strategy` | The strategy that ran. |
| `freed_chars` / `original_chars` / `projected_chars` | Space accounting before/after. |
| `message_count` | Number of messages folded into the synopsis. |
| `chunk_count` | Number of summary chunks produced and merged. |
| `marker` | The persisted compression marker (or `None`). |
| `dropped_files` / `dropped_images` | Names unloaded from the context. |
| `reason` | Present on `'skipped'` / `'failed'`. |

---

## 4. Supplying your own summarizer

If you want a different summarization model or prompt, pass `summarize_fn` to
`compress_context`. Its contract is `(text, index, total) -> str`:

* `index` is the 0-based chunk index and `total` the number of chunks.
* `index == -1` requests the **final merge** of the per-chunk notes into one
  synopsis.

```python
def my_summarizer(text: str, index: int, total: int) -> str:
    if index == -1:
        prompt = "Merge these partial summaries into one synopsis:\n" + text
    else:
        prompt = f"Summarize chunk {index + 1}/{total}:\n" + text
    return client.generate_text(prompt, model_name="qwen2.5:7b")

result = discussion.compress_context(
    model="qwen2.5:7b",
    personality="default",
    force=True,
    summarize_fn=my_summarizer,
)
```

---

## 5. Automatic compression in the chat loop

`compress_context` is wired into `ChatMixin.chat()`: before each round the client
checks the usage ratio via the same status path and, when it crosses the
threshold, folds history / unloads artefacts transparently. Progress is reported
through the following events (received via `callback=` / `event_mode`):

* `MSG_TYPE_CONTEXT_COMPRESSION_START`
* `MSG_TYPE_CONTEXT_COMPRESSION_SKIPPED`
* `MSG_TYPE_CONTEXT_COMPRESSION_DONE`
* `MSG_TYPE_CONTEXT_COMPRESSION_FAILED`

Each event carries a `meta` dict with `usage_ratio`, `strategy`, `freed_chars`,
`projected_chars`, `message_count`, `chunk_count`, etc., so a UI can render a
"compressing…" indicator.

---

## 6. Inspecting and resetting compression state

```python
# Is there a valid marker for the current branch?
discussion.is_compression_valid()      # -> bool

# The current marker (branch tip, chunk count, synopsis hash) or None:
discussion.get_compression_marker()

# Invalidate the marker so the next pass re-compresses from scratch
# (e.g. after the user edits older messages):
discussion.invalidate_compression()
```

---

## 7. Tuning

| Parameter | Where | Default | Effect |
|-----------|-------|---------|--------|
| `threshold` | `compress_context`, `compress_context_with` | `0.95` | Usage ratio at which compression fires. Lower = compress sooner. |
| `force` | both | `False` / `True` | Skip the threshold check. `compress_context_with` defaults to `True`. |
| `strategy` | both | `"auto"` | `"auto"` \| `"files"` \| `"history"`. |
| `max_chunk_chars` | both | _implementation default_ | Max characters per summarized chunk; larger spans are split. |

The compressor's character budgets are derived from the model's real context
window (`max_ctx * 4 chars/token`), so compression scales correctly with any
model size.

---

## 8. Gotchas

* **History folding needs a summarizer.** Without a `generate_text`-capable
  binding (and no explicit `summarize_fn`), only files/images are unloaded.
  `compress_context_with` relies on `self.lollmsClient`; ensure it is set.
* **Artefacts vs history.** Compression folds *branch history* and unloads
  *pinned files / images*. It does not rewrite the contents of a single huge
  artefact message — unload it instead. Unloading is **enacted**, not merely
  planned: each dropped FULL artefact is demoted to `metadata` via
  `set_visibility`, so the next prompt no longer re-injects its bytes (the file
  stays discoverable in the tree with its schema).
* **File sizing.** A FULL artefact is measured from its real body (inline
  content → `physical_path` size → `_read_content_from_disk`). Raw registry
  entries carry an empty `content` for text artefacts, so sizing them off the
  registry alone reports 0 and silently disables the unload lever.
* **Silent rounds.** The per-round transcript fold is a **no-op** when
  `len(virtual_history) <= keep_recent` (8) — it emits no warm-up narration and
  does not rebuild the wire context, so "Compressing conversation history…" only
  appears when a fold actually happens. The wire context is rebuilt only when
  the transcript length really changed (never compared against the assembled
  `messages_list`, which also carries the system prompt and tool scaffolding).
* **Branch scoping.** Only the active branch (ending at the branch tip) is
  touched; sibling branches keep their own markers and are compressed
  independently.
* **Marker invalidation.** Editing an already-folded message invalidates the
  marker automatically; call `invalidate_compression()` if you mutate history
  out-of-band.
