
# 05 — Context budget, token reporting, compression

## `get_context_status()` — the single entry point

```python
status = discussion.get_context_status()
```

Return shape (all keys are present):

```python
{
  "max_tokens": 8192,
  "current_tokens": 1433,
  "percent": 17.49,
  "zones": {
    "system_context":    {"tokens": 120, ...},
    "message_history":   {"tokens": 900, "breakdown": {...}},
    "discussion_images": {"tokens": 256, "count": 1},
    "artefacts":         {"tokens": 0, ...},
    "working_memory":    {"tokens": 100, ...},
    "deep_memory":       {"tokens": 57, ...},
  },
  "images": {
    "discussion_images": {"count": 1, "tokens": 256},
    "message_images":    {"count": 0, "tokens": 0},
    "total_images": 1,
    "total_image_tokens": 256,
  },
}
```

- `zones["system_context"]` — prompt scaffolding (system prompt, tool schema
  overhead, memories).
- `zones["message_history"]` — the active branch only, not other branches.
- `zones["discussion_images"]` / `message_images` — image token accounting.
- A compression fold contributes a **negative** reclaimed-token entry.

Audit against a named model profile with `get_context_status(model_profile=...)`
or a raw model name.

## Token counting

- `client.count_tokens(text)` — exact count via the active LLM binding.
- `client.tokenize(text)` / `client.detokenize(ids)`.
- `client.count_image_tokens(image, ...)` — image token estimate for the active
  vision model.
- `client.get_ctx_size()` — context window of the active model.
- Fast local estimate: `client.enable_fast_token_estimate()` /
  `client.disable_fast_token_estimate()`; the coefficient is configurable.

`count_tokens` raises `RuntimeError` if called before any LLM binding exists.

## Per-message inspection

`discussion` exposes per-message token/attachment inspection so you can find
which message is eating the window. Inspect `message.tokens`, image attachments,
and tool results individually before deciding to compress.

## Compression

```python
# threshold-driven (respects the configured ratio)
report = discussion.compress_context()

# force, regardless of usage ratio
report = discussion.compress_context_with_llm(force=True)
```

Report shape:

```python
{
  "status": "applied",          # or "skipped" / "no_op"
  "strategy": "auto",
  "freed_chars": 14230,
  "original_chars": 31200,
  "projected_chars": 16970,
  "message_count": 12,          # messages folded into the synopsis
  "chunk_count": 3,             # summary chunks merged
  "marker": {...},              # persisted compression marker
  "dropped_files": [...],
  "dropped_images": [...],
}
```

Pieces you can rely on:

- `discussion.is_compressed()` — is there a valid marker for the active branch?
- `discussion.reset_compression()` — drop the marker and restore the raw history.
- Custom summarizer: pass your own callable to the compression call.
- Automatic compression runs inside the chat loop when the budget is exceeded.

## Caution

- Long contexts with a slow local binding take time to compress — do not call
  compression synchronously in a UI thread.
- Image tokens can dominate a small window: 3 images can cost a few hundred
  tokens each depending on the model's image accounting.
- Native tool calling adds schema overhead — `zones` reports it explicitly.

## Deep References

- `docs/CONTEXT_TOKEN_REPORTING.md`
- `docs/IMAGE_TOKEN_ACCOUNTING.md`
- `docs/CONTEXT_COMPRESSION.md`
- `src/lollms_client/lollms_discussion/_mixin_compression.py`
- `src/lollms_client/lollms_discussion/_context_compressor.py`
