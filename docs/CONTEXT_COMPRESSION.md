
# Context Compression & Token Accounting

This document describes how `LollmsDiscussion` measures its context-token usage,
estimates every contributor (including native tool schemas), and reclaims space
through automated **context compression** when a discussion grows past a safety
fraction of the model window.

It complements **[CONTEXT_TOKEN_REPORTING.md](CONTEXT_TOKEN_REPORTING.md)** (the
token-accounting reference) and the persistent *Context Compression Stack*
mission-briefing entry. All symbols below live in
`src/lollms_client/lollms_discussion/`.

---

## 1. Why this exists

A long agentic discussion keeps growing: history turns, pinned files, images,
skill prompts, workspace trees, memory notes, and — with native tool calling —
the JSON **tool schemas** forwarded to the provider. Left unchecked, the request
silently exceeds the model's context window and the provider truncates or errors.

Two cooperating mechanisms keep this in bounds:

1. **Reporting** — `get_context_status()` produces an accurate, *explainable*
   token breakdown so callers (and the UI) can see *where* the budget goes.
2. **Compression** — `CompressionMixin.compress_context()` folds oversized
   history (and unloads low-value pinned files/images) into compact summaries,
   persisting a marker so the transform is stable and branch-aware.

---

## 2. Token accounting model

### 2.1 `get_context_status()`

`UtilsMixin.get_context_status(branch_tip_id=None, model=None, personality=None,
native_tools_schema=None)` returns a dict:

| Key | Meaning |
|-----|---------|
| `max_tokens` | Resolved context window (see §2.2). |
| `current_tokens` | Sum of all accounted contributors. |
| `percent` | `current_tokens / max_tokens`. |
| `model` | The resolved model name used for sizing. |
| `zones` | Additive per-zone token counts. |
| `breakdown` | Per-contributor detail (see §2.3). |
| `native_tool_overhead` | Tokens used purely by the tool schema (see §2.4). |
| `compression_savings` | Tokens reclaimed by active compression. |

### 2.2 Resolving `max_tokens`

`UtilsMixin._resolve_max_context_size(model_profile_name=None)` resolves the real
window *before the first generation*, in priority order (first positive wins):

1. A profile-declared `forced_context_size`.
2. The host-provided `self.max_context_size` (active model only).
3. The binding probe `get_ctx_size(model)` / `_get_ctx_size(model)`.
4. `lollmsClient.default_ctx_size`.
5. A conservative **8192** fallback.

A resolved value is cached onto `self.max_context_size` for the active model so
subsequent calls are O(1). `count_tokens` must be provided by the client — if it
is missing, `get_context_status()` cannot size text and the usage ratio becomes
unavailable (compression then reports `"failed": "context status unavailable"`).

### 2.3 The `breakdown` map

`breakdown` itemizes each contributor so the total is fully attributable:

- `system_prompt` — base system doctrine.
- `skills` — mounted skill prompts.
- `tools` — tool definitions **including native tool-call schema overhead**.
- `images` — discussion images and their token cost.
- `workspace_tree` — serialized workspace listing.
- `files` — pinned/loaded file contents.
- `history` — the message branch (root → leaf).
- `memory` — memory notes pulled into context.
- `data_zones` — attached data-zone payloads.

### 2.4 Native tool-call overhead

When Tier-A native tool calling is active (see the *Two-Tier Tool Calling
Architecture* briefing), the provider needs the full JSON schema of every tool on
**every** round, even though that schema never appears in the visible prompt.

`UtilsMixin._estimate_native_tool_overhead(tools_schema=...)` estimates it: each
tool contributes a fixed structural cost plus its serialized name / description /
parameter JSON, scaled by a per-call constant (`_NATIVE_TOOL_CALL_TOKENS ≈ 48`).
The estimate is added to the `tools` bucket and reported separately as
`native_tool_overhead` so the UI can distinguish "tool schemas" from "tool
results". Pass the active schema via
`get_context_status(native_tools_schema=<list>)` to measure the exact overhead
the next request will carry.

---

## 3. The compression contract

### 3.1 `CompressionMixin` surface

`_mixin_compression.py` defines `CompressionMixin`, wired into the
`LollmsDiscussion` MRO. Public methods:

| Method | Purpose |
|--------|---------|
| `should_compress_context(threshold=0.95)` | Cheap boolean gate on usage ratio. |
| `compress_context(...)` | Run a compression pass; returns a result dict. |
| `get_compression_marker()` | The persisted `CompressionMarker` (or `None`). |
| `is_compression_valid()` | Is the marker still applicable to the active branch? |
| `invalidate_compression(reason=...)` | Drop the marker. |

### 3.2 `compress_context()` result

Returns a dict with keys:

```
status         : "skipped" | "applied" | "failed" | "noop"
strategy       : "auto" | "files" | "history"
usage_ratio    : float (when computed)
freed_chars    : int
original_chars : int
projected_chars: int
message_count  : int
chunk_count    : int
marker         : dict | None
reason         : str | None
```

**Status semantics**

- `skipped` — usage below `threshold` and `force=False` (no work performed).
- `applied` — a fold/unload ran and reclaimed space; a marker is persisted.
- `noop` — the pass ran but there was nothing compressible.
- `failed` — context status unavailable or an exception occurred during apply.

### 3.3 Threshold gating

Compression fires when `usage_ratio >= threshold` (default
`DEFAULT_COMPRESSION_THRESHOLD = 0.95`), or unconditionally when `force=True`.
The ratio comes from `_context_usage_ratio()` → `current_tokens / max_tokens`;
it returns `None` when `max_tokens <= 0` **or** `get_context_status()` raises
(e.g. the client lacks `count_tokens`), in which case the pass fails closed with
a `context status unavailable` failure event.

### 3.4 Strategies

- **`auto`** — weighted mix: unload low-value pinned files/images first, then
  fold oversized history if still needed.
- **`files`** — only unload pinned files/images; never touch history.
- **`history`** — only fold history into a summary.

### 3.5 Chunked history folding

History folding never summarizes the whole branch in one giant call. The span is
split so each chunk stays under `max_chunk_chars` (default
`_DEFAULT_MAX_CHUNK_CHARS`), each chunk is summarized via `summarize_fn(text,
index, total)`, then a final merge call (`index == -1`) combines the per-chunk
notes. The compressor computes real character sizes from the *actual* text (not
a nominal `size_chars`), so the configured cap is honored precisely.

If `summarize_fn` is omitted and history folding is required, the pass degrades
gracefully to file/image unloading only.

### 3.6 Progress events

`compress_context(..., callback=cb, event_mode=...)` emits
`MSG_TYPE_CONTEXT_COMPRESSION_*` events (types 62–68 under the
`MSG_TYPE.CONTEXT_COMPRESSION` namespace in `lollms_types.py`):

- `START` — pass begins (threshold, usage, strategy).
- `SKIPPED` — under threshold.
- `DONE` — pass finished (freed chars, chunk count, marker).
- `FAILED` — a stage failed (error string).

`event_mode=EventMode.FULL_CALLBACK_MODE` forwards them to `cb`; other modes
suppress or aggregate as documented in the EventMode doctrine.

---

## 4. The `CompressionMarker`

A `CompressionMarker` (in `_context_compressor.py`) records **what** was folded
so the transform is idempotent and branch-aware:

- the branch tip it was computed for,
- the protected-prefix boundary (messages before it stay verbatim),
- the folded message range and resulting summary text,
- token/char accounting of the reduction.

It is serialized via `to_dict()` / `from_dict()` and persisted on the discussion
metadata, then re-read through `get_compression_marker()`.

`is_compression_valid()` / `_marker_matches_branch()` confirm the marker still
matches the active branch. When the active branch changes (switch, fork, delete,
prune), the marker no longer applies.

---

## 5. Branch-aware invalidation

`_mixin_branch.py` operations call `_invalidate_compression_if_stale(...)` so a
stale marker can never be applied to a different branch:

- `switch_branch`, `fork_from`, `delete_branch`, `prune_branch` each invalidate
  the marker when the resulting ancestor chain no longer contains the compressed
  protected prefix.

This closes a subtle hole where mutating branch state via low-level
`object.__setattr__` would otherwise bypass the `__setattr__` history-bearing-key
hook (`messages`, `active_branch_id`, `pruning_summary`, `pruning_point_id`).

---

## 6. Automatic triggering in the chat loop

`ChatMixin.chat()` accepts `context_compression_threshold`. Two hooks use it:

1. **Per-round auto-trigger** — after each agentic round, when usage crosses the
   threshold, `compress_context()` runs automatically and re-measures.
2. **Pre-generation hook** — immediately before text generation, with the full
   context assembled, a final check fires so the outgoing request stays within
   the window.

Module-level helpers in `_mixin_chat.py` support this:

- `_summ_cb_if_available(...)` — yields a summarizer callback when a live LLM
  binding is available; returns `None` otherwise (so folding degrades to
  file/image unloading).
- `_maybe_fold_virtual_history_in_place(...)` — folds the in-loop
  `virtual_history` list in place, keeping the live generation buffer compact.

---

## 7. How reporting and compression connect

- `get_context_status().breakdown` shows *current* consumption per contributor,
  including `native_tool_overhead` and `compression_savings`.
- `compression_savings` reflects tokens reclaimed by an active marker, so the
  reported `current_tokens` reflects the *post-compression* reality.
- The usage ratio that gates `compress_context()` is derived from
  `get_context_status()`, so the two always agree on the numbers.

Worked example (typical agentic turn, 3 native tools):

```
max_tokens           : 128000
current_tokens       : 40960   (32%)
  breakdown:
    system_prompt    :  1200
    skills           :  2400
    tools            :  4000   (incl. native_tool_overhead ≈ 428)
    files            :  6000
    history          : 20000
    memory           :  1360
    ...
  native_tool_overhead: 428
  compression_savings :  684   (history folded by a prior pass)
```

After `compress_context(force=True)` the `history` bucket drops and
`compression_savings` rises, with `current_tokens` reduced accordingly.

---

## 8. Verification

- `verifications/verify_context_compression.py` — end-to-end functional harness
  (mixin wiring, threshold skip, forced apply, marker persistence, branch
  invalidation, callback telemetry). Contract: prints
  `RESULT=<pass>/<total> rc=<0|1>` and exits non-zero on any failure. It stubs
  the LLM client with a deterministic `count_tokens` so usage gating works
  offline.
- `test/test_context_compressor.py` — durable unit tests for the compressor
  planner / chunked folder / apply logic.

---

## 9. API quick reference

```python
# Gate and compress
if disc.should_compress_context(threshold=0.95):
    result = disc.compress_context(
        threshold=0.95,
        force=False,
        strategy="auto",
        summarize_fn=my_summarizer,      # (text, index, total) -> str
        max_chunk_chars=2000,
        callback=my_cb,                  # (text, msg_type, meta)
    )
    # result["status"] in {"skipped", "applied", "noop", "failed"}

# Inspect
marker = disc.get_compression_marker()
still_valid = disc.is_compression_valid()

# Measure (including native tool schema overhead)
status = disc.get_context_status(native_tools_schema=tools)
print(status["native_tool_overhead"], status["breakdown"]["tools"])
```
