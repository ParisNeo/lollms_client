
# Context Token Reporting — How to Inspect a Discussion's Context Budget

This document explains how to read the **token cost of every part of a discussion's context**: the system prompt, the memory zones, the artefacts, the conversation history, the images, and the memory manager blocks. The authoritative source is `LollmsDiscussion.get_context_status()` in `src/lollms_client/lollms_discussion/_mixin_utils.py`.

---

## 1. The Single Entry Point

```python
status = discussion.get_context_status()          # active branch
status = discussion.get_context_status(branch_tip_id="msg-id")  # a specific branch
status = discussion.get_context_status(model="my-big-profile")   # a specific model profile
```


`get_context_status()` is a synchronous method on the discussion object. It returns a **plain `dict`** that is safe to serialize, log, or display in a UI. It never raises for missing content — empty zones are simply omitted.

### Top-level shape

```python
{
    "max_tokens":    8192,        # self.max_context_size (fallback 8192)
    "current_tokens": 4210,       # sum of every zone's tokens
    "percent":        51.39,      # current_tokens / max_tokens * 100 (2 decimals)
    "zones":          { ... },    # detailed per-zone breakdown (see §2)
    "images":         { ... },    # additive image summary (see §4)
    "model":          "my-model", # model/profile the window was resolved against (None = active)
    "breakdown":      { ... },    # consolidated human-facing token attribution (see §9)
}
```


> **Convention:** `current_tokens` is always the arithmetic sum of `z["tokens"]` across `status["zones"].values()`. If you need a number to compare against the model's context window, use `current_tokens`, never reassemble zones yourself.
>
> **No double-counting:** sub-attribution such as the workspace tree vs. the loaded file bodies lives **inside** `zones["system_context"]["breakdown"]`, never as extra top-level zones. Top-level zones are mutually exclusive so their plain sum is the real total.


---

## 2. The `zones` Dictionary

Each key present in `zones` is a context **zone** that actually contributes text. Zones with zero content are **not** included, so always use `.get(...)` when reading.

```python
sys  = status["zones"].get("system_context", {"tokens": 0})
hist = status["zones"].get("message_history", {"tokens": 0})
imgs = status["zones"].get("discussion_images", {"tokens": 0})
```

Possible top-level zones:

| Zone | Present when | Shape |
|---|---|---|
| `system_context` | The system block is non-empty | `{"tokens": int, "breakdown": {...}}` |
| `message_history` | The active branch has messages | `{"tokens": int, "breakdown": {...}}` |
| `discussion_images` | The discussion has active discussion-level images | `{"tokens": int, "count": int}` |
| `tool_protocol` | A `native_tools_schema` was supplied and the estimate > 0 | `{"tokens": int, "breakdown": {...}}` |
| `compression_savings` | An active compression fold reclaims tokens | `{"tokens": NEGATIVE int, "breakdown": {...}}` |

> `compression_savings.tokens` is **negative**: because `current_tokens` is a plain sum, a reclaimed saving subtracts from the total, so the number reflects the folded (post-compression) reality.

### 2.1 `system_context` — the system block

```python
status["zones"]["system_context"] = {
    "tokens": 3187,
    "breakdown": {
        "system_prompt":        {"tokens": 812},
        "memory":               {"tokens": 0},     # discussion.memory blob
        "user_data_zone":       {"tokens": 0},
        "discussion_data_zone": {"tokens": 1203},
        "personality_data_zone":{"tokens": 74},
        "scratchpad":           {"tokens": 0},
        "pruning_summary":      {"tokens": 412},
        "working_memory":       {"tokens": 566},   # memory manager
        "deep_memory":          {"tokens": 120},   # memory manager handles
        "personality_system_prompt": {"tokens": 40},# per-call overlay (personality=)
        "personality_skills":   {"tokens": 0},     # per-call overlay
        "personality_tools":    {"tokens": 0},     # per-call overlay
        "workspace_tree":       {"tokens": 63},    # filesystem map only
        "artefact_files":       {"tokens": 940,    # loaded file bodies
                                 "types": {"document": {"tokens": 720, "count": 1},
                                           "code":     {"tokens": 220, "count": 1}}},
    }
}
```

| Sub-key | Source attribute | Notes |
|---|---|---|
| `system_prompt` | `discussion.system_prompt` | The base system instructions. |
| `memory` | `discussion.memory` | Legacy free-form memory blob. |
| `user_data_zone` | `discussion.user_data_zone` | Pinned user data. |
| `discussion_data_zone` | `discussion.discussion_data_zone` | Discussion-level injected context. |
| `personality_data_zone` | `discussion.personality_data_zone` | Injected personality context. |
| `scratchpad` | `discussion.scratchpad` | Agent scratchpad state. |
| `pruning_summary` | `discussion.pruning_summary` | The persisted technical synopsis (`--- Conversation Summary ---`). |
| `working_memory` | `memory_manager.build_working_zone()` | Only present when a memory manager is attached. |
| `deep_memory` | `memory_manager.build_handles_zone()` | Only present when a memory manager is attached. |
| `personality_system_prompt` | `personality.system_prompt` | **Per-call** overlay (only when `personality=` is passed). |
| `personality_skills` | `personality.skills_manager.build_context()` | Per-call overlay. |
| `personality_tools` | personality `tool_specs()` grammar | Per-call overlay. |
| `workspace_tree` | tree slice of the artefacts zone | The filesystem map only (see §2.3). |
| `artefact_files` | loaded artefact bodies | Carries a `types` rollup `{artefact_type: {tokens, count}}` (see §2.3). |


> **Rule:** `system_context.tokens` is the token count of the *formatted* block (`!@>system:\n<everything>\n`), which is slightly larger than the sum of sub-keys because of the role header. Use sub-keys for **attribution**, the parent `tokens` for **budget**.

### 2.2 `message_history` — the conversation

```python
status["zones"]["message_history"] = {
    "tokens": 1874,
    "breakdown": {
        "text_tokens":  1798,
        "image_tokens": 76,
        "message_count": 12
    }
}
```

- `message_count` is the number of rendered messages — it honours pruning (only messages after `pruning_point_id` are counted).
- `text_tokens` is the sum of each message's cached `msg.tokens` **plus** a fixed `\n(N image(s) attached)` annotation when images are active. Cached `msg.tokens` stores the **text-only** count so it stays stable when images are toggled.
- `image_tokens` is estimated per message image via `_image_tokens_for()` — see §5.

### 2.3 Workspace tree vs. loaded file bodies (inside `system_context.breakdown`)

There is **no** standalone top-level `artefacts` zone. The artefacts context zone bundles the filesystem map and the loaded file bodies, and `get_context_status()` splits them **inside `system_context.breakdown`** so the tree cost is visible without double-counting:

- `system_context.breakdown["workspace_tree"]` → only the `## Workspace Directory Tree Index` block (the filesystem map).
- `system_context.breakdown["artefact_files"]` → the tokens of the loaded artefact **bodies** (`[C]` fully-loaded / single-round text), with a `types` rollup per artefact type:

```python
status["zones"]["system_context"]["breakdown"]["artefact_files"] = {
    "tokens": 940,
    "types": {
        "document": {"tokens": 720, "count": 1},
        "code":     {"tokens": 220, "count": 1}
    }
}
```

> **Selection is by `visibility`, not `active`.** Fully-loaded files (`visibility="full"` / `"single_round"`) are counted even when their `active` flag is unset — that is what a `[C]` marker in the tree means. `metadata`-only artefacts expose signatures, not bodies, and contribute no body tokens (they are skipped by the body counter).

The corresponding human-facing buckets are `breakdown["workspace_tree"]` and `breakdown["files"]` (see §9) — **mutually exclusive**: the tree is billed under `workspace_tree`, the bodies under `files`.

### 2.4 `discussion_images` — pinned discussion images

```python
status["zones"]["discussion_images"] = {"tokens": 210, "count": 3}
```

Present only when the discussion has **active** discussion-level images (added via `add_discussion_image(...)`). Counts images whose `active` flag is `True` and estimates their tokens with `_image_tokens_for()`.

### 2.5 `tool_protocol` and `compression_savings`

```python
# Native tool-calling overhead (only when native_tools_schema was supplied)
status["zones"]["tool_protocol"] = {
    "tokens": 96,
    "breakdown": {"tool_count": 2,
                  "note": "native tool-calling schema + call round-trip estimate"},
}

# Reclaimed context from an active compression fold (NEGATIVE tokens)
status["zones"]["compression_savings"] = {
    "tokens": -1840,
    "breakdown": {"note": "active compression fold (reclaimed tokens)"},
}
```

- `tool_protocol` is a **best-effort** charge for the provider-side schema + framing + call round-trips that never appear in the prompt text we control (see §10.1).
- `compression_savings` is **negative** precisely so the plain zone-sum total reflects the post-compression reality (see §10.2).

---

## 3. Reading the Numbers — Worked Examples

### "Why is my context nearly full?"

```python
status = discussion.get_context_status()
total = status["current_tokens"]
max_ctx = status["max_tokens"]

for name, zone in sorted(status["zones"].items(),
                         key=lambda kv: kv[1].get("tokens", 0),
                         reverse=True):
    pct = zone.get("tokens", 0) / total * 100 if total else 0
    print(f"{name:<20} {zone.get('tokens',0):>7} tokens  ({pct:5.1f}%)")
print(f"TOTAL {total}/{max_ctx}  ({status['percent']}%)")
```

This prints zones largest-first — the top line is your culprit. Common patterns:

- **`message_history` dominates** → consider `summarize_and_prune(max_tokens=...)`.
- **`artefacts` dominates** → `unload_artefact_from_data_zone(title)`.
- **`system_context.working_memory` dominates** → shrink episodic memory or disable deep memory pulling.

### "Is a specific artefact worth keeping loaded?"

```python
arts = status["zones"].get("artefacts", {})
for atype, info in arts.get("types", {}).items():
    print(f"{atype}: {info['count']} file(s), {info['tokens']} tokens")
```

To attribute an artefact *by name*, iterate the record directly:

```python
for art in discussion.artefacts.list(active_only=True):
    print(f"{art['title']:<40} {art.get('token_count', 0):>7} tokens")
```

### "How much is images costing me?"

```python
status["images"]
# {
#   "discussion_images": {"count": 3,   "tokens": 210},
#   "message_images":    {"count": 12,  "tokens": 76},
#   "total_images":      15,
#   "total_image_tokens":286
# }
```

This top-level summary is *additive* — it duplicates the relevant bits of `zones` in a flat layout so a UI can surface image usage without walking zone sub-dicts.

---

## 4. `images` — Flat Image Summary

| Field | Meaning |
|---|---|
| `discussion_images.count` | Number of active discussion-level images. |
| `discussion_images.tokens` | Their estimated token cost. |
| `message_images.count` | Total active images across rendered messages. |
| `message_images.tokens` | Their estimated token cost. |
| `total_images` | Sum of both counts. |
| `total_image_tokens` | Sum of both token costs. |

Sourced identically to `zones.discussion_images` and `zones.message_history.breakdown.image_tokens` — **do not double count** if you already consume those zones.

---

## 5. The Token Counting Contract

### Text tokens

All cached token counts go through `self.lollmsClient.count_tokens(text)`. Results are memoised per content hash in `discussion.metadata["_token_cache"]`:

```python
{"zone_system_prompt": {"hash": "…", "tokens": 812}, …}
```

When anything changes, the affected cache entry is recomputed on next call and the discussion is `touch()`-ed + `commit()`-ed so the cost survives reloads.

### Image tokens

`_image_tokens_for(img)` uses, in order:

1. `self.lollmsClient.count_image_tokens(img)` if the binding implements it.
2. A conservative heuristic of **1 token per 750 base64 chars** (`max(1, len(raw) // 750)`).

Bindings that need precise accounting (e.g. OpenAI, Claude, Gemini, Qwen-VL) override `count_image_tokens`; bindings without it (e.g. raw Ollama) fall back to the heuristic.

### Caching contract (important for callers)

If you call `get_context_status()` in a tight UI loop, it is **hook-safe**: on an unchanged discussion, it makes **zero** tokenizer calls and **zero** DB writes. Only when a hash changes does it call `count_tokens` and commit. If you suspect a stale number, force a recompute by mutating content (which changes the hash) or clearing `discussion.metadata["_token_cache"]`.

---

## 6. Per-message Inspection

You can inspect a single message without recomputing the whole discussion:

```python
for msg in discussion.get_branch(discussion.active_branch_id):
    print(f"{msg.id}  sender={msg.sender:<9} tokens={msg.tokens or 0:>5} "
          f"imgs={len(msg.get_active_images())} active={msg.tokens is not None}")
```

Two flags matter:

| Field | Meaning |
|---|---|
| `msg.tokens` | `None` / `-1` if never computed; otherwise the **text-only** token count for this message. |
| `msg.get_active_images()` | Active images attached to this message; their tokens are **not** in `msg.tokens`. |

If you need a single-message *full* cost, do not do it manually in production — `get_context_status()` is the sanctioned path because it persists the text-only count and layers image cost on top per the rule in §2.2.

---

## 7. Async / Large-Context Caution

`get_context_status()` is synchronous and, in the worst case, calls `count_tokens` once per uncached message. On a 10k-token discussion over a network binding (Ollama API tokenizer, remote OpenAI), the **first** call may take a noticeable fraction of a second. Subsequent calls are cached and effectively free.

Practical rules:

1. Call it **once per UI refresh**, not per message render.
2. On startup after a reload, expect one full recompute — that's the warm-up.
3. If you only need the aggregate (`current_tokens`, `percent`), still call it once; the per-zone data comes free.

---

## 8. Cheat Sheet

```python
s = discussion.get_context_status()

s["current_tokens"]                    # total tokens in context
s["max_tokens"]                        # budget
s["percent"]                           # % used

s["zones"]["system_context"]["tokens"]           # system block total
s["zones"]["system_context"]["breakdown"]        # per-zone attribution
s["zones"]["message_history"]["tokens"]          # conversation total
s["zones"]["message_history"]["breakdown"]       # text vs images
s["zones"].get("artefacts", {})                  # active artefacts
s["zones"].get("discussion_images", {})          # pinned images
s["images"]["total_image_tokens"]                # flat image summary
```

---

## 8. Model Override & Consolidated Category Breakdown

### 8.1 Overriding the model: the `model=` parameter

`get_context_status()` accepts an optional `model` argument so you can audit a
discussion against a **different** model/profile than the active one — without
switching the live model:

```python
# Audit against a named model profile:
status = discussion.get_context_status(model="my-big-profile")

# Or against a raw model name understood by the binding:
status = discussion.get_context_status(model="gpt-4o")
```

`model` may be either a **model-profile alias** declared in
`lollmsClient.llm_model_profiles_registry` or a **raw model name**. The alias is
resolved to its `model_name` (or its `forced_context_size`, if the profile pins
one) before the window is probed. When `model` is omitted, the active model is
used and its resolved window is cached onto `discussion.max_context_size`; an
explicit `model` override **never** mutates that active-model cache.

The resolved value is echoed back in the top-level `"model"` key, and the
context window used for `max_tokens` / `percent` reflects the requested model.

**Resolution order** (`_resolve_max_context_size`, first positive value wins):

1. A model profile's declared **`forced_context_size`** (when `model=` is supplied).
2. The host-provided **`discussion.max_context_size`** (active model only).
3. The binding's **`get_ctx_size(model_name)`** / `_get_ctx_size(model_name)` probe.
4. **`lollmsClient.default_ctx_size`**.
5. A conservative **`8192`** fallback.

This means the real context window is reported **even before the first
generation has run** — no manual priming of `max_context_size` is required.

### 8.2 `breakdown` — consolidated token attribution

While `zones` exposes the raw internal composition, the top-level **`breakdown`**
dict attributes tokens to the human-facing categories a UI cares about. All
values are integers (tokens):

| Category | What it counts |
|---|---|
| `system_prompt` | The base system prompt / persona instructions. |
| `skills` | Active artefacts of type `skill`. |
| `tools` | Active artefacts of type `tool`. |
| `files` | Every other active artefact type (file, code, document, note, image, presentation, …). |
| `workspace_tree` | The workspace directory-tree listing portion of the system context. |
| `images` | Discussion-level images + per-message active image tokens. |
| `history` | Text tokens of all messages along the active branch. |
| `memory` | Memory + working memory + deep memory + pruning summary blocks. |
| `data_zones` | `user_data_zone` + `discussion_data_zone` + `personality_data_zone` + `scratchpad`. |

```python
status = discussion.get_context_status()
bd = status["breakdown"]
print(f"system={bd['system_prompt']}  skills={bd['skills']}  tools={bd['tools']}")
print(f"files={bd['files']}  tree={bd['workspace_tree']}  images={bd['images']}")
print(f"history={bd['history']}  memory={bd['memory']}  zones={bd['data_zones']}")
```

> The categories are exhaustive relative to the reported zones: their sum tracks
> the total token usage minus the small per-message role-header overhead.

---

## 10. Native Tool-Schema Overhead & Compression

Beyond the per-zone attribution above, two derived figures can appear in the
status dict and in `breakdown`:

### 10.1 `native_tool_overhead`

With **Tier-A native tool calling**, the provider needs the full JSON schema of
every tool on **every** round — a cost that never shows up in the visible
prompt. `_estimate_native_tool_overhead(tools_schema=...)` estimates it from each
tool's name / description / parameter JSON plus a fixed structural cost
(`_NATIVE_TOOL_CALL_TOKENS ≈ 48` per call).

The estimate is folded into the `tools` bucket **and** surfaced separately as
`native_tool_overhead`, so a UI can distinguish "tool schemas" from "tool
results". Pass the active schema to measure exactly what the next request will
carry:

```python
status = discussion.get_context_status(native_tools_schema=tools)
print(status["native_tool_overhead"], status["breakdown"]["tools"])
```

### 10.2 `compression_savings`

When a compression marker is active, oversized history is represented by a
compact summary instead of the raw turns. `compression_savings` reports the
tokens reclaimed, so `current_tokens` reflects the *post-compression* reality
rather than the naive pre-fold size. The usage ratio that gates compression is
derived from the same status call, so reporting and compression always agree.

For the full mechanism — thresholds, strategies, chunked folding, markers, and
branch-aware invalidation — see **[CONTEXT_COMPRESSION.md](CONTEXT_COMPRESSION.md)**.

---

## 9. See Also

- **[CONTEXT_COMPRESSION.md](CONTEXT_COMPRESSION.md)** — the compression stack:
  `CompressionMixin`, markers, strategies, branch invalidation, auto-triggering,
  and how `native_tool_overhead` / `compression_savings` are produced.
- `src/lollms_client/lollms_discussion/_mixin_utils.py` → `UtilsMixin.get_context_status()` — the authoritative implementation.
- `src/lollms_client/lollms_discussion/_mixin_utils.py` → `UtilsMixin._image_tokens_for()` — image token estimation.
- `docs/IMAGE_TOKEN_ACCOUNTING.md` — image-token accounting rules per binding.
- `docs/CHAT_BOOLEAN_FLAGS.md` — flags that gate the zones surfaced here (`enable_memory`, `enable_artefacts`, etc.).
