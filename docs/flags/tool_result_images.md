
# Tool Result Images

Every tool can return image data — whether the model's active profile is
vision-capable or not, and without the tool having to know the chat loop's
internals.

This document explains the generalized image collector that funnels base64
image payloads from tool results into the agent's current user message.

## Summary

- **Any field name is honoured.** A tool may return an image under `images`,
  `image_b64`, `plot`, `frames`, `result_png`, `payload`, `output_image`, … — a
  deeply nested dict or a list of dicts — the collector walks the entire result
  dict and picks it up.
- **Two payload shapes are accepted.**
  - a **data URI**: `data:image/png;base64,iVBORw0KGgo…`
  - a **bare base64 blob**: the collector sniffs the magic header
    (`iVBORw0KGgo` ⇒ PNG, `/9j/` ⇒ JPEG, `R0lGOD` ⇒ GIF, `UklGR` ⇒ WebP,
    `Qk0` ⇒ BMP).
- **Deduped.** The same payload repeated across multiple fields or nested
  entries is injected once.
- **Capped.** At most `_MAX_TOOL_IMAGES_PER_RESULT` (= 12) images are injected
  per tool result.
- **Opt-out-safe for non-vision models.** If the active model has no vision
  capability, `inject_tool_images_for_vlm` returns `[]` — no image block is
  ever sent to a text-only model.

## How it works

The collector lives in
`src/lollms_client/lollms_chat_core.py`:

```python
from lollms_client.lollms_chat_core import inject_tool_images_for_vlm

blocks = inject_tool_images_for_vlm(tool_result_dict, lollms_client)
# blocks is a list of {"type": "image_url", "image_url": {"url": ...}} dicts.
```

Under the hood the chat loop calls it right after a successful tool execution
(`_mixin_chat.py`, in the active-tools path). The returned blocks are appended
to the running round's `round_images`, which are placed on the last user
message of the outgoing prompt as `image_url` content blocks — so the model
sees them **on the very next round**, not just as text.

### The detection rules

`inject_tool_images_for_vlm` walks the tool-result dict in this order:

1. **Recursive scan (any field).** `_iter_image_payloads()` descends into dicts
   and lists (depth ≤ 6, cycle-safe), yielding every string that is a data URI
   or a bare base64 blob with an image magic header.
2. **Explicit `image_media_types` hint.** If a `image_media_types` list exists
   and its length matches the number of collected images, it's used positionally
   to fill in the MIME type for payloads whose header is ambiguous.
3. **Legacy path fallback.** `image_filename` and `context_files` (existing
   fields) are still read from disk as a fallback for tools that reference a
   workspace file instead of carrying the bytes.

Deduplication uses the base64 payload itself, so a tool that returns the same
image in `images[0]` and in `meta.thumbnail_b64` sends it once.

## Writing a tool that returns an image

Any LCP tool can opt in with zero extra ceremony — just include the image in
its result dict under any field:

```python
def tool_make_chart(data):
    b64 = ...   # base64-encoded PNG bytes
    return {
        "success": True,
        "output": "chart built",
        "chart_b64": b64,          # ← collector finds it here
        "image_media_types": ["image/png"],
    }
```

Or with a data URI (also detected):

```python
def tool_make_chart2(data):
    return {
        "success": True,
        "chart": f"data:image/png;base64,{b64}",
    }
```

The model sees the chart as an actual image on the next round — no manual
`image_b64` plumbing required by the tool author.

## When images are *not* injected

- The active model has no vision capability (`has_vision_capability()` returns
  `False`). The collector returns `[]`; if the caller still wants a description,
  it must fall back to the VLM-query tools (see `docs/tools/look_at_image.md`).
- A payload is larger than the scan cap (`_MAX_BASE64_IMAGE_SCAN_CHARS`) or the
  per-result count cap (`_MAX_TOOL_IMAGES_PER_RESULT`).
- The value is a string field that is not a data URI and does not decode to a
  recognised image magic header (e.g. a plain text field, or an unrelated base64
  blob).
- The tool result had `success=False` — the chat loop only injects on the
  success branch (an error envelope is passed to the model as text and never
  triggers an image injection).

## Related

- [`docs/tools/look_at_image.md`](../tools/look_at_image.md) — the canonical
  "look at image file" tool that returns a base64 image payload directly.
- [`docs/flags/enable_image_generation.md`](enable_image_generation.md) —
  generating images (TTI).
- [`docs/flags/enable_image_editing.md`](enable_image_editing.md) — editing
  images (TTI).
- `examples/simple/visual_plot_enhance_loop.py` — a full plot → look → enhance
  example using this loop.
