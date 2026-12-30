
# `tool_look_at_image`

Attaches an image file's pixels to the agent's next context so the model can
look at it directly.

This is the canonical "look at image" tool: unlike the VLM-query tools
(`tool_inspect_image`, `tool_vlm_query`), which send the image to a *separate*
VLM and return only a text description, `tool_look_at_image` returns the image
**itself** as a base64 payload in the tool result. The chat loop's generic
collector (`inject_tool_images_for_vlm`) turns that payload into an actual
`image_url` content block attached to the agent's current user message, so the
vision-capable model sees the real pixels on the very next round.

## Location

`src/lollms_client/tools_bindings/lcp/default_tools/vlm_query/TOOLS.py`

Part of the **VLM Vision Query** LCP tool library (same library that provides
`tool_inspect_image` and `tool_vlm_query`).

## Signature

```python
def tool_look_at_image(
    image_path: str,
    question: str = "",
    env: Optional[Any] = None,
) -> Dict[str, Any]:
```

## Parameters

| name | type | default | description |
|------|------|---------|-------------|
| `image_path` | `str` | — | Workspace-relative or absolute path to the image file. |
| `question` | `str` | `""` | Optional question to answer about the image (only used for the non-vision VLM fallback). |
| `env` | `Any` | `None` | The LCP env object (injected by the framework; carries `client` and `workspace_path`). |

## Return shape

### Vision-capable model (native vision)

```python
{
    "success": True,
    "image_path": "<abs path>",
    "image_b64":  "<base64 payload>",          # ← the image itself
    "images":     ["<base64 payload>"],         # ← same payload, for legacy callers
    "image_media_types": ["image/png"],
    "output": "Image '<name>' attached: examine it directly in your next step.",
    "prompt_injection": "[LOOK_AT_IMAGE] … look at it directly …",
}
```

The `image_b64` / `images` / `image_media_types` fields are exactly what the
generic collector discovers — the pixels end up as an `image_url` block on the
user's message in the next round.

### Non-vision model (VLM fallback)

If `client.has_vision_capability()` is `False`, the tool delegates to
`tool_inspect_image` (which sends the image to a VLM and returns a text
description), and marks the result:

```python
{
    "success": True,
    "attached_via": "vlm_text_fallback",
    "output": "a text description from the VLM",
    ...
}
```

### Failure

```python
{"success": False, "error": "Image file not found: '<path>'."}
```

## How to use it

Ask the model to look at a file:

```
Look at `plots/revenue.png` with `tool_look_at_image` and tell me
whether the axis labels are clipped.
```

The model emits the tool call, the tool reads the file, returns the base64
payload, the chat's collector injects an `image_url` block on the next prompt,
and the model answers from the pixels.

### When to use it vs. the VLM-query tools

| Tool | What it does | When to use |
|------|--------------|-------------|
| `tool_look_at_image` | Returns the pixels to the **active** model | Active model has vision (`VISION_ENABLED=true`) |
| `tool_inspect_image` / `tool_vlm_query` | Sends the image to a **separate VLM** and returns text | Active model is text-only, or you want a second opinion |

`tool_look_at_image` automatically falls back to `tool_inspect_image` when the
active model has no vision — so it's a safe single entry point from the model's
point of view.

## Related

- [`docs/flags/tool_result_images.md`](../flags/tool_result_images.md) — the
  generic image-collection mechanism this tool relies on.
- `examples/simple/visual_plot_enhance_loop.py` — full loop: plot → look →
  enhance.
- `test/test_tool_look_at_image.py` — tests covering both the attachment path
  and the fallback path.
