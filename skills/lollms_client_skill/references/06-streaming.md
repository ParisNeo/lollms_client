
# 06 — Streaming, EventMode and warm-up events

## Two streaming APIs

| API | Where | Notes |
|---|---|---|
| `streaming_callback` | `generate_text`, `generate_from_messages` | low-level, simple |
| `EventMode` | `domain.chat` / `discussion.chat` | structured event contract for UIs |

## `EventMode` — the four contracts

`EventMode` selects how streamed output is delivered to the renderer:

- **`FULL_CALLBACK_MODE`** — every event (text, thoughts, tool events, warm-up
  stages) is delivered to the callback as a typed message.
- **`PROCESSING_TAG_MODE`** — events are rendered as processed tag blocks inside
  the message stream.
- **`MIXED_MODE`** — both, for UIs that want duplicates of types they render
  specially.
- **`SILENT_MODE`** — nothing is streamed; only the final message is available.

Pick `FULL_CALLBACK_MODE` when you have a UI-driven renderer, `PROCESSING_TAG_MODE`
when the model's own text output should carry the progress information,
`SILENT_MODE` for batch jobs.

## Callback shape

```python
from lollms_client import MSG_TYPE

def renderer(text: str, msg_type: MSG_TYPE, meta: dict) -> None:
    if msg_type == MSG_TYPE.MSG_TYPE_CHUNK:
        print(text, end="", flush=True)
    elif msg_type == MSG_TYPE.MSG_TYPE_TOOL_CALL:
        ...
    elif msg_type == MSG_TYPE.MSG_TYPE_TOOL_RESULT:
        ...
    elif msg_type == MSG_TYPE.MSG_TYPE_WARMUP:
        ...
```

`meta` carries context: `event_type`, `was_processed`, tool name, stage name,
artefact id, etc. Always read `meta.get(...)` defensively — keys differ per
event class.

## Warm-up events

Before the first token, `chat()` narrates its preparation phases. Stages, in
order:

1. `memory` — memory retrieval
2. `rag` — RAG retrieval
3. `web_search` — web search
4. `context` — context assembly
5. `tools` — tool admission / advertisement
6. `prompt` — prompt build
7. `compression` — compression decision
8. `model` — model / binding resolution
9. `first_token` — first token emitted

Routing by mode:

| Mode | Delivery |
|---|---|
| `FULL_CALLBACK_MODE` | `MSG_TYPE_WARMUP` event |
| `PROCESSING_TAG_MODE` | processed `MSG_TYPE_CHUNK` with `was_processed=True`, `event_type="warmup"` |
| `MIXED_MODE` | both |
| `SILENT_MODE` | nothing |

Warm-up is set at loop start and cleared by `first_token` or the turn end, so a
renderer can show a single progress spinner until content arrives.

## Building a renderer — minimal skeleton

```python
from lollms_client import MSG_TYPE

class ToolPanel:
    def __init__(self):
        self.lines = []
    def append_line(self, line: str) -> None:
        self.lines.append(line)
    def finish(self, output: str, success: bool) -> None:
        print(f"[tool {'ok' if success else 'FAIL'}] {output[:120]}")

def renderer(text: str, msg_type: MSG_TYPE, meta: dict) -> None:
    if msg_type == MSG_TYPE.MSG_TYPE_CHUNK:
        print(text, end="", flush=True)
    elif msg_type == MSG_TYPE.MSG_TYPE_WARMUP:
        print(f"\n… preparing: {meta.get('stage')}", flush=True)
    elif msg_type == MSG_TYPE.MSG_TYPE_TOOL_CALL:
        print(f"\n→ {meta.get('tool_name')}", flush=True)
    elif msg_type == MSG_TYPE.MSG_TYPE_TOOL_RESULT:
        print(f"\n← {meta.get('success')}", flush=True)
```

## Simple streaming with `generate_text`

```python
def on_chunk(chunk, msg_type=None):
    print(chunk, end="", flush=True)
    return True          # return True to keep streaming

client.generate_text("Count 1..5.", n_predict=128, streaming_callback=on_chunk)
```

## Gotchas

- `streaming_callback` returning `False` cancels the stream.
- In `PROCESSING_TAG_MODE`, `was_processed=True` chunks are UI metadata — do not
  treat them as model content you would re-inject into history.
- A stream that ends without `<done/>` in agentic mode is corrected, not closed
  — see `11-agentic-and-workflows.md`.

## Deep References

- `docs/STREAMING_MODES.md`
- `src/lollms_client/lollms_types.py` (`MSG_TYPE`, `WARMUP_STAGES`)
- `src/lollms_client/lollms_discussion/_mixin_chat.py` (warm-up gateway)
