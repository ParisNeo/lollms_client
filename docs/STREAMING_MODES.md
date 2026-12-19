# Streaming Modes (EventMode) — Renderer Contract

LollmsClient can report execution progress to a host application in four modes,
selected per call via the `event_mode` parameter. This document defines exactly
what a custom renderer receives in each mode, so apps can build their own UIs
(text-only chat, styled event panels, hybrid, or headless).

**Source of truth**: `src/lollms_client/lollms_types.py` — `EventMode`,
`MSG_TYPE`, and the `meta` shapes of every event.

---

## 1. The four modes at a glance

| Mode | Value | Tags in CHUNK | Dedicated callbacks | `MSG_TYPE_CHUNK` carries | Other events |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `PROCESSING_TAG_MODE` (default) | 0 | YES | no | Answer text **and** inline processing / think tags | none |
| `FULL_CALLBACK_MODE` | 1 | no | YES | Plain answer text only (no tags) | Dedicated events with structured `meta` |
| `MIXED_MODE` | 2 | YES | YES | Tags **and** answer text | Dedicated events (both channels fed) |
| `SILENT_MODE` | 3 | no | no | Plain answer text only | none (all telemetry suppressed) |

### 1.1 What each mode means for a renderer

- **`PROCESSING_TAG_MODE`** — one channel only: `MSG_TYPE_CHUNK`.
  The framework injects processing markup directly into the text stream:
  - a `processing` XML block wraps execution status (tool lifecycle, artifact
    build status, symbol detections, context actions);
  - a `think` XML block wraps the model's reasoning.
  Your renderer must **parse or strip** these tags before displaying the answer.
  Chunks carrying machinery text have `meta["was_processed"] = True`.

- **`FULL_CALLBACK_MODE`** — `MSG_TYPE_CHUNK` carries only the plain answer text
  (no tags). All progress arrives as separate `MSG_TYPE_*` events with structured
  `meta` (see section 2). Build one panel per event type.

- **`MIXED_MODE`** — both channels are fed: tag-laden chunks **and** dedicated
  events. Useful when migrating an existing tag-parsing UI while adding panels.
  Do not render a piece of information twice (e.g. ignore `was_processed` chunks
  if you already render the structured event).

- **`SILENT_MODE`** — only the final answer text is streamed as `MSG_TYPE_CHUNK`.
  No tags, no callbacks. Use for headless / batch / background runs.

---

## 2. Event catalogue

`MSG_TYPE_CHUNK` is the **only** event guaranteed in every mode. All other event
types are callback-mode-only (`FULL_CALLBACK_MODE` / `MIXED_MODE`).

### 2.1 Chunk metadata flags

`MSG_TYPE_CHUNK` chunks can carry flags in `meta`:

| Flag | Meaning |
| :--- | :--- |
| `was_processed: True` | Machinery text in a tag-mode stream (processing tag, status line, symbol note). **Never** answer text. |
| `live_artifact_chunk: True` | A fragment of an artifact body being streamed during build. `artifact_title` / `artifact_lang` / `is_patch` / `operation` accompany it. |
| `live_tool_chunk: True` | A fragment of a raw tool-call tag being streamed (not for display). |
| `tool_progress: True` | Intermediate output from a long-running tool (see section 4). |
| `event_type: "..."` | Sub-classification of a processed chunk (`artifact_start`, `artifact_chunk`, `artifact_complete`, `symbol_detected`, `artifact_mode_switch`, ...). |

### 2.2 Dedicated events (callback modes)

Full `meta` shapes are documented inline in `lollms_types.py`. Summary:

| Event | When | Key `meta` |
| :--- | :--- | :--- |
| `MSG_TYPE_THOUGHT_CHUNK` | model emits a thought | — (text is the thought) |
| `MSG_TYPE_TOOL_START` | tool execution begins | `tool_name`, `parameters` |
| `MSG_TYPE_TOOL_END` | tool execution ends | `tool_name`, `success`, `output`, `error` |
| `MSG_TYPE_ARTEFACT_BUILD_START` | artifact being built/patched | `title`, `art_type`, `language`, `is_patch`, `operation`, `stream_complete` |
| `MSG_TYPE_ARTEFACT_BUILD_END` | artifact complete | `title`, `version`, `success`, `is_patch`, `operation`, `line_count`, `size_chars`, `disk_saved`, ... |
| `MSG_TYPE_ARTEFACT_SYMBOL_DETECTED` | a structural symbol (class/function/section) found | `title`, `symbol_type`, `symbol_name`, `line`, `detail` |
| `MSG_TYPE_CONTEXT_UPDATE` | file visibility changed | `action` (unlock/lock/hide), `files`, `status` |
| `MSG_TYPE_SCRATCHPAD_UPDATE` | scratchpad updated/cleared | `action`, `message` |
| `MSG_TYPE_ROUND_START` | agentic round begins | `round_id`, `max_rounds` |
| `MSG_TYPE_ROUND_END` | round terminal outcome | `round_id`, `status` |
| `MSG_TYPE_WORKER_SPAWN_START` / `_END` | orchestrator to worker sub-agent lifecycle | `round_id`, `task`, `success`, `report_digest`, ... |
| `MSG_TYPE_ARTEFACT_CHUNK` / `_DONE` | raw artifact content on a separate stream | `title`, `content`/`chunk`, `art_type`, `is_patch` |
| `MSG_TYPE_NOTE_CHUNK` / `_DONE`, `MSG_TYPE_SKILL_CHUNK` / `_DONE`, `MSG_TYPE_WIDGET_CHUNK` / `_DONE` | raw content of note / skill / widget blocks | see `lollms_types.py` |
| `MSG_TYPE_INFO` | progress / tool output (callback mode) | `tool_progress: True` etc. |

> **Callback events are telemetry**: they never enter the message content or the
> virtual history, and are suppressed in `SILENT_MODE`.

---

## 3. Feature properties — branch on these, not on integers

`EventMode` exposes boolean properties so renderers stay version-proof:

| Property | True for | Use it to decide |
| :--- | :--- | :--- |
| `has_tags` | `PROCESSING_TAG_MODE`, `MIXED_MODE` | parse/strip processing and think tags in `MSG_TYPE_CHUNK` |
| `has_callbacks` | `FULL_CALLBACK_MODE`, `MIXED_MODE` | render dedicated `MSG_TYPE_*` events |
| `has_thought_tags` | `PROCESSING_TAG_MODE`, `MIXED_MODE` | think-tags appear inline in `MSG_TYPE_CHUNK` |
| `has_thought_events` | `FULL_CALLBACK_MODE`, `MIXED_MODE` | `MSG_TYPE_THOUGHT_CHUNK` events are emitted |
| `is_silent` | `SILENT_MODE` | skip all progress UI |

```python
if event_mode.has_thought_events:
    # render MSG_TYPE_THOUGHT_CHUNK into a "thinking" panel
if event_mode.has_thought_tags:
    # parse inline think-tags out of MSG_TYPE_CHUNK before showing the answer
```

### 3.1 Normalizing the mode argument

`normalize_event_mode(value)` accepts an `EventMode`, its integer value, or a
string (`"full"`, `"mixed"`, `"silent"`, `"processing"`, ...) and returns the
canonical enum. Call it once at the edge of your app.

---

## 4. Tool-progress channel

A long-running tool calls `ToolContext.emit_progress(text, meta)`. The runtime
routes the output by active mode:

| EventMode | Emitted as | `meta` |
| :--- | :--- | :--- |
| `PROCESSING_TAG_MODE` | `MSG_TYPE_CHUNK` | `{"tool_progress": True, "was_processed": True, "stream": ...}` |
| `FULL_CALLBACK_MODE` | `MSG_TYPE_INFO` | `{"tool_progress": True, "stream": ...}` |
| `MIXED_MODE` | both of the above | as above |
| `SILENT_MODE` | nothing | — |

**Cancellation**: if the streaming callback returns `False` during progress, the
tool receives that signal and should abort cooperatively.

---

## 5. Choosing a mode

| Your app wants... | Use |
| :--- | :--- |
| Simple text chat, minimal code | `PROCESSING_TAG_MODE` (strip or display tags) |
| Separate styled panels per tool / artifact / round | `FULL_CALLBACK_MODE` |
| Rich events **and** legacy tag stream | `MIXED_MODE` |
| Headless / batch / no UI noise | `SILENT_MODE` |

### 5.1 Minimal renderer skeleton

```python
from lollms_client.lollms_types import EventMode, MSG_TYPE, normalize_event_mode

event_mode = normalize_event_mode(user_choice)   # enum, int, or str

def renderer(text: str, msg_type: MSG_TYPE, meta: dict) -> None:
    if msg_type == MSG_TYPE.MSG_TYPE_CHUNK:
        if meta.get("was_processed"):
            return                      # machinery text in a tag-mode stream
        if meta.get("live_artifact_chunk"):
            artifact_pane.append(meta.get("artifact_title", "artifact"), text)
            return
        answer_pane.append(text)
        return

    if event_mode.has_callbacks:
        if msg_type == MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK:
            think_pane.append(text)
        elif msg_type == MSG_TYPE.MSG_TYPE_TOOL_START:
            tools.show_start(meta["tool_name"], meta.get("parameters", {}))
        elif msg_type == MSG_TYPE.MSG_TYPE_TOOL_END:
            tools.show_end(meta["tool_name"], meta.get("success"), meta.get("output"))
        elif msg_type == MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START:
            artifacts.open(meta["title"], meta.get("operation"), meta.get("is_patch"))
        elif msg_type == MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END:
            artifacts.close(meta["title"], meta.get("success"))
        # ... and any other MSG_TYPE events you care about
```

### 5.2 Testing a renderer against a mode

```python
from lollms_client import LollmsClient
from lollms_client.lollms_types import EventMode

client = LollmsClient("ollama", "llama3")
reply = client.generate(
    "Create a small Python file.",
    stream_callback=renderer,
    event_mode=EventMode.FULL_CALLBACK_MODE,
)
```

Swap the mode to validate each branch. The final `reply` text is identical in
every mode — only the *channel* changes.

---

## 6. Invariants

1. **The final answer is always delivered** — as `MSG_TYPE_CHUNK` (and in the
   returned string), regardless of mode.
2. **`MSG_TYPE_CHUNK` is the only event guaranteed in all modes.** Every other
   type is callback-mode-only (`FULL_CALLBACK_MODE` / `MIXED_MODE`).
3. **`was_processed=True` marks non-answer chunks** in tag modes — it never
   appears on answer text.
4. **Tags and callbacks are exclusive in pure modes, both in `MIXED_MODE`.**
   Use `has_tags` / `has_callbacks` to know which channel(s) will be fed.
5. **Callback events never enter the message content or virtual history**, and
   are suppressed entirely in `SILENT_MODE`.
6. **Never raise from the callback**; returning `False` requests cancellation.

---

## 7. Related documentation

- `docs/TOOLCALLING_FORMAT.md` section 8 — tool lifecycle events and
  tool-progress streaming.
- `src/lollms_client/lollms_types.py` — `EventMode`, `MSG_TYPE`, and every
  `meta` shape.
- `docs/AGENT_INTROSPECTION.md` — what the agent can inspect about itself.