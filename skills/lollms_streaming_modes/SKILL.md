---
name: Lollms Streaming Modes (EventMode)
description: The four EventMode streaming contracts — how to pick one and build a renderer that branches on has_tags/has_callbacks/has_thought_tags/has_thought_events/is_silent and MSG_TYPE_CHUNK meta flags.
author: ParisNeo
version: 1.0.0
category: lollms_client/conversation
tags: [lollms_client, streaming, event_mode, renderer, callbacks, processing_tags, msg_type]
visibility: loadable
modifiable: true
---

# Lollms Streaming Modes (EventMode)

**When to use this skill**
- You are writing a host-app renderer (UI, CLI, logger) and need to know
  exactly what events arrive for a given `event_mode`.
- Progress / tool / artefact events do not appear, or appear twice.
- You need to strip processing markup, or render dedicated event panels.

Source of truth: `src/lollms_client/lollms_types.py` (`EventMode`, `MSG_TYPE`,
every `meta` shape). Full contract: `docs/STREAMING_MODES.md`.

---

## 1. The four modes

| Mode | Value | Tags in CHUNK | Dedicated callbacks | `MSG_TYPE_CHUNK` carries | Other events |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `PROCESSING_TAG_MODE` (default) | 0 | YES | no | answer text + inline processing/think tags | none |
| `FULL_CALLBACK_MODE` | 1 | no | YES | plain answer text only | dedicated events with `meta` |
| `MIXED_MODE` | 2 | YES | YES | tags AND answer text | dedicated events (both channels) |
| `SILENT_MODE` | 3 | no | no | plain answer text only | none (all telemetry off) |

`MSG_TYPE_CHUNK` is the **only** event guaranteed in every mode. All other
`MSG_TYPE_*` events are callback-mode-only (`FULL_CALLBACK_MODE` /
`MIXED_MODE`) and are suppressed in `SILENT_MODE`.

---

## 2. Branch on properties, never on integers

`EventMode` exposes boolean properties — the supported way to adapt a renderer:

| Property | True for | Use it to decide |
| :--- | :--- | :--- |
| `has_tags` | `PROCESSING_TAG_MODE`, `MIXED_MODE` | parse/strip processing and think tags in `MSG_TYPE_CHUNK` |
| `has_callbacks` | `FULL_CALLBACK_MODE`, `MIXED_MODE` | render dedicated `MSG_TYPE_*` events |
| `has_thought_tags` | `PROCESSING_TAG_MODE`, `MIXED_MODE` | think-tags appear inline in `MSG_TYPE_CHUNK` |
| `has_thought_events` | `FULL_CALLBACK_MODE`, `MIXED_MODE` | `MSG_TYPE_THOUGHT_CHUNK` events are emitted |
| `is_silent` | `SILENT_MODE` | skip all progress UI |

Normalize the user-supplied mode once at the edge of the app with
`normalize_event_mode(value)` — accepts an `EventMode`, its integer value, or a
string (`"full"`, `"mixed"`, `"silent"`, `"processing"`, ...).

---

## 3. `MSG_TYPE_CHUNK` meta flags

| Flag | Meaning |
| :--- | :--- |
| `was_processed: True` | machinery text in a tag-mode stream (processing tag, status line, symbol note) — **never** answer text |
| `live_artifact_chunk: True` | a fragment of an artifact body being streamed during build |
| `live_tool_chunk: True` | a fragment of a raw tool-call tag being streamed (not for display) |
| `tool_progress: True` | intermediate output from a long-running tool |
| `event_type: "..."` | sub-classification of a processed chunk (`artifact_start`, `artifact_chunk`, `symbol_detected`, ...) |

---

## 4. Dedicated events (callback modes)

| Event | When | Key `meta` |
| :--- | :--- | :--- |
| `MSG_TYPE_THOUGHT_CHUNK` | model emits a thought | — (text is the thought) |
| `MSG_TYPE_TOOL_START` | tool execution begins | `tool_name`, `parameters` |
| `MSG_TYPE_TOOL_END` | tool execution ends | `tool_name`, `success`, `output`, `error` |
| `MSG_TYPE_ARTEFACT_BUILD_START` | artifact being built/patched | `title`, `art_type`, `language`, `is_patch`, `operation` |
| `MSG_TYPE_ARTEFACT_BUILD_END` | artifact complete | `title`, `success`, `operation`, `line_count`, `size_chars`, ... |
| `MSG_TYPE_ARTEFACT_SYMBOL_DETECTED` | structural symbol found | `title`, `symbol_type`, `symbol_name`, `line`, `detail` |
| `MSG_TYPE_CONTEXT_UPDATE` | file visibility changed | `action` (unlock/lock/hide), `files`, `status` |
| `MSG_TYPE_ROUND_START` / `_END` | agentic round lifecycle | `round_id`, `max_rounds` / `status` |
| `MSG_TYPE_WORKER_SPAWN_START` / `_END` | orchestrator to worker lifecycle | `round_id`, `task`, `success`, `report_digest`, ... |
| `MSG_TYPE_ARTEFACT_CHUNK` / `_DONE` | raw artifact content on a separate stream | `title`, `content`/`chunk`, `art_type`, `is_patch` |

Callback events are telemetry: they never enter the message content or virtual
history, and are suppressed entirely in `SILENT_MODE`.

---

## 5. Tool-progress routing

A long-running tool calls `ToolContext.emit_progress(text, meta)`. The runtime
routes the output by active mode:

| EventMode | Emitted as | `meta` |
| :--- | :--- | :--- |
| `PROCESSING_TAG_MODE` | `MSG_TYPE_CHUNK` | `{"tool_progress": True, "was_processed": True, ...}` |
| `FULL_CALLBACK_MODE` | `MSG_TYPE_INFO` | `{"tool_progress": True, ...}` |
| `MIXED_MODE` | both of the above | as above |
| `SILENT_MODE` | nothing | — |

If the streaming callback returns `False` during progress, the tool receives the
cancellation signal and should abort cooperatively.

---

## 6. Renderer skeleton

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
```

Swap `event_mode` to validate each branch — the final reply text is identical in
every mode; only the *channel* changes.

---

## 7. Invariants

1. The final answer is always delivered as `MSG_TYPE_CHUNK` (and in the returned
   string), regardless of mode.
2. `MSG_TYPE_CHUNK` is the only event guaranteed in all modes.
3. `was_processed=True` marks non-answer chunks in tag modes — it never appears
   on answer text.
4. Tags and callbacks are exclusive in pure modes, both in `MIXED_MODE`. Use
   `has_tags` / `has_callbacks` to know which channel(s) will be fed.
5. Callback events never enter message content or virtual history, and are
   suppressed in `SILENT_MODE`.
6. Never raise from the callback; returning `False` requests cancellation.

---

## Deep References

- `docs/STREAMING_MODES.md` — the full per-mode contract, event catalogue and
  renderer skeleton.
- `src/lollms_client/lollms_types.py` — `EventMode`, `MSG_TYPE`, every `meta`
  shape.
- `docs/TOOLCALLING_FORMAT.md` section 8 — tool lifecycle events.
