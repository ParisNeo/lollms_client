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
| `event_type: "..."` | Sub-classification of a processed chunk (`artifact_start`, `artifact_chunk`, `artifact_complete`, `symbol_detected`, `artifact_mode_switch`, `warmup`, ...). |
| `warmup: True` | Mirrors a `MSG_TYPE_WARMUP` stage as a processed chunk (tag modes only). Accompanied by `stage`, `status`, `round_id`, `elapsed_s`. The chunk text is a self-contained `<warmup …>label</warmup>` tag (see §2.1.1). |

### 2.1.1 Warm-up narration (pre-first-token)

A model load or long prefill can leave an app with no visible activity between
"send" and the first streamed token. The framework narrates that window with
`MSG_TYPE_WARMUP` events, one per preparation stage:

| Stage | What is happening |
| :--- | :--- |
| `memory` | memory hydration / decay / budget enforcement |
| `rag` | document retrieval pre-hydration |
| `web_search` | web search pre-hydration |
| `context` | artifact / data-zone / memory context gathering |
| `tools` | tool resolution and toolset mounting |
| `prompt` | system-prompt assembly |
| `compression` | pre-generation history fold (slow, runs right before the call) |
| `model` | all client prep done — waiting on the model (load / prefill) |
| `first_token` | first token received (`status="ready"`, `detail="(N.Ns)"`) |

Each stage emits `status="start"` and `status="done"`. The `model` stage is
closed by `first_token` when a token arrives, or by `status="done"` if the
generation ends without producing any text (empty answer / error) so a progress
UI never stays stuck.

Routing by mode (handled by the single `_emit_warmup` gateway):

| Mode | What the renderer receives |
| :--- | :--- |
| `FULL_CALLBACK_MODE` | `MSG_TYPE_WARMUP` event, `text` = human label, `meta` = stage dict |
| `MIXED_MODE` | `MSG_TYPE_WARMUP` event **and** a processed chunk carrying the `<warmup>` tag (`event_type="warmup"`) |
| `PROCESSING_TAG_MODE` | only the processed chunk carrying the `<warmup>` tag (`was_processed=True`, `event_type="warmup"`) |
| `SILENT_MODE` | nothing |

`MSG_TYPE_WARMUP` is telemetry: it never enters the answer text (the optional
chunk mirror is stripped by `format_user_view`) nor `virtual_history`. Renderers
must tolerate unknown `stage` values.

#### The inline `<warmup>` tag (tag modes)

In `PROCESSING_TAG_MODE` the app only reads the text stream, so the narration
line is wrapped in a **dedicated `<warmup>` tag** instead of being pushed as raw
text. The tag is a self-contained line: attributes carry the structured fields,
the body carries the human-readable label.

```xml
<warmup stage="rag" status="done" round_id="1" elapsed_s="1.204" detail="(3 source(s))">Searching your documents… (3 source(s))</warmup>
```

| Attribute | Meaning |
| :--- | :--- |
| `stage` | stage id (`memory`, `rag`, `web_search`, `context`, `tools`, `prompt`, `compression`, `model`, `first_token`, ...) |
| `status` | `start` \| `done` \| `ready` |
| `round_id` | agentic round the stage belongs to (omitted before the loop) |
| `progress` | optional 0.0–1.0 hint (omitted when the emitter supplied none) |
| `elapsed_s` | seconds since the turn started preparing (omitted when 0) |
| `detail` | optional human-readable suffix (omitted when empty) |

Tag contract:

- The tag always occupies **its own line** (a trailing `\n` is emitted) so a line
  parser can match it without splitting answer text.
- Attribute values and the body are XML-escaped (`&amp;`, `&quot;`, `&lt;`…);
  unescape them before display.
- The body is the **already-composed human label** (stage message + detail), so
  a renderer that shows only the body needs no stage mapping.
- The chunk that carries the tag also has `meta["was_processed"]=True`,
  `meta["event_type"]="warmup"` and `meta["warmup"]=True`; a tag parser and a
  meta-driven renderer are both valid.
- The tag never survives into the stored message: `format_user_view` strips
  `<warmup …>…</warmup>` (and any orphan opener/closer) from `ai_msg.content`.
- In `MIXED_MODE` the tag line accompanies the `MSG_TYPE_WARMUP` event — render
  **one** of the two channels, never both.

```python
WARMUP_TAG_RE = re.compile(r"<warmup\b([^>]*)>(.*?)</warmup>", re.DOTALL | re.IGNORECASE)

def on_chunk(text: str, msg_type, meta: dict) -> None:
    if meta.get("event_type") == "warmup":
        label = html.unescape(text.strip())          # tag line, machine-readable
        bar.set_label(label)
        return
    answer_pane.append(text)
```

#### Full `meta` shape

```jsonc
{
  "stage":         "rag",        // memory|rag|web_search|context|tools|prompt|compression|model|first_token
  "status":        "done",       // "start" | "done" | "ready"
  "detail":        "(3 source(s))",  // optional human-readable suffix (counts, round, duration)
  "round_id":      1,            // agentic round this stage belongs to (null before the loop)
  "progress":      null,         // optional 0.0–1.0 hint for a determinate bar
  "elapsed_s":     1.204,        // seconds since the turn started preparing
  "was_processed": true          // mirrors the chunk flag for tag-mode renderers
}
```

The processed-chunk mirror (`MSG_TYPE_CHUNK`) carries the same keys **plus**
`"event_type": "warmup"`. Its `text` is the human label (with detail appended)
followed by a newline.

#### Gateway & wiring

There is exactly **one** emitter — the module-level gateway
`_emit_warmup(callback, event_mode, stage, status, detail, round_id, progress, elapsed_s, default_message)`
in `lollms_discussion/_mixin_chat.py`. Inside `chat()` it is wrapped in a
chat-local closure `_warmup(stage, status="start", detail="", progress=None)`
that fills in `round_id` and `elapsed_s` automatically. Both return the
callback's keep-going decision (`False` requests cancellation) and never raise.

| Stage | Emitted at |
| :--- | :--- |
| `memory` | around the memory block at the top of `chat()` (hydrate-once, delta hydration, decay, budget) |
| `rag` | around the `prehydrate_rag` retrieval block |
| `web_search` | around the `internet_search` pre-hydration block |
| `context` | around artifact / workshop / memory / data-zone context gathering |
| `tools` | around `_resolve_active_tools` and the toolset mounting block |
| `prompt` | around system-prompt assembly, just before the round loop |
| `compression` | around `_maybe_fold_virtual_history_in_place` (the pre-generation fold, inside the round, right before the call) |
| `model` | immediately before `generate_from_messages(...)`, with `detail=f"round {N}"` |
| `first_token` | inside the streaming relay at the TTFT point, `status="ready"`, `detail="(N.Ns)"` |

**Pairing guarantee.** `_warmup_model_pending` is set when the `model` stage
starts and is cleared by exactly one of three endings: `first_token` (`ready`),
a completed generation that produced no token (`done`), or a generation
exception (`done`, detail `"(generation error)"`). Every other stage emits a
balanced `start`/`done` pair on the linear path.

#### Renderer recipe (progress bar)

```python
from lollms_client.lollms_types import EventMode, MSG_TYPE

STAGE_ORDER = ["memory", "rag", "web_search", "context", "tools",
               "prompt", "compression", "model", "first_token"]

def renderer(text: str, msg_type: MSG_TYPE, meta: dict) -> None:
    if msg_type == MSG_TYPE.MSG_TYPE_WARMUP or meta.get("event_type") == "warmup":
        stage, status = meta.get("stage", ""), meta.get("status", "")
        if stage == "first_token":
            bar.complete()                      # model is answering now
            return
        if status == "start":
            bar.set_label(text)                 # human label, e.g. "Searching your documents…"
            if stage in STAGE_ORDER:
                bar.set_progress(STAGE_ORDER.index(stage) / len(STAGE_ORDER))
        elif status == "done" and stage != "model":
            bar.advance()
        return
    # ... normal answer / tool / artifact handling
```

> The same handler serves both channels, so a renderer written against
> `FULL_CALLBACK_MODE` also works unchanged in `PROCESSING_TAG_MODE` — just
> match on `meta.get("event_type") == "warmup"` as well.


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
| `MSG_TYPE_WARMUP` | a pre-first-token preparation stage began / ended / the turn is waiting for the model | `stage` (`memory`/`rag`/`web_search`/`context`/`tools`/`prompt`/`compression`/`model`/`first_token`), `status` (`start`/`done`/`waiting`/`ready`), `detail`, `round_id`, `elapsed_s` — tag modes get the same data as an inline `<warmup>` tag (§2.1.1) |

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

## 4. Tool-progress channel (live tool output)

A long-running tool calls `ToolContext.emit_progress(text, meta)` — **once per
output line** (plus a heartbeat line and a stdout replay on completion; see
`tools_bindings/lcp/default_tools/execute_python/TOOLS.py`). The runtime routes
each call by active mode:

| EventMode | Emitted as | `meta` |
| :--- | :--- | :--- |
| `PROCESSING_TAG_MODE` | `MSG_TYPE_CHUNK` | `{"tool_progress": True, "was_processed": True, "stream": "stdout"|"stderr"|"status"}` |
| `FULL_CALLBACK_MODE` | `MSG_TYPE_INFO` | `{"tool_progress": True, "stream": ...}` |
| `MIXED_MODE` | both of the above | as above |
| `SILENT_MODE` | nothing | — |

### 4.1 The tag-mode tool block only opens with ONE status line

In `PROCESSING_TAG_MODE` the framework opens the tool panel as a `processing`
tag block whose **entire initial body is a single line**:

```xml
<processing type="tool" title="Tool Execution: tool_execute_python_file"
            params="{&quot;file_name&quot;: &quot;run.py&quot;}">
### 🔧 Tool Call: `tool_execute_python_file`
* ⏳ Executing 'tool_execute_python_file'...
</processing>
```

The live output lines are **NOT** injected into that block by the framework —
they arrive afterwards as separate `MSG_TYPE_CHUNK` events with
`was_processed=True, tool_progress=True` (one chunk per line). The block is only
closed by a later `</processing>` chunk when the tool finishes.

**➡️ A tag-mode renderer MUST accumulate the `tool_progress` chunks into the
open tool panel itself.** A renderer that treats every `was_processed` chunk as
"internal — drop it" will display exactly the collapsed one-line panel (title +
`⏳ Executing '…'...`), with the live output never appearing.

Pitfall #1 — filtering order. Check `tool_progress` **before** the generic
`was_processed` skip:

```python
if msg_type == MSG_TYPE.MSG_TYPE_CHUNK:
    if meta.get("tool_progress"):
        tools.append_line(text)        # ← MUST run before the was_processed skip
        return
    if meta.get("was_processed"):
        return                         # other machinery text (tags, status lines)
    answer_pane.append(text)
```

Pitfall #2 — panel identity. `tool_progress` chunks do not repeat the tool name;
route them to the **currently open** tool panel (the one opened by the latest
`MSG_TYPE_TOOL_START` in callback modes, or by the latest
`<processing type="tool">` opener in tag mode).

### 4.2 Renderer recipe (live multi-line tool panel)

```python
class ToolPanel:
    def __init__(self):
        self.lines: list[str] = []
        self._last_paint = 0.0

    def append_line(self, line: str) -> None:
        self.lines.append(line)
        now = time.time()
        if now - self._last_paint >= 0.25:        # throttle: repaint ≤ 4×/s
            self.repaint("\n".join(self.lines))
            self._last_paint = now

    def finish(self, output: str, success: bool) -> None:
        self.repaint(output)                      # authoritative final body
```

- **Throttle the repaint** (≈0.25 s). Re-sending the whole accumulated buffer on
  every line is O(n²) over the websocket and jams the UI on chatty tools.
- **`MSG_TYPE_TOOL_END.meta["output"]` is authoritative** — on end, replace the
  live buffer with it (it may include lines the live stream throttled away).
- **Params are available at start**: `MSG_TYPE_TOOL_START.meta["parameters"]`
  (callback modes) or the `params="…"` attribute of the `processing` opener (tag
  modes). Show them in the panel header so it is informative before the first
  output line arrives.
- **`stream` tells you the channel**: `stdout` / `stderr` (live output),
  `status` (progress/heartbeat, e.g. `⏳ 'train.py' still running… (300s
  elapsed, no timeout)`). Both are progress lines; styling them differently is
  optional.

Reference implementation (library's own GUI): `apps/lollms_code/gui/chat_page.py`
— see `drain_queue()`: `ev.kind == "info"` with `tool_progress` appends to
`output_lines` → `update_code_box(code_box, "\n".join(output_lines))` throttled
at 0.25 s, and `ev.kind == "tool_end"` replaces the buffer with the final
`output`.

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
        # tool_progress MUST be handled before the was_processed skip:
        # in tag mode it is the ONLY carrier of live tool output (see §4).
        if meta.get("tool_progress"):
            tools.append_line(text)
            return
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
        elif msg_type == MSG_TYPE.MSG_TYPE_INFO and meta.get("tool_progress"):
            tools.append_line(text)     # live tool output (callback mode, §4)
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
   appears on answer text. **Exception**: when `tool_progress=True` is also set,
   the chunk is the live tool output and must be rendered in the tool panel
   (§4) — check `tool_progress` BEFORE skipping `was_processed`.
4. **Tags and callbacks are exclusive in pure modes, both in `MIXED_MODE`.**
   Use `has_tags` / `has_callbacks` to know which channel(s) will be fed.
5. **Callback events never enter the message content or virtual history**, and
   are suppressed entirely in `SILENT_MODE`. The warm-up channel follows the
   same rule (its tag-mode `<warmup>` tag mirror is stripped by
   `format_user_view`).
6. **Never raise from the callback**; returning `False` requests cancellation.

---

## 7. Related documentation

- `docs/TOOLCALLING_FORMAT.md` section 8 — tool lifecycle events and
  tool-progress streaming.
- `src/lollms_client/lollms_types.py` — `EventMode`, `MSG_TYPE`, `WARMUP_STAGES`,
  and every `meta` shape.
- `src/lollms_client/lollms_discussion/README.md` — "Warm-up Narration Events
  (Pre-First-Token)" in the event-modes section.
- `docs/AGENT_INTROSPECTION.md` — what the agent can inspect about itself.