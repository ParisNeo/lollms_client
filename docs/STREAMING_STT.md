
# Real-Time (Streaming) Speech-to-Text

Lollms-Client can transcribe audio **as it is being spoken** — emitting live
partial text and **correcting itself** as more audio arrives — over **any** STT
binding. This document covers the event model, the portable self-correcting
engine, the binding-level override seam (for bindings that ship a native
streaming protocol), the WebUI adapters (SSE / WebSocket), and the agent tool.

> Batch transcription (one file in, one string out) is covered in
> [STT_BINDINGS.md](STT_BINDINGS.md). This page is about the *live* mode.

---

## 1. The idea in one paragraph

None of the shipped STT bindings expose a native streaming endpoint — they all
transcribe a complete audio buffer (`transcribe_audio(...) -> str`). Instead of
requiring every engine to grow a streaming API, the library provides a
**portable rolling-window layer** that sits *on top of* the batch contract:

1. Audio is captured (microphone **or** pushed PCM from a browser) into a
   growing buffer.
2. The buffer is re-encoded to WAV bytes **in memory** and handed to the
   binding's `transcribe_audio`, periodically, as the speaker talks.
3. Each new decode is a fresh hypothesis about the same window. A small,
   pure-logic **stabilizer** reconciles successive hypotheses at word level:
   the *stable prefix* is **committed**, the *differing tail* is **pending**
   and may still change.
4. Whenever the pending tail changes — a word is fixed, a homophone resolved,
   punctuation added, a word split or merged — a **`revision`** event is
   emitted carrying both the old and the new tail.

That last step is the "fix itself as I go" behaviour. The UI renders the
committed prefix as solid text and the pending tail as dim/underlined text,
and simply replaces the tail when a revision arrives.

This capability is **on the binding**: every `LollmsSTTBinding` gets it by
default, and a binding with a better, integrated streaming system can
**override** the methods and take over.

---

## 2. Quick start

### Live microphone (console)

```python
from lollms_client.lollms_stt_binding import LollmsSTTBindingManager

stt = LollmsSTTBindingManager().create_binding(binding_name="whisper", model_name="base")

def on_event(event):
    print(f"[{event.kind:>8}] {event.text}")

session = stt.open_stream_session(on_event=on_event)
session.start()      # opens the microphone (sounddevice)
# ... speak ...
session.stop()       # flushes a final decode and ends
```

### Push mode (a WebUI browser sends PCM)

```python
session = stt.open_stream_session(on_event=on_event)
session.start_push_mode()            # no microphone — audio comes from below
session.feed_pcm(chunk)              # 16 kHz mono int16 PCM
session.feed_audio_b64(b64_chunk)    # or base64 PCM from an AudioWorklet
session.stop(finalize=True)
```

### Stream an iterable of PCM chunks

```python
for event in stt.stream_transcribe(chunks):     # chunks = iterable of PCM bytes
    if event.kind == "final":
        print(event.text)
```

### Replay a WAV file through the live pipeline

```python
for event in stt.stream_transcribe_file("meeting.wav"):
    print(event.kind, event.committed, "|", event.pending)
```

`stream_transcribe_file` expects a **16 kHz mono 16-bit PCM WAV** and slices it
into chunks; it routes through `stream_transcribe`, so a binding that overrides
streaming serves file replay with its own engine too.

---

## 3. The event model — `StreamingSTTEvent`

Every live event is a `StreamingSTTEvent`:

```python
@dataclass
class StreamingSTTEvent:
    kind: str                 # "partial" | "revision" | "commit" | "final" | "error"
    text: str                 # committed + pending — what to display now
    committed: str = ""       # stable prefix — will not change again
    pending: str = ""         # volatile tail — may still be revised
    previous_pending: str | None = None   # on "revision": the tail it replaces
    confidence: float | None = None       # when the binding exposes one
    utterance: int = 0        # monotonic utterance index
    duration: float = 0.0     # seconds of audio covered by this decode
    revision_count: int = 0   # how many revisions in the current utterance
    timestamp: float = ...    # time.time() at emission
```

| `kind` | Meaning | UI action |
|--------|---------|-----------|
| `partial` | First pending text of an utterance. | Show `committed` (solid) + `pending` (dim). |
| `revision` | The pending tail changed — it was corrected. | Replace the previous tail; `previous_pending` says what was replaced. |
| `commit` | A phrase became stable and moved into `committed`. | Move it into the solid text; the remaining `pending` stays dim. |
| `final` | The utterance is over. The last decode is authoritative. | Freeze the text; `pending` is empty, `committed == text`. |
| `error` | A decode failed (the session keeps running). | Surface a transient error; do not clear the text. |

Serialization helpers:

```python
event.to_dict()   # plain dict — ready for json.dumps / WebSocket send_json
event.to_sse()    # "data: {json}\n\n" — a Server-Sent-Events frame
```

### Rendering rule of thumb

Render **`committed`** as normal text and **`pending`** as visually secondary
(dim / underlined / italic). Both `partial` and `revision` replace the pending
tail wholesale; `commit` grows the committed prefix; `final` ends the turn.

---

## 4. How the self-correction works

Self-correction is a word-level reconciliation of two consecutive hypotheses
over the same growing window.

Take a speaker saying *"I want to build a Roblox game, it's an extraction
shooter"* while a small model re-decodes the window every ~0.75 s:

| Decode | Hypothesis (window grows) | Event | committed | pending |
|--------|---------------------------|-------|-----------|---------|
| 1 | `i want to build a rob` | `partial` | — | `i want to build a rob` |
| 2 | `i want to build a roblox game` | `revision` | — | `i want to build a roblox game` |
| 3 | `i want to build a roblox game its an extraction` | `commit` | `i want to build a roblox game` | `its an extraction` |
| 4 | `… its an extraction shooter` | `revision` | *(unchanged)* | `its an extraction shooter` |
| 5 | `… its an extraction shooter like tarkov` | `commit` | `… its an extraction shooter` | `like tarkov` |

The invariants that make this safe:

- **The committed prefix never shrinks or is rewritten.** A decode that
  contradicts it is ignored for the committed part.
- **The longest common prefix** between the previous pending tail and the new
  tail is the part that has become *stable*.
- A phrase is promoted to *committed* once it has survived
  **`stability_rounds`** (default `2`) consecutive agreeing decodes — or
  immediately when the whole tail is agreed.
- At the **end of the utterance** the last decode is authoritative and is
  **force-committed** (`final` carries the entire transcript, `pending=""`),
  because nothing can be revised once the speaker has stopped.

---

## 5. Capturing audio

`StreamingSTTSession` accepts audio in two ways:

| Mode | Start with | Audio | Use case |
|------|-----------|-------|----------|
| **Microphone** | `session.start()` | `sounddevice.RawInputStream`, 16 kHz mono int16, 30 ms frames | Local apps, CLI, desktop. |
| **Push** | `session.start_push_mode()` | `session.feed_pcm(bytes)` / `feed_audio_b64(str)` | WebUI — the browser's `AudioWorklet` sends PCM chunks. |

Framing constants are shared with the voice-detection module
(`lollms_voice_detection`): **16 kHz, mono, signed 16-bit little-endian**.

### Speech gate and utterance boundaries

- Incoming frames are measured for loudness (RMS). A frame above the speech
  energy gate marks **speech started**. Until then nothing is decoded or
  emitted — **pure silence stays silent** (no decode, no `final`).
- After **`silence_timeout`** seconds (default `1.2 s`) of silence the
  utterance is finalized: one last decode, one `final` event, then the
  stabilizer resets for the next turn and `utterance` increments.
- The rolling buffer is capped at `window_seconds` (default `15 s`); older
  audio is trimmed so a long monologue never grows the decode cost unbounded.

### Session API

```python
session = stt.open_stream_session(...)   # see kwargs below

session.start()                 # open the microphone + start workers
session.start_push_mode()       # only start the workers (push audio yourself)
session.feed_pcm(pcm_bytes)     # push raw 16 kHz mono int16 PCM
session.feed_audio_b64(b64)     # push base64-encoded PCM
session.add_subscriber(fn)      # add another fn(event) listener
session.remove_subscriber(fn)
session.events()                # blocking generator of event objects
session.sse_iterator()          # generator of SSE frames ("data: {...}\n\n")
session.snapshot()              # thread-safe dict of the current state
session.stop(finalize=True)     # stop capture, flush a final decode, stop workers
```

`snapshot()` returns:

```python
{
    "text": "...",            # committed + pending
    "committed": "...",       # stable prefix
    "pending": "...",         # volatile tail
    "utterance": 1,           # index of the next utterance
    "revisions": 0,           # revisions in the current utterance
    "speaking": False,        # speech currently detected?
    "last_final": "...",      # the last finalized transcript (survives the reset)
}
```

### Tuning parameters (all keyword arguments to `open_stream_session`)

| Parameter | Default | Effect |
|-----------|---------|--------|
| `decode_interval` | `0.75` | Seconds of new audio between decodes. Lower = livelier, more CPU. |
| `min_decode_seconds` | `0.4` | Minimum buffered audio before the first decode. |
| `window_seconds` | `15.0` | Maximum audio kept in the rolling window. |
| `silence_timeout` | `1.2` | Silence (seconds) that closes an utterance. |
| `stability_rounds` | `2` | Agreeing decodes required before committing a phrase. |
| `language` | `None` | ISO language hint forwarded to the binding. |
| `model` | `None` | Model override forwarded to the binding. |
| `device` | `None` | Optional audio input device (microphone mode). |

A listener that raises never interrupts capture — the exception is logged and
the session keeps going.

---

## 6. The binding-level override seam (native streaming)

Streaming is a **capability of the binding**, not a separate service. The base
`LollmsSTTBinding` exposes four overridable members:

| Member | Default | Purpose |
|--------|---------|---------|
| `supports_native_streaming()` | `False` | Does this binding override streaming with its own engine? |
| `open_stream_session(...)` | returns the portable `StreamingSTTSession` | Open a live session (microphone or push). |
| `stream_transcribe(chunks, ...)` | `transcribe_stream(chunks, self, ...)` | Iterate live events over a PCM chunk iterable. |
| `stream_transcribe_file(path, ...)` | chunks the WAV and calls `self.stream_transcribe` | Replay a WAV through the streaming pipeline. |

**Every binding gets live transcription out of the box** through these
defaults. A binding that speaks a *better*, native streaming protocol overrides
them:

```python
class MyNativeStreamingSTT(LollmsSTTBinding):
    def supports_native_streaming(self) -> bool:
        return True                                  # I provide my own engine

    def open_stream_session(self, **kwargs):
        return MyNativeSession(self, **kwargs)       # my own session object

    def stream_transcribe(self, audio_chunks, **kwargs):
        yield from self._native_incremental_decoder(audio_chunks, **kwargs)

    # transcribe_audio / list_models still abstract, as before
```

### Consumers never branch on the binding type

All higher-level consumers go **through the binding**, so an override wins
everywhere automatically:

- the WebUI SSE generator (`sse_stream_from_mic`) calls
  `stt.open_stream_session(...)` first;
- the WebSocket bridge (`STTWebSocketBridge`) opens its session the same way;
- the agent tool (`tool_transcribe_stream`) calls
  `stt.stream_transcribe_file(...)`;
- file replay calls `self.stream_transcribe`, so it uses the native engine.

If `open_stream_session` is missing (a bare duck-typed STT object without the
base class), the adapter falls back to constructing the portable
`StreamingSTTSession` directly.

### What a native session must satisfy

The session object returned by a native `open_stream_session` is expected to
implement the same protocol: `start_push_mode()`, `feed_pcm(bytes)`, `stop()`,
`snapshot()` and an event stream (or the `add_subscriber(fn)` hook), emitting
`StreamingSTTEvent`-compatible objects. The WebSocket bridge and SSE helpers
only use that surface.

### Capability probe

```python
from lollms_client import binding_supports_native_streaming

binding_supports_native_streaming(stt)   # True only if the binding overrides
```

---

## 7. WebUI adapters

`lollms_client/lollms_streaming_stt_web.py` provides two transports over the
same session, plus a FastAPI router builder. **Nothing imports FastAPI at
module level** — the router builder does a lazy import, so the core library
keeps zero web dependencies.

### SSE (server microphone)

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from lollms_client.lollms_streaming_stt_web import sse_stream_from_mic

app = FastAPI()

@app.get("/stt/stream")
def stt_stream(language: str | None = None):
    return StreamingResponse(
        sse_stream_from_mic(client.stt, language=language),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
```

Each SSE frame is `data: {"kind": "revision", "text": ..., "committed": ...,
"pending": ..., "previous_pending": ...}\n\n`.

`sse_events_from_session(session)` gives the same frames for an **existing**
push-mode session (e.g. audio uploaded from an `AudioWorklet` endpoint).

### WebSocket (browser PCM in → JSON events out)

The protocol accepts:

| Inbound message | Meaning |
|-----------------|---------|
| `{"type": "audio", "data": "<base64 PCM>"}` | 16 kHz mono int16 PCM chunk (base64). |
| `{"type": "audio", "data": [..int samples..]}` | Samples array form. |
| binary frame (`bytes`) | Raw PCM chunk. |
| `{"type": "stop"}` | Finalize the utterance, then `{"type": "closed"}`. |
| `{"type": "start", "language": "en"}` | Set the language. |
| `{"type": "snapshot"}` | Reply with `{"type": "snapshot", ...}` state. |

Outbound: one JSON object per `StreamingSTTEvent` (`event.to_dict()`), so
`{"kind": ...}` messages, then the final `{"type": "closed"}` after `stop`.

Framework-agnostic bridge (any `send_json` async callable):

```python
from lollms_client.lollms_streaming_stt_web import STTWebSocketBridge

bridge = STTWebSocketBridge(client.stt, websocket.send_json)
await bridge.start()
...
await bridge.handle_message(message)   # dict / bytes / JSON string
...
await bridge.close()
```

### One-line FastAPI router

```python
from fastapi import FastAPI
from lollms_client.lollms_streaming_stt_web import build_stt_router

app = FastAPI()
app.include_router(build_stt_router(lambda: client.stt))   # or the binding itself
```

| Endpoint | Purpose |
|----------|---------|
| `GET /stt/health` | `{"streaming": bool, "native_streaming": bool, "mode": "native" \| "self-correcting-rolling-window"}` |
| `GET /stt/stream` | SSE from the server microphone (`language`, `decode_interval`, `stability_rounds` query params). |
| `WS  /stt/stream` | WebSocket: PCM in, JSON events out. |

When no STT binding is configured, `/stt/health` reports `streaming: false` and
the stream endpoints answer with a clear error frame instead of crashing.

---

## 8. Agent tool

The `stt_tools` toolset exposes `tool_transcribe_stream(audio_path, language,
decode_interval, stability_rounds)`:

```python
result = tool_transcribe_stream("meeting.wav", env=env)
# result = {
#   "success": True,
#   "output": "the final transcript",
#   "events": [ {kind, text, committed, pending, ...}, ... ],
#   "event_count": 12,
# }
```

It replays a **16 kHz mono 16-bit PCM WAV** through the live pipeline and
returns both the final transcript and the full event trace (so the
self-corrections are visible). `tool_speech_to_text` remains the plain
batch tool.

---

## 9. Public exports

Lazily exported from the package root (`import lollms_client`):

```python
from lollms_client import (
    StreamingSTTSession, StreamingSTTEvent,
    transcribe_stream, stream_transcribe_file,
    pcm_to_wav_bytes, binding_supports_native_streaming,
)
from lollms_client.lollms_streaming_stt_web import (
    build_stt_router, STTWebSocketBridge,
    sse_stream_from_mic, sse_events_from_session,
)
```

---

## 10. Pitfalls

| Symptom | Cause | Fix |
|---------|-------|-----|
| No events at all from pushed audio | PCM was handed in the wrong format (not 16 kHz mono int16) or as a raw `bytes` inside `{"type":"audio","data":...}` before the bridge accepted bytes. | Send base64 (or a binary WS frame, or the int-list form). Constant: `16000` Hz, mono, 16-bit LE. |
| `stream_transcribe_file` raises `ValueError` | The WAV is not 16 kHz mono 16-bit PCM. | Convert first (`ffmpeg -i in.mp3 -ar 16000 -ac 1 -c:a pcm_s16le out.wav`). |
| Text keeps being re-committed / never commits | `stability_rounds` too high for a fast speaker, or `decode_interval` too long. | Lower `stability_rounds`, or shorten `decode_interval`. |
| Utterances are cut mid-sentence | `silence_timeout` too short for the speaker's pauses. | Raise `silence_timeout` (e.g. `2.0`). |
| `final` missing after `stop()` | No speech was ever detected (silence) — by design no decode and no `final` is emitted. | Speak (or send loud PCM) before stopping. |
| A native binding's engine is not used | The binding does not override `open_stream_session` / `stream_transcribe`, or reports `supports_native_streaming() == False`. | Override both and return `True`. |
| `/stt/health` reports `self-correcting-rolling-window` | The mounted binding uses the portable layer (the default). | Expected unless the binding overrides streaming. |

---

## 11. API summary

```python
# --- binding-level (recommended) ------------------------------------------
stt.open_stream_session(language="en")        # live session (mic or push)
stt.stream_transcribe(chunks)                 # iterator of StreamingSTTEvent
stt.stream_transcribe_file("meeting.wav")     # replay a WAV through the pipeline
stt.supports_native_streaming()               # does the binding override?

# --- portable engine (module functions) ----------------------------------
from lollms_client.lollms_streaming_stt import (
    StreamingSTTSession, StreamingSTTEvent,
    transcribe_stream, stream_transcribe_file, pcm_to_wav_bytes,
)
session = StreamingSTTSession(stt, on_event=print)
session.start_push_mode(); session.feed_pcm(pcm); session.stop()

# --- WebUI ---------------------------------------------------------------
from lollms_client.lollms_streaming_stt_web import (
    build_stt_router, STTWebSocketBridge, sse_stream_from_mic,
)
app.include_router(build_stt_router(lambda: stt))
```

---

## Deep References

- [STT_BINDINGS.md](STT_BINDINGS.md) — the batch STT contract, diarization,
  output formatting, FFmpeg handling, server lifecycle.
- `skills/lollms_media_and_speech/SKILL.md` — modality map and gating flags.
- `src/lollms_client/lollms_streaming_stt.py` — the portable engine
  (`StreamingSTTSession`, `_Stabilizer`, `StreamingSTTEvent`).
- `src/lollms_client/lollms_streaming_stt_web.py` — SSE / WebSocket / router
  adapters.
- `test/test_streaming_stt.py` — regression tests, including the binding
  override seam.
