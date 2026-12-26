
# Speech-to-Text (STT) Bindings

Lollms-Client provides a uniform Speech-to-Text abstraction so any application can
transcribe audio through any supported engine using the same call. This document
covers the base contract, the generation attributes, output formatting, large-file
handling, and the per-binding specifics.

---

## Overview

All STT engines derive from `LollmsSTTBinding` (`src/lollms_client/lollms_stt_binding.py`).
The binding manager (`LollmsSTTBindingManager`) discovers engines under
`src/lollms_client/stt_bindings/<name>/` and instantiates them with a unified
`create_binding(...)` call.

```python
from lollms_client.lollms_stt_binding import LollmsSTTBindingManager

mgr = LollmsSTTBindingManager()
stt = mgr.create_binding(binding_name="whisper", model_name="base")
text = stt.transcribe_audio("meeting.mp3")
```

---

## The Base Contract

`LollmsSTTBinding` declares these members:

| Member | Kind | Purpose |
|--------|------|---------|
| `transcribe_audio(...)` | abstract | Transcribe audio to a formatted string. |
| `transcribe_audio_with_diarization(...)` | concrete (overridable) | Return speaker turns (`speaker`, `start`, `end`, `text`). Falls back to a single turn wrapping `transcribe_audio`. |
| `transcribe_diarized_text(...)` | concrete | Diarize + render to a formatted string (via `compose_transcript`). Works for **every** binding through the fallback. |
| `list_models(...)` | abstract | List supported model names. |
| `get_zoo()` / `download_from_zoo(...)` | concrete | Optional model catalog/download hooks. |
| `supports_native_streaming()` | concrete (overridable) | `True` only when the binding overrides streaming with its own engine (default `False`). |
| `open_stream_session(...)` | concrete (overridable) | Open a **live** (streaming) transcription session. Default = the portable rolling-window session. |
| `stream_transcribe(chunks, ...)` | concrete (overridable) | Iterate live `StreamingSTTEvent`s over a PCM chunk iterable. |
| `stream_transcribe_file(path, ...)` | concrete (overridable) | Replay a 16 kHz mono WAV through the streaming pipeline. |

### Standard `transcribe_audio` signature

Every binding accepts the **same** optional generation attributes, so callers can
switch engines without changing their call site:

```python
def transcribe_audio(
    self,
    audio_source: Union[str, Path, bytes],
    model: Optional[str] = None,
    progress_callback: Optional[ProgressCallback] = None,
    timestamp: bool = False,
    time_granularity: str = "seconds",
    **kwargs,
) -> str: ...
```

Where `ProgressCallback = Callable[[float, Optional[str]], None]`.

---

## Generation Attributes

### 1. `progress_callback`

An optional `fn(fraction: float, info: Optional[str])` reporter:

- `fraction` ∈ `[0.0, 1.0]`.
- `info` is a short human-readable hint (e.g. `"Transcribing chunk 3/12..."`).

It is invoked defensively — a raising callback never interrupts transcription.
Especially useful for large files transcribed in chunks.

```python
def on_progress(fraction, info):
    print(f"{fraction*100:5.1f}%  {info or ''}")

stt.transcribe_audio("long_lecture.mp4", progress_callback=on_progress)
```

### 2. `timestamp`

When `True`, each output line is prefixed with its offset from the start of the
file. When `False` (default), output is one flowing paragraph.

### 3. `time_granularity`

Controls timestamp resolution (only meaningful when `timestamp=True`):

| Value | Format | Example |
|-------|--------|---------|
| `"seconds"` (default) | `HH:MM:SS` | `[00:02:05]` |
| `"milliseconds"` | `HH:MM:SS.mmm` | `[00:02:05.250]` |

---

## Output Formats (composable)

Formatting is centralized in the base module via `compose_transcript(...)`, so
**all bindings render identically**. The `timestamp` and `diarize` toggles compose
orthogonally:

| `timestamp` | `diarize` | Output |
|:-----------:|:---------:|--------|
| `False` | `False` | **Bulk**: one paragraph, a sentence period per silence gap. |
| `True`  | `False` | **Timestamped**: `[HH:MM:SS] text` per line. |
| `False` | `True`  | **Diarized**: `<speaker>` blocks, plain text lines; consecutive same-speaker turns merge. |
| `True`  | `True`  | **Diarized + timestamped**: `<speaker>` blocks, each line prefixed. |

### Example outputs

**Bulk** (`timestamp=False`):

```
Welcome to the meeting let us start. The second topic is budgets.
```

**Timestamped** (`timestamp=True`, `time_granularity="seconds"`):

```
[00:00:00] Welcome to the meeting
[00:00:03] let us start
[00:00:45] The second topic is budgets
```

**Diarized + timestamped** (`diarize=True`, `timestamp=True`):

```
<Speaker 1>
[00:00:00] Welcome to the meeting
[00:00:03] let us start
</Speaker 1>
<Speaker 2>
[00:00:45] The second topic is budgets
</Speaker 2>
```

You can call `compose_transcript` directly on any compatible segment list:

```python
from lollms_client.lollms_stt_binding import compose_transcript

segments = [
    {"start": 0.0,  "end": 2.0, "text": "Hello",  "speaker": "Alice"},
    {"start": 2.1,  "end": 4.0, "text": "Hi",     "speaker": "Bob"},
]
print(compose_transcript(segments, timestamp=True, diarize=True))
```

---

## Diarization

Diarization answers **"who spoke when"**. The engine segments the audio by
voice, clusters the segments into distinct speakers, and returns an ordered list
of turns. Two naming strategies are supported, and they can be combined:

1. **`voice_samples` — reference enrollment (recommended).** You give the engine
   a short clip of each known person; every cluster is matched **by voice
   similarity**, so a label like `"Alex"` follows the *actual person*, regardless
   of who speaks first.
2. **`participants` — positional fallback.** A plain list of names assigned to
   clusters *in order of appearance*. Cheap, but brittle if the speaking order is
   unknown (the first voice heard becomes `participants[0]`).

Any cluster that neither strategy names falls back to `"Speaker 1"`,
`"Speaker 2"`, … in order of appearance.

```python
turns = stt.transcribe_audio_with_diarization(
    "interview.wav",
    participants=["Alice", "Bob"],        # positional fallback
    voice_samples={                        # biometric reference matching
        "Alex": "references/alex_10s.wav",
        "Dana": "references/dana_8s.m4a",
    },
)
# -> [{"speaker": "Alex", "start": 0.0, "end": 4.5, "text": "..."},
#     {"speaker": "Dana", "start": 4.6, "end": 9.1, "text": "..."}, ...]

rendered = stt.transcribe_diarized_text(
    "interview.wav",
    voice_samples={"Alex": "references/alex_10s.wav"},
    timestamp=True,
)
```

### Naming Priority

When both `voice_samples` and `participants` are supplied, matching runs in this
order for each detected cluster:

1. **Voice-sample match** — the cluster's mean embedding is compared (cosine
   similarity) against every reference; the best match above the confidence
   floor wins. A reference name is assigned to **at most one cluster** (the most
   confident one), so two voices are never merged under one name.
2. **`participants[pos]`** — any still-unmatched cluster takes the next unused
   participant name, in order of appearance.
3. **`"Speaker N"`** — the final fallback.

Because matching is similarity-based, it is immune to speaking order: if Alex
speaks second, Alex's cluster is still labelled `"Alex"` — not `"Speaker 1"`.

### Providing Reference Clips

`voice_samples` maps a **speaker name → an audio clip** for that person. Each
clip may be given as:

| Input type | Example | Notes |
|-----------|---------|-------|
| Path (`str`) | `"references/alex.wav"` | Read from disk, bytes base64-encoded by the binding. |
| `Path` | `Path("refs/alex.m4a")` | Same as `str`. |
| Raw `bytes` | `open("alex.wav","rb").read()` | Used as-is. |

The whisper binding accepts any format FFmpeg can decode (WAV, MP3, M4A, OGG,
FLAC, WebM, MP4…), so clips don't need pre-conversion — but a clip length of
**5–15 seconds of clean, contiguous single-speaker speech** yields the most
reliable embeddings. Avoid silence, music, and overlapping voices.

```python
stt = mgr.create_binding(binding_name="whisper", model_name="base")

turns = stt.transcribe_audio_with_diarization(
    "meeting.mp3",
    voice_samples={
        "Alex": "team/alex_sample.wav",                          # file path
        "Dana": Path("team/dana_sample.m4a"),                    # pathlib.Path
        "Ravi": open("team/ravi_sample.webm", "rb").read(),      # raw bytes
    },
)
for turn in turns:
    print(f'{turn["speaker"]:>10} [{turn["start"]:6.1f}s] {turn["text"]}')
#      Alex [   0.0s] Good morning everyone.
#      Dana [   4.6s] Thanks for joining.
#      Ravi [  11.2s] Let's review the agenda.
```

### How Matching Works (whisper engine)

The whisper daemon computes a **speaker-discriminative embedding** per short
speech window (MFCC statistics + spectral shape + pitch + energy dynamics — *not*
Whisper's content encoder, which would encode what is said rather than who said
it). Because a single Whisper segment often spans several seconds of a
back-and-forth between two people, each segment is split into short
(**1.2–3.0 s**), silence-skipping **windows** before embedding; embedding a whole
block would average both voices into one "mean speaker" and collapse everyone
into `"Speaker 1"`.

Windows are then clustered by order-independent **agglomerative average-linkage**
merging over **centered cosine similarity**:

- Embeddings are **mean-centered** across the recording before similarity is
  measured. Every human voice shares a large common spectral component, which
  inflates raw inter-speaker cosine similarity (often 0.75–0.90) and makes a
  fixed threshold merge everyone. Centering cancels that shared direction so the
  residual similarity reflects *who* is speaking.
- The merge cut is **data-adaptive**: it is derived from the largest gap in the
  pairwise-similarity distribution (clamped to a sane range) rather than a single
  hard-coded constant, so it adapts to how tightly/loosely a recording clusters.
- When `participants` are supplied, their **count is treated as the known number
  of speakers** — clustering refuses to collapse below that count, guaranteeing
  two named speakers are never silently merged into one.

Each cluster's mean embedding is then cosine-matched against the enrolled
references:

- A name is assigned only when the best cosine similarity clears a **confidence
  floor** (default `0.35`); weaker matches stay `"Speaker N"` rather than risk a
  wrong label.
- Each reference name is consumed at most once, keeping identities distinct.

> 💡 If a known speaker keeps coming back as `"Speaker N"`, the reference clip is
> likely noisy, too short, or mixed with other voices — re-record 5–15 s of clean
> single-speaker audio and retry.

Bindings **without** native diarization (`whispercpp`, `lollms`) still support
`transcribe_diarized_text` through the base fallback (single speaker wrapping
`transcribe_audio`); `voice_samples` are ignored there, so naming degrades to the
`participants[0]` / `"Speaker 1"` fallback.

---

## FFmpeg Configuration (Whisper & whisper.cpp)

Whisper decodes audio by shelling out to **FFmpeg**, and the client-side
silence-splitting / duration-probing helpers need `ffmpeg` **and** `ffprobe`.
On Windows, a 0-byte *App Execution Alias* stub under
`%LOCALAPPDATA%\\Microsoft\\WindowsApps\\` can shadow the real binary on `PATH`,
producing a cryptic `[WinError 2] The system cannot find the file specified`
at transcription time.

To make resolution deterministic, the Whisper binding accepts explicit paths:

```python
stt = mgr.create_binding(
    binding_name="whisper",
    model_name="base",
    ffmpeg_path=r"C:\\ffmpeg\\bin\\ffmpeg.exe",   # optional, explicit
    ffprobe_path=r"C:\\ffmpeg\\bin\\ffprobe.exe", # optional (derived from ffmpeg_path if omitted)
)
```

Resolution rules (`WhisperSTTBinding._resolve_ffmpeg_tools`):

1. An explicit `ffmpeg_path` / `ffprobe_path` is used if it points at a **real,
   non-empty** executable (a directory is also accepted — the tool name is
   appended).
2. Otherwise every `PATH` entry is scanned, **skipping 0-byte alias stubs**.
3. Standard **install locations are probed automatically** (winget
   `Gyan.FFmpeg*` package dirs, the winget shim dir, Chocolatey
   `chocolatey\bin`, Scoop shims, `C:\ffmpeg\bin`, `%ProgramFiles%\ffmpeg\bin`,
   and `/usr/bin`-style POSIX dirs). This means a freshly installed FFmpeg is
   found even if the running process's `PATH` predates the install.
4. If `ffprobe_path` is omitted, a sibling `ffprobe` next to the resolved
   `ffmpeg` is auto-detected.
5. The resolved FFmpeg **directory is prepended to the daemon's `PATH`** so the
   spawned server's internal `whisper` calls find the same real binary.



### Automatic install, fallback, and reporting

When FFmpeg cannot be found, the library **does not fail silently**. Install is
**package-manager-free**: it downloads an **official prebuilt static build**
directly (no `winget`/`choco`/`brew`/`apt`, no admin rights, no PATH shims):

- **Windows** → BtbN FFmpeg-Builds (resolved from the GitHub Releases API;
  prefers the static GPL zip, then the shared GPL zip, then any arch zip).
- **Linux / macOS** → Martin-Riedl static build server (per-arch).

The archive is extracted to a stable per-user folder
(`%LOCALAPPDATA%\lollms\ffmpeg` on Windows, `~/.local/share/lollms/ffmpeg`
elsewhere); the whole `bin/` directory is copied so `ffprobe` (and, for shared
builds, the required DLLs) come along, and the folder is prepended to `PATH`.

1. **Client-side auto-install** (unless `auto_install_ffmpeg=False`): on binding
   init the Whisper binding downloads + installs the static build and re-probes
   afterwards. The outcome is always reported:
   - success → `[whisper] Auto-installed FFmpeg at: <path>`
   - failure → warning `Auto-install of FFmpeg failed: <reason>`.
   The resolver also probes the per-user install folder, so a freshly
   downloaded FFmpeg is found without restarting the app.
2. **Server-side auto-install + fallback**: the daemon likewise resolves FFmpeg,
   attempts an install if missing, and — if a real binary still can't be found —
   falls back to a **pure-Python `soundfile` decoder** for WAV-family inputs.
   The chosen binary, install error, and fallback availability are exposed on
   `GET /status` (`ffmpeg_binary`, `ffmpeg_install_error`,
   `ffmpeg_fallback_available`) and logged at startup.
3. **Explicit, path-bearing errors**: a transcription that cannot decode audio
   now returns HTTP **503** with a precise message instead of a generic
   "Internal Server Error", e.g.:

   ```
   Whisper server error (HTTP 503): FFmpeg is required to decode this audio but
   no working binary was found. | Audio file: <temp path>.m4a | Auto-install
   attempted but failed: <reason> | The most common Windows cause is a 0-byte
   'App Execution Alias' stub ... | Fix: winget install --id Gyan.FFmpeg -e ...
   ```

   The failing **file path** is always included, and the client surfaces the
   full server `detail` (prefixed with the HTTP status) rather than truncating it.

> whisper.cpp (`whispercpp` binding) already exposes its own `ffmpeg_path` kwarg
> and uses it for the WAV conversion step.

## FFmpeg Configuration (Whisper & whisper.cpp)

Whisper decodes audio by shelling out to **FFmpeg**, and the client-side
silence-splitting / duration-probing helpers need `ffmpeg` **and** `ffprobe`.
On Windows, a 0-byte *App Execution Alias* stub under
`%LOCALAPPDATA%\Microsoft\WindowsApps\` can shadow the real binary on `PATH`,
producing a cryptic `[WinError 2] The system cannot find the file specified`
at transcription time.

To make resolution deterministic, the Whisper binding accepts explicit paths:

```python
stt = mgr.create_binding(
    binding_name="whisper",
    model_name="base",
    ffmpeg_path=r"C:\ffmpeg\bin\ffmpeg.exe",   # optional, explicit
    ffprobe_path=r"C:\ffmpeg\bin\ffprobe.exe", # optional (derived from ffmpeg_path if omitted)
)
```

Resolution rules (`WhisperSTTBinding._resolve_ffmpeg_tools`):

1. An explicit `ffmpeg_path` / `ffprobe_path` is used if it points at a **real,
   non-empty** executable (a directory is also accepted — the tool name is
   appended).
2. Otherwise every `PATH` entry is scanned, **skipping 0-byte alias stubs**.
3. If `ffprobe_path` is omitted, a sibling `ffprobe` next to the resolved
   `ffmpeg` is auto-detected.
4. The resolved FFmpeg **directory is prepended to the daemon's `PATH`** so the
   spawned server's internal `whisper` calls find the same real binary.

If no real FFmpeg is found, a warning is emitted at binding init and decoding
compressed audio (mp3/m4a/…) will fail with the underlying FFmpeg error.

### Automatic FFmpeg install + decode fallback (Whisper daemon)

The Whisper **daemon** (`whisper/server/main.py`) additionally self-heals at
runtime so a missing FFmpeg does not silently break transcription:

1. **Resolve** a real `ffmpeg` (PATH + standard install dirs), rejecting 0-byte
   Windows Store alias stubs.
2. **Auto-install** if still missing — first `imageio-ffmpeg` (bundled static
   binary, cross-platform, non-interactive), then a direct download of the
   official static build (BtbN on Windows, Martin-Riedl elsewhere) into the
   per-user folder. No package manager is ever invoked. The resolved binary's
   directory is prepended to `PATH` so Whisper's internal `ffmpeg` lookup finds
   it.
3. **Decode fallback** — if FFmpeg decoding still fails, decode via `soundfile`
   (libsndfile; no external binary for WAV/FLAC/OGG), resampling to 16 kHz mono.
4. **Explicit errors** — on total failure the server returns HTTP 400 with a
   message that names the **audio file path**, the **FFmpeg status/note**, and
   **every decode attempt** tried. The client surfaces this verbatim
   (`Whisper server error: <detail>`), so the failing path is always visible.
5. **Status reporting** — `GET /status` exposes `ffmpeg_available`, `ffmpeg_path`,
   and `ffmpeg_note` so callers can see exactly what happened.

> whisper.cpp (`whispercpp` binding) already exposes its own `ffmpeg_path` kwarg
> and uses it for the WAV conversion step.

## Server Lifecycle (Whisper daemon)

Whisper runs as a **detached, shared daemon** that intentionally outlives the
client process (so multiple clients/tools can attach to one warm model). A
consequence is that a daemon from a *previous* run can keep serving **stale code**
after you update the library on disk.

Two knobs control this:

| Option | Default | Effect |
|--------|---------|--------|
| `reap_on_start` | `False` | When `True`, any daemon already on `host:port` is terminated synchronously during binding construction, forcing a fresh spawn that runs the current on-disk server code. |
| `WhisperSTTBinding.reap()` | — | Explicit method: gracefully shuts down a responsive daemon, then **force-kills every process still listening on the port that looks like a Whisper server** (detected via `psutil`, matched strictly by `whisper` + `main.py`/`server` in the cmdline). Non-whisper processes on the port are never touched. |

```python
# Always start from a fresh daemon (developer iteration)
stt = mgr.create_binding(binding_name="whisper", reap_on_start=True)

# Or reap explicitly at any time
WhisperSTTBinding(...).reap()
```

`reap()` is robust to the classic trap where the orphan was launched from a
**different `cache_dir`**: it does not rely solely on our own PID file, but also
discovers the port owner via `psutil.net_connections`. The example
`stt_transcription_example.py` enables `reap_on_start` by default (disable with
`--no-reap` to reuse a running shared daemon).

## Large-File Handling (Whisper)

The Whisper binding transparently handles very large audio:

- Files above **25 MB** (`_LARGE_FILE_BYTES`) are split into ~8 MB
  (`_CHUNK_TARGET_BYTES`) chunk **time-ranges**.
- Cut points are placed inside nearby **silence windows** (FFmpeg `silencedetect`),
  so no sentence is truncated mid-word.
- True duration is probed with `ffprobe` (falling back to the FFmpeg banner),
  so boundaries are correct for compressed formats (mp3/m4a/opus), not just PCM.
- Each chunk is transcribed independently and its segments are **re-based onto
  the file's absolute timeline** before stitching.
- `progress_callback` reports per-chunk progress.

Smaller inputs are sent in a single request.

---

## Binding Reference

| Binding | Native diarization | Model source | Transcription backend | Notes |
|---------|:------------------:|--------------|-----------------------|-------|
| `whisper` | ✅ | OpenAI-Whisper (local daemon) | Shared HTTP daemon | Silence-aware chunking, micro-batching, GPU/CPU auto-fallback, structured `segments`, **FFmpeg auto-install + soundfile fallback**, explicit path-bearing errors. |
| `whispercpp` | — (base fallback) | whisper.cpp | Local CLI executable | FFmpeg → 16 kHz mono WAV, runs the `main`/`whisper-cli` binary, reads `-otxt` output. |
| `lollms` | — (base fallback) | lollms server | HTTP `POST /transcribe_audio` | Base64 audio upload; renders returned `segments`/`text`. |

**All three bindings natively accept `progress_callback`, `timestamp`, and
`time_granularity`, and route output through the shared `compose_transcript`**, so
formatting is identical across engines:

- `whisper` reports real per-chunk progress and honors timestamps/granularity from
  the server's structured segments.
- `whispercpp` reports progress across convert → run → read phases and formats the
  (single-segment) transcript per the toggles.
- `lollms` reports 0 %/50 %/100 % around the upload round-trip and formats the
  server response per the toggles.

Bindings without native diarization (`whispercpp`, `lollms`) still support
`transcribe_diarized_text` through the base fallback (single speaker wrapping
`transcribe_audio`).

---

## Real-Time (Streaming) Transcription

Every binding also supports **live** transcription with **self-correction** —
partial text emitted as the speaker talks, with the volatile tail revised as
more audio arrives. It is a capability **on the binding** and works over the
batch `transcribe_audio` contract by default:

```python
session = stt.open_stream_session(on_event=print)   # portable rolling-window session
session.start()                                     # microphone, or start_push_mode() + feed_pcm()
for event in stt.stream_transcribe(chunks):         # iterable of 16 kHz mono int16 PCM
    print(event.kind, event.text)
```

A binding that ships a **native** streaming protocol overrides
`supports_native_streaming()` / `open_stream_session()` / `stream_transcribe()`
and wins everywhere (WebUI adapters, file replay, tools). The event model,
self-correction algorithm, WebUI SSE/WebSocket adapters, and the agent tool are
documented in **[STREAMING_STT.md](STREAMING_STT.md)**.

---

## Extending: Writing a New STT Binding

```python
from lollms_client.lollms_stt_binding import (
    LollmsSTTBinding, compose_transcript, ProgressCallback,
)
from typing import Optional, Union, List
from pathlib import Path

class MySTTBinding(LollmsSTTBinding):
    def __init__(self, **kwargs):
        super().__init__(binding_name="mystt", **kwargs)

    def transcribe_audio(
        self,
        audio_source: Union[str, Path, bytes],
        model: Optional[str] = None,
        progress_callback: Optional[ProgressCallback] = None,
        timestamp: bool = False,
        time_granularity: str = "seconds",
        **kwargs,
    ) -> str:
        segments = self._transcribe_to_segments(audio_source, model=model,
                                                progress_callback=progress_callback)
        return compose_transcript(segments, timestamp=timestamp,
                                  granularity=time_granularity)

    def list_models(self, **kwargs) -> List[str]:
        return ["default"]

    # Optional: implement _transcribe_to_segments returning
    # [{"start", "end", "text"}]; diarization/output formatting come for free.
```

Returning **structured segments** (rather than a bare string) from your engine and
delegating formatting to `compose_transcript` guarantees consistent output across
the whole library.

---

## Using STT from a Discussion or a Personality

The binding-level API above is reached from the model-facing surfaces through
two tool builders and one direct discussion method:

```python
# Discussion — transcription + artefact, optional diarization/timestamps
res = discussion.transcribe_audio("meeting.wav", diarize=True, timestamps=True)

# Tool (discussion LCP library `stt_tools` and the personality builder)
result = tool_speech_to_text("meeting.wav", timestamps=True, diarize=True)
```

Both call `transcribe_audio` / `transcribe_audio_with_diarization` and format
through `compose_transcript` — never `transcribe(audio=…)`, which no binding
implements. They lazy-mount the binding via `get_modality_binding("stt")` /
`ensure_stt()`, so an ACTIVE profile with an unset DEFAULT still works.

Full integration reference: [`STT_IN_DISCUSSION.md`](STT_IN_DISCUSSION.md).

---

## Restaurant-Bill API Summary

```python
# Plain / bulk
stt.transcribe_audio(path)

# Timestamped (seconds)
stt.transcribe_audio(path, timestamp=True)

# Timestamped (milliseconds) + progress
stt.transcribe_audio(path, timestamp=True,
                     time_granularity="milliseconds",
                     progress_callback=lambda f,i: print(f"{f:.0%} {i}"))

# Diarized text
stt.transcribe_diarized_text(path, participants=["Alice","Bob"])

# Diarized + timestamped
stt.transcribe_diarized_text(path, timestamp=True)

# Live (streaming, self-correcting) — see STREAMING_STT.md
session = stt.open_stream_session(on_event=print)
session.start()

# Stream a list of PCM chunks
for ev in stt.stream_transcribe(chunks):
    if ev.kind == "final":
        print(ev.text)
```

---

## Reporting Import Progress (Speech-to-Text / Large Files)

Transcribing long audio — or parsing large PDFs/DOCX files — can take minutes.
The `ArtefactManager` import methods accept an optional `progress_callback` so a
host UI can render a live progress bar across the **whole** import, not just the
STT decode phase.

```python
art = mgr.import_file(
    "meeting.mp3",
    transcribe_audio=True,
    stt_binding_name="whisper",
    progress_callback=on_import_progress,   # whole-import progress
    stt_progress_callback=None,             # optional fine-grained STT channel
)
```

Two callback shapes are accepted:

```python
# Preferred: structured dict, one call per stage
def on_import_progress(evt: dict) -> None:
    # evt keys: stage, fraction, info, title, source (+ per-stage extras)
    print(f"[{evt['stage']:>10}] {evt['fraction']*100:5.1f}%  {evt['info']}")

# Also accepted: legacy two-arg form
def on_import_progress_simple(fraction: float, info: str) -> None:
    print(f"{fraction*100:5.1f}% {info}")
```

Stages emitted (monotonic `fraction`, `0.0 … 1.0`):

| Stage        | When                                | Extra keys                                   |
|--------------|-------------------------------------|----------------------------------------------|
| `start`      | Import begins                       | `file_ext`                                   |
| `read`       | Reading bytes / extracting bundle   | `total` (bundle)                             |
| `parse`      | Content extraction (PDF/DOCX/…)     | `artefact_type`                              |
| `transcribe` | STT in progress (audio only)        | `stt_fraction`, `stt_info`                   |
| `add`        | Registering the artefact            | `index`, `total`                             |
| `commit`     | Persisting (multi-version import)   | —                                            |
| `done`       | Import finished                     | `artefact_id` / `skipped` / `imported_count` |
| `error`      | A recoverable failure (e.g. STT)    | —                                            |

The high-level `progress_callback` rescales the STT engine's own `0..1` updates
into the `0.15 … 0.90` "transcribe" window of the overall import, so the bar
advances smoothly from read → parse → transcribe → register → done. The engine's
raw decode fractions remain available on each `transcribe` event via
`stt_fraction`. If you also pass `stt_progress_callback`, it fires verbatim
alongside — use it only if you need the un-rescaled STT values.

`import_artefact_bundle(path, progress_callback=...)` and
`import_artefact(data, progress_callback=...)` accept the same parameter,
emitting per-file / per-version `add` events with `index`/`total`. Progress
reporting is best-effort: exceptions raised inside a callback are swallowed and
never abort an import.
```
