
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

```python
turns = stt.transcribe_audio_with_diarization(
    "interview.wav",
    participants=["Alice", "Bob"],        # names in order of appearance
    voice_samples={"Alice": "alice_10s.wav"},  # optional biometric matching
)
# -> [{"speaker": "Alice", "start": 0.0, "end": 4.5, "text": "..."}, ...]

rendered = stt.transcribe_diarized_text(
    "interview.wav",
    participants=["Alice", "Bob"],
    timestamp=True,
)
```

Bindings without native diarization still support `transcribe_diarized_text`
through the base fallback (single speaker wrapping `transcribe_audio`).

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
