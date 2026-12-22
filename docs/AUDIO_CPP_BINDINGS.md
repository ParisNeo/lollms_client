
# audio.cpp Bindings — TTS & STT (Design, Operations & Hard-Won Lessons)

This document captures how the **audio.cpp** local bindings work for
Text-to-Speech (`tts_bindings/audio_cpp`) and Speech-to-Text
(`stt_bindings/audio_cpp`), the **shared-server (service-sharing) doctrine** they
follow, the **voice-assistant demo** pipeline, and the root causes of the bugs
that surfaced while hardening the real-time mic loop. Read this before modifying
either binding or `examples/simple/simple_stt_llm_tts_demo.py`.

---

## 1. What audio.cpp is & why we wrap it

[audio.cpp](https://github.com/0xShug0/audio.cpp) is a pure C++/ggml inference
engine for audio models (TTS voice families, ASR, etc.) with **no Python ML
stack**. It ships two native binaries per release:

| Binary | Role |
|---|---|
| `audiocpp_cli` | One-shot: run a task (`--task tts` / `--task asr`), load a GGUF, run, exit. |
| `audiocpp_server` | Long-lived HTTP daemon exposing OpenAI-style `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`, `/v1/tasks/unload_all_models`, `/health`. |

The bindings drive these prebuilt binaries — **we never assume the user has
build tools**. `runtime.py` prefers a GitHub-release prebuilt archive and only
falls back to a CMake build.

### Binding contract (per modality)
`LollmsTTSBindingManager._load_binding` / `LollmsSTTBindingManager._load_binding`
require the package's `__init__.py` to expose a class named by the module's
`BindingName` string:

- TTS: `AudioCppTTSBinding`
- STT: `AudioCppSTTBinding`

### File layout (identical shape for both modalities)
```
<modality>_bindings/audio_cpp/
  __init__.py        # the Binding class
  description.yaml   # metadata, global_input_parameters, model_input_parameters, commands
  zoo.yaml           # curated model catalogue (repo/file/size/voices/cloning/tags)
  presets.py         # families, quantisation ladder, backend/accel tables (pure logic)
  runtime.py         # locate/install prebuilt CLI, run_env, device probing, eSpeak
  hub.py             # zoo loader, Hugging Face download, user profiles.json
  cli.py / __main__.py  # python -m lollms_client.<modality>_bindings.audio_cpp <cmd>
  README.md          # agent-facing usage notes
```
The STT package **reuses** the TTS `runtime.py` (CLI locator/installer + `run_env`)
and `hub.py` download machinery — one code path for locating the binary and
fetching models.

---

## 2. Model zoo & downloads

`zoo.yaml` holds a curated list of `audio-cpp/audio.cpp-gguf` GGUF packages. The
loader normalises each entry to a dict including `id`, `repo`, `file`, `voices`,
`languages`, **`cloning: bool`**, and `tags`. Voices are a *per-model* attribute,
not models themselves.

### `model` vs `voice` — the subtle identity rule
- A **profile** carries `model_name` (the zoo id / file) **and** `voice_id` (a
  preset voice for that model).
- `list_models()` returns **models/installable zoo ids** — never voices.
- `list_voices()` returns the active model's voices (e.g. Kokoro →
  `af_heart, am_adam, …`).
- **Tolerance**: `_resolve_model_file()` detects when `model_name` was mistakenly
  set to a *voice* id (a legacy wizard bug) and falls back to the installed
  model, using the voice as the `--voice-id` hint. So `model_name="am_adam"`
  still synthesizes with `kokoro` + voice `am_adam`.

### Zoo-index tolerance (backend integration contract)
The simplified_lollms backend's `_install_from_zoo_task` can call
`method(index, **kwargs)` where `method` resolves to `install_model` and `index`
is the **integer list position** — not a model id. Both bindings' `download_model`
(and thus `install_model` / `pull_model`) accept an **int or numeric-string** as
the first positional and delegate to `download_from_zoo(index=…)`.
> Regression guarded: `download_model(0)` must resolve to `zoo[0]`, not crash on
> `"/" in model_name` (`TypeError: argument of type 'int' is not a container`).

### CLI install wizard
`python -m lollms_client.tts_bindings.audio_cpp <check|install-runtime|list-devices|list-models|list-voices|download|setup|synthesize|zoo|commands>`
(and the same shape for `stt_bindings.audio_cpp`, with `transcribe` instead of
`synthesize`). `install-espeak` installs eSpeak-ng via pipmaster (no build
tools) — needed by kokoro-family TTS.

---

## 3. Service-sharing doctrine (PER-ROLE SHARED DAEMON)

> **Doctrine:** if a binding can reach a long-lived daemon, it **attaches to an
> already-running one** instead of spawning a duplicate. One daemon per role per
> machine, reused across processes and runs.

Implemented in `tts_bindings/audio_cpp/server.py` (`AudioCppSharedServer`),
shared by BOTH the TTS and STT bindings (the STT binding imports it).

### Design
- **Stable deterministic port** per role (`_stable_port(role:root:model)` hashed
  into a fixed range, persisted to `<root>/audiocpp_<role>_server.port`). The
  same model+role always maps to the same port, so any caller can find it.
- **`ensure()`**: probes `GET /health`.
  - Healthy → **`"attached"`** (reuses the running daemon; no duplicate spawn).
  - Not running → spawns under a FileLock (`audiocpp_<role>_server_spawn.lock`),
    **detached** (`CREATE_NO_WINDOW` / new session on Windows), waits until
    `/health` is OK → **`"started"`**.
- **`shutdown()`**: POSTs `/v1/tasks/unload_all_models` (frees the resident
  model). It kills the process **only if this instance spawned it**; a shared
  daemon it merely attached to is intentionally left alive for the next caller.
  Returns `True` when the unload was acknowledged.

### Resource-manager hooks (both bindings)
`resource_priority`, `resource_port`, `resource_unload_endpoint`
(`/v1/tasks/unload_all_models`), `resource_footprint`, `is_server_running`,
`ensure_server_is_running`, `start_server`, `shutdown_server`, `release_resources`.

### ⚠️ Model id in daemon payloads = the FAMILY, not the profile name
The daemon advertises models by **family** (`/v1/models` → `id: "kokoro_tts"`,
`"qwen3_asr"`). The `model` field of `/v1/audio/speech` and
`/v1/audio/transcriptions` **must be the family**. Sending the binding profile
name (`kokoro_82m`) returns **HTTP 400**. `AudioCppSharedServer` carries
`self.family` (from the binding's `_family_for`) and uses it in the payload.
> Regression guarded: a pooled `speech()` with the profile name returned 400; the
> fix was to route through the shared-server descriptor (`self.daemon.family`).

### STT daemon requests
`POST /v1/audio/transcriptions` with `{"model": "<family>", "audio": "<abs wav>"}`
→ `{"text": "...", "timing": {...}}`. Pass an **absolute** WAV path (the daemon
is a separate process; relative paths resolved against its cwd fail with
"could not open WAV input"). STT accepts the WAV directly — no ffmpeg needed if
it is already 16 kHz mono PCM.

### Remote LLM bindings
`LollmsBinding` (DeepSeek, etc.) is **remote** — `resource_port()` returns
`None`; there is no local daemon to attach to. Service-sharing only applies to
the local audio daemons.

---

## 4. Voice assistant demo pipeline

`examples/simple/simple_stt_llm_tts_demo.py` — **Speech → LLM → Speech**, fully
local except the LLM. Helper modules:

| File | Role |
|---|---|
| `_audio_servers.py` | `ServerPool` — attach-or-start wrapper over the shared TTS/STT daemons (`_BoundServer` delegates to `binding._shared_server()`). HUD shows `attached/started :port` per role. |
| `_live_mic.py` | `LiveMic` — continuous `sounddevice.InputStream` state machine: VAD onset, micro-pause, full-stop, barge-in. |
| `_mic.py` | Simple fixed/`@`VAD recording helper for the one-shot STT examples. |

### LiveMic state machine (`_live_mic.py`)
- `_audio_cb` (real-time thread) → `_ingest` (under `_lock`) — VAD onset →
  `speech` state (emits `barge_in` if the assistant is talking).
- `_run` (controller thread) → `_tick_locked`:
  - **micro-pause** (`pause_seconds`) → emits `pause` (once per utterance) with
    an audio snapshot so the demo can *pre-transcribe*.
  - **full stop** (`silence_seconds`) → emits `turn_end` with the full audio.
- `barge_in_event` (a `threading.Event`) is **set directly from the audio
  thread** on a barge-in so it interrupts playback live (not only after the
  callback loop sees it).
- `listening_for_barge_in` toggles the "talking over the assistant" mode.

### Turn-end intelligence
- `_is_filler(text)` — only hesitation ("um", "uh", "hmm", "you know") → **do
  not** call the LLM; wait for more speech.
- `_is_incomplete(text)` — a dangling trailing word (`to`, `and`, `the`, `a`,
  `can you`, …) → the sentence isn't finished → wait (extend the silence).
- `_is_stop(text)` — stop words ("stop", "quit", "goodbye", …) → end the loop.

### Streaming reply + sentence-by-sentence TTS
`_speak_streaming` streams the LLM answer (`llm.generate_text(stream=True,
streaming_callback=_cb)`), splits tokens into sentences (`_split_sentences`),
and a **worker thread** synthesizes and plays each chunk in order, so speech
starts before the full reply is done. The live reply text is echoed to the real
stdout (the LLM call runs under `_suppressed()` = `redirect_stdout`).

### Live-mic loop (`_run_loop`)
One InputStream the whole session; `next_event()` drives: `pause` →
speculative STT; `turn_end` → full STT → filler/incomplete guards → `_reply_turn`
(LLM + streaming TTS + playback) with `mic.listening_for_barge_in=True`; `barge_in`
→ set `interrupt_event` to cut the reply.

---

## 5. Bugs found & root causes (hard-won lessons)

These are the non-obvious failures that cost the most time. Keep them in mind
when touching the demo or the audio bindings.

### 5.1 `_split_sentences` hung on short fragments
`_MIN_CHUNK_CHARS` was 24; a sentence like `"Hi!"` was shorter, so the held
fragment was re-prepended and the loop re-matched the same split forever. Fix:
lower `_MIN_CHUNK_CHARS` (→ 8) and merge a too-short tail into the next chunk
instead of looping. `flush=True` emits the remainder at end of stream.

### 5.2 Premature turn-end on incomplete sentences ("I need to.")
The LLM answered though the user hadn't finished. Fix: `_is_incomplete()` treats
a trailing dangling word/conjunction/preposition as "keep waiting".

### 5.3 `_is_filler` vs `_is_incomplete`
Filler-only utterances ("um, uh") must not reach the LLM; incomplete ones
("…the weather is") must wait rather than answer.

### 5.4 Stale barge-in poisoning the next turn
`interrupt_event` is shared across turns. If a previous reply was barged-in, the
event stayed set and the **next** turn's TTS worker dropped every chunk
(silently). Fix: `_reply_turn` clears `interrupt_event` at the start of every
reply.

### 5.5 `_play_wav` double-play / leaked thread
With `stop_event`, the poll loop was `while sd.get_stream().active:`. After
natural playback end `sd.get_stream()` can be `None` → `AttributeError` →
caught → fell through to the **winsound** fallback, which replayed the clip on a
helper thread (double audio + a leaked thread). Fix: guard
`stream is None or not stream.active`.

### 5.6 Unbounded `worker.join()` froze the conversation
A slow/hung TTS chunk left `worker.join()` blocking forever. Fix: bounded
`worker.join(timeout=args.tts_worker_timeout)` (now 30s) + a shorter per-chunk
`--tts-chunk-timeout` (30s) so a stuck chunk fails fast; on timeout set
`_interrupted` and continue.

### 5.7 🔴 THE real hang: user callback ran under the audio-callback lock
The most stubborn "stucks after a couple of rounds / PC slows over time" bug.
`LiveMic._state_locked` / `_emit_locked` invoked the user's `on_state` /
`on_event` callbacks **while holding `self._lock`** — and `_lock` is the **same
lock the real-time `sounddevice` audio callback (`_audio_cb`) acquires**. The
demo's `on_state` does `sys.stdout.write` (blocking I/O); under terminal
contention (streaming echo + TTS + playback logging) the audio callback blocked
on the lock → capture starved → no new `turn_end` → the demo wedged, and the
starved PortAudio callback queue / growing thread churn made the PC sluggish.

**Fix — deferred callbacks:** `_state_locked` / `_emit_locked` now **append a
closure to `self._pending_cbs`** instead of calling the user callback under the
lock. The lock-holding entry points (`_audio_cb`, `_run`, `start`) call
`_drain_callbacks()` **after releasing the lock**. Result: the lock is held for
~0.03 ms even with a 50 ms slow `on_state`. **Never invoke a user callback while
holding a lock shared with a real-time audio thread.**

### 5.8 Fixed temp files, not a growing list
The loop originally appended every `.spec.wav` / `.turn.wav` to a `temp_paths`
list cleaned only at session end. Those are reused filenames (overwritten each
turn); the list itself just grew. Fix: drop the list; delete the two fixed temp
files in `finally`.

### 5.9 `LollmsClient.chat` is not `chat(str)`
`client.chat(discussion, ...)` needs a `LollmsDiscussion`, not a prompt string
(`AttributeError: 'str' object has no attribute 'chat'`). For a simple one-shot
reply use `client.generate(text, system_prompt=...)` — returns a `str`.

### 5.10 Module bootstrap & data paths
- The binding imports are heavy only in the sense that they touch the system
  dir; `sysroot = self.get_system_dir()` + `resolve_system_path()`,
  `models_path = <data>/<modality>_models/audio_cpp`, runtime root
  `~/.lollms_client/audio_cpp`. There is **no** `get_lollms_data_folder` helper —
  use `self.get_system_dir()`.
- `pipmaster` is used (`pm.ensure_packages([...])`) to install `requests` /
  `sounddevice` / `espeakng-loader` on demand without requiring build tools.

### 5.11 eSpeak-ng for Kokoro-family TTS
Kokoro needs an eSpeak-ng shared lib + data dir. `runtime.find_espeak()` locates
`espeakng_loader`'s bundled `espeak-ng.dll` and data dir; `run_env(cli)` sets
`AUDIOCPP_ESPEAK_LIBRARY` / `AUDIOCPP_ESPEAK_DATA`. `install-espeak` (pipmaster)
installs `espeakng-loader` with no system package manager.

### 5.12 Backend `install_model(int)` crash
See §2 "Zoo-index tolerance" — the simplified_lollms backend passes the zoo
list index as the first positional to `install_model`; the bindings now accept
int / numeric-string indices.

---

## 6. Diagnostic tooling

### `LOLLMS_AUDIO_DEBUG=1`
Gated trace to **stderr** (`[LOLLMS_DEBUG] …`): turn start + thread count,
`llm.generate_text` start/done + token count, TTS worker join + joined flag. A
**watchdog** dumps every thread's stack (`sys._current_frames`) if the TTS worker
is still alive ~half-way through the join timeout, so a hang's exact blocking
call is visible.

```powershell
$env:LOLLMS_AUDIO_DEBUG = "1"
python examples\simple\simple_stt_llm_tts_demo.py
# ... reproduce ... then:
Remove-Item Env:LOLLMS_AUDIO_DEBUG
```

### Shared-daemon health
`GET http://127.0.0.1:<port>/health` for the TTS/STT daemons (ports printed in
the demo HUD as `attached/started :<port>`). `POST /v1/tasks/unload_all_models`
frees the resident model without killing a shared daemon.

### Useful CLI checks
```bash
python -m lollms_client.tts_bindings.audio_cpp check
python -m lollms_client.tts_bindings.audio_cpp list-devices --json
python -m lollms_client.tts_bindings.audio_cpp zoo --json
python -m lollms_client.tts_bindings.audio_cpp synthesize --text "Hello" --out output/hi.wav
python -m lollms_client.stt_bindings.audio_cpp check
python -m lollms_client.stt_bindings.audio_cpp transcribe --audio speech.wav
```

---

## 7. Known operational notes

- **Backends**: `cpu`, `cuda`, `hip`/`rocm`, `vulkan`, `metal`, `webgpu`,
  `sycl`, `best`; aliases `auto→cuda` (or best available), `gpu→best`,
  `npu/intel→sycl`, `amd→rocm`. Per-profile `backend/device/device_name/threads`
  let a low-VRAM box pin a small model to CPU while a big one uses the GPU.
- **Cloning**: `zoo.yaml` marks cloning-capable models (`chatterbox`,
  `qwen3_tts_base`) with `cloning: true`. `generate_audio(text,
  reference_audio=…, reference_text=…)` (a reference clip implies
  `task=clon`), or the `clone_voice(text, reference_audio, reference_text=None)`
  convenience helper; CLI `synthesize --task clon --reference-audio …`.
- **Examples write to `output/`** (git-ignored): `output/tts_output.wav`,
  `output/reply.wav`, `output/cloned.wav`. Custom `--out` parents are created
  automatically.

### 5.13 Barge-in echo: the assistant barged in on itself (duplicate turns)
Symptom seen in the live transcript: after "Thank you." the loop emitted **the
same turn twice**, and interrupting the reply produced confused/duplicated turns.

**Root cause:** the mic stays open during playback (that's how barge-in works),
so the assistant's **own TTS output through the speakers bleeds back into the
mic**. With a single `vad_threshold` (~350 RMS), that playback bleed was
classified as "speech" → onset while `listening_for_barge_in=True` → the
assistant fired `barge_in` **on itself**, cut its own reply, then the echo tail
was captured as a `turn_end` utterance → transcribed → **answered its own
words**, producing duplicate turns. Any brief blip or the `sd.play` onset
transient also tripped it.

**Fix — three layers of echo resistance:**
1. **Louder, sustained barge-in gate** (`_live_mic.py`): while
   `listening_for_barge_in`, onset is gated on a **separate, higher**
   `barge_in_vad_threshold` (default `2.6 × --vad-threshold`, i.e. ~900 RMS) and
   a **sustained** `barge_in_min_ms` (default 280 ms). Quiet playback bleed
   (~400 RMS) and short blips never arm a barge-in; only real, loud, sustained
   user speech does. `_barge_consec_ms` is the accumulator; the normal
   `_consec_speech_ms`/`onset_ms` path is bypassed while armed.
2. **Echo-transcript drop** (`simple_stt_llm_tts_demo.py::_is_echo_of`): remember
   the last assistant reply (`_LAST_REPLY`); if a `turn_end` transcript is a
   normalized **substring of** (or equal to) that reply, it's the speaker echoing
   the assistant → drop it ("that sounded like my own voice — ignoring") instead
   of starting a new turn.
3. **Per-reply `interrupt_event` clear** (§5.4) so a stale barge-in never poisons
   the next reply's TTS worker.

**Tunables** (mic gain varies by machine): `--barge-in-vad <rms>` and
`--barge-in-min-ms <ms>` override the defaults; `--no-barge-in` disables it
entirely. If the assistant still self-interrupts on a loud speaker, raise
`--barge-in-vad`; if real interruptions are ignored on a quiet mic, lower it.
