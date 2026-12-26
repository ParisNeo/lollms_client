
# Speech-to-Text inside a Discussion and a Personality

How the STT binding is reached from the two model-facing surfaces
(`LollmsDiscussion` and `LollmsPersonality`), what the tools accept, and the
call contract they obey. This page is the integration layer; the binding-level
reference (diarization, streaming, whisper daemons, FFmpeg) lives in
[`STT_BINDINGS.md`](STT_BINDINGS.md).

Related pages:
- [`STT_BINDINGS.md`](STT_BINDINGS.md) — the binding contract (`transcribe_audio`,
  `transcribe_audio_with_diarization`, `compose_transcript`)
- [`STREAMING_STT.md`](STREAMING_STT.md) — real-time self-correcting transcription
- [`BINDING_MODALITY_TOOLS.md`](BINDING_MODALITY_TOOLS.md) — the per-modality
  tool admission gate that decides *when* the STT tool is exposed
- [`flags/enable_media_generation.md`](flags/enable_media_generation.md) — the
  media toggle family

## 1. The three entry points

| Surface | Entry point | What you get |
|---|---|---|
| **Discussion** (direct API) | `discussion.transcribe_audio("meeting.wav")` | transcript text, plus the transcript written into the workspace and registered as an artefact |
| **Discussion** (tool) | `tool_speech_to_text` from the `stt_tools` LCP library | a callable the model can invoke during `chat()` |
| **Personality** (tool) | `tool_speech_to_text` from `BindingToolsBuilder.build_tools(...)` | a callable handed to the personality's tool registry |

All three resolve the STT binding the same way, call the **canonical binding
API**, and accept the same two output modifiers: `timestamps` and `diarize`.

## 2. `LollmsDiscussion.transcribe_audio`

```python
discussion.transcribe_audio(
    audio_path,              # absolute, or relative to the discussion workspace
    *,
    diarize=False,           # group turns into <Speaker N> blocks
    timestamps=False,        # prefix each line with [HH:MM:SS]
    granularity="seconds",   # "seconds" | "milliseconds"
    participants=None,       # optional speaker names, in order of appearance
    model=None,              # force an STT model name
    profile=None,            # mount a specific STT profile alias
    save_transcript=True,    # write the transcript + register the artefact
    transcript_format="md",  # "md" | "txt"
    commit=True,             # persist the discussion after the artefact is added
)
```

**Returns** a dict — never raises for a normal failure:

```python
{
    "success": True,
    "transcript": "Hello everyone.",
    "artefact": "meeting.md",
    "error": None,
}
```

`save_transcript=True` (the default) writes the transcript next to the audio
(`meeting.wav` → `meeting.md`) and registers it as a `TREE_UNLOCKABLE` document
artefact via `self.artefacts.add(...)`, then `self.touch()` + optional
`self.commit()`. The artefact is unlocked on demand — the transcript text is
**not** injected into the conversation context, so a long meeting does not
bloat the window.

```python
# Plain transcription
res = discussion.transcribe_audio("standup.wav")
print(res["transcript"])

# Diarized + timestamped, pushed straight into the model's context
res = discussion.transcribe_audio(
    "standup.wav", diarize=True, timestamps=True, save_transcript=False
)
```

An audio path that does not exist, an unavailable binding, or an empty
transcript all return `{"success": False, ..., "error": "…"}` with an
actionable reason (see §5).

## 3. The STT tools

### `tool_speech_to_text` (batch)

```python
tool_speech_to_text(
    audio_path,            # path to the audio file
    language="",           # optional ISO language hint
    timestamps=False,      # prefix each line with [HH:MM:SS]
    diarize=False,         # group turns into <Speaker N> blocks
    participants="",       # comma-separated speaker names
)
```

The LCP library version (`stt_tools`) resolves the binding from the tool
`env` or the `lollms_client_instance` and lazy-mounts it when needed; the
personality version (`BindingToolsBuilder._make_stt_tool`) takes the file name
relative to the workspace and the already-resolved binding.

Both return `{"success": True, "output": "…", "transcript": "…"}` or
`{"success": False, "error": "…"}`.

### `tool_transcribe_stream`

The `stt_tools` library also exposes `tool_transcribe_stream`, which replays a
**16 kHz mono 16-bit PCM WAV** through the rolling-window, self-correcting
streaming pipeline and returns the final transcript plus the full event trace
(partials, revisions, commits). See [`STREAMING_STT.md`](STREAMING_STT.md).

## 4. The canonical call — and the bug it fixes

Real STT bindings (`whisper`, `whispercpp`, `audio_cpp`, `lollms`) expose:

- `transcribe_audio(source, model=, timestamp=, time_granularity=, …)`
- `transcribe_audio_with_diarization(source, participants=, model=, …)`
- `compose_transcript(segments, timestamp=, granularity=, diarize=)` — the
  single formatter all four output modes go through

They do **not** expose `transcribe(audio=bytes)` or `speech_to_text(...)`. Both
STT tools used to probe those historical names, so on a live binding they
always failed with *"STT binding has no transcribe/speech_to_text method."* —
a dead tool behind a passing admission gate (the same name-mismatch class as
the TTS `generate_speech`/`generate_audio` split).

The tools now call `transcribe_audio` (with a `speech_to_text` / `transcribe`
fallback for third-party bindings, and a legacy `audio=<bytes>` retry on a
`TypeError`). Closer inspection of the failure line, not the gate, is what
finds this class of bug.

## 5. Lazy mounting

An STT profile that is present but has **no `is_default` flag** leaves
`client.stt is None` — the core mounts the first profile on demand. Both tools
therefore resolve the binding through, in order:

1. `client.get_modality_binding("stt", profile)` (when available)
2. `client.ensure_stt()` (mounts the default or first registered profile)
3. `getattr(client, "stt", None)`

Never hand `getattr(client, "stt", None)` to a tool builder and stop there: a
configured-but-unmounted binding yields `None` and the tool dies with *"No STT
binding mounted."*

## 6. Failure diagnostics

When `success` is `False`, the error names the real blocker:

| Error | Meaning |
|---|---|
| `Audio file not found: <path>` | the path does not exist (nor under the workspace) |
| `STT unavailable — no STT binding or profile is configured.` | `client.stt is None` and no `stt_model_profiles_registry` |
| `STT unavailable — a STT profile is registered but its binding could not be mounted.` | the profile exists but instantiation failed — check `client._binding_init_errors["stt"]` |
| `Transcription failed: <exc>` | the binding raised (bad file, missing model, engine crash) |
| `Transcription produced no text.` | the binding returned an empty transcript |

Check in this order: (1) is the binding/profile configured, (2) is the toggle on
(see [`BINDING_MODALITY_TOOLS.md`](BINDING_MODALITY_TOOLS.md) §1), (3) is a
tools binding present for the discussion tier.

## 7. Command-line parity

`python -m lollms_client.stt_test` reproduces exactly this pipeline without a
discussion or a model — the manual diagnostic for "my STT binding is configured
but the chat path fails":

```bash
python -m lollms_client.stt_test meeting.wav
python -m lollms_client.stt_test meeting.wav --format md --timestamps
python -m lollms_client.stt_test meeting.wav --diarize --participants Alice,Bob
```

Its counterpart for the reverse direction is `python -m lollms_client.tts_test`.

## 8. Code map

| File | Responsibility |
|---|---|
| `lollms_discussion/_mixin_core.py` | `LollmsDiscussion.transcribe_audio` (discussion API + artefact registration) |
| `tools_bindings/lcp/default_tools/stt_tools/TOOLS.py` | `_resolve_stt`, `_transcribe`, `tool_speech_to_text`, `tool_transcribe_stream` |
| `lollms_personality/lollms_personality.py` | `BindingToolsBuilder._make_stt_tool`, the lazy mount in `build_tools` |
| `lollms_stt_binding.py` | the canonical contract + `compose_transcript` |
| `stt_test.py` | the CLI parity command |
| `test/test_stt_discussion_and_personality.py` | the two-tier contract (canonical call, diarization, artefact, lazy mount) |
| `test/test_stt_test_command.py` | the CLI contract |
