
# 12 — Media and speech: image, video, music, TTS, STT, VLM

## Modality map

| Capability | Client method | Binding family |
|---|---|---|
| Text to image | `generate_image` | `tti_bindings/*` |
| Image edit | `edit_image` | `tti_bindings/*` |
| Text to speech | `generate_speech`, `generate_audio` | `tts_bindings/*` |
| Speech to text | `transcribe_audio`, `transcribe_audio_with_diarization` | `stt_bindings/*` |
| Text to music | `generate_music`, `edit_music`, `generate_song`, `generate_song_from_lyrics` | `ttm_bindings/*` |
| Text to video | `generate_video`, `edit_video` | `ttv_bindings/*` |
| Omni | `generate_omni` | multi-modality bindings |
| Vision query | `get_or_generate_image_description`, `find_available_vlm` | LLM with vision |

Each modality is a `LollmsClient` modality: `mount_*` registers a profile,
`switch_*` activates it, `ensure_*` force-instantiates it.

```python
client.mount_tti("local", {"binding_name": "sdcpp", "binding_config": {}})
client.switch_tti("local")
image = client.generate_image("a red bicycle", width=768, height=768)
```

## Image token accounting

Images consume context tokens. `client.count_image_tokens(image)` estimates the
cost for the active model; `get_context_status()["images"]` reports the totals
in the discussion. Use `suppress_images=True` to drop images from a turn.

## TTS: voice listing and capabilities

Every TTS binding implements:

- `list_voices()` — live daemon query with a static/local fallback; **never
  raises**. Returns a list of voice descriptors.
- `get_capabilities()` — a rich envelope with an `audio` block.

Reference capabilities in `src/lollms_client/tts_bindings/audio_cpp/presets.py`.

```python
tts = client.ensure_tts()
voices = tts.list_voices()
wav_path = client.generate_speech("Hello world.", voice=voices[0]["id"])
```

## STT

```python
text = client.transcribe_audio("meeting.wav")
diarized = client.transcribe_audio_with_diarization("meeting.wav")
```

Bindings: `whisper` (server-backed), `whispercpp`, `audio_cpp`, `lollms`.
`whisper` runs a local server under `stt_bindings/whisper/server/main.py`.

## Live streaming STT (`lollms_streaming_stt`)

A transport-agnostic live STT layer over any batch STT binding:

```python
from lollms_client import (
    StreamingSTTSession, StreamingSTTEvent,
    transcribe_stream, stream_transcribe_file,
    pcm_to_wav_bytes, binding_supports_native_streaming,
)
```

- `StreamingSTTSession` — the live session (sounddevice mic or push
  `pcm_to_wav_bytes`); rolling-window decode; word-level self-correction emits
  events.
- `transcribe_stream` / `stream_transcribe_file` — convenience helpers.
- `binding_supports_native_streaming(binding)` — capability probe.

The HTTP surface lives in `lollms_streaming_stt`: `GET /stt/health`,
`GET /stt/stream` (SSE), `WS /stt/stream`.

## Music (TTM) and mozart_ai

`mozart_ai` binding supports complete songs, inpaint passages, and stem loops.
See `docs/MOZART_AI_TTM_BINDING.md`.

## Video (TTV)

`generate_video` / `edit_video` accept a prompt, duration, resolution and
optional source. Render deadlines follow the long-running timeout policy — an
explicit `None`/`0`/`"off"` renders unbounded (see
`13-sandbox-secrets-ops.md`).

## Vision (VLM) queries

`client.find_available_vlm()` locates a vision-capable model;
`client.get_or_generate_image_description(image, prompt)` asks it about an
image. `has_vision_capability()` reports whether the active binding can take
images in the LLM prompt.

## Flags relevant to media

- `enable_image_generation` / `enable_image_editing` — default `True` when a
  TTI binding is configured.
- `enable_media_generation` — umbrella for the four media flags
  (`enable_generate_video`, `enable_edit_video`, `enable_generate_music`,
  `enable_edit_music`, `enable_synthesize_speech`).
- `enable_vlm_query` — default `False`.
- `enable_computer_use` — vision-gated desktop automation.

## Deep References

- `docs/TTS_BINDINGS.md`, `docs/STT_BINDINGS.md`, `docs/STT_IN_DISCUSSION.md`
- `docs/STREAMING_STT.md`
- `docs/TTV_VIDEO_GENERATION.md`, `docs/ttm_bindings.md`
- `docs/MOZART_AI_TTM_BINDING.md`
- `docs/AUDIO_CPP_BINDINGS.md`
- `docs/flags/enable_media_generation.md`, `docs/flags/enable_image_generation.md`
