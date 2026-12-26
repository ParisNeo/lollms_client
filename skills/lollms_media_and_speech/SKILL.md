---
name: Lollms Media and Speech
description: Generate images, video, music and speech, transcribe audio, and query a VLM — with the exact modality calls and their gating flags.
author: ParisNeo
version: 1.0.0
category: lollms_client/modalities
tags: [lollms_client, tti, tts, stt, ttm, ttv, vision, media]
visibility: loadable
modifiable: true
---

# Lollms Media and Speech

**When to use this skill**
- The app must produce images, video, music, or speech.
- You need transcription or diarisation.
- A media call silently does nothing because the binding is missing.

Verified against the `LollmsClient` modality methods and `docs/STT_BINDINGS.md`,
`docs/TTV_VIDEO_GENERATION.md`, `docs/phenix_docs/TTM_MUSIC_AND_SONGS.md`.

---

## 1. Modality map

| Modality | Suffix | Client methods |
|---|---|---|
| Text → image | `tti` | `generate_image`, `edit_image` |
| Text → speech | `tts` | `generate_audio` (= `generate_speech`), `edit_speech` |
| Speech → text | `stt` | `transcribe_audio`, `transcribe_audio_with_diarization` |
| Text → music | `ttm` | `generate_music`, `edit_music`, `generate_song`, `generate_song_from_lyrics` |
| Text → video | `ttv` | `generate_video`, `edit_video` |
| Any → any | — | `generate_omni` |

Each is configured with its own pair of profiles:

```python
from lollms_client import LollmsClient

client = LollmsClient(
    tti_binding_profiles={"sd": {"binding_name": "diffusers", "binding_config": {}}},
    tti_model_profiles={"default": {"binding_profile_name": "sd", "model_name": "stabilityai/sdxl-turbo", "is_default": True}},
    tts_binding_profiles={"piper": {"binding_name": "piper_tts", "binding_config": {}}},
    tts_model_profiles={"default": {"binding_profile_name": "piper", "is_default": True}},
)
```

Exactly one `is_default: True` per modality; the rest mount lazily via
`switch_tti()`, `switch_tts()`, `switch_stt()`, `switch_ttm()`, `switch_ttv()`.

---

## 2. Images

```python
result = client.generate_image("a lighthouse at dusk, oil painting", width=768, height=768)
edited = client.edit_image("make it snow", image_path="lighthouse.png")
```

- Every call first runs `ensure_tti()`; if no TTI binding and no TTI profile
  exists it raises
  `RuntimeError("TTI binding not initialized and no profiles available for lazy mounting.")`.
- `client.get_tti_engine_status()` tells you whether the engine is warm.

### Inside a turn

The model uses tags, not tools:

```text
<generate_image name="lighthouse.png" width="1280" height="720">a lighthouse at dusk</generate_image>
<edit_image name="snow.png" sources="lighthouse.png" width="1920" height="1080">make it snow</edit_image>
```

`width`/`height` are **required for any resize or aspect-ratio change** — the
engine renders at the tag's dimensions, so omitting them silently keeps the
source size. Common ratios: 16:9 → 1920×1080, 1:1 → 1024×1024, 9:16 → 1080×1920,
4:3 → 1024×768.

`<artifact type="image">` does **not** create an image — it writes a text file.
After generating, the pixels are attached to the next round when the model has
vision; otherwise use `<unlock_file>` on the produced path.

Flags: `enable_image_generation` (default `True`), `enable_image_editing`
(follows generation when left `None`).

---

## 3. Speech synthesis

```python
audio = client.generate_audio("Hello from lollms_client.")
speech = client.generate_speech("Same call, alias.")   # alias of generate_audio
```

Lists and switching: `list_models()` aggregates every mounted modality.

In a turn: `<synthesize_speech>` behind `enable_synthesize_speech` (default
`False`).

---

## 4. Transcription

```python
text = client.transcribe_audio("meeting.wav")
diarised = client.transcribe_audio_with_diarization("meeting.wav")
```

Bindings: `whisper` (server-backed), `whispercpp`, `lollms`. Whisper servers are
started on demand and persist a token/pid next to their log in the data folder.
`enable_vlm_query` is unrelated — it is the vision fallback tool.

### Live (streaming) transcription

Every STT binding also does **real-time** transcription with self-correction —
live partials, revisions as the tail is corrected, then a `final` — over the
batch `transcribe_audio` contract by default:

```python
session = client.stt.open_stream_session(on_event=print)
session.start()                        # microphone; or start_push_mode() + feed_pcm()

for event in client.stt.stream_transcribe(chunks):    # 16 kHz mono int16 PCM
    if event.kind == "final":
        print(event.text)
```

A binding with a native streaming engine overrides `open_stream_session` /
`stream_transcribe` and reports `supports_native_streaming() == True` — the
WebUI adapters (SSE / WebSocket via `build_stt_router`) and the
`tool_transcribe_stream` agent tool route through the binding, so the override
wins everywhere. Full details: `docs/STREAMING_STT.md`.

---

## 5. Music and video

```python
song = client.generate_music("ambient, 90 bpm, warm pads", duration=30)
song2 = client.generate_song_from_lyrics("[verse]\n…")
video = client.generate_video("a paper boat drifting down a stream", duration=5)
```

TTM bindings: `audiocraft`, `beatoven_ai`, `diffusers`, `lollms`, `mozart_ai`,
`replicate`, `stability_ai`, `suno_ttm`, `topmediai`.
(Mozart AI also offers inpaint + stem endpoints — see `skills/mozart_ai_ttm`.)
TTV bindings: `diffusers`, `lollms`, `novita_ai_ttv`, `sd.cpp`, `vllm_omni`.

Turn flags `enable_generate_video`, `enable_edit_video`,
`enable_generate_music`, `enable_edit_music` all default to `False`.

---

## 6. Omni

`client.generate_omni(...)` routes to a binding that accepts mixed input/output
modalities. `vllm_omni` appears across TTS/TTI/TTV for exactly this reason.

---

## 7. Gating summary

| Capability | Turn flag | Default | Needs |
|---|---|---|---|
| Image generation | `enable_image_generation` | `True` | a TTI binding |
| Image editing | `enable_image_editing` | follows generation | a TTI binding |
| Speech | `enable_synthesize_speech` | `False` | a TTS binding |
| Music | `enable_generate_music` / `enable_edit_music` | `False` | a TTM binding |
| Video | `enable_generate_video` / `enable_edit_video` | `False` | a TTV binding |
| VLM fallback tool | `enable_vlm_query` | `False` | a vision-capable model |
| Desktop control | `enable_computer_use` | `False` | **vision** + the LCP binding |

`result["tti_available"]` reports whether image generation is reachable.

---

## 8. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `TTI binding not initialized` | no TTI profile | add `tti_binding_profiles` + a default model profile |
| Generated "image" is a text file | `<artifact type="image">` | use `<generate_image>` |
| Edit does not change the aspect ratio | missing `width`/`height` | put dimensions in the tag attributes |
| Model cannot see the result | model has no vision | `<unlock_file>path</unlock_file>` or query a VLM |
| Speech call returns nothing | TTS profile missing | configure `tts_binding_profiles` |
| Transcription hangs | whisper server cold start | warm it once; check the token/log in the data folder |
| OOM switching chat → image | two local models resident | `cooperative_vram_management=True` |

## Deep References
Load these from the repository when you need exhaustive detail:
- `docs/STT_BINDINGS.md` — speech-to-text bindings and servers
- `docs/STREAMING_STT.md` — real-time (streaming, self-correcting) STT + WebUI adapters
- `docs/TTV_VIDEO_GENERATION.md` — video generation pipeline
- `docs/phenix_docs/TTM_MUSIC_AND_SONGS.md` — music and song generation
- `docs/flags/enable_media_generation.md` — consolidated media walkthrough
- `docs/IMAGE_TOKEN_ACCOUNTING.md` — how images are charged against the context
