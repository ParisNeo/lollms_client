
# 🎼 Mozart AI Text-to-Music Binding

Generate complete songs from a text prompt using the **Mozart AI** cloud API
through `lollms_client`. This binding is fully managed: it submits the job,
long-polls until the songs are ready, and streams back the audio bytes — all in
a single `generate_music()` call.

---

## 1. Overview

| Field | Value |
|---|---|
| Binding name | `mozart_ai` |
| Class | `MozartAITTMBinding` |
| Modality | Text → Music (`ttm`) |
| Backend | Remote REST API — `https://api.mozartai.com/v1` |
| Auth | Bearer token — `MOZART_API_KEY` or `api_key` parameter |
| Typical latency | 2–3 minutes per song request (returns 2 variants) |

Create your API key on the [Mozart AI Developer page](https://mozartai.com), then
export it:

```bash
# Linux / macOS
export MOZART_API_KEY="sk-..."
# Windows (PowerShell)
$env:MOZART_API_KEY = "sk-..."
```

---

## 2. Quickstart

### Direct binding (lowest level)

```python
from lollms_client.ttm_bindings.mozart_ai import MozartAITTMBinding

binding = MozartAITTMBinding(api_key="sk-...")   # or rely on MOZART_API_KEY

audio_bytes = binding.generate_music(
    "An upbeat synth-pop song about a summer road trip",
    format="mp3",
)
with open("road_trip.mp3", "wb") as f:
    f.write(audio_bytes)
```

### Through `LollmsClient` (recommended)

```python
from lollms_client import LollmsClient

client = LollmsClient(
    ttm_binding_profiles={
        "mozart": {
            "binding_name": "mozart_ai",
            "binding_config": {"api_key": "sk-..."},   # or omit -> MOZART_API_KEY
        },
    },
    ttm_model_profiles={
        "music": {
            "binding_profile_name": "mozart",
            "model_name": "mozart-ai",
            "is_default": True,
        },
    },
)

song = client.generate_music("A lofi beat with warm vinyl crackle and soft piano")
with open("lofi.mp3", "wb") as f:
    f.write(song)
```

---

## 3. How the binding talks to the API

Each generation follows the four-step Mozart AI workflow, handled transparently:

```
POST /v1/songs               → job id  (fresh idempotency-key, no double billing)
POST /v1/jobs/wait          → long-poll (≤25 s per call) until `all_settled`
POST /v1/songs/{id}/download→ signed URL (mp3 / wav / flac / m4a)
GET  <signed URL>           → audio bytes
```

The polling loop honours `until` (`"playable"` or `"complete"` — both currently
settle at the same moment) and stops as soon as the job is settled or raises a
`TimeoutError` after `max_poll_retries`.

---

## 4. Configuration (`binding_config` / constructor kwargs)

| Key | Type | Default | Description |
|---|---|---|---|
| `api_key` | str | `""` | Mozart AI bearer key. Falls back to the env var. **Secret.** |
| `api_key_env_var` | str | `"MOZART_API_KEY"` | Env var name used as fallback. |
| `base_url` | str | `"https://api.mozartai.com/v1"` | REST API base URL. |
| `output_dir` | str | `""` → `<data>/outputs/ttm/mozart_ai` | Where variants and single-save files are written. Both the default (`~/.lollms/data/outputs/ttm/mozart_ai`) and any custom path are created automatically. |
| `request_timeout` | int | `60` | Timeout (s) for individual HTTP requests. |
| `wait_seconds` | int | `25` | Long-poll duration per `/jobs/wait` call (capped at 25). |
| `max_poll_retries` | int | `20` | Poll attempts before raising `TimeoutError`. |
| `default_format` | str | `"mp3"` | Default audio container (`mp3`/`wav`/`flac`/`m4a`). |

---

## 5. Generation parameters (`generate_music` kwargs)

| Key | Type | Default | Description |
|---|---|---|---|
| `prompt` | str | *(required)* | Style, mood, subject of the song. |
| `format` | str | `default_format` | Audio container of the returned file. |
| `until` | str | `"playable"` | Job settle criterion (`playable` or `complete`). |
| `save_path` | str | `""` | Optional path where the primary song is written. |
| `save_all` | bool | `False` | Also download every variant (Mozart returns 2 per request). |
| `file_prefix` | str | `"mozart_song"` | Filename prefix used when `save_all=True`. |

> Mozart AI always produces a **full song with vocals**. Use the prompt to
> steer the style (e.g. "instrumental lo-fi beat", "spoken-word ambient").

---

## 6. Saving variants

Mozart AI returns **two songs per request**. To persist both, alongside
returning the first as bytes:

```python
audio = client.generate_music(
    "A driving rock anthem",
    save_all=True,
    file_prefix="rock_anthem",
)
# -> ~/.lollms/data/outputs/ttm/mozart_ai/rock_anthem_0.mp3
#    ~/.lollms/data/outputs/ttm/mozart_ai/rock_anthem_1.mp3
```

Pass `output_dir=` on the binding to override the destination; any missing
directories along the path (including custom ones) are created automatically.

---

## 7. Advanced endpoints

The binding exposes two further Mozart AI endpoints on the binding object
itself (the high-level client does not wrap them):

### `inpaint_song()` — rewrite a passage

Rewrite a **3–60 second** slice of an existing song, keeping the surrounding
music intact. The source song is untouched; two new songs are produced.

```python
new_audio = client.ttm.inpaint_song(
    source_song_id="song_abc123",
    start_seconds=30,
    end_seconds=45,
    prompt="Lift this section with a gospel choir",
    audio_format="mp3",
)
```

Validate the request yourself: the span must be 3–60 s and at least one of
`prompt` or `lyrics` must be provided.

### `create_stem()` — generate a bar-aligned loop

Generate a solo loop for one instrument, locked to a bar count (`8`, `16`, `32`
or `64` bars), a tempo and a key:

```python
bass_loop = client.ttm.create_stem(
    instrument="bass",
    bars=8,
    bpm=120,
    key="A",
    key_mode="minor",
    prompt="Warm deep house bassline",
    audio_format="wav",
)
```

---

## 8. Validating your key

```python
profile = client.ttm.get_me()
print(profile)   # 200 + account payload == key works
```
---

## 9. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `Missing Mozart AI API key` | No key in config or env | Set `api_key` or `MOZART_API_KEY`. |
| `Unsupported audio format` | Typo in `format` | Use `mp3`, `wav`, `flac` or `m4a`. |
| `TimeoutError` | Song still rendering | Raise `max_poll_retries`; generation takes 2–3 min. |
| `Inpaint passage must span…` | Span outside 3–60 s | Adjust `start_seconds` / `end_seconds`. |
| `Stem length must be one of…` | Invalid `bars` | Use `8`, `16`, `32` or `64`. |
| `generate_music` raises `RuntimeError` | No default TTM profile | Add `is_default: True` to one TTM model profile. |

---

## 10. See also

- `skills/mozart_ai_ttm/SKILL.md` — compact agent-facing reference.
- `examples_perso/mozart_ai_music_demo.py` — runnable end-to-end example (explicit client setup).
- `examples_perso/mozart_ai_global_env_demo.py` — loads the client from the global lollms config, prompts you for a song, and saves it.
- `src/lollms_client/ttm_bindings/mozart_ai/description.yaml` — machine-readable metadata.
- `docs/phenix_docs/TTM_MUSIC_AND_SONGS.md` — local Diffusers TTM bindings.
