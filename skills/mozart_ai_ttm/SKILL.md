
---
name: Mozart AI Text-to-Music
description: Generate complete songs, inpaint passages, and create stem loops with the Mozart AI TTM binding — exact config, kwargs, and pitfalls.
author: ParisNeo
version: 1.0.0
category: lollms_client/modalities
tags: [lollms_client, ttm, music, mozart_ai, songs, stems]
visibility: loadable
modifiable: true
---

# Mozart AI Text-to-Music

**When to use this skill**
- You need to generate a full song from a text prompt in lollms.
- You want to rewrite a section of an existing song, or generate a bar-aligned instrument loop.
- A `generate_music` call fails because the TTM profile or API key is missing.

Verified against `MozartAITTMBinding`
(`src/lollms_client/ttm_bindings/mozart_ai/`) and `LollmsClient.generate_music`.

---

## 1. One-minute setup

```python
from lollms_client import LollmsClient

client = LollmsClient(
    ttm_binding_profiles={
        "mozart": {
            "binding_name": "mozart_ai",
            "binding_config": {"api_key": "sk-..."},   # or env MOZART_API_KEY
        },
    },
    ttm_model_profiles={
        "music": {
            "binding_profile_name": "mozart",
            "model_name": "mozart-ai",
            "is_default": True,          # exactly one default per modality
        },
    },
)

audio = client.generate_music("An upbeat synth-pop song about a summer road trip")
open("song.mp3", "wb").write(audio)
```

If you skip the key in `binding_config`, the binding reads `MOZART_API_KEY`.
Mozart AI returns **two songs per request**; `generate_music` hands back the
first as raw bytes.

---

## 2. What happens under the hood

```
POST /v1/songs               -> job.id   (fresh idempotency-key; no double billing)
POST /v1/jobs/wait          -> long-poll (<=25 s) until all_settled
POST /v1/songs/{id}/download-> signed URL
GET  <signed url>           -> audio bytes
```

Generation takes ~2–3 minutes. The binding polls up to `max_poll_retries`
times (`20` by default) before raising `TimeoutError`.

---

## 3. Config keys (`binding_config`)

| Key | Default | Notes |
|---|---|---|
| `api_key` | `""` | Secret; falls back to `MOZART_API_KEY`. |
| `api_key_env_var` | `"MOZART_API_KEY"` | Env var name for the fallback. |
| `base_url` | `"https://api.mozartai.com/v1"` | REST base. |
| `output_dir` | `""` → `<data>/outputs/ttm/mozart_ai` | Where variants/saves land; default `~/.lollms/data/outputs/ttm/mozart_ai`. Auto-created (custom paths too). |
| `request_timeout` | `60` | Per-request HTTP timeout (s). |
| `wait_seconds` | `25` | Long-poll duration (capped at 25). |
| `max_poll_retries` | `20` | Poll attempts before `TimeoutError`. |
| `default_format` | `"mp3"` | `mp3` / `wav` / `flac` / `m4a`. |

## 4. `generate_music` kwargs

| Key | Default | Notes |
|---|---|---|
| `format` | `default_format` | Audio container of the returned file. |
| `until` | `"playable"` | `playable` or `complete` (both settle together). |
| `save_path` | `""` | Write the primary song here. |
| `save_all` | `False` | Also save every variant to `output_dir`. |
| `file_prefix` | `"mozart_song"` | Filename prefix when `save_all=True`. |

---

## 5. Saving both variants

```python
client.generate_music("A driving rock anthem", save_all=True, file_prefix="rock")
# ~/.lollms/data/outputs/ttm/mozart_ai/rock_0.mp3
# ~/.lollms/data/outputs/ttm/mozart_ai/rock_1.mp3
```

Override the destination with `output_dir=` on the binding; the binding creates
any missing directory (default or custom) on instantiation.

---

## 6. Advanced endpoints (on the binding, not the client)

The high-level client wraps only `generate_music` / `generate_song` /
`generate_song_from_lyrics`. Reach the two extra Mozart AI capabilities through
`client.ttm`:

```python
# Rewrite a 3-60s passage, keeping the surrounding music
client.ttm.inpaint_song(
    source_song_id="song_abc123",
    start_seconds=30,
    end_seconds=45,
    prompt="Lift this section with a gospel choir",
)

# Bar-aligned solo loop: 8 / 16 / 32 / 64 bars
client.ttm.create_stem(
    instrument="bass", bars=8, bpm=120,
    key="A", key_mode="minor",
    prompt="Warm deep house bassline",
)

# Validate the API key
client.ttm.get_me()
```

---

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `Missing Mozart AI API key` | No key in config/env | Set `api_key` or `MOZART_API_KEY`. |
| `Unsupported audio format` | Typo in `format` | Use `mp3`/`wav`/`flac`/`m4a`. |
| `TimeoutError` | Still rendering | Increase `max_poll_retries`. |
| `Inpaint passage must span…` | Span outside 3–60 s | Fix `start_seconds`/`end_seconds`. |
| `Stem length must be one of…` | Bad `bars` | Use `8`, `16`, `32`, `64`. |
| `RuntimeError: TTM binding not initialized` | No default TTM profile | Add `is_default: True`. |
| Client can't access `inpaint_song` | Called it on `client` | Call it on `client.ttm`. |

## Deep References
- `docs/MOZART_AI_TTM_BINDING.md` — full narrative guide.
- `examples_perso/mozart_ai_music_demo.py` — runnable example (explicit client setup).
- `examples_perso/mozart_ai_global_env_demo.py` — interactive example loaded from the global lollms config.
- `src/lollms_client/ttm_bindings/mozart_ai/description.yaml` — metadata.
- `skills/lollms_media_and_speech/SKILL.md` — the broader modality map.
