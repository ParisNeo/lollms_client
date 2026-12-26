
# TTS Bindings — Capabilities Reference

This document is the single reference for **every Text-to-Speech (TTS) binding**
shipped with `lollms_client`, covering what each one can do and how to discover
its voices.

Bindings live under `src/lollms_client/tts_bindings/<binding_name>/` and are
loaded on demand by `LollmsTTSBindingManager`. Each package exports a
`BindingName` class deriving from `LollmsTTSBinding`
(`src/lollms_client/lollms_tts_binding.py`).

---

## 1. The mandatory contract

Every TTS binding implements three abstract methods:

| Method | Signature | Purpose |
|---|---|---|
| `generate_audio` | `(text: str, voice: str \| None = None, **kwargs) -> bytes` | Synthesise text to raw audio bytes (WAV unless the binding says otherwise). |
| `list_voices` | `(**kwargs) -> List[str]` | **The voice catalogue.** Must never raise — degrade to a fallback list. |
| `list_models` | `(**kwargs) -> List[str]` | Identifiers accepted by `model_name`. |

### 1.1 Voice listing is universal

`list_voices()` is an **abstract method on `LollmsTTSBinding`**, so it is
impossible to add a TTS binding that cannot enumerate its voices. Two shapes
exist:

* **Static catalogue** — the voice ids are known up-front (cloud APIs, browser
  speech synthesis). `list_voices()` returns a constant list.
* **Live catalogue** — the voices are served by a local daemon or by scanning
  disk. `list_voices()` starts/attaches the shared server and queries
  `GET /list_voices`, falling back to a local list (or the reference-clip scan)
  when the server cannot be reached.

### 1.2 Profile-aware voice hook

For profile commands (`options_from`, `co_commands` — see
[`BINDING_COMMANDS.md` §7.2](BINDING_COMMANDS.md)), the base class provides:

```python
def list_voices_for_profile(self, profile: Optional[Dict[str, Any]] = None) -> List[str]:
    return [v for v in self.list_voices() if isinstance(v, str) and v.strip()]
```

Override it when the catalogue depends on the profile (e.g. the selected model).
The companion `set_voice(voice, profile=None)` command returns a rich `outputs`
envelope carrying an `options` block so a UI can refresh its voice dropdown
after the selection:

```json
{
  "status": true,
  "message": "Voice 'af_bella' selected for profile 'narration'.",
  "voice": "af_bella",
  "outputs": [
    {"type": "options", "name": "voice", "selected": "af_bella",
     "options": [{"value": "af_bella", "label": "af_bella"}]},
    {"type": "text", "text": "..."}
  ]
}
```

### 1.3 Capability flags (duck-typed)

| Attribute / method | Meaning |
|---|---|
| `is_local()` | `True` when synthesis runs on this machine. |
| `is_model_loaded(model_name=None)` | Whether the model is currently loaded. |
| `has_active_resources()` | Whether any footprint (server / loaded model) is held. |
| `get_loaded_models()` | Names of currently loaded models. |
| `unload_model(model_name=None)` | Free memory / stop the server. |
| `release_resources()` | Resource-manager hook (warm unload or shutdown). |
| `install_model(model_name, **kwargs)` | Download / load a model by name. |
| `get_zoo()` / `download_from_zoo(index)` | Model zoo browse + install. |
| `upload_voice(path, name)` | **Voice cloning / custom voice** (only some bindings). |
| `delete_voice(name)` | Remove an uploaded custom voice. |
| `set_voice(voice, profile=None)` | Select the default voice (+ profile command). |

---

## 2. Binding capability matrix

`✅` yes · `—` not supported (method present, returns static/no-op result)

| Binding | Local | Voice listing shape | Voice cloning | Extra synthesis controls |
|---|---|---|---|---|
| `audio_cpp` | ✅ | live (CLI voice ids + espeak/zoo) | ✅ | device selection, cloning, espeak, HUD |
| `bark` | ✅ | live (cluster daemon `/list_voices`) | — | generative, batch window |
| `canvas_tts` | ✅ | static (browser aliases) | — | Web Audio manifest, canvas recorder |
| `FishSpeech` | ✅ | live + reference-clip scan | ✅ | `reference_text`, emotion markers, `top_p`/`temperature` |
| `lollms` | — (remote) | live (`/list_voices`) | — | server-side `fn` save |
| `piper_tts` | ✅ | live (`/list_voices`, on-demand download) | — | `download_voice`, `set_voice` |
| `pocket_tts` | ✅ | static premade + uploaded customs | ✅ | `temperature`, `test_voice`, `select_model` |
| `vibevoice` | ✅ | live (`/list_voices`) + fallback | — | `change_voice_tone`, conversation sessions |
| `vllm_omni` | ✅ | live (`/v1/audio/voices`) | ✅ | `instructions`, `speed`, `stream` |
| `voxtral` | ✅ | live (`/v1/audio/voices`) + `PRESET_VOICES` fallback | ✅ | `language`, `response_format`, `speed` |
| `voxtral_cloud` | — (remote) | static (`MISTRAL_VOICES`) | — | `speed`, `response_format` |
| `xtts` | ✅ | live (`/list_voices` from `server/voices`) | ✅ | `language`, `upload_voice` |

---

## 3. Per-binding notes

### 3.1 `audio_cpp` — audio.cpp native C++
Prebuilt `audiocpp_cli`, one process per generation outside the shared server.
Richest surface: `list_devices()` / `set_device()`, `clone_voice()` /
`clone_voice_to_file()`, `clone_voice_for_profile()`, `supports_cloning()`,
`install_espeak()`, `check_installation()`, `setup()`, plus zoo helpers
(`list_zoo_models`, `list_cloning_models`, `install_zoo_model`, `pull_model`,
`register_model`). Voices are detected via `_is_voice_id` /
`_pick_installed_or_default` so the listing reflects what is installed.
See [`AUDIO_CPP_BINDINGS.md`](AUDIO_CPP_BINDINGS.md).

### 3.2 `xtts` — Coqui XTTS v2 (shared daemon)
Default port `9634`. `list_voices()` reads the `server/voices` directory;
`upload_voice(path, name)` registers (clones) a new reference clip and, when a
profile is supplied, emits a `set_profile_param` action so the UI persists it.
`list_voices_for_profile` and `set_voice(voice, profile)` are the reference
implementation of the profile-aware pattern.

### 3.3 `piper_tts` — Piper (shared daemon)
Default port `9635`. Voices are downloaded on demand:
`download_voice(name)` installs a voice then `list_voices()` reports it.

### 3.4 `bark` — Suno Bark (shared daemon)
Default port `9636`. Supports warm-unload (`POST /unload_model`) before falling
back to a full shutdown. Batch window / max batch size are configurable.

### 3.5 `pocket_tts` — Kyutai Pocket TTS
100M CPU-optimised model with 26 premade voices (`PREMADE_VOICES`) plus any
uploaded custom clip. `list_voices()` returns the union of premade, discovered
custom files and cached conditioning states, sorted.

### 3.6 `vibevoice` — VibeVoice real-time
Adds conversational controls over the daemon: `start_conversation(session_id)`,
`stop_conversation()`, `change_voice_tone(emotion)`. Voice/model listing falls
back to `["default"]` / `["vibevoice"]` when the daemon is unreachable.

### 3.7 `FishSpeech` — Fish Speech (OpenAudio S1)
Synthesis takes an optional reference audio for zero-shot cloning
(`voice=<path or name>`, `reference_text=`). `list_voices()` queries the server
and falls back to scanning `server/references` for `.wav/.mp3/.flac/.ogg` clips.

### 3.8 `voxtral` / `vllm_omni` — local Voxtral via vLLM-Omni
Both query `/v1/audio/voices`; `voxtral` falls back to `PRESET_VOICES` when the
server is down. `upload_voice()` / `delete_voice()` manage cloned voices.
`vllm_omni` is the Linux/WSL2 path (vLLM-Omni requires Linux).

### 3.9 `voxtral_cloud` — Mistral Voxtral TTS API
Thin client, no local server. Static `MISTRAL_VOICES` catalogue and
`MISTRAL_TTS_MODELS`; `set_voice()` rejects unknown ids rather than silently
substituting. Works on any OS, no GPU.

### 3.10 `lollms` — remote LoLLMS server
`GET /list_voices` on the configured `host_address`, with `["main_voice"]` as
the failure fallback. `generate_audio` posts to `/text2Audio`.

### 3.11 `canvas_tts` — browser Canvas + TTS
`generate_audio` returns a JSON manifest (not audio bytes) describing the Web
Audio routing; `get_recorder_script()` emits client-side JS to record a canvas
synchronised with narration. Voice ids are browser speech-synthesis aliases.

---

## 4. Discovering bindings & voices at runtime

```python
from lollms_client.lollms_tts_binding import (
    LollmsTTSBindingManager,
    get_available_bindings,
    list_binding_models,
)

# All TTS bindings + their description.yaml metadata
for info in get_available_bindings():
    print(info["binding_name"], info.get("title"))

manager = LollmsTTSBindingManager()
binding = manager.create_binding("piper_tts", auto_start_server=False)

print(binding.list_voices())   # <- every binding answers this
print(binding.list_models())

# Profile-aware hook (used by options_from / co_commands)
print(binding.list_voices_for_profile(profile={"alias": "narration"}))
```

`list_voices_for_profile` is resolved by
`lollms_command_schema.invoke_profile_aware`, which forwards `profile=` only
when the method accepts it — so a binding that ignores profiles still works.

---

## 5. Adding a new TTS binding (checklist)

1. Subclass `LollmsTTSBinding` and export `BindingName = "<YourClass>"`.
2. Implement `generate_audio`, `list_voices`, `list_models`.
3. Make `list_voices` **non-throwing**: query the live catalogue when possible
   and return a static/local fallback on any error.
4. Implement the resource contract (`is_local`, `is_model_loaded`,
   `has_active_resources`, `get_loaded_models`, `unload_model`,
   `install_model`, `get_zoo`, `download_from_zoo`).
5. Add `description.yaml` (`input_parameters`, `generate_audio_parameters`).
6. If you support custom voices, add `upload_voice` / `delete_voice` and
   declare them in `description.yaml` (see `BINDING_COMMANDS.md`).
7. Prefer `set_voice(voice, profile=None)` returning a rich `outputs` envelope
   so the UI can refresh the voice dropdown.
