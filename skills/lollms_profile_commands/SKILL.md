
---
name: Lollms Profile Commands & Rich Command Schema
description: Use the cross-binding profile-commands system — profile-scoped commands, dynamic profile-aware parameter hooks, rich parameter/output types, and how lollms-code voice mode applies the selected voice.
author: ParisNeo
version: 1.0.0
category: lollms_client/foundation
tags: [lollms_client, bindings, profile_commands, commands, options_from, rich_outputs, tts, voice, audio_mode]
visibility: loadable
modifiable: true
---

# Lollms Profile Commands & Rich Command Schema

**When to use this skill**
- You need an operation that acts on a **specific model profile** (not the binding instance): pick a voice, upload/clone a voice, set a profile's device placement or language.
- You want a command parameter's **options or default computed dynamically** from the profile (e.g. the valid voice ids for *this* model).
- You want a binding command to return **rich, typed outputs** (playable audio, an image, a file, a live option list) so a UI can render it.
- You are wiring **lollms-code voice mode** and want it to use the voice selected in the active TTS profile.

Everything here lives in ONE shared module — `lollms_client.lollms_command_schema` — consumed by the base binding, the CLI wizard, the headless config API, and the lollms-code GUI.

---

## 1. Two command families

| Block in `description.yaml` | Scope | Invoked as |
|---|---|---|
| `commands:` | binding instance (install runtime, download model, unload) | `binding.<name>(**params)` |
| `profile_commands:` | one model profile (pick/clone a voice, set device, set language) | `binding.<name>(profile=<profile dict>, **params)` |

A **profile command** is a peer block with the **exact same entry schema** as a binding command; only the scope differs. The runner injects the full `profile` dict as a keyword argument when the method declares a `profile` parameter (or accepts `**kwargs`), so methods that don't care still work unchanged.

The `profile` dict aggregates every per-profile config key (lower-cased) plus an `alias` entry:

```python
{"alias": "my_voice", "binding_alias": "audio1", "model_name": "kokoro_82m",
 "voice_id": "af_heart", "backend": "cuda", ...}
```

### Example — a TTS voice-cloning profile command

```yaml
profile_commands:
  - name: clone_voice_for_profile
    title: Clone a Voice
    parameters:
      - name: text
        type: str
        mandatory: true
      - name: reference_audio
        type: audio              # rich type → UI offers an audio picker / recorder
        widget: audio-recorder
        mandatory: true
    output:
      - {name: status, type: bool}
      - {name: outputs, type: list}
    co_commands:
      - method: list_voices_for_profile     # hook receives the profile
```

```python
class AudioCppTTSBinding(LollmsTTSBinding):
    def clone_voice_for_profile(self, text, reference_audio, profile=None):
        ...
        return {"status": True, "message": "cloned",
                "outputs": [{"type": "audio", "path": str(out), "label": "Sample"}]}
```

---

## 2. Dynamic, profile-aware parameter hooks

A parameter can compute its options or default at runtime — and those functions receive the **whole profile** so they know which model they act for:

| Param key | Meaning |
|---|---|
| `options_from: <method>` | Binding method returning the option list (list/tuple/dict). Called with `profile=` when it accepts it. |
| `default_from: <method>` | Binding method computing the default value (e.g. the profile's current voice). Called with `profile=`. |
| `show_if: {other: value\|[values]}` | Conditional visibility (AND across keys). |
| `widget: <name>` | Explicit widget hint (e.g. `audio-recorder`). |
| `is_secret: true` | Masked input. |
| `interactive: true` | (on the command) optional params collected mid-run via `request_input`. |
| `co_commands` / `co_command` | Helpers rendering context before the command runs; may name a profile-aware method. |

The dispatch helper `invoke_profile_aware(fn, profile)` introspects the signature and forwards `profile` only when the callable accepts it:

```python
def list_voices_for_profile(self, profile=None):
    model = profile.get("model_name") if profile else self.model_name
    return self.list_voices(model=model)
```

```python
from lollms_client.lollms_command_schema import resolve_options, resolve_default
opts = resolve_options(binding, param, profile=profile)   # profile-aware, never raises
```

---

## 3. Parameter type vocabulary (cross-binding)

Both binding and profile parameters use the same normalized (`lower-cased`) type vocabulary so a UI knows how to render the control:

| Type | UI hint |
|---|---|
| `str`, `int`, `float`, `bool` | text / number / switch |
| `file`, `dir` | file / directory picker |
| `audio` | audio picker **or recorder** (pair with `widget: audio-recorder`) |
| `image` | image picker / preview |
| `voice` | voice id from a catalogue (dropdown with preview) |
| `select` | closed dropdown (static `options` or dynamic `options_from`) |
| `multiselect` | several values from a closed choice |
| `password` | masked input |
| `textarea` | multi-line text |
| `json` | editable JSON blob |
| `color` | colour value |

Constants: `lollms_command_schema.SUPPORTED_PARAM_TYPES`.

---

## 4. Rich output envelope (`outputs`)

A command keeps the simple `{"status": bool, "message": str}` contract and **may additionally** return an `outputs` list of typed items:

| Output `type` | Documented keys |
|---|---|
| `text` | `{type, text, title?}` |
| `markdown` | `{type, markdown, title?}` |
| `json` | `{type, value, title?}` |
| `table` | `{type, columns?, rows: [...]}` |
| `file`, `path` | `{type, path, label?, mime?}` |
| `url`, `link` | `{type, url, href?, label?}` |
| `image` | `{type, src\|path\|data, mime?, label?, width?, height?}` |
| `audio` | `{type, src\|path\|data, mime?, label?, sample_rate?, duration_s?}` |
| `video` | `{type, src\|path\|data, mime?, label?, poster?}` |
| `options` | `{type, name, options: [{value, label?, preview?}], selected?, target_param?, label?}` |
| `action` | `{type, action, label?, args?}` |
| `progress` | `{type, stage?, message?, completed?, total?, percent?}` |

Constants: `lollms_command_schema.SUPPORTED_OUTPUT_TYPES`. Consume the envelope uniformly:

```python
from lollms_client.lollms_command_schema import extract_rich_outputs, is_command_success
outs = extract_rich_outputs(result)       # normalized list (unknown types → "json")
ok   = is_command_success(result)
```

Example — a voice selection returns the live options list so the UI refreshes its dropdown:

```python
return {"status": True, "message": "Voice selected.",
        "outputs": [{"type": "options", "name": "voice", "selected": voice,
                     "options": [{"value": v, "label": v} for v in voices]},
                    {"type": "action", "action": "set_profile_param",
                     "args": {"profile": profile.get("alias"), "parameter": "voice_id", "value": voice}}]}
```

---

## 5. Consumers

| Surface | API |
|---|---|
| Base binding | `binding.get_command_help()` (binding scope) · `binding.get_profile_command_help()` (profile scope) |
| Config API | `lollms_config_api.get_binding_commands(modality, binding)` · `get_profile_commands(modality, binding)` |
| Wizard | `_commands_menu` (binding) · `_profile_commands_menu` (profile, reachable from the profile edit menu) |
| GUI | `settings_page._open_binding_commands_dialog` merges scopes, shows a profile selector, rich param widgets, and renders rich outputs |

Each normalized command help dict carries a `scope` field (`"binding"` | `"profile"`).

---

## 6. lollms-code voice (audio) mode uses the selected voice

When you enter voice mode (`lollms-code --audio`), the TTS voice is resolved from the **active TTS profile** and applied to every synthesis call.

**How it works** (in `lollms_client/apps/lollms_code/cli_voice.py`):
- `_resolve_selected_voice(config, tts)` reads the default TTS model profile's voice key — `voice_id` (audio.cpp) or `voice`/`voice_name` (others) — from `config.tts_model_profiles` (top level then `binding_config`), falling back to the TTS binding attribute (`voice_id`/`voice`/`voice_name`).
- `_VoiceSelectingTTS(tts, voice)` is a transparent proxy wrapped around `tts` in `run_voice_interactive`. Its `generate_audio(text)` injects `voice=<selected>` when the underlying method accepts a `voice` parameter (checked by signature) and no explicit voice was passed; all other attributes delegate to the wrapped binding.

**Consequences**
- Set the voice once in the profile (via the **Set Profile Voice** profile command, `voice_id` for audio.cpp) and voice mode speaks with it everywhere — streaming replies, prompt cache, confirm handlers, welcome.
- Bindings without a `voice` parameter (e.g. some cloud TTS) are unaffected (no injection, no error).
- The prompt-audio cache key (`_voice_cache_key`) prefers `voice_id`, so changing the voice invalidates the cached greeting/listening prompts.

**Try it**
1. `lollms-config` → TTS → edit the default TTS profile → run the **Set Profile Voice** profile command and pick a voice (or **Upload / Clone Voice**).
2. `lollms-code --audio` — you should see `🔊 Using selected voice: <voice>` and synthesis uses it.

---

## 7. Authoring checklist

1. Put profile-specific operations under `profile_commands:` (not `commands:`), with a matching `def <name>(self, ..., profile=None)` method.
2. Use `options_from` / `default_from` for dynamic, profile-aware choices; make the hook accept `profile=None`.
3. Prefer rich parameter types (`audio`, `voice`, `select`, `image`, `file`) so a UI renders the right widget.
4. Return `{"status": bool, "message": str, "outputs": [...]}` — never raise for expected failures.
5. In a profile command, do NOT mutate binding-wide state when `profile` is given; emit an `action` output (`set_profile_param` / `set_profile_params`) so the UI persists the change to the profile.
6. Document the manifest via `lollms_config_api.get_profile_commands` and test with `get_profile_command_help()`.

---

## Deep References
- `src/lollms_client/lollms_command_schema.py` — vocabularies, normalizers, `invoke_profile_aware`, `resolve_options` / `resolve_default`, `extract_rich_outputs`
- `docs/BINDING_COMMANDS.md` — §7 profile commands + rich output vocabulary
- `src/lollms_client/lollms_base_binding.py` — `get_command_help`, `get_profile_command_help`
- `src/lollms_client/lollms_config_api.py` — `get_binding_commands`, `get_profile_commands`
- `src/lollms_client/lollms_config_cli_env.py` — `_profile_commands_menu`, `_collect_command_params`, `_run_command_capture_output`
- `src/lollms_client/apps/lollms_code/gui/settings_page.py` — `_open_binding_commands_dialog`
- `src/lollms_client/apps/lollms_code/cli_voice.py` — `_resolve_selected_voice`, `_VoiceSelectingTTS`, `run_voice_interactive`
- `src/lollms_client/tts_bindings/xtts/description.yaml`, `src/lollms_client/tts_bindings/audio_cpp/description.yaml`, `src/lollms_client/stt_bindings/audio_cpp/description.yaml` — worked examples
