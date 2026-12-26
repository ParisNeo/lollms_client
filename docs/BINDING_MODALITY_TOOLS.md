
# Binding-Modality Tools — Per-Binding-Type Tool Admission

How LoLLMS exposes multimodal binding capabilities (text-to-image, speech,
music, video, messaging) as **callable tools** to the model — and the exact
rules that decide *when* a modality's tool is admitted.

This page is the single reference for the admission gate shared by both chat
surfaces: `LollmsDiscussion.chat()` (discussion tier) and
`LollmsPersonality` (personality tier).

Related pages:
- [`flags/enable_image_generation.md`](flags/enable_image_generation.md),
  [`flags/enable_image_editing.md`](flags/enable_image_editing.md)
- [`flags/enable_media_generation.md`](flags/enable_media_generation.md) — the
  **tag** surface (`<generate_image>`, `<generate_video>`, …)
- [`lcp/03_SESSION_FLAGS_GATING.md`](lcp/03_SESSION_FLAGS_GATING.md) — the LCP
  session-flag gate that the modality toolsets obey
- [`lcp/04_LIBRARY_CATALOG.md`](lcp/04_LIBRARY_CATALOG.md) — the catalogue of
  LCP toolset libraries

## 1. The gate: three conditions, all required

A modality tool is admitted **only** when **all three** conditions hold:

| # | Condition | How it is evaluated |
|---|---|---|
| 1 | **Toggle is on** | The capability flag for that modality (see the table below). On the discussion tier these are legacy kwargs absorbed by `chat(..., **kwargs)`. **An unspecified flag defaults ON** — see "Toggle defaulting and legacy aliases" below. |
| 2 | **Binding is configured** | `client.<modality>` is not `None` **OR** a declarative profile exists in `client.<modality>_model_profiles_registry` (profiles are lazily instantiated, so a default profile alone counts as configured). |
| 3 | **A usable model profile exists** | When a profile registry is declared it must hold **at least one profile** — the core prefers the `is_default` one and falls back to the first (`LollmsClient.ensure_<modality>()`). An unset DEFAULT slot therefore does **not** disable an ACTIVE binding. When no registry is declared at all, the live binding object **is** the default. |

Enforced by the single helper `is_binding_tool_admitted(client, modality,
toggle)` in `lollms_personality.py`. Both tiers call it, so they can never
disagree about which modalities exist.

```python
from lollms_client.lollms_personality.lollms_personality import is_binding_tool_admitted

is_binding_tool_admitted(client, "tts", toggle=True)
# True  → binding configured + default profile + toggle on
# False → at least one of the three conditions is missing
```

### Toggle defaulting and legacy aliases

`resolve_modality_toggles(kwargs)` is what turns the `chat()` kwargs bag into
the six boolean toggles. Two rules keep a *configured* binding discoverable:

1. **Unspecified defaults ON.** A modality the caller never mentioned gets
   `True`; only an explicit falsy value denies it. The gate still requires a
   configured binding **and** a profile, so an unconfigured modality can never
   be admitted by that default.
2. **Documented legacy names are honoured.** `enable_synthesize_speech` maps to
   TTS, `enable_generate_music`/`enable_edit_music` to TTM,
   `enable_generate_video`/`enable_edit_video` to TTV (`_MODALITY_TOGGLE_ALIASES`).
   The frontend sends these names — and has no STT switch at all.

Without both rules a caller that passed no modality flag got
`{'tti': True, everything else: False}`: the only modality admitted was TTI
(the one that defaulted True), and the model reported *"I don't have a
speech-to-text (ASR) tool in this session"* while a perfectly configured STT
binding sat behind the closed gate.

### Why a *usable* profile matters

The gate asks "would the core actually mount this binding?". A registry with
any profile answers yes: `ensure_<modality>()` lazily mounts the `is_default`
profile, or the first registered profile when no default is flagged. Requiring
an explicit default flag would silently hide a perfectly working, ACTIVE
binding whose DEFAULT slot was never filled in.

A registry with **no** profile at all (or no binding and no registry) still
fails closed — there is nothing for the core to mount.

### Lazy mounting: the gate is not the only duty

Admission decides *whether* the tool is exposed; the **media tag handlers**
must also **mount** the binding before using it. An ACTIVE TTS card with an
unset DEFAULT leaves `client.tts is None`; every handler therefore resolves its
binding through `_ensure_media_binding(client, modality)` (which calls
`client.ensure_<modality>()`) instead of reading `client.<modality>` directly.
Reading the attribute raw produced the reported "no TTS engine is available in
this session" for a fully configured TTS.

## 2. Modality → tool mapping

Each modality contributes **one or two** tools depending on the binding's
capabilities:

| Modality | Toggle | Tools admitted | LCP library (discussion tier) | Admission set |
|---|---|---|---|---|
| **TTI** (text-to-image) | `enable_image_generation` / `enable_image_editing` | `tool_generate_image`, `tool_edit_image` | `image_editing_tools` | `_IMAGE_EDITING_TOOL_NAMES` |
| **TTS** (text-to-speech) | `enable_tts` | `tool_text_to_speech` | `tts_tools` | `_MEDIA_TTS_TOOL_NAMES` |
| **STT** (speech-to-text) | `enable_stt` | `tool_speech_to_text` | `stt_tools` | `_MEDIA_STT_TOOL_NAMES` |
| **TTM** (text-to-music) | `enable_ttm` | `tool_generate_music`, `tool_generate_song` | `ttm_tools`, `song_tools` | `_MEDIA_TTM_TOOL_NAMES`, `_MEDIA_SONG_TOOL_NAMES` |
| **TTV** (text-to-video) | `enable_ttv` | `tool_generate_video` | `ttv_tools` | `_MEDIA_TTV_TOOL_NAMES` |
| **Connection** | `enable_connection` | `tool_send_connection` | `connection_tools` | `_MEDIA_CONNECTION_TOOL_NAMES` |

Notes:
- **TTI exposes two tools.** `tool_generate_image` is gated by
  `enable_image_generation`; `tool_edit_image` by `enable_image_editing`, which
  defaults to *following* generation when the caller left it unset.
- **TTM exposes two tools** (music + song) under one toggle — the TTM binding
  covers both.
- **TTS / STT / TTV / connection expose one tool each.**
- **STT exposes `tool_speech_to_text`**, which accepts `timestamps` and
  `diarize` and calls the binding's canonical `transcribe_audio` (not the
  historical `transcribe(audio=…)`). The discussion tier also has a direct
  `discussion.transcribe_audio(...)` API that writes and registers the
  transcript as an artefact — see [`STT_IN_DISCUSSION.md`](STT_IN_DISCUSSION.md).
- **Connection is fail-closed behind its own toggle.** Sending a message to an
  external channel is a side effect, so `tool_send_connection` additionally
  requires the explicit `enable_connection` flag (unlike TTS/STT/TTV, where the
  toggle is the ordinary capability flag).

The tool set is a per-family **exact-name admission set** (the same isolation
pattern the office toolsets use): a library only contributes tools whose names
appear in its admission set — nothing else leaks into the registry.

## 3. The two chat surfaces

### Discussion tier — `LollmsDiscussion.chat()`

The modality tools come from **LCP toolsets**: `chat()` mounts the matching
library (`tts_tools`, `stt_tools`, `ttm_tools`, `song_tools`, `ttv_tools`,
`connection_tools`, `image_editing_tools`) and admits its tools into the active
registry.

The capability toggles are **not** declared parameters of `chat()` — they are
legacy compatibility flags absorbed by `**kwargs`
(see `test/test_chat_legacy_media_kwargs_ignored.py`). They are extracted once
through `resolve_modality_toggles(kwargs)` so the resolver itself stays
modality-agnostic.

```python
discussion.chat(
    "Read this paragraph aloud and save it as an MP3.",
    enable_tts=True,          # absorbed by **kwargs
)
# Requires: client.tts configured + a default TTS profile.
# Admits: tool_text_to_speech from the tts_tools library.
```

### Personality tier — `LollmsPersonality`

The personality tier builds callable tools in-process via
`BindingToolsBuilder.build_tools(client, capabilities, workspace_path)`, which
applies the same `is_binding_tool_admitted` gate for every modality. The
`CapabilityFlags` dataclass carries the per-modality toggles
(`enable_image_generation`, `enable_image_editing`, `enable_tts`, `enable_stt`,
`enable_ttm`, `enable_ttv`, `enable_connection`).

> **Deprecation note.** `BindingToolsBuilder.build_tools` is marked
> **DEPRECATED** — the canonical surface is the LCP modality toolsets under
> `tools_bindings/lcp/default_tools/`. The builder is retained for the
> personality tier and for external callers / tests.

```python
from lollms_client.lollms_personality.lollms_personality import (
    BindingToolsBuilder, CapabilityFlags,
)

tools = BindingToolsBuilder.build_tools(
    client,
    CapabilityFlags(enable_tts=True, enable_image_generation=True),
    workspace_path,
)
# tools["tool_text_to_speech"], tools["tool_generate_image"]
```

The builder lazy-mounts a modality's binding before handing it to the tool
factory: an ACTIVE profile with an unset DEFAULT leaves `client.<modality>`
at `None`, and a `None` binding would otherwise produce a dead tool.

### STT — the two surfaces in practice

```python
# Discussion API — transcription is a first-class result, not just a tool call
res = discussion.transcribe_audio("meeting.wav", diarize=True, timestamps=True)
# res["transcript"]  → "<Alice> [00:00:00] Hello everyone. …"
# res["artefact"]    → "meeting.md" (written to the workspace, TREE_UNLOCKABLE)

# Discussion tool — the model calls it during chat()
discussion.chat(
    "Transcribe meeting.wav and summarise the action items.",
    enable_stt=True,
)
# Admits: tool_speech_to_text from the stt_tools library.
```

Full detail (canonical call, lazy mounting, failure diagnostics, CLI parity):
[`STT_IN_DISCUSSION.md`](STT_IN_DISCUSSION.md).

## 4. Failure diagnostics

When a modality's toggle is on but its tools do **not** appear, the gate
denied them. Check in this order:

1. **Binding configured?** Is `client.<modality>` set, or does
   `client.<modality>_model_profiles_registry` exist?
2. **Profile present?** If profiles are declared, does the registry hold at
   least one? (A missing `is_default` flag is fine — the first profile is used.)
3. **Toggle actually reaching the call?** On the discussion tier the flag must
   arrive in `**kwargs` — passing it to a wrapper that drops unknown kwargs
   loses it.
4. **LCP binding available?** The discussion tier needs a tools binding
   (`client.tools`, e.g. an `LCPBinding`) to mount the library.

The discussion tier logs the outcome per modality:

```
[ChatMixin] Modality 'tts' admitted 1 tool(s) from 'tts_tools': ['tool_text_to_speech']
[ChatMixin] Modality library 'ttv_tools' mounted but exposed no expected tool(s) (...)
```

## 5. Tags vs tools

A modality has **two** model-facing surfaces, and they are not the same thing:

| Surface | Form | Taught by |
|---|---|---|
| **Tag** | `<generate_image>`, `<edit_image>`, `<generate_video>`, `<edit_video>`, `<generate_music>`, `<edit_music>`, `<synthesize_speech>` | the media doctrine blocks (`_build_media_generation_instructions`) |
| **Tool** | `tool_generate_image`, `tool_text_to_speech`, `tool_generate_video`, … | the active tool registry |

Tags are the preferred path for media production (the streaming dispatcher
handles artefact persistence and pixel attachment). The tools exist for
programmatic, scripted file-to-file work and for the personality tier.

**Tag-name aliases**: the speech doctrine teaches `<generate_speech>`, and
`_MEDIA_TAG_ALIASES` + `_canonical_media_tag()` map it (and `<edit_speech>`) to
the canonical `synthesize_speech` name inside `_dispatch_closed_tag` — the
single funnel every path (streaming close, flush, hosted) goes through. The
alias is normalised **only at dispatch**: the streamed close tag must still
match the raw name it arrived with (`</generate_speech>` never matches a
canonical `</synthesize_speech>` lookahead).

**No orphan closers**: failure paths must emit `</processing>` through
`_close_processing_block_if_open()`, which returns the closer ONLY when a block
is genuinely open — otherwise a pre-dispatch failure left a stray
`</processing>` in the transcript.

Never wrap an image/video/music/speech operation in `<tool>{...}</tool>` using
a *tag* name — see [`TOOLCALLING_FORMAT.md`](TOOLCALLING_FORMAT.md).

## 6. Code map

| File | Responsibility |
|---|---|
| `lollms_personality/lollms_personality.py` | `is_binding_tool_admitted`, `resolve_modality_toggles`, `_modality_is_configured`, `_modality_has_default_profile`, `_modality_profile_has_default`, `BindingToolsBuilder.build_tools` (personality tier) |
| `lollms_discussion/_mixin_chat.py` | the `chat()` modality-mount block, the `_MEDIA_*_TOOL_NAMES` admission sets, the modal libraries mount, `_ensure_media_binding` (lazy mount), `_MEDIA_TAG_ALIASES` / `_canonical_media_tag`, `_close_processing_block_if_open` |
| `tools_bindings/lcp/default_tools/<modality>/TOOLS.py` | the LCP toolset implementing each modality tool |
| `lollms_core.py` | `<modality>_model_profiles_registry` + `switch_<modality>` (profile switching) |
| `test/test_binding_modality_tool_admission.py` | the gate contract |
| `test/test_image_tool_visibility.py` | the image flag / doctrine contract |
| `test/test_speech_tag_alias.py` | the `<generate_speech>` alias + lazy-mount contracts |
| `test/test_media_dispatch_streaming_harness.py` | the media tag dispatch harness |
| `lollms_discussion/_mixin_core.py` | `LollmsDiscussion.transcribe_audio` — discussion-level STT + artefact registration |
| `test/test_stt_discussion_and_personality.py` | the STT two-tier contract (canonical call, diarization, artefact, lazy mount) |
