
# audio.cpp TTS binding

Local text-to-speech via [audio.cpp](https://github.com/0xShug0/audio.cpp) — a
pure C++ inference engine built on ggml. This binding drives the prebuilt
`audiocpp_cli` binary **one process per generation**, so no VRAM/RAM is held
between calls and models can be swapped dynamically even on low-end hardware.

## Why this binding

- **No Python ML stack**: only `requests` (and optionally `huggingface_hub` /
  `filelock`) are needed. The TTS engine itself is a native binary.
- **Prebuilt binaries**: `audiocpp_cli` is downloaded from the official GitHub
  releases. No compiler is required in the common case.
- **Cooperative resource management**: every generation runs under a per-host
  `FileLock`, so concurrent callers serialise GPU access instead of racing for
  VRAM. The binding also participates in the process-wide `ResourceManager`
  (priority/footprint/release), and `unload_model()` / `release_resources()`
  terminate an in-flight generation when memory is requested.
- **Dynamic on low hardware**: pick `pocket_tts` / `pocket_tts_small` /
  `piper_tts` with `--backend cpu` to run on a modest machine.

## Install

### 1. Install the runtime (prebuilt, no build tools)

```bash
python -m lollms_client.tts_bindings.audio_cpp install-runtime --backend auto
```

This picks the right release archive for your OS/accelerator:
- **Windows CPU**: `audiocpp-windows-cpu-balance.zip`
- **Windows CUDA**: downloads the CUDA profile zip **and** the companion
  `audiocpp-windows-cuda-runtime.zip` (the CUDA DLLs) into the same folder.
- **Windows Vulkan**: the portable Vulkan build (AMD/Intel/NVIDIA).
- **Linux**: prebuilt tarball (Vulkan/CPU) — CUDA may fall back to a source build.
- **macOS**: the Metal archive.

If no prebuilt is available for your host, the binding tries a CMake source
build (requires `git` + `cmake` + a C++ toolchain). Most users will never need it.

### 2. Download a model from the zoo

```bash
python -m lollms_client.tts_bindings.audio_cpp download kokoro_82m
```

Or one-shot setup (runtime + model):

```bash
python -m lollms_client.tts_bindings.audio_cpp setup --model kokoro_82m
```

### 3. Verify and synthesise

```bash
python -m lollms_client.tts_bindings.audio_cpp check
python -m lollms_client.tts_bindings.audio_cpp list-devices
python -m lollms_client.tts_bindings.audio_cpp synthesize \
  --model kokoro_82m --voice af_heart --text "Hello from audio.cpp in pure C++." \
  --out hello.wav
```

## Model zoo

```bash
python -m lollms_client.tts_bindings.audio_cpp zoo
python -m lollms_client.tts_bindings.audio_cpp zoo --json
```

The curated catalogue lives in `zoo.yaml`. It includes Kokoro 82M, PocketTTS
(English/French/Small), Supertonic 3, Piper TTS, MOSS-TTS Nano, Qwen3-TTS
(Base + VoiceDesign) and Chatterbox.

## Python API

```python
from lollms_client.tts_bindings.audio_cpp import AudioCppTTSBinding

tts = AudioCppTTSBinding(model_name="kokoro_82m", backend="auto")
audio_bytes = tts.generate_audio("Hello from Python.", voice="af_heart")
open("hello.wav", "wb").write(audio_bytes)
```

Useful methods:
- `install_runtime(force=False, accelerator="auto")`
- `list_devices()`
- `download_model(model_name)` / `install_model(model_name)`
- `register_model(name, model_path, family, voice=..., language=...)`
- `get_zoo()` / `download_from_zoo(index)`
- `check_installation()` / `setup(model_name)`
- `list_models()` / `list_voices()`
- `set_voice(voice)`
- `unload_model()` / `release_resources()`

## Tests

A lightweight smoke test can be run without a real model download:

```bash
python -m lollms_client.tts_bindings.audio_cpp zoo --json
python -m lollms_client.tts_bindings.audio_cpp commands
```

To verify the binding imports and its manifest loads:

```bash
python -c "from lollms_client.tts_bindings.audio_cpp import AudioCppTTSBinding; b=AudioCppTTSBinding(auto_install=False); print(b.get_zoo()[:2])"
```

A full end-to-end test needs the runtime and a model:

```bash
python -m lollms_client.tts_bindings.audio_cpp setup --model kokoro_82m
python -m lollms_client.tts_bindings.audio_cpp synthesize --model kokoro_82m --text "test" --out test.wav
```

## Troubleshooting

- **`eSpeak-ng`** is an OS dependency for a few speech families. Install it via
  your package manager if a model requests it.
- **Windows missing DLLs** on a CUDA install: the companion
  `audiocpp-windows-cuda-runtime.zip` must be extracted into the same folder as
  the CLI. `install-runtime` handles this automatically.
- **`Visual C++ Redistributable`**: install the x64 redistributable if Windows
  reports `VCRUNTIME140.dll` missing.
- **No GPU**: use `--backend cpu` with `pocket_tts` / `piper_tts`.

## Voice cloning

Cloning-capable models in the zoo are flagged `cloning: true` — **Qwen3-TTS 1.7B
Base** (`qwen3_tts_base`) and **Chatterbox** (`chatterbox`). Clone by supplying a
reference clip; the binding stages it (path or raw bytes) and switches the task to
`clon` automatically:

```python
from lollms_client.tts_bindings.audio_cpp import AudioCppTTSBinding

tts = AudioCppTTSBinding(model_name="chatterbox", backend="auto")
audio = tts.clone_voice(
    "This sentence is spoken in the reference voice.",
    reference_audio="my_voice.wav",
    reference_text="Transcript of the reference clip (optional).",
)
open("cloned.wav", "wb").write(audio)
```

Or through `generate_audio` (a reference clip alone implies `task=clon`):

```python
audio = tts.generate_audio(
    "Hello in a cloned voice.",
    reference_audio="my_voice.wav",   # path or bytes
    reference_text="optional transcript",
)
```

A profile can also bake in the reference clip so every call clones that voice: set
`reference_audio` (and optionally `reference_text`) in the profile / constructor
config, then call `generate_audio(text)` with no reference argument.

CLI:

```bash
python -m lollms_client.tts_bindings.audio_cpp synthesize \
  --model qwen3_tts_base --task clon \
  --reference-audio my_voice.wav --text "Cloned speech." --out cloned.wav
```

In the wizard, the `clone_voice_to_file` command exposes cloning interactively.

## Device / GPU placement

audio.cpp runs on CPU or any ggml backend (`best`, `cuda`, `hip`/`rocm`, `vulkan`,
`metal`, `sycl`, `webgpu`). Pick which accelerator — and which GPU — with the
`backend` + `device` / `device_name` / `threads` settings:

```python
tts = AudioCppTTSBinding(model_name="kokoro_82m", backend="cuda", device_name="CUDA0")
# or: backend="cpu", threads=8 ; backend="best" (auto) ; device=1 (index)
audio = tts.generate_audio("Runs on GPU 0", device_name="CUDA0")  # per-call override
```

`backend="npu"` maps to `sycl`; `amd`/`rocm` → `hip`; `gpu` → `best`.

```bash
# list the devices audio.cpp sees (name / backend / index / memory)
python -m lollms_client.tts_bindings.audio_cpp list-devices
```

In Python: `tts.list_devices()["items"]` → `[{name, backend, index, memory_mb}]`,
then `tts.set_device(backend="cuda", device_name="CUDA0")`.

## eSpeak-ng (Kokoro / Piper phonemizer)

Families that phonemize with eSpeak-ng need its shared library + `espeak-ng-data`.
The binding locates it automatically (env `AUDIOCPP_ESPEAK_LIBRARY` /
`AUDIOCPP_ESPEAK_DATA`, a system install, or the bundled `espeakng-loader` wheel)
and, when missing, installs `espeakng-loader` through **pipmaster** — no build
tools, no system package manager:

```bash
python -m lollms_client.tts_bindings.audio_cpp install-espeak
# or in Python:
tts.install_espeak()
```

## Picking a voice / cloning a voice

`examples/simple/simple_tts_generation.py` lists the active model's voices and
lets you choose one with `--voice`, and can clone a voice from a WAV reference
clip with a cloning-capable model (`chatterbox`, `qwen3_tts_base`):

```bash
# pick a voice
python examples/simple/simple_tts_generation.py --voice am_adam --out hello.wav

# `voice: text` shorthand
python examples/simple/simple_tts_generation.py "am_adam: some text with that voice"

# interactive: prompt for text and pick a preset voice
python examples/simple/simple_tts_generation.py -i

# clone a voice from a reference WAV
python examples/simple/simple_tts_generation.py --model chatterbox \
    --reference-audio my_voice.wav --text "Hello in my voice" --out cloned.wav
```

After each generation the example prints a HUD with the model, family, voice,
backend, **generation time**, audio duration / RTF and sample rate.

In Python the same knobs are passed straight to `generate_audio`:

```python
tts.generate_audio("Hello", voice="af_heart")            # choose a preset voice
tts.generate_audio("Hello", model="chatterbox",           # clone from a wav
                   reference_audio="my_voice.wav",
                   reference_text="the transcript (optional)")
tts.clone_voice("Hello", "my_voice.wav")                  # convenience helper
```

---

## For agents — how to drive this binding

A compact reference so an agent can select voices, placement and cloning
correctly without re-reading the code.

### 1. Choosing a voice (rules per model)

Voices are **model-dependent**. There are two modes:

| Model kind | How to pick the voice | API |
|------------|-----------------------|-----|
| Preset-voice TTS (Kokoro, Supertonic, Piper…) | pick a **voice id** from the model's list | `voice="af_heart"` |
| Cloning TTS (`chatterbox`, `qwen3_tts_base`) | provide a **reference WAV** (no preset voices) | `reference_audio="clip.wav"` |
| Voice-design TTS (`qwen3_tts_voicedesign`) | natural-language **instruction** | `instruct="a calm narrator"` |

Discovery helpers (never hard-code a voice list):

```python
tts.list_voices()          # preset voice ids for the active model ([] if none)
tts.list_cloning_models()  # zoo ids that can clone a voice
tts.supports_cloning()     # True if the active model can clone
tts.get_zoo()              # [{id, name, voices, languages, cloning, ...}]
```

Rules an agent MUST follow:
1. **Check `tts.list_voices()` first.** If it is non-empty, choose `voice` from it.
2. If the model is a **cloning** model (`tts.supports_cloning()` is True), do
   NOT pass `voice` — pass `reference_audio` (a WAV path or bytes). Supplying a
   reference clip automatically switches the task to `clon` (`--task clon`).
3. A voice id that is not in `list_voices()` is rejected/warned; an unknown voice
   is reported with the valid list instead of failing mid-run.

### 2. Per-model placement (two models on two GPUs)

Placement knobs (`backend`, `device`, `device_name`, `threads`) are **profile
configuration** — stored per model profile, so different profiles can target
different GPUs. They are declared under `model_input_parameters` in
`description.yaml` and consumed by the binding constructor:

```python
# Profile A -> GPU 0
AudioCppTTSBinding(model_name="kokoro_82m", backend="cuda", device_name="CUDA0")
# Profile B -> GPU 1
AudioCppTTSBinding(model_name="qwen3_tts_base", backend="cuda", device_name="CUDA1")
```

Per-call override wins over the profile value:

```python
tts.generate_audio("hello", device_name="CUDA1")   # override just this call
```

`backend` accepts `auto|best|cpu|cuda|hip|rocm|vulkan|metal|sycl|webgpu`
(`npu`→`sycl`, `amd`/`rocm`→`hip`, `gpu`→`best`). List devices with
`tts.list_devices()["items"]` (or `python -m lollms_client.tts_bindings.audio_cpp list-devices`).

### 3. Cloning capability is model metadata

`cloning: true/false` lives in the model configuration (`zoo.yaml` entry and the
per-profile `CLONING` key from `model_input_parameters`). Examples:
`chatterbox`, `qwen3_tts_base`. The cloning app
(`examples/simple/simple_voice_cloning.py`) filters via `list_cloning_models()`
and refuses to run on a non-cloning model with an actionable message.

### 4. Minimal agent recipe

```python
client = get_client_from_env(create_tts=True)
tts = client.tts
if tts.supports_cloning():
    audio = client.generate_audio(text, reference_audio="ref.wav")   # clone
else:
    voices = tts.list_voices()
    audio = client.generate_audio(text, voice=voices[0] if voices else None)
```

