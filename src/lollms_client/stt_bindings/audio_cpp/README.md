
# audio.cpp STT (ASR) binding

Local speech-to-text via [audio.cpp](https://github.com/0xShug0/audio.cpp) — a
pure C++/ggml engine with **zero Python ML dependencies**. The binding drives
the prebuilt `audiocpp_cli` one process per transcription, so no VRAM/RAM is
held between calls.

## Quick start

```bash
# 1. Install the shared audio.cpp runtime (prebuilt CLI — no compiler needed)
python -m lollms_client.stt_bindings.audio_cpp install-runtime

# 2. Download an ASR model from the zoo
python -m lollms_client.stt_bindings.audio_cpp download qwen3_asr

# 3. Transcribe an audio file
python -m lollms_client.stt_bindings.audio_cpp transcribe --audio in.wav

# optional: timestamps / speaker diarization (model-dependent)
python -m lollms_client.stt_bindings.audio_cpp transcribe --audio in.wav --timestamp --diarize
```

## Model zoo

| id | family | size | notes |
|----|--------|------|-------|
| `qwen3_asr` | qwen3_asr | ~640 MB | default multilingual offline transcriber |
| `qwen3_asr_1_7b` | qwen3_asr | ~1.8 GB | larger, highest accuracy |
| `parakeet_tdt` | parakeet_tdt | ~620 MB | fast English + word timestamps |
| `nemotron_asr` | nemotron_asr | ~640 MB | streaming, low-latency English |
| `voxtral_realtime` | voxtral_realtime | ~2.4 GB | multilingual streaming |
| `vibevoice_asr` | vibevoice_asr | ~1.5 GB | built-in speaker diarization |

```bash
python -m lollms_client.stt_bindings.audio_cpp zoo    # list the zoo (JSON)
```

## Device / GPU placement

Same knobs as the audio.cpp TTS binding: `backend` (`best/cpu/cuda/hip/vulkan/
metal/sycl/webgpu`), `device` (index) and `device_name` (e.g. `CUDA0`), plus
`threads`. `backend="npu"` maps to `sycl`; `amd/rocm` → `hip`; `gpu` → `best`.

## Audio input

audio.cpp ASR expects **16 kHz mono 16-bit PCM WAV**. The binding normalises any
incoming audio through `ffmpeg` (when available) before calling the CLI. Provide
`ffmpeg_path` or install ffmpeg on PATH for non-16k/mono inputs.

## Python usage

```python
from lollms_client.stt_bindings.audio_cpp import AudioCppSTTBinding

stt = AudioCppSTTBinding(model_name="qwen3_asr", backend="cuda", device_name="CUDA0")
text = stt.transcribe_audio("speech.wav")
print(text)

# raw bytes work too
# text = stt.transcribe_audio(open("speech.wav","rb").read())
```

## Cooperative resource management

Every transcription runs under a per-host `FileLock` and the binding implements
the `ResourceManager` contract (`resource_priority`, `resource_footprint`,
`release_resources`, `unload_model`) so a memory coordinator can reclaim it.

## Troubleshooting

- **`audiocpp_cli` missing**: run `install-runtime` (prebuilt download).
- **`ffmpeg` missing**: install ffmpeg or pass `ffmpeg_path` for audio
  normalisation, or provide a ready 16 kHz mono WAV.
- **No GPU**: use `--backend cpu` with `parakeet_tdt` or `qwen3_asr`.

---

## For agents — how to drive this binding

Discovery + placement follow the same rules as the audio.cpp TTS binding:

```python
from lollms_client.stt_bindings.audio_cpp import AudioCppSTTBinding

stt = AudioCppSTTBinding(model_name="qwen3_asr", backend="cuda", device_name="CUDA0")
stt.get_zoo()          # [{id, name, languages, streaming, diarization, ...}]
stt.list_models()      # installed ASR models only
stt.transcribe_audio("speech.wav")                       # -> str
stt.transcribe_audio("speech.wav", timestamp=True)       # -> [HH:MM:SS] lines
stt.transcribe_audio("speech.wav", diarize=True)         # speaker blocks (model-dependent)
```

- **Per-model placement**: `backend` / `device` / `device_name` / `threads` are
  profile configuration (`model_input_parameters`), so two STT profiles can run
  on two GPUs. Per-call kwargs override the profile value.
- **Audio input**: pass a path or raw bytes; the binding normalises to 16 kHz
  mono WAV via ffmpeg when available (pass a ready 16 kHz mono WAV otherwise).
- **Capabilities**: check `get_zoo()` flags — `streaming`, `diarization`,
  `timestamps` — before requesting those features; only models that advertise
  them honour it.
- **Backends**: `auto|best|cpu|cuda|hip|rocm|vulkan|metal|sycl|webgpu`
  (`npu`→`sycl`, `amd`/`rocm`→`hip`, `gpu`→`best`).
- The shared audiocpp_cli runtime is installed once and reused by TTS + STT
  (`python -m lollms_client.stt_bindings.audio_cpp install-runtime`).
