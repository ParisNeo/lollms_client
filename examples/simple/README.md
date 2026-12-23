
# Simple examples

## Speech-to-text

```bash
# transcribe an audio file
python examples/simple/simple_stt_transcription.py --audio speech.wav

# record from the PC microphone (6s default; pass 0 to stop with Enter)
python examples/simple/simple_stt_transcription.py --mic --mic-seconds 0
```

## Full flow: Speech → LLM → Speech

```bash
# from an audio file
python examples/simple/simple_stt_llm_tts_demo.py --audio question.wav --out reply.wav

# talk to the assistant through your microphone (press Enter to stop recording).
# The reply is spoken aloud through your speakers by default; the WAV is also saved.
python examples/simple/simple_stt_llm_tts_demo.py --mic --mic-seconds 0 --out reply.wav

# talk to the assistant through your microphone — auto-stops when you pause
python examples/simple/simple_stt_llm_tts_demo.py --mic

# legacy fixed-length recording (0 = press Enter to stop)
python examples/simple/simple_stt_llm_tts_demo.py --mic --fixed-seconds 0

# pick a TTS voice
python examples/simple/simple_stt_llm_tts_demo.py --audio question.wav --voice af_heart

# real-time tuning (defaults: 0.35s micro-pause, 1.0s full stop, 15s max, RMS 350)
python examples/simple/simple_stt_llm_tts_demo.py --mic \
    --pause-seconds 0.35 --silence-seconds 1.0 --vad-threshold 300 --mic-seconds 30 \
    --onset-ms 90 --min-speech-ms 220
```


The mic is **continuously open** (one `sounddevice.InputStream` for the whole
session) and a small VAD state machine turns it into conversation events:

* **Micro-pause → early transcription.** When you pause briefly
  (`--pause-seconds`, default 0.35s) the current utterance is *speculatively*
  pre-transcribed so we're ready the instant you actually stop.
* **Full stop → get an answer.** Only after `--silence-seconds` (default 1.0s) of
  trailing silence does the turn end and the LLM reply. If the transcript is just
  hesitation filler (*"um", "uh", "hmm", "you know", …*) the assistant does **not**
  answer yet — it waits for you to keep talking.
* **Barge-in.** While the assistant is speaking the mic keeps listening; talk over
  it and the playback is cut short and your new speech becomes the next turn
  (`--no-barge-in` disables).
* **False-positive guards.** Speech onset needs `--onset-ms` (default 90ms) of
  continuous speech and a turn needs `--min-speech-ms` (default 220ms) of speech,
  so a cough, click, or door slam is ignored.

Every turn prints its per-stage timings, and a **session timing** table
(STT / LLM / TTS / playback — total, average, share, slowest stage) is shown at
the end (`--no-stats` disables).

The LLM reply is **streamed** and spoken **sentence-by-sentence** by a buffered,
parallel speech engine (`_voice_audio.py`, ported from lollms-code's voice mode):
three concurrent stages — **chunker → TTS synth → playback** — run over queues,
so synthesis of the next sentence overlaps playback of the current one. Chunks
play **gaplessly** through a single persistent output stream (one
`sounddevice.OutputStream` per reply, no per-chunk device reopen), and barge-in
aborts synthesis + playback instantly. Pass `--no-stream` to wait for the
complete reply and synthesize it in one go.

STT and TTS run behind **persistent audio.cpp servers** (`audiocpp_server`,
model loaded once per role) so nothing is reloaded per turn — warm turns are
~10× faster than spawning the CLI each time. The servers start with the demo
(~6 s one-time warm-up) and are shut down on exit. Pass `--no-server` to fall
back to the per-request CLI.


All three bindings (LLM, STT, TTS) come from your saved lollms_client config —
run the wizard once to configure them (`python -m lollms_client.lollms_config.cli`).

The microphone helper (`_mic.py`) records 16 kHz mono 16-bit PCM WAV, which is
what audio.cpp ASR expects. It uses `sounddevice` (installed on demand via
pipmaster). The assistant's spoken reply is played through the default speakers
with `sounddevice` (falling back to `winsound` on Windows); if no player is
available it warns instead of failing silently — the WAV is always saved so you
can play it yourself.

## Voice cloning (audio.cpp TTS)

Clone a voice from a short reference WAV. **Cloning-capable models only**
(e.g. `chatterbox`, `qwen3_tts_base`) — the script checks the model's `cloning`
capability and tells you how to switch if it cannot clone.

```bash
python examples/simple/simple_voice_cloning.py \
    --reference my_voice.wav \
    --text "This is a cloned voice." \
    --out output/cloned.wav

# choose the cloning model explicitly
python examples/simple/simple_voice_cloning.py --model chatterbox \
    --reference my_voice.wav --text "Hello in your voice"
```

Cloning models use the reference clip (not preset voices). See the audio.cpp TTS
binding README («For agents — how to drive this binding») for the per-model
voice rules, per-profile GPU placement and cloning metadata.

## All simple examples write to `output/`

Every example saves its media under `output/` (git-ignored):
`output/tts_output.wav`, `output/reply.wav`, `output/cloned.wav`, etc.
