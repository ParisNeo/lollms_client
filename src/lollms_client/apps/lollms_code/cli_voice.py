
"""
Voice mode for lollms-code: Speech → chat() → Speech.

This module adds an ``--audio`` front-end to the interactive lollms-code CLI.
It deliberately reuses :meth:`LollmsPersonality.chat` with the normal
``StreamRenderer`` — the *same* call the text REPL makes — so the whole
lollms-code machinery (discussion history, tools, artefacts, end-tags,
scratchpad, memory, sub-agents, …) keeps working exactly as in text mode.

Voice-mode-specific behaviour (all gated to this module — text mode is
unaffected):

* **Incremental (streaming) TTS** — the agent's prose is fed to a
  :class:`_StreamingSpeaker` as it streams. Sentences are synthesized and
  played on the fly, so the first words are heard long before the model
  finishes generating.
* **Markdown stripping** — ``**bold**``, ``#``/``##`` headings, backticks,
  code fences, links and list markers are stripped before synthesis so the
  speech engine never pronounces markup.
* **Concise tool narration** — tool-call events are NOT read verbatim.
  The voice only says "Executing <tool>…", "…succeeded", "…failed", and
  similar short cues; the full logs stay on screen.
* **Voice-driven confirmations** — permission prompts (safe-mode execution
  authorization, ``user_interaction_handler`` questions) are spoken and the
  answer is captured by the microphone instead of ``input()``.

Flow per turn::

    microphone (VAD auto-stop)  ──WAV──▶  client.stt.transcribe_audio()
        │                                          │ transcript
        │                                          ▼
        │                        personality.chat(prompt=transcript,
        │                                         lollms_client=client,
        │                                         streaming_callback=voice_renderer, …)
        │                                          │ streamed reply text
        │                                          ▼
        └──── playback ◀──WAV──  client.tts.generate_audio(sentence_chunk)

Both a TTS and an STT binding MUST be configured (``is_configured(require_tts=True,
require_stt=True)``); the caller checks that before entering this module.

Commands you can say (or type at the prompt): say/type ``/exit`` or ``stop`` to
leave voice mode.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import queue
import re
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Optional

from ascii_colors import ASCIIColors

# ────────────────────────────────────────────────────────────────────────────
# Waiting indicator (rich spinner, with a printable fallback)
# ────────────────────────────────────────────────────────────────────────────

try:  # real rich (not the ascii_colors shim) gives us a live spinner
    from rich.console import Console as _RichConsole  # type: ignore

    _SPINNER_CONSOLE: Optional[Any] = _RichConsole(stderr=False)
except Exception:  # pragma: no cover - rich should normally be present
    _SPINNER_CONSOLE = None


@contextlib.contextmanager
def _waiting(message: str):
    """Shows an animated spinner (``message``) for the duration of the block.

    Uses Rich's live ``status`` when available; otherwise prints the message
    once so the user still knows what the program is doing. Never raises.
    """
    if _SPINNER_CONSOLE is not None:
        try:
            with _SPINNER_CONSOLE.status(message, spinner="dots"):
                yield
            return
        except Exception:  # pragma: no cover - fall back to plain print
            pass
    try:
        ASCIIColors.info(message)
    except Exception:
        pass
    yield


class _LiveSpinner:
    """A live Rich spinner whose message can be updated while it runs.

    Used while *recording*: shows ``🎤 Listening…`` and switches to
    ``🎙 speech detected…`` the moment the VAD fires, so the user always knows
    whether the mic is live and whether their voice was heard.
    """

    def __init__(self, message: str) -> None:
        self._message = message
        self._status = None
        self._cm = None

    def update(self, message: str) -> None:
        self._message = message
        if self._status is not None:
            try:
                self._status.update(message)
            except Exception:
                pass

    def __enter__(self):
        if _SPINNER_CONSOLE is not None:
            try:
                self._cm = _SPINNER_CONSOLE.status(self._message, spinner="dots")
                self._status = self._cm.__enter__()
                return self
            except Exception:
                self._cm = None
                self._status = None
        try:
            ASCIIColors.info(self._message)
        except Exception:
            pass
        return self

    def __exit__(self, *exc_info):
        if self._cm is not None:
            try:
                self._cm.__exit__(*exc_info)
            except Exception:
                pass
        return False


# ────────────────────────────────────────────────────────────────────────────
# Markdown → speakable plain text
# ────────────────────────────────────────────────────────────────────────────

# Fenced code block (```lang ... ```) — removed entirely: the voice should not
# read code aloud, and code-block content is useless when spoken.
_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
# Inline code (`code`) — keep the word but drop the backticks.
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
# Markdown link [label](url) → keep the label only.
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
# Images ![alt](url) → drop entirely.
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
# HTML/XML tags (<...>) → drop.
_TAG_RE = re.compile(r"<[^>]+>")
# Emphasis / strikethrough markers.
_EMPHASIS_RE = re.compile(r"(\*\*\*|\*\*|\*|___|__|_|~~|~)")
# Heading / quote / list markers at line starts.
_LINE_MARKER_RE = re.compile(r"(?m)^\s{0,3}(#{1,6}\s+|>\s+|[-*+]\s+|\d+\.\s+)")
# Horizontal rule.
_HR_RE = re.compile(r"(?m)^\s*([-*_]\s*){3,}$")
# Collapse whitespace runs.
_WS_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_MARKDOWN_UNICODE_MAP = {
    "\u2018": "'", "\u2019": "'",   # curly single quotes
    "\u201c": '"', "\u201d": '"',   # curly double quotes
    "\u2013": "-", "\u2014": "-",   # en/em dash
    "\u2026": "...",                 # ellipsis
}


def strip_markdown_for_speech(text: str) -> str:
    """Return ``text`` with Markdown/HTML markup removed for TTS synthesis.

    Strips fenced code blocks, backticks, headings, list/quote markers,
    emphasis markers (``**``/``__``/``*``/``_``/``~~``), links and raw tags,
    and normalizes curly quotes / dashes to plain ASCII so the synthesizer
    does not pronounce punctuation artifacts.
    """
    if not text:
        return ""
    out = text
    out = _FENCED_CODE_RE.sub(" ", out)
    out = _MD_IMAGE_RE.sub(" ", out)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _INLINE_CODE_RE.sub(r"\1", out)
    out = _TAG_RE.sub(" ", out)
    out = _HR_RE.sub("\n", out)
    out = _LINE_MARKER_RE.sub("", out)
    out = _EMPHASIS_RE.sub("", out)
    for src, dst in _MARKDOWN_UNICODE_MAP.items():
        out = out.replace(src, dst)
    out = _WS_RE.sub(" ", out)
    out = _MULTI_NEWLINE_RE.sub("\n\n", out)
    return out.strip()


# ────────────────────────────────────────────────────────────────────────────
# Small, dependency-light audio helpers
# ────────────────────────────────────────────────────────────────────────────

_SAMPLE_RATE = 16000          # 16 kHz mono — what audio.cpp ASR expects
_BLOCK_MS = 30                # frame size for the VAD
_BLOCK_FRAMES = int(_SAMPLE_RATE * _BLOCK_MS / 1000)  # samples per VAD frame


def _ensure_sounddevice():
    """Imports ``sounddevice``, installing it on demand through pipmaster."""
    try:
        import sounddevice as sd  # type: ignore
        return sd
    except ImportError:
        try:
            import pipmaster as pm  # type: ignore

            pm.ensure_packages(["sounddevice"])
            import sounddevice as sd  # type: ignore
            return sd
        except Exception as exc:  # pragma: no cover - environment-specific
            raise RuntimeError(
                "Voice mode needs the 'sounddevice' package (microphone + playback). "
                "Install it with:  pip install sounddevice"
            ) from exc


def _rms(pcm: bytes) -> float:
    """Root-mean-square loudness of a 16-bit little-endian PCM buffer."""
    n = len(pcm) // 2
    if n == 0:
        return 0.0
    total = 0.0
    for i in range(0, n * 2, 2):
        s = int.from_bytes(pcm[i:i + 2], "little", signed=True)
        total += s * s
    return math.sqrt(total / n)


def _write_wav(path: Path, pcm: bytes, samplerate: int = _SAMPLE_RATE) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(samplerate)
        w.writeframes(pcm)
    return path


def _extract_text(result: Any) -> str:
    """Pulls plain text out of whatever ``transcribe_audio`` / ``chat`` returns."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        for key in ("text", "transcript", "content", "response", "message"):
            v = result.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()
            if isinstance(v, dict):
                nested = _extract_text(v)
                if nested:
                    return nested
        return ""
    return str(result).strip()


def _extract_audio(result: Any) -> bytes:
    """TTS bindings return bytes (or sometimes a path/file-like); normalize."""
    if result is None:
        return b""
    if isinstance(result, (bytes, bytearray)):
        return bytes(result)
    if hasattr(result, "read"):
        return bytes(result.read())
    # A dict with an 'audio' payload, or a path
    if isinstance(result, dict):
        for key in ("audio", "wav", "data", "bytes"):
            if key in result and result[key]:
                return _extract_audio(result[key])
        return b""
    p = Path(str(result))
    return p.read_bytes() if p.is_file() else b""


# ────────────────────────────────────────────────────────────────────────────
# Microphone capture with voice-activity auto-stop
# ────────────────────────────────────────────────────────────────────────────

def _open_mic_queue(
    sd, block: int, gate: Optional[threading.Event] = None
) -> tuple[Any, "queue.Queue[bytes]"]:
    """Opens a raw microphone capture stream feeding a frame queue.

    Returned separately from :func:`record_utterance` so the caller can
    *pre-warm* the microphone (e.g. while a spoken welcome plays) and never miss
    the user's first words. The queue is FIFO, so pre-captured frames are
    consumed first by the first :func:`record_utterance` call.

    ``gate`` (optional): a threading.Event. While it is SET the stream keeps
    *listening* (frames are consumed from the audio device — the stream stays
    open) but frames are **dropped** instead of enqueued. That is how voice
    mode blocks audio input during generation: the mic never closes, we just
    mute what it captures so no stale / echoed audio piles up for the next turn.
    """
    q: "queue.Queue[bytes]" = queue.Queue()

    def _cb(indata, _frames, _time, _status):  # noqa: ANN001
        if gate is not None and gate.is_set():
            return
        q.put(bytes(indata))

    stream = sd.RawInputStream(
        samplerate=_SAMPLE_RATE,
        blocksize=block,
        dtype="int16",
        channels=1,
        callback=_cb,
    )
    stream.start()
    return stream, q


# ── Human-speech vs noise discrimination ───────────────────────────────────
# Pure loudness (RMS) can't tell a voice from a fan, a bump or a click. The
# gate below combines a speech-band energy ratio (human voice concentrates
# energy in ~300–3400 Hz), a spectral-flatness test (broadband noise is flat,
# speech is formant-rich) and an adaptive noise floor, and then *requires*
# the detection to persist for several consecutive frames before an utterance
# starts — so a single noise spike never triggers a phantom request.
_SPEECH_BAND_HZ = (300.0, 3400.0)
_NOISE_FLOOR_FACTOR = 2.5          # speech must be this × the noise floor
_NOISE_FLOOR_INIT = 120.0          # starting guess (int16 RMS)
_NOISE_FLOOR_MIN = 25.0
_NOISE_FLOOR_MAX = 3000.0
_NOISE_FLOOR_EMA = 0.05            # learning rate of the noise-floor tracker
_CALIBRATION_FRAMES = 8            # ~240 ms of ambient calibration at start
_SPEECH_ONSET_FRAMES = 3           # ~90 ms of sustained speech before "started"

# Spectral acceptance thresholds (speech vs. ambient noise). Human voice is
# formant-rich (high speech-band ratio, low spectral flatness, low ZCR);
# broadband noise is the opposite. Two tiers: "voiced" (strong) or "soft".
# The speech gate must accept REAL speech from ordinary mics (muffled laptop
# arrays, noisy rooms). Over-strict values here silently reject the user's
# voice, so onset never fires and the recorder runs to the 30 s cap before
# reporting "no speech detected". Thresholds below are deliberately permissive.
_VOICED_BAND_RATIO_MIN = 0.45
_VOICED_FLATNESS_MAX = 0.45
_VOICED_ZCR_MAX = 0.45
_SOFT_BAND_RATIO_MIN = 0.35
_SOFT_FLATNESS_MAX = 0.60
_SOFT_ZCR_MAX = 0.42
_FALLBACK_ZCR_MAX = 0.35           # used only when numpy is unavailable
# Hard ceiling for the adaptive threshold: a momentarily loud calibration
# must never make the mic deaf to speech. threshold() is clamped to
# max(vad_floor, ...) <= vad_floor * _ADAPTIVE_THRESHOLD_FACTOR_MAX.
_ADAPTIVE_THRESHOLD_FACTOR_MAX = 4.0
# Borderline-frame rejection limits (only applied between 1.0x and 1.5x of the
# threshold): above these the frame is clearly broadband noise (hiss / fan),
# not speech. Generous on purpose — speech must never be rejected here.
_BORDERLINE_FLATNESS_MAX = 0.75
_BORDERLINE_ZCR_MAX = 0.60
# When no speech onset is detected for this long after calibration, give up
# quickly (return empty so the caller re-listens) instead of waiting max_seconds.
_NO_ONSET_BAIL_SECONDS = 8.0
# End-of-speech silence is snappy: stop ~0.7 s after speech stops.
_DEFAULT_SILENCE_SECONDS = 0.7


class _SpeechGate:
    """Classifies 16 kHz mono int16 frames as human speech vs ambient noise.

    Combines an adaptive noise floor with spectral checks. Uses ``numpy`` for
    the FFT when available and falls back to an RMS + zero-crossing heuristic
    otherwise, so the voice loop never depends on numpy being installed.
    """

    def __init__(self, vad_floor: float) -> None:
        self._vad_floor = max(float(vad_floor), 1.0)
        self.noise_floor = _NOISE_FLOOR_INIT
        self._calibrated = False
        self._calib_frames = 0
        self._calib_accum = 0.0
        try:
            import numpy as _np  # type: ignore
            self._np = _np
        except Exception:
            self._np = None

    # ── pure helpers ──
    @staticmethod
    def _zcr(pcm: bytes) -> float:
        n = len(pcm) // 2
        if n < 2:
            return 0.0
        crossings = 0
        prev = int.from_bytes(pcm[0:2], "little", signed=True)
        for i in range(2, n * 2, 2):
            cur = int.from_bytes(pcm[i:i + 2], "little", signed=True)
            if (cur >= 0) != (prev >= 0):
                crossings += 1
            prev = cur
        return crossings / float(n - 1)

    def _spectral_features(self, pcm: bytes) -> tuple[float, float]:
        """Returns (band_ratio, flatness) for the frame, or (-1, -1) if n/a."""
        np = self._np
        if np is None:
            return -1.0, -1.0
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        n = samples.size
        if n < 32:
            return -1.0, -1.0
        window = np.hanning(n).astype(np.float32)
        spectrum = np.abs(np.fft.rfft(samples * window)) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / _SAMPLE_RATE)
        total = float(spectrum.sum())
        if total <= 0.0:
            return 0.0, 1.0
        lo, hi = _SPEECH_BAND_HZ
        band_mask = (freqs >= lo) & (freqs <= hi)
        band_ratio = float(spectrum[band_mask].sum() / total)
        # Spectral flatness (geometric / arithmetic mean) over the audible band.
        audible = spectrum[(freqs >= 80.0) & (freqs <= 7000.0)]
        audible = np.maximum(audible, 1e-12)
        if audible.size:
            geo = float(np.exp(np.mean(np.log(audible))))
            arith = float(np.mean(audible))
            flatness = geo / arith if arith > 0 else 1.0
        else:
            flatness = 1.0
        return band_ratio, flatness

    # ── public ──
    def calibrate(self, pcm: bytes) -> None:
        """Records an ambient-noise frame into the initial floor estimate."""
        self._calib_accum += _rms(pcm)
        self._calib_frames += 1
        if self._calib_frames >= _CALIBRATION_FRAMES:
            self.noise_floor = max(
                _NOISE_FLOOR_MIN,
                min(_NOISE_FLOOR_MAX, self._calib_accum / self._calib_frames),
            )
            self._calibrated = True

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    def threshold(self) -> float:
        adaptive = self.noise_floor * _NOISE_FLOOR_FACTOR
        cap = self._vad_floor * _ADAPTIVE_THRESHOLD_FACTOR_MAX
        return max(self._vad_floor, min(adaptive, cap))

    def is_speech(self, pcm: bytes) -> bool:
        """True when the frame looks like human speech (not ambient noise).

        Energy is the PRIMARY signal: any frame clearly above the adaptive
        threshold is accepted outright. The spectral checks only ever REJECT
        obviously broadband noise (hiss / fans) in the borderline band — they
        must never be a hard requirement, because a valid voice frame routinely
        fails one narrow spectral test (sibilants raise ZCR, a hissy mic lowers
        the band ratio), which used to make the recorder deaf.
        """
        rms = _rms(pcm)
        threshold = self.threshold()
        if rms < threshold:
            # Quiet frame — feed the noise-floor tracker.
            self._update_noise_floor(rms)
            return False

        # Clearly above threshold → speech. Skip the fragile spectral tests.
        if rms >= threshold * 1.15:
            return True

        # Barely above threshold (sits between 1.0x and 1.15x): reject only a
        # frame that looks unmistakably like broadband noise (hiss / fan).
        band_ratio, flatness = self._spectral_features(pcm)
        if band_ratio < 0.0:
            # No numpy: accept the frame unless extremely hissy.
            return self._zcr(pcm) < _BORDERLINE_ZCR_MAX

        zcr = self._zcr(pcm)
        if flatness > _BORDERLINE_FLATNESS_MAX and zcr > _BORDERLINE_ZCR_MAX:
            self._update_noise_floor(rms)
            return False
        return True

    def _update_noise_floor(self, rms: float) -> None:
        if rms <= 0:
            return
        self.noise_floor = max(
            _NOISE_FLOOR_MIN,
            min(_NOISE_FLOOR_MAX,
                (1.0 - _NOISE_FLOOR_EMA) * self.noise_floor + _NOISE_FLOOR_EMA * rms),
        )


def record_utterance(
    *,
    max_seconds: float = 30.0,
    silence_seconds: float = _DEFAULT_SILENCE_SECONDS,
    vad_threshold: float = 200.0,
    min_speech_seconds: float = 0.3,
    pre_roll_seconds: float = 0.25,
    status_writer: Optional[Callable[[str], None]] = None,
    shared_queue: "Optional[queue.Queue[bytes]]" = None,
) -> bytes:
    """Records one spoken utterance from the default microphone and returns
    it as 16 kHz mono 16-bit PCM bytes.

    The recorder waits for speech onset (RMS above ``vad_threshold``), keeps a
    short pre-roll so the first syllable isn't clipped, and stops after
    ``silence_seconds`` of quiet once at least ``min_speech_seconds`` have been
    captured. Hard-capped at ``max_seconds``.

    ``status_writer`` (optional) receives short phase messages (e.g.
    ``"🎤 Listening…"`` → ``"🎙 speech detected…"``) so the caller can drive a
    live spinner instead of printing stale lines.
    """
    sd = _ensure_sounddevice()

    def _status(msg: str) -> None:
        if status_writer is not None:
            try:
                status_writer(msg)
            except Exception:
                pass

    block = _BLOCK_FRAMES
    pre_roll_frames = max(1, int(pre_roll_seconds * 1000 / _BLOCK_MS))
    max_frames = int(max_seconds * 1000 / _BLOCK_MS)
    no_onset_bail_frames = max(1, int(_NO_ONSET_BAIL_SECONDS * 1000 / _BLOCK_MS))

    frames: list[bytes] = []
    pre_roll: list[bytes] = []
    started = False
    speech_frames = 0
    silent_frames = 0
    silent_limit = int(silence_seconds * 1000 / _BLOCK_MS)
    min_speech_frames = int(min_speech_seconds * 1000 / _BLOCK_MS)

    # Use a pre-warmed queue/stream when supplied so an already-open mic keeps
    # capturing while the assistant speaks — the user's first words are never
    # lost (fixes "I have to talk twice to start").
    stream_cm = None
    if shared_queue is not None:
        q = shared_queue
    else:
        q = queue.Queue()

        def _cb(indata, _frames, _time, _status):  # noqa: ANN001
            q.put(bytes(indata))

        stream_cm = sd.RawInputStream(
            samplerate=_SAMPLE_RATE,
            blocksize=block,
            dtype="int16",
            channels=1,
            callback=_cb,
        )

    gate = _SpeechGate(vad_threshold)
    _status("🎤 Calibrating microphone (ambient noise)…")

    cm = stream_cm if stream_cm is not None else contextlib.nullcontext()
    with cm:
        n = 0
        onset_streak = 0
        frames_after_calibration = 0
        _max_rms = 0.0
        _speech_frames_seen = 0
        while n < max_frames:
            try:
                chunk = q.get(timeout=1.0)
            except queue.Empty:
                continue
            n += 1

            # ── Ambient calibration phase: sample the background before we
            # start trusting speech detections, so a noisy room raises the
            # floor instead of triggering phantom utterances.
            if not gate.calibrated:
                gate.calibrate(chunk)
                pre_roll.append(chunk)
                if len(pre_roll) > pre_roll_frames:
                    pre_roll.pop(0)
                if gate.calibrated:
                    _status("🎤 Listening… (speak now; pause to finish)")
                continue

            # No onset after calibration for a while → give up promptly so the
            # caller can re-listen instead of waiting the full max_seconds.
            frames_after_calibration += 1
            if frames_after_calibration > no_onset_bail_frames and not started:
                if os.environ.get("LOLLMS_VOICE_DEBUG"):
                    ASCIIColors.info(
                        f"[LOLLMS_DEBUG] voice: no onset after "
                        f"{frames_after_calibration} frames "
                        f"(threshold={gate.threshold():.0f}, "
                        f"noise_floor={gate.noise_floor:.0f}, "
                        f"max_rms={_max_rms:.0f}, speech_frames_seen={_speech_frames_seen})"
                    )
                break

            looks_like_speech = gate.is_speech(chunk)
            _frame_rms = _rms(chunk)
            if _frame_rms > _max_rms:
                _max_rms = _frame_rms
            if looks_like_speech:
                _speech_frames_seen += 1

            if not started:
                pre_roll.append(chunk)
                if len(pre_roll) > pre_roll_frames:
                    pre_roll.pop(0)
                onset_streak = onset_streak + 1 if looks_like_speech else 0
                # Require several consecutive speech frames before we accept
                # onset — a lone click / bump never starts an utterance.
                if onset_streak >= _SPEECH_ONSET_FRAMES:
                    started = True
                    frames.extend(pre_roll)
                    pre_roll.clear()
                    speech_frames = onset_streak
                    silent_frames = 0
                    _status("🎙  speech detected… (pause when done)")
                continue

            frames.append(chunk)
            if looks_like_speech:
                speech_frames += 1
                silent_frames = 0
            else:
                silent_frames += 1
                if silent_frames >= silent_limit and speech_frames >= min_speech_frames:
                    break

    pcm = b"".join(frames)
    if not pcm:
        ASCIIColors.warning("  (no speech detected — listening again)")
    return pcm


def _drain_queue(q: "Optional[queue.Queue[bytes]]") -> None:
    """Discards any buffered frames in ``q`` (best effort, non-blocking)."""
    if q is None:
        return
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            return
        except Exception:
            return


# How long to keep the mic muted AFTER playback ends so the device buffer and
# the room echo tail never reach the STT as a phantom user utterance.
_ECHO_SETTLE_SECONDS = 0.35


def _mute_mic(mic_gate: Optional[threading.Event], q: "Optional[queue.Queue[bytes]]") -> None:
    """Starts muting: gate the queue and drop anything already buffered.

    Call this BEFORE any TTS playback (welcome, reply, prompts) so the assistant
    never hears its own voice. The mic stream stays open — frames are simply
    discarded while the gate is set.
    """
    if mic_gate is not None:
        mic_gate.set()
    _drain_queue(q)


def _resume_listening(
    mic_gate: Optional[threading.Event],
    q: "Optional[queue.Queue[bytes]]",
    settle_seconds: float = _ECHO_SETTLE_SECONDS,
) -> None:
    """Ends muting: wait out the echo tail, drop residue, then un-gate.

    The settle delay matters because the audio device buffer + speaker tail
    keep arriving for a few hundred ms after rendering finishes. Without it the
    very first captured frames are the assistant's own last words.
    """
    if settle_seconds > 0:
        try:
            time.sleep(settle_seconds)
        except Exception:
            pass
    _drain_queue(q)
    if mic_gate is not None:
        mic_gate.clear()


def play_wav_bytes(wav_bytes: bytes, *, stop_event: Optional[threading.Event] = None) -> None:
    """Plays WAV bytes through the default speakers (interruptible)."""
    if not wav_bytes:
        return
    sd = _ensure_sounddevice()
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            sr = w.getframerate()
            ch = w.getnchannels()
            width = w.getsampwidth()
            raw = w.readframes(w.getnframes())
        import numpy as np  # type: ignore

        if width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
        elif width == 1:
            data = (np.frombuffer(raw, dtype="uint8").astype("float32") - 128.0) / 128.0
        else:  # 4-byte (int32/float32)
            data = np.frombuffer(raw, dtype="<i4").astype("float32") / 2147483648.0
        if ch > 1:
            data = data.reshape(-1, ch)

        sd.play(data, sr)
        # Poll so a barge-in can cut playback short.
        while True:
            stream = sd.get_stream() if hasattr(sd, "get_stream") else None
            active = getattr(stream, "active", False) if stream is not None else False
            if stop_event is not None and stop_event.is_set():
                sd.stop()
                break
            if not active:
                break
            time.sleep(0.05)
    except Exception as exc:  # pragma: no cover - device-specific
        ASCIIColors.warning(f"  ⚠  could not play audio: {exc}")


# ────────────────────────────────────────────────────────────────────────────
# Streaming TTS: sentence-chunked synthesis + immediate playback
# ────────────────────────────────────────────────────────────────────────────

# ── Punctuation-aware chunking for streaming TTS ───────────────────────────
# A text stream is split into speakable units AS IT ARRIVES so synthesis can
# start on the first complete phrase while the model is still generating.
# We split on sentence-ending punctuation (with or without a following space)
# and on hard newlines. A short fragment is held back until it grows past the
# minimum length so the voice never utters choppy micro-chunks.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
# A chunk ending in one of these always ends a speakable unit (even split
# without whitespace, e.g. "Hello.World" from a tight token stream).
_TERMINAL_PUNCT = ".!?…"
_IDLE_FLUSH_SECONDS = 0.30   # how long the model may pause before we flush a partial chunk
_IDLE_FLUSH_MIN_CHARS = 8    # partial buffer spoken on pause (lowercase onset latency)
_MIN_CHUNK_CHARS = 16        # avoid tiny fragments that sound choppy


def _decode_wav_to_float32(wav_bytes: bytes) -> "tuple[Any, int]":
    """Decodes WAV bytes → (float32 mono samples, samplerate).

    Returns ``(None, 0)`` on any decode failure so callers can skip a bad chunk
    without breaking the continuous stream.
    """
    if not wav_bytes:
        return None, 0
    try:
        import numpy as np  # type: ignore

        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            sr = w.getframerate()
            ch = w.getnchannels()
            width = w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
        elif width == 1:
            data = (np.frombuffer(raw, dtype="uint8").astype("float32") - 128.0) / 128.0
        else:  # 4-byte (int32/float32)
            data = np.frombuffer(raw, dtype="<i4").astype("float32") / 2147483648.0
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)
        return np.ascontiguousarray(data, dtype="float32"), int(sr)
    except Exception:
        return None, 0


class _ContinuousAudioPlayer:
    """A single, persistent output stream that plays queued frames gaplessly.

    Unlike per-chunk ``sd.play`` (which restarts the device for every chunk and
    left audible gaps), this keeps ONE output stream open for the whole turn.
    The player thread pulls ``(float32_samples, samplerate)`` tuples and writes
    them straight into the stream back-to-back, so consecutive synthesized
    chunks are rendered seamlessly with no restart latency or polling lag.

    A samplerate change between chunks (rare) triggers a stream rebuild; a
    ``stop_event`` cuts playback immediately for barge-in.
    """

    def __init__(self, stop_event: Optional[threading.Event] = None) -> None:
        self._stop_event = stop_event or threading.Event()
        self._q: "queue.Queue[Optional[tuple[Any, int]]]" = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name="voice-audio-play", daemon=True
        )
        self._thread.start()

    def feed(self, wav_bytes: bytes) -> None:
        """Decodes a WAV chunk and enqueues its frames for continuous playback."""
        if self._stop_event.is_set():
            return
        samples, sr = _decode_wav_to_float32(wav_bytes)
        if samples is not None and sr > 0:
            self._q.put((samples, sr))

    def close(self) -> None:
        """Signals end-of-stream and blocks until queued audio has been played."""
        self._q.put(None)
        self._thread.join()

    def abort(self) -> None:
        """Stops playback as soon as possible (barge-in)."""
        self._stop_event.set()
        self._q.put(None)

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def _run(self) -> None:
        sd = None
        stream = None
        cur_sr: Optional[int] = None
        try:
            while True:
                if self._stop_event.is_set():
                    break
                try:
                    item = self._q.get(timeout=0.25)
                except queue.Empty:
                    # No more queued audio right now; keep the stream open so a
                    # late-arriving chunk still plays gaplessly. Stop only when
                    # an explicit sentinel arrives or we're aborted.
                    continue
                if item is None:
                    break
                samples, sr = item
                if self._stop_event.is_set():
                    break
                if sd is None:
                    sd = _ensure_sounddevice()
                # (Re)open the stream when the first chunk arrives or the rate changes.
                if stream is None or cur_sr != sr:
                    try:
                        if stream is not None:
                            stream.stop()
                            stream.close()
                    except Exception:
                        pass
                    stream = sd.OutputStream(samplerate=sr, channels=1, dtype="float32")
                    stream.start()
                    cur_sr = sr
                # Write in bounded slices so a barge-in can interrupt mid-chunk.
                try:
                    stream.write(samples)
                except Exception as exc:  # noqa: BLE001 - device-specific failure
                    ASCIIColors.warning(f"  ⚠  could not play audio: {exc}")
                    break
        finally:
            try:
                if stream is not None:
                    stream.stop()
                    stream.close()
            except Exception:
                pass


def _pop_speakable_unit(buffer: str) -> tuple[Optional[str], str]:
    """Pulls the next COMPLETE speakable sentence off ``buffer``.

    A unit is only returned when it is a full sentence ending in terminal
    punctuation (``. ! ? …``) followed by whitespace, or a complete line
    terminated by a newline (``\\n``). This is deliberate: speaking clauses or
    word fragments produced the robotic mid-sentence dribble ("Building / L /
    CP / Tools / : ..."). The voice must never start a segment that is still
    incomplete — every unit ends with a sentence terminator or a newline.

    Returns ``(unit, rest)`` where ``unit`` is ``None`` when the buffer does
    not yet contain a complete speakable sentence.
    """
    if not buffer:
        return None, ""

    # 1. A newline always closes a complete segment (headings, list items, the
    #    end of a paragraph). Prefer whichever boundary comes FIRST.
    newline_idx = buffer.find("\n")
    # 2. A sentence terminator followed by whitespace.
    sentence_match = _SENTENCE_SPLIT_RE.search(buffer)

    candidates: list[tuple[int, int]] = []
    if newline_idx != -1:
        candidates.append((newline_idx, newline_idx + 1))
    if sentence_match is not None:
        candidates.append((sentence_match.start(), sentence_match.end()))

    if not candidates:
        return None, buffer

    # Earliest boundary in the stream wins (keeps sentence order intact).
    head_end, rest_start = min(candidates, key=lambda c: c[0])
    head = buffer[:head_end].strip()
    rest = buffer[rest_start:]

    if not head:
        # Segment was only whitespace/newline — drop it and continue.
        return None, rest

    # Guard against a lone stray terminator producing a 1-char "sentence".
    if head[-1] in _TERMINAL_PUNCT or head[-1] == "\n" or len(head) >= 8:
        return head, rest
    # Too short to be a real sentence (e.g. "1.") — wait for more text.
    return None, buffer


class _StreamingSpeaker:
    """Streams text → punctuation chunks → TTS synthesis → playback, in parallel.

    Three concurrent stages decouple generation from speech so the output is
    smooth and never stalls:

    * **chunker** (runs in :meth:`feed`'s caller — the generation thread):
      :meth:`feed` appends streamed text and immediately enqueues any complete
      speakable unit (punctuation-aware) to the synthesis queue.
    * **synth worker** thread: pulls chunks, strips Markdown, calls
      ``tts.generate_audio`` and pushes the resulting WAV bytes onto the
      playback queue — so synthesis of chunk N+1 overlaps playback of chunk N.
    * **playback worker** thread: plays queued WAVs back-to-back; abortable via
      ``stop_event``.

    :meth:`finish` flushes the tail, closes the queues and blocks until every
    chunk has been synthesized and played.

    When ``play`` is False the audio is still synthesized (and written to
    ``out_dir`` when given) but not played — for scripting/smoke tests.
    """

    def __init__(
        self,
        tts: Any,
        *,
        play: bool = True,
        out_dir: Optional[Path] = None,
        stamp: str = "",
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        self._tts = tts
        self._play = play
        self._out_dir = out_dir
        self._stamp = stamp
        self._stop_event = stop_event or threading.Event()
        self._raw_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._text_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._audio_q: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._buffer = ""
        self._chunk_counter = 0
        self._finished = False

        self._player = _ContinuousAudioPlayer(stop_event=self._stop_event)
        self._chunker_thread = threading.Thread(
            target=self._chunker_run, name="voice-tts-chunk", daemon=True
        )
        self._synth_thread = threading.Thread(
            target=self._synth_run, name="voice-tts-synth", daemon=True
        )
        self._play_thread = threading.Thread(
            target=self._play_run, name="voice-tts-play", daemon=True
        )
        self._chunker_thread.start()
        self._synth_thread.start()
        self._play_thread.start()

    # ── public API ──
    def feed(self, text: str) -> None:
        """Appends streamed text to the chunker queue (non-blocking)."""
        if not text or self._finished:
            return
        self._raw_q.put(text)

    def finish(self) -> None:
        """Flushes the tail and blocks until all speech has been played."""
        if self._finished:
            return
        self._finished = True
        self._raw_q.put(None)
        self._chunker_thread.join()
        self._text_q.put(None)
        self._synth_thread.join()
        self._play_thread.join()

    def abort(self) -> None:
        """Stops synthesis + playback as soon as possible."""
        self._finished = True
        self._stop_event.set()
        try:
            self._player.abort()
        except Exception:
            pass
        for q in (self._raw_q, self._text_q, self._audio_q):
            try:
                q.put(None)
            except Exception:
                pass

    def is_busy(self) -> bool:
        """True while any streaming stage (chunk/synth/play) is still running."""
        return any(
            getattr(t, "is_alive", lambda: False)()
            for t in (self._chunker_thread, self._synth_thread, self._play_thread)
        )

    # ── chunker worker: raw text → speakable units (idle-aware) ──
    def _chunker_run(self) -> None:
        """Splits streamed text into COMPLETE speakable sentences.

        Pulls raw text from ``_raw_q`` and only enqueues a unit when it is a
        complete sentence (ends with terminal punctuation or a newline). There
        is deliberately NO idle partial-flush: speaking a mid-sentence fragment
        when the model paused produced the robotic word-by-word dribble. The
        final tail (if any) is flushed only on shutdown.
        """
        while True:
            try:
                piece = self._raw_q.get()
            except Exception:
                break
            if piece is None:
                break
            self._buffer += piece
            while True:
                unit, rest = _pop_speakable_unit(self._buffer)
                if unit is None:
                    break
                self._buffer = rest
                self._text_q.put(unit)
        # Flush any remaining tail on shutdown (unextracted final sentence).
        tail = self._buffer.strip()
        self._buffer = ""
        if tail:
            self._text_q.put(tail)

    # ── synth worker: text chunk → WAV bytes ──
    def _synth_run(self) -> None:
        while True:
            try:
                chunk = self._text_q.get()
            except Exception:
                break
            if chunk is None:
                break
            if self._stop_event.is_set():
                continue
            audio = self._synthesize(chunk)
            if audio:
                self._audio_q.put(audio)
        self._audio_q.put(None)

    def _synthesize(self, raw: str) -> bytes:
        speakable = strip_markdown_for_speech(raw)
        if not speakable:
            return b""
        try:
            audio = _extract_audio(self._tts.generate_audio(speakable))
        except Exception as exc:  # noqa: BLE001 - TTS failure must not break the loop
            ASCIIColors.warning(f"  ⚠  TTS failed on a chunk: {exc}")
            return b""
        if not audio:
            return b""
        if self._out_dir is not None:
            self._chunk_counter += 1
            wav_path = self._out_dir / f"voice_{self._stamp}_{self._chunk_counter:03d}.wav"
            try:
                wav_path.write_bytes(audio)
            except OSError:
                pass
        return audio

    # ── playback worker: WAV bytes → continuous output stream ──
    def _play_run(self) -> None:
        # Feeds decoded frames into the single persistent output stream; the
        # stream itself is owned by ``_player`` so chunks play gaplessly.
        while True:
            try:
                audio = self._audio_q.get()
            except Exception:
                break
            if audio is None:
                break
            if self._play and not self._stop_event.is_set():
                self._player.feed(audio)
        # End of this turn's audio: let the stream drain whichever frames remain.
        try:
            if self._play and not self._stop_event.is_set():
                self._player.close()
            else:
                self._player.abort()
        except Exception:
            pass


# ────────────────────────────────────────────────────────────────────────────
# Voice-aware renderer: streams prose to TTS, narrates tools concisely
# ────────────────────────────────────────────────────────────────────────────

# Short spoken cues for tool/artefact events (never the full output/logs).
# Spoken cues — kept SPARSE on purpose: the assistant's prose is the real
# narration; events are only announced when the user genuinely benefits
# (a file being written — by name — or a tool failing). Routine success
# chatter is suppressed so the voice never babbles over the answer.
_TOOL_START_CUE = "Executing {tool}."
_TOOL_FAILURE_CUE = "{tool} failed."
_ARTEFACT_CREATED_CUE = "{name} created."
_ARTEFACT_UPDATED_CUE = "{name} updated."
_ARTEFACT_FAILED_CUE = "{name} failed."
_SUBAGENT_START_CUE = "Starting a helper agent."


# ── Model HUD: what is loaded, and where ───────────────────────────────────

def _resolve_binding_name(binding: Any) -> str:
    """Best-effort binding name (``binding_name`` attr, else module leaf).

    Some LLM bindings don't forward ``binding_name`` to the base class, so
    their ``binding_name`` stays ``"unknown"``. In that case we fall back to
    the leaf of the binding's module path (e.g. ``…llm_bindings.llama_cpp_server``
    → ``llama_cpp_server``), which is exactly the id used in the config/wizard.
    """
    name = str(getattr(binding, "binding_name", "") or "").strip()
    if name and name.lower() != "unknown":
        return name
    module = type(binding).__module__
    leaf = module.rsplit(".", 1)[-1]
    if leaf and leaf != "__init__":
        return leaf
    return type(binding).__name__


def _describe_placement(binding: Any) -> str:
    """Returns WHERE a binding is loaded (remote host, or local device/backend).

    Attribute-only (no network I/O) so the HUD stays instant. Probed in order:
      1. ``host_address`` → remote HTTP endpoint (ollama, lollms, vllm, whisper…)
      2. ``backend`` / ``device_name`` / ``device`` → explicit local placement
         (audio_cpp TTS/STT, e.g. ``cuda``)
      3. ``n_gpu_layers`` → llama.cpp placement: ``0`` = cpu, positive = N GPU
         layers, negative = all layers offloaded to the GPU
      4. fallback → ``local``
    """
    host = getattr(binding, "host_address", None)
    if host:
        return f"[green]{host}[/green]"

    backend = getattr(binding, "backend", None)
    device_name = getattr(binding, "device_name", None)
    device = getattr(binding, "device", None)
    if backend or device_name or device is not None:
        bits: list[str] = []
        if backend:
            bits.append(str(backend))
        if device_name:
            bits.append(str(device_name))
        elif device is not None:
            bits.append(f"device {device}")
        return f"[green]{' / '.join(bits)}[/green]"

    n_gpu_layers = getattr(binding, "n_gpu_layers", None)
    if isinstance(n_gpu_layers, int) and not isinstance(n_gpu_layers, bool):
        if n_gpu_layers == 0:
            return "[green]cpu[/green]"
        if n_gpu_layers < 0:
            return "[green]gpu (all layers)[/green]"
        return f"[green]gpu ({n_gpu_layers} layers)[/green]"

    return "[green]local[/green]"


def _describe_modality_source(binding: Any, config: Any = None) -> str:
    """One-line description of WHICH model a binding mounted and WHERE it lives.

    Shape: ``<model> <binding> @ <placement>``. See :func:`_describe_placement`
    for the placement rules. Returns ``"not configured"`` when ``binding`` is ``None``.
    """
    if binding is None:
        return "not configured"

    parts: list[str] = []

    model = getattr(binding, "model_name", None)
    if not model and config is not None:
        model = getattr(config, "active_model_name", None)
    if model:
        parts.append(f"[bold yellow]{model}[/bold yellow]")

    parts.append(f"[cyan]{_resolve_binding_name(binding)}[/cyan]")
    parts.append("@ " + _describe_placement(binding))
    return " ".join(parts)


def _resolve_modality_pid(binding: Any) -> Optional[int]:
    """Best-effort OS process id of a modality's backing server, else None.

    Probed in order (attribute-only / cheap local reads, no network):
      1. ``get_process_pid()``      → audio_cpp shared daemon role PID
      2. ``get_server_pid()``       → llama_cpp_server registry PID
      3. ``_get_server_info(name)`` → fallback registry lookup
    Never raises; returns None when no live process is associated.
    """
    if binding is None:
        return None
    for meth_name in ("get_process_pid", "get_server_pid"):
        meth = getattr(binding, meth_name, None)
        if callable(meth):
            try:
                pid = meth()
                if isinstance(pid, int) and pid > 0:
                    return pid
            except Exception:
                pass
    info_meth = getattr(binding, "_get_server_info", None)
    if callable(info_meth):
        try:
            info = info_meth(getattr(binding, "model_name", None) or "")
            if isinstance(info, dict):
                pid = info.get("pid")
                if isinstance(pid, int) and pid > 0:
                    return pid
        except Exception:
            pass
    return None


def _build_model_hud(client: Any, config: Any) -> str:
    """Renders the 'currently running models & where they live' HUD block.

    Covers the three voice-relevant modalities (LLM, TTS, STT). For the LLM
    it also flags a profile↔mounted-model mismatch (a stale server process can
    mount a different model than the active profile declares).
    """
    llm = getattr(client, "llm", None)
    tts = getattr(client, "tts", None)
    stt = getattr(client, "stt", None)

    lines: list[str] = []

    # LLM — includes the active profile alias + mismatch warning.
    llm_line = _describe_modality_source(llm, config)
    profile_alias = getattr(config, "active_profile_alias", None)
    if profile_alias:
        llm_line += f"  [dim](profile: {profile_alias})[/dim]"
    mounted = getattr(llm, "model_name", None) or ""
    expected = getattr(config, "active_model_name", None) or ""
    if mounted and expected and mounted != expected:
        llm_line += f"  [bold red](⚠ mounted ≠ profile '{expected}')[/bold red]"
    llm_pid = _resolve_modality_pid(llm)
    if llm_pid:
        llm_line += f"  [dim](PID {llm_pid})[/dim]"
    lines.append(f"[bold cyan]🧠 LLM:[/bold cyan] {llm_line}")

    tts_line = _describe_modality_source(tts)
    tts_pid = _resolve_modality_pid(tts)
    if tts_pid:
        tts_line += f"  [dim](PID {tts_pid})[/dim]"
    lines.append(f"[bold cyan]🔊 TTS:[/bold cyan] {tts_line}")

    stt_line = _describe_modality_source(stt)
    stt_pid = _resolve_modality_pid(stt)
    if stt_pid:
        stt_line += f"  [dim](PID {stt_pid})[/dim]"
    lines.append(f"[bold cyan]👂 STT:[/bold cyan] {stt_line}")
    return "\n".join(lines)


def _spoken_file_name(meta: dict | None) -> str:
    """Extracts a friendly file name to speak from an event's metadata.

    Prefers the artifact/file title, then common path-ish keys; falls back to
    a generic word so the cue is still grammatical.
    """
    if not isinstance(meta, dict):
        return "the file"
    for key in ("title", "file_name", "filename", "file", "path", "name"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return Path(val.strip()).name or val.strip()
    return "the file"


def _humanize_tool_name(tool_name: str) -> str:
    """Turns ``tool_execute_shell_command`` → ``execute shell command``."""
    if not tool_name:
        return "a tool"
    name = tool_name
    if name.startswith("tool_"):
        name = name[len("tool_"):]
    return name.replace("_", " ").strip() or "a tool"


_LT = chr(60)
_GT = chr(62)
_THINK_OPEN_TAGS = (_LT + "think" + _GT, _LT + "thinking" + _GT)
_THINK_CLOSE_TAGS = (_LT + "/think" + _GT, _LT + "/thinking" + _GT)
_THINK_TAG_MAX = max(len(t) for t in _THINK_OPEN_TAGS + _THINK_CLOSE_TAGS)


def _strip_think(text: str, state: dict) -> str:
    """Removes reasoning blocks from a chunk stream.

    ``state`` holds ``{"in_think": bool, "partial": str}`` so a tag (or a
    block) split across chunks is handled. A trailing fragment that could be
    the start of a think tag is held back in ``state["partial"]`` and
    re-examined on the next call. Returns only speakable text.
    """
    if not text:
        return ""
    buf = state.get("partial", "") + text
    state["partial"] = ""
    out: list[str] = []
    while buf:
        if state.get("in_think"):
            low = buf.lower()
            best = -1
            hit_len = 0
            for tag in _THINK_CLOSE_TAGS:
                idx = low.find(tag)
                if idx != -1 and (best == -1 or idx < best):
                    best, hit_len = idx, len(tag)
            if best == -1:
                tail = buf[-(_THINK_TAG_MAX - 1):] if len(buf) >= _THINK_TAG_MAX else buf
                low_tail = tail.lower()
                if low_tail.startswith(_LT) and any(
                    t.startswith(low_tail) for t in _THINK_CLOSE_TAGS
                ):
                    state["partial"] = tail
                return "".join(out)
            buf = buf[best + hit_len:]
            state["in_think"] = False
            continue
        low = buf.lower()
        best = -1
        hit_len = 0
        for tag in _THINK_OPEN_TAGS:
            idx = low.find(tag)
            if idx != -1 and (best == -1 or idx < best):
                best, hit_len = idx, len(tag)
        if best == -1:
            tail = buf[-(_THINK_TAG_MAX - 1):] if len(buf) >= _THINK_TAG_MAX else buf
            low_tail = tail.lower()
            if low_tail.startswith(_LT) and any(
                t.startswith(low_tail) for t in _THINK_OPEN_TAGS
            ):
                out.append(buf[:-len(tail)])
                state["partial"] = tail
            else:
                out.append(buf)
            return "".join(out)
        out.append(buf[:best])
        buf = buf[best + hit_len:]
        state["in_think"] = True
    return "".join(out)


def _warm_voice_processes(client, tts, stt) -> None:
    """Starts the modality processes IN ORDER: LLM → TTS → STT.

    The LLM gets the GPU first (so it isn't starved by the audio models); if
    the GPU is full, ``AudioCppSharedServer.ensure`` retries the audio daemon
    on CPU. Both audio daemons are *shared* (stable port per role+model), so a
    second lollms-code instance attaches to the running daemon instead of
    reloading or killing it.
    """
    try:
        if hasattr(client, "ensure_llm"):
            client.ensure_llm()
    except Exception as exc:
        ASCIIColors.warning(f"  ⚠  LLM warm-up failed: {exc}")

    for label, binding in (("TTS", tts), ("STT", stt)):
        ensure = getattr(binding, "ensure_server_is_running", None)
        if ensure is None:
            continue
        try:
            with _waiting(f"Starting the {label} process…"):
                mode = ensure()
            ASCIIColors.success(f"  ✓ {label} process: {mode} (shared daemon)")
        except Exception as exc:
            ASCIIColors.warning(f"  ⚠  {label} daemon warm-up failed: {exc}")


def _make_voice_bridge_renderer(
    renderer,
    speaker: _StreamingSpeaker,
    *,
    render_gate: Optional[threading.Event] = None,
    first_token_ready: Optional[threading.Event] = None,
):
    """Wraps ``renderer`` so prose streams to TTS and tools are narrated briefly.

    Returns a callable with the same ``(chunk, msg_type, meta)`` signature as
    :class:`StreamRenderer`. All normal terminal rendering is preserved (the
    underlying renderer still runs); this wrapper only *adds* the spoken cues.

    ``render_gate`` / ``first_token_ready`` solve the "one word per line" bug in
    voice mode: a Rich ``Live`` status spinner is still on screen while the very
    first tokens arrive, and Rich's Live repaint interleaves a line break per
    printed chunk. The bridge therefore signals ``first_token_ready`` the moment
    a streamed chunk arrives (BEFORE printing) and then blocks on ``render_gate``
    until the main thread has torn down the spinner. Only then does it delegate
    to ``renderer`` — so no text is ever printed under an active Live display.
    """

    from lollms_client.lollms_types import MSG_TYPE

    def _matches(msg_type, target) -> bool:
        if msg_type == target:
            return True
        if hasattr(msg_type, "value") and hasattr(target, "value"):
            return msg_type.value == target.value
        if isinstance(msg_type, int) and hasattr(target, "value"):
            return msg_type == target.value
        if isinstance(msg_type, str) and hasattr(target, "name"):
            return msg_type == target.name
        return False

    # ── Inline code-fence tracker ──
    # Prose streams through MSG_TYPE_CHUNK, and the model may inline a
    # ```lang … ``` code block inside that prose. Code must NEVER be spoken,
    # so we track fence state across chunks and drop everything between the
    # opening and closing fence. ``_partial`` holds a trailing `` ` `` (or
    # `` `` ``) so a fence split across two chunks is still recognised.
    fence_state = {"in_code": False, "partial": ""}
    think_state = {"in_think": False, "partial": ""}

    _TOOL_TAG_RE = re.compile(r"</?tool_[a-z0-9_]+[^>]*>", re.IGNORECASE)

    def _prose_only(text: str) -> str:
        """Returns the speakable portion of ``text``, dropping fenced code."""
        if not text:
            return ""
        # Reasoning blocks must NEVER be spoken — strip them FIRST so a code
        # fence inside a thought cannot corrupt the fence tracker below.
        text = _strip_think(text, think_state)
        if not text:
            return ""
        # Stray/malformed tool-call tags sometimes leak into the prose stream
        # (e.g. a closing "</tool_x>" after an argument-less call). Never speak
        # them, and don't let them reach the synthesizer as text.
        text = _TOOL_TAG_RE.sub("", text)
        if not text:
            return ""
        buf = fence_state["partial"] + text
        fence_state["partial"] = ""
        out_parts: list[str] = []
        i = 0
        n = len(buf)
        while i < n:
            if fence_state["in_code"]:
                idx = buf.find("```", i)
                if idx == -1:
                    tail = buf[i:]
                    if tail.endswith("``"):
                        fence_state["partial"] = tail[-2:]
                    elif tail.endswith("`"):
                        fence_state["partial"] = tail[-1:]
                    return "".join(out_parts)
                fence_state["in_code"] = False
                i = idx + 3
                # Skip the language line that follows an opening fence.
                nl = buf.find("\n", i)
                if nl != -1:
                    i = nl + 1
                continue
            idx = buf.find("```", i)
            if idx == -1:
                tail = buf[i:]
                if tail.endswith("``"):
                    out_parts.append(tail[:-2])
                    fence_state["partial"] = tail[-2:]
                elif tail.endswith("`"):
                    out_parts.append(tail[:-1])
                    fence_state["partial"] = tail[-1:]
                else:
                    out_parts.append(tail)
                return "".join(out_parts)
            out_parts.append(buf[i:idx])
            fence_state["in_code"] = True
            i = idx + 3
        return "".join(out_parts)

    _gate_waited = {"done": False}

    def _wait_for_render_gate() -> None:
        """One-shot: holds the very first print until the spinner is gone."""
        if _gate_waited["done"]:
            return
        _gate_waited["done"] = True
        if first_token_ready is not None:
            try:
                first_token_ready.set()
            except Exception:
                pass
        if render_gate is not None:
            try:
                render_gate.wait(timeout=5.0)
            except Exception:
                pass

    def _bridge(chunk: str, msg_type: Any = None, meta: dict | None = None) -> bool:
        if msg_type is None:
            msg_type = MSG_TYPE.MSG_TYPE_CHUNK

        # Release the terminal before anything is drawn (once per turn).
        _wait_for_render_gate()

        # Thought/reasoning events are internal monologue: never spoken.
        _thought_types = tuple(
            getattr(MSG_TYPE, n)
            for n in ("MSG_TYPE_THOUGHT_CHUNK", "MSG_TYPE_THOUGHT_CONTENT", "MSG_TYPE_REASONING")
            if hasattr(MSG_TYPE, n)
        )
        if any(_matches(msg_type, t) for t in _thought_types):
            if renderer is not None:
                try:
                    return renderer(chunk, msg_type, meta)
                except Exception:
                    return True
            return True

        # ── Spoken cues for structured events — SPARSE, filename-based ──
        if _matches(msg_type, MSG_TYPE.MSG_TYPE_TOOL_START):
            if not (meta and meta.get("tool_name") == "pending"):
                tool = _humanize_tool_name((meta or {}).get("tool_name", ""))
                speaker.feed(_TOOL_START_CUE.format(tool=tool) + " ")
        elif _matches(msg_type, MSG_TYPE.MSG_TYPE_TOOL_END):
            # Only failures are spoken — routine success chatter is suppressed.
            success = bool((meta or {}).get("success", False))
            if not success:
                tool = _humanize_tool_name((meta or {}).get("tool_name", ""))
                speaker.feed(_TOOL_FAILURE_CUE.format(tool=tool) + " ")
        elif _matches(msg_type, MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START):
            # Suppress the start cue; the end cue carries the file name.
            pass
        elif _matches(msg_type, MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END):
            name = _spoken_file_name(meta)
            success = bool((meta or {}).get("success", False))
            is_patch = bool((meta or {}).get("is_patch", False))
            if success:
                cue = _ARTEFACT_UPDATED_CUE if is_patch else _ARTEFACT_CREATED_CUE
            else:
                cue = _ARTEFACT_FAILED_CUE
            speaker.feed(cue.format(name=name) + " ")
        elif _matches(msg_type, MSG_TYPE.MSG_TYPE_WORKER_SPAWN_START):
            speaker.feed(_SUBAGENT_START_CUE + " ")
        elif _matches(msg_type, MSG_TYPE.MSG_TYPE_WORKER_SPAWN_END):
            # Suppressed (sparse).
            pass

        # ── Streamed prose → TTS incrementally (code fences dropped) ──
        elif _matches(msg_type, MSG_TYPE.MSG_TYPE_CHUNK):
            if meta and (
                meta.get("tool_progress")
                or meta.get("was_processed")
                or meta.get("live_tool_chunk")
                or meta.get("live_artifact_chunk")
            ):
                pass
            elif chunk and not (("<done" in chunk or "<end" in chunk) and (">" in chunk or "/>" in chunk)):
                speakable = _prose_only(chunk)
                if speakable:
                    speaker.feed(speakable)

        # ── Delegate actual terminal rendering to the real renderer ──
        if renderer is not None:
            try:
                return renderer(chunk, msg_type, meta)
            except Exception:
                return True
        return True

    return _bridge


# ────────────────────────────────────────────────────────────────────────────
# Voice-driven confirmation / user-interaction handlers
# ────────────────────────────────────────────────────────────────────────────

def _listen_for_answer(
    *,
    stt: Any,
    tts: Any,
    play: bool,
    shared_queue: "Optional[queue.Queue[bytes]]",
    out_dir: Path,
    mic_gate: Optional[threading.Event] = None,
) -> str:
    """Speaks nothing itself — just records one utterance and transcribes it.

    ``mic_gate`` (optional): if audio input is currently blocked (generation
    in progress must not swallow the user's answer), unblock it just for this
    recording and re-block afterwards.
    """
    was_blocked = mic_gate is not None and mic_gate.is_set()
    if was_blocked:
        # Prompt playback just finished — wait out the echo tail and drop any
        # frames captured while we spoke, so the answer isn't polluted by TTS.
        _resume_listening(mic_gate, shared_queue)
    try:
        pcm = record_utterance(shared_queue=shared_queue)
    finally:
        if was_blocked:
            _mute_mic(mic_gate, shared_queue)
    if not pcm:
        return ""
    tmp_wav = out_dir / "_voice_answer.wav"
    _write_wav(tmp_wav, pcm)
    try:
        return _extract_text(stt.transcribe_audio(str(tmp_wav))).lower()
    except Exception as exc:  # noqa: BLE001
        ASCIIColors.warning(f"  ⚠  transcription failed while awaiting an answer: {exc}")
        return ""
    finally:
        try:
            tmp_wav.unlink(missing_ok=True)
        except OSError:
            pass


_YES_WORDS = {"y", "yes", "yeah", "yep", "sure", "ok", "okay", "go", "allow",
              "approve", "proceed", "do it", "confirm", "authorize", "authorise",
              "please do", "affirmative"}
_NO_WORDS = {"n", "no", "nope", "nah", "reject", "deny", "stop", "cancel",
             "don't", "dont", "abort", "refuse", "negative"}
_ALWAYS_WORDS = {"always", "all", "auto", "approve always", "yes always",
                 "allow always", "always allow", "session"}


def _matches_word_set(text: str, words: set[str]) -> bool:
    low = (text or "").strip().lower().rstrip(".!?…")
    if not low:
        return False
    if low in words:
        return True
    # Also accept a leading word match ("yes, go ahead").
    first = low.split()[0] if low.split() else ""
    return first in words


def make_voice_confirm_handler(
    config,
    *,
    stt,
    tts,
    play: bool = True,
    shared_queue: "Optional[queue.Queue[bytes]]" = None,
    out_dir: Optional[Path] = None,
    mic_gate: Optional[threading.Event] = None,
):
    """Builds a confirmation callback whose prompt + answer are spoken.

    Mirrors :func:`cli.make_cli_confirm_handler`'s ``(verdict, reason)``
    contract (``"allow"`` / ``"reject"`` / ``"always"``) but asks the user by
    voice instead of ``input()``. Falls back to rejection if the answer can't
    be understood (safe default in safe mode).
    """
    _out = out_dir or Path(config.workspace_path) / "output"

    def _speak_prompt(text: str) -> None:
        if not text:
            return
        # Never let the mic hear the prompt: mute while it plays.
        _mute_mic(mic_gate, shared_queue)
        try:
            audio = _extract_audio(tts.generate_audio(strip_markdown_for_speech(text)))
        except Exception:
            audio = b""
        if audio and play:
            play_wav_bytes(audio)

    def _handler(*args, **kwargs) -> tuple[str, str]:
        if getattr(config, "auto_approve_python", False):
            return "allow", ""

        script_label = "script.py"
        source = ""
        if len(args) == 1 and isinstance(args[0], dict):
            req = args[0]
            source = req.get("source") or req.get("content") or ""
            script_label = req.get("script_label") or req.get("label") or "script.py"
        elif len(args) >= 2:
            source = str(args[0])
            script_label = str(args[1])
        elif kwargs:
            source = kwargs.get("source") or kwargs.get("content") or ""
            script_label = kwargs.get("script_label") or kwargs.get("label") or "script.py"

        line_count = len(source.splitlines()) if source else 0
        prompt = (
            f"The agent wants to run {script_label}"
            f"{f' with {line_count} lines of code' if line_count else ''}. "
            "Should I allow it? Say yes to allow, no to reject, or always to "
            "approve for the rest of the session."
        )
        ASCIIColors.panel(
            f"[bold cyan]Script / Target:[/bold cyan] [yellow]{script_label}[/yellow]\n"
            f"[cyan]Autonomy:[/cyan] [green]SAFE[/green] (protected sandbox)\n\n"
            f"[bold yellow]⚠️  Voice confirmation requested — listen to the prompt.[/bold yellow]",
            title="[bold yellow]🛡️ Execution Authorization (Safe Mode · Voice)[/bold yellow]",
            border_style="yellow",
        )
        _speak_prompt(prompt)

        answer = _listen_for_answer(
            stt=stt, tts=tts, play=play,
            shared_queue=shared_queue, out_dir=_out, mic_gate=mic_gate,
        )
        if _matches_word_set(answer, _ALWAYS_WORDS):
            config.auto_approve_python = True
            return "always", ""
        if _matches_word_set(answer, _NO_WORDS):
            return "reject", "Voice: user declined execution."
        if _matches_word_set(answer, _YES_WORDS):
            return "allow", ""
        return "reject", f"Voice: could not understand answer {answer!r} — assuming refusal in safe mode."

    return _handler


def make_voice_user_interaction_handler(
    *,
    stt,
    tts,
    play: bool = True,
    shared_queue: "Optional[queue.Queue[bytes]]" = None,
    out_dir: Optional[Path] = None,
    mic_gate: Optional[threading.Event] = None,
):
    """Builds a ``user_interaction_handler`` that asks / listens by voice.

    Mirrors :func:`cli.cli_user_interaction_handler`'s ``(request) -> Optional[str]``
    contract: the request's title + prompt (+ options) are spoken, the reply is
    captured by the microphone and transcribed. Secret inputs are refused by
    voice (never read a password aloud).
    """
    _out = out_dir or Path("output")

    def _speak_prompt(text: str) -> None:
        # Never let the mic hear the prompt: mute while it plays.
        _mute_mic(mic_gate, shared_queue)
        try:
            audio = _extract_audio(tts.generate_audio(strip_markdown_for_speech(text)))
        except Exception:
            audio = b""
        if audio and play:
            play_wav_bytes(audio)

    def _handler(request: Optional[dict]) -> Optional[str]:
        if not isinstance(request, dict):
            return None
        kind = request.get("type", "text")
        title = request.get("title", "Input required")
        prompt = request.get("prompt", "")
        options = [str(o) for o in request.get("options", [])]
        default = request.get("default")

        if kind == "secret":
            # Never read a secret aloud and don't take it by voice.
            ASCIIColors.warning("  ⚠  A secret was requested; voice mode cannot supply it.")
            return None

        spoken = f"{title}. {prompt}" if prompt else title
        if options:
            spoken += ". Options are: " + ", ".join(
                f"option {i}: {opt}" for i, opt in enumerate(options, start=1)
            )
        ASCIIColors.panel(
            f"[cyan]Type:[/cyan] {kind}\n[cyan]Prompt:[/cyan] {prompt or '(no prompt)'}"
            + (f"\n[cyan]Options:[/cyan] {', '.join(options)}" if options else ""),
            title=f"[bold cyan]🙋 {title}[/bold cyan]",
            border_style="cyan",
        )
        _speak_prompt(spoken)

        answer = _listen_for_answer(
            stt=stt, tts=tts, play=play,
            shared_queue=shared_queue, out_dir=_out, mic_gate=mic_gate,
        ).strip()
        if not answer:
            return default

        if kind == "select" and options:
            # Accept "option 2" / "2" / "two" / the option text itself.
            digits = re.search(r"\d+", answer)
            if digits:
                idx = int(digits.group())
                if 1 <= idx <= len(options):
                    return options[idx - 1]
            for opt in options:
                if opt.lower() in answer or answer in opt.lower():
                    return opt
            return default

        return answer or default

    return _handler


# ────────────────────────────────────────────────────────────────────────────
# The voice REPL
# ────────────────────────────────────────────────────────────────────────────

_VOICE_STOP_WORDS = {"stop", "exit", "quit", "goodbye", "bye"}

# ── Hold mode: pause command intake until resumed ───────────────────────────
# Saying (or typing) any hold word suspends the voice loop: the mic is muted
# and no request is sent to the agent until the user either says/types the
# wake word (when one is configured) or types/says "continue".
_VOICE_HOLD_WORDS = {
    "hold", "hold on", "hold it", "wait", "wait a moment", "wait a second",
    "pause", "pause listening", "stop listening", "freeze",
}
_VOICE_RESUME_WORDS = {"continue", "/continue", "resume", "unhold", "go on"}
# Wake/summon word: config attribute or environment variable; when neither is
# set we fall back to "hey lollms" so a held session can always be woken by
# voice. STT frequently mangles the invented name "lollms" ("lols", "lolms",
# "lolmis"…), so matching is fuzzy (see _matches_wake_word).
_WAKE_WORD_ENV = "LOLLMS_VOICE_WAKE_WORD"
_DEFAULT_WAKE_WORD = "hey lollms"
# Common STT renderings of "lollms" → canonical form before comparison.
_WAKE_WORD_STT_VARIANTS = (
    ("lols", "lollms"), ("lolms", "lollms"), ("lolmis", "lollms"),
    ("lolmes", "lollms"), ("lolmes", "lollms"), ("lollams", "lollms"),
    ("lollums", "lollms"), ("lolums", "lollms"), ("lolis", "lollms"),
    ("lol", "lollms"), ("loulms", "lollms"), ("lollm", "lollms"),
    ("lomls", "lollms"), ("llms", "lollms"),
)


def _is_stop(text: str) -> bool:
    low = (text or "").strip().lower().rstrip(".!?…")
    return low in _VOICE_STOP_WORDS


def _normalize_voice_command(text: str) -> str:
    """Lower-cases and strips trailing punctuation for command matching."""
    return (text or "").strip().lower().rstrip(".!?…,")


def _is_hold(text: str) -> bool:
    return _normalize_voice_command(text) in _VOICE_HOLD_WORDS


def _resolve_wake_word(config: Any = None) -> str:
    """Returns the wake/summon word (lower-cased); defaults to 'hey lollms'."""
    raw = None
    if config is not None:
        raw = getattr(config, "voice_wake_word", None)
    if not raw:
        raw = os.environ.get(_WAKE_WORD_ENV)
    word = _normalize_voice_command(raw or "")
    return word or _DEFAULT_WAKE_WORD


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two short strings (iterative, cheap)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(
                prev[j] + 1,          # deletion
                cur[j - 1] + 1,       # insertion
                prev[j - 1] + (ca != cb),  # substitution
            ))
        prev = cur
    return prev[-1]


def _canonical_wake_token(token: str) -> str:
    """Rewrites known STT confusions of 'lollms' to its canonical spelling."""
    for variant, canon in _WAKE_WORD_STT_VARIANTS:
        if token == variant:
            return canon
    return token


def _word_close(a: str, b: str, *, max_ratio: float = 0.34) -> bool:
    """True when two words are equal or close enough to be the same word.

    The tolerance is proportional to the word length, so 'lollms' accepts
    'lols', 'lolms', 'lolmis', etc., while short words ('hey') must match
    almost exactly.
    """
    if not a or not b:
        return False
    if a == b:
        return True
    a = _canonical_wake_token(a)
    b = _canonical_wake_token(b)
    if a == b:
        return True
    limit = max(1, int(round(max(len(a), len(b)) * max_ratio)))
    return _edit_distance(a, b) <= limit


def _matches_wake_word(text: str, wake_word: Optional[str]) -> bool:
    """True when ``text`` contains the wake word (fuzzy, STT-tolerant).

    Every token of the wake phrase must appear, in order (extra words are
    allowed before/after), so 'hey lollms, are you there?' wakes the agent.
    """
    wake = _normalize_voice_command(wake_word or "")
    if not wake:
        return False
    wake_tokens = wake.split()
    said = _normalize_voice_command(text or "")
    if not said:
        return False
    said_tokens = said.split()
    if not wake_tokens:
        return False
    # Walk the said tokens, greedily matching the wake tokens in order.
    wi = 0
    for tok in said_tokens:
        if _word_close(tok, wake_tokens[wi]):
            wi += 1
            if wi == len(wake_tokens):
                return True
    return False


def _is_resume_word(text: str, wake_word: Optional[str]) -> bool:
    """True when ``text`` resumes a held voice session."""
    norm = _normalize_voice_command(text)
    if not norm:
        return False
    if norm in _VOICE_RESUME_WORDS:
        return True
    return _matches_wake_word(norm, wake_word)


_typed_line_buffer: list[str] = []


def _poll_typed_line() -> Optional[str]:
    """Non-blocking read of a typed line from the console (Windows/POSIX).

    Characters are accumulated across calls; a line is only returned when the
    user presses Enter (so "continue" can be typed letter by letter while
    polling). Returns ``None`` when no complete line is available yet, and
    ``""`` (empty string) when the user pressed Enter with nothing typed —
    a barge-in signal (stop the ongoing audio / start listening now).
    Never blocks, never raises (Ctrl+C propagates as KeyboardInterrupt).
    """
    try:
        if os.name == "nt":
            import msvcrt  # type: ignore

            while msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\r", "\n"):
                    line = "".join(_typed_line_buffer)
                    _typed_line_buffer.clear()
                    # Empty Enter is a SIGNAL (barge-in: stop TTS / listen now),
                    # not "no input". Return "" so callers can distinguish it
                    # from None (nothing happened yet).
                    return line.rstrip("\r\n")
                if ch == "\x08":
                    if _typed_line_buffer:
                        _typed_line_buffer.pop()
                    continue
                if ch == "\x03":  # Ctrl+C
                    _typed_line_buffer.clear()
                    raise KeyboardInterrupt
                _typed_line_buffer.append(ch)
            return None
        # POSIX: use select on stdin (only useful with a tty).
        import select
        import sys as _sys

        if _sys.stdin is None or not _sys.stdin.isatty():
            return None
        ready, _, _ = select.select([_sys.stdin], [], [], 0)
        if ready:
            line = _sys.stdin.readline()
            return line.rstrip("\r\n") if line else None
    except KeyboardInterrupt:
        raise
    except Exception:
        pass
    return None


def _enter_hold(
    *,
    config: Any,
    tts: Any,
    stt: Any,
    play: bool,
    mic_queue: "Optional[queue.Queue[bytes]]",
    mic_gate: Optional[threading.Event],
    out_dir: Path,
    wake_word: Optional[str],
) -> None:
    """Holds the voice session: no command is taken until resumed.

    Resumes when the user types (or, with a wake word configured, says) the
    wake word, or simply types/says "continue". The mic stays muted unless a
    wake word is set (in which case it listens only for that word).
    """
    hint = (
        f"Say '{wake_word}' or type 'continue' to resume."
        if wake_word
        else "Type 'continue' and press Enter to resume."
    )
    cue_text = f"On hold. {hint}"
    ASCIIColors.warning(f"  ⏸  Voice mode on hold — {hint}")
    if play:
        _mute_mic(mic_gate, mic_queue)
        try:
            cue_audio = _get_or_synth_prompt_audio(tts, cue_text, "hold_cue")
            if cue_audio:
                play_wav_bytes(cue_audio)
        except Exception:
            pass
        if wake_word:
            _resume_listening(mic_gate, mic_queue)
        else:
            _mute_mic(mic_gate, mic_queue)

    while True:
        try:
            typed = _poll_typed_line()
            if typed is not None and _is_resume_word(typed, wake_word):
                ASCIIColors.info("  ▶  Resuming voice mode.")
                _resume_listening(mic_gate, mic_queue)
                return
            if typed:  # print it so the user sees what was typed
                ASCIIColors.info(f"  (on hold — ignored: {typed})")
            if wake_word:
                # Listen briefly for the wake word only.
                pcm = record_utterance(
                    shared_queue=mic_queue,
                    max_seconds=5.0,
                    silence_seconds=0.6,
                )
                if pcm:
                    tmp = out_dir / "_voice_hold.wav"
                    _write_wav(tmp, pcm)
                    try:
                        said = _extract_text(stt.transcribe_audio(str(tmp)))
                    except Exception:
                        said = ""
                    finally:
                        try:
                            tmp.unlink(missing_ok=True)
                        except OSError:
                            pass
                    if said and _is_resume_word(said, wake_word):
                        ASCIIColors.info("  ▶  Resuming voice mode.")
                        _resume_listening(mic_gate, mic_queue)
                        return
            else:
                time.sleep(0.15)
        except KeyboardInterrupt:
            raise
        except Exception:
            time.sleep(0.25)


# ── Voice prompt cache (first-run welcome + reusable listening cue) ──────────
# Synthesizing prompts on every session is slow and awkward. We cache:
#   * a `welcomed.flag` marker → the long welcome plays ONCE, ever;
#   * `listening_<voice>.wav` → the short "Listening." cue is synthesized once
#     and replayed from disk whenever we open the mic.
# Both live under <lollms data folder>/voice/ (same convention as the summon
# word template).

_LISTENING_CUE_TEXT = "Listening."


def _voice_cache_dir() -> Path:
    """Returns (creating it if needed) the folder holding cached voice audio."""
    try:
        from lollms_client.lollms_paths import get_data_folder
        base = Path(get_data_folder())
    except Exception:
        base = Path.home() / ".lollms"
    path = base / "voice"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_selected_voice(config: Any, tts: Any) -> Optional[str]:
    """Resolves the TTS voice the active profile selected.

    Resolution order (first non-empty wins):
      1. The active/default TTS model profile's per-profile voice key —
         ``voice_id`` (audio.cpp) or ``voice``/``voice_name`` (other bindings) —
         read from ``config.tts_model_profiles`` (top level then ``binding_config``).
      2. The TTS binding instance attribute (``voice_id`` / ``voice`` / ``voice_name``).
    Returns ``None`` when nothing is selected — synthesis then uses the binding's
    own default voice (unchanged behavior).
    """
    def _first_voice(mapping: Any) -> Optional[str]:
        if not isinstance(mapping, dict):
            return None
        for key in ("voice_id", "voice", "voice_name"):
            v = mapping.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return None

    # 1) config-driven: active/default TTS model profile.
    #
    # The voice can live at the profile top level, inside ``binding_config``
    # (where the wizard stores model_input_parameters), or inside
    # ``model_input_parameters``. Prefer the ``is_default`` profile, but if it
    # carries no voice, scan the other profiles for one that does (a user may
    # have configured the voice on a non-default profile).
    try:
        model_profiles = getattr(config, "tts_model_profiles", None) or {}
        profiles = model_profiles if isinstance(model_profiles, dict) else {}

        def _voice_from_profile(prof: Any) -> Optional[str]:
            if not isinstance(prof, dict):
                return None
            return (
                _first_voice(prof)
                or _first_voice(prof.get("binding_config"))
                or _first_voice(prof.get("model_input_parameters"))
            )

        # Ordered candidates: is_default profile first, then the rest.
        ordered = [p for p in profiles.values() if isinstance(p, dict) and p.get("is_default")]
        ordered += [p for p in profiles.values() if isinstance(p, dict) and not p.get("is_default")]
        for prof in ordered:
            voice = _voice_from_profile(prof)
            if voice:
                return voice

        # Also consult the merged binding_config of the resolved active TTS
        # profile exposed by the config resolver (covers values forwarded into
        # the binding config that are not visible as a top-level profile key).
        try:
            from lollms_client.apps.lollms_code.cli import _resolve_modality_from_config

            resolved = _resolve_modality_from_config(config, "tts") or {}
            voice = resolved.get("voice_id")
            if isinstance(voice, str) and voice.strip():
                return voice.strip()
        except Exception:
            pass
    except Exception:
        pass

    # 2) binding instance fallback.
    for attr in ("voice_id", "voice", "voice_name"):
        try:
            v = getattr(tts, attr, None)
        except Exception:
            v = None
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


class _VoiceSelectingTTS:
    """A transparent proxy over a TTS binding that injects the selected voice.

    Every ``generate_audio(text)`` call is rewritten to
    ``generate_audio(text, voice=<selected>)`` when the selected voice is set
    **and** the underlying method accepts a ``voice`` parameter (or ``**kwargs``).
    All other attribute access delegates to the wrapped binding, so existing
    call sites (streaming speaker, prompt cache, confirm handlers, HUD, …) need
    no change and every binding keeps working whether or not it takes a voice.
    """

    def __init__(self, tts: Any, voice: Optional[str]) -> None:
        self._tts = tts
        self._voice = voice
        self._accepts_voice: Optional[bool] = None

    def _detect_voice_param(self) -> bool:
        if self._accepts_voice is not None:
            return self._accepts_voice
        import inspect
        try:
            sig = inspect.signature(self._tts.generate_audio)
            params = sig.parameters
            self._accepts_voice = (
                "voice" in params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            )
        except (AttributeError, TypeError, ValueError):
            self._accepts_voice = False
        return self._accepts_voice

    def generate_audio(self, *args, **kwargs):
        # Respect an explicit voice the caller already passed.
        if self._voice and "voice" not in kwargs:
            if self._detect_voice_param():
                # Only inject when the first positional arg is the text and no
                # trailing positional slot is already bound to `voice`.
                if len(args) <= 1:
                    kwargs["voice"] = self._voice
        return self._tts.generate_audio(*args, **kwargs)

    def __getattr__(self, name: str):
        # Only called for attributes not found on the proxy itself.
        return getattr(self._tts, name)


def _voice_cache_key(tts: Any) -> str:
    """A short, filename-safe hint of the TTS voice so cache follows the voice/model.

    ``voice_id`` is checked first so cached greeting/listening prompts follow
    the selected voice (a voice change invalidates the cache), then the model,
    then legacy voice attribute names.
    """
    name = ""
    for attr in ("voice_id", "model", "model_name", "_model_name", "voice", "voice_name"):
        try:
            v = getattr(tts, attr, None)
        except Exception:
            v = None
        if isinstance(v, str) and v.strip():
            name = v.strip()
            break
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:48].strip("_")
    return safe or "default"


def _get_or_synth_prompt_audio(tts: Any, text: str, cache_stem: str) -> bytes:
    """Returns WAV bytes for ``text``, synthesizing + caching on first use."""
    cache_path = _voice_cache_dir() / f"{cache_stem}_{_voice_cache_key(tts)}.wav"
    try:
        if cache_path.is_file():
            data = cache_path.read_bytes()
            if data:
                return data
    except OSError:
        pass
    audio = _extract_audio(tts.generate_audio(strip_markdown_for_speech(text)))
    if audio:
        try:
            cache_path.write_bytes(audio)
        except OSError:
            pass
    return audio


def _welcome_already_played() -> bool:
    """True when the long welcome has been played in a previous session."""
    try:
        return (_voice_cache_dir() / "welcomed.flag").is_file()
    except Exception:
        return False


def _mark_welcome_played() -> None:
    """Writes the marker so the welcome is not repeated next time."""
    try:
        (_voice_cache_dir() / "welcomed.flag").write_text("1", encoding="utf-8")
    except Exception:
        pass


def _welcome_message() -> str:
    """The spoken + printed welcome shown when voice mode starts."""
    return (
        "Welcome to lollms-code voice mode. "
        "I'm your coding agent, and you can talk to me naturally. "
        "When you hear the listening prompt, just speak your request — "
        "then pause, and I'll take it from there: I can read and write files, "
        "run commands, search the web and build things in your workspace. "
        "I'll answer out loud as I go, and you'll see the full transcript and any tool "
        "activity on screen. "
        "If I need your permission to run something, I'll ask you out loud — "
        "just say yes, no, or always. "
        "Say stop, or press Control C, whenever you want to leave voice mode. "
        "Alright — the microphone is yours. What would you like to build?"
    )


def run_voice_interactive(
    personality,
    client,
    config,
    *,
    audio_file: Optional[str] = None,
    play: bool = True,
) -> int:
    """Runs the voice-mode REPL: record → STT → ``personality.chat()`` → TTS.

    ``audio_file`` (when given) is transcribed once instead of the microphone —
    handy for scripting / smoke tests. ``play=False`` skips speaker output while
    still synthesizing (writes each reply chunk to ``<workspace>/output/voice_*.wav``).

    Unlike text mode, the reply is synthesized *incrementally* (streaming TTS),
    Markdown is stripped before synthesis, tools are narrated concisely, and
    permission prompts are asked by voice.
    """
    from lollms_client.apps.lollms_code.cli import (
        EventMode,
        StreamRenderer,
        _index_workspace_with_progress,
    )

    stt = getattr(client, "stt", None)
    tts = getattr(client, "tts", None)
    if stt is None or tts is None:
        ASCIIColors.red(
            "❌ Voice mode needs BOTH an STT and a TTS binding configured.\n"
            "   Run  lollms-config  to add an STT binding and a TTS binding, then retry."
        )
        return 1

    # Apply the voice selected in the active TTS profile to every synthesis
    # call (streaming speaker, prompt cache, confirm handlers, welcome). The
    # proxy injects `voice=` only when the binding's generate_audio accepts it,
    # so bindings without voice selection are unaffected.
    _selected_voice = _resolve_selected_voice(config, tts)
    if _selected_voice:
        tts = _VoiceSelectingTTS(tts, _selected_voice)
        try:
            ASCIIColors.info(f"🔊 Using selected voice: {_selected_voice}")
        except Exception:
            pass

    _warm_voice_processes(client, tts, stt)
    _index_workspace_with_progress(personality, client)
    renderer = StreamRenderer(config)
    out_dir = Path(config.workspace_path) / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    _wake_hint = _resolve_wake_word(config)
    _hold_line = (
        f"4) Say 'hold' to pause (resume with '{_wake_hint}' or 'continue'); "
        if _wake_hint
        else "4) Say 'hold' to pause (type 'continue' to resume); "
    )
    ASCIIColors.panel(
        "Voice mode is active — talk to your coding agent.\n"
        "1) Wait for the 🎤 Listening prompt, then speak your request.\n"
        "2) Pause when you finish — I'll transcribe, work, and answer out loud.\n"
        "3) Say 'stop' (or press Ctrl+C) to leave voice mode.\n"
        + _hold_line
        + "I answer out loud as I generate, not after the whole reply.",
        title="[bold green]🎧 lollms-code — Voice Mode (streaming STT → chat → TTS)[/bold green]",
        border_style="green",
    )
    # HUD: which models are loaded and where they run (LLM / TTS / STT).
    ASCIIColors.panel(
        _build_model_hud(client, config),
        title="[bold cyan]🧠 Active Models — loaded & where[/bold cyan]",
        border_style="cyan",
    )

    # Voice-only output instruction: answers are SPOKEN by TTS, so digits/digits
    # like "11:26" sound robotic. Tell the model once (appended to its system
    # prompt for the session) to spell numbers/punctuation as natural words.
    _voice_instruction = (
        "\n\n=== VOICE MODE OUTPUT RULES (SPOKEN AUDIO) ===\n"
        "Your reply is synthesized to SPEECH and read aloud to the user, not "
        "displayed as text. Write for the ear, not the eye:\n"
        "- Spell numbers and times out as words. Never write digits or '11:26'.\n"
        "  Say 'it is twenty-six past eleven' or 'about half past three', "
        "not '11:26' or '3:30'. Years: 'twenty twenty six'. Big numbers: "
        "'three thousand two hundred', not '3,200'.\n"
        "- Spell symbols: '%' = 'percent', '$' = 'dollars', '&' = 'and', "
        "'+' = 'plus'. No digits or abbreviations.\n"
        "- Speak in complete, short sentences. No markdown, no bullet lists, "
        "no code blocks, no file paths read aloud verbatim (describe them: "
        "'the config file').\n"
        "- Prefer words over symbols everywhere. When a literal value must be "
        "named (an id, a code), say it part by part (e.g. 'a bee, see, dee').\n"
        "- Do NOT call any text-to-speech / speech / audio / transcribe tool. "
        "The system already speaks your written reply aloud automatically — "
        "just write the words to be spoken. Calling a speech tool is WRONG.\n"
        "=== END VOICE MODE OUTPUT RULES ==="
    )
    _prev_system_prompt = getattr(personality, "system_prompt", None)
    try:
        if isinstance(_prev_system_prompt, str):
            personality.system_prompt = _prev_system_prompt + _voice_instruction
        else:
            personality.system_prompt = (_prev_system_prompt or "") + _voice_instruction
    except Exception:
        _prev_system_prompt = None

    # ── Pre-open the microphone BEFORE the welcome audio plays.
    # Otherwise anything the user says while the greeting is speaking is lost,
    # and they have to talk a *second* time to be heard (the "two talks to
    # start" bug). The warm stream stays open for the whole session and every
    # turn's record_utterance() drains from this shared queue.
    #
    # ``mic_gate`` blocks audio input during generation (set = drop frames):
    # the stream keeps listening (stays open) but captured audio is discarded,
    # so the assistant's own TTS / room noise never queues up as a phantom
    # utterance while it is answering.
    mic_gate = threading.Event()
    _mic_stream = None
    _mic_queue = None
    if audio_file is None:
        try:
            import sounddevice as _sd  # type: ignore

            _mic_stream, _mic_queue = _open_mic_queue(_sd, block=_BLOCK_FRAMES, gate=mic_gate)
            if _mic_stream is not None:
                # Release the input device when the CLI exits (normal return,
                # Ctrl+C, or an uncaught error) so the mic isn't left busy.
                import atexit

                def _close_mic() -> None:
                    try:
                        _mic_stream.stop()
                    except Exception:
                        pass
                    try:
                        _mic_stream.close()
                    except Exception:
                        pass

                atexit.register(_close_mic)
        except Exception as exc:  # noqa: BLE001 - fall back to per-turn mic open
            ASCIIColors.warning(f"  ⚠  could not pre-open the microphone: {exc}")

    # ── Spoken welcome ONCE, then a short cached listening cue.
    # The long welcome is spoken only the first time the user ever enters
    # voice mode (so they learn what they can do). Later sessions skip it —
    # a one-line cue is enough. The mic is muted for the whole playback.
    # Tracks whether the startup already played a listening cue, so the first
    # loop iteration does NOT repeat it (that used to double the cue audio).
    _startup_cue_played = False
    if play and audio_file is None:
        _mute_mic(mic_gate, _mic_queue)
        try:
            if not _welcome_already_played():
                with _waiting("?? Preparing welcome message."):
                    welcome_audio = _extract_audio(tts.generate_audio(_welcome_message()))
                if welcome_audio:
                    play_wav_bytes(welcome_audio)
                    _mark_welcome_played()
            else:
                cue = _get_or_synth_prompt_audio(tts, _LISTENING_CUE_TEXT, "listening_prompt")
                if cue:
                    play_wav_bytes(cue)
                    _startup_cue_played = True
        except Exception as exc:  # noqa: BLE001 - speech must not be fatal
            ASCIIColors.warning(f"  ?  could not play the voice prompt: {exc}")
        finally:
            # Wait out the echo tail and hand the mic to the listening loop.
            _resume_listening(mic_gate, _mic_queue)
    else:
        # No welcome audio — still start from a clean, un-gated mic.
        _resume_listening(mic_gate, _mic_queue, settle_seconds=0.0)

    # ── Voice-driven permission handlers (synced onto the tools binding so
    # *every* gated tool fires voice confirmation, not a terminal input()).
    voice_confirm_handler = make_voice_confirm_handler(
        config,
        stt=stt,
        tts=tts,
        play=play,
        shared_queue=_mic_queue,
        out_dir=out_dir,
        mic_gate=mic_gate,
    )
    voice_user_interaction_handler = make_voice_user_interaction_handler(
        stt=stt,
        tts=tts,
        play=play,
        shared_queue=_mic_queue,
        out_dir=out_dir,
        mic_gate=mic_gate,
    )
    tools_binding = getattr(client, "tools", None)
    if tools_binding is not None:
        if hasattr(tools_binding, "set_confirm_handler"):
            try:
                tools_binding.set_confirm_handler(voice_confirm_handler)
            except Exception:
                pass
        if hasattr(tools_binding, "set_user_interaction_handler"):
            try:
                tools_binding.set_user_interaction_handler(voice_user_interaction_handler)
            except Exception:
                pass

    def _speak_once(text: str) -> None:
        """Synthesizes + plays a short one-shot phrase (best effort)."""
        if not text:
            return
        try:
            audio = _extract_audio(tts.generate_audio(strip_markdown_for_speech(text)))
        except Exception as exc:  # noqa: BLE001
            ASCIIColors.warning(f"  ⚠  TTS failed: {exc}")
            return
        if audio and play:
            play_wav_bytes(audio)

    def _one_turn(prompt: str) -> None:
        # ── 1) Run the *real* chat loop (tools, artefacts, discussion history…)
        ASCIIColors.rule("[bold green]🤖 Agent[/bold green]")
        # Model HUD repeated per turn (loaded models + where), one dim line each.
        try:
            for hud_line in _build_model_hud(client, config).splitlines():
                ASCIIColors.rich_print(f"[dim]{hud_line}[/dim]")
        except Exception:
            pass
        renderer._first_token_printed = False
        # Echo the user's transcription INTO the stream (after the Agent rule
        # and HUD) so every turn shows what was heard before the answer.
        try:
            from lollms_client.lollms_types import MSG_TYPE as _MSG_TYPE

            renderer(prompt, _MSG_TYPE.MSG_TYPE_INFO, {"voice_user_transcript": True})
        except Exception:
            ASCIIColors.info(f"🎤  You: {prompt}")
        # Block audio input while the assistant is generating & speaking: the
        # mic keeps listening but frames are dropped (no echo / phantom turns).
        _mute_mic(mic_gate, _mic_queue)

        # ── Streaming TTS speaker: created per turn so each reply gets its
        # own stamp and the worker thread is cleanly drained at turn end.
        stop_event = threading.Event()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        speaker = _StreamingSpeaker(
            tts,
            play=play,
            out_dir=out_dir,
            stamp=stamp,
            stop_event=stop_event,
        )
        # Gate the first terminal print behind the spinner teardown (see
        # _make_voice_bridge_renderer): printing a chunk while the Rich ``Live``
        # status is still active makes Rich repaint and forces one line break
        # per token — the "I / have / listed" one-word-per-line bug.
        render_gate = threading.Event()
        first_token_ready = threading.Event()
        bridge_renderer = _make_voice_bridge_renderer(
            renderer,
            speaker,
            render_gate=render_gate,
            first_token_ready=first_token_ready,
        )

        outcome: dict[str, Any] = {}
        first_token = threading.Event()

        def _run_chat() -> None:
            try:
                outcome["result"] = personality.chat(
                    prompt=prompt,
                    lollms_client=client,
                    streaming_callback=bridge_renderer,
                    max_reasoning_steps=config.max_reasoning_steps,
                    temperature=config.temperature,
                    n_predict=config.max_tokens_per_turn,
                    enable_artefacts=True,
                    use_internal_history=True,
                    enable_shell=config.enable_shell_execution,
                    enable_python_exec=True,
                    enable_workspace_tools=True,
                    allow_computer_use=getattr(config, "allow_computer_use", False),
                    event_mode=EventMode.FULL_CALLBACK_MODE,
                    enforce_end_tag=True,
                    shell_autonomy_level=config.shell_autonomy_level,
                    python_autonomy_level=config.shell_autonomy_level,
                    auto_approve_python=getattr(config, "auto_approve_python", False),
                    confirm_handler=voice_confirm_handler,
                    debug=config.debug,
                    debug_export=config.debug,
                    reasoning_effort=config.reasoning_effort,
                    dynamic_effort=config.dynamic_effort,
                )
            except KeyboardInterrupt:
                outcome["cancelled"] = True
            except Exception as exc:  # noqa: BLE001 - never kill the voice loop
                outcome["error"] = exc
            finally:
                first_token.set()

        worker = threading.Thread(target=_run_chat, name="voice-chat", daemon=True)
        worker.start()

        # Show the spinner only while we're still waiting for the first token.
        # The bridge sets ``first_token_ready`` the moment the first chunk
        # arrives (before printing) and blocks on ``render_gate``; we tear down
        # the spinner here, THEN open the gate so nothing prints under Live.
        with _waiting("🤔 Thinking…"):
            while worker.is_alive() and not first_token_ready.is_set():
                time.sleep(0.05)
        render_gate.set()

        # ── Barge-in while the agent is generating & speaking ─────────────
        # While chat + streaming TTS are in flight, pressing Enter (empty
        # typed line) aborts the audio playback immediately and drops into
        # the listening phase — the user does not have to wait for the
        # assistant to finish its reply aloud.
        barge_in = False

        def _poll_barge_in() -> bool:
            """True when the operator pressed Enter (empty line) to interrupt.

            A stray Ctrl+C (``\\x03``) read from the console during generation is
            treated as a barge-in too — NOT a session exit (a genuine exit is
            Ctrl+C while *recording*, or the spoken "stop" word). While the
            assistant is generating/speaking, an interrupt simply drops back
            into the listening phase.
            """
            try:
                typed_line = _poll_typed_line()
            except KeyboardInterrupt:
                # Clear any leftover buffer and treat as barge-in, don't exit.
                try:
                    _typed_line_buffer.clear()
                except Exception:
                    pass
                return True
            except Exception:
                return False
            return typed_line == ""

        while worker.is_alive():
            if _poll_barge_in():
                barge_in = True
                break
            time.sleep(0.05)
        worker.join()
        renderer.flush()

        # Drain the streaming speaker: flush the tail and wait for playback.
        # BUT watch for the Enter barge-in during the playback tail as well.
        #
        # NOTE: we must NOT busy-wait on ``speaker.is_busy()`` — the streaming
        # worker threads only exit once ``finish()``/``abort()`` pushes the
        # ``None`` sentinel, so is_busy() stays True forever until then (that
        # deadlocked the voice loop after the first generation). Instead run
        # ``finish()`` in a helper thread and poll it so Enter barge-in still
        # works while playback drains.
        if not barge_in:
            finisher = threading.Thread(
                target=speaker.finish, name="voice-tts-finish", daemon=True
            )
            finisher.start()
            while finisher.is_alive():
                if _poll_barge_in():
                    barge_in = True
                    speaker.abort()
                    break
                time.sleep(0.05)
        speaker.finish()
        if barge_in:
            ASCIIColors.info("  ?  Interrupted — listening.")
            _resume_listening(mic_gate, _mic_queue)
            return

        if outcome.get("cancelled"):
            ASCIIColors.yellow("\n⚠️  Cancelled.")
            _resume_listening(mic_gate, _mic_queue)
            return
        if outcome.get("error") is not None:
            ASCIIColors.red(f"\n💥 Error: {outcome['error']}")
            _resume_listening(mic_gate, _mic_queue)
            return

        if hasattr(personality, "_project_history_file"):
            personality.save_history_to_disk(personality._project_history_file)

        # ── Fallback: if nothing was spoken (e.g. the stream carried no prose
        # or all prose was code), speak the final response text directly.
        # STILL MUTED — the mic must never open before this playback finishes.
        if not speaker._chunk_counter:
            reply = _extract_text(outcome.get("result"))
            if reply:
                _speak_once(reply)

        # All TTS for this turn is done: wait out the echo tail, drop residue,
        # then un-gate the mic for the next utterance.
        _resume_listening(mic_gate, _mic_queue)

    # ── File mode: transcribe one clip, answer it, then done.
    if audio_file:
        src = Path(audio_file).expanduser()
        if not src.is_file():
            ASCIIColors.red(f"❌ Audio file not found: {src}")
            return 1
        try:
            with _waiting("✍️ Transcribing…"):
                transcript = _extract_text(stt.transcribe_audio(str(src)))
        except KeyboardInterrupt:
            ASCIIColors.cyan("\n👋 Goodbye!")
            return 0
        except Exception as exc:  # noqa: BLE001
            ASCIIColors.red(f"❌ Transcription failed: {exc}")
            return 1
        ASCIIColors.info(f"🗣  You (from file): {transcript}")
        if transcript and not _is_stop(transcript):
            try:
                _one_turn(transcript)
            except KeyboardInterrupt:
                ASCIIColors.cyan("\n?? Goodbye!")
                return 0
        return 0

    # ── Mic mode: the conversational loop.
    # One outer KeyboardInterrupt guard covers EVERY phase of the loop
    # (record, transcribe, chat, playback) so Ctrl+C always exits cleanly
    # instead of dumping a traceback mid-turn.
    _listening_cue_audio: Optional[bytes] = None
    if play:
        try:
            _listening_cue_audio = _get_or_synth_prompt_audio(
                tts, _LISTENING_CUE_TEXT, "listening_prompt"
            )
        except Exception:
            _listening_cue_audio = None

    try:
        while True:
            # Short spoken cue before recording: cached, so it costs nothing
            # after the first synthesis. The mic is muted for the cue itself.
            # Skip it on the very first iteration when startup already played
            # it (avoids hearing "Listening" twice in a row).
            if play and _listening_cue_audio and not _startup_cue_played:
                _mute_mic(mic_gate, _mic_queue)
                try:
                    play_wav_bytes(_listening_cue_audio)
                except Exception:
                    pass
                _resume_listening(mic_gate, _mic_queue)
            _startup_cue_played = False
            # Drop any stray keyboard input (e.g. the Enter that submitted a
            # typed line, or a key pressed while we were speaking) so it is not
            # misread as a barge-in / resume signal.
            try:
                while _poll_typed_line() is not None:
                    pass
            except KeyboardInterrupt:
                # A stray Ctrl+C at the prompt just clears the buffer; the real
                # exit is handled by record_utterance's own KeyboardInterrupt.
                try:
                    _typed_line_buffer.clear()
                except Exception:
                    pass
            except Exception:
                pass
            spinner = _LiveSpinner("🎤 Listening… (speak now; pause to finish)")
            try:
                with spinner:
                    pcm = record_utterance(
                        shared_queue=_mic_queue,
                        status_writer=spinner.update,
                    )
            except KeyboardInterrupt:
                ASCIIColors.cyan("\n👋 Goodbye!")
                return 0
            except Exception as exc:  # noqa: BLE001
                ASCIIColors.red(f"❌ Microphone capture failed: {exc}")
                return 1

            if not pcm:
                # Nothing captured (silence / noise) — loop back and listen again.
                ASCIIColors.warning("  (no speech detected — listening again)")
                continue

            tmp_wav = out_dir / "_voice_turn.wav"
            _write_wav(tmp_wav, pcm)
            try:
                with _waiting("✍️ Transcribing…"):
                    transcript = _extract_text(stt.transcribe_audio(str(tmp_wav)))
            except KeyboardInterrupt:
                ASCIIColors.cyan("\n👋 Goodbye!")
                return 0
            except Exception as exc:  # noqa: BLE001
                ASCIIColors.warning(f"  ⚠  Transcription failed: {exc}")
                continue
            finally:
                try:
                    tmp_wav.unlink(missing_ok=True)
                except OSError:
                    pass

            if not transcript:
                ASCIIColors.info("  (nothing transcribed — try again)")
                continue
            if _is_stop(transcript):
                ASCIIColors.cyan("\n👋 Goodbye!")
                return 0
            if _is_hold(transcript):
                _enter_hold(
                    config=config,
                    tts=tts,
                    stt=stt,
                    play=play,
                    mic_queue=_mic_queue,
                    mic_gate=mic_gate,
                    out_dir=out_dir,
                    wake_word=_resolve_wake_word(config),
                )
                continue

            _one_turn(transcript)
    except KeyboardInterrupt:
        ASCIIColors.cyan("\n👋 Goodbye!")
        return 0
