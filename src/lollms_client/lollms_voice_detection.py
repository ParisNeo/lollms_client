
"""
Generic voice / wake-word detection with a real-time multi-thread runtime.

This is the **fallback detector** the main binding layer provides when an LLM
binding does not implement voice detection internally (see
:mod:`lollms_client.llm_bindings._voice_capability`).

Design
------
* **Fast + cheap wake-word matching** — record a few samples of the user saying
  the summon word, compute one speaker embedding (MFCC + spectral + pitch +
  energy statistics, L2-normalised) per sample, average them into a template.
  While the mic is on, a sliding window over a small ring buffer is embedded
  and compared to the template by cosine similarity; a hit requires a
  similarity above an adaptive threshold for several consecutive windows
  (debounce) so noise never triggers.
* **Speaker-identity aware** — the embedding (see
  ``stt_bindings.whisper.server.speaker_features``) carries speaker-discriminative
  cues, so the summon word is matched to *this* user's voice, not just to a
  generic acoustic pattern.
* **Real-time STT + TTS** — :class:`VoiceRuntime` runs mic capture, wake-word
  detection, speech-to-text and text-to-speech on separate threads connected by
  queues, so the wake loop never blocks on a transcription and TTS playback is
  never blocked by the next capture.
"""
from __future__ import annotations

import contextlib
import io
import math
import queue
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Optional

from ascii_colors import ASCIIColors

# ── Audio parameters (shared with the voice CLI) ───────────────────────────
SAMPLE_RATE = 16000          # 16 kHz mono — what audio.cpp ASR expects
FRAME_MS = 30
FRAME_SECONDS = FRAME_MS / 1000.0

# Wake-word detector tuning (all conservative / low-cost).
_TEMPLATE_HOP_SECONDS = 0.10     # hop between windows while matching
_WINDOW_SECONDS = 0.9            # window length embedded per comparison
_TRIGGER_CONSECUTIVE = 2         # consecutive windows above threshold to fire
_TRIGGER_COOLDOWN_SECONDS = 2.0  # ignore re-triggers for this long after a hit
_MIN_ENERGY_RMS = 60.0           # cheap pre-gate: skip FFT on silent windows
_TEMPLATE_MIN_SAMPLES = 3
_DEFAULT_SIMILARITY_THRESHOLD = 0.55
_SIMILARITY_FLOOR = 0.35
_SIMILARITY_CEIL = 0.90


# ────────────────────────────────────────────────────────────────────────────
# Speech embedding (reuses the whisper server's speaker_features when present)
# ────────────────────────────────────────────────────────────────────────────

def _import_speaker_features():
    """Lazily imports the shared speaker-embedding helpers.

    They live in the whisper STT server module so whisper never depends on this
    module; we import them here (one-way) to avoid a circular dependency.
    Returns ``None`` if unavailable (numpy missing or module not found).
    """
    try:
        from lollms_client.stt_bindings.whisper.server import speaker_features
        return speaker_features
    except Exception:
        return None


def _pcm_to_float32(pcm: bytes):
    """Converts 16-bit little-endian mono PCM bytes to a float32 waveform."""
    try:
        import numpy as np  # type: ignore
    except Exception:
        return None
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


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


def _cosine(a, b) -> float:
    """Cosine similarity of two equal-length vectors (both L2-normalised)."""
    try:
        import numpy as np  # type: ignore
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-8:
            return 0.0
        return float(np.dot(a, b) / denom)
    except Exception:
        return 0.0


# ────────────────────────────────────────────────────────────────────────────
# The generic wake-word detector
# ────────────────────────────────────────────────────────────────────────────

class WakeWordDetector:
    """Embedding-based sliding-window wake-word detector (generic fallback).

    Usage::

        det = WakeWordDetector()
        det.add_template_sample(pcm_of_summon_word)   # record 3+ times
        # while the mic is running:
        if det.feed(pcm_frame):       # True on a hit
            ...

    Alternatively use :meth:`from_recorded_samples` to build the template from
    a list of PCM clips.
    """

    def __init__(
        self,
        *,
        similarity_threshold: float = _DEFAULT_SIMILARITY_THRESHOLD,
        window_seconds: float = _WINDOW_SECONDS,
        hop_seconds: float = _TEMPLATE_HOP_SECONDS,
        consecutive_windows: int = _TRIGGER_CONSECUTIVE,
        cooldown_seconds: float = _TRIGGER_COOLDOWN_SECONDS,
        summon_word: str = "",
    ) -> None:
        # The textual summon word the user recorded (metadata only; matching
        # is done on the speaker embedding, never on a transcription).
        self.summon_word = str(summon_word or "").strip()
        self.similarity_threshold = max(
            _SIMILARITY_FLOOR, min(_SIMILARITY_CEIL, float(similarity_threshold))
        )
        self._window_bytes = int(window_seconds * SAMPLE_RATE) * 2
        self._hop_bytes = max(2, int(hop_seconds * SAMPLE_RATE) * 2)
        self._consecutive_needed = max(1, int(consecutive_windows))
        self._cooldown_seconds = max(0.0, float(cooldown_seconds))

        self._template = None
        self._template_samples: list[Any] = []
        self._ring = bytearray()
        self._since_last_hop = 0
        self._streak = 0
        self._last_trigger_at = 0.0
        self._lock = threading.Lock()

    # ── template acquisition ──
    def add_template_sample(self, pcm: bytes) -> bool:
        """Adds one recording of the user saying the summon word.

        Provide at least ~0.25 s of audio (``compute_speaker_embedding``
        returns a zero vector for shorter clips — 250 ms is its floor).
        Returns True when the sample produced a valid (non-zero) embedding.
        """
        sf = _import_speaker_features()
        if sf is None:
            return False
        audio = _pcm_to_float32(pcm)
        if audio is None or audio.size == 0:
            return False
        try:
            emb = sf.compute_speaker_embedding(audio, SAMPLE_RATE)
        except Exception:
            return False
        if emb is None or float((emb ** 2).sum()) <= 1e-8:
            return False
        with self._lock:
            self._template_samples.append(emb)
            self._rebuild_template_locked()
        return True

    def _rebuild_template_locked(self) -> None:
        """Averages the collected sample embeddings into the template."""
        if not self._template_samples:
            self._template = None
            return
        try:
            import numpy as np  # type: ignore
            stacked = np.stack(self._template_samples, axis=0)
            mean = stacked.mean(axis=0)
            norm = float(np.linalg.norm(mean))
            self._template = (mean / norm) if norm > 1e-8 else None
        except Exception:
            self._template = None

    @classmethod
    def from_recorded_samples(
        cls, samples: list[bytes], **kwargs
    ) -> "WakeWordDetector":
        """Builds a detector whose template is the mean of ``samples``."""
        det = cls(**kwargs)
        for pcm in samples:
            det.add_template_sample(pcm)
        return det

    @property
    def has_template(self) -> bool:
        return self._template is not None

    # ── persistence ──
    def to_dict(self) -> dict:
        """Serialises the template + tuning so it can be stored and reloaded."""
        try:
            import numpy as np  # type: ignore
            template_list = None if self._template is None else [float(x) for x in self._template]
        except Exception:
            template_list = None
        return {
            "template": template_list,
            "summon_word": self.summon_word,
            "similarity_threshold": self.similarity_threshold,
            "window_seconds": self._window_bytes / 2 / SAMPLE_RATE,
            "hop_seconds": self._hop_bytes / 2 / SAMPLE_RATE,
            "consecutive_windows": self._consecutive_needed,
            "cooldown_seconds": self._cooldown_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WakeWordDetector":
        det = cls(
            similarity_threshold=data.get("similarity_threshold", _DEFAULT_SIMILARITY_THRESHOLD),
            window_seconds=data.get("window_seconds", _WINDOW_SECONDS),
            hop_seconds=data.get("hop_seconds", _TEMPLATE_HOP_SECONDS),
            consecutive_windows=data.get("consecutive_windows", _TRIGGER_CONSECUTIVE),
            cooldown_seconds=data.get("cooldown_seconds", _TRIGGER_COOLDOWN_SECONDS),
            summon_word=data.get("summon_word", ""),
        )
        template = data.get("template")
        if template:
            try:
                import numpy as np  # type: ignore
                det._template = np.asarray(template, dtype=np.float32)
            except Exception:
                det._template = None
        return det

    def save(self, path: str | Path) -> None:
        import json
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WakeWordDetector":
        import json
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ── live matching ──
    def reset(self) -> None:
        """Clears the ring buffer and the trigger streak."""
        with self._lock:
            self._ring.clear()
            self._since_last_hop = 0
            self._streak = 0

    def feed(self, pcm: bytes) -> bool:
        """Feeds one audio chunk; returns True when the summon word is detected.

        Cheap and non-blocking: appends to the ring buffer and only embeds a
        window every ``hop_bytes`` — and only if the window's RMS passes a
        low energy pre-gate. Returns False while the template is unset.
        """
        if not pcm:
            return False
        with self._lock:
            if self._template is None:
                return False
            self._ring.extend(pcm)
            if len(self._ring) > self._window_bytes:
                del self._ring[: len(self._ring) - self._window_bytes]
            self._since_last_hop += len(pcm)
            if self._since_last_hop < self._hop_bytes or len(self._ring) < self._window_bytes:
                return False
            self._since_last_hop = 0
            window = bytes(self._ring)

        if _rms(window) < _MIN_ENERGY_RMS:
            self._streak = 0
            return False

        sf = _import_speaker_features()
        if sf is None:
            return False
        audio = _pcm_to_float32(window)
        if audio is None or audio.size == 0:
            return False
        try:
            emb = sf.compute_speaker_embedding(audio, SAMPLE_RATE)
        except Exception:
            return False
        sim = _cosine(emb, self._template)

        with self._lock:
            if sim >= self.similarity_threshold:
                self._streak += 1
            else:
                self._streak = 0
            if self._streak >= self._consecutive_needed:
                now = time.monotonic()
                if now - self._last_trigger_at >= self._cooldown_seconds:
                    self._last_trigger_at = now
                    self._streak = 0
                    return True
        return False


# ────────────────────────────────────────────────────────────────────────────
# Real-time STT + TTS runtime (separate threads, queues between stages)
# ────────────────────────────────────────────────────────────────────────────

class VoiceRuntime:
    """Runs mic capture, wake detection, STT and TTS on separate threads.

    Stages and their threads:

    * **capture** — a single ``sounddevice`` RawInputStream callback pushes
      30 ms PCM frames onto a queue (the stream itself runs on PortAudio's
      thread).
    * **wake** — pulls frames, feeds the detector (binding-internal or the
      generic :class:`WakeWordDetector`); on a hit switches to recording an
      utterance.
    * **stt** — transcribes recorded utterances on its own thread so the wake
      loop keeps running while a transcription is in flight (or queues the next
      utterance).
    * **tts** — synthesizes + plays replies on its own thread so playback never
      blocks capture.

    Construction takes the active ``client`` (for its ``stt``/``tts``
    bindings) and a callback ``on_transcript(text)``. The whole runtime is
    optional: the CLI voice mode can run without it; it exists so callers who
    need concurrent STT+TTS (wake-word driven) have one ready-made object.
    """

    def __init__(
        self,
        *,
        stt: Any,
        tts: Any,
        detector: Any = None,
        on_transcript: Optional[Callable[[str], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        self._stt = stt
        self._tts = tts
        self._detector = detector
        self._on_transcript = on_transcript
        self._stop = stop_event or threading.Event()

        self._capture_q: "queue.Queue[bytes]" = queue.Queue()
        self._utterance_q: "queue.Queue[bytes]" = queue.Queue()
        self._tts_q: "queue.Queue[str]" = queue.Queue()

        self._threads: list[threading.Thread] = []
        self._stream = None

    # ── lifecycle ──
    def start(self) -> None:
        """Starts the capture stream and the worker threads."""
        import sounddevice as sd  # type: ignore

        block = int(SAMPLE_RATE * FRAME_SECONDS)

        def _cb(indata, _frames, _time, _status):  # noqa: ANN001
            if self._stop.is_set():
                return
            self._capture_q.put(bytes(indata))

        self._stream = sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=block,
            dtype="int16",
            channels=1,
            callback=_cb,
        )
        self._stream.start()

        self._threads = [
            threading.Thread(target=self._wake_loop, name="voice-wake", daemon=True),
            threading.Thread(target=self._stt_loop, name="voice-stt", daemon=True),
            threading.Thread(target=self._tts_loop, name="voice-tts", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        """Stops the stream + workers and drains the queues."""
        self._stop.set()
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._stream.stop()
            with contextlib.suppress(Exception):
                self._stream.close()
            self._stream = None
        for q in (self._capture_q, self._utterance_q, self._tts_q):
            with contextlib.suppress(Exception):
                q.put(None)  # type: ignore[arg-type]
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    # ── public helpers ──
    def speak(self, text: str) -> None:
        """Queues ``text`` for synthesis + playback on the TTS thread."""
        if text:
            self._tts_q.put(text)

    def submit_utterance(self, pcm: bytes) -> None:
        """Queues a recorded utterance (bypassing wake detection) for STT."""
        if pcm:
            self._utterance_q.put(pcm)

    # ── worker loops ──
    def _wake_loop(self) -> None:
        """Pulls captured frames, runs wake detection, buffers utterances."""
        recording = False
        utterance = bytearray()
        silence_frames = 0
        max_frames = int(30.0 / FRAME_SECONDS)
        speech_frames = 0
        silent_limit = int(1.0 / FRAME_SECONDS)

        while not self._stop.is_set():
            try:
                frame = self._capture_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if frame is None:
                break

            if not recording:
                if self._detector is not None and self._detector.feed(frame):
                    recording = True
                    utterance = bytearray(frame)
                    speech_frames = 1
                    silence_frames = 0
                continue

            utterance.extend(frame)
            if _rms(frame) >= _MIN_ENERGY_RMS:
                speech_frames += 1
                silence_frames = 0
            else:
                silence_frames += 1
            if len(utterance) // 2 >= max_frames or (
                silence_frames >= silent_limit and speech_frames >= 1
            ):
                self._utterance_q.put(bytes(utterance))
                recording = False
                utterance = bytearray()

    def _stt_loop(self) -> None:
        """Transcribes queued utterances and forwards the transcript."""
        import tempfile

        while not self._stop.is_set():
            try:
                pcm = self._utterance_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if pcm is None:
                break
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    wav_path = tmp.name
                    with wave.open(tmp, "wb") as w:
                        w.setnchannels(1)
                        w.setsampwidth(2)
                        w.setframerate(SAMPLE_RATE)
                        w.writeframes(pcm)
                result = self._stt.transcribe_audio(wav_path)
                text = _extract_text(result)
                if text and self._on_transcript is not None:
                    self._on_transcript(text)
            except Exception as exc:  # noqa: BLE001 — never kill the STT loop
                ASCIIColors.warning(f"  ⚠  STT failed: {exc}")
            finally:
                with contextlib.suppress(Exception):
                    Path(wav_path).unlink(missing_ok=True)

    def _tts_loop(self) -> None:
        """Synthesizes and plays queued replies."""
        while not self._stop.is_set():
            try:
                text = self._tts_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if text is None:
                break
            try:
                audio = self._tts.generate_audio(text)
                audio = _extract_bytes(audio)
                if audio:
                    self._play_wav(audio)
            except Exception as exc:  # noqa: BLE001 — never kill the TTS loop
                ASCIIColors.warning(f"  ⚠  TTS failed: {exc}")

    @staticmethod
    def _play_wav(wav_bytes: bytes) -> None:
        import sounddevice as sd  # type: ignore
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as w:
                sr = w.getframerate()
                ch = w.getnchannels()
                width = w.getsampwidth()
                raw = w.readframes(w.getnframes())
            import numpy as np  # type: ignore
            if width == 2:
                data = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
            else:
                data = np.frombuffer(raw, dtype="uint8").astype("float32") / 128.0
            if ch > 1:
                data = data.reshape(-1, ch)
            sd.play(data, sr)
            sd.wait()
        except Exception as exc:  # noqa: BLE001
            ASCIIColors.warning(f"  ⚠  playback failed: {exc}")


# ── Summon-word enrollment helpers (shared by the bindings/wizard) ─────────

SUMMON_TEMPLATE_FILENAME = "summon_word.json"


def summon_template_path(data_folder: Optional[str | Path] = None) -> Path:
    """Returns the canonical path of the persisted summon-word template.

    Stored under ``<lollms data folder>/voice/summon_word.json`` (created on
    demand). ``data_folder`` overrides the default discovered via
    ``lollms_paths.get_data_folder``.
    """
    if data_folder is None:
        try:
            from lollms_client.lollms_paths import get_data_folder
            data_folder = get_data_folder()
        except Exception:
            data_folder = Path.home() / ".lollms"
    path = Path(data_folder) / "voice" / SUMMON_TEMPLATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def record_audio_clip(
    seconds: float = 2.0,
    *,
    sample_rate: int = SAMPLE_RATE,
    device: Any = None,
) -> bytes:
    """Records a fixed-length clip from the default mic → 16 kHz mono int16 PCM.

    Blocking convenience used by the enrollment flow (the wizard asks the user
    to say the summon word, then this captures it). Raises RuntimeError when
    ``sounddevice`` is unavailable.
    """
    try:
        import sounddevice as sd  # type: ignore
    except Exception as exc:  # pragma: no cover - environment-specific
        raise RuntimeError(
            "Recording the voice summon word needs the 'sounddevice' package. "
            "Install it with:  pip install sounddevice"
        ) from exc

    frames = int(max(0.2, float(seconds)) * sample_rate)
    try:
        recording = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16", device=device)
        sd.wait()
    except Exception as exc:  # noqa: BLE001 - device-specific failure
        raise RuntimeError(f"Microphone capture failed: {exc}") from exc
    try:
        return recording.tobytes()
    except Exception:
        return bytes(recording)


def _extract_text(result: Any) -> str:
    """Pulls a plain transcript string out of an STT result."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        for key in ("text", "transcript", "content"):
            v = result.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""
    return str(result).strip()


def _extract_bytes(result: Any) -> bytes:
    """Normalizes a TTS result (bytes / file-like / path) to raw WAV bytes."""
    if result is None:
        return b""
    if isinstance(result, (bytes, bytearray)):
        return bytes(result)
    if hasattr(result, "read"):
        return bytes(result.read())
    p = Path(str(result))
    return p.read_bytes() if p.is_file() else b""
