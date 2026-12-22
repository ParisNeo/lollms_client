
"""Continuous microphone listener with pause detection and barge-in.

Unlike the one-shot ``_mic.record_to_wav`` (record → stop → transcribe), this
module keeps ONE ``sounddevice.InputStream`` open for the whole conversation
and runs a small voice-activity state machine that emits *events*:

    * ``pause``     — the user has spoken, then gone quiet for a short
                      ``pause_seconds`` (a *micro-pause*). The current utterance
                      audio is handed over so the caller can start transcribing /
                      pre-generating early. The utterance is NOT finished yet.
    * ``turn_end``  — the user has been quiet for ``silence_seconds`` (longer
                      than a pause): the turn is complete. Carries the full
                      utterance audio (the earlier pause segment is merged in).
    * ``barge_in``  — while the assistant is speaking, the user started talking
                      again (sustained speech onset). The caller should stop the
                      playback and treat the new speech as the next turn.

False-positive guards:
    * onset requires ``onset_ms`` of continuous speech above the RMS threshold
      (a single noisy frame — a click, a door — is ignored);
    * a turn needs at least ``min_speech_ms`` of actual speech (a cough is not
      a turn);
    * trailing silence must be *below* threshold for the whole grace window.

The ``LiveMic`` is thread-driven (the audio callback only appends frames and
flips a flag via a lock); a thin controller loop turns the audio stream into
the events above. No heavy deps beyond ``sounddevice`` (installed on demand).
"""
from __future__ import annotations

import math
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

SAMPLERATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2          # int16
CHUNK_MS = 30             # analysis frame size
_PREROLL_FRAMES = 8       # ~240 ms kept before onset so the first syllable


def ensure_sounddevice():
    """Imports ``sounddevice``, installing it via pipmaster if missing."""
    try:
        import sounddevice  # type: ignore

        return sounddevice
    except Exception:
        pass
    try:
        import pipmaster as pm  # type: ignore

        pm.ensure_packages(["sounddevice"])
    except Exception as exc:  # pragma: no cover - environment-specific
        raise RuntimeError(
            "Live microphone capture needs the 'sounddevice' package. Install it "
            "with `pip install sounddevice` or make sure pipmaster is available."
        ) from exc
    import sounddevice  # type: ignore

    return sounddevice


def _rms_int16(chunk: bytes) -> float:
    """Root-mean-square amplitude of a little-endian int16 PCM chunk."""
    n = len(chunk) // 2
    if n == 0:
        return 0.0
    total = 0
    for i in range(0, n * 2, 2):
        v = chunk[i] | (chunk[i + 1] << 8)
        if v >= 0x8000:
            v -= 0x10000
        total += v * v
    return math.sqrt(total / n)


@dataclass
class LiveMicConfig:
    """Tunables for the :class:`LiveMic` state machine."""

    samplerate: int = SAMPLERATE
    vad_threshold: float = 350.0      # RMS above which a frame is 'speech'
    # Barge-in (talking over the assistant) needs a LOUDER, SUSTAINED signal than
    # ordinary speech: the assistant's own TTS output bleeds into the mic, so a
    # low threshold would make the assistant barge in on itself.
    barge_in_vad_threshold: float = 900.0  # RMS needed to ARM a barge-in
    barge_in_min_ms: int = 280             # sustained loud speech before cutting the reply
    onset_ms: int = 90                # continuous speech needed to confirm onset
    min_speech_ms: int = 220          # minimum speech to accept a turn (blip guard)
    pause_seconds: float = 0.35       # micro-pause → emit 'pause'
    silence_seconds: float = 1.0      # full stop → emit 'turn_end'
    max_seconds: float = 15.0         # hard cap on one utterance


@dataclass
class LiveEvent:
    """Emitted by :class:`LiveMic` to the conversation controller."""

    kind: str                          # "pause" | "turn_end" | "barge_in"
    audio: bytes = b""                 # 16 kHz mono int16 PCM of the utterance
    speech_seconds: float = 0.0


class LiveMic:
    """A continuously-open microphone that turns audio into conversation events.

    Call :meth:`start` once, then :meth:`next_event(timeout)` in a loop. The
    controller may flip :attr:`listening_for_barge_in` while the assistant
    speaks; if the user starts talking in that window a ``barge_in`` event is
    emitted instead of a ``pause``.
    """

    def __init__(self, config: Optional[LiveMicConfig] = None,
                 on_event: Optional[Callable[[LiveEvent], None]] = None,
                 on_state: Optional[Callable[[str], None]] = None,
                 barge_in_event: Optional[threading.Event] = None) -> None:
        self.cfg = config or LiveMicConfig()
        self._on_event = on_event
        self._on_state = on_state
        # Set immediately on barge-in onset (from the audio thread) so the player
        # can stop audio *while* the reply is still being spoken, not only after.
        self._barge_in_event = barge_in_event
        self._sd = None
        self._stream = None
        self._lock = threading.Lock()
        self._pending_cbs: List[Callable[[], None]] = []  # deferred user callbacks
        self._frames: List[bytes] = []            # current utterance PCM
        self._preroll: List[bytes] = []           # frames before onset
        self._event_q: List[LiveEvent] = []       # tiny FIFO when no on_event
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._controller: Optional[threading.Thread] = None
        # State machine (guarded by _lock):
        self._speaking = False
        self._speech_ms = 0
        self._consec_speech_ms = 0
        self._last_speech_ts = 0.0
        self._onset_ts = 0.0
        self._utterance_start_ts = 0.0
        self._pause_emitted = False
        self._utterance_is_barge_in = False
        self._barge_consec_ms = 0                 # sustained loud speech while armed
        # When True, a speech onset emits 'barge_in' (assistant is talking).
        self.listening_for_barge_in = False

    # ── Lifecycle ──────────────────────────────────────────────────────────
    def start(self) -> None:
        if self._stream is not None:
            return
        self._sd = ensure_sounddevice()
        block = int(self.cfg.samplerate * CHUNK_MS / 1000)
        self._stream = self._sd.InputStream(
            samplerate=self.cfg.samplerate,
            channels=CHANNELS,
            dtype="int16",
            blocksize=block,
            callback=self._audio_cb,
        )
        self._stream.start()
        self._stop.clear()
        self._controller = threading.Thread(target=self._run, daemon=True)
        self._controller.start()
        with self._lock:
            self._state_locked("listening")
        self._drain_callbacks()

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        with self._cond:
            self._cond.notify_all()

    def close(self) -> None:
        self.stop()

    # ── Audio callback (runs on sounddevice's thread) ──────────────────────
    def _audio_cb(self, indata, _frames, _time_info, _status):  # noqa: ANN001
        chunk = bytes(indata)
        rms = _rms_int16(chunk)
        now = time.perf_counter()
        with self._lock:
            self._ingest(chunk, rms, now)
        self._drain_callbacks()

    def _ingest(self, chunk: bytes, rms: float, now: float) -> None:
        """State-machine step for one audio frame (call with ``_lock`` held)."""
        is_speech = rms >= self.cfg.vad_threshold
        if not self._speaking:
            self._preroll.append(chunk)
            if len(self._preroll) > _PREROLL_FRAMES:
                self._preroll.pop(0)
            # Debounce: require sustained speech to confirm onset.
            # Barge-in arming: while the assistant talks, only a LOUDER, SUSTAINED
            # utterance cuts it short (quiet playback bleed / echo must not).
            if is_speech:
                self._consec_speech_ms += CHUNK_MS
            else:
                self._consec_speech_ms = 0
            if self.listening_for_barge_in:
                # While the assistant talks, gate onset on a LOUD, SUSTAINED
                # signal (echo/playback bleed is quieter → must not cut the reply).
                if rms >= self.cfg.barge_in_vad_threshold:
                    self._barge_consec_ms += CHUNK_MS
                else:
                    self._barge_consec_ms = 0
                if self._barge_consec_ms < self.cfg.barge_in_min_ms:
                    return
            else:
                self._barge_consec_ms = 0
                if self._consec_speech_ms < self.cfg.onset_ms:
                    return
            # Onset confirmed.
            self._speaking = True
            self._speech_ms = self._consec_speech_ms
            self._consec_speech_ms = 0
            self._onset_ts = now
            self._utterance_start_ts = now - self._speech_ms / 1000.0
            self._last_speech_ts = now
            self._pause_emitted = False
            self._frames = list(self._preroll)
            self._preroll = []
            self._state_locked("speech")
            if self.listening_for_barge_in:
                # Sustained loud speech confirmed while armed → real barge-in.
                self._utterance_is_barge_in = True
                self._barge_consec_ms = 0
                if self._barge_in_event is not None:
                    self._barge_in_event.set()
                self._emit_locked(LiveEvent("barge_in"))
            return

        # Currently speaking: collect the frame and track silence.
        self._frames.append(chunk)
        if is_speech:
            self._speech_ms += CHUNK_MS
            self._last_speech_ts = now
            self._pause_emitted = False
        # Hard cap guard.
        if now - self._utterance_start_ts >= self.cfg.max_seconds:
            self._finish_utterance_locked(now)

    # ── Controller loop (own thread): turns silence into events ────────────
    def _run(self) -> None:
        while not self._stop.is_set():
            now = time.perf_counter()
            with self._cond:
                self._tick_locked(now)
            self._drain_callbacks()
            time.sleep(0.02)

    def _tick_locked(self, now: float) -> None:
        if not self._speaking:
            return
        silence = now - self._last_speech_ts
        if silence >= self.cfg.silence_seconds:
            self._finish_utterance_locked(now)
        elif silence >= self.cfg.pause_seconds and not self._pause_emitted:
            # Micro-pause: hand over a snapshot so the caller can pre-generate.
            self._pause_emitted = True
            snapshot = b"".join(self._frames)
            self._emit_locked(LiveEvent(
                "pause", audio=snapshot,
                speech_seconds=self._speech_ms / 1000.0,
            ))

    def _finish_utterance_locked(self, now: float) -> None:
        audio = b"".join(self._frames)
        speech_s = self._speech_ms / 1000.0
        was_barge_in = self._utterance_is_barge_in
        # Speech that interrupted the assistant is a real turn even if shorter
        # than min_speech_ms — the user clearly meant to talk.
        enough = was_barge_in or self._speech_ms >= self.cfg.min_speech_ms
        self._speaking = False
        self._frames = []
        self._speech_ms = 0
        self._consec_speech_ms = 0
        self._pause_emitted = False
        self._utterance_is_barge_in = False
        self._barge_consec_ms = 0
        self.listening_for_barge_in = False
        # Always emit the finished utterance: speech that began as a barge-in
        # (interrupting the assistant) becomes the user's next turn.
        if enough:
            self._emit_locked(LiveEvent("turn_end", audio=audio,
                                        speech_seconds=speech_s))
        self._state_locked("listening")

    def _emit_locked(self, event: LiveEvent) -> None:
        if self._on_event is not None:
            cb = self._on_event
            self._pending_cbs.append(lambda cb=cb, event=event: cb(event))
        else:
            self._event_q.append(event)
        self._cond.notify_all()

    def _state_locked(self, state: str) -> None:
        """Defers the ``on_state`` callback (call with ``_lock`` held).

        User callbacks are NEVER invoked while the lock is held: blocking I/O
        (e.g. ``sys.stdout.write``) there would stall the real-time audio
        callback thread, which shares this lock, and freeze capture.
        """
        if self._on_state is not None:
            cb = self._on_state
            self._pending_cbs.append(lambda cb=cb, state=state: cb(state))

    def _drain_callbacks(self) -> None:
        """Runs deferred user callbacks. MUST be called with the lock RELEASED."""
        while True:
            try:
                cb = self._pending_cbs.pop(0)
            except IndexError:
                return
            try:
                cb()
            except Exception:
                pass

    # ── Consumer API ────────────────────────────────────────────────────────
    def next_event(self, timeout: Optional[float] = None) -> Optional[LiveEvent]:
        """Blocks until an event is available (or ``timeout``). ``None`` on timeout."""
        with self._cond:
            if not self._event_q:
                self._cond.wait(timeout)
            if self._event_q:
                return self._event_q.pop(0)
            return None

    # ── Utilities ───────────────────────────────────────────────────────────
    @staticmethod
    def write_wav(path: Path, audio: bytes, samplerate: int = SAMPLERATE) -> Path:
        """Writes raw int16 PCM ``audio`` to ``path`` as a mono WAV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(samplerate)
            wf.writeframes(audio)
        return path
