
"""
Real-time (live) speech-to-text with self-correction, over ANY batch STT binding.

Why this module exists
----------------------
None of the shipped STT bindings (``whisper``, ``whispercpp``, ``audio_cpp``,
``lollms``) expose a *native* streaming API: they all transcribe a complete
audio buffer and return a final string. This module adds the missing layer —
a transport-agnostic, self-correcting live transcriber built *on top of* those
batch bindings, so a WebUI (SSE / WebSocket) or a CLI can consume live text
while the user is still speaking.

How it works
------------
1. **Capture** — either the local microphone (``sounddevice``, 16 kHz mono
   int16 frames, identical framing to :mod:`lollms_client.lollms_voice_detection`)
   or PCM pushed by the caller (e.g. a browser ``AudioWorklet`` sending
   base64 chunks to a WebSocket/HTTP endpoint).
2. **Rolling window** — frames accumulate in a growing buffer. Every
   ``decode_interval`` seconds of *new* audio (and only while there is
   un-decoded speech) the buffer is encoded as WAV bytes in memory and handed
   to ``stt.transcribe_audio``.
3. **Self-correction** — each decode is a *raw hypothesis* about the same
   window. Because a small/medium model re-decodes the whole window, its output
   is usually a better version of what it said before. :class:`_Stabilizer`
   compares the new hypothesis with the previous one at word level:

   * the **longest common prefix** stays *committed* (it is stable);
   * the differing **tail** becomes the new *pending* text;
   * when a pending phrase survives ``stability_rounds`` consecutive decodes it
     is promoted to *committed*;
   * whenever the pending tail changes (a word is fixed, a homophone resolved,
     punctuation added, a word split/merged) a ``revision`` event is emitted
     carrying BOTH the old and the new pending text.

   That is the "fix itself as I go" behaviour: the UI can render the committed
   prefix as solid text and the pending tail as dim/underlined text, and simply
   replace the tail when a revision arrives.
4. **End of utterance** — after ``silence_timeout`` seconds of silence the
   buffer is finalized (``final`` event), and a fresh cycle starts.

Events
------
Every event is a :class:`StreamingSTTEvent` with ``kind`` one of
``partial``, ``revision``, ``commit``, ``final``, ``error`` and serialises to a
plain dict (``event.to_dict()``) ready to be sent as JSON over SSE/WebSocket
(``event.to_sse()`` returns a formatted ``data: {...}\\n\\n`` frame).

Usage (live microphone, console)::

    from lollms_client.lollms_streaming_stt import StreamingSTTSession

    session = StreamingSTTSession(stt=client.stt, on_event=print_event)
    session.start()
    ...                       # speak
    session.stop()

Usage (WebUI — browser pushes PCM, server streams SSE)::

    session = StreamingSTTSession(stt=client.stt)
    # in the WS handler:
    session.feed_pcm(chunk)                      # 16 kHz mono int16 PCM
    # in the SSE endpoint:
    for frame in session.sse_iterator():
        yield frame
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import queue
import threading
import time
import wave
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, List, Optional, Tuple

from ascii_colors import ASCIIColors

# ── Tunables ───────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SECONDS = FRAME_MS / 1000.0

DEFAULT_DECODE_INTERVAL = 0.75      # seconds of new audio between decodes
DEFAULT_MIN_DECODE_SECONDS = 0.40   # do not decode shorter than this
DEFAULT_WINDOW_SECONDS = 15.0       # cap on the rolling window
DEFAULT_SILENCE_TIMEOUT = 1.20      # end of utterance on this much silence
DEFAULT_STABILITY_ROUNDS = 2        # agreeing decodes before committing
_MIN_ENERGY_RMS = 60.0              # speech/energy gate (same as voice module)


# ── Event model ────────────────────────────────────────────────────────────

@dataclass
class StreamingSTTEvent:
    """One live-transcription event.

    Attributes:
        kind: ``partial`` (new pending text), ``revision`` (a previous pending
            text was corrected), ``commit`` (a pending phrase became stable),
            ``final`` (end of utterance), or ``error``.
        text: The full current text (committed + pending), i.e. what the UI
            should display for this utterance.
        committed: Stable prefix — will not change any more.
        pending: Volatile tail — may still be revised.
        previous_pending: For ``revision`` events, the tail it replaces.
        confidence: Optional 0..1 confidence of the last decode (if the binding
            exposes one; otherwise ``None``).
        utterance: Monotonic utterance index (increments at each ``final``).
        duration: Seconds of audio covered by the window of this decode.
        revision_count: How many revisions happened for the current utterance.
        timestamp: ``time.time()`` at emission.
    """

    kind: str
    text: str
    committed: str = ""
    pending: str = ""
    previous_pending: Optional[str] = None
    confidence: Optional[float] = None
    utterance: int = 0
    duration: float = 0.0
    revision_count: int = 0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "text": self.text,
            "committed": self.committed,
            "pending": self.pending,
            "previous_pending": self.previous_pending,
            "confidence": self.confidence,
            "utterance": self.utterance,
            "duration": round(self.duration, 3),
            "revision_count": self.revision_count,
            "timestamp": self.timestamp,
        }

    def to_sse(self) -> str:
        """Formats this event as a Server-Sent-Events frame."""
        return f"data: {json.dumps(self.to_dict(), ensure_ascii=False)}\n\n"


# ── Word-level stabilization (the "self-correction" engine) ────────────────

def _words(text: str) -> List[str]:
    return text.split()


def _common_prefix_len(a: List[str], b: List[str]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class _Stabilizer:
    """Turns successive raw hypotheses into committed / pending text.

    It is deliberately pure logic (no audio, no I/O) so it can be unit-tested
    deterministically. The contract:

    * ``committed`` never shrinks or changes once set for the current utterance.
    * ``update(hypothesis)`` returns a decision tuple describing the transition:
      ``(kind, committed, pending, previous_pending)`` where ``kind`` is
      ``"partial"``, ``"revision"``, ``"commit"`` or ``"noop"``.
    """

    def __init__(self, stability_rounds: int = DEFAULT_STABILITY_ROUNDS) -> None:
        self._stability_rounds = max(1, int(stability_rounds))
        self.reset()

    def reset(self) -> None:
        """Drops all state — called after a ``final`` (new utterance)."""
        self._committed_words: List[str] = []
        self._pending_words: List[str] = []
        self._pending_streak: int = 0

    @property
    def committed(self) -> str:
        return " ".join(self._committed_words)

    @property
    def pending(self) -> str:
        return " ".join(self._pending_words)

    @property
    def text(self) -> str:
        return " ".join(self._committed_words + self._pending_words)

    def update(self, hypothesis: str) -> Tuple[str, str, str, Optional[str]]:
        """Folds a fresh decode of the window into the transcript state."""
        hyp_words = _words(hypothesis or "")
        if not hyp_words:
            return "noop", self.committed, self.pending, None

        committed = self._committed_words
        old_pending = list(self._pending_words)

        # Everything the committed prefix already covers must be preserved;
        # the hypothesis may only refine what comes after it.
        if committed:
            if len(hyp_words) <= len(committed):
                # The decode contradicts the committed prefix — keep the
                # committed content untouched and trust nothing new yet.
                return "noop", self.committed, self.pending, None
            new_tail = hyp_words[len(committed):]
        else:
            new_tail = hyp_words

        if not new_tail:
            return "noop", self.committed, self.pending, None

        # Longest common prefix between the previous pending tail and the new
        # tail = the part that is now stable.
        lcp = _common_prefix_len(old_pending, new_tail)
        stable_now = new_tail[:lcp]

        if lcp > 0:
            self._pending_streak += 1
        else:
            self._pending_streak = 0

        # Promote to committed once the same prefix survived enough rounds.
        promoted: List[str] = []
        if stable_now and (self._pending_streak >= self._stability_rounds or lcp == len(new_tail)):
            promoted = stable_now
            self._committed_words = committed + promoted
            self._pending_words = new_tail[lcp:]
            self._pending_streak = 0
            if self._pending_words:
                return "commit", self.committed, self.pending, self.pending
            return "commit", self.committed, "", None

        # Otherwise the whole new tail is pending, and we may have a revision.
        self._pending_words = new_tail
        previous_pending = " ".join(old_pending) if old_pending else None
        if previous_pending is not None and previous_pending != self.pending:
            return "revision", self.committed, self.pending, previous_pending
        if previous_pending is None:
            return "partial", self.committed, self.pending, None
        return "noop", self.committed, self.pending, None


# ── PCM / WAV helpers ──────────────────────────────────────────────────────

def pcm_to_wav_bytes(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Wraps raw 16-bit little-endian mono PCM into a complete in-memory WAV."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def decode_audio_b64_to_pcm(audio_b64: str) -> bytes:
    """Decodes a base64 PCM chunk pushed by a WebUI client."""
    return base64.b64decode(audio_b64)


def _rms(pcm: bytes) -> float:
    """Cheap root-mean-square loudness of 16-bit LE mono PCM."""
    n = len(pcm) // 2
    if n == 0:
        return 0.0
    total = 0.0
    for i in range(0, n * 2, 2):
        s = int.from_bytes(pcm[i:i + 2], "little", signed=True)
        total += s * s
    return (total / n) ** 0.5


def _extract_text(result: Any) -> str:
    """Pulls a plain transcript string out of any STT binding result."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        for key in ("text", "transcript", "content"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""
    return str(result).strip()


def _extract_confidence(result: Any) -> Optional[float]:
    """Best-effort confidence extraction (``None`` when unavailable)."""
    if isinstance(result, dict):
        for key in ("confidence", "avg_logprob", "score"):
            value = result.get(key)
            if isinstance(value, (int, float)):
                if key == "avg_logprob":
                    # log-probabilities are negative; map roughly into 0..1.
                    return max(0.0, min(1.0, 1.0 + float(value)))
                return max(0.0, min(1.0, float(value)))
    return None


# ── The live session ───────────────────────────────────────────────────────

class StreamingSTTSession:
    """Live, self-correcting transcription session over a batch STT binding.

    Audio input is either the local microphone (``start()``) or pushed by the
    caller (``feed_pcm()``) — the latter is what a WebUI endpoint uses. Decodes
    run on a dedicated thread so capture/feed never blocks.

    Args:
        stt: Any :class:`~lollms_client.lollms_stt_binding.LollmsSTTBinding`
            (or anything with ``transcribe_audio(audio_source, ...) -> str``).
        on_event: Optional ``fn(StreamingSTTEvent)`` subscriber.
        language: Optional ISO language hint forwarded to the binding.
        decode_interval: Seconds of new audio between decodes.
        min_decode_seconds: Minimum buffered duration before the first decode.
        window_seconds: Max audio kept in the rolling window (older audio is
            dropped after a commit/final).
        silence_timeout: Seconds of silence that close an utterance.
        stability_rounds: Agreeing decodes needed before committing a phrase.
        device: Optional ``sounddevice`` input device for ``start()``.
        model: Optional model override forwarded to the binding.
    """

    def __init__(
        self,
        stt: Any,
        *,
        on_event: Optional[Callable[[StreamingSTTEvent], None]] = None,
        language: Optional[str] = None,
        decode_interval: float = DEFAULT_DECODE_INTERVAL,
        min_decode_seconds: float = DEFAULT_MIN_DECODE_SECONDS,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        silence_timeout: float = DEFAULT_SILENCE_TIMEOUT,
        stability_rounds: int = DEFAULT_STABILITY_ROUNDS,
        device: Any = None,
        model: Optional[str] = None,
    ) -> None:
        if stt is None:
            raise ValueError("StreamingSTTSession requires an STT binding.")
        self._stt = stt
        self._language = language
        self._model = model
        self._decode_interval = max(0.15, float(decode_interval))
        self._min_decode_seconds = max(0.1, float(min_decode_seconds))
        self._window_seconds = max(2.0, float(window_seconds))
        self._silence_timeout = max(0.3, float(silence_timeout))
        self._device = device

        self._stabilizer = _Stabilizer(stability_rounds=stability_rounds)
        self._subscribers: List[Callable[[StreamingSTTEvent], None]] = []
        if on_event is not None:
            self._subscribers.append(on_event)

        self._lock = threading.Lock()
        self._pcm_buffer = bytearray()
        self._undecoded_bytes = 0
        self._last_speech_at = time.monotonic()
        self._has_speech = False
        self._utterance_index = 0
        self._revision_count = 0
        self._last_hypothesis = ""
        self._last_final_text = ""
        self._finalized_utterance = False

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._pcm_queue: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._event_queue: "queue.Queue[Optional[StreamingSTTEvent]]" = queue.Queue()
        self._threads: List[threading.Thread] = []
        self._stream = None
        self._started = False

    # ── subscriber / event plumbing ──
    def add_subscriber(self, callback: Callable[[StreamingSTTEvent], None]) -> None:
        """Registers an additional ``fn(event)`` listener (e.g. a WS sender)."""
        self._subscribers.append(callback)

    def remove_subscriber(self, callback: Callable[[StreamingSTTEvent], None]) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def _emit(self, event: StreamingSTTEvent) -> None:
        """Dispatches an event to subscribers and to the SSE/iterator queue."""
        self._event_queue.put(event)
        for callback in list(self._subscribers):
            try:
                callback(event)
            except Exception as exc:  # noqa: BLE001 — one bad listener must not kill capture
                ASCIIColors.warning(f"Streaming STT subscriber failed: {exc}")

    def events(self) -> Iterator[StreamingSTTEvent]:
        """Blocking generator of events until the session is stopped."""
        while not (self._stop_event.is_set() and self._event_queue.empty()):
            try:
                event = self._event_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if event is None:
                break
            yield event

    def sse_iterator(self) -> Iterator[str]:
        """Yields SSE frames (``data: {...}\\n\\n``) for WebUI consumption."""
        for event in self.events():
            yield event.to_sse()

    def snapshot(self) -> dict:
        """Thread-safe snapshot of the current transcript state."""
        with self._lock:
            return {
                "text": self._stabilizer.text,
                "committed": self._stabilizer.committed,
                "pending": self._stabilizer.pending,
                "utterance": self._utterance_index,
                "revisions": self._revision_count,
                "speaking": self._has_speech,
                "last_final": self._last_final_text,
            }

    # ── lifecycle ──
    def start(self) -> None:
        """Starts the microphone capture and the decoder thread."""
        if self._started:
            return
        import sounddevice as sd  # type: ignore

        block = int(SAMPLE_RATE * FRAME_SECONDS)

        def _callback(indata, _frames, _time, _status):  # noqa: ANN001
            if self._stop_event.is_set():
                return
            self._pcm_queue.put(bytes(indata))

        self._stream = sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=block,
            dtype="int16",
            channels=1,
            callback=_callback,
            device=self._device,
        )
        self._stream.start()
        self._start_workers()
        self._started = True

    def start_push_mode(self) -> None:
        """Starts the decoder thread only (audio comes from ``feed_pcm``)."""
        if self._started:
            return
        self._start_workers()
        self._started = True

    def _start_workers(self) -> None:
        self._stop_event.clear()
        self._threads = [
            threading.Thread(target=self._decode_loop, name="streaming-stt-decode", daemon=True),
            threading.Thread(target=self._ingest_loop, name="streaming-stt-ingest", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self, finalize: bool = True) -> None:
        """Stops capture, flushes a final decode, and terminates workers."""
        if not self._started:
            return
        # Flush any queued PCM BEFORE killing the workers, so pushed audio is
        # never silently dropped (WebUI clients push a burst then stop()).
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._stream.stop()
            with contextlib.suppress(Exception):
                self._stream.close()
            self._stream = None
        self._drain_pcm_queue()
        self._stop_event.set()
        self._pcm_queue.put(None)
        for thread in self._threads:
            thread.join(timeout=3.0)
        self._threads = []
        if finalize:
            self._finalize_utterance(force=True)
        self._event_queue.put(None)
        self._started = False

    def _drain_pcm_queue(self) -> None:
        """Folds every still-queued PCM frame into the buffer (no loss)."""
        while True:
            try:
                frame = self._pcm_queue.get_nowait()
            except queue.Empty:
                return
            if frame is None:
                continue
            self._append_frame(frame)

    # ── audio input ──
    def feed_pcm(self, pcm: bytes) -> None:
        """Pushes raw 16 kHz mono int16 PCM from a WebUI/WebSocket client."""
        if not pcm:
            return
        self._pcm_queue.put(bytes(pcm))

    def feed_audio_b64(self, audio_b64: str) -> None:
        """Pushes a base64-encoded PCM chunk (browser ``AudioWorklet``)."""
        if audio_b64:
            self.feed_pcm(decode_audio_b64_to_pcm(audio_b64))

    def _ingest_loop(self) -> None:
        """Moves incoming PCM frames into the rolling buffer + speech gate."""
        while not self._stop_event.is_set():
            try:
                frame = self._pcm_queue.get(timeout=0.3)
            except queue.Empty:
                self._maybe_finalize_on_silence()
                continue
            if frame is None:
                break
            self._append_frame(frame)

    def _append_frame(self, frame: bytes) -> None:
        """Appends one PCM frame to the rolling buffer and updates the gate."""
        if not frame:
            return
        with self._lock:
            self._pcm_buffer.extend(frame)
            self._undecoded_bytes += len(frame)
            self._trim_window_locked()
            if _rms(frame) >= _MIN_ENERGY_RMS:
                self._has_speech = True
                self._last_speech_at = time.monotonic()
                self._finalized_utterance = False

    def _trim_window_locked(self) -> None:
        """Keeps the rolling buffer under ``window_seconds`` without splitting a frame."""
        max_bytes = int(self._window_seconds * SAMPLE_RATE) * 2
        if len(self._pcm_buffer) > max_bytes:
            excess = len(self._pcm_buffer) - max_bytes
            # Drop an even number of bytes so 16-bit sample alignment is kept.
            if excess % 2:
                excess += 1
            del self._pcm_buffer[:excess]

    def _maybe_finalize_on_silence(self) -> None:
        """Closes the utterance after ``silence_timeout`` of silence."""
        if self._finalized_utterance or not self._has_speech:
            return
        if time.monotonic() - self._last_speech_at >= self._silence_timeout:
            self._finalize_utterance()

    # ── decode loop ──
    def _decode_loop(self) -> None:
        """Periodically re-decodes the rolling window and folds the hypothesis."""
        decoded_bytes_mark = 0
        while not self._stop_event.is_set():
            time.sleep(min(0.2, self._decode_interval))
            with self._lock:
                if not self._has_speech:
                    continue
                buffered_seconds = len(self._pcm_buffer) / 2 / SAMPLE_RATE
                undecoded_seconds = self._undecoded_bytes / 2 / SAMPLE_RATE
                if buffered_seconds < self._min_decode_seconds and undecoded_seconds < self._decode_interval:
                    continue
                if undecoded_seconds < self._decode_interval and decoded_bytes_mark:
                    continue
                pcm = bytes(self._pcm_buffer)
                self._undecoded_bytes = 0
                decoded_bytes_mark = len(pcm)
            self._decode_window(pcm)

    def _decode_window(self, pcm: bytes, final: bool = False) -> str:
        """Transcribes one buffer snapshot and emits the resulting events.

        Args:
            pcm: Raw 16 kHz mono int16 PCM for the current window.
            final: When ``True`` the decode closes the utterance — the whole
                hypothesis is force-committed and no partial/commit events are
                emitted (the caller emits the single ``final`` event).

        Returns:
            The decoded hypothesis (empty when nothing was recognized).
        """
        if not pcm:
            return ""
        try:
            wav_bytes = pcm_to_wav_bytes(pcm)
            kwargs: dict = {}
            if self._language:
                kwargs["language"] = self._language
            result = self._stt.transcribe_audio(
                wav_bytes,
                model=self._model,
                filename="stream.wav",
                **kwargs,
            )
            hypothesis = _extract_text(result)
            confidence = _extract_confidence(result)
        except Exception as exc:  # noqa: BLE001 — never kill the live session
            self._emit(
                StreamingSTTEvent(
                    kind="error",
                    text="",
                    utterance=self._utterance_index,
                    duration=len(pcm) / 2 / SAMPLE_RATE,
                )
            )
            ASCIIColors.warning(f"Streaming STT decode failed: {exc}")
            return ""

        if not hypothesis:
            return ""

        self._last_hypothesis = hypothesis
        if final:
            # Nothing can be revised once the utterance is over: the last
            # decode is the authoritative transcription.
            return hypothesis

        kind, committed, pending, previous_pending = self._stabilizer.update(hypothesis)
        if kind == "noop":
            return hypothesis

        if kind == "revision":
            self._revision_count += 1

        text = " ".join(part for part in (committed, pending) if part)
        self._emit(
            StreamingSTTEvent(
                kind=kind,
                text=text,
                committed=committed,
                pending=pending,
                previous_pending=previous_pending,
                confidence=confidence,
                utterance=self._utterance_index,
                duration=len(pcm) / 2 / SAMPLE_RATE,
                revision_count=self._revision_count,
            )
        )
        return hypothesis

    def _finalize_utterance(self, force: bool = False) -> None:
        """Final decode + ``final`` event, then resets state for the next turn.

        The utterance is over, so the *last* decode is authoritative: it is
        force-committed (no stability rounds needed — nothing can be revised
        any more) and published as the ``final`` event.
        """
        with self._lock:
            if self._finalized_utterance:
                return
            # Never emit an utterance when no speech was ever detected — even
            # on an explicit stop(): pure silence must stay silent (no decode,
            # no final event).
            if not self._has_speech:
                self._pcm_buffer.clear()
                self._undecoded_bytes = 0
                return
            pcm = bytes(self._pcm_buffer)
            self._pcm_buffer.clear()
            self._undecoded_bytes = 0
            self._has_speech = False
            self._finalized_utterance = True
        final_text = self._stabilizer.text
        if pcm:
            final_text = self._decode_window(pcm, final=True) or final_text
        if final_text:
            self._emit(
                StreamingSTTEvent(
                    kind="final",
                    text=final_text,
                    committed=final_text,
                    pending="",
                    utterance=self._utterance_index,
                    duration=len(pcm) / 2 / SAMPLE_RATE,
                    revision_count=self._revision_count,
                )
            )
            with self._lock:
                self._last_final_text = final_text
        self._utterance_index += 1
        self._revision_count = 0
        self._stabilizer.reset()


# ── One-shot helpers ───────────────────────────────────────────────────────

def transcribe_stream(
    audio_chunks: Iterable[bytes],
    stt: Any,
    *,
    language: Optional[str] = None,
    decode_interval: float = DEFAULT_DECODE_INTERVAL,
    stability_rounds: int = DEFAULT_STABILITY_ROUNDS,
    model: Optional[str] = None,
) -> Iterator[StreamingSTTEvent]:
    """Streams events from an iterable of PCM chunks (pre-recorded or piped).

    Yields the same events as :class:`StreamingSTTSession`, in order, and
    always ends with a ``final`` event. Useful for tests, for CLI pipelines and
    for transcribing a live WebSocket stream chunk by chunk.
    """
    session = StreamingSTTSession(
        stt,
        language=language,
        decode_interval=decode_interval,
        stability_rounds=stability_rounds,
        model=model,
    )
    session.start_push_mode()
    try:
        for chunk in audio_chunks:
            if chunk:
                session.feed_pcm(chunk)
        session.stop(finalize=True)
        while True:
            try:
                event = session._event_queue.get_nowait()
            except queue.Empty:
                break
            if event is not None:
                yield event
    finally:
        with contextlib.suppress(Exception):
            session.stop(finalize=False)


def stream_transcribe_file(
    audio_path: str,
    stt: Any,
    *,
    chunk_seconds: float = DEFAULT_DECODE_INTERVAL,
    **kwargs: Any,
) -> Iterator[StreamingSTTEvent]:
    """Replays a WAV file through the streaming pipeline (demo / testing)."""
    from pathlib import Path

    path = Path(audio_path)
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if channels != 1 or width != 2 or rate != SAMPLE_RATE:
        raise ValueError(
            "stream_transcribe_file expects 16 kHz mono 16-bit PCM WAV "
            f"(got {rate} Hz, {channels} ch, {width * 8}-bit)."
        )
    chunk_bytes = int(chunk_seconds * SAMPLE_RATE) * 2
    chunks = (raw[i:i + chunk_bytes] for i in range(0, len(raw), chunk_bytes))
    yield from transcribe_stream(chunks, stt, **kwargs)


def binding_supports_native_streaming(stt_binding: Any) -> bool:
    """True when the binding overrides streaming with its own engine.

    Every :class:`~lollms_client.lollms_stt_binding.LollmsSTTBinding` supports
    live transcription out of the box via the portable rolling-window layer
    (this module). The entries that ship with lollms_client are batch-only and
    answer ``False`` here; a binding that speaks a native streaming protocol
    overrides ``supports_native_streaming()`` to return ``True`` (and
    ``open_stream_session`` to serve its own session).
    """
    check = getattr(stt_binding, "supports_native_streaming", None)
    if callable(check):
        try:
            return bool(check())
        except Exception:
            return False
    return False
