
"""Buffered, parallel voice-audio engine for the simple STT→LLM→TTS demo.

This module ports the production audio architecture of ``lollms-code``'s voice
mode into the example tree:

* :class:`ContinuousAudioPlayer` keeps **one** ``sounddevice`` output stream
  open per reply and writes decoded PCM frames back-to-back, so synthesized
  chunks play gaplessly (no per-chunk device reopen, no audible gaps).
* :class:`StreamingSpeaker` runs three parallel stages — **chunker → synth →
  play** — over bounded queues so synthesis of sentence *N+1* overlaps playback
  of sentence *N*. It is abortable at any instant (barge-in) and exposes
  ``feed/finish/abort/is_busy``.
* :func:`strip_markdown_for_speech` and :func:`pop_speakable_unit` provide the
  punctuation-aware text handling that keeps spoken output natural.

The module is intentionally dependency-light: ``sounddevice``/``numpy`` are
imported lazily so importing it never fails on a headless host.
"""
from __future__ import annotations

import io
import queue
import re
import threading
import wave
from pathlib import Path
from typing import Any, Callable, Optional

from ascii_colors import ASCIIColors

# ────────────────────────────────────────────────────────────────────────────
# Markdown → speakable text
# ────────────────────────────────────────────────────────────────────────────
_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_TAG_RE = re.compile(r"<[^>]+>")
_EMPHASIS_RE = re.compile(r"(\*\*\*|\*\*|\*|___|__|_|~~|~)")
_LINE_MARKER_RE = re.compile(r"(?m)^\s{0,3}(#{1,6}\s+|>\s+|[-*+]\s+|\d+\.\s+)")
_HR_RE = re.compile(r"(?m)^\s*([-*_]\s*){3,}$")
_WS_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_MARKDOWN_UNICODE_MAP = {
    "\u2018": "'", "\u2019": "'",   # curly single quotes
    "\u201c": '"', "\u201d": '"',   # curly double quotes
    "\u2013": "-", "\u2014": "-",   # en/em dash
    "\u2026": "...",                # ellipsis
}

# Sentence-boundary detection: a terminator followed by whitespace.
_SENTENCE_SPLIT_RE = re.compile(r"[.!?…](?=\s)")
_TERMINAL_PUNCT = ".!?…"


def strip_markdown_for_speech(text: str) -> str:
    """Return ``text`` with Markdown/HTML markup removed for TTS synthesis.

    Drops fenced/inline code markers, links, images, raw tags, heading/list
    markers and emphasis, and normalizes curly quotes/dashes to ASCII so the
    synthesizer never pronounces markup artifacts.
    """
    if not text:
        return ""
    out = _FENCED_CODE_RE.sub(" ", text)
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


def pop_speakable_unit(buffer: str) -> tuple[Optional[str], str]:
    """Pull the next COMPLETE speakable sentence off ``buffer``.

    A unit is returned only when it is a full sentence (terminal punctuation
    followed by whitespace) or a complete line (``\\n``). Incomplete clauses are
    held back so the synthesizer never starts a half-spoken fragment.

    Returns ``(unit, rest)``; ``unit`` is ``None`` when no complete unit exists.
    """
    if not buffer:
        return None, ""

    candidates: list[tuple[int, int]] = []
    newline_idx = buffer.find("\n")
    if newline_idx != -1:
        candidates.append((newline_idx, newline_idx + 1))
    sentence_match = _SENTENCE_SPLIT_RE.search(buffer)
    if sentence_match is not None:
        candidates.append((sentence_match.start(), sentence_match.end()))

    if not candidates:
        return None, buffer

    head_end, rest_start = min(candidates, key=lambda c: c[0])
    head = buffer[:head_end].strip()
    rest = buffer[rest_start:]

    if not head:
        return None, rest

    if head[-1] in _TERMINAL_PUNCT or head[-1] == "\n" or len(head) >= 8:
        return head, rest
    return None, buffer


# ────────────────────────────────────────────────────────────────────────────
# Audio device helpers
# ────────────────────────────────────────────────────────────────────────────
def ensure_sounddevice():
    """Import ``sounddevice``, installing it via pipmaster if missing."""
    try:
        import sounddevice as sd  # type: ignore

        return sd
    except Exception:
        pass
    try:
        import pipmaster as pm  # type: ignore

        pm.ensure_packages(["sounddevice"])
    except Exception as exc:  # pragma: no cover - environment-specific
        raise RuntimeError(
            "Playback needs the 'sounddevice' package. Install it with "
            "`pip install sounddevice` or make sure pipmaster is available."
        ) from exc
    import sounddevice as sd  # type: ignore

    return sd


def decode_wav_to_float32(wav_bytes: bytes) -> "tuple[Any, int]":
    """Decode WAV bytes → ``(float32 mono samples, samplerate)``.

    Returns ``(None, 0)`` on any decode failure so a bad chunk can be skipped
    without killing the continuous stream.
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
        else:  # 4-byte int32/float32
            data = np.frombuffer(raw, dtype="<i4").astype("float32") / 2147483648.0
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)
        return np.ascontiguousarray(data, dtype="float32"), int(sr)
    except Exception:
        return None, 0


# ────────────────────────────────────────────────────────────────────────────
# Continuous gapless player
# ────────────────────────────────────────────────────────────────────────────
class ContinuousAudioPlayer:
    """A single persistent output stream that plays queued frames gaplessly.

    Unlike per-chunk ``sd.play`` (which restarts the device for every chunk and
    leaves audible gaps), this owns ONE output stream for the whole reply. The
    player thread writes queued PCM straight into the stream back-to-back, so
    consecutive synthesized chunks are rendered seamlessly. A samplerate change
    rebuilds the stream; ``stop_event`` cuts playback immediately (barge-in).
    """

    def __init__(self, stop_event: Optional[threading.Event] = None) -> None:
        self._stop_event = stop_event or threading.Event()
        self._q: "queue.Queue[Optional[tuple[Any, int]]]" = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name="demo-audio-play", daemon=True
        )
        self._thread.start()

    def feed(self, wav_bytes: bytes) -> None:
        """Decode a WAV chunk and enqueue it for continuous playback."""
        if self._stop_event.is_set():
            return
        samples, sr = decode_wav_to_float32(wav_bytes)
        if samples is not None and sr > 0:
            self._q.put((samples, sr))

    def close(self) -> None:
        """Signal end-of-stream and block until queued audio has played."""
        self._q.put(None)
        self._thread.join()

    def abort(self) -> None:
        """Stop playback as soon as possible (barge-in)."""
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
                    # Keep the stream open so a late chunk still plays gaplessly.
                    continue
                if item is None:
                    break
                samples, sr = item
                if self._stop_event.is_set():
                    break
                if sd is None:
                    sd = ensure_sounddevice()
                if stream is None or cur_sr != sr:
                    try:
                        if stream is not None:
                            stream.stop()
                            stream.close()
                    except Exception:
                        pass
                    stream = sd.OutputStream(
                        samplerate=sr, channels=1, dtype="float32"
                    )
                    stream.start()
                    cur_sr = sr
                try:
                    stream.write(samples)
                except Exception as exc:  # noqa: BLE001 - device-specific
                    ASCIIColors.warning(f"  ⚠  could not play audio: {exc}")
                    break
        finally:
            try:
                if stream is not None:
                    stream.stop()
                    stream.close()
            except Exception:
                pass


# ────────────────────────────────────────────────────────────────────────────
# Three-stage streaming speaker
# ────────────────────────────────────────────────────────────────────────────
class StreamingSpeaker:
    """Stream text → punctuation chunks → TTS synthesis → playback, in parallel.

    Three concurrent stages decouple generation from speech:

    * **chunker** — :meth:`feed` appends streamed text and enqueues complete
      speakable units (punctuation-aware) to the synthesis queue;
    * **synth worker** — strips Markdown, calls ``synthesize(text) -> wav_bytes``
      and pushes WAV bytes onto the playback queue (synthesis of *N+1*
      overlaps playback of *N*);
    * **playback worker** — feeds a :class:`ContinuousAudioPlayer`, so chunks
      play gaplessly; abortable via ``stop_event``.

    ``synthesize`` is an injected callable ``(text) -> bytes`` (wrapping WAV
    bytes) so the caller keeps its own binding/server-pool logic.
    """

    def __init__(
        self,
        synthesize: Callable[[str], bytes],
        *,
        play: bool = True,
        out_dir: Optional[Path] = None,
        stamp: str = "",
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        self._synthesize_fn = synthesize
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

        self._player = ContinuousAudioPlayer(stop_event=self._stop_event)
        self._chunker_thread = threading.Thread(
            target=self._chunker_run, name="demo-tts-chunk", daemon=True
        )
        self._synth_thread = threading.Thread(
            target=self._synth_run, name="demo-tts-synth", daemon=True
        )
        self._play_thread = threading.Thread(
            target=self._play_run, name="demo-tts-play", daemon=True
        )
        self._chunker_thread.start()
        self._synth_thread.start()
        self._play_thread.start()

    # ── public API ──
    def feed(self, text: str) -> None:
        """Append streamed text to the chunker queue (non-blocking)."""
        if not text or self._finished:
            return
        self._raw_q.put(text)

    def finish(self) -> None:
        """Flush the tail and block until all speech has played."""
        if self._finished:
            return
        self._finished = True
        self._raw_q.put(None)
        self._chunker_thread.join()
        self._text_q.put(None)
        self._synth_thread.join()
        self._play_thread.join()

    def abort(self) -> None:
        """Stop synthesis + playback as soon as possible (barge-in)."""
        self._finished = True
        self._stop_event.set()
        for q in (self._raw_q, self._text_q, self._audio_q):
            try:
                q.put(None)
            except Exception:
                pass

    def is_busy(self) -> bool:
        """True while any streaming stage is still running."""
        return any(
            getattr(t, "is_alive", lambda: False)()
            for t in (self._chunker_thread, self._synth_thread, self._play_thread)
        )

    # ── workers ──
    def _chunker_run(self) -> None:
        while True:
            try:
                piece = self._raw_q.get()
            except Exception:
                break
            if piece is None:
                break
            self._buffer += piece
            while True:
                unit, rest = pop_speakable_unit(self._buffer)
                if unit is None:
                    break
                self._buffer = rest
                self._text_q.put(unit)
        tail = self._buffer.strip()
        self._buffer = ""
        if tail:
            self._text_q.put(tail)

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
            audio = self._synthesize_fn(speakable)
        except Exception as exc:  # noqa: BLE001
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

    def _play_run(self) -> None:
        while True:
            try:
                audio = self._audio_q.get()
            except Exception:
                break
            if audio is None:
                break
            if self._play and not self._stop_event.is_set():
                self._player.feed(audio)
        try:
            if self._play and not self._stop_event.is_set():
                self._player.close()
            else:
                self._player.abort()
        except Exception:
            pass
