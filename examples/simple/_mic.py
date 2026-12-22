
"""Microphone capture helper for the simple STT examples.

Records from the default input device to a 16 kHz mono 16-bit PCM WAV file
(audio.cpp ASR's required format). ``sounddevice`` is installed on demand via
pipmaster, so no manual setup is needed.

Public API:
    record_to_wav(seconds: float | None = 6.0, samplerate: int = 16000) -> Path

Recording modes:
    * ``seconds`` is a positive number → fixed-length capture (legacy behaviour).
    * ``seconds`` is ``None`` → record until the user presses Enter.
    * ``auto_stop=True`` → **voice-activity** capture: waits for speech onset,
      then stops automatically after ``silence_seconds`` of trailing silence,
      capped at ``max_seconds`` for safety.
"""
from __future__ import annotations

import math
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Optional

SAMPLERATE = 16000
CHANNELS = 1
CHUNK_MS = 30          # analysis frame (audio callback block)
SAMPLE_WIDTH = 2       # int16


def _ensure_sounddevice():
    """Imports sounddevice, installing the wheel via pipmaster if missing."""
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
            "Microphone capture needs the 'sounddevice' package. Install it with "
            "`pip install sounddevice` or make sure pipmaster is available."
        ) from exc
    try:
        import sounddevice  # type: ignore

        return sounddevice
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Could not import sounddevice after installing: {exc}") from exc


def _rms_int16(chunk: bytes) -> float:
    """Root-mean-square amplitude of a little-endian int16 PCM chunk (0..32767)."""
    if not chunk:
        return 0.0
    # Cheap RMS via struct-free math on memoryview.
    total = 0
    n = len(chunk) // 2
    if n == 0:
        return 0.0
    for i in range(0, n * 2, 2):
        # signed little-endian 16-bit
        v = chunk[i] | (chunk[i + 1] << 8)
        if v >= 0x8000:
            v -= 0x10000
        total += v * v
    return math.sqrt(total / n)


def _write_wav(path: Path, frames: list[bytes], samplerate: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)  # int16
        wf.setframerate(samplerate)
        wf.writeframes(b"".join(frames))


def record_to_wav(
    seconds: Optional[float] = 6.0,
    samplerate: int = SAMPLERATE,
    *,
    auto_stop: bool = False,
    silence_seconds: float = 1.2,
    min_seconds: float = 0.4,
    max_seconds: float = 30.0,
    vad_threshold: float = 350.0,
) -> Path:
    """Records from the default microphone to a 16 kHz mono WAV.

    Args:
        seconds: Fixed recording length in seconds. ``None`` records until the
            user presses Enter (interactive). Ignored when ``auto_stop``.
        samplerate: Output sample rate (default 16000 Hz, ``audio.cpp`` ASR).
        auto_stop: Enable voice-activity mode — begin recording on speech onset
            and stop after trailing silence.
        silence_seconds: Trailing silence required to end a ``auto_stop`` turn.
        min_seconds: Minimum speech duration before silence can end the turn.
        max_seconds: Hard cap for ``auto_stop`` (safety against noise floors).
        vad_threshold: RMS amplitude (int16) above which a frame counts as
            speech. 350 ≈ −39 dBFS, a conservative default for a quiet room.

    Returns:
        Path to the temporary WAV file containing the recording.
    """
    sd = _ensure_sounddevice()

    if auto_stop:
        return _record_vad(
            sd,
            samplerate=samplerate,
            silence_seconds=silence_seconds,
            min_seconds=min_seconds,
            max_seconds=max_seconds,
            vad_threshold=vad_threshold,
        )

    frames: list[bytes] = []

    def _callback(indata, _frames, _time_info, _status):  # noqa: ANN001
        frames.append(bytes(indata))

    stop_event = threading.Event()

    def _wait_enter():
        try:
            input("  Press Enter to stop recording...\n")
        except Exception:
            pass
        stop_event.set()

    fd = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    out_path = Path(fd.name)
    fd.close()

    started = time.perf_counter()
    with sd.InputStream(
        samplerate=samplerate,
        channels=CHANNELS,
        dtype="int16",
        callback=_callback,
    ):
        if seconds is None:
            threading.Thread(target=_wait_enter, daemon=True).start()
            stop_event.wait()
        else:
            time.sleep(float(seconds))
    elapsed = time.perf_counter() - started

    _write_wav(out_path, frames, samplerate)
    print(f"  Recorded {elapsed:.1f}s to {out_path.name}")
    return out_path


def _record_vad(
    sd,
    *,
    samplerate: int,
    silence_seconds: float,
    min_seconds: float,
    max_seconds: float,
    vad_threshold: float,
) -> Path:
    """Voice-activity recording: start on speech, stop on trailing silence."""
    fd = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    out_path = Path(fd.name)
    fd.close()

    frames: list[bytes] = []
    speech_frames: list[bytes] = []      # pre-roll buffered until onset confirmed
    state = {"speaking": False, "stop": False}
    start_time = time.perf_counter()
    onset_time: Optional[float] = None
    last_speech_time: Optional[float] = None
    last_noise_log = 0.0
    peak_rms = 0.0
    silenced_printed = False

    def _callback(indata, _frames, _time_info, _status):  # noqa: ANN001
        nonlocal onset_time, last_speech_time, last_noise_log, peak_rms, silenced_printed
        chunk = bytes(indata)
        rms = _rms_int16(chunk)
        if rms > peak_rms:
            peak_rms = rms
        now = time.perf_counter()
        elapsed = now - start_time

        is_speech = rms >= vad_threshold

        if not state["speaking"]:
            # Keep a short rolling pre-roll so the first syllable isn't clipped.
            speech_frames.append(chunk)
            if len(speech_frames) > 8:  # ~240 ms pre-roll at 30 ms chunks
                speech_frames.pop(0)
            if is_speech:
                state["speaking"] = True
                onset_time = now
                last_speech_time = now
                frames.extend(speech_frames)
                speech_frames.clear()
                print("  🎙  speech detected…", end="", flush=True)
            elif now - last_noise_log > 2.0:
                last_noise_log = now
                sys.stdout.write(".")
                sys.stdout.flush()
            if elapsed >= max_seconds:
                state["stop"] = True
            return

        # Already speaking: append and track trailing silence.
        frames.append(chunk)
        if is_speech:
            last_speech_time = now
        else:
            silence_for = now - (last_speech_time or now)
            if silence_for >= silence_seconds and (now - (onset_time or now)) >= min_seconds:
                state["stop"] = True

        if elapsed >= max_seconds:
            state["stop"] = True

    block = int(samplerate * CHUNK_MS / 1000)
    with sd.InputStream(
        samplerate=samplerate,
        channels=CHANNELS,
        dtype="int16",
        blocksize=block,
        callback=_callback,
    ):
        print("  🎤 Listening...", end="", flush=True)
        while not state["stop"]:
            time.sleep(0.02)

    elapsed = time.perf_counter() - start_time
    if state["speaking"]:
        print(" stopped.")
    else:
        print(" (no speech detected)")
        # Even without speech, keep whatever was captured (silence) so the
        # pipeline can report "didn't catch that".
        frames = speech_frames

    _write_wav(out_path, frames, samplerate)

    if state["speaking"] and onset_time is not None:
        speech_dur = (last_speech_time or time.perf_counter()) - onset_time
        print(
            f"  Recorded {speech_dur:.1f}s of speech "
            f"({elapsed:.1f}s total, peak RMS {peak_rms:.0f}) to {out_path.name}"
        )
    else:
        print(f"  Recorded {elapsed:.1f}s (silent, peak RMS {peak_rms:.0f}) to {out_path.name}")
    return out_path
