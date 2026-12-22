
"""Voice assistant demo: Speech → LLM → Speech (STT → LLM → TTS).

A conversational loop that feels like a real voice assistant:

  1. shows a startup HUD (which bindings / models are in use);
  2. prompts "you can talk now" and records your speech from the microphone;
  3. transcribes it (STT), asks the LLM for a reply, speaks it back (TTS);
  4. repeats until you say a stop word ("stop", "quit", "exit", "goodbye", …)
     or press Ctrl-C.

The noisy engine/CLI chatter is suppressed so the conversation reads cleanly.

Usage:
    python examples/simple/simple_stt_llm_tts_demo.py --mic
    python examples/simple/simple_stt_llm_tts_demo.py --mic --mic-seconds 0   # Enter to stop each turn
    python examples/simple/simple_stt_llm_tts_demo.py --mic --voice af_heart
    python examples/simple/simple_stt_llm_tts_demo.py --audio question.wav    # one-shot file mode

All three bindings come from your saved lollms_client configuration
(`~/.lollms/config.yaml`, a project-local `.lollms_code/config.yaml`, or
`$LOLLMS_CONFIG_FILE`). Configure an LLM + STT + TTS binding with the wizard
once if you have not already:

    python -m lollms_client.lollms_config.cli
"""
from __future__ import annotations

import argparse
import contextlib
import io
import queue
import re
import sys
import threading
_DEBUG = bool(__import__('os').environ.get('LOLLMS_AUDIO_DEBUG'))


def _dbg(msg: str) -> None:
    """Gated diagnostic trace (set LOLLMS_AUDIO_DEBUG=1 to enable)."""
    if _DEBUG:
        sys.stderr.write(f'[LOLLMS_DEBUG] {msg}\n')
        sys.stderr.flush()

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ascii_colors import ASCIIColors

from lollms_client.lollms_config_cli_env import get_client_from_env

# Words that end the conversation loop (matched as whole words, case-insensitive).
STOP_WORDS = ("stop", "quit", "exit", "goodbye", "bye", "shut down", "shut up", "stop listening")

# Hesitation / filler words that alone do NOT constitute a request to the LLM.
# If a transcript contains only these (after stripping punctuation), the demo
# waits for the user to keep talking instead of asking the assistant to reply.
FILLER_WORDS = ("um", "umm", "uh", "uhh", "hmm", "hm", "er", "erm", "ah", "eh",
                "mm", "mmm", "like", "you know", "well", "so", "okay", "ok")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Conversational Speech → LLM → Speech voice assistant.",
    )
    parser.add_argument("--audio", default=None,
                        help="One-shot mode: transcribe this audio file instead of the mic.")
    parser.add_argument("--mic", action="store_true",
                        help="Conversational mode: talk into the microphone until you say a stop word.")
    parser.add_argument("--mic-seconds", type=float, default=15.0,
                        help="Hard cap on a turn's recording, in seconds (auto-stops on silence).")
    parser.add_argument("--fixed-seconds", type=float, default=None,
                        help="Legacy fixed-length recording (disables VAD). 0 = Enter to stop.")
    parser.add_argument("--silence-seconds", type=float, default=1.2,
                        help="Trailing silence that ends a VAD turn.")
    parser.add_argument("--min-seconds", type=float, default=0.4,
                        help="Minimum speech duration before silence can end a turn.")
    parser.add_argument("--vad-threshold", type=float, default=350.0,
                        help="RMS amplitude above which a frame counts as speech (~350 = quiet room).")
    parser.add_argument("--pause-seconds", type=float, default=0.35,
                        help="Micro-pause that triggers an early speculative transcription.")
    parser.add_argument("--onset-ms", type=int, default=90,
                        help="Continuous speech (ms) needed to confirm speech onset (false-positive guard).")
    parser.add_argument("--min-speech-ms", type=int, default=220,
                        help="Minimum speech (ms) for an utterance to count as a turn (blip guard).")
    parser.add_argument("--no-barge-in", dest="barge_in", action="store_false",
                        help="Do NOT listen for barge-in (talking over the assistant) while it speaks.")
    parser.add_argument("--barge-in", dest="barge_in", action="store_true",
                        help="Keep listening while the assistant speaks; talking over it interrupts it (default).")
    parser.add_argument("--barge-in-vad", type=float, default=None,
                        help="RMS needed (while the assistant speaks) to ARM a barge-in. "
                             "Defaults to 2.6 x --vad-threshold so playback echo doesn't self-interrupt.")
    parser.add_argument("--barge-in-min-ms", type=int, default=280,
                        help="Sustained loud speech (ms) required before a barge-in cuts the reply.")
    parser.set_defaults(barge_in=True)
    parser.add_argument("--stats", action="store_true", default=True,
                        help="Print a per-stage timing summary at the end of the session.")
    parser.add_argument("--tts-chunk-timeout", type=float, default=30.0,
                        help="Per-chunk TTS HTTP timeout (seconds); a hung chunk fails fast.")
    parser.add_argument("--tts-worker-timeout", type=float, default=30.0,
                        help="Seconds to wait for the streaming TTS worker before moving on.")
    parser.add_argument("--no-stats", dest="stats", action="store_false",
                        help="Do not print the timing summary.")
    parser.add_argument("--no-stream", dest="stream", action="store_false",
                        help="Disable streaming: wait for the full reply, then synthesize once.")
    parser.add_argument("--stream", dest="stream", action="store_true",
                        help="Stream the LLM reply and speak sentence-by-sentence (default).")
    parser.set_defaults(stream=True)
    parser.add_argument("--system", default="You are a concise, friendly voice assistant. "
                                            "Answer in one or two short sentences.",
                        help="System prompt for the LLM.")
    parser.add_argument("--prompt-template", default="The user said: {transcript}\nReply briefly.",
                        help="Prompt template sent to the LLM (uses {transcript}).")
    parser.add_argument("--voice", default=None, help="Optional TTS voice id.")
    parser.add_argument("--out", default="output/reply.wav",
                        help="Output WAV path for the spoken reply (default: output/, git-ignored).")
    parser.add_argument("--stt-model", default=None, help="Optional STT model override.")
    parser.add_argument("--tts-model", default=None, help="Optional TTS model override.")
    parser.add_argument("--no-server", dest="use_server", action="store_false",
                        help="Do not use persistent audio.cpp servers (spawn a CLI per request).")
    parser.add_argument("--server", dest="use_server", action="store_true",
                        help="Keep persistent audio.cpp STT/TTS servers (models loaded once; default).")
    parser.set_defaults(use_server=True)
    parser.add_argument("--no-play", dest="play", action="store_false",
                        help="Do NOT play the synthesized reply; only save the WAV.")
    parser.add_argument("--play", dest="play", action="store_true",
                        help="Play the synthesized reply through the speakers (default).")
    parser.set_defaults(play=True)
    return parser.parse_args(argv)


# ── Silent pipeline helpers ──────────────────────────────────────────────────

@contextlib.contextmanager
def _suppressed():
    """Silences engine/CLI chatter on stdout during a stage."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


def _require(obj, name: str, hint: str):
    if obj is None:
        raise RuntimeError(
            f"No {name} binding is configured. Run the wizard ({hint}) to add one, then retry."
        )
    return obj


def _extract_audio_bytes(audio: Any) -> bytes:
    if isinstance(audio, (bytes, bytearray)):
        return bytes(audio)
    for attr in ("audio", "audio_data"):
        val = getattr(audio, attr, None)
        if isinstance(val, (bytes, bytearray)):
            return bytes(val)
    raise RuntimeError(f"TTS binding returned an unexpected payload type: {type(audio).__name__}")


_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
_MIN_CHUNK_CHARS = 8         # don't synthesize tiny fragments (e.g. a lone "Hi!")
_MAX_CHUNK_CHARS = 320       # force a split on long run-on sentences





def _split_sentences(
pending: str, flush: bool = False) -> tuple[List[str], str]:
    """Splits ``pending`` into speakable sentence chunks, returning (chunks, rest).

    Sentence boundaries are ``. ! ? …`` followed by whitespace. A fragment shorter
    than ``_MIN_CHUNK_CHARS`` is *held* (not emitted) until more text arrives, so
    TTS never gets a tiny "Hi" blob. Run-on fragments longer than
    ``_MAX_CHUNK_CHARS`` are force-split on a word boundary so TTS can start early.

    On ``flush=True`` whatever is left (the remainder + any held fragment) is
    emitted as the final chunk (used at end-of-stream).

    Never loops: each iteration consumes at least one sentence boundary.
    """
    chunks: List[str] = []
    rest = pending.strip()
    if not rest:
        return [], ""

    held = ""  # too-short fragment waiting to be merged with the next one
    searched_from = 0
    while True:
        m = _SENTENCE_END.search(rest, searched_from)
        if not m:
            break
        head = rest[:m.start()].strip()
        rest = rest[m.end():].lstrip()
        searched_from = 0  # rest was reassigned — search from its start
        if not head:
            continue
        candidate = (held + " " + head).strip() if held else head
        if len(candidate) >= _MIN_CHUNK_CHARS:
            chunks.append(candidate)
            held = ""
        else:
            held = candidate

    # Combine any held short fragment with what is still pending.
    tail = (held + " " + rest).strip() if held else rest

    # Force-split a long run-on fragment so TTS starts before the next period.
    while len(tail) > _MAX_CHUNK_CHARS:
        cut = tail.rfind(" ", 0, _MAX_CHUNK_CHARS)
        if cut <= 0:
            cut = _MAX_CHUNK_CHARS
        chunks.append(tail[:cut].strip())
        tail = tail[cut:].lstrip()

    if flush:
        if tail:
            chunks.append(tail)
        tail = ""
    return [c for c in chunks if c], tail


_SKIP_MSG_TYPES = None


def _skip_msg_types():
    """MSG_TYPE values that are NOT answer text (thoughts, tools, …)."""
    global _SKIP_MSG_TYPES
    if _SKIP_MSG_TYPES is None:
        from lollms_client.lollms_types import MSG_TYPE

        _SKIP_MSG_TYPES = {
            MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK,
            MSG_TYPE.MSG_TYPE_THOUGHT_CONTENT,
            MSG_TYPE.MSG_TYPE_REASONING,
            MSG_TYPE.MSG_TYPE_TOOL_CALL,
            MSG_TYPE.MSG_TYPE_TOOL_OUTPUT,
            MSG_TYPE.MSG_TYPE_TOOL_START,
            MSG_TYPE.MSG_TYPE_TOOL_END,
        }
    return _SKIP_MSG_TYPES


def _iter_reply_stream(client, system: str, prompt: str):
    """Yields the LLM answer as text chunks, streaming via the binding.

    Uses ``client.llm.generate_text(prompt, system_prompt=…, stream=True,
    streaming_callback=…)`` — the binding-level streaming API whose callback is
    ``cb(chunk_text, MSG_TYPE)`` — and ignores reasoning / tool events. Falls
    back to a one-shot ``generate`` if the binding cannot stream.
    """
    llm = getattr(client, "llm", None)
    if llm is None:
        yield from _fallback_reply(client, system, prompt)
        return

    pieces: List[str] = []
    skip = _skip_msg_types()

    def _cb(chunk, msg_type=None, *_a, **_kw):
        if not isinstance(chunk, str) or not chunk:
            return
        if msg_type is not None and msg_type in skip:
            return
        pieces.append(chunk)

    try:
        llm.generate_text(
            prompt,
            system_prompt=system,
            stream=True,
            streaming_callback=_cb,
        )
    except TypeError:
        # Binding signature doesn't accept streaming → one-shot fallback.
        yield from _fallback_reply(client, system, prompt)
        return
    except Exception:
        yield from _fallback_reply(client, system, prompt)
        return

    if not pieces:
        # Streamed nothing (e.g. binding ignored stream=True) → retry one-shot.
        yield from _fallback_reply(client, system, prompt)
        return
    for piece in pieces:
        yield piece


def _fallback_reply(client, system: str, prompt: str):
    """Non-streaming reply path (used when streaming is unavailable)."""
    llm = getattr(client, "llm", None)
    gen = getattr(llm, "generate_text", None) or getattr(client, "generate", None)
    if gen is None:
        raise RuntimeError("No LLM binding available to generate a reply.")
    try:
        result = gen(prompt, system_prompt=system)
    except TypeError:
        result = gen(f"{system}\n\n{prompt}")
    text = ""
    if isinstance(result, str):
        text = result
    elif isinstance(result, dict):
        for key in ("ai_message", "content", "text", "answer"):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                text = val
                break
    else:
        for attr in ("ai_message", "content", "text"):
            val = getattr(result, attr, None)
            if isinstance(val, str) and val.strip():
                text = val
                break
        if not text:
            text = str(result)
    yield text.strip()


def _generate_reply(client, system: str, prompt: str) -> str:
    """Runs one LLM turn and returns the full reply text (non-streaming)."""
    return "".join(_fallback_reply(client, system, prompt)).strip()


def _start_server_pool(stt, tts):
    """Starts persistent audio.cpp STT/TTS servers; returns None on failure."""
    try:
        from _audio_servers import ServerPool

        pool = ServerPool(tts_binding=tts, stt_binding=stt)
        pool.start()
        return pool
    except Exception as exc:  # noqa: BLE001 - fall back to per-request CLI
        ASCIIColors.warning(
            f"  ⚠  could not start persistent audio servers ({exc}); "
            "falling back to per-request CLI."
        )
        return None


def _is_stop(text: str) -> bool:
    low = text.lower()
    return any(re.search(rf"\b{re.escape(w)}\b", low) for w in STOP_WORDS)


def _is_echo_of(text: str, reply: str) -> bool:
    """True when ``text`` looks like the assistant's own reply bleeding back."""
    if not text or not reply:
        return False
    norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum() or ch == " ").strip()
    t, r = norm(text), norm(reply)
    if not t or not r:
        return False
    return t in r


def _is_filler(text: str) -> bool:
    """True when ``text`` is only hesitation filler (no real content).

    Strips punctuation and filler tokens; if nothing meaningful remains, the
    utterance is just "um", "uh", "you know", … and should NOT trigger an LLM
    reply — the user is still gathering their thought.
    """
    if not text:
        return True
    # Remove fillers (longest phrases first) and punctuation.
    cleaned = text.lower()
    for w in sorted(FILLER_WORDS, key=len, reverse=True):
        cleaned = re.sub(rf"\b{re.escape(w)}\b", " ", cleaned)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned == ""


# Words that almost always *continue* a sentence — a transcript ending on one of
# them is mid-thought ("I need to", "the weather is"), so we wait for more speech
# instead of firing the LLM early.
_DANGLING_WORDS = frozenset({
    "a", "an", "the", "to", "and", "or", "but", "because", "cause", "so", "that",
    "of", "for", "with", "without", "in", "on", "at", "by", "from", "into", "about",
    "as", "if", "when", "while", "than", "then", "than", "my", "your", "his", "her",
    "its", "our", "their", "this", "these", "those", "some", "any", "is", "are",
    "was", "were", "be", "am", "can", "could", "will", "would", "should", "shall",
    "may", "might", "must", "have", "has", "had", "do", "does", "did", "i", "we",
    "you", "they", "he", "she", "it", "not", "no", "very", "really", "just", "like",
})


def _is_incomplete(text: str) -> bool:
    """True when ``text`` looks like an unfinished sentence (mid-thought).

    A transcript that ends on a conjunction/preposition/article/auxiliary word
    ("I need to", "the weather is", "can you") is almost certainly incomplete:
    the user paused but has not finished. We do not send it to the LLM.
    """
    if not text:
        return True
    words = re.findall(r"[A-Za-z']+", text.lower())
    if not words:
        return False
    # An explicit sentence terminator means the user closed the thought.
    if text.rstrip().endswith((".", "!", "?", "…")):
        # Unless it ends in a dangling word followed by that punctuation, e.g.
        # "I need to." — treat the trailing word as the deciding factor.
        pass
    return words[-1] in _DANGLING_WORDS


def _model_label(binding) -> str:
    return getattr(binding, "model_name", None) or getattr(binding, "default_model", None) or "default"


def _print_hud(client, stt, tts, pool=None) -> None:
    llm = getattr(client, "llm", None)
    srv = "persistent servers" if pool is not None else "per-request CLI"
    rows = [
        ("LLM", type(llm).__name__ if llm else "(none)", _model_label(llm) if llm else "-"),
        ("STT", type(stt).__name__, _model_label(stt)),
        ("TTS", type(tts).__name__, _model_label(tts)),
    ]
    if pool is not None:
        # Show the service-sharing result: did we attach to an already-running
        # shared daemon (reused) or spawn a fresh one? (per role + shared port)
        def _role(srv_obj):
            if srv_obj is None:
                return "off"
            return f"{srv_obj.status} :{srv_obj.port}"
        rows.append(("Engine", srv, f"TTS {_role(pool.tts)}, STT {_role(pool.stt)}"))
    else:
        rows.append(("Engine", srv, "reloaded each turn"))

    bar = "─" * 58
    print(f"\n┌{bar}┐")
    print(f"│  {'VOICE ASSISTANT'.ljust(len(bar) - 3)}│")
    print(f"├{bar}┤")
    for role, cls, model in rows:
        line = f"{role:<4}: {cls}  ({model})"
        print(f"│  {line[:len(bar) - 4].ljust(len(bar) - 3)}│")
    print(f"└{bar}┘")


def _play_wav(path: Path, stop_event: Optional[threading.Event] = None) -> None:
    """Plays a WAV through the default speakers.

    Tries ``sounddevice``/numpy first, then falls back to the OS player
    (``winsound`` on Windows). Raises on failure so the caller can report it
    instead of silently producing 'text only'.

    If ``stop_event`` is provided, playback is aborted as soon as it is set
    (barge-in): the poll loop checks the event and calls ``sd.stop()``.
    """
    import wave

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    last_exc: Exception | None = None

    # 1. Preferred: sounddevice + numpy (normalises any sample width to int16).
    try:
        import numpy as np
        import sounddevice as sd

        if width == 2:
            data = np.frombuffer(raw, dtype=np.int16).reshape(-1, ch)
        elif width == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128).reshape(-1, ch)
        elif width == 4:
            data = (np.frombuffer(raw, dtype=np.int32) >> 16).astype(np.int16).reshape(-1, ch)
        else:
            raise ValueError(f"unsupported sample width: {width} bytes")
        sd.play(data, samplerate=sr)
        if stop_event is None:
            sd.wait()
            return
        # Poll so a barge-in can cut playback short. ``get_stream()`` can be
        # None once playback finishes and the stream is released — guard it so
        # we don't raise and wrongly fall through to the winsound fallback
        # (which would replay the clip a second time).
        while True:
            if stop_event.is_set():
                sd.stop()
                return
            stream = sd.get_stream()
            if stream is None or not getattr(stream, "active", False):
                return
            time.sleep(0.02)
    except Exception as sd_exc:  # noqa: BLE001 - try the OS fallback
        last_exc = sd_exc

    # 2. Fallback: platform-native playback (Windows winsound, no deps).
    try:
        if sys.platform.startswith("win"):
            import winsound

            if stop_event is None:
                winsound.PlaySound(str(path), winsound.SND_FILENAME)
                return
            # winsound blocks; run it on a helper thread and poll the event.
            done = threading.Event()

            def _blip():
                try:
                    winsound.PlaySound(str(path), winsound.SND_FILENAME)
                finally:
                    done.set()

            threading.Thread(target=_blip, daemon=True).start()
            while not done.is_set():
                if stop_event.is_set():
                    try:
                        winsound.PlaySound(None, winsound.SND_PURGE)
                    except Exception:
                        pass
                    return
                time.sleep(0.02)
            return
    except Exception as win_exc:  # noqa: BLE001
        last_exc = win_exc

    raise RuntimeError(
        "Could not play the reply audio. Install 'sounddevice' (pip install sounddevice) "
        f"or play the saved WAV manually: {path}"
    ) from last_exc
def _ts_kwargs(args) -> Dict[str, Any]:
    kw: Dict[str, Any] = {}
    if args.voice:
        kw["voice"] = args.voice
    if args.tts_model:
        kw["model"] = args.tts_model
    return kw


def _concat_wavs(parts: List[bytes], out_path: Path) -> bytes:
    """Concatenates same-format WAV byte blobs into one WAV file."""
    import wave

    if not parts:
        return b""
    if len(parts) == 1:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(parts[0])
        return parts[0]

    first = io.BytesIO(parts[0])
    with wave.open(first, "rb") as wf0:
        params = wf0.getparams()
    frames_all: List[bytes] = []
    for blob in parts:
        with wave.open(io.BytesIO(blob), "rb") as wf:
            if wf.getparams()[:4] != params[:4]:
                # Format drift between chunks — keep the first chunk's params but
                # still append its frames (best-effort).
                pass
            frames_all.append(wf.readframes(wf.getnframes()))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as outw:
        outw.setnchannels(params.nchannels)
        outw.setsampwidth(params.sampwidth)
        outw.setframerate(params.framerate)
        outw.writeframes(b"".join(frames_all))
    data = buf.getvalue()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return data


def _tts_once(client, args, text: str, pool=None) -> bytes:
    """Synthesizes ``text`` to WAV bytes via the server pool or the binding."""
    if pool is not None and pool.tts is not None:
        # Per-chunk HTTP timeout: a slow/hung chunk must fail fast so the
        # streaming worker can't wedge the whole turn (and leave the shared
        # daemon busy for the next one).
        return pool.tts.speech(text, voice=args.voice, timeout=args.tts_chunk_timeout)
    audio = client.generate_audio(text, **_ts_kwargs(args))
    return _extract_audio_bytes(audio)


def _speak_streaming(client, args, prompt: str, out_path: Path,
                     timings: Dict[str, float], pool=None,
                     interrupt_event: Optional[threading.Event] = None) -> str:
    """Streams the LLM reply and speaks it sentence-by-sentence as it arrives.

    The streaming callback splits incoming tokens into sentences and pushes each
    complete sentence onto a TTS queue *during* generation (true incremental).
    A worker thread synthesizes and plays chunks in order, so speech starts long
    before the full reply is finished. Returns the full reply text.

    If ``interrupt_event`` is set (the user started talking over the assistant),
    synthesis/playback stops and the remaining queued chunks are dropped.
    """
    tts_q: "queue.Queue[Optional[Any]]" = queue.Queue()
    _interrupted = interrupt_event or threading.Event()

    def _tts_worker():
        while True:
            item = tts_q.get()
            if item is None:
                tts_q.task_done()
                return
            if _interrupted.is_set():
                tts_q.task_done()
                continue
            text, on_audio = item
            t0 = time.perf_counter()
            try:
                with _suppressed():
                    blob = _tts_once(client, args, text, pool=pool)
                timings["tts"] = timings.get("tts", 0.0) + (time.perf_counter() - t0)
                on_audio(blob)
            except Exception as exc:  # noqa: BLE001
                ASCIIColors.warning(f"  ⚠  TTS failed for a chunk: {exc}")
            tts_q.task_done()


    audio_parts: List[bytes] = []

    def _on_audio(blob: bytes):
        audio_parts.append(blob)
        if not args.play or _interrupted.is_set():
            return
        t0 = time.perf_counter()
        try:
            tmp = out_path.with_suffix(f".part{len(audio_parts)}.wav")
            tmp.write_bytes(blob)
            _play_wav(tmp, stop_event=_interrupted)
            tmp.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001
            ASCIIColors.warning(f"  ⚠  could not play reply chunk: {exc}")
        timings["play"] = timings.get("play", 0.0) + (time.perf_counter() - t0)

    worker = threading.Thread(target=_tts_worker, daemon=True)
    worker.start()


    pieces: List[str] = []
    state = {"pending": "", "printed": False}
    # The LLM call runs inside ``_suppressed()`` (redirect_stdout), so streaming
    # tokens arrive while stdout is captured. Echo the reply text to the REAL
    # terminal handle captured here, so it is visible while being spoken.
    real_stdout = sys.stdout


    def _enqueue(chunks: List[str]):
        for c in chunks:
            tts_q.put((c, _on_audio))

    def _on_token(token: str):
        pieces.append(token)
        # Echo the reply text live as it streams in, so the user sees the
        # answer while it is being spoken (not only afterwards).
        if not state["printed"]:
            state["printed"] = True
            real_stdout.write("\n  🤖 AI : ")
        real_stdout.write(token)
        real_stdout.flush()

        state["pending"] += token
        chunks, state["pending"] = _split_sentences(state["pending"], flush=False)
        if chunks:
            _enqueue(chunks)


    t_llm0 = time.perf_counter()
    llm = getattr(client, "llm", None)
    streamed = False
    if llm is not None:
        skip = _skip_msg_types()

        def _cb(chunk, msg_type=None, *_a, **_kw):
            if not isinstance(chunk, str) or not chunk:
                return
            if msg_type is not None and msg_type in skip:
                return
            _on_token(chunk)

        _dbg(f"turn: llm.generate_text start (threads={threading.active_count()})")
        try:
            with _suppressed():
                llm.generate_text(prompt, system_prompt=args.system, stream=True,
                                  streaming_callback=_cb)
            streamed = bool(pieces)
        except Exception as exc:  # noqa: BLE001
            streamed = False
            _dbg(f"turn: llm.generate_text raised: {exc!r}")
        _dbg(f"turn: llm.generate_text done streamed={streamed} tokens={len(pieces)}")


    if not streamed:
        # No streaming available → one-shot reply, then split & speak it.
        with _suppressed():
            reply_text = _generate_reply(client, args.system, prompt)
        if reply_text:
            _on_token(reply_text)
    # Flush the trailing fragment.
    tail_chunks, state["pending"] = _split_sentences(state["pending"], flush=True)
    if tail_chunks:
        _enqueue(tail_chunks)

    tts_q.put(None)
    # Bounded join: if a TTS worker wedged (hung server call), don't block the
    # whole conversation forever — give up after a generous grace period and
    # let the daemon thread die on its own. This prevents per-turn hangs from
    # accumulating into a frozen, memory-growing session.
    _dbg(f"turn: joining tts worker (threads={threading.active_count()})")
    # Watchdog: if the join takes an abnormal amount of time, dump every
    # thread's stack to stderr so a hang's exact blocking call is visible.
    def _dump_stacks():
        time.sleep(min(20.0, max(5.0, args.tts_worker_timeout / 2)))
        if worker.is_alive():
            import traceback
            sys.stderr.write("[LOLLMS_DEBUG] WATCHDOG: worker still alive — thread stacks:\n")
            for tid, frame in sys._current_frames().items():
                sys.stderr.write(f"--- thread {tid} ---\n")
                sys.stderr.write("".join(traceback.format_stack(frame)))
            sys.stderr.flush()

    threading.Thread(target=_dump_stacks, daemon=True).start()
    worker.join(timeout=args.tts_worker_timeout)
    _dbg(f"turn: tts worker joined={not worker.is_alive()}")
    if worker.is_alive():
        ASCIIColors.warning(
            f"  ⚠  TTS worker still busy after {args.tts_worker_timeout:.0f}s — "
            "moving on (the shared daemon may be slow to load the model)."
        )
        _interrupted.set()
    timings["llm"] = time.perf_counter() - t_llm0


    reply = "".join(pieces).strip()

    if audio_parts:
        _concat_wavs(audio_parts, out_path)
    return reply


_LAST_REPLY = ['']  # last assistant reply text (echo guard)


def _reply_turn(client, args, prompt: str, out_path: Path, pool=None,
                interrupt_event: Optional[threading.Event] = None, mic=None) -> Dict[str, float]:
    """Gets the LLM reply for ``prompt`` and speaks it (streaming or not).

    Returns a timings dict (``llm``/``tts``/``play``). While the assistant is
    speaking the live mic is put into *barge-in* mode (if enabled) so the user
    can talk over it and cut the reply short.
    """
    timings: Dict[str, float] = {}
    # A previous turn's barge-in must not poison this reply: clear any stale
    # interrupt flag before we start generating / speaking.
    if interrupt_event is not None:
        interrupt_event.clear()
    barge_on = bool(getattr(args, "barge_in", True)) and mic is not None
    if barge_on:
        mic.listening_for_barge_in = True
    try:
        if args.stream and args.play:
            reply = _speak_streaming(
                client, args, prompt, out_path, timings, pool=pool,
                interrupt_event=interrupt_event,
            )
            _LAST_REPLY[0] = reply or ''
            sys.stdout.write("\n")
            sys.stdout.flush()
            if not reply:
                ASCIIColors.warning("  (the assistant had nothing to say)")
        else:
            t0 = time.perf_counter()
            with _suppressed():
                reply = _generate_reply(client, args.system, prompt)
            _LAST_REPLY[0] = reply or ''
            timings["llm"] = time.perf_counter() - t0
            if reply:
                print(f"  🤖 AI : {reply}")
                t0 = time.perf_counter()
                with _suppressed():
                    if pool is not None and pool.tts is not None:
                        audio_bytes = pool.tts.speech(reply, voice=args.voice)
                    else:
                        audio = client.generate_audio(reply, **_ts_kwargs(args))
                        audio_bytes = _extract_audio_bytes(audio)
                timings["tts"] = time.perf_counter() - t0
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(audio_bytes)
                if args.play:
                    t0 = time.perf_counter()
                    try:
                        _play_wav(out_path, stop_event=interrupt_event)
                    except Exception as exc:  # noqa: BLE001
                        ASCIIColors.warning(f"  ⚠  could not play reply audio: {exc}")
                    timings["play"] = time.perf_counter() - t0
            else:
                ASCIIColors.warning("  (the assistant had nothing to say)")
    finally:
        if barge_on:
            mic.listening_for_barge_in = False
    return timings


def _process_turn(client, args, audio_path: Path, out_path: Path, pool=None):
    """Transcribes ``audio_path``, gets an LLM reply, speaks and saves it.

    Returns ``(transcript, timings)``. The transcript lets the caller check
    for a stop word; ``timings`` holds per-stage durations for the stats table.
    """
    stt_kwargs: Dict[str, Any] = {}
    if args.stt_model:
        stt_kwargs["model"] = args.stt_model

    timings: Dict[str, float] = {}
    t0 = time.perf_counter()
    with _suppressed():
        if pool is not None and pool.stt is not None:
            transcript = pool.stt.transcribe(audio_path)
        else:
            transcript = client.transcribe_audio(str(audio_path), **stt_kwargs)
    timings["stt"] = time.perf_counter() - t0
    if not isinstance(transcript, str):
        transcript = str(transcript)
    transcript = transcript.strip()

    if not transcript:
        ASCIIColors.warning("  (didn't catch that — try again)")
        return None, timings

    print(f"\n  🗣  You: {transcript}")

    if _is_stop(transcript):
        ASCIIColors.info("  👋 Goodbye!")
        return transcript, timings

    prompt = args.prompt_template.replace("{transcript}", transcript)

    if args.stream and args.play:
        # Streaming + pipelined sentence TTS: the reply text is printed live by
        # _speak_streaming as tokens arrive, so only emit the trailing newline.
        reply = _speak_streaming(client, args, prompt, out_path, timings, pool=pool)
        sys.stdout.write("\n")
        sys.stdout.flush()
        if not reply:
            ASCIIColors.warning("  (the assistant had nothing to say)")
            return transcript, timings

    else:
        # Non-streaming path (or --no-play): wait for the full reply, then speak.
        t0 = time.perf_counter()
        with _suppressed():
            reply = _generate_reply(client, args.system, prompt)
        timings["llm"] = time.perf_counter() - t0
        if not reply:
            ASCIIColors.warning("  (the assistant had nothing to say)")
            return transcript, timings
        print(f"  🤖 AI : {reply}")

        t0 = time.perf_counter()
        with _suppressed():
            if pool is not None and pool.tts is not None:
                audio_bytes = pool.tts.speech(reply, voice=args.voice)
            else:
                audio = client.generate_audio(reply, **_ts_kwargs(args))
                audio_bytes = _extract_audio_bytes(audio)
        timings["tts"] = time.perf_counter() - t0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(audio_bytes)
        if args.play:
            t0 = time.perf_counter()
            try:
                _play_wav(out_path)
            except Exception as exc:  # noqa: BLE001
                ASCIIColors.warning(f"  ⚠  could not play reply audio: {exc}")
            timings["play"] = time.perf_counter() - t0

    ASCIIColors.info(
        f"  ⏱  stt {timings.get('stt', 0):.2f}s · llm {timings.get('llm', 0):.2f}s · "
        f"tts {timings.get('tts', 0):.2f}s · play {timings.get('play', 0):.2f}s — "
        f"saved {out_path.name}"
    )
    timings["total"] = sum(timings.values())
    return transcript, timings


def _print_stats(stats: List[Dict[str, float]]) -> None:
    """Prints a per-stage timing summary at the end of a session."""
    if not stats:
        return
    stages = ("stt", "llm", "tts", "play")
    totals = {s: sum(t.get(s, 0.0) for t in stats) for s in stages}
    totals["total"] = sum(totals[s] for s in stages)
    turns = len(stats)
    bar = "─" * 58
    print(f"\n┌{bar}┐")
    print(f"│  {'SESSION TIMING'.ljust(len(bar) - 3)}│")
    print(f"├{bar}┤")
    row0 = f"{'turns'.ljust(10)}{str(turns).ljust(10)}{'total'.ljust(10)}{totals['total']:>7.2f}s"
    print(f"│  {row0:<{len(bar) - 4}}│")
    print(f"├{bar}┤")
    print(f"│  {'stage'.ljust(10)}{'total'.ljust(10)}{'avg'.ljust(10)}{'share'.ljust(10)}{'':6}│")
    for s in stages:
        tot = totals[s]
        avg = tot / turns if turns else 0.0
        share = (tot / totals["total"] * 100.0) if totals["total"] else 0.0
        row = f"{s.upper().ljust(10)}{(f'{tot:.2f}s').ljust(10)}{(f'{avg:.2f}s').ljust(10)}{(f'{share:.0f}%').ljust(10)}"
        print(f"│  {row:<{len(bar) - 4}}│")
    slowest = max(stages, key=lambda s: totals[s])
    print(f"├{bar}┤")
    print(f"│  {'slowest: ' + slowest.upper() + ' (' + f'{totals[slowest]:.2f}s' + ')':<{len(bar) - 3}}│")
    print(f"└{bar}┘")


def _transcribe_audio(client, args, audio_path: Path, pool=None) -> str:
    """Transcribes one WAV file via the persistent STT server or the binding."""
    stt_kwargs: Dict[str, Any] = {}
    if args.stt_model:
        stt_kwargs["model"] = args.stt_model
    with _suppressed():
        if pool is not None and pool.stt is not None:
            text = pool.stt.transcribe(audio_path)
        else:
            text = client.transcribe_audio(str(audio_path), **stt_kwargs)
    if not isinstance(text, str):
        text = str(text)
    return text.strip()


def _run_loop(client, args, out_path: Path, pool=None) -> int:
    """Real-time conversational loop driven by :class:`_live_mic.LiveMic`.

    * The mic stays open the whole session (one InputStream).
    * A *micro-pause* (``--pause-seconds``) emits a speculative pre-transcription
      so we're ready the instant the user actually stops.
    * A *full stop* (``--silence-seconds``) ends the turn: if the transcript is
      only hesitation filler we wait for more speech; otherwise the LLM answers.
    * While the assistant speaks the mic keeps listening — talking over it
      *barges in* and cuts the reply short (``--barge-in``, default on).
    """
    from _live_mic import LiveEvent, LiveMic, LiveMicConfig

    line = "─" * 58
    print(f"\n{line}")
    print("  🎤 You can talk now — I answer once you've really stopped.")
    print(f"     (micro-pause {args.pause_seconds:.2f}s pre-transcribes; full stop "
          f"after {args.silence_seconds:.1f}s silence)")
    print("  Talk over the assistant to interrupt it. Say 'stop' to end.")
    print(f"{line}")

    barge_vad = args.barge_in_vad if args.barge_in_vad is not None else args.vad_threshold * 2.6
    cfg = LiveMicConfig(
        vad_threshold=args.vad_threshold,
        barge_in_vad_threshold=barge_vad,
        barge_in_min_ms=args.barge_in_min_ms,
        onset_ms=args.onset_ms,
        min_speech_ms=args.min_speech_ms,
        pause_seconds=args.pause_seconds,
        silence_seconds=args.silence_seconds,
        max_seconds=args.mic_seconds,
    )

    def _on_state(state: str) -> None:
        # Live prompt: "listening" when idle, "speech" on detected onset.
        if state == "listening":
            sys.stdout.write("\n  🎤 Listening... (speak now) ")
            sys.stdout.flush()
        elif state == "speech":
            sys.stdout.write("\n  🎙  speech detected…")
            sys.stdout.flush()

    interrupt_event = threading.Event()
    mic = LiveMic(config=cfg, on_state=_on_state, barge_in_event=interrupt_event)
    _last_tick = {"t": time.perf_counter()}

    def _stall_watcher() -> None:
        """Dumps every thread's stack if the loop stops ticking (hang diagnosis)."""
        import traceback
        while True:
            time.sleep(5.0)
            idle = time.perf_counter() - _last_tick["t"]
            if idle > 15.0:
                sys.stderr.write(
                    f"\n[LOLLMS_DEBUG] STALL: loop idle {idle:.0f}s — thread stacks:\n"
                )
                for tid, frame in sys._current_frames().items():
                    sys.stderr.write(f"--- thread {tid} ---\n")
                    sys.stderr.write("".join(traceback.format_stack(frame)))
                sys.stderr.flush()
                _last_tick["t"] = time.perf_counter()  # re-arm, avoid spamming

    threading.Thread(target=_stall_watcher, daemon=True).start()
    stats: List[Dict[str, float]] = []
    pending_spec_transcript: Optional[str] = None
    try:
        mic.start()
        while True:
            _last_tick["t"] = time.perf_counter()
            event = mic.next_event(timeout=0.5)
            if event is None:
                continue

            if event.kind == "barge_in":
                # The user talked over the assistant → stop speaking.
                interrupt_event.set()
                pending_spec_transcript = None
                ASCIIColors.info("  ✋  interrupted")
                continue

            if event.kind == "pause":
                # Micro-pause: speculatively pre-transcribe so we're ready.
                if not event.audio:
                    continue
                tmp = LiveMic.write_wav(
                    Path(out_path).with_suffix(".spec.wav"), event.audio, cfg.samplerate
                )
                try:
                    pending_spec_transcript = _transcribe_audio(client, args, tmp, pool=pool)
                except Exception:
                    pending_spec_transcript = None
                continue

            if event.kind != "turn_end":
                continue

            try:
                # Full stop: transcribe the whole utterance (reuse the spec result
                # only when the utterance was identical, i.e. no new speech landed).
                interrupt_event.clear()
                audio_path = LiveMic.write_wav(
                    Path(out_path).with_suffix(".turn.wav"), event.audio, cfg.samplerate
                )
                # Always transcribe the FULL utterance (the spec transcript is only a
                # warm-up hint; reusing it could answer a stale/partial fragment).
                pending_spec_transcript = None
                timings: Dict[str, float] = {}
                t0 = time.perf_counter()
                transcript = _transcribe_audio(client, args, audio_path, pool=pool)
                timings["stt"] = time.perf_counter() - t0

                if not transcript:
                    ASCIIColors.warning("  (didn't catch that — keep talking)")
                    continue
                if _is_echo_of(transcript, _LAST_REPLY[0]):
                    _dbg(f"echo guard: dropping self-echo transcript={transcript!r}")
                    ASCIIColors.info("  … (that sounded like my own voice — ignoring)")
                    continue
                print(f"\n  🗣  You: {transcript}")
                _dbg(f"turn start: transcript={transcript!r} threads={threading.active_count()}")

                if _is_stop(transcript):
                    ASCIIColors.info("  👋 Goodbye!")
                    break
                if _is_filler(transcript) or _is_incomplete(transcript):
                    # Hesitation ("um", "uh", …) or a mid-thought pause ("I need to"):
                    # the user has not finished — don't call the LLM yet.
                    ASCIIColors.info("  … go on, I'm listening.")
                    pending_spec_transcript = None
                    continue

                prompt = args.prompt_template.replace("{transcript}", transcript)
                _last_tick["t"] = time.perf_counter()
                timings.update(_reply_turn(client, args, prompt, out_path, pool=pool,
                                               interrupt_event=interrupt_event, mic=mic))
                timings["total"] = sum(timings.values())
                stats.append(timings)
            except KeyboardInterrupt:
                raise
            except Exception as _turn_exc:  # noqa: BLE001 - keep the session alive
                import traceback as _tb
                ASCIIColors.error(f"  ⚠  turn failed: {_turn_exc}")
                _tb.print_exc()
                if args.stats:
                    stats.append({'error': 1.0})

    finally:
        mic.close()
        if args.stats:
            _print_stats(stats)
        for _tp in (Path(out_path).with_suffix('.spec.wav'),
                   Path(out_path).with_suffix('.turn.wav')):
            try:
                _tp.unlink(missing_ok=True)
            except Exception:
                pass
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        if not args.mic and not args.audio:
            # Default to conversational microphone mode.
            args.mic = True

        client = get_client_from_env(create_stt=True, create_tts=True)
        stt = _require(getattr(client, "stt", None), "STT",
                       "and add an 'audio_cpp' STT profile")
        tts = _require(getattr(client, "tts", None), "TTS",
                       "and add an 'audio_cpp' TTS profile")

        out_path = Path(args.out)

        pool = None
        if args.use_server:
            pool = _start_server_pool(stt, tts)
        _print_hud(client, stt, tts, pool=pool)
        try:
            if args.mic:
                return _run_loop(client, args, out_path, pool=pool)

            # One-shot file mode.
            audio_path = Path(args.audio).expanduser()
            if not audio_path.is_file():
                raise FileNotFoundError(f"Input audio file not found: {audio_path}")
            _, timings = _process_turn(client, args, audio_path, out_path, pool=pool)
            if args.stats and timings:
                _print_stats([timings])
            return 0
        finally:
            if pool is not None:
                pool.close()
    except FileNotFoundError as exc:
        ASCIIColors.error(str(exc))
        return 2
    except KeyboardInterrupt:
        ASCIIColors.info("\n👋 Interrupted — goodbye!")
        return 130
    except Exception as exc:  # noqa: BLE001 - example-level diagnostic
        ASCIIColors.error(f"Voice assistant failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
