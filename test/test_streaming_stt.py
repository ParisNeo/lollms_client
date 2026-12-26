
"""Tests for the real-time (streaming) self-correcting STT layer.

Covers:
  * the pure ``_Stabilizer`` state machine (partial → revision → commit),
  * ``StreamingSTTSession`` in push mode over a fake batch binding,
  * final-utterance force-commit semantics + per-utterance state reset,
  * ``transcribe_stream`` / ``stream_transcribe_file`` helpers,
  * SSE frame formatting and the ``supports_native_streaming`` capability probe,
  * the agent-facing ``tool_transcribe_audio_stream`` tool.
"""
import io
import math
import struct
import tempfile
import unittest
import wave

from lollms_client.lollms_stt_binding import LollmsSTTBinding
from lollms_client.lollms_streaming_stt import (
    StreamingSTTSession,
    StreamingSTTEvent,
    _Stabilizer,
    binding_supports_native_streaming,
    pcm_to_wav_bytes,
    stream_transcribe_file,
    transcribe_stream,
)

SAMPLE_RATE = 16000


def tone_pcm(seconds: float = 0.5, freq: int = 440) -> bytes:
    """A 16 kHz mono int16 tone loud enough to pass the speech energy gate."""
    n = int(SAMPLE_RATE * seconds)
    return b"".join(
        struct.pack("<h", int(20000 * math.sin(2 * math.pi * freq * i / SAMPLE_RATE)))
        for i in range(n)
    )


class ScriptedSTT(LollmsSTTBinding):
    """Batch binding replaying a scripted list of hypotheses."""

    def __init__(self, hypotheses):
        super().__init__(binding_name="scripted_stt")
        self._hypotheses = list(hypotheses)
        self.calls = 0

    def transcribe_audio(self, audio_source, model=None, progress_callback=None,
                         timestamp=False, time_granularity="seconds", **kwargs):
        if not isinstance(audio_source, (bytes, bytearray)):
            raise AssertionError("streaming must hand raw WAV bytes to the binding")
        with wave.open(io.BytesIO(audio_source), "rb") as w:
            assert w.getframerate() == SAMPLE_RATE
            assert w.getnchannels() == 1
        idx = min(self.calls, len(self._hypotheses) - 1)
        self.calls += 1
        return self._hypotheses[idx]

    def list_models(self, **kwargs):
        return []


class TestStabilizer(unittest.TestCase):
    def test_partial_revision_commit_sequence(self):
        s = _Stabilizer(stability_rounds=2)
        kind, committed, pending, _ = s.update("i want to build a rob")
        self.assertEqual(kind, "partial")
        self.assertEqual(committed, "")
        self.assertEqual(pending, "i want to build a rob")

        kind, committed, pending, prev = s.update("i want to build a roblox game")
        self.assertEqual(kind, "revision")
        self.assertEqual(prev, "i want to build a rob")
        self.assertEqual(pending, "i want to build a roblox game")

        kind, committed, pending, _ = s.update("i want to build a roblox game its an extraction")
        self.assertEqual(kind, "commit")
        self.assertEqual(committed, "i want to build a roblox game")
        self.assertEqual(pending, "its an extraction")

    def test_committed_prefix_is_never_rewritten(self):
        s = _Stabilizer(stability_rounds=1)
        s.update("hello brave new world")
        committed_before = s.committed
        # A decode that contradicts the committed prefix must not rewrite it.
        s.update("totally different text")
        self.assertTrue(s.committed.startswith(committed_before))

    def test_reset_clears_state(self):
        s = _Stabilizer(stability_rounds=1)
        s.update("some final words")
        s.reset()
        self.assertEqual(s.text, "")
        self.assertEqual(s.committed, "")
        self.assertEqual(s.pending, "")

    def test_empty_hypothesis_is_noop(self):
        s = _Stabilizer()
        kind, *_ = s.update("")
        self.assertEqual(kind, "noop")


class TestStreamingSession(unittest.TestCase):
    def test_push_mode_emits_events_and_force_commits_final(self):
        stt = ScriptedSTT([
            "i want to make a roblox",
            "i want to make a roblox game its an extraction shooter",
        ])
        events = []
        session = StreamingSTTSession(
            stt,
            on_event=events.append,
            decode_interval=0.2,
            min_decode_seconds=0.2,
            stability_rounds=2,
        )
        session.start_push_mode()
        pcm = tone_pcm(1.2)
        step = 3200  # 100 ms
        for i in range(0, len(pcm), step):
            session.feed_pcm(pcm[i:i + step])
        session.stop(finalize=True)

        finals = [e for e in events if e.kind == "final"]
        self.assertTrue(finals, f"expected a final event, got {events}")
        final = finals[-1]
        # The last decode is authoritative: fully committed, nothing pending.
        self.assertEqual(final.text, "i want to make a roblox game its an extraction shooter")
        self.assertEqual(final.committed, final.text)
        self.assertEqual(final.pending, "")

        snap = session.snapshot()
        self.assertEqual(snap["last_final"], final.text)
        self.assertEqual(snap["text"], "")
        self.assertEqual(snap["utterance"], 1)

    def test_silence_before_speech_emits_nothing(self):
        stt = ScriptedSTT(["should never be decoded"])
        events = []
        session = StreamingSTTSession(
            stt, on_event=events.append, decode_interval=0.15, min_decode_seconds=0.15
        )
        session.start_push_mode()
        session.feed_pcm(b"\x00" * (SAMPLE_RATE * 2 // 2))  # 0.5 s of silence
        session.stop(finalize=True)
        self.assertEqual([e for e in events if e.kind == "final"], [])
        self.assertEqual(stt.calls, 0)

    def test_subscriber_exception_does_not_break_session(self):
        stt = ScriptedSTT(["hello world"])
        seen = []

        def bad_subscriber(_event):
            raise RuntimeError("boom")

        session = StreamingSTTSession(
            stt,
            on_event=bad_subscriber,
            decode_interval=0.15,
            min_decode_seconds=0.15,
        )
        session.add_subscriber(seen.append)
        session.start_push_mode()
        pcm = tone_pcm(0.6)
        step = 3200
        for i in range(0, len(pcm), step):
            session.feed_pcm(pcm[i:i + step])
        session.stop(finalize=True)
        self.assertTrue(any(e.kind == "final" for e in seen))

    def test_feed_audio_b64_matches_feed_pcm(self):
        import base64

        stt = ScriptedSTT(["base64 audio works"])
        events = []
        session = StreamingSTTSession(
            stt, on_event=events.append, decode_interval=0.15, min_decode_seconds=0.15
        )
        session.start_push_mode()
        pcm = tone_pcm(0.6)
        step = 3200
        for i in range(0, len(pcm), step):
            chunk = pcm[i:i + step]
            session.feed_audio_b64(base64.b64encode(chunk).decode("ascii"))
        session.stop(finalize=True)
        finals = [e for e in events if e.kind == "final"]
        self.assertTrue(finals)
        self.assertEqual(finals[-1].text, "base64 audio works")


class TestHelpers(unittest.TestCase):
    def test_pcm_to_wav_bytes_roundtrip(self):
        pcm = tone_pcm(0.1)
        wav_bytes = pcm_to_wav_bytes(pcm)
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            self.assertEqual(w.getframerate(), SAMPLE_RATE)
            self.assertEqual(w.getnchannels(), 1)
            self.assertEqual(w.getsampwidth(), 2)
            self.assertEqual(w.readframes(w.getnframes()), pcm)

    def test_sse_frame_format(self):
        event = StreamingSTTEvent(
            kind="revision",
            text="hello world",
            committed="hello",
            pending="world",
            previous_pending="word",
        )
        frame = event.to_sse()
        self.assertTrue(frame.startswith("data: "))
        self.assertTrue(frame.endswith("\n\n"))
        self.assertIn('"kind": "revision"', frame)
        self.assertIn('"previous_pending": "word"', frame)

    def test_capability_probe_defaults_to_false(self):
        stt = ScriptedSTT(["x"])
        self.assertFalse(binding_supports_native_streaming(stt))

    def test_capability_probe_respects_override(self):
        class NativeStreamingSTT(ScriptedSTT):
            def supports_native_streaming(self):
                return True

        self.assertTrue(binding_supports_native_streaming(NativeStreamingSTT(["x"])))

    def test_transcribe_stream_helper(self):
        stt = ScriptedSTT(["streamed text"])
        events = list(
            transcribe_stream(
                (tone_pcm(0.3), tone_pcm(0.3)),
                stt,
                decode_interval=0.2,
                stability_rounds=2,
            )
        )
        finals = [e for e in events if e.kind == "final"]
        self.assertTrue(finals)
        self.assertEqual(finals[-1].text, "streamed text")

    def test_stream_transcribe_file(self):
        stt = ScriptedSTT(["file streamed text"])
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = tmp.name
        try:
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes(tone_pcm(0.6))
            events = list(
                stream_transcribe_file(path, stt, chunk_seconds=0.3, decode_interval=0.2)
            )
        finally:
            import os
            os.unlink(path)
        finals = [e for e in events if e.kind == "final"]
        self.assertTrue(finals)
        self.assertEqual(finals[-1].text, "file streamed text")

    def test_stream_transcribe_file_rejects_bad_format(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = tmp.name
        try:
            with wave.open(path, "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(44100)
                w.writeframes(b"\x00" * 1024)
            with self.assertRaises(ValueError):
                list(stream_transcribe_file(path, ScriptedSTT(["x"])))
        finally:
            import os
            os.unlink(path)


class TestWebAdapter(unittest.TestCase):
    """Verifies the WebUI bridge (browser PCM in → event dicts out)."""

    def test_websocket_bridge_delivers_partial_revision_final(self):
        import asyncio

        from lollms_client.lollms_streaming_stt_web import STTWebSocketBridge

        sent = []

        async def send_json(payload):
            sent.append(payload)

        async def run():
            bridge = STTWebSocketBridge(ScriptedSTT(["hello", "hello world"]),
                                        send_json, decode_interval=0.2)
            await bridge.start()
            pcm = tone_pcm(0.8)
            for i in range(0, len(pcm), 3200):
                await bridge.handle_message({"type": "audio", "data": pcm[i:i + 3200]})
                await asyncio.sleep(0.05)
            await bridge.handle_message({"type": "stop"})
            await asyncio.sleep(0.2)
            await bridge.close()

        asyncio.run(run())
        kinds = [e.get("kind") for e in sent if e.get("kind")]
        self.assertIn("final", kinds, sent)
        self.assertTrue(any(e.get("type") == "closed" for e in sent), sent)

    def test_websocket_bridge_snapshot_command(self):
        import asyncio

        from lollms_client.lollms_streaming_stt_web import STTWebSocketBridge

        sent = []

        async def send_json(payload):
            sent.append(payload)

        async def run():
            bridge = STTWebSocketBridge(ScriptedSTT(["hi"]), send_json)
            await bridge.start()
            await bridge.handle_message({"type": "snapshot"})
            await bridge.close()

        asyncio.run(run())
        self.assertTrue(any(e.get("type") == "snapshot" for e in sent), sent)

    def test_build_stt_router_requires_fastapi(self):
        try:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient
        except Exception:
            self.skipTest("fastapi/testclient not installed")

        from lollms_client.lollms_streaming_stt_web import build_stt_router

        app = FastAPI()
        app.include_router(build_stt_router(lambda: ScriptedSTT(["x"])))
        client = TestClient(app)
        r = client.get("/stt/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["streaming"])
        self.assertFalse(r.json()["native_streaming"])

        app_null = FastAPI()
        app_null.include_router(build_stt_router(lambda: None))
        r_null = TestClient(app_null).get("/stt/health")
        self.assertEqual(r_null.status_code, 200)
        self.assertFalse(r_null.json()["streaming"])


class TestBindingStreamingCapability(unittest.TestCase):
    """Streaming is a binding capability with an overridable default."""

    def test_binding_gets_streaming_out_of_the_box(self):
        stt = ScriptedSTT(["hello streamed text"])
        # No override: the base binding supplies the portable engine.
        self.assertFalse(stt.supports_native_streaming())

        session = stt.open_stream_session(decode_interval=0.15, min_decode_seconds=0.15)
        self.assertIsInstance(session, StreamingSTTSession)
        session.start_push_mode()
        pcm = tone_pcm(0.6)
        for i in range(0, len(pcm), 3200):
            session.feed_pcm(pcm[i:i + 3200])
        session.stop(finalize=True)
        self.assertEqual(session.snapshot()["last_final"], "hello streamed text")

    def test_binding_stream_transcribe_and_file_replay(self):
        stt = ScriptedSTT(["pool of text"])
        events = list(
            stt.stream_transcribe(
                (tone_pcm(0.3), tone_pcm(0.3)), decode_interval=0.2
            )
        )
        finals = [e for e in events if e.kind == "final"]
        self.assertTrue(finals)
        self.assertEqual(finals[-1].text, "pool of text")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = tmp.name
        try:
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes(tone_pcm(0.6))
            file_events = list(
                stt.stream_transcribe_file(path, chunk_seconds=0.3, decode_interval=0.2)
            )
        finally:
            import os
            os.unlink(path)
        self.assertTrue(any(e.kind == "final" for e in file_events))

    def test_native_binding_overrides_are_used_everywhere(self):
        """A binding with a native engine overrides the seam and wins."""
        import asyncio

        from lollms_client.lollms_streaming_stt_web import STTWebSocketBridge

        class NativeSTT(ScriptedSTT):
            def supports_native_streaming(self):
                return True

            def open_stream_session(self, **kwargs):
                # A binding-native session object with the same protocol.
                if not hasattr(self, "_native_session"):
                    self._native_session = ListingSession(self)
                return self._native_session

            def stream_transcribe(self, audio_chunks, **kwargs):
                # Native streaming: one event straight from the engine.
                yield StreamingSTTEvent(kind="final", text="native engine text",
                                        committed="native engine text")

        class ListingSession(StreamingSTTSession):
            """Stands in for a native session (records it was chosen)."""

        stt = NativeSTT(["unused"])
        self.assertTrue(stt.supports_native_streaming())

        # 1. open_stream_session returns the binding's own session.
        session = stt.open_stream_session()
        self.assertIs(stt._native_session, session)

        # 2. stream_transcribe / file replay use the binding override.
        events = list(stt.stream_transcribe((tone_pcm(0.2),)))
        self.assertEqual([e.text for e in events], ["native engine text"])
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = tmp.name
        try:
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes(tone_pcm(0.4))
            file_events = list(stt.stream_transcribe_file(path))
        finally:
            import os
            os.unlink(path)
        self.assertEqual([e.text for e in file_events], ["native engine text"])

        # 3. The WebUI bridge opens through the binding → native session used.
        sent = []

        async def send_json(payload):
            sent.append(payload)

        async def run():
            bridge = STTWebSocketBridge(stt, send_json)
            self.assertIs(bridge.session, stt._native_session)
            await bridge.start()
            await bridge.close()

        asyncio.run(run())


class TestLazyExports(unittest.TestCase):
    def test_package_exposes_streaming_api(self):
        import lollms_client

        self.assertIs(lollms_client.StreamingSTTSession, StreamingSTTSession)
        self.assertIs(lollms_client.StreamingSTTEvent, StreamingSTTEvent)
        self.assertIs(lollms_client.transcribe_stream, transcribe_stream)
        self.assertIs(lollms_client.stream_transcribe_file, stream_transcribe_file)
        self.assertIs(lollms_client.pcm_to_wav_bytes, pcm_to_wav_bytes)


if __name__ == "__main__":
    unittest.main()
