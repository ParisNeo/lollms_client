
"""STT support in LollmsDiscussion and LollmsPersonality.

Both tiers used to call binding methods that no real STT binding exposes
(``transcribe(audio=…)`` / ``speech_to_text``), so the STT tool was dead on
arrival. These tests lock the canonical contract: ``transcribe_audio`` (and
``transcribe_audio_with_diarization`` when diarizing), with lazy mounting.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from lollms_client.lollms_discussion._mixin_core import CoreMixin
from lollms_client.lollms_personality.lollms_personality import (
    BindingToolsBuilder,
    CapabilityFlags,
    is_binding_tool_admitted,
)

_SEGMENTS = [
    {"speaker": "Alice", "start": 0.0, "end": 2.0, "text": "Hello everyone."},
    {"speaker": "Bob", "start": 2.1, "end": 4.0, "text": "Glad to join."},
]


class _FakeSTT:
    def transcribe_audio(self, audio_source, model=None, timestamp=False,
                         time_granularity="seconds", **kwargs):
        self.seen = {"source": str(audio_source), "timestamp": timestamp}
        return "[00:00:00] Hello everyone." if timestamp else "Hello everyone."

    def transcribe_audio_with_diarization(self, audio_source, participants=None,
                                          model=None, **kwargs):
        return list(_SEGMENTS)


class _FakeArtefacts:
    def __init__(self):
        self.added = []

    def add(self, **kwargs):
        self.added.append(kwargs)
        return kwargs


def _client(stt):
    client = SimpleNamespace(
        stt=stt,
        stt_model_profiles_registry={"p": object()},
        _binding_init_errors={},
        ensure_stt=MagicMock(return_value=True),
    )
    client.get_modality_binding = lambda modality, alias=None: stt if modality == "stt" else None
    return client


class TestSttToolsetCallsCanonicalApi(unittest.TestCase):
    def test_tool_speech_to_text_calls_transcribe_audio(self):
        from lollms_client.tools_bindings.lcp.default_tools.stt_tools import TOOLS as stt_tools

        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "clip.wav"
            audio.write_bytes(b"RIFF$\x00\x00\x00WAVEfmt ")
            result = stt_tools.tool_speech_to_text(
                str(audio),
                lollms_client_instance=_client(_FakeSTT()),
            )
        self.assertTrue(result["success"], result)
        self.assertIn("Hello everyone.", result["output"])

    def test_tool_speech_to_text_diarized(self):
        from lollms_client.tools_bindings.lcp.default_tools.stt_tools import TOOLS as stt_tools

        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "clip.wav"
            audio.write_bytes(b"RIFF$\x00\x00\x00WAVEfmt ")
            result = stt_tools.tool_speech_to_text(
                str(audio), diarize=True, timestamps=True,
                lollms_client_instance=_client(_FakeSTT()),
            )
        self.assertTrue(result["success"], result)
        self.assertIn("<Alice>", result["output"])
        self.assertIn("[00:00:00]", result["output"])


class TestDiscussionTranscribeAudio(unittest.TestCase):
    def test_transcribe_writes_transcript_and_registers_artefact(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            audio = ws / "speech.wav"
            audio.write_bytes(b"RIFF$\x00\x00\x00WAVEfmt ")

            disc = CoreMixin.__new__(CoreMixin)
            disc.lollmsClient = _client(_FakeSTT())
            disc.artefacts = _FakeArtefacts()
            disc.touch = MagicMock()
            disc.commit = MagicMock()
            disc.get_workspace_path = lambda: str(ws)

            result = disc.transcribe_audio("speech.wav")

            self.assertTrue(result["success"], result)
            self.assertIn("Hello everyone.", result["transcript"])
            transcript_file = ws / "speech.md"
            self.assertTrue(transcript_file.exists())
            self.assertIn("Hello everyone.", transcript_file.read_text(encoding="utf-8"))
            self.assertTrue(disc.artefacts.added, "transcript must be registered as an artefact")

    def test_transcribe_diarized_supports_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            audio = ws / "speech.wav"
            audio.write_bytes(b"RIFF$\x00\x00\x00WAVEfmt ")

            disc = CoreMixin.__new__(CoreMixin)
            disc.lollmsClient = _client(_FakeSTT())
            disc.artefacts = _FakeArtefacts()
            disc.touch = MagicMock()
            disc.commit = MagicMock()
            disc.get_workspace_path = lambda: str(ws)

            result = disc.transcribe_audio("speech.wav", diarize=True, timestamps=True)

        self.assertTrue(result["success"], result)
        self.assertIn("<Alice>", result["transcript"])
        self.assertIn("[00:00:00]", result["transcript"])


class TestPersonalitySttTool(unittest.TestCase):
    def test_personality_tool_calls_canonical_transcribe_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "clip.wav"
            audio.write_bytes(b"RIFF$\x00\x00\x00WAVEfmt ")

            tool = BindingToolsBuilder._make_stt_tool(_FakeSTT(), Path(tmp))
            result = tool["callable"](str(audio))

        self.assertTrue(result["success"], result)
        self.assertIn("Hello everyone.", result["transcript"])

    def test_personality_tool_diarized(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "clip.wav"
            audio.write_bytes(b"RIFF$\x00\x00\x00WAVEfmt ")

            tool = BindingToolsBuilder._make_stt_tool(_FakeSTT(), Path(tmp))
            result = tool["callable"](str(audio), diarize=True)

        self.assertTrue(result["success"], result)
        self.assertIn("<Alice>", result["transcript"])

    def test_stt_tool_admitted_and_lazy_mounted(self):
        stt = _FakeSTT()
        client = SimpleNamespace(
            stt=None,
            stt_model_profiles_registry={"p": object()},
            _binding_init_errors={},
        )
        client.ensure_stt = lambda alias=None: (setattr(client, "stt", stt) or True)

        self.assertTrue(is_binding_tool_admitted(client, "stt", True))
        tools = BindingToolsBuilder.build_tools(
            client, CapabilityFlags(enable_stt=True), None
        )
        self.assertIn("tool_speech_to_text", tools)


if __name__ == "__main__":
    unittest.main()
