
"""`python -m lollms_client.stt_test` — wav → txt/md with optional timestamps + diarization.

Mirrors test_tts_test_command.py: the command is the manual diagnostic for the
STT binding, and must compose all four output modes correctly.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import lollms_client.stt_test as stt_test

_SEGMENTS = [
    {"speaker": "Alice", "start": 0.0, "end": 2.5, "text": "Hello everyone."},
    {"speaker": "Alice", "start": 2.6, "end": 4.0, "text": "Thanks for joining."},
    {"speaker": "Bob", "start": 4.1, "end": 6.0, "text": "Glad to be here."},
]


def _fake_stt():
    stt = SimpleNamespace()

    def _transcribe(path, **kw):
        """Mimic a real binding: honour the timestamp toggle it is handed."""
        if kw.get("timestamp"):
            return "[00:00:00] Hello everyone.\n[00:00:04] Glad to be here."
        return "Hello everyone. Glad to be here."

    stt.transcribe_audio = MagicMock(side_effect=_transcribe)
    stt.transcribe_audio_with_diarization = MagicMock(return_value=list(_SEGMENTS))
    return stt


def _fake_client(stt):
    client = SimpleNamespace(
        stt=stt,
        ensure_stt=lambda alias=None: True,
        stt_model_profiles_registry={"p": object()},
        _binding_init_errors={},
    )
    client.get_modality_binding = lambda modality, alias=None: stt if modality == "stt" else None
    return client


class TestSttTestCommand(unittest.TestCase):
    def _run(self, tmp, **kwargs):
        audio = Path(tmp) / "speech.wav"
        audio.write_bytes(b"RIFF$\x00\x00\x00WAVEfmt ")
        client = _fake_client(_fake_stt())
        with unittest.mock.patch.object(stt_test, "_build_client", return_value=client):
            rc = stt_test.transcribe_file(str(audio), **kwargs)
        self.assertEqual(rc, 0)
        return audio

    def test_flat_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = self._run(tmp)
            out = audio.with_suffix(".txt")
            self.assertTrue(out.exists())
            self.assertIn("Hello everyone.", out.read_text(encoding="utf-8"))

    def test_timestamps_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = self._run(tmp, timestamps=True)
            out = audio.with_suffix(".txt")
            text = out.read_text(encoding="utf-8")
            self.assertIn("[00:00:00]", text)

    def test_diarized_md_with_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = self._run(tmp, diarize=True, timestamps=True, fmt="md")
            out = audio.with_suffix(".md")
            text = out.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("# Transcript"))
            self.assertIn("<Alice>", text)
            self.assertIn("<Bob>", text)
            self.assertIn("[00:00:00]", text)

    def test_missing_file_returns_error(self):
        rc = stt_test.transcribe_file("nonexistent_audio_xyz.wav")
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
