
"""The `python -m lollms_client.tts_test` smoke command must synthesize + write a file.

It is the manual diagnostic for "my TTS binding is configured but chat says no
engine": it reproduces the exact chat path (ensure_tts → generate_speech →
audio bytes on disk) from the command line.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import lollms_client.tts_test as tts_test


class TestTtsTestCommand(unittest.TestCase):
    def test_build_client_requests_tts_only(self):
        captured = {}

        def fake_get_client(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(tts=None, ensure_tts=lambda alias=None: False)

        with unittest.mock.patch(
            "lollms_client.lollms_config_cli_env.get_client_from_env",
            side_effect=fake_get_client,
        ):
            tts_test._build_client()

        self.assertFalse(captured["create_llm"])
        self.assertTrue(captured["create_tts"])
        self.assertFalse(captured["run_wizard_if_fail"])

    def test_generate_test_audio_writes_file(self):
        with tempfile.TemporaryDirectory(prefix="lollms_tts_cli_") as tmp:
            out = Path(tmp) / "probe.wav"
            tts = SimpleNamespace(generate_speech=MagicMock(return_value=b"RIFF$\x00\x00\x00WAVE"))
            client = SimpleNamespace(
                tts=tts,
                ensure_tts=lambda alias=None: True,
                tts_model_profiles_registry={"p": object()},
            )

            with unittest.mock.patch.object(tts_test, "_build_client", return_value=client):
                rc = tts_test.generate_test_audio("hello there", str(out))

            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())
            self.assertEqual(out.read_bytes(), b"RIFF$\x00\x00\x00WAVE")
            tts.generate_speech.assert_called_once()

    def test_missing_binding_explains_why(self):
        client = SimpleNamespace(
            tts=None,
            ensure_tts=lambda alias=None: False,
            tts_model_profiles_registry={},
            _binding_init_errors={"tts": "missing audio_cpp binary"},
        )
        with unittest.mock.patch.object(tts_test, "_build_client", return_value=client):
            rc = tts_test.generate_test_audio("hello", "unused.wav")
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
