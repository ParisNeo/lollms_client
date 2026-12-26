
"""Regression: `<generate_speech>` (the doctrine's name) must dispatch, not stream verbatim.

The speech doctrine in `_mixin_prompt.py` teaches `<generate_speech>` while the
streaming dispatcher's canonical tag was `synthesize_speech`. In a streaming
turn the model wrote the taught name, no handler matched, the tag flowed
through into the message body verbatim and NOTHING was written to disk — the
model then claimed the audio file existed.

These tests lock the alias contract: `<generate_speech>` normalizes to the
canonical `synthesize_speech` name and produces a real audio artefact.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from lollms_client.lollms_discussion._mixin_chat import (
    _StreamState,
    _canonical_media_tag,
)

_TINY_WAV = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00"


class _FakeArtefacts:
    """Minimal ArtefactManager stub that records what the dispatcher adds."""

    def __init__(self):
        self.records = []

    def add(self, **kwargs):
        record = dict(kwargs)
        record.setdefault("title", f"artefact_{len(self.records)}")
        self.records.append(record)
        return record

    def get(self, title):
        return next((r for r in self.records if r.get("title") == title), None)

    def find_by_title(self, title):
        return self.get(title)


class TestSpeechTagAlias(unittest.TestCase):
    def test_speech_renders_as_a_processing_card_like_image_generation(self):
        """Speech must open the same `<processing>` work card as `<generate_image>`.

        `_NO_PROCESSING_BLOCK_TAGS` used to list the media generation tags, so
        speech/video/music rendered as bare bullet prose while image generation
        rendered as a RUNNING card. Both surfaces must be balanced cards.
        """
        with tempfile.TemporaryDirectory(prefix="lollms_speech_card_") as tmp:
            workspace = Path(tmp)
            tts = SimpleNamespace(generate_speech=MagicMock(return_value=_TINY_WAV))
            disc = SimpleNamespace(
                id="disc-card-test",
                workspace_data_path=str(workspace),
                workspace_path=str(workspace),
                _is_db_backed=False,
                _current_round=1,
                _affected_artefacts_this_turn=[],
                _turn_actions_log=[],
                commit=MagicMock(),
                artefacts=_FakeArtefacts(),
                lollmsClient=SimpleNamespace(tts=tts),
            )
            ai_message = SimpleNamespace(content="")
            state = _StreamState(
                discussion=disc,
                forward_artefact_chunks=False,
                callback=lambda chunk, msg_type=None, meta=None: True,
                ai_message=ai_message,
            )

            state.feed('<synthesize_speech name="card.wav">')
            state.feed("Card rendering check.")
            state.feed("</synthesize_speech>")
            state.flush_remaining_buffer()

            content = ai_message.content
            self.assertIn('<processing type="synthesize_speech"', content)
            self.assertEqual(content.count("<processing"), content.count("</processing>"))

    def test_invalid_voice_is_dropped_not_fatal(self):
        """An invented voice ('female') must not kill the synthesis.

        The binding rejects unknown ids (`audiocpp_cli: unknown kokoro voice id:
        female`) — the handler validates against ``list_voices()`` and falls back
        to the default voice with a warning instead of failing the tag.
        """
        with tempfile.TemporaryDirectory(prefix="lollms_speech_voice_") as tmp:
            workspace = Path(tmp)
            captured = {}

            def gen(text, **kw):
                captured.update(kw)
                return _TINY_WAV

            tts = SimpleNamespace(
                generate_speech=gen,
                list_voices=lambda: ["af_heart", "am_adam", "bf_emma"],
            )
            disc = SimpleNamespace(
                id="disc-voice-test",
                workspace_data_path=str(workspace),
                workspace_path=str(workspace),
                _is_db_backed=False,
                _current_round=1,
                _affected_artefacts_this_turn=[],
                _turn_actions_log=[],
                commit=MagicMock(),
                artefacts=_FakeArtefacts(),
                lollmsClient=SimpleNamespace(tts=tts),
            )
            ai_message = SimpleNamespace(content="")
            state = _StreamState(
                discussion=disc,
                forward_artefact_chunks=False,
                callback=lambda chunk, msg_type=None, meta=None: True,
                ai_message=ai_message,
            )

            state.feed('<synthesize_speech name="v.wav" voice="female">')
            state.feed("Hello.")
            state.feed("</synthesize_speech>")
            state.flush_remaining_buffer()

            self.assertNotIn("voice", captured, "unknown voice must be dropped, not sent")
            self.assertIn("not in the TTS catalogue", ai_message.content)
            audio_records = [
                r for r in disc.artefacts.records
                if str(r.get("artefact_type", "")).lower() == "audio"
            ]
            self.assertTrue(audio_records, "synthesis must still succeed with the default voice")

    def test_valid_voice_passes_through(self):
        with tempfile.TemporaryDirectory(prefix="lollms_speech_voice_ok_") as tmp:
            workspace = Path(tmp)
            captured = {}

            def gen(text, **kw):
                captured.update(kw)
                return _TINY_WAV

            tts = SimpleNamespace(
                generate_speech=gen,
                list_voices=lambda: ["af_heart", "am_adam"],
            )
            disc = SimpleNamespace(
                id="disc-voice-ok",
                workspace_data_path=str(workspace),
                workspace_path=str(workspace),
                _is_db_backed=False,
                _current_round=1,
                _affected_artefacts_this_turn=[],
                _turn_actions_log=[],
                commit=MagicMock(),
                artefacts=_FakeArtefacts(),
                lollmsClient=SimpleNamespace(tts=tts),
            )
            ai_message = SimpleNamespace(content="")
            state = _StreamState(
                discussion=disc,
                forward_artefact_chunks=False,
                callback=lambda chunk, msg_type=None, meta=None: True,
                ai_message=ai_message,
            )

            state.feed('<synthesize_speech name="v2.wav" voice="af_heart">')
            state.feed("Hello.")
            state.feed("</synthesize_speech>")
            state.flush_remaining_buffer()

            self.assertEqual(captured.get("voice"), "af_heart")

    def test_alias_maps_to_canonical(self):
        self.assertEqual(_canonical_media_tag("generate_speech"), "synthesize_speech")
        self.assertEqual(_canonical_media_tag("GENERATE_SPEECH"), "synthesize_speech")
        self.assertEqual(_canonical_media_tag("synthesize_speech"), "synthesize_speech")
        self.assertEqual(_canonical_media_tag("generate_image"), "generate_image")

    def test_speech_dispatches_when_binding_is_active_but_not_yet_mounted(self):
        """Active TTS binding + unset DEFAULT profile => lazy mount, not "no engine".

        The TTS card can be ACTIVE with a registered profile while
        ``client.tts`` is still None (nothing mounted it yet, and the user never
        flagged a default). The handler must call ``ensure_tts()`` — exactly as
        ``LollmsClient.generate_image`` calls ``ensure_tti()`` — instead of
        reading ``client.tts`` directly and declaring the engine absent.
        """
        with tempfile.TemporaryDirectory(prefix="lollms_speech_lazy_") as tmp:
            workspace = Path(tmp)
            tts = SimpleNamespace(generate_speech=MagicMock(return_value=_TINY_WAV))
            client = SimpleNamespace(
                tts=None,                                       # not mounted yet
                tts_model_profiles_registry={"local tts": SimpleNamespace(is_default=False)},
            )
            ensure_calls = []

            def _ensure_tts(alias=None):
                ensure_calls.append(alias)
                client.tts = tts
                return True

            client.ensure_tts = _ensure_tts
            disc = SimpleNamespace(
                id="disc-lazy-test",
                workspace_data_path=str(workspace),
                workspace_path=str(workspace),
                _is_db_backed=False,
                _current_round=1,
                _affected_artefacts_this_turn=[],
                _turn_actions_log=[],
                commit=MagicMock(),
                artefacts=_FakeArtefacts(),
                lollmsClient=client,
            )
            ai_message = SimpleNamespace(content="")
            state = _StreamState(
                discussion=disc,
                forward_artefact_chunks=False,
                callback=lambda chunk, msg_type=None, meta=None: True,
                ai_message=ai_message,
            )

            state.feed('<synthesize_speech name="lazy">')
            state.feed("Hello from a lazily mounted engine.")
            state.feed("</synthesize_speech>")
            state.flush_remaining_buffer()

            self.assertEqual(ensure_calls, [None], "ensure_tts() must be the lazy-mount entry")
            tts.generate_speech.assert_called_once()
            audio_records = [
                r for r in disc.artefacts.records
                if str(r.get("artefact_type", "")).lower() == "audio"
            ]
            self.assertTrue(audio_records, "expected a speech artefact after the lazy mount")

    def test_generate_speech_tag_persists_audio_artefact(self):
        with tempfile.TemporaryDirectory(prefix="lollms_speech_alias_") as tmp:
            workspace = Path(tmp)
            tts = SimpleNamespace(generate_speech=MagicMock(return_value=_TINY_WAV))
            disc = SimpleNamespace(
                id="disc-alias-test",
                workspace_data_path=str(workspace),
                workspace_path=str(workspace),
                _is_db_backed=False,
                _current_round=1,
                _affected_artefacts_this_turn=[],
                _turn_actions_log=[],
                commit=MagicMock(),
                artefacts=_FakeArtefacts(),
                lollmsClient=SimpleNamespace(tts=tts),
            )
            ai_message = SimpleNamespace(content="")
            state = _StreamState(
                discussion=disc,
                forward_artefact_chunks=False,
                callback=lambda chunk, msg_type=None, meta=None: True,
                ai_message=ai_message,
            )

            # Mirror the streaming harness: the secondary-tag parser captures the
            # open tag in one chunk and closes it on a later chunk.
            state.feed('<generate_speech name="hello">')
            state.feed("Hi there.")
            state.feed("</generate_speech>")
            state.flush_remaining_buffer()

            tts.generate_speech.assert_called_once()
            audio_records = [
                r for r in disc.artefacts.records
                if str(r.get("artefact_type", "")).lower() == "audio"
            ]
            self.assertTrue(audio_records, "expected a speech (audio) artefact record")
            self.assertNotIn("<generate_speech", ai_message.content)


if __name__ == "__main__":
    unittest.main()
