
"""Streaming media-tag dispatch harness (test-first safety net for LCP migration).

These tests drive ``_StreamState.feed()`` with a complete media tag and assert
end-to-end behaviour that the LCP-tool migration must not regress:

1. The tag produces at least one persisted artefact of the correct type.
2. When a ``name=`` attribute is present, ``artefacts.get(<raw name>)`` resolves
   it (the ``test_lollms_discussion.py`` contract).
3. The LLM-facing ``ai_message.content`` contains only a workspace markdown
   reference — never a raw ``data:image/...`` data URL (b64-leak guard).
4. Empty/failed backend results degrade to a narrative, never raise.

Pure-pytest stubs, no QApplication, no network. Runs headless.
"""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from lollms_client.lollms_discussion._mixin_chat import _StreamState


# 1x1 transparent PNG (67 bytes) — smallest valid PNG.
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
_TINY_PNG_BYTES = base64.b64decode(_TINY_PNG_B64)

# 1-second silent WAV header (44-byte header + 1 silent sample).
_TINY_WAV_BYTES = (
    b"RIFF" + (36 + 2).to_bytes(4, "little") + b"WAVE"
    + b"fmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little")
    + (1).to_bytes(2, "little") + (8000).to_bytes(4, "little")
    + (16000).to_bytes(4, "little") + (2).to_bytes(2, "little")
    + (16).to_bytes(2, "little") + b"data" + (2).to_bytes(4, "little")
    + b"\x00\x00"
)

# Minimal MP4 header (ftyp box) — enough for extension sniffing.
_TINY_MP4_BYTES = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00" * 8


class _FakeArtefacts:
    """Minimal stand-in for ArtefactManager: records every add() call."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, **kwargs) -> dict:
        self.records.append(kwargs)
        return kwargs

    def get(self, title):
        for r in self.records:
            if r.get("title") == title:
                return r
        return None

    def find_by_title(self, title):
        return self.get(title)


def _make_discussion(workspace: Path, **binding_overrides) -> SimpleNamespace:
    """Build a minimal discussion stub plus the media bindings we need."""
    disc = SimpleNamespace()
    disc.id = "probe_disc"
    disc.workspace_data_path = str(workspace)
    disc.workspace_path = str(workspace)
    disc._is_db_backed = False
    disc._current_round = 1
    disc._affected_artefacts_this_turn = []
    disc._turn_actions_log = []
    disc.commit = MagicMock()
    disc.artefacts = _FakeArtefacts()

    tti = SimpleNamespace(generate_image=MagicMock(return_value=_TINY_PNG_BYTES))
    ttv = SimpleNamespace(
        generate_video=MagicMock(return_value=_TINY_MP4_BYTES),
        edit_video=MagicMock(return_value=_TINY_MP4_BYTES),
    )
    tts = SimpleNamespace(generate_speech=MagicMock(return_value=_TINY_WAV_BYTES))
    ttm = SimpleNamespace(
        generate_music=MagicMock(return_value=_TINY_WAV_BYTES),
        edit_music=MagicMock(return_value=_TINY_WAV_BYTES),
    )
    disc.lollmsClient = SimpleNamespace(tti=tti, ttv=ttv, tts=tts, ttm=ttm)
    for key, value in binding_overrides.items():
        setattr(disc.lollmsClient, key, value)
    return disc


def _build_state(disc: SimpleNamespace) -> tuple[_StreamState, list]:
    chunks: list = []

    def cb(msg, msg_type, meta=None):
        chunks.append((msg, msg_type, meta))

    ai_message = SimpleNamespace(content="")
    state = _StreamState(
        discussion=disc,
        forward_artefact_chunks=False,
        callback=cb,
        ai_message=ai_message,
    )
    return state, chunks


def _assert_no_b64_leak(state: _StreamState, mime: str) -> None:
    content = state.ai_message.content or ""
    assert f"data:{mime}/" not in content, (
        f"raw base64 {mime} leaked into ai_message.content (first 200 chars): {content[:200]!r}"
    )


# ---------------------------------------------------------------------------
# Image generation
# ---------------------------------------------------------------------------

def test_generate_image_tag_persists_artefact_and_attaches_disk_twin(tmp_path: Path):
    disc = _make_discussion(tmp_path)
    state, _ = _build_state(disc)

    state.feed('<generate_image name="apple" width="64" height="64">a red apple</generate_image>')
    state.flush_remaining_buffer()

    image_records = [r for r in disc.artefacts.records if r.get("artefact_type") in ("image", "IMAGE")]
    assert len(image_records) >= 1, f"expected at least 1 image artefact, got {len(image_records)}"

    # Raw-name contract: the exact `name=` attribute must resolve.
    assert disc.artefacts.get("apple") is not None, (
        f"artefacts.get('apple') did not resolve; titles seen: {[r.get('title') for r in disc.artefacts.records]}"
    )

    # Disk twin must exist with PNG magic bytes (normalized-path artefact carries it).
    disk_twins = [p for p in Path(disc.workspace_data_path).rglob("*.png") if p.is_file()]
    assert disk_twins, f"no .png disk twin under {disc.workspace_data_path}"
    assert disk_twins[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"disk twin not PNG: {disk_twins[0]}"

    _assert_no_b64_leak(state, "image")


# ---------------------------------------------------------------------------
# Video generation
# ---------------------------------------------------------------------------

def test_generate_video_tag_persists_artefact(tmp_path: Path):
    disc = _make_discussion(tmp_path)
    state, _ = _build_state(disc)

    state.feed('<generate_video name="clip">a wave crashing</generate_video>')
    state.flush_remaining_buffer()

    video_records = [r for r in disc.artefacts.records if r.get("artefact_type") in ("video", "VIDEO")]
    assert len(video_records) >= 1, f"expected video artefact, got {len(video_records)}"
    _assert_no_b64_leak(state, "video")


# ---------------------------------------------------------------------------
# Music generation
# ---------------------------------------------------------------------------

def test_generate_music_tag_persists_artefact(tmp_path: Path):
    disc = _make_discussion(tmp_path)
    state, _ = _build_state(disc)

    state.feed('<generate_music name="song">a soft piano loop</generate_music>')
    state.flush_remaining_buffer()

    audio_records = [r for r in disc.artefacts.records if r.get("artefact_type") in ("audio", "AUDIO")]
    assert len(audio_records) >= 1, f"expected audio artefact, got {len(audio_records)}"
    _assert_no_b64_leak(state, "audio")


# ---------------------------------------------------------------------------
# Music edit
# ---------------------------------------------------------------------------

def test_edit_music_tag_persists_artefact(tmp_path: Path):
    disc = _make_discussion(tmp_path)
    # Create a source audio file so edit_music can read it.
    source = tmp_path / "source.wav"
    source.write_bytes(_TINY_WAV_BYTES)

    state, _ = _build_state(disc)
    state.feed('<edit_music name="remix" source="source.wav">')
    state.feed('make it faster')
    state.feed('</edit_music>')
    state.flush_remaining_buffer()

    audio_records = [r for r in disc.artefacts.records if r.get("artefact_type") in ("audio", "AUDIO")]
    assert len(audio_records) >= 1, f"expected audio artefact from edit_music, got {len(audio_records)}"
    _assert_no_b64_leak(state, "audio")


# ---------------------------------------------------------------------------
# Video edit
# ---------------------------------------------------------------------------

def test_edit_video_tag_persists_artefact(tmp_path: Path):
    disc = _make_discussion(tmp_path)
    source = tmp_path / "source.mp4"
    source.write_bytes(_TINY_MP4_BYTES)

    state, _ = _build_state(disc)
    state.feed('<edit_video name="trimmed" source="source.mp4">')
    state.feed('trim to first second')
    state.feed('</edit_video>')
    state.flush_remaining_buffer()

    video_records = [r for r in disc.artefacts.records if r.get("artefact_type") in ("video", "VIDEO")]
    assert len(video_records) >= 1, f"expected video artefact from edit_video, got {len(video_records)}"
    _assert_no_b64_leak(state, "video")


# ---------------------------------------------------------------------------
# Speech synthesis (happy path)
# ---------------------------------------------------------------------------

def test_synthesize_speech_tag_persists_artefact(tmp_path: Path):
    disc = _make_discussion(tmp_path)
    state, _ = _build_state(disc)

    state.feed('<synthesize_speech name="hello">')
    state.feed('hello world')
    state.feed('</synthesize_speech>')
    state.flush_remaining_buffer()

    audio_records = [r for r in disc.artefacts.records if r.get("artefact_type") in ("audio", "AUDIO")]
    assert len(audio_records) >= 1, f"expected speech artefact, got {len(audio_records)}"
    _assert_no_b64_leak(state, "audio")


# ---------------------------------------------------------------------------
# Degradation: empty backend returns
# ---------------------------------------------------------------------------

def test_synthesize_speech_empty_backend_degrades_without_raising(tmp_path: Path):
    disc = _make_discussion(tmp_path)
    disc.lollmsClient.tts = SimpleNamespace(generate_speech=MagicMock(return_value=b""))

    state, _ = _build_state(disc)
    state.feed('<synthesize_speech name="probe">hello</synthesize_speech>')
    state.flush_remaining_buffer()

    audio_records = [r for r in disc.artefacts.records if r.get("artefact_type") in ("audio", "AUDIO")]
    assert audio_records == [], f"empty TTS payload must not create a record: {audio_records}"
    blob = (state.ai_message.content or "").lower()
    assert "speech" in blob or "synthesize" in blob, f"degradation narrative missing: {blob[:200]!r}"


def test_generate_image_missing_binding_degrades_without_raising(tmp_path: Path):
    disc = _make_discussion(tmp_path)
    disc.lollmsClient.tti = None

    state, _ = _build_state(disc)
    state.feed('<generate_image name="ghost">a ghost</generate_image>')
    state.flush_remaining_buffer()

    assert disc.artefacts.records == [], "missing TTI must not create an artefact"


# ---------------------------------------------------------------------------
# Regression: exactly ONE artefact per generated image (no phantom UUID twin)
# ---------------------------------------------------------------------------

def test_generate_image_tag_registers_exactly_one_artefact(tmp_path: Path):
    """A single <generate_image> must create exactly ONE image artefact.

    Regression: a legacy "raw-name registration" block in
    ``_handle_generate_image_tag`` fired in addition to the normalized-path
    registration, producing a phantom ``generated_image_<uuid>`` artefact
    (visible as a second chip in the UI) next to the real image.
    """
    disc = _make_discussion(tmp_path)
    state, _ = _build_state(disc)

    state.feed('<generate_image name="lantern">a glowing lantern</generate_image>')
    state.flush_remaining_buffer()

    image_records = [r for r in disc.artefacts.records if r.get("artefact_type") in ("image", "IMAGE")]
    assert len(image_records) == 1, (
        f"expected exactly 1 image artefact, got {len(image_records)}: "
        f"{[r.get('title') for r in image_records]}"
    )
    assert image_records[0].get("title") == "lantern"
    assert disc.artefacts.get("lantern") is not None
    # Disk twin must land with the .png extension (not an extensionless file).
    assert (Path(disc.workspace_data_path) / "lantern.png").is_file()


def test_generate_image_tag_without_name_registers_one_artefact(tmp_path: Path):
    """A nameless <generate_image> must still yield exactly ONE artefact.

    Regression (the reported phantom chip): the former raw-name block invented
    ``generated_image_<uuid8>`` while the disk registration invented a different
    ``generated_image_<uuid6>`` — two random-UUID artefacts for one image.
    """
    disc = _make_discussion(tmp_path)
    state, _ = _build_state(disc)

    state.feed("<generate_image>a glowing lantern in the dark</generate_image>")
    state.flush_remaining_buffer()

    image_records = [r for r in disc.artefacts.records if r.get("artefact_type") in ("image", "IMAGE")]
    assert len(image_records) == 1, (
        f"expected exactly 1 image artefact for a nameless tag, got {len(image_records)}: "
        f"{[r.get('title') for r in image_records]}"
    )
    disk_twins = [p for p in Path(disc.workspace_data_path).rglob("*.png") if p.is_file()]
    assert len(disk_twins) == 1, f"expected exactly one .png disk twin, got {disk_twins}"


# ---------------------------------------------------------------------------
# Regression: <unlock_file> on a generated image resolves despite the
# bare-name title vs path-with-extension mismatch
# ---------------------------------------------------------------------------

def test_generate_image_then_unlock_by_path_resolves(tmp_path: Path):
    """A generated image registered under a bare title must still resolve when
    the model unlocks it by the workspace path advertised in the meta card
    (``<unlock_file>lantern.png</unlock_file>``).

    Repro: ``<generate_image name="lantern">`` registers the artefact with the
    exact raw name ``lantern`` (contract locked by the tests above), while the
    meta card instructs the model to emit ``<unlock_file>lantern.png</unlock_file>``.
    ``artefacts.get()`` is an exact title match, so the unlock used to fail with
    ``❌ Not found``.
    """
    from lollms_client.lollms_discussion._mixin_chat import _resolve_artefact_for_visibility

    disc = _make_discussion(tmp_path)
    state, _ = _build_state(disc)

    state.feed('<generate_image name="lantern">a glowing lantern</generate_image>')
    state.flush_remaining_buffer()

    assert disc.artefacts.get("lantern") is not None
    # The exact-match get() misses the path form...
    assert disc.artefacts.get("lantern.png") is None
    # ...but the tolerant visibility resolver finds the record.
    resolved = _resolve_artefact_for_visibility(disc, "lantern.png")
    assert resolved is not None, "unlock path must resolve the bare-title artefact"
    assert resolved.get("title") == "lantern"

    # Normalization variants: "./" prefix, case, extension-less target.
    assert _resolve_artefact_for_visibility(disc, "./lantern.png") is not None
    assert _resolve_artefact_for_visibility(disc, "LANTERN.PNG") is not None
    assert _resolve_artefact_for_visibility(disc, "lantern") is not None

    # A genuinely missing file still reports not-found.
    assert _resolve_artefact_for_visibility(disc, "nope.png") is None
