
"""
Tests for Whisper FFmpeg path resolution.

Regression guard for the Windows trap where a 0-byte App Execution Alias stub
(`%LOCALAPPDATA%\\Microsoft\\WindowsApps\\ffmpeg.exe`) shadows the real binary on
PATH, causing `[WinError 2]` at transcription time. The resolver must reject
such stubs and honour an explicit, real `ffmpeg_path`.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lollms_client.stt_bindings.whisper import WhisperSTTBinding, _split_audio_on_silence


def _make_fake_binary(dir_path: Path, name: str, size: int = 16) -> Path:
    """Creates a dummy executable file with a controllable size."""
    exe = dir_path / (name + (".exe" if sys.platform == "win32" else ""))
    exe.write_bytes(b"\x00" * size)
    try:
        exe.chmod(0o755)
    except Exception:
        pass
    return exe


class TestIsRealBinary:
    def test_rejects_missing(self, tmp_path):
        assert WhisperSTTBinding._is_real_binary(str(tmp_path / "nope")) is False

    def test_rejects_none(self):
        assert WhisperSTTBinding._is_real_binary(None) is False

    def test_rejects_zero_byte_stub(self, tmp_path):
        stub = tmp_path / "ffmpeg.exe"
        stub.write_bytes(b"")  # 0-byte Windows Store alias stub
        assert WhisperSTTBinding._is_real_binary(str(stub)) is False

    def test_accepts_real_file(self, tmp_path):
        real = _make_fake_binary(tmp_path, "ffmpeg")
        assert WhisperSTTBinding._is_real_binary(str(real)) is True


class TestFindRealBinary:
    def test_explicit_real_path_wins(self, tmp_path, monkeypatch):
        real = _make_fake_binary(tmp_path, "ffmpeg")
        # Poison PATH with a stub dir; explicit path must still win.
        stub_dir = tmp_path / "stub"
        stub_dir.mkdir()
        _make_fake_binary(stub_dir, "ffmpeg", size=0)
        monkeypatch.setenv("PATH", str(stub_dir))
        resolved = WhisperSTTBinding._find_real_binary("ffmpeg", str(real))
        assert resolved is not None
        assert Path(resolved).resolve() == real.resolve()

    def test_skips_zero_byte_stub_on_path(self, tmp_path, monkeypatch):
        stub_dir = tmp_path / "stub"
        stub_dir.mkdir()
        _make_fake_binary(stub_dir, "ffmpeg", size=0)
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        real = _make_fake_binary(real_dir, "ffmpeg")
        monkeypatch.setenv("PATH", str(stub_dir) + ";" + str(real_dir))
        resolved = WhisperSTTBinding._find_real_binary("ffmpeg", None)
        assert resolved is not None
        assert Path(resolved).resolve() == real.resolve()

    def test_returns_none_when_only_stub_present(self, tmp_path, monkeypatch):
        stub_dir = tmp_path / "stub"
        stub_dir.mkdir()
        _make_fake_binary(stub_dir, "ffmpeg", size=0)
        monkeypatch.setenv("PATH", str(stub_dir))
        # Isolate from any REAL FFmpeg installed on the host (e.g. our own
        # auto-installer dropped one into %LOCALAPPDATA%\lollms\ffmpeg). We are
        # testing the PATH-scan rejection of 0-byte alias stubs only.
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "no_local"))
        monkeypatch.setenv("USERPROFILE", str(tmp_path / "no_profile"))
        monkeypatch.setenv("ProgramData", str(tmp_path / "no_programdata"))
        monkeypatch.setattr(
            WhisperSTTBinding, "_common_install_candidates",
            staticmethod(lambda name, exe_name: []),
        )
        # shutil.which would return the stub; resolver must not.
        assert WhisperSTTBinding._find_real_binary("ffmpeg", None) is None


class TestResolveFfmpegTools:
    def test_explicit_paths(self, tmp_path):
        ff = _make_fake_binary(tmp_path, "ffmpeg")
        fp = _make_fake_binary(tmp_path, "ffprobe")
        ffmpeg_bin, ffprobe_bin, ffmpeg_dir, warning = (
            WhisperSTTBinding._resolve_ffmpeg_tools(str(ff), str(fp))
        )
        assert Path(ffmpeg_bin).resolve() == ff.resolve()
        assert Path(ffprobe_bin).resolve() == fp.resolve()
        assert ffmpeg_dir == str(ff.parent)
        assert warning is None

    def test_ffprobe_derived_from_ffmpeg_sibling(self, tmp_path, monkeypatch):
        ff = _make_fake_binary(tmp_path, "ffmpeg")
        _make_fake_binary(tmp_path, "ffprobe")
        monkeypatch.setenv("PATH", "")  # no PATH help
        _, ffprobe_bin, _, _ = WhisperSTTBinding._resolve_ffmpeg_tools(str(ff), None)
        assert Path(ffprobe_bin).name.startswith("ffprobe")

    def test_warns_when_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))  # empty dir, no binaries
        # Isolate from any REAL FFmpeg installed on the host (e.g. our own
        # auto-installer under %LOCALAPPDATA%\lollms\ffmpeg).
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "no_local"))
        monkeypatch.setenv("USERPROFILE", str(tmp_path / "no_profile"))
        monkeypatch.setenv("ProgramData", str(tmp_path / "no_programdata"))
        monkeypatch.setattr(
            WhisperSTTBinding, "_common_install_candidates",
            staticmethod(lambda name, exe_name: []),
        )
        ffmpeg_bin, ffprobe_bin, ffmpeg_dir, warning = (
            WhisperSTTBinding._resolve_ffmpeg_tools(None, None)
        )
        assert ffmpeg_bin == "ffmpeg"
        assert ffprobe_bin == "ffprobe"
        assert ffmpeg_dir is None
        assert warning is not None
        assert "FFmpeg" in warning


class TestSplitAudioSignature:
    def test_accepts_ffprobe_bin_kwarg(self, tmp_path):
        # A tiny file under target_bytes short-circuits to a single 0..0 chunk
        # without invoking ffmpeg, proving the new kwarg is accepted.
        audio = tmp_path / "small.wav"
        audio.write_bytes(b"\x00" * 1024)
        chunks = _split_audio_on_silence(
            audio, target_bytes=10_000_000, sample_rate=16000,
            ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe",
        )
        assert chunks == [{"start": 0.0, "end": 0.0}]
