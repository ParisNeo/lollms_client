
"""Unit tests for the lollms_shell risk classifier / diagnoser / prober.

These tests are dependency-free (stdlib only) and exercise the guard directly by
file path, so they do not require the full lollms_client import graph.
"""

import importlib.util
import os
import sys
from pathlib import Path

_GUARD_PATH = (
    Path(__file__).resolve().parents[1]
    / "src" / "lollms_client" / "apps" / "lollms_shell" / "tools" / "shell_guard.py"
)


def _load_guard():
    spec = importlib.util.spec_from_file_location("shell_guard_under_test", _GUARD_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["shell_guard_under_test"] = module
    spec.loader.exec_module(module)
    return module


guard = _load_guard()


class TestClassifyTiers:
    def test_read_commands(self):
        for cmd in ("ls -la", "dir", "cat x.txt", "git status", "Get-ChildItem"):
            assert guard.classify_command(cmd, "powershell").tier == guard.TIER_READ, cmd

    def test_write_commands(self):
        for cmd in ("mkdir build", "git push --force", "sed -i 's/a/b/' f.txt"):
            assert guard.classify_command(cmd, "bash").tier == guard.TIER_WRITE, cmd

    def test_destructive_commands(self):
        for cmd in ("rm notes.txt", "del report.docx", "Remove-Item x",
                    "find . -name '*.tmp' -delete"):
            risk = guard.classify_command(cmd, "powershell")
            assert risk.is_destructive, cmd

    def test_catastrophic_commands(self):
        for cmd in ("rm -rf /", "format C:", "mkfs.ext4 /dev/sda1",
                    "dd if=x of=/dev/sda", "shutdown /s"):
            assert guard.classify_command(cmd, "bash").is_catastrophic, cmd


class TestCompoundCommandSafety:
    def test_harmless_prefix_cannot_hide_destructive_suffix(self):
        risk = guard.classify_command("echo hi && rm -rf /tmp/data", "bash")
        assert risk.is_destructive

    def test_interpreter_escape_is_peeled(self):
        risk = guard.classify_command("bash -c 'rm -rf /'", "bash")
        assert risk.is_catastrophic

        risk = guard.classify_command("powershell -Command Remove-Item x", "powershell")
        assert risk.is_destructive

    def test_semicolon_chain(self):
        risk = guard.classify_command("echo start; del /f /s C:\\*", "cmd")
        assert risk.is_destructive

    def test_xargs_wrapped_verb(self):
        risk = guard.classify_command("find . | xargs rm", "bash")
        assert risk.is_destructive


class TestDiagnoseFailure:
    def test_missing_binary(self):
        d = guard.diagnose_failure(
            "foo", "'foo' is not recognized as an internal or external command", 1
        )
        assert d["diagnosed"] is True
        assert "does not exist" in d["cause"]
        assert d["next_step"]

    def test_missing_module(self):
        d = guard.diagnose_failure("pip install x", "ERROR: No module named 'x'", 1)
        assert d["diagnosed"] is True
        assert "module" in d["cause"].lower()

    def test_permission_denied(self):
        d = guard.diagnose_failure("cp a b", "Permission denied", 1)
        assert d["diagnosed"] is True
        assert "privilege" in d["cause"].lower() or "locked" in d["cause"].lower()

    def test_disk_full(self):
        d = guard.diagnose_failure("cp a b", "No space left on device", 1)
        assert d["diagnosed"] is True
        assert "full" in d["cause"].lower()

    def test_unknown_failure_still_gives_next_step(self):
        d = guard.diagnose_failure("weirdcmd", "something odd happened", 2)
        assert d["diagnosed"] is False
        assert d["next_step"]

    def test_success_has_no_diagnosis(self):
        d = guard.diagnose_failure("ls", "", 0)
        assert d["diagnosed"] is False
        assert d["cause"] == ""


class TestProbeBinary:
    def test_finds_a_real_binary(self):
        path = guard.probe_binary("python", os.environ.get("PATH", ""))
        assert path is not None

    def test_unknown_binary_is_none(self):
        assert guard.probe_binary("definitely_not_a_real_binary_xyz", os.environ.get("PATH", "")) is None

    def test_shell_builtin_is_recognised(self):
        assert guard.probe_binary("cd", "") is not None

    def test_empty_name(self):
        assert guard.probe_binary("", "") is None


class TestRiskDictShape:
    def test_to_dict_roundtrip(self):
        risk = guard.classify_command("rm -rf /", "bash")
        payload = risk.to_dict()
        assert payload["tier"] == guard.TIER_CATASTROPHIC
        assert payload["is_catastrophic"] is True
        assert payload["is_destructive"] is True
        assert isinstance(payload["reasons"], list)
        assert payload["reasons"]

    def test_segments_are_recorded(self):
        risk = guard.classify_command("cd /tmp && rm -f a.txt", "bash")
        assert len(risk.segments) == 2
        assert risk.is_destructive

    def test_empty_command_is_read(self):
        risk = guard.classify_command("   ", "bash")
        assert risk.tier == guard.TIER_READ
        assert risk.is_destructive is False
