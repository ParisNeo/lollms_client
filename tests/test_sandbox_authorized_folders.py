
"""Tests for the `authorized_folders` sandbox scope control.

`authorized_folders` widens the sandbox PATH SCOPE in `safe` and `strict`
autonomy (the sandbox is off in `full_access`, where everything is open):

  * `execute_python` publishes them into the kernel path guard as extra
    read/write roots, and treats absolute path literals inside them as
    in-scope (no risky-path prompt).
  * `system_shell` allows benign commands whose absolute path tokens all
    resolve inside an authorized folder.

These tests exercise the pure helper functions and module globals only, so no
process is spawned and no prompt is shown.
"""

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

_DEFAULT_TOOLS = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "lollms_client"
    / "tools_bindings"
    / "lcp"
    / "default_tools"
)

_EXEC_PY_DIR = _DEFAULT_TOOLS / "execute_python"
_SHELL_DIR = _DEFAULT_TOOLS / "system_shell"

# Both toolsets ship a top-level `TOOLS.py`, so they collide on the module name
# `TOOLS`. Load each explicitly by file location with a distinct module name —
# WITHOUT touching `sys.path` (inserting these dirs would shadow `TOOLS` for
# other test modules in the same pytest session, e.g. the precedence tests).
def _load_toolset(module_name: str, directory: Path):
    spec = importlib.util.spec_from_file_location(module_name, directory / "TOOLS.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

exec_tools = _load_toolset("execute_python_TOOLS_for_test", _EXEC_PY_DIR)
shell_tools = _load_toolset("system_shell_TOOLS_for_test", _SHELL_DIR)


@pytest.fixture(autouse=True)
def _reset_authorized():
    saved_exec = exec_tools._AUTHORIZED_FOLDERS
    saved_shell = shell_tools._AUTHORIZED_FOLDERS
    yield
    exec_tools._AUTHORIZED_FOLDERS = saved_exec
    shell_tools._AUTHORIZED_FOLDERS = saved_shell


# ─────────────────────────────────────────────────────────────────────────────
# execute_python: set_authorized_folders normalization
# ─────────────────────────────────────────────────────────────────────────────
class TestExecutePythonAuthorizedFolders:
    def test_set_authorized_folders_resolves_paths(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        result = exec_tools.set_authorized_folders([str(d)])
        assert result == frozenset({str(d.resolve())})
        assert exec_tools._AUTHORIZED_FOLDERS == frozenset({str(d.resolve())})

    def test_set_authorized_folders_accepts_single_string(self, tmp_path):
        d = tmp_path / "one"
        d.mkdir()
        result = exec_tools.set_authorized_folders(str(d))
        assert result == frozenset({str(d.resolve())})

    def test_set_authorized_folders_none_clears(self, tmp_path):
        d = tmp_path / "x"
        d.mkdir()
        exec_tools.set_authorized_folders([str(d)])
        assert exec_tools.set_authorized_folders(None) == frozenset()
        assert exec_tools._AUTHORIZED_FOLDERS == frozenset()

    def test_invalid_entries_ignored(self, tmp_path):
        d = tmp_path / "ok"
        d.mkdir()
        result = exec_tools.set_authorized_folders([str(d), "", 123, None])
        assert result == frozenset({str(d.resolve())})

    def test_literal_inside_authorized_folder_is_not_a_filesystem_escape(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        exec_tools.set_authorized_folders([str(d)])
        literal = str(d / "data.csv")
        # workspace_root is a different directory; the literal is outside it
        # but inside an authorized folder -> not flagged.
        other_ws = tmp_path / "workspace"
        other_ws.mkdir()
        assert exec_tools._looks_like_absolute_host_path(literal, other_ws) is False

    def test_literal_outside_authorized_folder_is_still_an_escape(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        exec_tools.set_authorized_folders([str(d)])
        other_ws = tmp_path / "workspace"
        other_ws.mkdir()
        outside = tmp_path / "forbidden" / "secret.txt"
        assert exec_tools._looks_like_absolute_host_path(str(outside), other_ws) is True

    def test_sync_publishes_authorized_folders_to_kernel(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        exec_tools.set_authorized_folders([str(d)])
        exec_tools._sync_approved_path_roots(tmp_path)
        kernel = exec_tools._try_kernel()
        roots = set(getattr(kernel, "_SANDBOX_EXTRA_READ_ROOTS", set()) or set())
        assert str(d.resolve()) in roots
        write_roots = set(getattr(kernel, "_SANDBOX_EXTRA_WRITE_ROOTS", set()) or set())
        assert str(d.resolve()) in write_roots

    def test_init_tools_library_reads_authorized_folders(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        exec_tools.init_tools_library({"authorized_folders": [str(d)]})
        assert str(d.resolve()) in exec_tools._AUTHORIZED_FOLDERS


# ─────────────────────────────────────────────────────────────────────────────
# system_shell: authorized path commands
# ─────────────────────────────────────────────────────────────────────────────
class TestSystemShellAuthorizedFolders:
    def test_set_authorized_folders_resolves_paths(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        result = shell_tools.set_authorized_folders([str(d)])
        assert result == frozenset({str(d.resolve())})

    def test_path_is_authorized_true_within(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        shell_tools.set_authorized_folders([str(d)])
        assert shell_tools._path_is_authorized(str(d / "file.txt")) is True

    def test_path_is_authorized_false_outside(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        shell_tools.set_authorized_folders([str(d)])
        assert shell_tools._path_is_authorized(str(tmp_path / "other.txt")) is False

    def test_command_paths_are_authorized_within(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        shell_tools.set_authorized_folders([str(d)])
        cmd = f"type {d / 'file.txt'}"
        assert shell_tools._command_paths_are_authorized(cmd) is True

    def test_classify_allows_command_inside_authorized_folder(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        shell_tools.set_authorized_folders([str(d)])
        f = d / "file.txt"
        is_safe, reason = shell_tools._classify_shell_command(f"type {f}")
        assert is_safe is True, reason

    def test_classify_still_blocks_network_inside_authorized_folder(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        shell_tools.set_authorized_folders([str(d)])
        is_safe, reason = shell_tools._classify_shell_command("curl http://example.com")
        assert is_safe is False

    def test_init_tools_library_reads_authorized_folders(self, tmp_path):
        d = tmp_path / "shared"
        d.mkdir()
        shell_tools.init_tools_library({"authorized_folders": [str(d)]})
        assert str(d.resolve()) in shell_tools._AUTHORIZED_FOLDERS
