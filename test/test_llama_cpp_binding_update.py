
"""Tests for the llama.cpp server binding install/update pipeline.

Covers the regression where the ``update`` command (declared in
``description.yaml``) could destroy a working installation:

* ``_select_llama_asset`` must pick the right release archive across platforms
  and must never select the auxiliary ``cudart`` runtime pack as the server
  bundle.
* ``_collect_runtime_pack_urls`` must return CUDA runtime packs on Windows only.
* ``update()`` must return the ``{"status", "message"}`` contract declared in
  ``description.yaml``.
* ``update()`` must PRESERVE the existing binary when the install fails.
* ``install_llama_cpp(force=True)`` must atomically promote a valid bundle and
  normalise the executable name.
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lollms_client.llm_bindings import llama_cpp_server as lcs


PLATFORM_NAME = (
    "llama-b4500-bin-win-cpu-x64.zip"
    if sys.platform.startswith("win")
    else "llama-b4500-bin-ubuntu-x64.zip"
)


def _assets() -> list[dict]:
    """Realistic modern llama.cpp release asset list."""
    names = [
        "llama-b4500-bin-win-cpu-x64.zip",
        "llama-b4500-bin-win-cuda-cu12.4-x64.zip",
        "llama-b4500-bin-win-vulkan-x64.zip",
        "llama-b4500-bin-ubuntu-x64.zip",
        "llama-b4500-bin-macos-arm64.zip",
        "llama-b4500-bin-macos-x64.zip",
        "cudart-llama-bin-win-cu12.4-x64.zip",
        "nightly-tag.txt",
    ]
    return [{"name": n, "browser_download_url": f"http://example/{n}"} for n in names]


@pytest.fixture
def binding(tmp_path: Path):
    """Builds a binding without running ``__init__`` (no auto-install/network)."""
    b = object.__new__(lcs.LlamaCppServerBinding)
    b.bin_dir = tmp_path / "bin"
    b.bin_dir.mkdir(parents=True)
    b.models_dir = tmp_path / "models"
    b.servers_dir = b.models_dir / "servers"
    b.servers_dir.mkdir(parents=True)
    b.model_name = None
    return b


class TestAssetSelection:
    def test_windows_cuda_prefers_cuda_bundle(self):
        chosen = lcs._select_llama_asset(_assets(), "Windows", "AMD64", "cuda")
        assert chosen is not None
        assert "cuda" in chosen["name"].lower()
        assert "cudart" not in chosen["name"].lower()

    def test_windows_cpu_prefers_cpu_bundle(self):
        chosen = lcs._select_llama_asset(_assets(), "Windows", "AMD64", "cpu")
        assert chosen is not None
        assert "cpu" in chosen["name"].lower()
        assert "cuda" not in chosen["name"].lower()

    def test_linux_x64_selects_ubuntu_bundle(self):
        chosen = lcs._select_llama_asset(_assets(), "Linux", "x86_64", "cpu")
        assert chosen is not None
        assert "ubuntu" in chosen["name"].lower()

    def test_macos_arm64_selects_arm_bundle(self):
        chosen = lcs._select_llama_asset(_assets(), "Darwin", "arm64", "macos")
        assert chosen is not None
        assert "arm64" in chosen["name"].lower()

    def test_macos_x64_selects_intel_bundle(self):
        chosen = lcs._select_llama_asset(_assets(), "Darwin", "x86_64", "macos")
        assert chosen is not None
        assert "x64" in chosen["name"].lower()

    def test_never_selects_cudart_or_source_only(self):
        for system, machine, hw in [
            ("Windows", "AMD64", "cuda"),
            ("Windows", "AMD64", "cpu"),
            ("Linux", "x86_64", "cpu"),
        ]:
            chosen = lcs._select_llama_asset(_assets(), system, machine, hw)
            assert chosen is not None
            assert not lcs._is_launcher_archive(chosen["name"])

    def test_returns_none_when_no_match(self):
        assets = [{"name": "nightly-tag.txt", "browser_download_url": "u"}]
        assert lcs._select_llama_asset(assets, "Linux", "x86_64", "cpu") is None


class TestRuntimePacks:
    def test_windows_includes_cudart_pack(self):
        urls = lcs._collect_runtime_pack_urls(_assets(), "Windows")
        assert len(urls) == 1
        assert "cudart" in urls[0]

    def test_non_windows_has_no_runtime_packs(self):
        assert lcs._collect_runtime_pack_urls(_assets(), "Linux") == []


class TestLazyMountAccessor:
    """Regression: LLM bindings are lazily loaded; 'update' must be reachable.

    ``LollmsClient.llm`` is ``None`` until the active/default model profile is
    mounted. Administrative command dispatch must not read ``lc.llm`` directly;
    it must go through ``get_llm_binding()`` which mounts lazily. Otherwise the
    command lookup ``hasattr(lc.llm, "update")`` fails on a perfectly valid
    binding and reports "Command 'update' not supported".
    """

    @staticmethod
    def _client_with_lazy_binding():
        from lollms_client.lollms_core import (
            LollmsClient,
            LollmsModelProfile,
            LollmsBindingProfile,
        )

        class _FakeBinding:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def update(self):
                return {"status": True, "message": "ok"}

            def is_local(self):
                return False

        class _FakeManager:
            def __init__(self):
                self.available_bindings = {"llama_cpp_server": _FakeBinding}

            def create_binding(self, binding_name, **kwargs):
                return self.available_bindings[binding_name](**kwargs)

        client = object.__new__(LollmsClient)
        client.llm = None
        client.llms = {}
        client.llm_binding_manager = _FakeManager()
        client.llm_binding_profiles_registry = {
            "llama_cpp": LollmsBindingProfile(
                name="llama_cpp",
                binding_name="llama_cpp_server",
                binding_config={},
            )
        }
        client.llm_model_profiles_registry = {
            "local_llama": LollmsModelProfile(
                name="local_llama",
                binding_profile_name="llama_cpp",
                model_name=None,
            )
        }
        client._binding_init_errors = {}
        client._active_llm_alias = None
        client._ctx_size_cache = {}
        client.debug = False
        client.system_dir = None
        client.ai_name = "ai"
        client.user_name = "user"
        return client

    def test_get_llm_binding_mounts_lazy_binding(self):
        client = self._client_with_lazy_binding()
        assert client.llm is None

        binding = client.get_llm_binding()

        assert binding is not None
        assert hasattr(binding, "update")
        assert client.llm is not None

    def test_ensure_llm_returns_true_after_mount(self):
        client = self._client_with_lazy_binding()
        assert client.ensure_llm() is True
        assert client.llm is not None
        assert hasattr(client.llm, "update")


class TestConstructionResilience:
    def test_construction_survives_failed_auto_install(self, monkeypatch, tmp_path):
        """A missing/uninstallable binary must not abort construction.

        Regression: a failed auto-install used to raise inside ``__init__``,
        leaving ``LollmsClient.llm`` set to ``None``. The admin API then saw
        ``hasattr(service, "update") is False`` and reported
        "Command 'update' not supported by binding 'llama_cpp_server'".
        """
        monkeypatch.setattr(
            lcs.LlamaCppServerBinding,
            "install_llama_cpp",
            lambda self, force=False: {"status": False, "message": "simulated offline"},
            raising=True,
        )
        monkeypatch.setattr(
            lcs.LlamaCppServerBinding,
            "resolve_system_path",
            lambda self, p: tmp_path / Path(p).name,
            raising=True,
        )

        binding = lcs.LlamaCppServerBinding(model_name=None)

        assert binding is not None
        assert hasattr(binding, "update")
        assert hasattr(binding, "update_binaries")
        assert binding._last_error == "simulated offline"


class TestUpdateCommandContract:
    def test_described_command_has_matching_method(self):
        """The 'update' command declared in description.yaml must be callable."""
        assert "update" in lcs.LlamaCppServerBinding.available_commands
        assert callable(getattr(lcs.LlamaCppServerBinding, "update"))
        assert callable(getattr(lcs.LlamaCppServerBinding, "update_binaries"))

    def test_update_failure_preserves_existing_binary(self, binding):
        exe = binding._get_server_executable()
        exe.write_text("OLD_GOOD_BINARY", encoding="utf-8")

        binding.install_llama_cpp = lambda force=False: {
            "status": False,
            "message": "no suitable asset",
        }

        result = binding.update()

        assert result["status"] is False
        assert "update failed" in result["message"].lower()
        assert exe.exists(), "a failed update must never delete a working binary"
        assert exe.read_text(encoding="utf-8") == "OLD_GOOD_BINARY"

    def test_update_success_returns_contract(self, binding):
        binding.install_llama_cpp = lambda force=False: {
            "status": True,
            "message": "llama.cpp updated successfully.",
        }

        result = binding.update()

        assert result == {
            "status": True,
            "message": "llama.cpp binaries have been successfully updated.",
        }

    def test_update_binaries_alias_matches_update(self, binding):
        binding.install_llama_cpp = lambda force=False: {"status": True, "message": "ok"}
        assert binding.update_binaries() == binding.update()


class TestAtomicInstall:
    @staticmethod
    def _zip_bundle(members: dict[str, str]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name, content in members.items():
                zf.writestr(name, content)
        return buf.getvalue()

    def test_install_promotes_valid_bundle(self, binding, monkeypatch):
        payload = self._zip_bundle(
            {"build/bin/llama-server": "NEW_BINARY", "build/bin/ggml.dll": "dll"}
        )

        class _FakeResponse:
            status_code = 200

            def __init__(self, js=None, content=b"", headers=None):
                self._js = js or {}
                self._content = content
                self.headers = headers or {}

            def raise_for_status(self):
                return None

            def json(self):
                return self._js

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def iter_content(self, chunk_size=65536):
                for i in range(0, len(self._content), chunk_size):
                    yield self._content[i : i + chunk_size]

        def fake_get(url, *args, **kwargs):
            if "api.github.com" in url:
                return _FakeResponse(
                    js={
                        "assets": [
                            {
                                "name": PLATFORM_NAME,
                                "browser_download_url": "http://example/dl",
                            }
                        ]
                    }
                )
            return _FakeResponse(
                content=payload, headers={"content-length": str(len(payload))}
            )

        monkeypatch.setattr(lcs.requests, "get", fake_get)

        result = binding.install_llama_cpp(force=True)

        assert result["status"] is True
        exe = binding._get_server_executable()
        assert exe.exists()
        assert exe.read_text(encoding="utf-8") == "NEW_BINARY"
        assert (binding.bin_dir / "ggml.dll").exists()

    def test_install_failure_leaves_binary_untouched(self, binding, monkeypatch):
        exe = binding._get_server_executable()
        exe.write_text("KEEP_ME", encoding="utf-8")

        class _EmptyAssets:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"assets": [{"name": "nightly-tag.txt", "browser_download_url": "u"}]}

        monkeypatch.setattr(lcs.requests, "get", lambda *a, **k: _EmptyAssets())
        # The fallback build enumerator would hit the network again; force it empty.
        monkeypatch.setattr(
            lcs.LlamaCppServerBinding, "_fetch_latest_build_assets", staticmethod(lambda: [])
        )

        result = binding.install_llama_cpp(force=True)

        assert result["status"] is False
        assert exe.exists()
        assert exe.read_text(encoding="utf-8") == "KEEP_ME"
        # No staging leftovers.
        assert not list(binding.bin_dir.glob(".staging_*"))
