
"""Tests for the stable-diffusion.cpp (sdcpp) TTI binding.

Covers the parts that must work without a real binary or network:
  * import/construction is import-safe and implements the full TTI contract
  * GitHub release-asset selection picks the right platform/backend build
  * model flattening moves subfolder downloads to the models root
  * command-help metadata is exposed (via the inherited base helper)
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def _binding(tmp_path, **kwargs):
    from lollms_client.tti_bindings.sdcpp import SDCppBinding

    return SDCppBinding(auto_install=False, sdcpp_data_folder=str(tmp_path), **kwargs)


class TestConstruction:
    def test_import_and_binding_name(self):
        from lollms_client.tti_bindings import sdcpp as mod

        # BindingName is the class attribute name the manager resolves via
        # getattr(module, module.BindingName); the registry name is "sdcpp".
        assert mod.BindingName == "SDCppBinding"
        assert getattr(mod, mod.BindingName).__name__ == "SDCppBinding"

    def test_implements_all_abstract_methods(self, tmp_path):
        b = _binding(tmp_path)
        assert type(b).__abstractmethods__ == frozenset()
        for name in ("generate_image", "edit_image", "list_services",
                     "get_settings", "set_settings", "list_models"):
            assert callable(getattr(b, name))

    def test_is_local_and_services(self, tmp_path):
        b = _binding(tmp_path)
        assert b.is_local() is True
        assert b.list_services()[0]["type"] == "local"

    def test_zoo_is_loaded(self, tmp_path):
        b = _binding(tmp_path)
        zoo = b.get_zoo()
        assert isinstance(zoo, list) and len(zoo) >= 3
        assert all("repo" in e and "file" in e for e in zoo)

    def test_settings_roundtrip(self, tmp_path):
        b = _binding(tmp_path)
        assert b.set_settings({"steps": 30}) is True
        assert b.get_settings()["steps"] == 30


class TestManagerIntegration:
    def test_manager_discovers_and_creates_sdcpp(self, tmp_path):
        from lollms_client.lollms_tti_binding import LollmsTTIBindingManager

        mgr = LollmsTTIBindingManager()
        assert "sdcpp" in mgr.get_available_bindings()

        b = mgr.create_binding("sdcpp", auto_install=False, sdcpp_data_folder=str(tmp_path))
        assert b is not None
        assert type(b).__name__ == "SDCppBinding"
        # self.binding_name must be the registry name, not the class name.
        assert b.binding_name == "sdcpp"


class TestAssetSelection:
    ASSETS = [
        {"name": "sd-master-abc-bin-win-cuda-x64.zip", "browser_download_url": "u1"},
        {"name": "sd-master-abc-bin-win-avx2-x64.zip", "browser_download_url": "u2"},
        {"name": "sd-master-abc-bin-win-vulkan-x64.zip", "browser_download_url": "u3"},
        {"name": "sd-master-abc-bin-Linux-x86_64.zip", "browser_download_url": "u4"},
        {"name": "sd-master-abc-bin-Darwin-macOS-arm64.zip", "browser_download_url": "u5"},
        {"name": "sd-master-abc-bin-Darwin-macOS-x86_64.zip", "browser_download_url": "u6"},
        {"name": "source.tar.gz", "browser_download_url": "u7"},
    ]

    def _pick(self, system, machine, hw):
        from lollms_client.tti_bindings.sdcpp import _select_sdcpp_asset

        a = _select_sdcpp_asset(self.ASSETS, system, machine, hw)
        return a["name"] if a else None

    def test_windows_cuda(self):
        assert self._pick("Windows", "AMD64", "windows-cuda") == "sd-master-abc-bin-win-cuda-x64.zip"

    def test_linux(self):
        assert self._pick("Linux", "x86_64", "linux-cuda") == "sd-master-abc-bin-Linux-x86_64.zip"

    def test_macos_arm64(self):
        assert self._pick("Darwin", "arm64", "macos-metal") == "sd-master-abc-bin-Darwin-macOS-arm64.zip"

    def test_macos_x64(self):
        assert self._pick("Darwin", "x86_64", "macos") == "sd-master-abc-bin-Darwin-macOS-x86_64.zip"

    def test_no_match_returns_none(self):
        assert self._pick("FreeBSD", "sparc", "") is None


class TestFlatten:
    def test_moves_subfolder_model_to_root(self, tmp_path):
        b = _binding(tmp_path)
        # Place the file inside a subfolder of the binding's models dir.
        sub = b.models_dir / "sub"
        sub.mkdir(parents=True, exist_ok=True)
        f = sub / "flux.gguf"
        f.write_bytes(b"x")
        out = b._flatten_into_models_dir(f)
        assert out == b.models_dir / "flux.gguf"
        assert out.exists() and not f.exists()


class TestCommandHelp:
    def test_commands_have_help(self, tmp_path):
        b = _binding(tmp_path)
        helps = b.get_command_help()
        names = {h["name"] for h in helps}
        # The description.yaml declares these maintenance commands.
        assert {"install_sdcpp", "update", "pull_model", "unload_model"} <= names
        pull = b.get_command_help("pull_model")
        assert pull["templates"], "pull_model should expose one-click templates"
        assert pull["parameters"][0]["mandatory"] is True
