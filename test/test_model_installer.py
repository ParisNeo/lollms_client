
"""Tests for the unified LocalModelInstaller (Model Zoo revamp)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="module")
def installer():
    from lollms_client.lollms_model_installer import LocalModelInstaller
    return LocalModelInstaller()


@pytest.fixture(scope="module")
def hw16():
    from lollms_client.lollms_config_simple import HardwareProfile
    return HardwareProfile(
        platform_name="linux", has_cuda=True, gpu_name="Test GPU",
        vram_gb=16.0, unified_memory=False, system_ram_gb=32.0,
    )


def _inst_with(hw):
    from lollms_client.lollms_model_installer import LocalModelInstaller
    return LocalModelInstaller(hardware=hw)


class TestCatalog:
    def test_llm_catalog_non_empty(self, installer):
        entries = installer.list(modality="llm", only_fitting=False)
        assert entries, "LLM zoo must not be empty"
        assert all(e.id and e.title and e.artifacts for e in entries)

    def test_new_models_present(self, installer):
        ids = {e.family for e in installer.list(modality="llm")}
        # the 7 models added to the llama.cpp zoo must surface here
        for fam in ("Gemma 4 12B", "Gemma 4 26B-A4B", "Qwen 3.6 35B-A3B",
                    "Qwen 3.5 9B", "Ministral 3 14B", "gpt-oss-20b",
                    "Liquid LFM2.5-24B-A2B"):
            assert fam in ids, f"missing {fam}"

    def test_hardware_fit_marks_entries(self, hw16):
        inst = _inst_with(hw16)
        entries = inst.list(modality="llm", only_fitting=False)
        assert all(e.fits is not None for e in entries)
        assert any(e.fits for e in entries)

    def test_limited_hardware_excludes_big_models(self):
        from lollms_client.lollms_config_simple import HardwareProfile
        hw = HardwareProfile("linux", True, "small", 6.0, False, 16.0)
        inst = _inst_with(hw)
        fitting = inst.list(modality="llm", only_fitting=True)
        assert all((e.size_gb or 0) + 1.5 <= 6.0 for e in fitting)


class TestPlanAndEvents:
    def test_plan_has_steps_and_total(self, hw16):
        inst = _inst_with(hw16)
        entry = inst.list(modality="llm", only_fitting=True)[0]
        plan = inst.plan(entry)
        labels = [s for s, _ in plan.steps]
        assert any("Download weights" in s for s in labels)
        assert any("Register model profile" in s for s in labels)
        assert plan.total_gb >= 0

    def test_install_without_download_emits_profile_and_done(self, hw16):
        inst = _inst_with(hw16)
        entry = inst.list(modality="llm", only_fitting=True)[0]
        cfg = {}
        events = list(inst.install(entry, config_map=cfg, install_runtime=False, download=False))
        stages = [ev["stage"] for ev in events]
        assert stages[0] == "start" and stages[-1] == "done"
        assert "profile" in stages
        assert any(k.startswith("LLM_PROFILES_MASTER_") for k in cfg)


class TestHardwareAdaptation:
    def test_small_card_downscales_context(self):
        from lollms_client.lollms_config_simple import HardwareProfile
        hw = HardwareProfile("linux", True, "small", 8.0, False, 16.0)
        inst = _inst_with(hw)
        entries = inst.list(modality="llm", only_fitting=False)
        gemma = next((e for e in entries if e.family == "Gemma 4 12B"), None)
        assert gemma is not None
        assert gemma.resolved_config.get("ctx_size", 0) <= 8192
        assert gemma.resolved_config.get("n_gpu_layers") in (-1, 0)

    def test_16gb_respects_budget(self, hw16):
        inst = _inst_with(hw16)
        entries = inst.list(modality="llm", only_fitting=False)
        gemma = next(e for e in entries if e.family == "Gemma 4 12B")
        assert gemma.resolved_config.get("ctx_size", 0) <= 32768
        assert gemma.resolved_config.get("cache_type_k") == "q8_0"


class TestMixin:
    def test_zoo_capable_mixin_present(self):
        from lollms_client import ZooCapableMixin
        assert ZooCapableMixin is not None

    def test_llama_cpp_has_mixin(self):
        from lollms_client.llm_bindings.llama_cpp_server import LlamaCppServerBinding
        assert any(b.__name__ == "ZooCapableMixin" for b in LlamaCppServerBinding.__mro__)

    def test_sdcpp_has_mixin(self):
        from lollms_client.tti_bindings.sdcpp import SDCppBinding
        assert any(b.__name__ == "ZooCapableMixin" for b in SDCppBinding.__mro__)
