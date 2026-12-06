
"""Regression tests for the enhanced vLLM LLM binding.

Covers the managed-vs-external deployment modes, the managed models folder,
LRU capacity eviction, the idle watchdog, the disk-scanning ``list_models``,
and the Hugging Face / zoo download helpers — all with network and process
side effects stubbed so the tests run hermetically.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from lollms_client.llm_bindings.vllm import VLLMBinding


DESC_PATH = Path(__file__).resolve().parents[1] / "src" / "lollms_client" / "llm_bindings" / "vllm" / "description.yaml"


# ── description.yaml contract ────────────────────────────────────────────────

@pytest.fixture(scope="module")
def desc() -> dict:
    assert DESC_PATH.exists(), f"missing description.yaml at {DESC_PATH}"
    with open(DESC_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_description_declares_deployment_modes(desc):
    globals_ = {p["name"]: p for p in desc.get("global_input_parameters", [])}
    assert globals_["deployment_mode"]["default"] == "managed"
    assert set(globals_["deployment_mode"]["options"]) == {"managed", "external"}
    for expected in ("host_address", "models_folder", "max_active_models", "idle_timeout"):
        assert expected in globals_


def test_description_unifies_profile_parameters_under_model_input(desc):
    """``model_input_parameters`` is the single canonical block that carries both
    the model identity and every per-profile launch knob; the legacy
    ``model_profiles_input_parameters`` block must be gone."""
    assert "model_profiles_input_parameters" not in desc, (
        "per-profile params must be folded into model_input_parameters"
    )
    names = {p["name"] for p in desc.get("model_input_parameters", [])}
    for expected in ("model_name", "glm_image_embedding", "video_enabled",
                     "supported_reasoning_efforts", "tensor_parallel_size",
                     "gpu_memory_utilization", "max_model_len", "kv_cache_dtype",
                     "tool_call_parser", "reasoning_parser"):
        assert expected in names


def test_profile_schema_filters_framework_managed_keys():
    """The profile schema must expose the raw per-model knobs while the profile
    system keeps identity/multimodal flags (model_name, video_enabled, ...) as
    first-class attributes instead of raw binding_config extras."""
    from lollms_client.lollms_config_cli_env import _get_model_profile_schema

    names = [p["name"] for p in _get_model_profile_schema("llm", "vllm")]
    # Framework-managed keys are stripped from the extra-params schema.
    for managed in ("model_name", "video_enabled", "supported_reasoning_efforts"):
        assert managed not in names
    # Raw launch knobs must survive.
    for knob in ("tensor_parallel_size", "kv_cache_dtype", "tool_call_parser",
                 "reasoning_parser", "glm_image_embedding"):
        assert knob in names
    by_name = {p["name"]: p for p in _get_model_profile_schema("llm", "vllm")}
    assert by_name["tensor_parallel_size"]["default"] == 1
    assert by_name["enable_prefix_caching"]["default"] is True


def test_description_presets_are_well_formed(desc):
    presets = desc.get("presets", [])
    assert presets, "expected at least one recipe preset"
    for preset in presets:
        assert preset.get("id") and preset.get("title")
        assert isinstance(preset.get("parameters"), dict) and preset["parameters"]


def test_description_pull_model_exposes_templates_and_zoo(desc):
    pull_cmd = next(c for c in desc.get("commands", []) if c.get("name") == "pull_model")
    assert pull_cmd.get("templates"), "pull_model must expose template recipes"
    zoo = pull_cmd.get("zoo", {})
    assert zoo.get("models"), "pull_model must expose a model zoo"
    for entry in zoo["models"].values():
        assert entry.get("repo")
        assert entry.get("variants")


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def models_dir(tmp_path) -> Path:
    return tmp_path / "vllm_models"


def _make_binding(models_dir: Path, **kwargs) -> VLLMBinding:
    kwargs.setdefault("idle_timeout", 0)  # never start the watchdog by default
    return VLLMBinding(models_folder=str(models_dir), **kwargs)


# ── Deployment modes ─────────────────────────────────────────────────────────

def test_managed_mode_creates_models_folder(models_dir):
    binding = _make_binding(models_dir)
    try:
        assert binding.deployment_mode == "managed"
        assert binding.managed_mode is True
        assert models_dir.is_dir()
        assert binding.servers_dir.is_dir()
    finally:
        binding._watchdog_stop.set()


def test_external_mode_alias_resolution(models_dir):
    for alias in ("external", "remote", "connect", "client"):
        binding = _make_binding(models_dir, deployment_mode=alias)
        assert binding.deployment_mode == "external"
        assert binding.managed_mode is False
        binding._watchdog_stop.set()


def test_unknown_deployment_mode_falls_back_to_managed(models_dir):
    binding = _make_binding(models_dir, deployment_mode="banana")
    assert binding.deployment_mode == "managed"
    binding._watchdog_stop.set()


def test_external_mode_attaches_to_host_address(models_dir):
    binding = _make_binding(
        models_dir, deployment_mode="external", host_address="http://remote:8000/"
    )
    try:
        assert binding.active_server_info is not None
        # trailing slash stripped, /v1 appended
        assert binding.active_server_info["url"] == "http://remote:8000/v1"
        assert binding.client is not None
    finally:
        binding._watchdog_stop.set()


def test_is_local_reflects_deployment_mode(models_dir):
    managed = _make_binding(models_dir)
    try:
        assert managed.is_local() is True
    finally:
        managed._watchdog_stop.set()

    external = _make_binding(models_dir, deployment_mode="external",
                            host_address="http://remote:8000")
    try:
        assert external.is_local() is False
    finally:
        external._watchdog_stop.set()


# ── Defaults & parsing ───────────────────────────────────────────────────────

def test_defaults_for_capacity_and_idle(models_dir):
    binding = _make_binding(models_dir, idle_timeout=0)
    try:
        assert binding.max_active_models == 1
        assert binding.idle_timeout == 0
    finally:
        binding._watchdog_stop.set()


def test_negative_max_active_models_means_unlimited(models_dir):
    binding = _make_binding(models_dir, max_active_models=-1)
    try:
        assert binding.max_active_models == -1
    finally:
        binding._watchdog_stop.set()


def test_string_reasoning_efforts_are_split(models_dir):
    binding = _make_binding(models_dir, supported_reasoning_efforts="low, high ,max")
    try:
        assert binding.supported_reasoning_efforts == ["low", "high", "max"]
    finally:
        binding._watchdog_stop.set()


# ── LRU capacity eviction ────────────────────────────────────────────────────

def _fake_live_servers(binding: VLLMBinding, names):
    """Registers fake live servers (monkeypatches discovery + kill).

    Returns the list of model names that got killed.
    """
    reg_files = []
    for i, name in enumerate(names):
        rf = binding._get_registry_file(name)
        info = {"model_name": name, "pid": 1000 + i, "port": 8000 + i}
        rf.write_text(json.dumps(info), encoding="utf-8")
        # Ensure a deterministic LRU ordering by mtime.
        import os, time
        os.utime(rf, (time.time() - (len(names) - i) * 10,) * 2)
        reg_files.append((rf, info))

    killed = []
    binding._iter_live_servers = lambda: list(reg_files)  # type: ignore[assignment]
    binding._kill_server = lambda name, info: killed.append(name)  # type: ignore[assignment]
    return killed


def test_capacity_evicts_lru_when_at_cap(models_dir):
    binding = _make_binding(models_dir, max_active_models=2)
    try:
        killed = _fake_live_servers(binding, ["alpha", "beta"])
        binding._ensure_capacity_locked()
        # cap=2, 2 live -> evict exactly 1 (the LRU = alpha, oldest mtime)
        assert killed == ["alpha"]
    finally:
        binding._watchdog_stop.set()


def test_capacity_unlimited_never_evicts(models_dir):
    binding = _make_binding(models_dir, max_active_models=-1)
    try:
        killed = _fake_live_servers(binding, ["alpha", "beta", "gamma"])
        binding._ensure_capacity_locked()
        assert killed == []
    finally:
        binding._watchdog_stop.set()


def test_capacity_noop_when_below_cap(models_dir):
    binding = _make_binding(models_dir, max_active_models=3)
    try:
        killed = _fake_live_servers(binding, ["alpha"])
        binding._ensure_capacity_locked()
        assert killed == []
    finally:
        binding._watchdog_stop.set()


# ── Idle watchdog lifecycle ──────────────────────────────────────────────────

def test_watchdog_disabled_when_idle_timeout_zero(models_dir):
    binding = _make_binding(models_dir, idle_timeout=0)
    try:
        assert binding._watchdog_thread is None
    finally:
        binding._watchdog_stop.set()


def test_watchdog_started_when_managed_and_positive_timeout(models_dir):
    binding = _make_binding(models_dir, idle_timeout=600.0)
    try:
        assert binding._watchdog_thread is not None
        assert binding._watchdog_thread.is_alive()
        assert binding._watchdog_thread.daemon is True
    finally:
        binding._watchdog_stop.set()
        binding._watchdog_thread.join(timeout=2)


# ── list_models disk scan ────────────────────────────────────────────────────

def test_list_models_scans_models_folder(models_dir):
    binding = _make_binding(models_dir)
    try:
        # A downloaded model dir contains config.json; a stray dir does not.
        real_model = models_dir / "Qwen2.5-7B-Instruct"
        real_model.mkdir()
        (real_model / "config.json").write_text("{}", encoding="utf-8")
        (models_dir / "not_a_model").mkdir()

        binding._iter_live_servers = lambda: []  # type: ignore[assignment]
        models = binding.list_models()
        names = {m["model_name"] for m in models}
        assert names == {"Qwen2.5-7B-Instruct"}
        entry = next(m for m in models if m["model_name"] == "Qwen2.5-7B-Instruct")
        assert entry["owned_by"] == "local"
        assert entry["running"] is False
    finally:
        binding._watchdog_stop.set()


# ── Hugging Face download helpers (stubbed) ─────────────────────────────────

def test_pull_model_uses_snapshot_download(models_dir, monkeypatch):
    binding = _make_binding(models_dir)
    try:
        calls = {}

        def fake_snapshot_download(repo_id, local_dir, revision=None, **kw):
            calls["repo_id"] = repo_id
            calls["local_dir"] = local_dir
            calls["revision"] = revision
            assert "local_dir_use_symlinks" not in kw, "deprecated arg must not be forwarded"
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            return local_dir

        monkeypatch.setattr(
            "lollms_client.llm_bindings.vllm.snapshot_download", fake_snapshot_download
        )
        result = binding.pull_model("Qwen/Qwen2.5-7B-Instruct")
        assert result["status"] is True
        assert result["model_name"] == "Qwen__Qwen2.5-7B-Instruct"
        assert calls["repo_id"] == "Qwen/Qwen2.5-7B-Instruct"
        assert Path(calls["local_dir"]).name == "Qwen__Qwen2.5-7B-Instruct"
    finally:
        binding._watchdog_stop.set()


def test_get_zoo_reads_description(models_dir):
    binding = _make_binding(models_dir)
    try:
        zoo = binding.get_zoo()
        assert zoo.get("models")
        assert any("repo" in entry for entry in zoo["models"].values())
    finally:
        binding._watchdog_stop.set()


def test_download_from_zoo_delegates_to_pull_model(models_dir):
    binding = _make_binding(models_dir)
    try:
        captured = {}

        def fake_pull(repo_id, local_name=None, progress_callback=None):
            captured["repo_id"] = repo_id
            captured["local_name"] = local_name
            return {"status": True}

        binding.pull_model = fake_pull  # type: ignore[assignment]
        zoo = binding.get_zoo()
        first_id = next(iter(zoo["models"]))
        result = binding.download_from_zoo(0, model_id=first_id)
        assert result["status"] is True
        assert captured["repo_id"] == zoo["models"][first_id]["repo"]
    finally:
        binding._watchdog_stop.set()


def test_download_from_zoo_rejects_bad_index(models_dir):
    binding = _make_binding(models_dir)
    try:
        zoo = binding.get_zoo()
        first_id = next(iter(zoo["models"]))
        result = binding.download_from_zoo(9999, model_id=first_id)
        assert result["status"] is False
        assert "bounds" in result["message"].lower()
    finally:
        binding._watchdog_stop.set()


# ── ps() enrichment ──────────────────────────────────────────────────────────

def test_ps_reports_live_servers(models_dir, monkeypatch):
    binding = _make_binding(models_dir)
    try:
        binding._iter_live_servers = lambda: [  # type: ignore[assignment]
            (binding._get_registry_file("m1"),
             {"model_name": "m1", "pid": 4242, "port": 8001, "url": "http://h:8001/v1"}),
        ]

        class _FakeMem:
            rss = 256 * 1024 * 1024
            vms = 512 * 1024 * 1024

        class _FakeProc:
            def __init__(self, pid):
                self.pid = pid

            def memory_info(self):
                return _FakeMem()

        monkeypatch.setattr(
            "lollms_client.llm_bindings.vllm.psutil.Process", _FakeProc
        )
        rows = binding.ps()
        assert len(rows) == 1
        assert rows[0]["model_name"] == "m1"
        assert rows[0]["pid"] == 4242
        assert rows[0]["rss_mb"] == 256.0
    finally:
        binding._watchdog_stop.set()


# ── install_vllm guard on Windows-like platforms ────────────────────────────

def test_install_vllm_reports_windows_unsupported(models_dir, monkeypatch):
    binding = _make_binding(models_dir)
    try:
        monkeypatch.setattr(
            "lollms_client.llm_bindings.vllm.platform.system", lambda: "Windows"
        )
        result = binding.install_vllm()
        assert result["status"] is False
        assert "WSL" in result["message"]
    finally:
        binding._watchdog_stop.set()
