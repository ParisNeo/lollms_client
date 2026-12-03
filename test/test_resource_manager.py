
"""
Unit tests for the process-wide resource coordination layer.

Covers three layers without loading any heavy dependency (no torch, no model):

1. ``ResourceManager`` semantics — registration, priority ordering, idle grace,
   LLM protection, footprint telemetry, and release delegation.
2. The ``LollmsBaseBinding`` resource contract — automatic registration,
   priority derivation from ``binding_dir``, and ``release_resources`` →
   ``unload_model`` delegation.
3. Each modality binding exposes a coherent contract (``is_local``,
   ``resource_priority``, ``resource_footprint``, ``release_resources``) so the
   coordinator can reason about it. These are checked structurally on the class,
   never by constructing the binding (which would spawn daemons).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lollms_client.lollms_resource_manager import (
    ResourceManager,
    ResourceFootprint,
    get_resource_manager,
    PRIORITY_CRITICAL,
    PRIORITY_NORMAL,
    PRIORITY_LOW,
)


# ── Test doubles ─────────────────────────────────────────────────────────────


class _FakeHolder:
    """A minimal, well-behaved local resource holder used as a test double."""

    def __init__(
        self,
        priority: int = PRIORITY_NORMAL,
        *,
        loaded: bool = True,
        release_succeeds: bool = True,
        device: str = "cuda",
        estimated_bytes: int = 0,
    ):
        self._priority = priority
        self._loaded = loaded
        self._release_succeeds = release_succeeds
        self._device = device
        self._estimated_bytes = estimated_bytes
        self.release_calls = 0

    def resource_priority(self) -> int:
        return self._priority

    def resource_footprint(self) -> ResourceFootprint:
        return ResourceFootprint(
            device=self._device,
            estimated_bytes=self._estimated_bytes,
            loaded=self._loaded,
        )

    def release_resources(self) -> bool:
        self.release_calls += 1
        if not self._release_succeeds:
            return False
        self._loaded = False
        return True


@pytest.fixture(autouse=True)
def _fresh_manager(monkeypatch):
    """Give every test a brand-new singleton with a clean registration table."""
    fresh = ResourceManager()
    monkeypatch.setattr(ResourceManager, "_instance", fresh)
    yield fresh
    # Reset again so a leaked registration never affects the next test.
    monkeypatch.setattr(ResourceManager, "_instance", ResourceManager())


# ── Singleton behavior ───────────────────────────────────────────────────────


def test_instance_is_singleton():
    a = ResourceManager.instance()
    b = ResourceManager.instance()
    assert a is b


def test_get_resource_manager_matches_instance():
    assert get_resource_manager() is ResourceManager.instance()


# ── Registration ─────────────────────────────────────────────────────────────


def test_register_then_unregister_removes_holder(_fresh_manager):
    holder = _FakeHolder()
    _fresh_manager.register("x", holder)
    assert any(e["name"] == "x" for e in _fresh_manager.snapshot())
    _fresh_manager.unregister("x")
    assert not any(e["name"] == "x" for e in _fresh_manager.snapshot())


def test_register_replaces_existing_holder(_fresh_manager):
    first = _FakeHolder(device="cpu")
    second = _FakeHolder(device="cuda")
    _fresh_manager.register("x", first)
    _fresh_manager.register("x", second)
    snapshot = _fresh_manager.snapshot()
    entry = next(e for e in snapshot if e["name"] == "x")
    assert entry["device"] == "cuda"


def test_unregister_absent_is_noop(_fresh_manager):
    _fresh_manager.unregister("does_not_exist")
    assert _fresh_manager.snapshot() == []


# ── Snapshot telemetry ───────────────────────────────────────────────────────


def test_snapshot_reports_priority_and_footprint(_fresh_manager):
    _fresh_manager.register(
        "llm", _FakeHolder(PRIORITY_CRITICAL, device="cuda", estimated_bytes=8_000)
    )
    _fresh_manager.register(
        "stt", _FakeHolder(PRIORITY_NORMAL, loaded=False, device="cpu")
    )
    snapshot = {e["name"]: e for e in _fresh_manager.snapshot()}

    assert snapshot["llm"]["priority"] == PRIORITY_CRITICAL
    assert snapshot["llm"]["device"] == "cuda"
    assert snapshot["llm"]["estimated_bytes"] == 8_000
    assert snapshot["llm"]["loaded"] is True

    assert snapshot["stt"]["priority"] == PRIORITY_NORMAL
    assert snapshot["stt"]["loaded"] is False


def test_snapshot_tolerates_raising_holder(_fresh_manager):
    class _Broken:
        def resource_priority(self):
            raise RuntimeError("boom")

        def resource_footprint(self):
            raise RuntimeError("boom")

        def release_resources(self):
            raise RuntimeError("boom")

    _fresh_manager.register("broken", _Broken())
    # Snapshot must degrade, not raise; priority falls back to LOW.
    snapshot = _fresh_manager.snapshot()
    entry = next(e for e in snapshot if e["name"] == "broken")
    assert entry["priority"] == PRIORITY_LOW


# ── Capacity coordination semantics ──────────────────────────────────────────


def test_ensure_capacity_never_releases_requester(_fresh_manager):
    requester = _FakeHolder(PRIORITY_NORMAL)
    other = _FakeHolder(PRIORITY_NORMAL)
    _fresh_manager.register("requester", requester)
    _fresh_manager.register("other", other)

    _fresh_manager.ensure_capacity("requester")

    assert requester.release_calls == 0
    assert other.release_calls == 1


def test_ensure_capacity_protects_critical_llm_from_normal_requester(
    _fresh_manager,
):
    llm = _FakeHolder(PRIORITY_CRITICAL)
    stt = _FakeHolder(PRIORITY_NORMAL, loaded=False)
    _fresh_manager.register("llm", llm)
    _fresh_manager.register("stt", stt)

    _fresh_manager.ensure_capacity("stt")

    # STT requesting room must never evict the critical LLM.
    assert llm.release_calls == 0


def test_ensure_capacity_lets_llm_evict_idle_lower_tier(_fresh_manager):
    llm = _FakeHolder(PRIORITY_CRITICAL)
    tts = _FakeHolder(PRIORITY_NORMAL)
    _fresh_manager.register("llm", llm)
    _fresh_manager.register("tts", tts)

    _fresh_manager.ensure_capacity("llm")

    assert tts.release_calls == 1


def test_ensure_capacity_skips_unloaded_holders(_fresh_manager):
    requester = _FakeHolder(PRIORITY_CRITICAL)
    idle = _FakeHolder(PRIORITY_NORMAL, loaded=False)
    _fresh_manager.register("requester", requester)
    _fresh_manager.register("idle", idle)

    _fresh_manager.ensure_capacity("requester")

    assert idle.release_calls == 0


def test_ensure_capacity_orders_by_ascending_priority(_fresh_manager):
    """LOW-value holders are released before NORMAL ones."""
    release_order: list[str] = []

    def make(name, priority):
        holder = _FakeHolder(priority)

        orig_release = holder.release_resources

        def _tracked():
            release_order.append(name)
            return orig_release()

        holder.release_resources = _tracked  # type: ignore[assignment]
        return holder

    requester = _FakeHolder(PRIORITY_CRITICAL)
    _fresh_manager.register("requester", requester)
    _fresh_manager.register("normal_holder", make("normal_holder", PRIORITY_NORMAL))
    _fresh_manager.register("low_holder", make("low_holder", PRIORITY_LOW))

    _fresh_manager.ensure_capacity("requester")

    assert release_order == ["low_holder", "normal_holder"]


def test_ensure_capacity_respects_idle_grace(_fresh_manager):
    requester = _FakeHolder(PRIORITY_CRITICAL)
    recently_used = _FakeHolder(PRIORITY_NORMAL)
    _fresh_manager.register("requester", requester)
    _fresh_manager.register("recently_used", recently_used)
    _fresh_manager.mark_used("recently_used")

    # A large idle grace means the just-used holder must NOT be reclaimed.
    _fresh_manager.ensure_capacity("requester", idle_grace_s=60.0)

    assert recently_used.release_calls == 0


def test_ensure_capacity_allow_llm_release_opt_in(_fresh_manager):
    llm = _FakeHolder(PRIORITY_CRITICAL)
    requester = _FakeHolder(PRIORITY_CRITICAL)
    _fresh_manager.register("llm", llm)
    _fresh_manager.register("requester", requester)

    _fresh_manager.ensure_capacity("requester", allow_llm_release=True)

    assert llm.release_calls == 1


def test_ensure_capacity_unknown_requester_is_safe(_fresh_manager):
    """A caller that never registered must not crash and may still reclaim."""
    other = _FakeHolder(PRIORITY_NORMAL)
    _fresh_manager.register("other", other)

    # Must not raise even though "ghost" was never registered.
    _fresh_manager.ensure_capacity("ghost")
    assert other.release_calls == 1


def test_ensure_capacity_does_not_release_when_release_fails(_fresh_manager):
    """A holder that cannot release does not falsely count as freed."""
    failing = _FakeHolder(PRIORITY_NORMAL, release_succeeds=False)
    requester = _FakeHolder(PRIORITY_CRITICAL)
    _fresh_manager.register("failing", failing)
    _fresh_manager.register("requester", requester)

    _fresh_manager.ensure_capacity("requester")

    assert failing.release_calls == 1
    # The holder is still loaded after a failed release.
    assert failing.resource_footprint().loaded is True


# ── LollmsBaseBinding contract ───────────────────────────────────────────────


def _make_local_binding(binding_dir_parts):
    """Builds a minimal concrete local binding with an injected binding_dir."""
    from lollms_client.lollms_base_binding import LollmsBaseBinding

    class _LocalBinding(LollmsBaseBinding):
        def __init__(self, **kwargs):
            super().__init__(binding_name="test_local", **kwargs)
            self._loaded = True

        def list_models(self):
            return ["test"]

        def is_local(self):
            return True

        def is_model_loaded(self, model_name=None):
            return self._loaded

        def get_loaded_models(self):
            return ["test"] if self._loaded else []

        def unload_model(self, model_name=None):
            self._loaded = False
            return True

    binding = _LocalBinding(lollms_data_folder=Path.cwd() / ".pytest_rm_data")
    # Inject the directory parts the priority derivation inspects.
    binding.binding_dir = Path(*binding_dir_parts)
    return binding


def test_base_binding_auto_registers(_fresh_manager):
    binding = _make_local_binding(["pkg", "stt_bindings", "whisper"])
    names = {e["name"] for e in _fresh_manager.snapshot()}
    assert "test_local" in names
    # Keep the binding alive so its registration entry stays valid.
    assert binding is not None


def test_base_binding_llm_dir_derives_critical_priority():
    binding = _make_local_binding(["pkg", "llm_bindings", "ollama"])
    assert binding.resource_priority() == PRIORITY_CRITICAL


def test_base_binding_modality_dir_derives_normal_priority():
    binding = _make_local_binding(["pkg", "stt_bindings", "whisper"])
    assert binding.resource_priority() == PRIORITY_NORMAL


def test_base_binding_remote_is_normal_priority():
    """Remote bindings hold no local memory; priority is NORMAL, not CRITICAL."""

    class _RemoteBinding:
        def __init__(self):
            from lollms_client.lollms_base_binding import LollmsBaseBinding

            # Reuse the unbound method to test the pure-priority derivation.
            self._priority_fn = LollmsBaseBinding.resource_priority
            self.binding_dir = Path("pkg") / "llm_bindings" / "openai"

        def is_local(self):
            return False

    remote = _RemoteBinding()
    # A remote binding that lives under llm_bindings must NOT be critical.
    assert remote._priority_fn(remote) == PRIORITY_NORMAL


def test_base_binding_release_delegates_to_unload():
    binding = _make_local_binding(["pkg", "stt_bindings", "whisper"])
    assert binding.has_active_resources() is True
    assert binding.release_resources() is True
    assert binding.has_active_resources() is False


def test_base_binding_release_returns_false_when_idle():
    binding = _make_local_binding(["pkg", "stt_bindings", "whisper"])
    binding.unload_model()
    assert binding.release_resources() is False


def test_base_binding_footprint_reports_loaded_state():
    binding = _make_local_binding(["pkg", "stt_bindings", "whisper"])
    footprint = binding.resource_footprint()
    assert isinstance(footprint, ResourceFootprint)
    assert footprint.loaded is True


def test_base_binding_request_capacity_and_mark_used_do_not_raise():
    binding = _make_local_binding(["pkg", "llm_bindings", "ollama"])
    # Both helpers must be best-effort and never raise.
    binding.request_capacity(needed_bytes=0)
    binding.mark_resource_used()


# ── Modality binding contract presence (structural) ──────────────────────────


_BINDING_CONTRACT = (
    "is_local",
    "is_model_loaded",
    "has_active_resources",
    "get_loaded_models",
    "unload_model",
    "resource_priority",
    "resource_footprint",
    "release_resources",
)


@pytest.mark.parametrize(
    "module_path,class_name",
    [
        ("lollms_client.stt_bindings.whisper", "WhisperSTTBinding"),
        ("lollms_client.tts_bindings.bark", "BarkClientBinding"),
        ("lollms_client.tts_bindings.piper_tts", "PiperClientBinding"),
        ("lollms_client.tts_bindings.xtts", "XTTSClientBinding"),
        ("lollms_client.tts_bindings.vibevoice", "VibeVoiceBinding"),
        ("lollms_client.tti_bindings.diffusers", "DiffusersTTIBinding"),
        ("lollms_client.tti_bindings.gguf_diffusion", "GGUFDiffusion"),
    ],
)
def test_modality_binding_exposes_coherent_contract(module_path, class_name):
    """
    Every modality binding must expose the full resource contract so the
    coordinator can reason about it. Checked on the class (never constructed,
    so no daemon/venv/model is spawned during testing).
    """
    import importlib

    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)

    for method_name in _BINDING_CONTRACT:
        assert hasattr(cls, method_name), (
            f"{class_name} is missing the resource contract method "
            f"'{method_name}'"
        )


def test_modality_binding_overrides_report_normal_priority():
    """
    Each modality binding's own ``resource_priority`` must report NORMAL
    (never CRITICAL — that tier is reserved for LLM bindings).
    """
    from lollms_client.tts_bindings.bark import BarkClientBinding
    from lollms_client.tts_bindings.piper_tts import PiperClientBinding
    from lollms_client.tts_bindings.xtts import XTTSClientBinding
    from lollms_client.tts_bindings.vibevoice import VibeVoiceBinding
    from lollms_client.tti_bindings.diffusers import DiffusersTTIBinding
    from lollms_client.tti_bindings.gguf_diffusion import GGUFDiffusion
    from lollms_client.stt_bindings.whisper import WhisperSTTBinding

    # Call the unbound method against a bare instance shell (no __init__).
    for cls in (
        BarkClientBinding,
        PiperClientBinding,
        XTTSClientBinding,
        VibeVoiceBinding,
        DiffusersTTIBinding,
        GGUFDiffusion,
        WhisperSTTBinding,
    ):
        shell = cls.__new__(cls)
        assert shell.resource_priority() == PRIORITY_NORMAL, (
            f"{cls.__name__}.resource_priority() must be PRIORITY_NORMAL"
        )
