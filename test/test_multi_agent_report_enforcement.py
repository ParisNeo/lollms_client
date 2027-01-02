
"""Behavioral tests for multi-agent worker report enforcement.

Covers the harness changes that make a worker's <report> mandatory:
  1. _is_missing_report() detection
  2. worker_runner seam: success=False for an empty/control-tag-only report
  3. _spawn_worker: a worker that ends without a <report> is firmly re-prompted
     once (tool-free) and the re-prompt's report is adopted
  4. _run_orchestrator: a still-missing report is fed to the orchestrator as
     [WORKER REPORT MISSING] so it must decide the next move
  5. _run_single_worker: fallback text names the failed re-prompt
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_agentic import harness as H
from lollms_client.lollms_agentic.harness import (
    MultiAgentHarness,
    WorkerResult,
    _is_missing_report,
)


def _prefs(**over):
    base = dict(
        enable_multi_agent_mode=True,
        ma_max_rounds=3,
        ma_worker_rounds=2,
        ma_max_agents=4,
        ma_max_total_rounds=20,
        reasoning_effort=None,
        workspace_path=str(Path(__file__).parent),
        _ma_chat_kwargs={},
        _ma_worker_chat_kwargs={},
    )
    base.update(over)
    return SimpleNamespace(**base)


class _FakeRankingEntry:
    def __init__(self, alias="m1", model_name="m1"):
        self.alias = alias
        self.model_name = model_name


class _FakeRanking:
    limits = {}
    is_active = True
    models = []

    def active_models(self):
        return []

    def ranked(self):
        return []

    def resolve_model(self, model, fallback_role=""):
        return _FakeRankingEntry()

    def by_alias(self):
        return {}

    def best_for(self, role):
        return _FakeRankingEntry()


def _harness(**prefs_over):
    prefs = _prefs(**prefs_over)
    personality = SimpleNamespace(workspace_path=str(Path(__file__).parent))
    client = SimpleNamespace()
    h = MultiAgentHarness(
        personality,
        client,
        prefs,
        ranking=_FakeRanking(),
        callback=lambda *a, **k: None,
    )
    return h


# ── 1. detection helper ────────────────────────────────────────────────────

@pytest.mark.parametrize("text", ["", "   ", "<done/>", "<end/>", "<done/><end/>",
                                  '<extend rounds="2"/>', "<done/>\n<end/>"])
def test_is_missing_report_true_for_empty_and_control_only(text):
    assert _is_missing_report(text) is True


def test_is_missing_report_false_for_real_report():
    assert _is_missing_report(
        "Inspected src/render.rs; pdfium loads lazily. No files changed."
    ) is False


# ── 2. worker_runner seam ─────────────────────────────────────────────────

def test_worker_runner_empty_report_is_not_success():
    h = _harness()
    h.worker_runner = lambda payload: {"response": "<done/>"}
    wr = h._spawn_worker("worker_1", "coder", "do x", "m1", 2, [])
    assert wr.success is False
    assert _is_missing_report(wr.report)


def test_worker_runner_real_report_is_success():
    h = _harness()
    h.worker_runner = lambda payload: {
        "response": "I checked Cargo.toml and confirmed pdfium-render is used."
    }
    wr = h._spawn_worker("worker_1", "coder", "do x", "m1", 2, [])
    assert wr.success is True


# ── 3. firm re-prompt in _spawn_worker ────────────────────────────────────

class _FakeWorker:
    """Worker personality stub: first chat returns an end-tag only, the
    re-prompt returns a real report."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def chat(self, prompt="", **kw):
        self.calls.append({"prompt": prompt, "kwargs": kw})
        resp = self._responses.pop(0) if self._responses else ""
        return {"response": resp, "rounds": 1, "artefacts": []}


def test_spawn_worker_reprompts_once_for_missing_report(monkeypatch):
    h = _harness()
    fake_worker = _FakeWorker(["<done/>", "I inspected X and changed nothing; all good."])

    # Patch LollmsPersonality construction inside _spawn_worker.
    import lollms_client.lollms_personality.lollms_personality as P
    monkeypatch.setattr(P, "LollmsPersonality", lambda *a, **k: fake_worker, raising=True)
    monkeypatch.setattr(P, "CapabilityFlags", lambda *a, **k: SimpleNamespace(), raising=True)

    wr = h._spawn_worker("worker_1", "coder", "do x", "m1", 2, [])
    assert len(fake_worker.calls) == 2, "expected one initial + one re-prompt turn"
    assert "NEVER DELIVERED YOUR REPORT" in fake_worker.calls[1]["prompt"]
    assert fake_worker.calls[1]["kwargs"].get("max_nb_rounds") == 1
    assert wr.success is True
    assert "inspected X" in wr.report


# ── 4. orchestrator must review a still-missing report ────────────────────

def test_orchestrator_records_missing_report_and_continues():
    h = _harness()
    seen_prompts = []
    # Orchestrator directive stream: spawn worker, then finish.
    replies = [
        "<harness_directive>{\"action\":\"spawn\",\"role\":\"coder\",\"task\":\"t\","
        "\"model\":\"m1\",\"rounds\":2}</harness_directive>",
        "<harness_directive>{\"action\":\"finish\",\"answer\":\"done\","
        "\"validated\":true}</harness_directive>",
    ]

    def _llm_call(prompt):
        seen_prompts.append(prompt)
        return replies.pop(0) if replies else ""

    h.llm_call = _llm_call
    h._llm_call_injected = True
    # Every spawn returns a missing-report worker.
    def _fake_spawn(**kw):
        wr = WorkerResult(
            name=kw["name"], role=kw["role"], model_alias=kw["model_alias"],
            task=kw["task"], report="", rounds=2, budget=2, success=False,
        )
        h.workers.append(wr)          # the real _spawn_worker appends to the roster
        return wr

    h._spawn_worker = _fake_spawn
    decision = H.HarnessDecision(mode="orchestrator", task="do x")
    out = h._run_orchestrator("do x", decision)
    assert out["ma_mode"] == "orchestrator"
    # The missing-report marker must have been appended to the orchestrator
    # history — visible in the prompt the orchestrator saw on its NEXT round.
    assert len(seen_prompts) >= 2
    assert "[WORKER REPORT MISSING" in seen_prompts[1]
    assert "YOU MUST DECIDE THE NEXT MOVE" in seen_prompts[1]
    assert any(w["success"] is False for w in out["workers"])


# ── 5. single_worker fallback text ────────────────────────────────────────

def test_single_worker_fallback_text_on_persistent_missing_report():
    h = _harness()
    h._spawn_worker = lambda **kw: WorkerResult(
        name="worker_1", role="coder", model_alias="m1", task="t",
        report="", rounds=2, budget=2, success=False,
    )
    chunks = []
    h.callback = lambda chunk, msg_type=None, meta=None: chunks.append(chunk) or True
    decision = H.HarnessDecision(mode="single_worker", task="do x")
    out = h._run_single_worker("do x", decision)
    assert "returned NO report" in out["response"]
    assert "firm" in out["response"]

# ── 6. re-prompt must survive injected conflicting chat kwargs ────────────

def test_reprompt_does_not_trip_duplicate_kwarg_error(monkeypatch):
    """The caller may inject a full chat-kwargs dict, including the legacy
    ``max_reasoning_steps`` alias of ``max_nb_rounds``. _chat_kwargs strips the
    conflicts — the firm re-prompt must not raise TypeError."""
    h = _harness(_ma_worker_chat_kwargs={
        "max_reasoning_steps": 5, "max_nb_rounds": 5, "enforce_end_tag": False,
    })
    fake_worker = _FakeWorker(["<done/>", "Done: inspected the tree, nothing changed, no files."])
    import lollms_client.lollms_personality.lollms_personality as P
    monkeypatch.setattr(P, "LollmsPersonality", lambda *a, **k: fake_worker, raising=True)
    monkeypatch.setattr(P, "CapabilityFlags", lambda *a, **k: SimpleNamespace(), raising=True)

    wr = h._spawn_worker("worker_1", "coder", "do x", "m1", 2, [])
    assert len(fake_worker.calls) == 2
    assert wr.success is True
    # the injected *conflicts* were stripped so the explicit re-prompt kwarg
    # (max_nb_rounds=1, enforce_end_tag=True) is the ONLY value passed — no
    # duplicate-kwarg TypeError, and the 1-round re-prompt budget wins.
    re_kw = fake_worker.calls[1]["kwargs"]
    assert "max_reasoning_steps" not in re_kw
    assert re_kw.get("max_nb_rounds") == 1
    assert re_kw.get("enforce_end_tag") is True
