
"""Regression tests: a TTV render is never killed on a nominal timeout budget
unless the operator asked for one.

Policy:
  * omitted timeout                     → env LOLLMS_TTV_TIMEOUT, else 900s
  * explicit ``None`` / 0 / "none"/"off" → NO deadline (unbounded)
  * full_access (LOLLMS_TTV_AUTONOMY_LEVEL) → NO deadline
  * per-request ``timeout=`` overrides the binding timeout (previously the
    kwarg was silently dropped — the old error message advised a parameter
    that did not exist)
  * a positive timeout still raises TimeoutError / reaches requests
"""

from __future__ import annotations

import pytest

from lollms_client.ttv_bindings.lollms import LollmsTTVBinding


class _FakeResp:
    def __init__(self, status=200, payload=None, content=b"MP4"):
        self.status_code = status
        self._payload = payload or {}
        self.content = content
        self.text = ""

    def json(self):
        return self._payload


class _RecordingSession:
    """Captures every ``timeout=`` handed to requests."""

    def __init__(self, job_states=("completed",)):
        self.calls = []
        self._states = list(job_states)
        self.headers = {}

    def post(self, url, **kwargs):
        self.calls.append(("post", url, kwargs.get("timeout")))
        if url.endswith("/videos/sync"):
            return _FakeResp(200)
        return _FakeResp(200, {"id": "job1", "status": "queued"})

    def get(self, url, **kwargs):
        self.calls.append(("get", url, kwargs.get("timeout")))
        if url.endswith("/content"):
            return _FakeResp(200)
        state = self._states.pop(0) if self._states else "completed"
        return _FakeResp(200, {"id": "job1", "status": state})

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LOLLMS_TTV_TIMEOUT", raising=False)
    monkeypatch.delenv("LOLLMS_TTV_AUTONOMY_LEVEL", raising=False)


def test_default_timeout_is_900():
    assert LollmsTTVBinding().timeout == 900.0


@pytest.mark.parametrize("token", [None, 0, "none", "off", "unlimited", "disabled"])
def test_explicit_tokens_disable_the_deadline(token):
    assert LollmsTTVBinding(timeout=token).timeout is None


@pytest.mark.parametrize("token,expected", [(1800, 1800.0), ("1800", 1800.0)])
def test_positive_timeout_is_honoured(token, expected):
    assert LollmsTTVBinding(timeout=token).timeout == expected
    assert LollmsTTVBinding(timeout=token).timeout == expected


def test_env_override(monkeypatch):
    monkeypatch.setenv("LOLLMS_TTV_TIMEOUT", "2400")
    assert LollmsTTVBinding().timeout == 2400.0
    monkeypatch.setenv("LOLLMS_TTV_TIMEOUT", "off")
    assert LollmsTTVBinding().timeout is None


def test_full_access_disables_timeout(monkeypatch):
    monkeypatch.setenv("LOLLMS_TTV_AUTONOMY_LEVEL", "full_access")
    assert LollmsTTVBinding(timeout=300).timeout is None


def test_sync_request_passes_none_timeout():
    binding = LollmsTTVBinding(timeout="none")
    binding._session = _RecordingSession()
    binding.generate_video("a cat surfing")
    call = [c for c in binding._session.calls if c[1].endswith("/videos/sync")][0]
    assert call[2] is None


def test_per_request_timeout_overrides_instance():
    binding = LollmsTTVBinding(timeout=300)
    binding._session = _RecordingSession()
    binding.generate_video("x", timeout=1800)
    call = [c for c in binding._session.calls if c[1].endswith("/videos/sync")][0]
    assert call[2] == 1800.0


def test_per_request_none_disables_instance_timeout():
    binding = LollmsTTVBinding(timeout=300)
    binding._session = _RecordingSession()
    binding.generate_video("x", timeout=None)
    call = [c for c in binding._session.calls if c[1].endswith("/videos/sync")][0]
    assert call[2] is None


def test_async_unbounded_completes():
    binding = LollmsTTVBinding(timeout="off", mode="async")
    binding._session = _RecordingSession(job_states=("queued", "running", "completed"))
    assert binding.generate_video("a dog") == b"MP4"


def test_async_positive_deadline_still_raises():
    binding = LollmsTTVBinding(timeout=0.05, mode="async", poll_interval=0.02)
    binding._session = _RecordingSession(job_states=("queued",) * 20)
    with pytest.raises(TimeoutError):
        binding.generate_video("a dog")
