
"""Regression tests: long-running executions must never be killed on a host
that cannot prompt (GUI / IDE / CI), and `full_access` disables the timeout.

Policy under test:
  * full_access                      → timeout DISABLED (unbounded wait)
  * execution_timeout_seconds = 0    → timeout DISABLED
  * env LOLLMS_EXECUTE_PYTHON_TIMEOUT = 0/"none"/"off" → DISABLED
  * an operator-CONFIGURED positive slice elapsing → "continue", never kill
  * the 300s default slice still applies when nothing is configured
"""

from __future__ import annotations

import pytest

from lollms_client.tools_bindings.lcp.default_tools.execute_python import TOOLS as ep


@pytest.fixture(autouse=True)
def _restore_ep_state():
    """Every test starts from a clean, unconfigured module state."""
    prev_autonomy = ep.AUTONOMY_LEVEL
    prev_timeout = ep._EXECUTION_TIMEOUT_SECONDS
    prev_handler = ep._CONFIRM_HANDLER
    ep.AUTONOMY_LEVEL = "safe"
    ep._EXECUTION_TIMEOUT_SECONDS = None
    ep._CONFIRM_HANDLER = None
    yield
    ep.AUTONOMY_LEVEL = prev_autonomy
    ep._EXECUTION_TIMEOUT_SECONDS = prev_timeout
    ep._CONFIRM_HANDLER = prev_handler


def test_full_access_disables_timeout():
    ep.AUTONOMY_LEVEL = "full_access"
    assert ep._resolve_execution_timeout() is None


def test_explicit_zero_disables_timeout_in_safe_mode():
    ep.AUTONOMY_LEVEL = "safe"
    ep._EXECUTION_TIMEOUT_SECONDS = 0.0
    assert ep._resolve_execution_timeout() is None


def test_configured_slice_is_honoured():
    ep._EXECUTION_TIMEOUT_SECONDS = 900.0
    assert ep._resolve_execution_timeout() == 900.0


def test_huge_value_capped_at_seven_days():
    ep._EXECUTION_TIMEOUT_SECONDS = 100 * 24 * 3600.0
    assert ep._resolve_execution_timeout() == ep._MAX_TIMEOUT_SECONDS


def test_default_slice_when_nothing_configured(monkeypatch):
    monkeypatch.delenv("LOLLMS_EXECUTE_PYTHON_TIMEOUT", raising=False)
    assert ep._resolve_execution_timeout() == ep._DEFAULT_EXECUTION_TIMEOUT_SECONDS


@pytest.mark.parametrize("token", ["0", "none", "off", "unlimited"])
def test_env_token_disables_timeout(monkeypatch, token):
    monkeypatch.setenv("LOLLMS_EXECUTE_PYTHON_TIMEOUT", token)
    assert ep._resolve_execution_timeout() is None


def test_configured_slice_elapsing_never_kills_in_non_interactive_host():
    """The regression that murdered the training run: a configured slice
    elapsing in a GUI/CI host must keep the child alive, not stop it."""
    ep._EXECUTION_TIMEOUT_SECONDS = 600.0
    ep._CONFIRM_HANDLER = None
    assert ep._timeout_decision_prompt("train.py", 601.0) == "continue"


def test_unconfigured_slice_still_fails_safe_in_headless(monkeypatch):
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "1")
    ep._EXECUTION_TIMEOUT_SECONDS = None
    assert ep._timeout_decision_prompt("train.py", 301.0) == "stop"


def test_handler_arity_dispatch():
    seen = {}

    def one_arg(payload):
        seen["one"] = payload["action_type"]
        return "continue"

    def two_args(payload, elapsed):
        seen["two"] = (payload["action_type"], round(elapsed))
        return True

    def zero_args():
        seen["zero"] = True
        return False

    ep._CONFIRM_HANDLER = one_arg
    assert ep._timeout_decision_prompt("x", 10.0) == "continue"
    assert seen["one"] == "timeout"

    ep._CONFIRM_HANDLER = two_args
    assert ep._timeout_decision_prompt("x", 10.0) == "continue"
    assert seen["two"] == ("timeout", 10)

    ep._CONFIRM_HANDLER = zero_args
    assert ep._timeout_decision_prompt("x", 10.0) == "stop"
    assert seen["zero"] is True


def test_handler_internal_typeerror_is_not_masked():
    """A handler that accepts a dict but raises TypeError internally must be
    called exactly once — the old code retried it as handler(script_label),
    silently masking the host's real bug."""
    calls = {"n": 0}

    def broken(payload):
        calls["n"] += 1
        raise TypeError("internal host bug")

    ep._CONFIRM_HANDLER = broken
    assert ep._timeout_decision_prompt("x", 10.0) == "stop"
    assert calls["n"] == 1
