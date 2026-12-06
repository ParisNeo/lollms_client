
"""Regression: an empty final answer must NOT escalate into a fatal error,
and MUST NOT override an explicit ``think=False`` caller contract.

Historical bug (this test pins the fix):

When the model emitted no content, no reasoning, and no tool_calls (the classic
"reasoning-only model under think=False" pathology — DeepSeek V4.1/R1, QwQ,
o-series), ``OpenAIBinding._run_tool_loop`` used to:

  * Override the caller's explicit ``think=False`` and retry with ``think=True``
    (violating the caller CONTRACT), and
  * Hard-code ``reasoning_effort="medium"`` on that retry — a literal that a
    restricted-vocabulary model (e.g. DeepSeek V4.1: low/high/xhigh/max) rejects
    with a hard HTTP 400.

Corrected contract (what these tests enforce):

1. ``think=False`` + empty first completion => NO escalation to think=True.
   A clear placeholder is returned instead.
2. When escalation is allowed (caller did not disable thinking), the retry
   forwards the CALLER'S original effort — never an injected ``"medium"``.
3. An unsupported effort is projected onto the model's supported set; no
   invalid literal is ever sent.

These tests stub ``_generate_one_round`` (the network layer) so they run
offline and pin only the recovery / projection logic.
"""

from __future__ import annotations

from unittest.mock import patch

from lollms_client.llm_bindings.openai import OpenAIBinding


def _make_binding(supported=None) -> OpenAIBinding:
    # Construct without hitting the network: model_name + dummy key suffice.
    kwargs = {"model_name": "test-model", "service_key": "sk-test"}
    if supported is not None:
        kwargs["supported_reasoning_efforts"] = supported
    return OpenAIBinding(**kwargs)


def _call_run_tool_loop(binding: OpenAIBinding, *, think, reasoning_effort):
    """Invoke the private loop with minimal, valid arguments."""
    return binding._run_tool_loop(
        [{"role": "user", "content": "say hi"}],
        n_predict=16,
        stream=False,
        temperature=0.1,
        top_k=None,
        top_p=None,
        repeat_penalty=None,
        seed=None,
        streaming_callback=None,
        think=think,
        reasoning_effort=reasoning_effort,
        reasoning_summary=None,
        tools=None,
        tool_choice=None,
        extra_kwargs={"_empty_answer_recovery_test": True},
    )


# ── (i) think=False must NOT be escalated ────────────────────────────────

def test_think_false_empty_is_not_escalated_to_think_true():
    """think=False + empty completion => must NOT retry with think=True."""
    binding = _make_binding()

    seen_kwargs = []

    def _fake_generate_one_round(conversation, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return ("", None)  # always empty

    with patch.object(binding, "_generate_one_round", side_effect=_fake_generate_one_round):
        result = _call_run_tool_loop(binding, think=False, reasoning_effort=None)

    # Exactly ONE call: no escalation retry happened.
    assert len(seen_kwargs) == 1, (
        f"think=False must not trigger an escalation retry; got {len(seen_kwargs)} calls"
    )
    # The single call visibly kept think=False (no silent override).
    assert seen_kwargs[0].get("think") is False
    # A graceful placeholder string is returned (never an error dict / 500).
    assert isinstance(result, str)
    assert not isinstance(result, dict)
    assert "empty response" in result.lower() or "empty response with thinking" in result.lower()


def test_think_false_never_forwards_reasoning_effort():
    """think=False must resolve to no reasoning_effort at the wire layer, even
    if the caller passed a raw effort."""
    binding = _make_binding()

    # Wire-layer resolution: think=False forces (False, None) regardless of the
    # effort the caller passed.
    forwarded_think, forwarded_effort = binding._resolve_forwarded_effort(
        think=False, reasoning_effort="high"
    )
    assert forwarded_think is False
    assert forwarded_effort is None

    # And that deactivation emits no "medium"/"high" literal on the wire.
    params: dict = {}
    binding._apply_thinking_params(
        params, effort=forwarded_effort, is_deactivated=(forwarded_effort is None)
    )
    wire_efforts = {
        params.get("reasoning_effort"),
        params.get("extra_body", {}).get("reasoning_effort"),
    } - {None}
    assert "high" not in wire_efforts
    assert "medium" not in wire_efforts


# ── escalation path (caller did NOT disable thinking) preserves intent ────

def test_recovery_retry_uses_caller_effort_not_hardcoded_medium():
    """When escalation is allowed, the retry forwards the ORIGINAL effort (no 'medium')."""
    binding = _make_binding(supported=["low", "high", "xhigh", "max"])

    seen_kwargs = []

    def _fake_generate_one_round(conversation, **kwargs):
        seen_kwargs.append(dict(kwargs))
        if len(seen_kwargs) == 1:
            return ("", None)          # first: empty
        return ("recovered", None)     # retry: content

    with patch.object(binding, "_generate_one_round", side_effect=_fake_generate_one_round):
        result = _call_run_tool_loop(binding, think=True, reasoning_effort="low")

    assert len(seen_kwargs) == 2, "expected exactly one recovery retry"
    retry_effort = seen_kwargs[1].get("reasoning_effort")
    # Never the old hardcoded literal.
    assert retry_effort != "medium"
    # The caller's requested effort is preserved and projected onto the model set.
    assert retry_effort in ("low", "high", "xhigh", "max")
    assert "recovered" in result


def test_recovery_retry_persist_empty_returns_graceful_placeholder():
    """Empty first round AND empty retry => graceful placeholder, never a 500."""
    binding = _make_binding(supported=["low", "high", "xhigh", "max"])

    def _fake_generate_one_round(conversation, **kwargs):
        return ("", None)  # both attempts empty

    with patch.object(binding, "_generate_one_round", side_effect=_fake_generate_one_round):
        result = _call_run_tool_loop(binding, think=True, reasoning_effort="high")

    assert isinstance(result, str)
    assert not isinstance(result, dict)
    assert "empty response" in result.lower()
    assert "[OpenAIBinding] Tool loop completed with an EMPTY final" not in result


# ── (ii)/(iii) effort projection: unsupported → supported, no invalid literal ──

def test_unsupported_effort_is_projected_no_invalid_literal():
    """'medium' against a DeepSeek-style set must never reach the wire verbatim.

    Projection is applied inside ``_generate_one_round`` (via
    ``_resolve_forwarded_effort`` -> ``_apply_thinking_params``), which is the
    layer that builds the request payload. We assert on that wire payload.
    """
    binding = _make_binding(supported=["low", "high", "xhigh", "max"])

    forwarded_think, projected = binding._resolve_forwarded_effort(
        think=True, reasoning_effort="medium"
    )
    assert projected != "medium", f"invalid literal leaked: {projected!r}"
    assert projected in ("low", "high", "xhigh", "max"), projected

    # Confirm the value actually placed on the request is the projected one.
    params: dict = {}
    binding._apply_thinking_params(
        params, effort=projected, is_deactivated=(projected is None)
    )
    wire_efforts = {
        params.get("reasoning_effort"),
        params.get("extra_body", {}).get("reasoning_effort"),
    } - {None}
    assert "medium" not in wire_efforts, wire_efforts
    assert projected in wire_efforts, wire_efforts


def test_effort_projection_mapping():
    """Deterministic projection map for a DeepSeek-style supported set."""
    binding = _make_binding(supported=["low", "high", "xhigh", "max"])
    assert binding._project_effort("low") == "low"
    assert binding._project_effort("max") == "high"       # max normalizes to high
    assert binding._project_effort("medium") in ("low", "high", "xhigh", "max")
    assert binding._project_effort("none") is None


# ── deactivation must not emit an invalid 'none' literal on restricted models ──

def test_deactivated_thinking_omits_none_for_restricted_vocabulary():
    """A model without an 'off' tier must not receive reasoning_effort='none'."""
    binding = _make_binding(supported=["low", "high", "xhigh", "max"])
    params: dict = {}
    binding._apply_thinking_params(params, effort=None, is_deactivated=True)
    extra = params.get("extra_body", {})
    assert params.get("reasoning_effort") != "none", params
    assert extra.get("reasoning_effort") != "none", params


def test_deactivated_thinking_reuses_off_literal_when_supported():
    """A model that DOES declare an 'off' tier keeps sending it.

    The 'off' literal is carried either on the top-level ``reasoning_effort``
    (OpenAI reasoning families o1/o3/o4/gpt-5) or on
    ``extra_body.reasoning_effort`` (OpenAI-compatible backends). Assert it
    appears on the wire in one of the two, projected from the declared tier.
    """
    binding = _make_binding(supported=["none", "low", "medium", "high"])
    params: dict = {}
    binding._apply_thinking_params(params, effort=None, is_deactivated=True)
    wire_efforts = {
        params.get("reasoning_effort"),
        params.get("extra_body", {}).get("reasoning_effort"),
    } - {None}
    assert "none" in wire_efforts, params
