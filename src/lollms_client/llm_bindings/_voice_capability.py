
"""
Shared voice-detection capability resolution.

Mirrors ``_tool_capability.py``: a binding MAY implement voice / wake-word
detection internally (low-latency, provider-specific — e.g. a server that
streams VAD events). When it does NOT, the main binding layer supplies a
**generic fallback detector** (:class:`lollms_voice_detection.WakeWordDetector`
), so callers always get a usable detector and never need to special-case a
binding.

Resolution order (first deciding answer wins):

  1. Binding seam ``binding.supports_voice_detection()`` when the binding
     OVERRIDES it (the binding author knows whether it implements detection).
  2. Explicit capability flags: ``supports_voice_detection`` /
     ``voice_detection_supported`` / ``has_voice_detection`` (instance or
     class, bool or callable).
  3. A duck-typed detector object attribute: ``voice_detector`` /
     ``wake_word_detector``.
  4. Default ``False`` — the caller then uses the generic fallback detector
     from the main binding layer.

The check NEVER raises and NEVER performs I/O.
"""
from __future__ import annotations

from typing import Any

# Attribute names a binding may expose to advertise an INTERNAL detector.
_VOICE_DETECTION_FLAG_PROBES = (
    "supports_voice_detection",
    "voice_detection_supported",
    "has_voice_detection",
    "supports_wake_word",
    "wake_word_supported",
)

# Attribute names a binding may use to carry an internal detector OBJECT.
_VOICE_DETECTOR_ATTR_PROBES = (
    "voice_detector",
    "wake_word_detector",
    "wakeword_detector",
)


def _is_overridden_voice_seam(binding: Any) -> bool:
    """True iff the binding OVERRIDES ``supports_voice_detection``.

    The base ``LollmsLLMBinding.supports_voice_detection`` delegates back into
    :func:`resolve_voice_detection_support`; calling it here would recurse, so
    we honour it only when the binding supplies its own implementation
    (instance attribute or distinct class method). Never raises.
    """
    per_binding = getattr(binding, "supports_voice_detection", None)
    if not callable(per_binding):
        return False
    try:
        from lollms_client.lollms_llm_binding import LollmsLLMBinding

        base_impl = LollmsLLMBinding.__dict__.get("supports_voice_detection")
        if base_impl is None:
            return True
        if "supports_voice_detection" in getattr(binding, "__dict__", {}):
            return True
        class_impl = getattr(type(binding), "supports_voice_detection", None)
        return class_impl is not base_impl
    except Exception:
        return True


def _flag_truthy(value: Any) -> bool:
    """Truthiness of a capability flag that may be a bool or a callable."""
    if callable(value):
        try:
            value = value()
        except Exception:
            return False
    return bool(value)


def resolve_voice_detection_support(binding: Any) -> bool:
    """Decide whether ``binding`` implements voice/wake-word detection INTERNALLY.

    Returns ``False`` when the binding has no internal detector — the caller
    then uses the generic fallback detector supplied by the binding layer.

    Never raises.
    """
    if binding is None:
        return False

    # Tier 1: binding-authoritative override.
    if _is_overridden_voice_seam(binding):
        try:
            return bool(binding.supports_voice_detection())
        except Exception:
            pass

    # Tier 2: explicit capability flags.
    for flag_name in _VOICE_DETECTION_FLAG_PROBES:
        try:
            if _flag_truthy(getattr(binding, flag_name, False)):
                return True
        except Exception:
            continue

    # Tier 3: a duck-typed detector object attached to the binding.
    for attr_name in _VOICE_DETECTOR_ATTR_PROBES:
        try:
            if getattr(binding, attr_name, None) is not None:
                return True
        except Exception:
            continue

    return False


def get_internal_detector(binding: Any) -> Any:
    """Return the binding's internal detector object, or ``None`` when absent.

    Checks the duck-typed detector attributes and the ``get_voice_detector()``
    seam, but only when the binding reports internal support. Never raises.
    """
    if binding is None or not resolve_voice_detection_support(binding):
        return None

    for attr_name in _VOICE_DETECTOR_ATTR_PROBES:
        try:
            detector = getattr(binding, attr_name, None)
            if detector is not None:
                return detector
        except Exception:
            continue

    # A binding may expose a factory method ``get_voice_detector()``.
    factory = getattr(binding, "get_voice_detector", None)
    if callable(factory):
        try:
            # Guard against hitting the base-class default (which returns the
            # generic fallback) — the caller wants the INTERNAL one only.
            from lollms_client.lollms_llm_binding import LollmsLLMBinding

            base_impl = LollmsLLMBinding.__dict__.get("get_voice_detector")
            class_impl = getattr(type(binding), "get_voice_detector", None)
            if class_impl is not base_impl or "get_voice_detector" in getattr(binding, "__dict__", {}):
                return factory()
        except Exception:
            pass

    return None
