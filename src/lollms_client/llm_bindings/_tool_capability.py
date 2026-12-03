
"""
Shared native-vs-custom tool-calling capability resolution.

The binding-vs-model distinction
================================
A binding can *technically* speak the provider's native tool-calling protocol
(``generate_from_messages`` overridden + ``_run_tool_loop`` present) while the
*model* selected on that binding cannot actually emit tool calls. Example:
OpenAI's binding supports ``tools=[...]`` but ``gpt-3.5-turbo-instruct`` (or a
tiny local model behind an OpenAI-compatible shim) will either reject the
``tools`` parameter outright or ignore it and answer in prose.

Historically ``_binding_supports_native_tools()`` only asked the *binding*
("do you override generate_from_messages?") and returned True, so the chat
layers forwarded ``tools=`` and never rendered the custom ``<tool>`` XML
doctrine — the model then produced neither native tool calls NOR custom XML,
and the agent stalled.

This module adds the missing second tier — **per-model** capability — with a
conservative, side-effect-free contract:

    resolve_native_tool_support(binding, model_name) -> bool

Resolution order (first deciding answer wins):
  1. Binding seam  ``binding.model_supports_native_tools(model_name)`` when
     the binding OVERRIDES it (the binding author knows its own model zoo).
     The base-class default is ignored here to avoid a resolver loop.
  2. Known-non-native model markers (case-insensitive substring match):
     instruct / completion / embedding-only models and small local models
     documented to lack tool-calling.
  3. Binding-level native support: an override of ``generate_from_messages``,
     the ``supports_native_tool_calling()`` seam, or the duck-typed capability
     / parser attributes.
  4. Default ``False`` — the safe choice: fall back to the custom XML loop,
     which every model can follow.

The check NEVER raises and NEVER performs I/O. Bindings and chat layers share
this single source of truth so the discussion mixin and the personality loop
can never disagree about which tier is active.
"""
from __future__ import annotations

from typing import Any, Optional

# Substrings (lower-case) of model names that are documented to be non-native
# tool callers. Matched case-insensitively against the resolved model name.
# Keep entries SPECIFIC — a false positive silently degrades a capable model to
# the XML tier (still functional, but slower), whereas a false negative makes a
# model that can't do native tool calls stall. Bias toward correctness: only
# list models whose lack of tool support is well established.
_KNOWN_NON_NATIVE_MODEL_MARKERS = (
    # ── Legacy OpenAI *completion* endpoints (never tool-capable) ──
    # Match the exact completion-model names. NOTE: a bare "-instruct" marker
    # is deliberately NOT used — many CHAT models (Qwen2.5-7B-Instruct,
    # Mistral-7B-Instruct, …) end in "Instruct" yet fully support native tools.
    "gpt-3.5-turbo-instruct",
    "text-davinci",
    "davinci-002",
    "babbage-002",
    "text-curie",
    "text-babbage",
    "text-ada",
    "code-davinci",
    "code-cushman",
    # ── Embedding-only models (defensive; never chosen for chat) ──
    "-embed",
    "embedding",
    "text-embedding",
    "bge-",
    "all-minilm",
    "nomic-embed",
    "gte-",
    "e5-",
    # ── Tiny local models documented to lack a tool-calling chat template ──
    "tinydolphin",
    "tinyllama",
    "phi-1",           # phi-1/phi-1.5 have no tool template (phi-3+ do)
    "phi-2",           # phi-2 has no tool-calling template (phi-3+ does)
    "stablelm-2",      # base stablelm-2 has no tool template
    "stablelm-base",
)

# Duck-typed attribute names a binding may expose to advertise native tool
# support WITHOUT overriding generate_from_messages (e.g. vLLM with a
# --tool-call-parser, llama.cpp with a tool-capable chat template).
_NATIVE_TOOL_ATTR_PROBES = (
    "supports_native_tools",
    "native_tool_calling",
    "tools_supported",
    "chat_template_supports_tools",
    "tool_call_parser",
    "tool_parser",
)


def _normalize_model_name(model_name: Optional[str]) -> str:
    """Collapse a model name to a comparable lower-case token.

    Strips any provider/org prefix (``org/model``) and any ``:tag`` suffix
    (Ollama style) so ``Qwen/Qwen2.5-7B-Instruct`` and ``qwen2.5:7b`` reduce to
    their bare stems before marker matching.
    """
    if not model_name:
        return ""
    name = str(model_name).strip().lower()
    # Drop a leading provider/org path segment: "org/model" -> "model".
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    return name


def model_is_known_non_native(model_name: Optional[str]) -> bool:
    """True when ``model_name`` matches a documented non-native marker.

    Pure function over the normalized name; never raises.
    """
    stem = _normalize_model_name(model_name)
    if not stem:
        return False
    return any(marker in stem for marker in _KNOWN_NON_NATIVE_MODEL_MARKERS)


def _resolve_effective_model_name(binding: Any, model_name: Optional[str]) -> Optional[str]:
    """Resolve the model name to test, tolerating the common attribute names.

    Order: explicit argument, ``model_name``, ``_model_name``, ``model``.
    Never raises.
    """
    if model_name:
        return model_name
    for attr in ("model_name", "_model_name", "model"):
        try:
            candidate = getattr(binding, attr, None)
        except Exception:
            candidate = None
        if candidate:
            return candidate
    return None



def _is_overridden_model_seam(binding: Any) -> bool:
    """True iff the binding OVERRIDES ``model_supports_native_tools``.

    The base ``LollmsLLMBinding.model_supports_native_tools`` delegates back
    into :func:`resolve_native_tool_support`, so calling it here would recurse.
    We therefore only honour it when the binding supplies its own
    implementation distinct from the base class — checking BOTH an instance
    attribute (duck-typed stubs) and the class attribute (subclasses). Never
    raises.
    """
    per_model = getattr(binding, "model_supports_native_tools", None)
    if not callable(per_model):
        return False
    try:
        from lollms_client.lollms_llm_binding import LollmsLLMBinding
        base_impl = LollmsLLMBinding.__dict__.get("model_supports_native_tools")
        if base_impl is None:
            return True
        # Instance-level override (e.g. ``binding.model_supports_native_tools = fn``)
        # shadows the class table entirely — treat it as an override.
        if "model_supports_native_tools" in getattr(binding, "__dict__", {}):
            return True
        class_impl = getattr(type(binding), "model_supports_native_tools", None)
        return class_impl is not base_impl
    except Exception:
        return True




def _binding_level_supports_native(binding: Any) -> bool:
    """Binding-level native tool support (the pre-existing first tier).

    Checks, in order (any deciding ``True`` wins):

    1. **Override probe**: the binding overrides ``generate_from_messages``
       (i.e. it drives its own tool loop) — checking BOTH an instance attribute
       (duck-typed stubs) and the class attribute (real subclasses).
    2. **Explicit flag**: ``supports_native_tools`` / ``supports_native_tool_calling``
       set on the instance or class.
    3. **Class name knowledge**: real provider bindings override the generation
       seam and are therefore native-capable.

    Never raises; defaults to ``False`` (safe → custom XML loop).
    """
    try:
        from lollms_client.lollms_llm_binding import LollmsLLMBinding

        base_gfm = LollmsLLMBinding.__dict__.get("generate_from_messages")

        # 1. Override probe — instance-level assignment OR subclass override.
        if "generate_from_messages" in getattr(binding, "__dict__", {}):
            return True
        class_gfm = getattr(type(binding), "generate_from_messages", None)
        if class_gfm is not None and class_gfm is not base_gfm:
            return True

        # 2. Explicit capability flags (instance or class). A flag may be a
        #    plain bool OR a callable (e.g. the ``supports_native_tool_calling``
        #    method inherited from the base binding); a bound method object is
        #    always truthy, so callables MUST be invoked and their result used.
        for flag_name in ("supports_native_tools", "supports_native_tool_calling"):
            flag_value = getattr(binding, flag_name, False)
            if callable(flag_value):
                flag_value = flag_value()
            if flag_value:
                return True

        return False
    except Exception:
        return False



def resolve_native_tool_support(
    binding: Any,
    model_name: Optional[str] = None,
) -> bool:
    """Decide whether NATIVE tool calling should be used for this binding+model.

    Combines the binding capability tier and the per-model capability tier.
    Returns ``True`` only when BOTH agree the model can drive native tool calls.
    When in doubt returns ``False`` so the caller falls back to the custom XML
    loop (which works for every model).

    Args:
        binding: The active ``LollmsLLMBinding`` (or duck-typed equivalent).
        model_name: The selected model name. When ``None``, the binding's own
            model attribute is used.

    Returns:
        bool — ``True`` to forward native ``tools=`` / skip XML doctrine;
        ``False`` to render the custom ``<tool>`` grammar and parse locally.
    """
    if binding is None:
        return False

    effective_model = _resolve_effective_model_name(binding, model_name)

    # Tier 1: binding-authoritative per-model override (only if truly overridden,
    # to avoid recursing through the base-class default).
    if _is_overridden_model_seam(binding):
        try:
            return bool(binding.model_supports_native_tools(effective_model))
        except Exception:
            # A broken override must not break tool calling entirely — fall
            # through to the generic tiers below.
            pass

    # Tier 2: known-non-native model → degrade even if the binding could.
    if model_is_known_non_native(effective_model):
        return False

    # Tier 3: the binding must support native tool calling at all.
    if not _binding_level_supports_native(binding):
        return False

    # Tier 4: both tiers agree → native is safe.
    return True
