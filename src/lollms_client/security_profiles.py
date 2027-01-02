
"""Named security profiles for agentic personalities.

A **security profile** is a plain dict matching the keys of
:class:`lollms_client.lollms_personality.lollms_personality.CapabilityFlags`.
It answers one question up front — *what does this kind of agent legitimately
need to do?* — so an application does not have to prompt the user on every
single tool call.

Profiles are a starting point, not a straitjacket: pass the dict as
``capabilities=`` to the personality (or apply it with
:func:`apply_security_profile`) and tweak individual keys afterwards.

Available profiles
------------------

``coder``
    Scouting, coding, building, running, inspecting logs/UI, patching, testing
    and verification. Code execution and workspace file access are **on**;
    network access is **on** (package fetches), external machine-wide file
    access is **off**, desktop automation is **off**, skill creation is **on**.

``text_writer``
    Produces and edits text. **No code execution, no networking, no computer
    use.** Workspace file access only (read/write the documents in the
    workspace); image generation is off.

``researcher``
    Reads sources, queries the web and synthesises. **Networking on**, code
    execution **off** by default (use ``researcher_exec`` if the research
    needs to run snippets), computer use off.

``researcher_exec``
    The researcher that may run code — data analysis, notebook-style work.

``ops``
    Operates machines and services: full code execution, networking and
    computer use. Still no external file access unless enabled by the host.

``minimal``
    The safest profile: nothing but reading/answering. Every dangerous
    capability is off and only the (always-safe) workspace tools remain.

``unrestricted``
    Everything on. Use for a trusted, already-sandboxed context only.

Usage
-----

.. code-block:: python

    from lollms_client import LollmsPersonality
    from lollms_client.security_profiles import get_security_profile

    persona = LollmsPersonality.from_handbag(
        "my_handbag",
        lollms_client=client,
        workspace_path="./project",
        capabilities=get_security_profile("coder"),
    )

Or, on an existing personality::

    from lollms_client.security_profiles import apply_security_profile

    apply_security_profile(persona, "coder")
"""

from __future__ import annotations

from typing import Any, Dict, List

#: The keys a security-profile dict is made of (mirrors CapabilityFlags).
_PROFILE_KEYS = (
    "enable_code_execution",
    "enable_external_file_access",
    "enable_networking",
    "enable_image_generation",
    "enable_image_editing",
    "enable_tts",
    "enable_stt",
    "enable_ttm",
    "enable_ttv",
    "enable_connection",
    "allow_computer_use",
    "enable_computer_use",
    "enable_sub_agents",
    "enable_model_switching",
    "enable_skill_creation",
    "enable_skill_loading",
    "skills_mode",
    "max_sub_agent_depth",
    "max_sub_agents_per_turn",
    "enable_workspace_tools",
)


def _profile(**overrides: Any) -> Dict[str, Any]:
    """Build a complete profile dict from a minimal deny-by-default base."""
    base: Dict[str, Any] = {
        "enable_code_execution": False,
        "enable_external_file_access": False,
        "enable_networking": False,
        "enable_image_generation": False,
        "enable_image_editing": False,
        "enable_tts": False,
        "enable_stt": False,
        "enable_ttm": False,
        "enable_ttv": False,
        "enable_connection": False,
        "allow_computer_use": False,
        "enable_computer_use": False,
        "enable_sub_agents": True,
        "enable_model_switching": False,
        "enable_skill_creation": False,
        "enable_skill_loading": True,
        "skills_mode": "loadable",
        "max_sub_agent_depth": 3,
        "max_sub_agents_per_turn": 5,
        "enable_workspace_tools": True,
    }
    base.update(overrides)
    return base


#: The named profiles. Each one is a complete dict — every key is present.
_PROFILES: Dict[str, Dict[str, Any]] = {
    "coder": _profile(
        enable_code_execution=True,
        enable_networking=True,
        enable_skill_creation=True,
        enable_image_generation=True,
        enable_image_editing=True,
        max_sub_agent_depth=3,
        max_sub_agents_per_turn=5,
    ),
    "text_writer": _profile(
        enable_code_execution=False,
        enable_networking=False,
        enable_skill_creation=True,
        skills_mode="loadable",
    ),
    "researcher": _profile(
        enable_networking=True,
        enable_skill_loading=True,
    ),
    "researcher_exec": _profile(
        enable_code_execution=True,
        enable_networking=True,
    ),
    "ops": _profile(
        enable_code_execution=True,
        enable_networking=True,
        allow_computer_use=True,
        enable_computer_use=True,
        enable_skill_creation=True,
    ),
    "minimal": _profile(),
    "unrestricted": _profile(
        enable_code_execution=True,
        enable_external_file_access=True,
        enable_networking=True,
        enable_image_generation=True,
        enable_image_editing=True,
        enable_tts=True,
        enable_stt=True,
        enable_ttm=True,
        enable_ttv=True,
        enable_connection=True,
        allow_computer_use=True,
        enable_computer_use=True,
        enable_model_switching=True,
        enable_skill_creation=True,
        max_sub_agent_depth=5,
        max_sub_agents_per_turn=10,
    ),
}


def list_security_profiles() -> List[str]:
    """The names of every built-in security profile."""
    return sorted(_PROFILES)


def get_security_profile(profile_name: str) -> Dict[str, Any]:
    """Return a copy of the named security profile as a plain dict.

    The dict matches the ``CapabilityFlags`` keys and can be passed directly as
    ``capabilities=`` to :class:`LollmsPersonality` / ``from_handbag``.

    Raises ``KeyError`` with the list of valid names for an unknown profile.
    """
    key = str(profile_name or "").strip().lower()
    if key not in _PROFILES:
        valid = ", ".join(list_security_profiles())
        raise KeyError(f"unknown security profile '{profile_name}'. Valid profiles: {valid}")
    return dict(_PROFILES[key])


def apply_security_profile(personality: Any, profile_name: str) -> Dict[str, Any]:
    """Apply a named profile to an existing personality (live).

    Builds a ``CapabilityFlags`` from the profile dict and installs it on the
    personality, returning the dict that was applied.
    """
    from lollms_client.lollms_personality.lollms_personality import CapabilityFlags

    profile = get_security_profile(profile_name)
    flags_kwargs = {k: v for k, v in profile.items() if k in _PROFILE_KEYS}
    flags = CapabilityFlags(**flags_kwargs)
    try:
        personality.capabilities = flags
    except Exception:  # pragma: no cover - defensive
        pass
    return profile
