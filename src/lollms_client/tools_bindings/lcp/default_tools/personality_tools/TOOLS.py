
"""personality_tools.py — LCP toolset for personality / handbag selection.

When ``auto_personality_select`` is enabled on the code agent, the model is
given these tools so it can *pick a more suitable agent* for the task at hand:
list the available personalities (handbags) and switch the running session to
one of them.
"""
from typing import Any, Dict

TOOL_LIBRARY_NAME = "Personality Selector"
TOOL_LIBRARY_DESC = (
    "Lets the agent pick a more suitable personality (handbag) for the current "
    "task: lists the installed personalities with their description/category "
    "and switches the running session to the chosen one."
)
TOOL_LIBRARY_ICON = "🎭"
TOOL_LIBRARY_LOAD_FLAG = "enable_auto_personality_select"
TOOL_LIBRARY_ALIASES = [
    "personality_selector",
    "personalities",
    "persona_tools",
    "agent_selector",
    "personality_select",
]


def _require_runtime(client: Any) -> Dict[str, Any]:
    """Return the host-injected code-agent runtime handle."""
    runtime = getattr(client, "_lollms_code_runtime", None)
    if not isinstance(runtime, dict):
        raise RuntimeError(
            "Personality selection requires the lollms-code runtime "
            "(config/personality), which is not attached to this client."
        )
    return runtime


def _resolve_client(lollms_client_instance) -> Any:
    if lollms_client_instance is None:
        raise RuntimeError(
            "This tool requires a host-injected LollmsClient instance, "
            "which is not available in this environment."
        )
    return lollms_client_instance


def _list_installed_personalities(runtime: Dict[str, Any]) -> list:
    from lollms_client.apps.lollms_code.zoo import ZooManager

    config = runtime.get("config")
    workspace = getattr(config, "workspace_path", None) or "."
    zm = ZooManager(workspace)
    return zm.list_installed_items("personalities") or []


def tool_list_personalities(lollms_client_instance=None) -> Dict[str, Any]:
    """
    Lists every installed personality (handbag) that can be selected for the
    current session, with its name, scope (project/global), category and
    description. Call this FIRST to see which personalities are available
    before calling tool_select_personality.

    Args:
        None
    """
    try:
        client = _resolve_client(lollms_client_instance)
        runtime = _require_runtime(client)
    except RuntimeError as ex:
        return {"success": False, "error": str(ex)}

    active = runtime.get("personality")
    active_name = getattr(active, "name", "") or ""

    try:
        items = _list_installed_personalities(runtime)
    except Exception as ex:
        return {"success": False, "error": f"Could not list personalities: {ex}"}

    lines = []
    personalities = []
    for it in items:
        name = str(it.get("name", "")).strip()
        if not name:
            continue
        scope = str(it.get("scope", "") or "")
        category = str(it.get("category", "") or "")
        desc = str(it.get("description", "") or "")[:160]
        is_current = name == active_name
        personalities.append({
            "name": name,
            "scope": scope,
            "category": category,
            "description": desc,
            "is_current": is_current,
        })
        flag = " [ACTIVE]" if is_current else ""
        extra = f" — {desc}" if desc else ""
        lines.append(f"- {name}{flag}{extra}")

    if not lines:
        return {
            "success": True,
            "output": (
                f"Current personality: '{active_name or 'default'}'. "
                "No other installed personalities were found."
            ),
            "personalities": personalities,
            "active": active_name,
        }

    return {
        "success": True,
        "output": (
            f"Current personality: '{active_name or 'default'}'\n"
            "Available personalities:\n" + "\n".join(lines)
        ),
        "personalities": personalities,
        "active": active_name,
    }


def tool_select_personality(personality_name: str, reason: str = "",
                            lollms_client_instance=None) -> Dict[str, Any]:
    """
    Switches the running session to another personality (handbag) that is a
    better fit for the task. Use tool_list_personalities first to discover the
    valid names.

    Args:
        personality_name (str): The name of the personality to activate.
        reason (str): Short explanation of why this personality is more suitable.
    """
    try:
        client = _resolve_client(lollms_client_instance)
        runtime = _require_runtime(client)
    except RuntimeError as ex:
        return {"success": False, "error": str(ex)}

    name = str(personality_name or "").strip()
    if not name:
        return {
            "success": False,
            "error": (
                "personality_name is required. Call tool_list_personalities to "
                "see the available names."
            ),
        }

    config = runtime.get("config")
    personality = runtime.get("personality")
    if config is None:
        return {"success": False, "error": "No lollms-code config available."}

    try:
        from lollms_client.apps.lollms_code.zoo import ZooManager

        zm = ZooManager(getattr(config, "workspace_path", ".") or ".")
        ok, msg, new_personality = zm.activate_persona_in_session(
            name, config, personality, client
        )
    except Exception as ex:
        return {"success": False, "error": f"Personality switch raised an error: {ex}"}

    if not ok:
        return {"success": False, "error": str(msg)}

    # Keep the runtime handle in sync so the next round runs on the new persona.
    runtime["personality"] = new_personality

    r = (str(reason or "").strip())
    suffix = f" Reason: {r}" if r else ""
    return {
        "success": True,
        "output": f"Personality switched to '{name}': {msg}{suffix}",
        "active": name,
    }
