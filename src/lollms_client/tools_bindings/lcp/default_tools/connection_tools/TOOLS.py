"""Outbound connection toolset (send a message via a configured connection binding).

Library slug: ``connection_tools``. Replaces ``chat(enable_connection=True)``.
Opt-in via ``from_handbag(..., expose_builtin_tools=["connection_tools"])``.
"""
from __future__ import annotations

from typing import Any, Dict, Optional


def _resolve_connection(env: Optional[Any] = None, client: Optional[Any] = None) -> Optional[Any]:
    if env is not None and getattr(env, "connection", None) is not None:
        return env.connection
    if client is not None:
        return getattr(client, "connection", None)
    return None


def tool_send_connection(
    target: str,
    payload: str,
    env: Any = None,
    lollms_client_instance: Any = None,
) -> Dict[str, Any]:
    """Send a message through the configured outbound connection binding.

    Args:
        target: Channel, room, or recipient identifier (binding-defined).
        payload: Text content to send.
    Returns:
        dict with keys: success, output, error (when success is False).
    """
    conn = _resolve_connection(env=env, client=lollms_client_instance)
    if conn is None:
        return {"success": False, "error": "No connection binding configured."}
    try:
        send = getattr(conn, "send_message", None) or getattr(conn, "send", None)
        if send is None:
            return {"success": False, "error": "Connection binding exposes no send method."}
        result = send(target=target, message=payload)
        ok = getattr(result, "success", True)
        return {"success": bool(ok), "output": str(result)[:400]}
    except Exception as exc:
        return {"success": False, "error": f"Connection send failed: {exc}"}