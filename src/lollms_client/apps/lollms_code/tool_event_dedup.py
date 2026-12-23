
"""Consumer-side deduplication of tool-execution START events.

The lollms pipeline can surface a single tool execution through more than one
emission path (stream-parse discovery + host-execution dispatch +, in native
tier, the binding loop callback). Hosts that render one visual block per
``MSG_TYPE_TOOL_START`` (the GUI transcript and the CLI StreamRenderer) would
otherwise show the same tool twice.

``ToolStartDeduper`` keeps a set of currently-active ``(tool_name, params)``
signatures: the first START for a signature is emitted, any duplicate while
that signature is still active is suppressed, and the signature is released on
``MSG_TYPE_TOOL_END`` so a genuine later re-run is still shown.
"""
from __future__ import annotations

import json
from typing import Any, Set, Tuple


class ToolStartDeduper:
    """Suppresses duplicate tool-start events until the matching event ends."""

    def __init__(self) -> None:
        self._active: Set[Tuple[str, str]] = set()

    @staticmethod
    def _key(tool_name: Any, params: Any) -> Tuple[str, str]:
        try:
            payload = json.dumps(params, sort_keys=True, default=str) if params else "{}"
        except Exception:
            payload = str(params)
        return (str(tool_name), payload)

    def should_emit(self, tool_name: Any, params: Any) -> bool:
        """Return True the first time this active signature is seen; False on dupes."""
        key = self._key(tool_name, params)
        if key in self._active:
            return False
        self._active.add(key)
        return True

    def clear(self, tool_name: Any, params: Any = None) -> None:
        """Release a signature once its execution ended (params optional)."""
        name = str(tool_name)
        if params is None:
            self._active = {k for k in self._active if k[0] != name}
        else:
            self._active.discard(self._key(tool_name, params))

    def reset(self) -> None:
        """Drop all active signatures (new turn)."""
        self._active.clear()
