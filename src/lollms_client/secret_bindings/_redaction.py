
"""Secret redaction helpers.

A single source of truth for "does this key look like a secret?" and for
redacting secret-like values out of dictionaries before they are logged,
serialized to a GUI, or surfaced to an LLM.

The leaf-based detector (:func:`lollms_client.lollms_config_cli_env._is_secret_config_key`)
is the authoritative implementation — this module only thin-wraps it so the rest
of the code base does not import the big CLI module just for one predicate.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Mapping

REDACTED = "<redacted>"

#: Value shapes that are almost certainly a credential, even under a benign key
#: name. Used by MCP manifest validation to reject inline secrets in handbags.
_CREDENTIAL_VALUE_PATTERNS = (
    re.compile(r"^\s*Bearer\s+\S+", re.IGNORECASE),
    re.compile(r"^\s*Basic\s+\S+", re.IGNORECASE),
    re.compile(r"^sk-", re.IGNORECASE),
    re.compile(r"^ghp_"),          # GitHub classic PAT
    re.compile(r"^gho_"),          # GitHub OAuth token
    re.compile(r"^AKIA[0-9A-Z]{16}$"),   # AWS access key id
    re.compile(r"^[0-9a-fA-F]{32,}$"),   # long hex blob (often a secret)
)


def is_secret_key(key: str) -> bool:
    """Return True when *key* names a config parameter that holds a secret.

    Delegates to the canonical CLI detector. Returns ``False`` defensively if
    the CLI module cannot be imported (it pulls in heavy deps at module import).
    """
    if not key:
        return False
    try:
        from lollms_client.lollms_config_cli_env import _is_secret_config_key
        return bool(_is_secret_config_key(key))
    except Exception:
        # Fallback: the same conservative segment scan.
        segments = [seg for seg in str(key).upper().split("_") if seg]
        secret_segments = {
            "KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL",
            "CREDENTIALS", "AUTH", "BEARER", "OAUTH",
        }
        return any(seg in secret_segments for seg in segments)


def is_secret_like_value(value: Any) -> bool:
    """Return True when *value* looks like a raw credential.

    Used by the MCP manifest parser to refuse inline secrets in a handbag
    file (the handbag must only carry ``secret_ref`` pointers, never values).
    """
    if not isinstance(value, str):
        return False
    for pattern in _CREDENTIAL_VALUE_PATTERNS:
        if pattern.search(value):
            return True
    return False


def redact_secret_dict(source: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Return a shallow copy of *source* with secret-like keys redacted.

    Values whose key is flagged by :func:`is_secret_key` are replaced by
    :data:`REDACTED`. Non-secret entries are preserved verbatim (as shallow
    copies so callers never alias the input mapping).
    """
    if not source:
        return {}
    out: Dict[str, Any] = {}
    for key, value in source.items():
        out[key] = REDACTED if is_secret_key(str(key)) else value
    return out
