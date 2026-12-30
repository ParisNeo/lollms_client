
"""Read-through secret binding over process env / .env files (dev + CI).

This backend is intentionally read-only: for a real credential store use
``vault_file`` or ``os_keyring``. It exists so ``is_secret: true``-style
configs and tests can resolve references from the environment without
introducing a proper vault.

Secret key mapping: ``SecretRef.key`` -> environment variable name via
``LOLLMS_SECRET_<UPPER_KEY>``, falling back to the exact key uppercased.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

from ascii_colors import ASCIIColors
from ..lollms_secret_binding import LollmsSecretBinding, SecretRef

BindingName = "EnvFileSecretBinding"


class EnvFileSecretBinding(LollmsSecretBinding):
    """Read-through secret provider over environment variables."""

    def __init__(self, **kwargs):
        super().__init__(binding_name="env_file", **kwargs)
        self._overrides: Dict[str, str] = {}
        env_file = kwargs.get("env_file")
        if env_file:
            self._load_env_file(Path(env_file))
        self._register_profiles_from_config(kwargs.get("profiles"))
        self._locked = False  # env is always readable

    # ── primitives ───────────────────────────────────────────────────────

    def get_secret(self, ref: SecretRef, *, tenant: Optional[str] = None) -> Optional[str]:
        # Tenant-scoped keys are rejected: env is a flat, shared namespace.
        if ref.scope == "tenant" and tenant:
            key = f"LOLLMS_SECRET_TENANT_{tenant.upper()}_{self._env_key(ref.key)}"
            return os.environ.get(key)
        return os.environ.get(self._env_key(ref.key)) or self._overrides.get(ref.key)

    def set_secret(self, ref: SecretRef, value: str, *, tenant: Optional[str] = None) -> None:
        ASCIIColors.warning(
            "[env_file] set_secret is a no-op: environment variables are read-only. "
            f"Set '{self._env_key(ref.key)}' in your environment instead."
        )
        self._overrides[ref.key] = value

    def delete_secret(self, ref: SecretRef, *, tenant: Optional[str] = None) -> bool:
        return self._overrides.pop(ref.key, None) is not None

    # ── internals ────────────────────────────────────────────────────────

    def _env_key(self, key: str) -> str:
        """Canonical env var name for a SecretRef.key."""
        # "mcp:filesystem:token" -> "LOLLMS_SECRET_MCP_FILESYSTEM_TOKEN"
        normalized = "".join(
            ch if ch.isalnum() else "_" for ch in key.upper()
        )
        normalized = "_".join(part for part in normalized.split("_") if part)
        return f"LOLLMS_SECRET_{normalized}"

    def _load_env_file(self, path: Path) -> None:
        """Best-effort KEY=VALUE parser for a .env file."""
        if not path.exists():
            ASCIIColors.warning(f"[env_file] .env file not found: {path}")
            return
        try:
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and value:
                    os.environ.setdefault(key, value)
        except OSError as exc:
            ASCIIColors.warning(f"[env_file] could not read .env file '{path}': {exc}")
