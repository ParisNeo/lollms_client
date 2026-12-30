
"""Secret-binding family for ``lollms_client``.

Follows the same declarative conventions as the LLM/TTS/TTI/Tool binding
families: a family package, per-backend subfolders each exporting a
``BindingName`` symbol, an abstract base class, and a manager that discovers
and instantiates concrete backends by name.

Public API
----------
* :class:`LollmsSecretBinding` — abstract provider contract.
* :class:`SecretRef`, :class:`SecretProfile`, :class:`TransportInjection` —
  the shared data model.
* :class:`LollmsSecretBindingManager` — discovers concrete bindings under
  ``secret_bindings/`` and instantiates them by name.
* :class:`TenantContext`, :func:`build_tenant_context` — the host's
  verified-isolation contract (see ``_tenant.py``).
* :func:`redact_secret_dict`, :func:`is_secret_key`, :func:`is_secret_like_value` —
  shared redaction helpers.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ascii_colors import ASCIIColors, trace_exception

from .lollms_secret_binding import (
    LollmsSecretBinding,
    SecretProfile,
    SecretRef,
    TransportInjection,
)
from ._redaction import (
    REDACTED,
    is_secret_key,
    is_secret_like_value,
    redact_secret_dict,
)
from ._tenant import (
    DEFAULT_TTL_SECONDS,
    TenantContext,
    TenantContextError,
    build_tenant_context,
)

__all__ = [
    "LollmsSecretBinding",
    "LollmsSecretBindingManager",
    "SecretRef",
    "SecretProfile",
    "TransportInjection",
    "TenantContext",
    "TenantContextError",
    "build_tenant_context",
    "DEFAULT_TTL_SECONDS",
    "REDACTED",
    "redact_secret_dict",
    "is_secret_key",
    "is_secret_like_value",
]


class LollmsSecretBindingManager:
    """Discovers concrete secret bindings and instantiates them by name.

    Mirrors :class:`lollms_client.lollms_tools_binding.LollmsTOOLBindingManager`
    so anyone reading either manager sees the same shape.
    """

    def __init__(self, secret_bindings_dir: Union[str, Path] = Path(__file__).parent):
        self.secret_bindings_dir = Path(secret_bindings_dir)
        if not self.secret_bindings_dir.is_absolute():
            self.secret_bindings_dir = (Path(__file__).parent / secret_bindings_dir).resolve()
        self.available_bindings: Dict[str, type[LollmsSecretBinding]] = {}

    # ── discovery ────────────────────────────────────────────────────────

    def _load_binding_class(self, binding_name: str) -> Optional[type[LollmsSecretBinding]]:
        """Dynamically load the class named by ``BindingName`` in *binding_name*."""
        binding_dir = self.secret_bindings_dir / binding_name
        if not binding_dir.is_dir():
            return None
        init_file = binding_dir / "__init__.py"
        if not init_file.exists():
            return None
        try:
            spec = importlib.util.spec_from_file_location(
                f"lollms_client.secret_bindings.{binding_name}",
                str(init_file),
            )
            if not (spec and spec.loader):
                return None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            class_name = getattr(module, "BindingName", None)
            if not class_name:
                ASCIIColors.warning(
                    f"Secret binding '{binding_name}' __init__.py does not define BindingName."
                )
                return None
            klass = getattr(module, class_name, None)
            if klass is None:
                ASCIIColors.warning(
                    f"Secret binding '{binding_name}' declares BindingName='{class_name}' "
                    "but the class does not exist."
                )
                return None
            if not issubclass(klass, LollmsSecretBinding):
                ASCIIColors.warning(
                    f"Class '{class_name}' in '{binding_name}' is not a "
                    "LollmsSecretBinding subclass."
                )
                return None
            return klass
        except Exception as exc:
            trace_exception(exc)
            ASCIIColors.error(f"Failed to load secret binding '{binding_name}': {exc}")
            return None

    def get_available_bindings(self) -> List[str]:
        """Return the names of every secret binding present on disk."""
        return sorted(
            p.name for p in self.secret_bindings_dir.iterdir()
            if p.is_dir() and (p / "__init__.py").exists() and not p.name.startswith("_")
        )

    def get_binding_description(self, binding_name: str) -> Optional[Dict[str, Any]]:
        """Return the parsed ``description.yaml`` for a secret binding, or None."""
        description_file = self.secret_bindings_dir / binding_name / "description.yaml"
        if not description_file.exists():
            return None
        try:
            import yaml
            return yaml.safe_load(description_file.read_text(encoding="utf-8"))
        except Exception as exc:
            trace_exception(exc)
            ASCIIColors.error(
                f"Failed to load description.yaml for secret binding '{binding_name}': {exc}"
            )
            return None

    # ── instantiation ────────────────────────────────────────────────────

    def create_binding(self, binding_name: str, **kwargs: Any) -> Optional[LollmsSecretBinding]:
        """Instantiate *binding_name* with *kwargs* — returns None on failure."""
        binding_class = self.available_bindings.get(binding_name)
        if binding_class is None:
            binding_class = self._load_binding_class(binding_name)
            if binding_class:
                self.available_bindings[binding_name] = binding_class
            else:
                ASCIIColors.error(
                    f"Secret binding '{binding_name}' could not be loaded."
                )
                return None
        try:
            return binding_class(**kwargs)
        except Exception as exc:
            trace_exception(exc)
            ASCIIColors.error(
                f"Failed to instantiate secret binding '{binding_name}': {exc}"
            )
            return None
