
"""Abstract secret-binding base class and shared data model.

Design
------
A *secret binding* is a declarative, swappable provider of credentials. It
follows the same family conventions as the LLM/TTS/TTI/Tool bindings in this
package:

* a ``description.yaml`` documents its parameters and commands;
* its constructor accepts ``**kwargs`` so configuration can be injected
  dynamically without breaking the abstract interface;
* the module defining the concrete class exposes a ``BindingName`` symbol.

The crucial difference from every other binding family is the **direction of
flow**: a secret binding is the ONLY component allowed to hold credential
values. Everything else — handbag YAML, personality config, MCP server config,
logs, prompts — carries only :class:`SecretRef` **pointers**.

The only object a transport layer ever receives is a
:class:`TransportInjection`, whose ``__repr__`` is hard-coded to redact itself.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ascii_colors import ASCIIColors

from lollms_client.lollms_base_binding import LollmsBaseBinding
from ._redaction import REDACTED


# ── Data model ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SecretRef:
    """A *pointer* to a secret — never a value.

    Instances are safe to serialize into YAML, config files, handbag manifests,
    and logs. They resolve to an actual credential only inside the secret
    backend's :meth:`get_secret` / :meth:`LollmsSecretBinding.resolve_for_mcp`
    methods.

    Attributes:
        key:   Canonical secret identifier, e.g. ``"mcp:filesystem:token"``.
        scope: Isolation scope — ``"global"`` (no tenant), ``"tenant"``
               (requires a verified :class:`TenantContext`), or ``"profile"``.
        field: Optional sub-field hint (e.g. the HTTP header name to inject
               into). Purely advisory; the transport decides.
    """

    key: str
    scope: str = "global"
    field: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.key or not str(self.key).strip():
            raise ValueError("SecretRef.key must be a non-empty string")
        if self.scope not in ("global", "tenant", "profile"):
            raise ValueError(
                f"SecretRef.scope must be 'global', 'tenant' or 'profile', got {self.scope!r}"
            )

    @classmethod
    def parse(cls, raw: str) -> "SecretRef":
        """Parse a canonical ref string.

        Accepted forms::

            "mcp:filesystem:token"            -> scope stays "global"
            "tenant:mcp:filesystem:token"     -> scope becomes "tenant"
            "profile:mcp:filesystem:token"    -> scope becomes "profile"
        """
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"cannot parse empty secret reference: {raw!r}")
        text = raw.strip()
        scope = "global"
        for prefix in ("tenant:", "profile:"):
            if text.startswith(prefix):
                scope = prefix[:-1]
                text = text[len(prefix):]
                break
        return cls(key=text, scope=scope)


@dataclass(frozen=True)
class SecretProfile:
    """A named collection of secret references.

    This is where the **MCP mapping invariant** lives: ``mcp_matrix`` links each
    MCP server identifier an agent may call to the secret key holding the token
    that authenticates it. Profiles are owned by the secret subsystem and MUST
    NOT be duplicated inside handbag ``description.yaml`` files.

    Attributes:
        name:         Profile identifier (e.g. ``"prod-mcp"``).
        backend_hint: Optional backend name the profile prefers.
        mcp_matrix:   ``{mcp_server_id: SecretRef.key}`` mapping.
        extra:        Free-form metadata (labels, descriptions, …).
    """

    name: str
    backend_hint: Optional[str] = None
    mcp_matrix: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def ref_for_mcp(self, server_id: str) -> Optional[SecretRef]:
        """Return the SecretRef for an MCP server id, or ``None``."""
        key = self.mcp_matrix.get(server_id)
        if not key:
            return None
        return SecretRef.parse(key)


@dataclass(frozen=True)
class TransportInjection:
    """The material a transport layer injects into outgoing requests.

    This is the **only** carrier of a resolved credential value. Its ``__repr__``
    is redacted by construction so an accidental ``print(injection)`` or a log
    line never leaks the token.

    Attributes:
        headers: HTTP headers to merge into a transport request.
        env:     Environment variables for a stdio subprocess transport.
    """

    headers: Dict[str, str] = field(default_factory=dict)
    env: Dict[str, str] = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"TransportInjection(headers={{{', '.join(f'{k!r}: {REDACTED}' for k in self.headers)}}}, "
            f"env={{{', '.join(f'{k!r}: {REDACTED}' for k in self.env)}}})"
        )

    def __str__(self) -> str:  # pragma: no cover - trivial
        return repr(self)

    def is_empty(self) -> bool:
        return not self.headers and not self.env


# ── Abstract base ────────────────────────────────────────────────────────────


class LollmsSecretBinding(LollmsBaseBinding):
    """Abstract secret provider.

    Concrete backends (``env_file``, ``vault_file``, ``os_keyring``) implement
    the four primitive methods below; the rest of the contract — the profile
    registry, the MCP resolution helper, the lifecycle no-ops — is implemented
    once here so every backend behaves identically at the interface.

    Subclasses MUST call ``super().__init__(binding_name="...", **kwargs)`` and
    MUST tolerate arbitrary extra ``**kwargs`` (standard binding convention).
    """

    def __init__(self, binding_name: str, debug: Optional[bool] = False, **kwargs: Any):
        super().__init__(binding_name=binding_name, debug=debug, **kwargs)
        self.settings = kwargs

        #: In-memory profile registry. Populated eagerly from the constructor
        #: config (``model_input_parameters`` / caller-supplied) and optionally
        #: from the backend storage.
        self._profiles: Dict[str, SecretProfile] = {}

        #: Lock state — overwritten by concrete backends that support locking.
        self._locked: bool = False

        #: Optional idle auto-lock timeout (seconds). ``0`` disables it.
        self._idle_timeout_seconds: int = int(kwargs.get("idle_timeout_seconds", 0) or 0)

    # ── LollmsBaseBinding abstract surface ───────────────────────────────
    # ``list_models`` is abstract on the base binding family. For a secret
    # binding, the enumerable "models" are its profiles — return their names.
    def list_models(self) -> List[str]:
        """Return the list of registered profiles (the secret-side "models")."""
        return self.list_profiles()

    # ── lifecycle ────────────────────────────────────────────────────────

    def unlock(self, **kwargs: Any) -> bool:
        """Unlock the backend. Backends without a lock concept return True."""
        self._locked = False
        return True

    def lock(self) -> bool:
        """Lock the backend. Backends without a lock concept return True."""
        self._locked = True
        return True

    @property
    def is_locked(self) -> bool:
        return self._locked

    # ── French-vocabulary attribute parity (see the architecture spec §3) ──
    # The specification names the secret binding's operational state
    # `backend_actif` / `chemin_coffre` / `etat_verrouillage`. The library's
    # native names are `binding_name` / `_vault_path` / `is_locked`; these
    # read-only aliases expose the same semantics under the spec's vocabulary
    # so both the code and the spec stay in lock-step.

    @property
    def backend_actif(self) -> str:
        """Active backend identifier — alias of :attr:`binding_name`."""
        return str(getattr(self, "binding_name", "") or "")

    @property
    def chemin_coffre(self) -> Optional[str]:
        """Physical path of the encrypted vault, when the backend has one."""
        p = getattr(self, "_vault_path", None) or getattr(self, "vault_path", None)
        return str(p) if p else None

    @property
    def etat_verrouillage(self) -> str:
        """Cryptographic session state — ``"locked"`` or ``"unlocked"``."""
        return "locked" if self._locked else "unlocked"

    # ── primitives (abstract) ────────────────────────────────────────────

    @abstractmethod
    def get_secret(self, ref: SecretRef, *, tenant: Optional[str] = None) -> Optional[str]:
        """Return the credential for *ref*, or ``None`` when absent.

        Backends MUST NOT raise on a missing secret — a ``None`` return lets the
        caller fail closed cleanly.
        """

    @abstractmethod
    def set_secret(self, ref: SecretRef, value: str, *, tenant: Optional[str] = None) -> None:
        """Persist *value* under *ref*. Read-only backends warn and no-op."""

    @abstractmethod
    def delete_secret(self, ref: SecretRef, *, tenant: Optional[str] = None) -> bool:
        """Delete *ref*. Return True when something was removed."""

    # ── profiles ─────────────────────────────────────────────────────────

    def get_profile(self, profile_name: str) -> SecretProfile:
        """Return the named profile, raising a helpful error when absent."""
        profile = self._profiles.get(profile_name)
        if profile is None:
            known = sorted(self._profiles)
            raise KeyError(
                f"Unknown secret profile '{profile_name}'. Known profiles: {known}"
            )
        return profile

    def list_profiles(self) -> List[str]:
        """Return the sorted list of registered profile names."""
        return sorted(self._profiles.keys())

    def register_profile(self, profile: SecretProfile) -> None:
        """Register (or replace) a :class:`SecretProfile` in memory."""
        if not isinstance(profile, SecretProfile):
            raise TypeError(
                f"register_profile expects SecretProfile, got {type(profile).__name__}"
            )
        self._profiles[profile.name] = profile

    # ── MCP convenience (concrete, shared) ───────────────────────────────

    def resolve_for_mcp(
        self,
        profile_name: Optional[str],
        server_id: str,
        *,
        tenant: Optional[str] = None,
    ) -> TransportInjection:
        """Resolve the credential for an MCP *server_id* under *profile_name*.

        Resolution order:
          1. Look the profile up; raise a descriptive ``KeyError`` if the
             profile does not exist (fails closed upstream).
          2. Look the server id up in the profile's ``mcp_matrix``; raise a
             descriptive ``KeyError`` if the server is not mapped.
          3. ``get_secret`` the ref. If the backend returns ``None``, raise
             :class:`~lollms_client.secret_bindings._tenant.TenantContextError`
             or ``KeyError`` — never fall back to a literal.
          4. Build a :class:`TransportInjection` carrying the appropriate
             ``Authorization`` header.

        The returned object holds the resolved value ONLY for the duration of
        the transport call. The caller MUST NOT serialize it anywhere.
        """
        if not profile_name:
            raise KeyError(
                f"Cannot resolve MCP secret for server '{server_id}': no security profile active."
            )
        profile = self.get_profile(profile_name)
        ref = profile.ref_for_mcp(server_id)
        if ref is None:
            raise KeyError(
                f"Server '{server_id}' is not mapped in profile '{profile_name}'. "
                f"Known mappings: {sorted(profile.mcp_matrix)}"
            )

        # Tenant-scoped refs need an active verified tenant context.
        if ref.scope == "tenant" and not tenant:
            from ._tenant import TenantContextError
            raise TenantContextError(
                f"Secret '{ref.key}' is tenant-scoped but no verified tenant context is active."
            )

        value = self.get_secret(ref, tenant=tenant)
        if value is None:
            raise KeyError(
                f"Secret '{ref.key}' is not present in backend '{self.binding_name}'."
            )

        # Default to Bearer; a secret value may carry a ``field:...`` hint to
        # select the header name. Keeping it simple is deliberate: a secret
        # value is opaque and the header choice belongs to the transport.
        header_name = ref.field or self._infer_header_name(ref)
        return self._build_injection(ref, value, header_name, tenant)

    # ── internals ────────────────────────────────────────────────────────

    def _infer_header_name(self, ref: SecretRef) -> str:
        """Pick the header to inject into for *ref*.

        The secret-side field hint wins; then the profile-level hint; then a
        safe default of ``Authorization`` (which is Bearer-compatible).
        """
        if ref.field:
            return ref.field
        # Look at the profile for a field hint if the ref inherits from one.
        for profile in self._profiles.values():
            if profile.ref_for_mcp(ref.key) is not None and "header" in profile.extra:
                hint = profile.extra.get("header")
                if hint:
                    return str(hint)
        return "Authorization"

    def _build_injection(
        self,
        ref: SecretRef,
        value: str,
        header_name: str,
        tenant: Optional[str],
    ) -> TransportInjection:
        """Compose the transport injection for a resolved value.

        Kept tiny and code-path displayed so any future adjustment to the
        header contract (e.g. an API-key variant) lives in ONE place.
        """
        if header_name.lower() == "authorization":
            return TransportInjection(headers={"Authorization": f"Bearer {value}"})
        return TransportInjection(headers={header_name: value})

    # ── profiles-from-config helper ──────────────────────────────────────

    def _register_profiles_from_config(self, profiles_cfg: Optional[Dict[str, Any]]) -> None:
        """Bulk-register profiles declared in a constructor config block.

        Accepted shape::

            {
                "prod-mcp": {
                    "backend_hint": "vault_file",
                    "mcp_matrix": {"filesystem": "mcp:filesystem:token"},
                    "extra": {"header": "Authorization"},
                },
            }
        """
        if not profiles_cfg:
            return
        if not isinstance(profiles_cfg, dict):
            ASCIIColors.warning(
                f"[{self.binding_name}] 'profiles' config must be a dict; ignoring."
            )
            return
        for name, body in profiles_cfg.items():
            if not isinstance(body, dict):
                continue
            self.register_profile(
                SecretProfile(
                    name=str(name),
                    backend_hint=body.get("backend_hint"),
                    mcp_matrix=dict(body.get("mcp_matrix") or {}),
                    extra=dict(body.get("extra") or {}),
                )
            )
