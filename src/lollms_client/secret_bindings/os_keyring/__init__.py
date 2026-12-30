
"""OS-native keyring secret binding.

Delegates storage to the operating system's credential vault:

* **Windows** — Windows Credential Manager (via the ``keyring`` package or
  ``win32cred``);
* **Linux** — D-Bus Secret Service (GNOME Keyring, KWallet) through ``keyring``;
* **macOS** — the Keychain (via ``keyring``).

When no OS keyring is available (a common Linux situation in containers and
CI), the binding transparently falls back to an internal ``vault_file``
instance. The fallback requires a passphrase to unlock — this mirrors the
security posture of the other backends: never silently degrade to plaintext.

The ``keyring`` package is an **optional** dependency — the module imports it
lazily so importing ``lollms_client`` never fails on a machine without it.
"""

from __future__ import annotations

from typing import Any, Optional

from ascii_colors import ASCIIColors, trace_exception
from ..lollms_secret_binding import LollmsSecretBinding, SecretRef

BindingName = "OSKeyringSecretBinding"

#: Default service name used when talking to the OS keyring. Kept stable so
#: values written by one process are readable by the next.
_DEFAULT_SERVICE = "lollms_client.secrets"


class OSKeyringSecretBinding(LollmsSecretBinding):
    """Secret provider backed by the OS-native keyring (with vault fallback)."""

    def __init__(self, **kwargs: Any):
        super().__init__(binding_name="os_keyring", **kwargs)
        self._service_name: str = str(kwargs.get("service_name") or _DEFAULT_SERVICE)
        self._keyring: Optional[Any] = None
        self._fallback: Optional[LollmsSecretBinding] = None

        self._register_profiles_from_config(kwargs.get("profiles"))
        self._keyring = self._try_open_keyring()
        if self._keyring is None:
            self._fallback = self._build_fallback(kwargs)
        self._locked = self._keyring is None and self._fallback is not None

    # ── lifecycle ────────────────────────────────────────────────────────

    def unlock(self, **kwargs: Any) -> bool:
        if self._keyring is not None:
            self._locked = False
            return True
        if self._fallback is not None:
            ok = self._fallback.unlock(**kwargs)
            self._locked = not ok
            return ok
        return False

    def lock(self) -> bool:
        if self._fallback is not None:
            self._fallback.lock()
        self._locked = True
        return True

    @property
    def is_locked(self) -> bool:
        if self._keyring is not None:
            return False
        if self._fallback is not None:
            return self._fallback.is_locked
        return True

    # ── primitives ───────────────────────────────────────────────────────

    def get_secret(self, ref: SecretRef, *, tenant: Optional[str] = None) -> Optional[str]:
        account = self._account_for(ref, tenant)
        if self._keyring is not None:
            try:
                return self._keyring.get_password(self._service_name, account)
            except Exception as exc:
                trace_exception(exc)
                ASCIIColors.warning(
                    f"[os_keyring] get_password failed for '{account}': {exc} — returning None."
                )
                return None
        if self._fallback is not None:
            return self._fallback.get_secret(ref, tenant=tenant)
        return None

    def set_secret(self, ref: SecretRef, value: str, *, tenant: Optional[str] = None) -> None:
        account = self._account_for(ref, tenant)
        if self._keyring is not None:
            try:
                self._keyring.set_password(self._service_name, account, value)
                return
            except Exception as exc:
                trace_exception(exc)
                ASCIIColors.warning(
                    f"[os_keyring] set_password failed for '{account}': {exc} — falling back."
                )
        if self._fallback is not None:
            self._fallback.set_secret(ref, value, tenant=tenant)
            return
        raise PermissionError("No OS keyring or fallback vault available.")

    def delete_secret(self, ref: SecretRef, *, tenant: Optional[str] = None) -> bool:
        account = self._account_for(ref, tenant)
        if self._keyring is not None:
            try:
                self._keyring.delete_password(self._service_name, account)
                return True
            except Exception:
                # Keyring raises when the entry does not exist — treat as a no-op.
                pass
        if self._fallback is not None:
            return self._fallback.delete_secret(ref, tenant=tenant)
        return False

    # ── internals ────────────────────────────────────────────────────────

    def _account_for(self, ref: SecretRef, tenant: Optional[str]) -> str:
        if ref.scope == "tenant" and tenant:
            return f"t:{tenant}:{ref.key}"
        return ref.key

    def _try_open_keyring(self) -> Optional[Any]:
        """Attempt to attach to the OS keyring; return None when unavailable."""
        try:
            import keyring
            # Force keyring to resolve the current backend — if it fails (no
            # Secret Service, no D-Bus), the ``get_keyring`` call raises.
            keyring.get_keyring()
            return keyring
        except Exception as exc:
            ASCIIColors.info(
                f"[os_keyring] OS keyring unavailable ({exc}); will fall back to vault_file."
            )
            return None

    def _build_fallback(self, kwargs: dict) -> Optional[LollmsSecretBinding]:
        """Construct a ``vault_file`` fallback when the OS keyring is absent."""
        try:
            from ..vault_file import VaultFileSecretBinding
            fallback_kwargs = dict(kwargs)
            # Reuse the caller's vault_path / KDF tuning; profiles are already
            # registered on this binding but the fallback needs them too.
            fallback_kwargs.setdefault(
                "vault_path", kwargs.get("fallback_vault_path") or kwargs.get("vault_path"),
            )
            fallback = VaultFileSecretBinding(**fallback_kwargs)
            for name in self.list_profiles():
                fallback.register_profile(self._profiles[name])
            return fallback
        except Exception as exc:
            trace_exception(exc)
            ASCIIColors.error(
                f"[os_keyring] could not build fallback vault: {exc} — binding will stay locked."
            )
            return None
