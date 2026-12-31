
"""Argon2id + AES-GCM encrypted local vault.

Storage model
-------------
A single encrypted blob under ``<lollms_data_folder>/secrets/vault.bin``:

    +------------------+-----------------+---------------------------+
    | magic "LLV1" (4) | salt (16 bytes) | nonce (12) + ciphertext   |
    +------------------+-----------------+---------------------------+

* **KDF**: Argon2id (memory-hard) deriving a 32-byte key from the user's
  passphrase + the per-file salt.
* **Cipher**: AES-256-GCM (authenticated encryption) keyed by the derived key.
* **Payload**: UTF-8 JSON mapping of canonical secret ids (``SecretRef.key``)
  to plaintext values (plus optional tenant prefixes).

Unlock flow
-----------
The binding starts **locked**. The host unlocks it explicitly (interactive
passphrase prompt, or programmatic ``unlock(passphrase=...)``). Until unlocked,
``get_secret`` returns ``None`` (fail-closed path).

An optional idle auto-lock timeout (``idle_timeout_seconds``) relocks the
binding after the timeout elapses without activity. Every successful secret
read touches an internal timestamp to reset the timer.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from ascii_colors import ASCIIColors, trace_exception
from ..lollms_secret_binding import LollmsSecretBinding, SecretRef

BindingName = "VaultFileSecretBinding"

#: Envelope magic — identifies our format and forbids cross-format confusion.
_MAGIC = b"LLV1"

#: Argon2id parameter defaults — tuneable via ``argon2_time_cost`` /
#: ``argon2_memory_cost`` / ``argon2_parallelism`` in the global config.
_DEFAULT_TIME_COST = 3
_DEFAULT_MEMORY_COST = 65536  # 64 MiB
_DEFAULT_PARALLELISM = 4


class VaultFileSecretBinding(LollmsSecretBinding):
    """Passphrase-protected encrypted vault backed by a single file."""

    def __init__(self, **kwargs):
        super().__init__(binding_name="vault_file", **kwargs)
        self._vault_path: Path = self._resolve_vault_path(kwargs.get("vault_path"))
        self._vault_path.parent.mkdir(parents=True, exist_ok=True)

        # KDF tuning (all optional).
        self._time_cost = int(kwargs.get("argon2_time_cost", _DEFAULT_TIME_COST))
        self._memory_cost = int(kwargs.get("argon2_memory_cost", _DEFAULT_MEMORY_COST))
        self._parallelism = int(kwargs.get("argon2_parallelism", _DEFAULT_PARALLELISM))

        # In-memory master key, cleared by lock().
        self._key: Optional[bytes] = None
        self._last_activity: float = 0.0
        self._locked = True

        # Register profiles from constructor config.
        self._register_profiles_from_config(kwargs.get("profiles"))

        # Optional auto-unlock: when a passphrase is supplied in the binding
        # config (``passphrase`` / ``vault_passphrase``) the vault opens on
        # load so callers do not need an explicit ``unlock_vault`` step.
        passphrase = kwargs.get("passphrase") or kwargs.get("vault_passphrase")
        if passphrase:
            self.unlock(passphrase=str(passphrase))

    # ── lifecycle ────────────────────────────────────────────────────────

    def unlock(self, **kwargs: Any) -> bool:
        """Unlock the vault with a passphrase.

        Accepts ``passphrase`` kwarg (``str``). Without a passphrase the method
        prompts the terminal via ``getpass`` (interactive UX). On success the
        master key is held in memory until :meth:`lock` is called or the idle
        timer expires.
        """
        password = kwargs.get("passphrase")
        if password is None:
            import getpass
            password = getpass.getpass("Vault passphrase: ")
        if not password:
            self._last_error = "Empty passphrase"
            return False
        try:
            self._key = self._derive_key(str(password).encode("utf-8"))
            self._locked = False
            self._last_activity = time.monotonic()
            return True
        except Exception as exc:
            trace_exception(exc)
            self._last_error = f"Unlock failed: {exc}"
            self._key = None
            self._locked = True
            return False

    def lock(self) -> bool:
        """Wipe the master key from memory and re-lock the vault."""
        self._key = b"\x00" * (len(self._key) if self._key else 32)
        self._key = None
        self._locked = True
        return True

    @property
    def is_locked(self) -> bool:
        if not self._locked and self._idle_timeout_seconds:
            elapsed = time.monotonic() - self._last_activity
            if elapsed >= self._idle_timeout_seconds:
                self.lock()
        return self._locked

    # ── primitives ───────────────────────────────────────────────────────

    def get_secret(self, ref: SecretRef, *, tenant: Optional[str] = None) -> Optional[str]:
        self._touch()
        if self.is_locked or not self._key:
            ASCIIColors.warning(
                "[vault_file] get_secret called while locked — returning None (fail-closed)."
            )
            return None
        payload = self._read_payload()
        if payload is None:
            return None
        key = self._tenant_prefix(ref, tenant)
        return payload.get(key)

    def set_secret(self, ref: SecretRef, value: str, *, tenant: Optional[str] = None) -> None:
        self._touch()
        if self.is_locked or not self._key:
            raise PermissionError("Cannot set_secret on a locked vault; call unlock() first.")
        payload = self._read_payload() or {}
        payload[self._tenant_prefix(ref, tenant)] = value
        self._write_payload(payload)

    def delete_secret(self, ref: SecretRef, *, tenant: Optional[str] = None) -> bool:
        self._touch()
        if self.is_locked or not self._key:
            raise PermissionError("Cannot delete_secret on a locked vault; call unlock() first.")
        payload = self._read_payload()
        if not payload:
            return False
        key = self._tenant_prefix(ref, tenant)
        if key not in payload:
            return False
        payload.pop(key)
        self._write_payload(payload)
        return True

    # ── internals ────────────────────────────────────────────────────────

    def _resolve_vault_path(self, override: Any) -> Path:
        if override:
            return Path(override).expanduser().resolve()
        return self.resolve_data_path("secrets", "vault.bin")

    def _tenant_prefix(self, ref: SecretRef, tenant: Optional[str]) -> str:
        if ref.scope == "tenant" and tenant:
            return f"t:{tenant}:{ref.key}"
        return ref.key

    def _touch(self) -> None:
        self._last_activity = time.monotonic()

    def _argon2_params(self) -> tuple:
        try:
            from argon2.low_level import Type
            return (self._time_cost, self._memory_cost, self._parallelism, Type.ID)
        except Exception:
            # Argon2 unavailable — fall back to a warning-able stub.
            return None

    def _derive_key(self, password: bytes, *, salt: Optional[bytes] = None) -> bytes:
        """Derive a 32-byte key from *password* + the file salt (Argon2id)."""
        if salt is None:
            salt = self._load_or_create_salt()
        params = self._argon2_params()
        if params is None:
            # No Argon2 -> refuse to operate on a vault (never weaken crypto).
            raise RuntimeError(
                "argon2-cffi is not installed. The vault requires Argon2id; "
                "install `argon2-cffi` to unlock it."
            )
        time_cost, memory_cost, parallelism, type_enum = params
        from argon2.low_level import hash_secret_raw
        return hash_secret_raw(
            secret=password,
            salt=salt,
            time_cost=time_cost,
            memory_cost=memory_cost,
            parallelism=parallelism,
            hash_len=32,
            type=type_enum,
        )

    def _load_or_create_salt(self) -> bytes:
        """Load the per-file salt or generate it (and persist it) if fresh."""
        salt_path = self._vault_path.with_suffix(".salt")
        if salt_path.exists():
            return salt_path.read_bytes()
        salt = os.urandom(16)
        salt_path.write_bytes(salt)
        try:
            os.chmod(salt_path, 0o600)
        except OSError:
            pass
        return salt

    def _read_payload(self) -> Optional[Dict[str, str]]:
        """Decrypt and parse the vault blob. Returns None when the file is empty."""
        if not self._vault_path.exists():
            return {}
        if not self._key:
            return None
        raw = self._vault_path.read_bytes()
        if not raw:
            return {}
        if not raw.startswith(_MAGIC):
            raise ValueError(f"unknown vault file format (missing {_MAGIC!r} magic)")

        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        body = raw[len(_MAGIC):]
        nonce_len = 12
        nonce, ct = body[:nonce_len], body[nonce_len:]
        plaintext = AESGCM(self._key).decrypt(nonce, ct, associated_data=None)
        return json.loads(plaintext.decode("utf-8"))

    def _write_payload(self, payload: Dict[str, str]) -> None:
        """Encrypt *payload* with a fresh random nonce and write it atomically."""
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        nonce = os.urandom(12)
        plaintext = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ct = AESGCM(self._key).encrypt(nonce, plaintext, associated_data=None)
        blob = _MAGIC + nonce + ct
        tmp = self._vault_path.with_suffix(".tmp")
        tmp.write_bytes(blob)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self._vault_path)
