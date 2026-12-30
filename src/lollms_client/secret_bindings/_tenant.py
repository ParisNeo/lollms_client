
"""Tenant isolation context for the secret subsystem.

``lollms_client`` is intentionally agnostic to application-level user models.
This module provides the neutral primitive the host application uses after it
has verified an identity through its own authority (a signed JWT, a session
cookie validated by middleware, a service mesh identity, …).

**Host contract (normative):**

* The host MUST validate the caller's identity with a strong authority *before*
  calling :meth:`LollmsClient.set_tenant_context`.
* The host MUST NEVER read a user identifier out of an unverified request body
  and pass it here — that would enable privilege escalation across secret
  profiles.
* ``verified_by`` is an opaque provenance tag (e.g. ``"jwt:sha256"``). It
  documents *how* the identity was verified and is never itself a credential.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

#: Default lifetime of a verified tenant context (seconds). Resolution of a
#: tenant-scoped secret fails closed once this elapses.
DEFAULT_TTL_SECONDS = 3600


@dataclass(frozen=True)
class TenantContext:
    """An authority-verified isolation context.

    Attributes:
        tenant_id:    Verified tenant / user identifier produced by the host.
        verified_by:  Opaque provenance tag describing HOW identity was checked
                      (e.g. ``"jwt:sha256"``, ``"mtls"``). Never a credential.
        issued_at:    Unix timestamp (seconds) when the context was created.
        expires_at:   Unix timestamp (seconds) after which the context is stale.
        scopes:       Optional free-form scope labels for reporting/auditing.
    """

    tenant_id: str
    verified_by: str
    issued_at: float
    expires_at: float
    scopes: tuple[str, ...] = field(default_factory=tuple)

    def is_expired(self, *, now: Optional[float] = None) -> bool:
        current = time.time() if now is None else now
        return current >= self.expires_at

    def to_opaque(self) -> dict:
        """Return an opaque, read-only view safe to hand to tools / logs.

        Contains no secret material — only the verified identity tag and
        expiry. Tools may inspect this to make authorization decisions, but
        never to retrieve a secret value (that must go through the resolver).
        """
        return {
            "tenant_id": self.tenant_id,
            "verified_by": self.verified_by,
            "expires_at": self.expires_at,
            "scopes": list(self.scopes),
        }


class TenantContextError(PermissionError):
    """Raised when a tenant-scoped secret is accessed without a valid context."""


def build_tenant_context(
    *,
    tenant_id: str,
    verified_by: str,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    scopes: Optional[tuple[str, ...]] = None,
) -> TenantContext:
    """Construct a fresh verified tenant context.

    Validates that both identifiers are non-empty — a tenant context without
    provenance or without an identity is useless and dangerous, so it is
    rejected at construction rather than at resolution time.
    """
    if not tenant_id or not str(tenant_id).strip():
        raise ValueError("tenant_id must be a non-empty string")
    if not verified_by or not str(verified_by).strip():
        raise ValueError("verified_by provenance tag must be a non-empty string")
    now = time.time()
    return TenantContext(
        tenant_id=str(tenant_id),
        verified_by=str(verified_by),
        issued_at=now,
        expires_at=now + max(1, int(ttl_seconds)),
        scopes=tuple(scopes or ()),
    )
