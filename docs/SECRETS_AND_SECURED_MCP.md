
# Secrets Subsystem & Secured MCP Authentication

> **Status:** ✅ implemented (T1–T10) · **Owner:** ParisNeo · **Scope:** `lollms_client`
>
> **See also:** [`MULTI_USER_ARCHITECTURE.md`](./MULTI_USER_ARCHITECTURE.md) — how a multi-user host
> application embeds this subsystem (handbag portability, the `description.yaml` binding standard, the
> `LollmsClient` → `LollmsPersonality` → harness orchestration chain, and the host-verified tenant contract).
>
> Implementation map: `src/lollms_client/secret_bindings/` (`lollms_secret_binding.py`, `_redaction.py`,
> `_tenant.py`, `env_file/`, `vault_file/`, `os_keyring/`), `lollms_core.py` (`secrets` modality +
> `set_tenant_context`), `lollms_tools_binding.py` (`Env` + `LollmsCompositeToolBinding`),
> `tools_bindings/mcp/__init__.py` (auth resolution, per-`(alias, auth_scope)` sessions),
> `lollms_personality/mcp_hooks.py` (auth/secret_ref), `lollms_personality.py` (security_profile +
> dynamic swap + MCP handbag mount + harness seam), `lollms_types.py` (`ToolContext` security fields).
> Verified by `test/test_secrets_and_secured_mcp.py` (28 tests) and `test/test_handbag_mcp.py` (16 tests).

This document is the authoritative low-level design for three subsystems that together
let an agent (handbag / `LollmsPersonality`) authenticate to Model Context Protocol (MCP)
servers **without ever carrying a credential**:

1. **`LoLLMs_SecretBindings`** — a declarative secret-provider binding family.
2. **MCP binding hardening** — reference-based auth, transport-only injection, per-identity sessions.
3. **Personality security profiles** — per-instance identity, dynamic swap, harness interception, tenant context.

---

## 1. Design invariants (non-negotiable)

| # | Invariant | Enforcement point |
|---|-----------|-------------------|
| I1 | A credential **never** appears in a prompt, in `virtual_history`, in a tool result, or in a log line. | `lollms_chat_core.execute_tool_call` + `TransportInjection.__repr__` |
| I2 | A handbag (`SOUL.md`, `skills/`, `tools/`, `mcp/`) **never** contains a secret — only references (`secret_ref`). | `mcp_hooks.parse_mcp_manifest` rejects inline credential-looking values |
| I3 | Resolution is **per personality instance**: two instances of the same handbag can hold disjoint credentials. | MCP session cache keyed `(alias, auth_scope)` where `auth_scope = f(profile, tenant)` |
| I4 | Missing/failed secret resolution **fails closed** (HTTP 503 / tool error) — never falls back to a literal. | `MCPBinding._resolve_transport_auth` |
| I5 | `lollms_client` is **agnostic to app-level users**. It never stores a user table; identity must be authority-verified by the host. | `secret_bindings._tenant` contract + `LollmsClient.set_tenant_context` |
| I6 | Secrets are **declared** in `description.yaml` (`is_secret: true` already exists) — there is no parallel ad-hoc secret detector. | reuse `lollms_config_cli_env._is_secret_config_key` |
| I7 | Every new binding follows the family standard: `description.yaml` + `**kwargs` constructor + `BindingName` module symbol. | declared convention |
| I8 | Backward compatibility: legacy literal `auth_config {token|key}` keeps working (with a one-time deprecation warning). Strictness applies only to the new `auth:` / `secret_ref` path. | `MCPBinding.add_server` |

---

## 2. Subsystem A — `LoLLMs_SecretBindings`

### 2.1 Package layout

Mirrors the existing binding-family layout (`llm_bindings/`, `tools_bindings/`, `rag_bindings/`…):

```
src/lollms_client/secret_bindings/
    __init__.py                     # LollmsSecretBinding, LollmsSecretBindingManager, data model
    lollms_secret_binding.py        # abstract base + dataclasses (SecretRef, SecretProfile, TransportInjection)
    _redaction.py                   # redact_secret_dict(), is_secret_like()
    _tenant.py                      # TenantContext + validation contract
    env_file/   __init__.py  description.yaml     # process-env / .env read-through (dev, CI)
    vault_file/ __init__.py  description.yaml     # Argon2id + AES-GCM encrypted local vault (portable)
    os_keyring/ __init__.py  description.yaml     # Windows Credential Manager / Linux Secret Service / macOS Keychain
```

### 2.2 Data model (`lollms_secret_binding.py`)

```python
@dataclass(frozen=True)
class SecretRef:
    key: str                       # canonical id, e.g. "mcp:filesystem:token"
    scope: str = "global"          # "global" | "tenant" | "profile"
    field: Optional[str] = None    # optional sub-field (e.g. header name hint)

@dataclass(frozen=True)
class SecretProfile:
    name: str
    backend_hint: Optional[str] = None
    mcp_matrix: Dict[str, str] = field(default_factory=dict)   # {server_id: SecretRef.key}
    extra: Dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class TransportInjection:
    headers: Dict[str, str] = field(default_factory=dict)
    env: Dict[str, str] = field(default_factory=dict)
    def __repr__(self): return "TransportInjection(<redacted>)"
```

`SecretRef` is a **pointer**, never a value — this is what lives in YAML and configs.
`SecretProfile.mcp_matrix` is the transversal MCP mapping required by the spec: it is owned
by the secret subsystem and **never duplicated** in handbag `description.yaml`.

### 2.3 Abstract base contract

```python
class LollmsSecretBinding(LollmsBaseBinding):
    def __init__(self, binding_name: str, debug=False, **kwargs): ...
    # lifecycle
    def unlock(self, **kwargs) -> bool: ...
    def lock(self) -> bool: ...
    @property
    def is_locked(self) -> bool: ...
    # spec-vocabulary aliases (read-only): the architecture spec §3 names the
    # operational state backend_actif / chemin_coffre / etat_verrouillage.
    @property
    def backend_actif(self) -> str: ...          # == binding_name
    @property
    def chemin_coffre(self) -> Optional[str]: ... # vault path, when the backend has one
    @property
    def etat_verrouillage(self) -> str: ...      # "locked" | "unlocked"
    # primitives (abstract)
    def get_secret(self, ref: SecretRef, *, tenant: Optional[str] = None) -> Optional[str]: ...
    def set_secret(self, ref: SecretRef, value: str, *, tenant: Optional[str] = None) -> None: ...
    def delete_secret(self, ref: SecretRef, *, tenant: Optional[str] = None) -> bool: ...
    # profiles
    def get_profile(self, profile_name: str) -> SecretProfile: ...
    def list_profiles(self) -> List[str]: ...
    # MCP convenience (implemented once on the base)
    def resolve_for_mcp(self, profile_name: str, server_id: str, *, tenant=None) -> TransportInjection: ...
```

### 2.4 Backends

| Backend | Storage | Unlock | Notes |
|---------|---------|--------|-------|
| `env_file` | process env / `.env` | n/a (always readable) | read-through; `set_secret` is a no-op + warning |
| `vault_file` | `<data_folder>/secrets/vault.bin` | **Argon2id + user passphrase** (decided) | AES-GCM entries per `SecretRef.key`; idle auto-lock |
| `os_keyring` | Windows Credential Manager / Linux D-Bus Secret Service / macOS Keychain | OS session | falls back to `vault_file` on Linux when no Secret Service is available |

All OS calls are wrapped in bounded-timeout helpers; failures set `is_locked` — never raise.

### 2.5 `description.yaml` (three-tier convention, as for other binding families)

```yaml
title: Argon2id Encrypted Vault Secret Binding
author: ParisNeo
global_input_parameters:     # Tier 1 — the backend / host-level vault config
  - {name: vault_path, type: str, default: "", description: "...", mandatory: false}
  - {name: idle_timeout_seconds, type: int, default: 900, description: "..."}
  - {name: argon2_time_cost, type: int, default: 3}
  - {name: argon2_memory_cost, type: int, default: 65536}
  - {name: argon2_parallelism, type: int, default: 4}
model_input_parameters:      # Tier 2 — per-profile: the SecretProfile name + matrix
  - {name: profiles, type: dict,
     description: "Named profiles: {profile_name: {backend_hint, mcp_matrix, extra}}."}
commands:                    # Tier 3 — lifecycle / MCO
  - {name: unlock_vault, ...}
  - {name: lock_vault, ...}
  - {name: rotate_key, ...}
  - {name: test_profile, ...}
  - {name: list_profiles, ...}
```

> Tier names are **canonical since the §2 alignment**: `global_input_parameters` +
> `model_input_parameters` + `commands`. The legacy flat `input_parameters` block is
> still read by the loaders (backward compat) but the secret bindings were migrated
> like every other binding family.

### 2.6 Secret-key redaction

`_redaction.is_secret_like(key)` delegates to `lollms_config_cli_env._is_secret_config_key`
(single source of truth). `redact_secret_dict(d)` replaces every secret-like value with
`"<redacted>"`; `Handbag.mcp_manifest_summary()` now uses it instead of its own inline redaction.

---

## 3. Subsystem B — `secrets` as a first-class `LollmsClient` modality

`src/lollms_client/lollms_core.py` gains the 10th modality, following the **existing**
two-tier pattern exactly (no new architecture — one more row):

- constructor params: `secret_binding_name`, `secret_binding_config`,
  `secret_binding_profiles`, `secret_model_profiles`,
  `secret_bindings_dir = Path(__file__).parent / "secret_bindings"`;
- `self.secrets`, `self.secretss` (dict of aliases), `_active_secret_alias`,
  `self.secrets_binding_profiles_registry`, `self.secrets_model_profiles_registry`
  — note the **plural** `secrets_` prefix on the two registries; they are not
  named `secret_binding_profiles_registry`;
- manages `LollmsSecretBindingManager` (same `_load_binding_class` / `BindingName` pattern as `LollmsTOOLBindingManager`);
- `switch_secrets`, `mount_secrets`, `ensure_secrets`, `update_secret_binding`;
- participation in the post-init modality check + `_maybe_eager` + `save_config` (values never written — refs only);
- new host-facing contract:

```python
def set_tenant_context(self, *, tenant_id: str, verified_by: str) -> None
```
Stores a cryptographically tagged, expiring `TenantContext`; the secret resolver refuses
tenant-scoped refs without a valid context.

### 3.1 Config-map & profile support (wizard / GUI parity)

The `secrets` modality is a first-class citizen of the **Two-Tier Profile System**
exactly like `llm`, `tts`, `tti`… — it can be configured from the CLI wizard, the
GUI settings page, a YAML/env config file, or the programmatic config API.

Canonical config-map keys (flat env form; nested YAML form is the same shape
`secrets:` → `bindings:` / `profiles:`):

```ini
# Tier 1 — binding instances ("servers"/backends)
SECRETS_BINDINGS_MASTER_BINDING_NAME=vault_file
SECRETS_BINDINGS_MASTER_VAULT_PATH=~/.lollms/secrets/vault.bin

# Tier 2 — model profiles (a named secret profile + backend selection)
SECRETS_PROFILES_PROD_BINDING_ALIAS=master
SECRETS_PROFILES_PROD_MODEL_NAME=prod-mcp
SECRETS_PROFILES_PROD_IS_DEFAULT=true
```

Notes:

- `model_name` on a secrets profile is the **secret-profile name** (the secrets
  subsystem enumerates its own `SecretProfile`s as its "models" —
  `LollmsSecretBinding.list_models()` returns them). It is forwarded to the
  binding as `profiles` via the resolved `binding_config`.
- `secrets` is the only modality whose `LollmsClient` constructor kwarg prefix is
  **singular** (`secret_binding_profiles`, `secret_model_profiles`,
  `secret_binding_name`, `secret_binding_config`). `build_client_config()`,
  `get_client_from_env()` and the GUI validator all perform that mapping for you.
- `secrets` defaults to **disabled** in `build_client_config()` (like every
  modality other than `llm`): pass `secrets=True` to build it.
- **Wizard / CLI**: `lollms-code`'s configuration wizard exposes a *Configure SECRETS*
  entry (`lollms_config_cli_env.py`). The binding step prompts only the declared scalar
  instance parameters (`vault_path`, `idle_timeout_seconds`, `argon2_*`); the per-profile
  `profiles` dict declaration is intentionally NOT prompted (it is a dict, edited
  programmatically). The profile step lists the binding's secret profiles via
  `list_models()` and falls back to manual name entry on a fresh, empty vault. The
  binding-instance client is built through the same `secret_*` kwarg mapping.
- `secrets` is a **lazy** modality: it is never eagerly mounted at client
  construction (the vault starts locked and prompts for a passphrase on first
  use). Pass `lazy_modalities=["secrets"]` explicitly, or rely on the
  config layer's `_LAZY_MODALITIES` which already includes it.

Programmatic use:

```python
from lollms_client.lollms_config_api import build_client_config
from lollms_client import LollmsClient

cfg = {...}  # flat config map as above
client = LollmsClient(lazy_modalities=["secrets"], **build_client_config(cfg, secrets=True))
client.ensure_secrets("prod")     # mounts the vault binding on demand
```

### `Env` extension (`lollms_tools_binding.py`)

- `_MODALITIES` gains `"secrets"` ⇒ `secrets_switch` + handle/registry resolution come for free;
- `env.get_security_context()` returns an **opaque, read-only** view of the active tenant;
- `build_env(..., security_profile=None)` lets the harness pass the *profile name* (never a secret).

---

## 4. Subsystem C — MCP binding: reference auth, transport-only injection, per-identity sessions

All edits are surgical in `src/lollms_client/tools_bindings/mcp/__init__.py`.

### 4.1 `auth_config` becomes reference-based

```yaml
auth_config:
  type: bearer            # bearer | api_key | oauth_introspect | custom
  secret_ref: "mcp:filesystem:token"   # preferred — points into the secret profile matrix
  header_name: "X-API-Key"             # for api_key
  profile: "prod-mcp"                  # optional override of env.security_profile
```
Legacy `token:` / `key:` stay accepted with a deprecation warning.

### 4.2 `_prepare_http_headers(alias, *, injection=None)`

Single header-assembly point. Order: base headers ← `injection.headers` ← legacy literal.
If the config declares `secret_ref` and no backend/injection is available ⇒ **fail closed**.

### 4.3 Per-identity sessions

`_mcp_sessions` / `_exit_stacks` / `_initialization_status` / `_discovered_tools_cache`
are keyed `(alias, auth_scope)` with `auth_scope = Fingerprint(profile, tenant)` (an opaque
string — no secret material). Two personalities hitting the same HTTP server with different
profiles get two `httpx2.AsyncClient`s and two sessions. Stdio servers ignore the scope.
`_discovered_tools_cache` stays alias-keyed (tool schemas are identity-independent).

### 4.4 Call-time resolution

`execute_tool` resolves the injection at call time:

1. `profile = config.auth.profile or env.security_profile or env.get_custom("security_profile")`
2. `tenant = env.get_security_context()`
3. `binding = env.secrets` → `binding.resolve_for_mcp(profile, alias, tenant=…)`
4. inject into the transport; the `TransportInjection` object is **never** serialized back into the result/logs.

### 4.5 Inline-secret rejection

`add_server` rejects credential-looking literals (`Bearer …`, `sk-…`, `ghp_…`, `AKIA…`,
32-hex) in `headers` / `auth_config` unless `allow_inline_secret=True` (audited escape hatch).

---

## 5. Subsystem D — Handbag manifests: declare, never store

`lollms_personality/mcp_hooks.py`:

- `MCPServerSpec` gains `auth: Dict[str,Any]` and `secret_refs: List[str]`.
- YAML `auth:` block (`type`, `secret_ref`, `profile`, `header_name`) replaces free-form
  credential headers.
- `${secret:<key>}` / `${VAR}` placeholders are **not** expanded at parse time — only by the
  secret subsystem at resolve time.
- `parse_mcp_manifest` raises `MCPConfigError` if `Authorization` / `X-API-Key` / `Cookie`
  carries a literal credential-looking value.

Example manifest (handbag side — portable, zero secrets):

```yaml
# mcp/filesystem.yaml
title: Filesystem
transport: http
url: https://mcp.internal/filesystem
auth:
  type: bearer
  secret_ref: "mcp:filesystem:token"
security: {allow_file_write: true, allow_shell: false, allowed_paths: ["/workspace"]}
timeout_seconds: 30
```

---

## 6. Subsystem E — Personality: per-instance security profile + harness seam

### 6.1 Constructor & dynamic permutation

- `LollmsPersonality(..., security_profile=None, secret_binding=None)`;
  persisted in `to_dict()/from_dict()`.
- `from_handbag(..., security_profile=None)` forwards it **and mounts `hb.enabled_mcp_servers`**
  (the MCP specs are currently orphaned). LCP tools + `MCPBinding` compose into the
  personality's tool binding.
- `set_security_profile(profile) -> bool` — updates `self._security_profile`, bumps
  `self._auth_epoch`, invalidates only this instance's MCP auth scope; the conversation is untouched.
- `rotate_credentials() -> bool` — forces re-resolution on the next tool call.

### 6.2 Harness interception

`ToolContext` gains `security_profile`, `secret_binding`, `auth_epoch`, `tenant_context`.
In `execute_tool_call` (`lollms_chat_core.py:1416`), *before* dispatch, for MCP tools:

1. enforce the handbag `spec.security` posture (`denied_tools`, `allowed_paths`, `approval_required`);
2. tag the call with the instance's profile + epoch;
3. build `env` with `security_profile` + tenant so `MCPBinding` resolves the secret **inside the transport layer**;
4. invariant assert: the resolved value never appears in the returned result or logs.

### 6.3 Multi-instance isolation

Two `LollmsPersonality` instances built from the same handbag with different profiles
(`prod-mcp` / `dev`) get disjoint MCP sessions (invariant I3).

### 6.4 Host multi-tenant contract

`lollms_client` never reads `user_id` from a request body. The host validates its own signed
token (JWT/middleware) and calls `client.set_tenant_context(tenant_id=…, verified_by=…)`.
The relationship *verified user ↔ Personality instance ↔ resolved MCP tool* is then hermetic
per request.

---

## 7. Delivery order (tickets)

| # | Ticket | Files |
|---|--------|-------|
| T1 | Data model + redaction + tenant contract | `secret_bindings/lollms_secret_binding.py`, `_redaction.py`, `_tenant.py` |
| T2 | Abstract base + manager + `env_file` + `vault_file` | `secret_bindings/` |
| T3 | `os_keyring` backend | `secret_bindings/os_keyring/` |
| T4 | Register `secrets` modality + `Env` extension | `lollms_core.py`, `lollms_tools_binding.py` |
| T5 | MCP binding: `secret_ref`, injection, per-scope sessions | `tools_bindings/mcp/__init__.py`, `description.yaml` |
| T6 | Handbag manifests: `auth`/`secret_ref`, reject inline secrets | `lollms_personality/mcp_hooks.py` |
| T7 | Personality: `security_profile`, dynamic swap, harness seam | `lollms_personality.py`, `lollms_types.py`, `lollms_chat_core.py` |
| T8 | Tenant context + host contract doc | `secret_bindings/_tenant.py`, `lollms_core.py` |
| T9 | Lifecycle commands (`rotate_key`, `test_profile`, `lock_vault`, `unlock_vault`, `list_profiles`) | `description.yaml`s |
| T10 | Tests + example (`examples/mcp_secrets_personality_example.py`) | `test/`, `examples/` |

---

## 8. Verification

1. `vault_file`: Argon2id+AES-GCM round-trip, tamper detection, idle auto-lock.
2. `MCPBinding._prepare_http_headers(injection=…)` ordering; inline literal rejection; fail-closed 503 when the secret backend is missing.
3. Two personalities / two profiles against a local echo MCP server → observed `Authorization` matches the profile, never crossed.
4. Invariant check: dump full prompt + `virtual_history` + tool result for a turn → resolved token string absent.
5. Full `pytest` on Python 3.11/3.12 (3.14 has environmental failures unrelated to this code); note that the runner here is Python 3.14, so tests should run under the package's standard environment when available.
6. Stdio MCP servers (no secrets) keep working unchanged.

---

## 9. Compatibility summary

- Legacy literal `auth_config` still works (deprecation warning, printed once).
- Fail-closed strictness applies only to the new `secret_ref` / `auth:` paths; existing handbags keep their semantics until opted in.
- No signature-breaking change to `LollmsPersonality`, `Handbag`, `Env`, `MCPBinding`, or `LollmsClient`: every addition is optional (`**kwargs` / defaulted argument).
- `is_secret: true` is the single source of truth for secret metadata.
