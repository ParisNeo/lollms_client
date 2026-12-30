
# Multi-User Architecture

> **Memory isolation:** the three memory areas (user / personality / project) and the per-user
> routing of USER memory are documented in [`MEMORY_AREAS_AND_MULTI_USER.md`](./MEMORY_AREAS_AND_MULTI_USER.md). (`lollms_client`)

> **Status:** design reference · **Owner:** ParisNeo · **Scope:** `lollms_client`
> **Companion docs:** [`SECRETS_AND_SECURED_MCP.md`](./SECRETS_AND_SECURED_MCP.md) — the low-level contract of the secrets
> subsystem and secured MCP authentication (invariants I1–I8, ticket map, verification); [`MCP_HOOKS.md`](./MCP_HOOKS.md) —
> the handbag `mcp/` manifest format; [`PERSONALITIES_AND_HANDBAGS.md`](./PERSONALITIES_AND_HANDBAGS.md) — the handbag layout.

This document answers one question: **how can `lollms_client` be embedded in a multi-user system** —
a web backend serving many authenticated callers, an enterprise API, a multi-agent orchestration platform —
**without ever leaking a credential** and **without the library owning your user model**.

The short version:

> `lollms_client` is a **library**, not a user database.
> It exposes *neutral primitives* — a handbag (portable agent class), a security profile (named
> credential set), a verified **tenant context**, and a per-instance personality — and guarantees that
> the relation
> **verified user ↔ personality instance ↔ resolved MCP tool**
> is hermetic for the duration of a request.
> Who the user is, and whether a token is valid, remains the host application's job.

---

## 1. Agent class = Handbag (portable, secret-free)

A **handbag** (`Handbag`) is the *static class* of an agent: a self-contained directory that can be
pushed to a public Git repository with zero risk of leaking credentials.

```
my_agent/
    SOUL.md            # identity: system prompt, tone, ethical constraints, permanent directives
    skills/            # procedural know-how + specialised documentation
    tools/             # native executable tools — LoLLMs Communication Protocol (LCP)
    mcp/               # MCP server manifests (declarations + tool schemas, NO credentials)
    rag/               # optional knowledge documents / datastores
    workspace/         # optional per-handbag workspace root
    coworkers/         # optional nested sub-agents
```

> **Casing note:** the MCP folder is **lower-case `mcp/`** (see `Handbag.mcp_dir = self.path / "mcp"` in
> `lollms_personality/handbag.py`), not `MCPs/`. The rest of this document uses the real name.

### 1.1 The isolation boundary

A handbag's MCP manifest declares **only what the agent needs**, never what makes it work. An entry in
`mcp/filesystem.yaml` looks like:

```yaml
title: Filesystem
description: Filesystem tools
transport: http
url: https://mcp.internal/filesystem
auth:
  type: bearer
  secret_ref: "mcp:filesystem:token"   # a POINTER — the value lives in the host's secret subsystem
security:
  allow_file_write: true
  allow_shell: false
  allowed_paths: ["/workspace"]
  denied_tools: ["delete_everything"]
  approval_required: false
timeout_seconds: 30
```

`auth.secret_ref` is a **pointer**, not a secret. The manifest parser (`parse_mcp_manifest` in
`lollms_personality/mcp_hooks.py`) refuses the file if a literal credential-looking value appears in
`auth.token` / `auth.key` / `auth.api_key` or in `Authorization` / `X-API-Key` / `Cookie` /
`Proxy-Authorization` headers. A `${secret:<key>}` placeholder in a header is fine (it is still a pointer)
and is collected into `MCPServerSpec.secret_refs` for introspection.

```python
# Real contract (mcp_hooks.py):
#   MCPServerSpec.auth:         Dict[str, Any]   # {type, secret_ref, profile, header_name}
#   MCPServerSpec.secret_refs:  List[str]        # refs from auth.secret_ref + ${secret:…} placeholders
#   parse_mcp_manifest()        -> MCPServerSpec  (raises MCPConfigError on inline credentials)
#   load_mcp_manifests(dir)     -> (List[MCPServerSpec], List[str] warnings)  # fail-soft
```

The handbag carries **no API key, no token, no sensitive env var**. Only when a host **instantiates**
the agent does a credential enter the picture — and even then, only as a *name* (see §4–§5).

---

## 2. Binding standard: everything is declared in `description.yaml`

The same declarative family shape that `llama_cpp_server` pioneered and that every substrate in
`lollms_client` follows (LLM, TTS, TTI, STT, TOOL, RAG, CONNECTION, and now `secrets`).

### 2.1 Two structural guarantees

* **Dynamic introspection** — a binding documents its capabilities and accepted parameters in a
  `description.yaml`. The CLI wizard (`lollms_config_cli_env.py`), `LollmsBaseBinding.get_command_help(scope=...)`
  and `lollms_command_schema.invoke_profile_aware` read it to drive UI/CLI without hard-coding.
* **Polymorphic constructors** — every binding's `__init__` **must** accept `**kwargs` so configuration can be
  injected dynamically without a signature change. Adding a parameter in `description.yaml` never breaks
  existing callers.

### 2.2 The three-tier parameter model

| Tier | YAML key | Example — `llama_cpp_server` | Example — `secret_bindings` | Scope |
|------|----------|------------------------------|-----------------------------|-------|
| Global | `input_parameters` | `host`, `port`, `max_active_models`, `idle_timeout`, `models_path`, `binaries_path` | `vault_path`, `idle_timeout_seconds`, `argon2_*` (vault); `service_name` (keyring); `env_file` | Host / daemon infrastructure |
| Per-profile | `model_input_parameters` | `model_name`, `ctx_size`, `n_gpu_layers`, `flash_attn`, `cache_type_k/v`, `multimodal`, `reasoning` | `profiles` (the MCP matrix) | A named logical context or session |
| Commands | `commands` | `pull_model`, `bind_multimodal_model`, `unload_model`, `binary_info` | `unlock_vault`, `lock_vault`, `rotate_key`, `test_profile`, `list_profiles` | Operations, maintenance, MCO |

`description.yaml` is consumed through `lollms_command_schema.normalize_parameter` — parameters that hold
secrets already declare `is_secret: true`, which `lollms_config_cli_env._is_secret_config_key` is the
canonical detector for. That detector is also what the redaction helpers
(`secret_bindings/_redaction.py`) delegate to — one source of truth, never a parallel rule.

### 2.3 How a binding is mounted (the two-tier profile system)

`LollmsClient` manages every modality through the **same two-tier profile machinery**
(`llm`, `tti`, `tts`, `stt`, `ttv`, `ttm`, `tools`, `connection`, `rag`, **`secrets`**):

```
*_binding_profiles   — the connection layer  (Server/backend engine + its config)
*_model_profiles     — the execution layer   (which profile is default; references the binding profile)
```

`secrets` is the 10th modality and follows the shell exactly — its registries are named
`secrets_binding_profiles_registry` / `secrets_model_profiles_registry` (the modality-string-derived
lookup convention), and it exposes `switch_secrets`, `mount_secrets`, `ensure_secrets`,
`update_secret_binding`, `list_models`, and a `save_config` entry.

```python
client = LollmsClient(
    secret_binding_profiles={
        "secrets-master": {
            "binding_name": "vault_file",              # or env_file / os_keyring
            "binding_config": {
                "profiles": {
                    "prod-mcp": {
                        "mcp_matrix": {"filesystem": "mcp:filesystem:token"},
                    },
                },
            },
        },
    },
    secret_model_profiles={
        "prod-mcp-secrets": {"binding_profile_name": "secrets-master", "is_default": True},
    },
)
```

---

## 3. `LoLLMs_SecretBindings`: design, OS keyrings, and the MCP mapping invariant

`src/lollms_client/secret_bindings/` is a **binding family** in the strict sense: a family package, one
subfolder per backend exporting a `BindingName` symbol, an abstract base, and a manager that discovers and
instantiates backends by name.

### 3.1 Instance state & lifecycle

A `LollmsSecretBinding` keeps the internal state of the security subsystem:

| State | Meaning |
|-------|---------|
| `binding_name` | active backend identifier (`env_file` / `vault_file` / `os_keyring`) |
| `_vault_path` (vault) / `_service_name` (keyring) | the physical or OS-native storage location |
| `_profiles: Dict[str, SecretProfile]` | in-memory registry of profiles managed + their MCP matrices |
| `is_locked` | cryptographic lock status (locked / unlocked) — `locked-by-default` for `vault_file` |

Contract (concrete on the base so every backend behaves identically):

```python
class LollmsSecretBinding(LollmsBaseBinding):
    def unlock(self, **kwargs) -> bool: ...      # vault: passphrase prompt or kwarg
    def lock(self) -> bool: ...
    @property
    def is_locked(self) -> bool: ...

    # primitives (implemented per backend)
    def get_secret(self, ref: SecretRef, *, tenant: str | None = None) -> str | None: ...
    def set_secret(self, ref: SecretRef, value: str, *, tenant: str | None = None) -> None: ...
    def delete_secret(self, ref: SecretRef, *, tenant: str | None = None) -> bool: ...

    # profiles
    def get_profile(self, profile_name: str) -> SecretProfile: ...
    def list_profiles(self) -> list[str]: ...
    def list_models(self) -> list[str]: return self.list_profiles()   # satisfies LollmsBaseBinding

    # the only transport-facing entry point
    def resolve_for_mcp(self, profile_name, server_id, *, tenant=None) -> TransportInjection: ...
```

`SecretRef` (a pointer), `SecretProfile` (the profile + `mcp_matrix`), and `TransportInjection` (the only
object that ever carries a resolved value; its `__repr__` is redacted by construction) are the shared
data model.

### 3.2 Native OS keyring integration (no proprietary cloud dependency)

| Host | Backend | Behaviour |
|------|---------|-----------|
| **Windows** | `os_keyring` via `keyring` (+ `win32cred`) | Windows Credential Manager (the binding's `service_name` is the target) |
| **Linux** | `os_keyring` via `keyring` D-Bus Secret Service | GNOME Keyring / KWallet; if no Secret Service is reachable, the binding **auto-falls back** to the `vault_file` backend |
| **macOS** | `os_keyring` via `keyring` | System Keychain |
| **Any / CI** | `env_file` | read-through over process env / `.env`; `LOLLMS_SECRET_<UPPER_KEY>` mapping; writes are a no-op |
| **Container / air-gapped** | `vault_file` | single AES-256-GCM blob at `<lollms_data_folder>/secrets/vault.bin`; key derived via **Argon2id** + user passphrase; locked by default; optional `idle_timeout_seconds` auto-lock |

The `keyring` package is imported lazily: importing `lollms_client` never fails on a machine without it.
A missing OS keyring degrades to `vault_file` — never to plaintext.

### 3.3 The global MCP-mapping invariant

Each `SecretProfile` carries `mcp_matrix: Dict[str, str]` — a table linking **the declarative MCP
server identifiers a set of agents needs** to **the effective secret keys**:

```python
@dataclass(frozen=True)
class SecretProfile:
    name: str
    backend_hint: str | None = None
    mcp_matrix: Dict[str, str] = field(default_factory=dict)   # {server_id: SecretRef.key}
    extra: Dict[str, Any] = field(default_factory=dict)         # e.g. {"header": "X-API-Key"}
```

**This matrix is a library-wide invariant:** it is owned transversally by the secrets subsystem and must
**never** be duplicated in a handbag's `description.yaml`. A handbag declares *which* server it needs
(`auth.secret_ref` / `auth.profile`); the matrix is the host's authority over *which credential* backs it
for a given profile.

---

## 4. Orchestration: `LollmsClient` → `LollmsPersonality` instance → the harness

### 4.1 `LollmsClient` — the orchestrator

The central entry point. It initialises the environment, loads the extension families
(`*_binding_manager`), maintains **one active profile per service** (`llm`, …, `secrets`) through the
two-tier profile registry, and manages the lifecycle of personality instances. It is also where the
verified tenant context is stored (`set_tenant_context`, §5).

### 4.2 Class vs. instance — the same handbag, disjoint rights

The handbag defines the *static class* of the agent. `LollmsPersonality.__init__` /
`LollmsPersonality.from_handbag` accept an **optional security-profile reference**:

```python
LollmsPersonality(
    ...,
    security_profile="prod-mcp",   # the profile NAME — never a credential
    secret_binding=None,           # optional explicit binding; falls back to client.secrets
)
```

```python
personality = LollmsPersonality.from_handbag(
    "my_agent/",
    lollms_client=client,
    security_profile="prod-mcp",
)
```

This is what enables **many simultaneous copies of the same agent, each with its own right
perimeter**. From the same handbag, two callers can instantiate two personalities with two profiles
(`prod-mcp` vs `dev-github`), and the underlying MCP transports will be genuinely disjoint — sessions are
keyed `(alias, auth_scope)` where

```python
# MCPBinding._resolve_auth_scope(profile, tenant)
label   = profile or "default"
scope   = f"{label}:{sha256(f'{profile}|{tenant}')[:12]}"
```

so two identities never collide on a cached transport even if they talk to the same HTTP server.

`from_handbag` also **mounts the handbag's enabled MCP servers** (`_mount_handbag_mcp_servers`): it builds
an `MCPBinding` from the `MCPServerSpec` list, collects `spec.security.denied_tools` into
`_mcp_denied_tool_names` (prefixed `server::tool`), and composes it with any existing LCP binding via
`LollmsCompositeToolBinding`. When no LCP toolset is present, the MCP binding is attached directly.

### 4.3 Dynamic context permutation

`LollmsPersonality` exposes the runtime swap interface:

```python
personality.set_security_profile("dev-github")   # takes effect on the next tool call
personality.rotate_credentials()                 # force fresh resolution (post-rotation)
```

Neither resets the conversation, memory, skills, workspace or tool binding. Each call bumps
`_auth_epoch`, drops every cached MCP session for this instance's profile prefix
(`_invalidate_mcp_scopes()` → `binding.drop_auth_scope(prefix)`) and re-pushes the ambient discovery
identity (`_push_identity_to_binding()` → `binding.set_ambient_identity(...)`). The
`_auth_epoch` is part of `ToolContext`, so the harness can trace which credential generation a call was
made under.

### 4.4 Interception & safe injection by the harness

When `chat()` runs and the model emits a tool-call intention toward an MCP target:

```
personality._execute_tool(tool_name, tool_params, active_tools)
   ├─ 1. deny-list check (handbag security.denied_tools)          → 403 before transport
   ├─ 2. build ToolContext(security_profile=…, secret_binding=…, auth_epoch=…, tenant_context=…)
   ├─ 3. execute_tool_call(...)  →  build_env(security_profile=…)  →  env.security_profile / env.secrets
   ├─ 4. MCPBinding.execute_tool(tool, params, env=env)
   │        └─ _resolve_transport_auth(alias, env):
   │             profile = auth_config.profile or env.security_profile
   │             tenant  = env.get_security_context().get("tenant_id")   # opaque
   │             injection = env.secrets.resolve_for_mcp(profile, alias, tenant=tenant)
   │        └─ _ensure_server_initialized_sync(alias, scope, injection)
   │             └─ _prepare_http_headers(alias, injection=injection)
   │                   headers["Authorization"] = "Bearer <value>"  ← the ONLY place the value lands
   │             └─ httpx2.AsyncClient(headers=…)  /  StdioServerParameters(env=…)
   └─ 5. session.call_tool(...) → text result (no credential in it)
```

The harness:

* intercepts **upstream of any network transmission**;
* resolves the MCP identifier against the active **security profile** of the *current*
  `LollmsPersonality` instance;
* injects the key **exclusively into the transport layer** — HTTP `Authorization` header, WebSocket/SSE
  handshake headers, or stdio env;
* **never** lets the secret transit through the inference space — neither in prompts nor in the textual
  contexts returned to the model.

Failure handling is loud and specific, never a silent fallback to a literal:

| Condition | Outcome |
|-----------|---------|
| No secret backend configured for a reference-based server | `LookupError` → tool result `{status_code: 503}` |
| Profile missing / server not mapped / value absent | `LookupError` → `{status_code: 503}` |
| Tenant-scoped ref with no verified tenant context | `PermissionError` → `{status_code: 403}` |
| Literal credential found in the config (not opted in) | refused at `add_server` time |
| Handbag `denied_tools` match | refused by the harness → `{status_code: 403}` |

Discovery (`discover_tools`) goes through the same resolution lane, using an **ambient identity**
(`set_ambient_identity(security_profile=…, secret_binding=…)`) that the personality pushes on attach and
on profile swap; `execute_tool` always prefers per-call `env` values over the ambient ones.

---

## 5. Multi-user primitives & the security contract

`lollms_client` adopts a model that is **strictly agnostic to application-level user schemes**.

### 5.1 Structural agnosticism

The library **does not store or manage end-user account models**. It provides neutral primitives that
scale from a bare embedded binary (single-user terminal, a drone) to an enterprise multi-tenant server.

### 5.2 The host's impermeability contract

Identity validation is **mandatorily** the responsibility of the parent application (LoLLMs GUI, HTTP API
backends). The host application must **never** — under any circumstances — consume an unverified user
identifier passed in the body of a client request. Doing so would enable privilege escalation or
unauthorised concurrent access to secret profiles.

`LollmsClient.set_tenant_context` codifies this at the API level:

```python
client.set_tenant_context(
    tenant_id="user-42",        # verified by YOUR authority, not read from the request body
    verified_by="jwt:sha256",   # opaque provenance tag — never a credential
    ttl_seconds=3600,           # optional; default 1h
    scopes=("chat", "tools"),
)
```

```python
def build_tenant_context(*, tenant_id, verified_by, ttl_seconds=3600, scopes=None) -> TenantContext:
    if not tenant_id or not str(tenant_id).strip():
        raise ValueError("tenant_id must be a non-empty string")
    if not verified_by or not str(verified_by).strip():
        raise ValueError("verified_by provenance tag must be a non-empty string")
    ...
```

A tenant context cannot be built without both an identity **and** a provenance tag. An expired context is
transparently cleared by `get_tenant_context()`; a tenant-scoped secret reference (`tenant:…`) resolved
without one raises `TenantContextError`. Tools may read the opaque view through
`env.get_security_context()` (`{"tenant_id", "verified_by", "expires_at", "scopes"}`) for authorization
decisions — **never** to fetch a credential value (that must go through the resolver inside the transport).

### 5.3 Partitioning by cryptographically verified context

The relationship is hermetic per request:

1. The host authenticates the caller through a strong authority (e.g. signed JWT validation middleware).
2. The host associates the validated isolation context with the `lollms_client` secret resolver via
   `client.set_tenant_context(...)`.
3. The runtime relation **verified user ↔ `LollmsPersonality` instance ↔ resolved MCP tool** is then
   guaranteed hermetic for the duration of the request.

---

## 6. Worked multi-user flow (HTTP backend sketch)

```python
# Your web layer (FastAPI / Flask / Django / …) — not part of lollms_client.

@app.post("/chat")
async def chat(request):
    claims = verify_jwt(request.headers["Authorization"])      # ← YOUR authority
    if not claims:
        raise HTTPException(401)

    client = get_process_client()                              # single client, shared across workers
    client.set_tenant_context(
        tenant_id=claims["sub"],
        verified_by="jwt:sha256",
        ttl_seconds=300,
    )
    try:
        # One personality instance per request — profile chosen by the host's policy.
        profile_name = policy.profile_for(claims)              # e.g. "prod-mcp" vs "dev-github"
        personality = LollmsPersonality.from_handbag(
            "my_agent/",
            lollms_client=client,
            security_profile=profile_name,
        )
        return await personality.chat(request.json()["message"])
    finally:
        client.clear_tenant_context()                           # never leak the tenant across requests
```

What happens under the hood:

* **Sessions are disjoint.** The `MCPBinding` creates one `httpx2.AsyncClient` per
  `(server_alias, auth_scope)` where `auth_scope = "<profile>:<sha256(profile|tenant)[:12]>"`. Two users
  with different `tenant_id`s, or the same user under two profiles, never share a transport.
* **The secret is reached once, at the last metre.** `resolve_for_mcp(profile, alias, tenant=tenant)`
  fetches the value from the backend, and only `_prepare_http_headers(alias, injection=injection)`
  writes it into a header. `TransportInjection.__repr__` is redacted by construction, so a stray log line
  never shows it.
* **The tenant tag is stripped at the resolver boundary.** `tenant` is consumed by
  `get_secret(ref, tenant=tenant)` (per-tenant vault key `t:<tenant>:<ref.key>`); it never crosses into
  the remote server call, and the `RESERVED_NAMES` filter inside `MCPBinding.execute_tool` strips host
  injection (`env`, `tool_context`, …) from the model's outgoing arguments.
* **A tenant-scoped reference fails closed.** If a profile maps a server to `tenant:mcp:…` and the host
  forgot to call `set_tenant_context`, the call returns 403 rather than resolving a token.

### 6.1 Two users, one handbag, disjoint tokens — the sequence

```
User A (profile prod-mcp, tenant alice)        User B (profile prod-mcp, tenant bob)
────────────────────────────────────────       ─────────────────────────────────
set_tenant_context("alice", "jwt:sha256")      set_tenant_context("bob",  "jwt:sha256")
from_handbag(…, security_profile="prod-mcp")   from_handbag(…, security_profile="prod-mcp")
chat("…")                                      chat("…")
  → MCPBinding.execute_tool(server::t1)          → MCPBinding.execute_tool(server::t1)
  → scope = "prod-mcp:9ab1…"                    → scope = "prod-mcp:4ce2…"
  → session A: httpx client(Authorization…)      → session B: httpx client(Authorization…)
  → call_tool → result                           → call_tool → result
  → result contains NO token                     → result contains NO token
```

### 6.2 Same user, live credential rotation

```
personality.rotate_credentials()      # auth_epoch++ ; drop_auth_scope("prod-mcp") ; ambient identity re-pushed
personality.chat("…")                 # next call re-resolves from the vault; no conversation reset
```

---

## 7. Threat model & guarantees

| Threat | Mitigation | Enforcement point |
|--------|-----------|-------------------|
| Secret leaked into prompt / context / log | Reference-only design; `TransportInjection.__repr__` redacted; secret fetched in the transport layer | `lollms_secret_binding.py`, `mcp/__init__.py` |
| Secret committed to a public handbag | `parse_mcp_manifest` rejects literal credentials in `auth.*` and sensitive headers; `${…}` placeholders allowed | `mcp_hooks.py` |
| User A reads User B's token through a shared session | Sessions keyed `(alias, auth_scope)` (`profile + tenant` fingerprint) | `MCPBinding` |
| Privilege escalation via an unverified user id | Host contract (`verified_by` mandatory); tenant-scoped refs refuse without a context | `set_tenant_context`, `TenantContextError` |
| Token leaked across requests | `clear_tenant_context()` in `finally`; expired context auto-cleared | `LollmsClient` |
| Literal credential silently used | `_auth_config_is_safe` refuses; legacy literal → one-time deprecation warning | `MCPBinding` |
| Vault accessed while locked | `vault_file` locked by default; `get_secret` returns `None` when locked (fail-closed) | `vault_file` |
| Weak-at-rest key | Argon2id (memory-hard) + AES-256-GCM + per-file salt + chmod 0600 | `vault_file` |
| Handbag ships a dangerous tool | `spec.security.denied_tools` collected and enforced before dispatch (403) | `LollmsPersonality._execute_tool` |
| An untrusted tool injection via `env` | `RESERVED_NAMES` stripped from outgoing MCP args | `MCPBinding.execute_tool` |

---

## 8. Non-goals (and why)

* **The library does not verify JWTs.** Token validation, revocation lists, session cookies and
  rate-limiting live in the host. `lollms_client` only consumes an already-verified `(tenant_id,
  verified_by)` pair.
* **The library does not persist users.** There is no user table, no roles table, no ACL store. Policy is
  the host's choice — the library exposes the primitives (`security_profile`, `denied_tools`,
  `TenantContext`) and enforces the mechanical invariants.
* **The library does not centralise keys in a SaaS.** OS keyrings and the local Argon2id vault make the
  secrets subsystem usable on an air-gapped drone, a laptop or a datacenter equally.

---

## 9. Checklist for a host integrating multi-user

1. ✅ Validate the caller's identity through your own authority (JWT middleware, mTLS, session store).
2. ✅ Call `client.set_tenant_context(tenant_id=…, verified_by=…)` **after** validation; never from a raw
   request body.
3. ✅ In a `finally` block, call `client.clear_tenant_context()` so the tenant never bleeds into the
   next request served by the same worker.
4. ✅ Choose the security profile by host policy — one `LollmsPersonality.from_handbag(...,
   security_profile=…)` per request (or long-lived per session).
5. ✅ Configure the secret backend once per process via the two-tier `secret_binding_profiles` /
   `secret_model_profiles` API; keep the profile's `mcp_matrix` in your host policy, **not** in the
   handbag.
6. ✅ Fill the vault (or OS keyring) with the credentials for each profile; call `unlock()` once after
   server start if you use `vault_file`.
7. ✅ Audit `Handbag.mcp_manifest_summary()` (values redacted) at load time — the manifest declares
   references only; a literal triggers `MCPConfigError` before it becomes a runtime problem.
8. ✅ Call `personality.rotate_credentials()` when a secret is rotated; `set_security_profile()` when the
   host's policy changes the profile for an instance.
