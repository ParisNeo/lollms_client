
# LoLLMs Mesh Architecture — `lollms_client` as the Symmetric Core

> **Status:** design reference · **Owner:** ParisNeo · **Scope:** `lollms_client` (SDK), `lollms` (server), drone apps
> **Companion docs:**
> [`MULTI_USER_ARCHITECTURE.md`](./MULTI_USER_ARCHITECTURE.md) — how a host embeds the multi-user secret contract ·
> [`SECRETS_AND_SECURED_MCP.md`](./SECRETS_AND_SECURED_MCP.md) — low-level secrets subsystem & MCP auth ·
> [`PERSONALITIES_AND_HANDBAGS.md`](./PERSONALITIES_AND_HANDBAGS.md) — the handbag layout ·
> [`MCP_HOOKS.md`](./MCP_HOOKS.md) — handbag `MCPs/` manifest format ·
> [`UNIVERSAL_MODEL_PROFILES.md`](./UNIVERSAL_MODEL_PROFILES.md) — two-tier binding/model profiles ·
> [`TOOLCALLING_FORMAT.md`](./TOOLCALLING_FORMAT.md) — the XML tool-call wire format ·
> [`UNIVERSAL_MODEL_PROFILES.md`](./UNIVERSAL_MODEL_PROFILES.md) — profile registries.
>
> **Implementation map:** `src/lollms_client/` — `lollms_core.py` (orchestrator + modality registries),
> `lollms_personality/` (`lollms_personality.py`, `handbag.py`, `mcp_hooks.py`),
> `secret_bindings/` (`lollms_secret_binding.py`, `_tenant.py`, `_redaction.py`, `env_file/`, `os_keyring/`, `vault_file/`),
> `tools_bindings/mcp/` (transport auth, sessions), `llm_bindings/lollms/` (federation client),
> `lollms_discussion/` (discussion + workshop + artefacts), `lollms_config_cli_env.py` & `lollms_config_api.py` (profiles + wizard),
> `apps/` (`lollms_code`, `lollms_shell`, `lollms_bot`, `lollms_config`).

This document is the **single picture** of the architecture that the individual component docs describe in
detail: what `lollms_client` is, how the same library runs on both a central LoLLMs server and on thin
"drone" clients, how those nodes federate into a mesh, and where every security boundary sits. It is the
document to read first; the companion docs are the authoritative low-level contracts.

---

## 0. One-paragraph summary

> `lollms_client` is **not** a client library and **not** a server framework — it is the **symmetric core**
> of a LoLLMs mesh. The *same* SDK powers the central server (`lollms`) that owns users, model routing
> and studios, **and** the drone applications (`lollms-code`, `lollms-shell`, `lollms-bot`, the
> `lollms-vs-coder` VS Code extension) that run on a workstation. A node's *role* is a matter of
> configuration — which bindings it enables and which side of the wire it opens — never of different code.
> Security properties are therefore enforced **identically on every hop**: a handbag that declares tools
> and never carries credentials, a secret subsystem that resolves a credential only at the transport
> layer, a verified tenant context that partitions per-user state, and a declarative
> `description.yaml` contract that keeps bindings uniform and introspectable.

---

## 1. Topology: servers, drones, and the mesh

### 1.1 Roles are configuration, not code paths

A node runs `LollmsClient` configured with the modalities and bindings appropriate to its role. Because
every modality, every binding, and every profile follows the *same* two-tier contract (see §4), moving
from "drone" to "server" is a configuration change — adding inbound connection bindings, a user layer,
and studios — not a different runtime.

```
                    ┌────────────────────────────────────────────────┐
                    │            LoLLMs SERVER node ("lollms")        │
                    │  users · roles · rate limits · model routing   │
                    │  studios: chat / image / video / voice / books │
                    │  ┌───────────────────────────────────────────┐ │
                    │  │        LollmsClient (the SDK)             │ │
                    │  │  llm · tti · tts · stt · ttm · ttv ·      │ │
                    │  │  connection · tools · rag · secrets       │ │
                    │  └───────────────────────────────────────────┘ │
                    └───────▲───────────▲───────────▲────────────────┘
        connection bindings │           │           │  llm binding "lollms"
        (fastapi_api,       │           │           │  (Bearer service_key)
         lollms web bridge, │           │           │
         generic_webhook)   │           │           │
                            │           │           │
              ┌─────────────┴──┐  ┌─────┴──────┐  ┌─┴───────────────┐
              │  DRONE node    │  │ DRONE node │  │  PEER SERVER    │
              │  lollms-code   │  │ lollms-    │  │  (another       │
              │  lollms-shell  │  │ bot mesh   │  │   LoLLMs node,  │
              │  lollms-vs-    │  │            │  │   just another  │
              │  coder         │  │            │  │   "user" of A)  │
              └────────────────┘  └────────────┘  └─────────────────┘
```

### 1.2 What a DRONE is

A drone is a **single-identity thin client**. It runs `LollmsClient` with the `llm` modality pointed at
the central server via the `lollms` binding (an OpenAI-compatible endpoint that sends
`Authorization: Bearer <service_key>` on every request), plus whichever local modalities it needs
(local tools, local MCP servers, local secret store). It has:
- **no user database**, **no tenant partition** — it represents exactly *one* principal;
- **its own** local `secret_profiles` for the credentials it needs to talk *out* (its own MCP servers,
  its own `service_key` toward the server);
- a **handbag** bundle (soul.md / skills / tools / MCPs) that is *secret-free* by construction.

The shipped drone apps live under `src/lollms_client/apps/`:
`lollms_code` (desktop + agent bridge), `lollms_shell` (agentic REPL / voice loop),
`lollms_bot` (mesh bot daemon), `lollms_forge` (connector builder — turns any app/API
into a portable LCP toolset), `lollms_config` (configuration UI). None of them call
`set_tenant_context` — **by design**, because a drone has no tenants.

For install and configuration of every drone (console scripts, shared config chain,
and the unified `.lollms/<drone>/` workspace), see [`DRONES.md`](./DRONES.md).

### 1.2.1 Per-drone workspace — one `.lollms/` root, one gitignore line

Every drone stores its project-local state under **one** hidden root, so the user's
tree shows a single dot-folder and a single `.gitignore` entry keeps every drone's
files out of version control:

```
<workspace>/
  .lollms/
    lollms_code/     conversation_history.json, CURRENT.md, scratchpad.md, skills/, tools/,
                     memory/memory.db, USER.md, sub_workspace/, ...
    lollms_shell/
    lollms_bot/
    lollms_forge/
```

`src/lollms_client/drone_workspace.py` is the single source of truth —
`drone_root(ws)` / `drone_home(ws, drone)` / `sub_workspace_dir(ws, drone)` — and the
`LollmsPersonality.drone_name` attribute selects the drone folder for the personality
(`lollms_code` by default; `lollms_shell` / `lollms_bot` set it on their instances).
Legacy folders (`.lollms_code`, `.lollms-bot`, …) are migrated in place by
`migrate_legacy_drone_dirs(ws)` on the first workspace resolution — nothing is lost.

**Sub-workspace — progressive disclosure.** Any drone can import reference material
(documentation, code snippets, project skills) into
`<workspace>/.lollms/<drone>/sub_workspace/`. Files there are **not visible to the
model by default**: `SubWorkspaceManager` keeps a `sub_workspace_state.json` of
loaded files and only the loaded ones (`[C]`) are rendered into context, on demand via
the `<unlock_file>` / `<lock_file>` directives. The index (`[U]` / `[C]`) is
injected as a compact block so the model knows what exists without paying for it.

### 1.3 What a SERVER node is

The **same** `LollmsClient` SDK, configured as a node that:
1. **owns the user model** — identities, roles, quotas, rate limits, per-user policy;
2. **owns model routing** — local LLM/audio/vision bindings *and* federation toward peer servers;
3. **owns the studios** — chat / image / video / voice / books studios built on `lollms_discussion`
   (per-project discussions, branching, delegation) + `lollms_artefact` (companion artefacts and the
   specialised renderers for each studio);
4. **wraps the inbound side** — connection bindings (`fastapi_api`, `lollms`, `generic_webhook`) expose
   endpoints; **the server host adds authentication and rate limiting around them** (the SDK
   deliberately ships neither; see §6).

### 1.4 The mesh: a peer server is a user

Federation needs no new mechanism. A server registers **another server as a user** — with the same
rate limits, quotas and policy as a human user. Because a peer is just another consumer of the
`lollms` llm binding, "user A on server X taps a model on server Y" is the ordinary
`llm_bindings/lollms` path, authenticated with the peer's `service_key`:

```text
server X  ──►  llm_bindings/lollms  ──Authorization: Bearer <service_key>──►  server Y
                                                       │
                                                       ▼
                              server Y: authenticate service_key
                                        ─► resolve the owning user  (the peer)
                                        ─► build + attach tenant context
                                        ─► route to the requested model
```

Servers may therefore share models and route work between each other, while every hop enforces the
same tenant contract and the same secret isolation.

---

## 2. The agent class: a Handbag

An agent (personality) is distributed as a **handbag** — a self-sufficient, portable directory that can
be published to a git repository with zero risk of credential leakage. Its layout:

```
my_handbag/
  soul.md            identity: system prompt, tone, ethical constraints, permanent directives
  skills/            procedural know-how + specialised documentary corpora
  tools/             native executable tools conforming to the LoLLMs Communication Protocol (LCP)
  MCPs/              declarative manifests: endpoint + tool schema + *references* to credentials
  handbag.yaml       manifest (name, description, declared MCP servers, asset inventory)
```

**Strict impermeability (étanchéité).** The handbag contains **no API key, no token, no secret
environment variable**. It declares only its class signature and the *abstract* dependencies
(which MCP servers it needs). `mcp_hooks.parse_mcp_manifest` enforces this at load time:
`_reject_inline_credentials_in_headers`, `_looks_like_credential`, `_collect_secret_refs`.

```yaml
# MCPs/gmail.yaml — a handbag manifest (no credential anywhere)
title: Gmail
description: Read the last N received messages.
transport: http
url: https://gmailmcp.googleapis.com/mcp/v1self
auth:
  type: oauth2
  secret_ref_prefix: "mcp:gmail:"       # resolved by the secret subsystem at runtime
```

The actual credential is resolved by the **secret subsystem** (§3) and injected into the
**transport layer** — never into the prompt, the history, or any text the model ever sees.

---

## 3. Secrets: `LoLLMs_SecretBindings`, OS keyrings, and the MCP matrix

### 3.1 Three interchangeable storage backends

| Backend | What it is | How it stores |
|---|---|---|
| `env_file` | plain `.env`-style provider | file on disk, env overrides |
| `os_keyring` | the host OS keychain | Windows Credential Manager / Linux D-Bus Secret Service (GNOME Keyring, KWallet) / macOS Keychain; automatic fallback to the vault |
| `vault_file` | Argon2id + AES-256-GCM vault | encrypted file; idle auto-lock; explicit `unlock(passphrase=…)` |

All three implement the same base contract (`secret_bindings/lollms_secret_binding.py`):

```
SecretRef  (parse "scope:category:account:key")     SecretProfile  (named credential set)
  LollmsSecretBinding  ── get_secret / set_secret / delete_secret / is_locked
                       ── register_profile / get_profile / list_profiles / list_models
                       ── resolve_for_mcp(profile, server_id, *, tenant=?)  →  TransportInjection
```

`TransportInjection` is the only object that crosses from the secret subsystem to the MCP binding. It
carries `headers` and `env` — the transport framing — and its `__repr__` is `redacted` (see
`_redaction.py`). Nothing else ever sees the plaintext credential.

### 3.2 The MCP mapping matrix is an invariant

Each `SecretProfile` carries a **`mcp_matrix`**: a direct correspondence from declared MCP server ids
(the identifiers used in a handbag's `MCPs/`) to the effective credential keys. This is a contract
invariant:

- **Managed transversally by the secret subsystem**, per profile per node.
- **Never duplicated** inside a handbag's `description.yaml` or `MCPs/*.yaml`.
- **Reference-only** — the manifest names `auth.secret_ref_prefix` (or an explicit ref); a literal
  credential in the manifest is refused at load (`_reject_inline_credentials_in_headers`).

In a mesh this means **each node holds its own matrix** — a peer server does not inherit secrets from
another node; it authenticates outward with its own profile. Secrets stay where they are used.

### 3.3 Lifecycle at a glance

```
unlock(passphrase=…)  ─► is_locked=True  ── (idle) ──► auto-lock / explicit lock_vault
      │
      ├─ set_secret(ref, value, tenant=?)        (write)
      ├─ get_secret(ref, tenant=?)               (read, fail-closed when locked)
      ├─ resolve_for_mcp(profile, server, tenant=?) → TransportInjection
      └─ rotate_key / test_profile / lock_vault   (maintenance commands)
```

Fail-closed: reading a locked store returns `None`; writing a locked store raises `PermissionError`;
a tenant-scoped read with no verified tenant raises `TenantContextError` (see §5).

---

## 4. Binding contract: `description.yaml`, three tiers, dynamic constructors

Every binding (LLM, TTS, TTI, TTM, TTV, STT, connection, RAG, tools, secrets) is **declarative**:
its capabilities and parameters are described in a `description.yaml` next to its Python package, and
the Python constructor accepts `**kwargs`, which guarantees dynamic injection of configuration while
keeping the abstract interfaces stable as the schema evolves.

### 4.1 The three tiers

| Tier | `description.yaml` key | Scope | Example (llm `llama_cpp_server`) | Example (secrets `vault_file`) |
|---|---|---|---|---|
| Global | `global_input_parameters` | the node / engine, host-wide | `host`, `port`, `max_active_models`, `models_path` | `vault_path`, idle timeout for auto-lock |
| Per-profile | `model_input_parameters` (a.k.a. `profile_input_parameters`) | one instance or logical context, passed through `binding_config` and resolved in kwargs | `model_name`, `ctx_size`, `n_gpu_layers`, `flash_attn`, `multimodal` | a named secret profile (`prod-mcp`, `dev-github`, `local-keyring`) |
| Commands | `commands` (+ `profile_commands`) | lifecycle & operational routines exposed by the binding | `pull_model`, `bind_multimodal_model`, `unload_model`, `binary_info` | `rotate_key`, `test_profile`, `lock_vault`, `unlock_vault` |

The `commands` tier supports **interactive** execution (`interactive: true`), **templates**, input
and output parameter declaration, and **callbacks**. The schema is the single source of truth in
`lollms_command_schema.py`: `normalize_parameter` / `normalize_command` / `iter_declared_commands`,
`SUPPORTED_PARAM_TYPES` (scalars + rich: file/audio/image/voice/select…), `SUPPORTED_OUTPUT_TYPES`,
`invoke_profile_aware`, `resolve_options` / `resolve_default`, `extract_rich_outputs`,
`is_command_success`.

### 4.2 Legacy compatibility

Older `description.yaml` files may declare `input_parameters` (flat) instead of the tiered form.
The 3-tier loaders support the legacy form through a merge path; the migration path is documented
in the "known gaps" list (§8) so a binding can be upgraded without touching its Python code.

### 4.3 `Env` and ambient identity

When an MCP transport is opened, the `tools` binding receives an *ambient identity* — a
`(security_profile, secret_binding)` pair — via the `Env` extension (`lollms_tools_binding.py`).
The binding resolves `auth_config.profile` (or `secret_ref`) from that identity at the moment of
the connection, so the same `LollmsClient` can talk to the same MCP server under different
identities without rebuilding anything.

---

## 5. Orchestration, harness interception, and the tenant contract

### 5.1 `LollmsClient` orchestrates

`LollmsClient` is the entry point. It holds one **declarative registry per modality**
(`{mod}_binding_profiles_registry`, `{mod}_model_profiles_registry`), one **active alias** per
modality (`_active_{mod}_alias`), and one **instance cache** (`{llms, ttis, tts_bindings, stts, ttvs,
ttms, connections, rags, secretss, toolss}`). A binding is instantiated lazily at first use, so a
client can be built with a dozen profiles and pay for none of them until a call touches them.

The active binding for each modality is also surfaced as a convenience attribute — `client.llm`,
`client.tti`, `client.tts`, `client.stt`, `client.ttv`, `client.ttm`, `client.connection`,
`client.rag`, `client.secrets`, `client.tools` — matching the modality name wherever possible.

### 5.2 Class vs instance: the personality

The handbag defines the agent's **class**. `LollmsPersonality.__init__(security_profile=…)` takes an
optional *reference to the security profile* this instance will use, so:

- the same handbag can be instantiated **simultaneously several times** in one session, each copy
  holding a **disjoint right perimeter** (`security_profile="prod-mcp"` vs `"dev-github"`);
- the profile (and the set of keys it resolves) can be **swapped on the fly**
  (`set_security_profile(profile)`, `rotate_credentials()`) without resetting the instance **and
  without interrupting the conversation history** (an `auth_epoch` is bumped, the MCP binding pushes
  the new ambient identity on the next call).

### 5.3 The harness: secret-free inference

The complete flow for a tool call:

1. The model emits an intent to call a tool, naming a target MCP server.
2. **The harness intercepts the call before any network transmission.**
3. It looks up the target server's id in the security profile **of the current personality
   instance** and retrieves the credential it needs (`resolve_for_mcp`).
4. The credential is injected **exclusively into the transport layer** (HTTP `Authorization` header,
   WebSocket or Server-Sent Events framing).
5. **The secret never transits through the inference space** — never in the prompt, never in the
   history, never in text returned to the model.

The seam lives at `lollms_personality.py:3763` (`set_ambient_identity(security_profile=…,
secret_binding=…)`); the MCP binding (`tools_bindings/mcp/__init__.py`) performs the resolution and
applies `TransportInjection` to the request it is already opening.

### 5.4 The user model: neutral primitives, hermetic partition

`lollms_client` is **agnostic to the host's user model**. It stores no end-user table. It exposes
*neutral primitives* that a host can adapt to anything from a drone (one principal) to an enterprise
multi-tenant server:

```python
from lollms_client.secret_bindings import build_tenant_context

ctx = build_tenant_context(tenant_id="usr_01", verified_by="jwt-middleware")
client.set_tenant_context(ctx)
# … for the duration of the request …
client.clear_tenant_context()
```

Within that request the relation *verified user ↔ personality instance ↔ resolved MCP tool* is
hermetic:
- tenant-scoped refs cannot be resolved without a verified context (`TenantContextError`);
- a context for one tenant cannot resolve another tenant's ref (cross-tenant isolation — a
  `KeyError` in the vault);
- the host—and **only** the host—is responsible for validating the identity: a plain `user_id` in a
  request body is never accepted as verified.

### 5.5 The mesh consequence

On a server node, `set_tenant_context` is called by the per-request middleware. When the caller is
*another server*, that server's `service_key` is authenticated exactly like a human token — its
owner is the peer, its tenant context is built the same way, and its quota is enforced by the server's
normal user layer. **No special federation path exists**, which is precisely the point.

---

## 6. What the SDK deliberately does *not* do

| Concern | Who owns it | Why it lives outside the SDK |
|---|---|---|
| User database, roles, quotas | the **server host** (`lollms`) | the SDK is a library, not an identity store |
| Inbound auth on HTTP/API endpoints | the **server host** (middleware around `fastapi_api` / `lollms` / `generic_webhook`) | connection bindings expose endpoints; they carry no built-in authorization surface |
| Rate limiting / throttling | the **server host** | `lollms_client` has no rate limiter, by design (a peer server is just a rate-limited user) |
| Secret authority for end users | the **server host** (per-tenant `LollmsClient`/`Personality`) | each node keeps its own local secret store; the SDK never proxies secrets across the wire |
| Long-running orchestration / scheduling | the **application** | the SDK is a *synchronous primitive* library; apps compose it |

These boundaries are the reason the mesh can be federated without a shared secret-authority service:
each node only ever trusts its own secret store and its own user layer, and peers talk through the
same authenticated channel as humans.

---

## 7. MCP ↔ secret profile mapping — reference catalogue

MCP servers are declared abstractly inside a handbag (`MCPs/<service>.yaml` — endpoint + tool schema
+ credential *reference*); the effective credential is resolved at runtime by
`LoLLMs_SecretBindings` per profile. The 2026 reference catalogue, by transport and auth mode:

| Category & transport | Reference MCP servers (2026) | Handbag declaration (`MCPs/…yaml`) | Resolution & injection (`LoLLMs_SecretBindings`) |
|---|---|---|---|
| Remote MCP, OAuth 2.0 | GitHub official, Slack (https://mcp.slack.com/mcp), Sentry (https://mcp.sentry.dev/mcp), Figma (https://mcp.figma.com/mcp), Asana (https://mcp.asana.com/v2/mcp), Linear (https://mcp.linear.app/mcp) | endpoint + tool schema | `Authorization: Bearer <token>` resolved from the **OS keyring** (drone mode) or the **tenant-scoped encrypted vault** (server mode) |
| Remote MCP, API key | Firecrawl (https://mcp.firecrawl.dev/v2/mcp), Tavily (https://mcp.tavily.com/mcp/), Exa (https://mcp.exa.ai/mcp), Brave Search | search/scraper tool schema | API key injected as an HTTP header or a dedicated subprocess env var |
| MCP databases & cloud | Google MCP Toolbox for Databases (genai-toolbox), Cloudflare, Supabase, Qdrant | query/vector schema | connection string or API token resolved securely (read-only accounts strongly recommended) |
| Local MCP, no secret | Playwright MCP, Chrome DevTools MCP, Filesystem, Fetch, Git, Memory, Sequential Thinking, Time | local tool schema | no matrix entry required; stdio transport in drone mode |

**Guidance for handbag authors:**
- **Use maintained servers.** Never bundle archived legacy servers (e.g. old Puppeteer or unmaintained
  Slack/GitHub/Postgres wrappers). Prefer **Playwright MCP** and the official, vendor-maintained servers.
- **One web-search server per personality.** A second search server creates ambiguity in the system
  prompt and degrades the model's tool selection.

---

## 8. Alignment status — what is landed, and what remains

The four items that used to trail the design are **closed**. Kept here as a changelog so readers
can verify the state against the code:

1. **`description.yaml` canonicalisation — done.** Every binding `description.yaml` declares the
   canonical tiers (`global_input_parameters` + `model_input_parameters`, `commands` where the
   binding has lifecycle operations). The legacy `input_parameters` block was migrated across all
   21 remaining files (26 renamed; 5 had their `model_name` split out into
   `model_input_parameters`; `vibevoice`'s `actions:` became `commands:`). The legacy merge path in
   `lollms_config_cli_env.py` is kept **only** for third-party backward compatibility.
   Two malformed toolset manifests (`excel_tools`, `word_tools`) were also repaired (their
   single-line descriptions with an inline `: ` are now quoted) and re-parse cleanly.
2. **Command `validate` — done.** `lollms_command_schema.py` now normalizes a `validate:` block
   (`_normalize_validation_block`) and exposes `validate_command_args(command, args)` — a
   declarative, UI-agnostic validator enforcing `mandatory` parameters plus `required_any`,
   `pattern`, `min_length`, `max_length`, `choices`; `custom` is a hook **name** the binding
   resolves. See [`BINDING_COMMANDS.md`](./BINDING_COMMANDS.md) §1.5.
3. **Attribute-name parity — done.** `LollmsSecretBinding` now exposes the specification's French
   vocabulary as read-only aliases over the native names: `backend_actif` (= `binding_name`),
   `chemin_coffre` (= the vault path, when the backend has one), `etat_verrouillage`
   (`"locked"` / `"unlocked"`).
4. **"App-to-LCP Forge" agent — done.** The handbag ships at
   `lollms_personality/forge_handbag/SOUL.md`: a specialist agent that turns a local app/API
   lacking an MCP integration into a portable, secret-free LCP toolset (the four-step
   CLI-Anything workflow — analyze → generate LCP toolset → decouple secrets → HITL self-test),
   backed by the LCP toolsets `tool_maker`, `toolset_editor`, `toolset_staging`, `skill_maker`,
   `skill_editor`, `document_editor`.

**Known cosmetic item only (no functional impact):** the 44 bindings whose `description.yaml`
legitimately has no lifecycle operations omit the `commands:` tier entirely. The loaders treat the
absence correctly; adding an empty tier would be pure churn.


---

## 9. Cross-reference to the component docs

| Topic | Read |
|---|---|
| Multi-user embedding, host-verified tenant, per-user personalities | [`MULTI_USER_ARCHITECTURE.md`](./MULTI_USER_ARCHITECTURE.md) |
| The secrets subsystem (invariants I1–I8, ticket map, verification) | [`SECRETS_AND_SECURED_MCP.md`](./SECRETS_AND_SECURED_MCP.md) |
| Handbag layout and the Handbag class | [`PERSONALITIES_AND_HANDBAGS.md`](./PERSONALITIES_AND_HANDBAGS.md) |
| Handbag `MCPs/` manifest format | [`MCP_HOOKS.md`](./MCP_HOOKS.md) |
| Two-tier binding/model profiles, the ten modalities | [`UNIVERSAL_MODEL_PROFILES.md`](./UNIVERSAL_MODEL_PROFILES.md) |
| Binding command schema | [`BINDING_COMMANDS.md`](./BINDING_COMMANDS.md) |
| The XML tool-call wire format | [`TOOLCALLING_FORMAT.md`](./TOOLCALLING_FORMAT.md) |
| Deployer-managed Google OAuth → secret binding → Gmail MCP | [`GOOGLE_WORKSPACE_OAUTH_MCP.md`](./GOOGLE_WORKSPACE_OAUTH_MCP.md) |
