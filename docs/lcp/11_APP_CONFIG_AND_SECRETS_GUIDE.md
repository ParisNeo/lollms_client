
# LCP Declarative Configuration & Secrets — Application Integration Guide

> **Audience**: Application authors (WebUI, desktop app, CLI) and LLMs wiring
> `lollms_client`'s LCP toolsets into a product, with **validated, secret-aware
> configuration** delivered at toolset init time.
>
> Backticked identifiers are real code symbols. Signatures are exact.
> This guide is self-contained; read it alongside
> [00_OVERVIEW.md](./00_OVERVIEW.md) and
> [10_TOOLSET_AUTHORING_GUIDE.md](./10_TOOLSET_AUTHORING_GUIDE.md).

---

## 1. The problem this solves

An LCP toolset often needs **configuration**: a Hue bridge IP, a websearch engine
API key, an SMTP host, a Mongo connection string. Some of those values are
**credentials** that must never be written into a product's config file, a
handbag manifest, or a log line.

Before this layer, a host passed `host_tool_configs` (a raw `dict` keyed by
library) straight into `init_tools_library(config)`. There was no way to:

- let a toolset **declare** which parameters it accepts (and which are secret);
- **validate** a host's config before it reaches init;
- build config through a **fluent, typed builder**;
- bind a personality to a **secret profile** that supplies credential fields;
- require a **secret binding** to be configured, running the wizard if not.

This guide documents the four cooperating pieces that add all of the above while
staying **100% backward compatible** (a toolset that declares nothing keeps
working exactly as before).

---

## 2. The building blocks

| Piece | Symbol | Module | Role |
|---|---|---|---|
| Schema | `ToolConfigSchema`, `ConfigFieldSpec` | `tools_bindings/lcp/tool_config.py` | Normalised description of a toolset's parameters. |
| Schema discovery | `schema_from_pydantic`, `schema_from_dict`, `schema_from_module` | `tool_config.py` | Turn a pydantic model / JSON-schema dict / module declaration into a `ToolConfigSchema`. |
| Builder | `ToolConfigBuilder` | `tool_config.py` | Fluent build of values (plain + secret) → validated dict for `init_tools_library`. |
| Profile bridge | `build_configs_from_secret_profile` | `tool_config.py` | Build per-toolset configs from a named `SecretProfile` (credentials resolved from the profile's `mcp_matrix`). |
| Secret model | `SecretRef`, `SecretProfile`, `LollmsSecretBinding` | `secret_bindings/lollms_secret_binding.py` | The ONLY carrier of credential values; everything else holds `SecretRef` pointers. |
| LCP wiring | `LCPBinding(host_tool_configs=...)`, `_validate_tool_config` | `tools_bindings/lcp/__init__.py` | Injects + soft-validates config at toolset init. |
| Personality wiring | `LollmsPersonality.configure_toolset_from_secret_profile` | `lollms_personality/lollms_personality.py` | Bind a personality's toolsets to a secret profile. |
| Env builder | `get_client_from_env(require_bindings=[...])` | `lollms_config_cli_env.py` | One-command client construction with required bindings + wizard fallback. |

---

## 3. Authoring side — declaring a toolset's configuration

A toolset declares its config by exposing **one** of these module attributes
(first match wins, discovered by `schema_from_module`):

1. `get_config_schema()` → returns a `ToolConfigSchema`, a pydantic model class,
   or a JSON-schema dict.
2. `CONFIG_SCHEMA` → a pydantic model class **or** a dict.
3. `CONFIG_MODEL` → a pydantic model class.

**Prefer pydantic.** A field is treated as a **credential** when either:

- its `Field(..., json_schema_extra={"secret": True})` carries the marker, **or**
- its name ends with `_key`, `_secret`, `_token`, `_password`, `api_key`, `apikey`.

```python
# my_tools/TOOLS.py
from typing import Any, Dict
from pydantic import BaseModel, Field

__lcp_tool_binding__ = True

class MyToolConfig(BaseModel):
    api_base_url: str = Field(default="https://api.example.test/v1",
                              description="Provider base URL.")
    timeout_s:    int = Field(default=15, description="Request timeout (seconds).")
    api_key:      str = Field(default="", json_schema_extra={"secret": True},
                              description="API key (resolved from the secrets subsystem).")

CONFIG_SCHEMA = MyToolConfig          # ← discovered by LCP

CONFIG: Dict[str, Any] = {            # ← populated by init_tools_library
    "api_base_url": "https://api.example.test/v1",
    "timeout_s": 15,
    "api_key": "",
}

def init_tools_library(config: Dict[str, Any] = None) -> None:
    """Apply the validated host config. Never raises."""
    if isinstance(config, dict):
        CONFIG.update(config)

def tool_my_action(query: str) -> Dict[str, Any]:
    if not CONFIG.get("api_key"):
        return {"success": False, "error": "not configured: missing api_key secret"}
    ...
```

### JSON-schema alternative

Not every toolset wants pydantic. A plain dict works too — two accepted shapes:

```python
# Shape A — explicit field list
CONFIG_SCHEMA = {
    "fields": [
        {"name": "bridge_ip", "type": "str", "required": True},
        {"name": "api_key",   "type": "str", "secret": True},
    ]
}

# Shape B — JSON-schema-style properties
CONFIG_SCHEMA = {
    "properties": {
        "bridge_ip": {"type": "string"},
        "api_key":   {"type": "string", "secret": True},
    },
    "required": ["bridge_ip"],
}
```

### Backward compatibility

A toolset with **none** of `get_config_schema` / `CONFIG_SCHEMA` / `CONFIG_MODEL`
is configured with the raw host dict exactly as before. No schema, no change.

---

## 4. Host side — building & validating configuration

### 4.1 With the fluent builder

`ToolConfigBuilder` collects plain values and secret references, resolves the
secrets against a secret binding, validates against the schema, and emits the
plain `dict` that `init_tools_library` expects.

```python
from lollms_client.tools_bindings.lcp.tool_config import (
    ToolConfigBuilder, schema_from_pydantic,
)
from my_tools.TOOLS import MyToolConfig

schema = schema_from_pydantic("my_tools", MyToolConfig)

cfg = (
    ToolConfigBuilder("my_tools", schema)
    .set("api_base_url", "https://prod.example.test/v1")   # plain parameter
    .set("timeout_s", 30)
    .set_secret("api_key", "my_tools:api_key")             # SecretRef key
    .resolve_secrets(secret_binding)                       # fail-closed if missing
    .build()                                               # validated dict
)
```

Builder API:

| Method | Effect |
|---|---|
| `.set(name, value)` | Set a plain (non-secret) value. |
| `.set_many(**values)` | Set several plain values. |
| `.set_secret(name, secret_ref)` | Bind field `name` to a `SecretRef` key (resolved later). |
| `.resolve_secrets(secret_binding)` | Resolve every bound secret via `secret_binding.get_secret(SecretRef.parse(key))`. **Raises `KeyError`** if the binding is missing or a credential is absent (fail-closed). |
| `.build()` | Validate against the schema (defaults applied, unknown/missing fields reported) and return the plain `dict`. |

> **Never log the built dict** — it contains resolved credential values. Log the
> *configuration shape* instead (e.g. `{k: '***' if is_secret(k) else v}`).

You can also hand a **builder object** straight to `LCPBinding` — it is
materialised (`.build()`) when the config is applied:

```python
lcp = LCPBinding(host_tool_configs={"my_tools": builder})
```

### 4.2 Directly from a secret profile

If you already keep the toolset's credentials in a named `SecretProfile`, use
`build_configs_from_secret_profile` to produce all configs in one call:

```python
from lollms_client.tools_bindings.lcp.tool_config import (
    build_configs_from_secret_profile,
)

configs = build_configs_from_secret_profile(
    secret_binding=secret_binding,
    profile_name="prod-suite",
    tool_schemas={"my_tools": MyToolConfig, "websearch": WebsearchSchema},
    plain_values={
        "my_tools": {"api_base_url": "https://prod.example.test/v1", "timeout_s": 30},
        "websearch": {"engine": "brave"},
    },
)
# configs -> {"my_tools": {...resolved...}, "websearch": {...resolved...}}
```

How credential fields are matched to the profile's `mcp_matrix`: for a secret
field `api_key` of library `my_tools`, the function probes, in order,
`"my_tools:api_key"`, `"my_tools.api_key"`, `"my_tools"`; if none is mapped it
falls back to the conventional key `"mcp:my_tools:api_key"`. A referenced secret
that is not present in the backend raises `KeyError` (fail-closed).

`SecretProfile.mcp_matrix` is simply `{secret_id: SecretRef.key}`:

```python
from lollms_client.secret_bindings import SecretProfile

secret_binding.register_profile(
    SecretProfile(
        name="prod-suite",
        mcp_matrix={
            "my_tools:api_key": "my_tools:api_key",
            "websearch:brave:api_key": "websearch:brave:api_key",
        },
    )
)
```

---

## 5. The secrets subsystem — where credentials live

Credentials live **only** in a secret binding (backends shipped: `vault_file`,
`env_file`, `os_keyring`). Everywhere else — the product config, handbags,
personality manifests, logs, prompts — carries only a **`SecretRef` pointer**.

```python
from lollms_client.secret_bindings import SecretRef

# Pointer (safe to serialize into YAML/config/logs):
ref = SecretRef(key="my_tools:api_key", scope="global")

# Resolve at the boundary (the ONLY place a plaintext value exists):
value = secret_binding.get_secret(ref)          # -> "…" or None
secret_binding.set_secret(ref, "…")             # persist (backend-dependent)
```

| Concept | Meaning |
|---|---|
| `SecretRef(key, scope, field)` | Pointer to a secret. `scope` ∈ `global` / `tenant` / `profile`. `SecretRef.parse("tenant:x")` sets the scope. |
| `SecretProfile(name, mcp_matrix, extra)` | Named collection of refs. `mcp_matrix` links a secret id to a `SecretRef.key`. |
| `TransportInjection` | The only object a transport layer receives; its `__repr__` is redacted by construction. |

The client reaches the binding through the decorrelated accessor:

```python
secret_binding = client.get_modality_binding("secrets")   # ensures + returns
# equivalently: client.ensure_secrets(); secret_binding = client.secrets
```

> **Secrets are resolved at the boundary.** The builder resolves them in memory
> right before handing the config to `init_tools_library`. The credential never
> reaches the product's stored configuration.

---

## 6. Wiring config into the LCP binding

`LCPBinding` applies per-library config at toolset init:

```python
from lollms_client.tools_bindings.lcp import LCPBinding

lcp = LCPBinding(
    tools_folders=[str(my_tools_dir), str(default_tools_dir)],
    host_tool_configs={
        "my_tools": cfg,              # built + validated dict
        "hue": hue_cfg,
        # a ToolConfigBuilder object is accepted too:
        "websearch": websearch_builder,
    },
)
```

When a toolset module is loaded/initialised, `_apply_host_config_to_module`
runs **`_validate_tool_config(library_name, tool_module, host_config)`** first:

1. Materialises a builder object if one was supplied.
2. Discovers the toolset's schema via `schema_from_module`.
3. If a schema exists, **validates** the host config against it (host-injected
   `confirm_handler` / `user_interaction_handler` keys are stripped before
   validation and re-attached after).
4. On a validation error it **warns and passes the raw dict through** — a config
   typo never breaks discovery/mount.
5. The (validated) dict is handed to `init_tools_library(config)`.

This runs on both the fresh-load and the cache-hit path, so a runtime config
change (e.g. flipping autonomy) reaches an already-imported toolset.

### Toolset admission still applies

Config is independent of **admission**. A library is still gated by its load
flag / office-family session gate (see
[03_SESSION_FLAGS_GATING.md](./03_SESSION_FLAGS_GATING.md)). Configuring a
library does not mount it — call `lcp.mount_tool_library("my_tools")` or
`lcp.mount_tool_library_if_absent("my_tools")` (or satisfy its flag) as usual.

---

## 7. Personality ↔ secret profile

A personality can bind its mounted toolsets to a named secret profile so the
handbag never stores credentials:

```python
personality.configure_toolset_from_secret_profile(
    tool_schemas={"my_tools": MyToolConfig},
    plain_values={"my_tools": {"api_base_url": "https://prod.example.test/v1"}},
    profile_name="prod-suite",            # defaults to personality.security_profile
)
```

This:

1. Resolves the secret binding (`_resolve_secret_binding()` → explicit
   `secret_binding` first, then `client.secrets`).
2. Calls `build_configs_from_secret_profile(...)`.
3. Injects the resulting configs into the personality's LCP binding
   (`self._tool_binding.host_tool_configs`, falling back to `client.tools`).
4. Returns the `{library: config}` dict it applied (credentials included — do
   not log it).

Related personality surface: `personality.security_profile` (the active profile
name — never a credential), `personality.set_security_profile(name)` (switch
profile without resetting state), `personality._resolve_secret_binding()`.

---

## 8. WebUI application walkthrough

A complete, minimal integration for a WebUI. The flow: **configure once
(bindings) → build the client → build tool configs from secrets → serve the
chat**.

### 8.1 Install / configure the bindings (one command)

The WebUI's first-run and its "settings" page both build the client with
`get_client_from_env(require_bindings=[...])`. If a required binding (an LLM, a
secret vault) is not configured, the **interactive wizard runs automatically**:

```python
from lollms_client.lollms_config_cli_env import get_client_from_env

client = get_client_from_env(
    require_bindings=["llm", "secrets"],   # mandatory for this product
    # run_wizard_if_fail=True is the default: missing => wizard
)
```

`require_bindings` semantics:

- Any listed modality that is **not configured** triggers `run_wizard_and_save()`
  once (when `run_wizard_if_fail=True`), then re-validates.
- If still missing → raises `ValueError` with the offending modality names.
- An **unknown** modality name fails fast with a clear error (no futile wizard).
- Requiring a modality also **forces its `create_*` flag on**, so it is actually
  instantiated (e.g. requiring `"secrets"` builds the secret binding).
- Valid modalities: `llm, tti, tts, stt, ttm, ttv, connection, rag, secrets`.

> On a headless server set `run_wizard_if_fail=False` and pre-provision the
> config (`~/.lollms/config.yaml` or env vars); a missing required binding then
> raises immediately instead of blocking on stdin.

### 8.2 Get the secrets binding and register the tool profile

```python
secret_binding = client.get_modality_binding("secrets")

# (Credentials are set once — via the vault UI/CLI in production.)
from lollms_client.secret_bindings import SecretRef, SecretProfile
secret_binding.set_secret(SecretRef("my_tools:api_key"), "…")   # backend persists

secret_binding.register_profile(
    SecretProfile(
        name="chosen-profile",
        mcp_matrix={"my_tools:api_key": "my_tools:api_key"},
    )
)
```

### 8.3 Build tool configs and attach them to the LCP binding

```python
from lollms_client.tools_bindings.lcp import LCPBinding
from lollms_client.tools_bindings.lcp.tool_config import (
    ToolConfigBuilder, schema_from_pydantic,
)
from my_tools.TOOLS import MyToolConfig

my_cfg = (
    ToolConfigBuilder("my_tools", schema_from_pydantic("my_tools", MyToolConfig))
    .set("api_base_url", "https://prod.example.test/v1")
    .set_secret("api_key", "my_tools:api_key")
    .resolve_secrets(secret_binding)
    .build()
)

lcp = LCPBinding(
    tools_folders=[str(my_tools_dir)],
    host_tool_configs={"my_tools": my_cfg},
)
client.tools = lcp                     # make it the client's tool binding
```

> A WebUI can expose a **"Configure toolset"** dialog straight from
> `schema.to_dict()` (each field's `name`, `type`, `required`, `description`,
> `secret`). Render a password input for `secret: true` fields and write those
> values with `secret_binding.set_secret(SecretRef(key), value)` — never into
> the WebUI's own settings file.

### 8.4 Mount and serve chat

```python
from lollms_client import LollmsDiscussion

lcp.mount_tool_library_if_absent("my_tools")     # admission still applies
discussion = LollmsDiscussion(client)
answer = discussion.chat("Do the thing with the tool.", enable_tools=True)
```

### 8.5 Switching profiles at runtime

```python
# Rebuild configs for another profile and swap them in.
new_configs = build_configs_from_secret_profile(
    secret_binding, "other-profile",
    {"my_tools": MyToolConfig},
    plain_values={"my_tools": {"api_base_url": "https://staging.example.test/v1"}},
)
for lib, c in new_configs.items():
    lcp.host_tool_configs[lib] = c
# Re-running init on the next execution picks up the new config (cache-hit path
# re-applies host config to the already-imported module).
```

---

## 9. Security rules (normative)

- **Secrets only in a secret binding.** Config files, handbags, personality
  manifests, prompts and logs carry **`SecretRef` pointers only**.
- **Resolve at the boundary.** `ToolConfigBuilder.resolve_secrets` /
  `build_configs_from_secret_profile` put the plaintext value into the in-memory
  config for `init_tools_library`; it must not be persisted, logged, or returned
  in a tool result.
- **Fail-closed on missing credentials.** A bound secret that is absent raises
  `KeyError` — never a silent blank value.
- **Never log a built config that contains credentials.** Redact secret fields
  when printing.
- **`secret=True` marker + name suffix** both classify a field as a credential.
  Give credential fields a `*_key` / `*_secret` / `*_token` / `*_password` name or
  a `json_schema_extra={"secret": True}` marker so the builder and the UI treat
  them as secret.
- **Validation is soft for the host, hard for the builder.** `LCPBinding`
  validates schema-wise and *warns* on mismatch (raw pass-through, discovery
  keeps working); the builder validates and *raises* (the caller building config
  is expected to construct a valid one).

---

## 10. Key invariants

- A toolset declares its config via `CONFIG_SCHEMA` / `CONFIG_MODEL` /
  `get_config_schema()`; a toolset that declares **none** behaves exactly as
  before (raw host dict → `init_tools_library`). Full backward compatibility.
- Credential fields are marked `secret=True` (or by suffix); credential values
  come **only** from the secret binding via `SecretRef`, never from config files.
- `ToolConfigBuilder.build()` and `build_configs_from_secret_profile(...)` both
  **fail closed** on a missing credential (`KeyError`).
- `LCPBinding._validate_tool_config` is a **soft** check: it never blocks
  discovery; an invalid host config is passed through raw with a warning.
- `host_tool_configs` accepts a plain dict **or** a builder object.
- `get_client_from_env(require_bindings=[...])` runs the wizard for missing
  required modalities, fails fast on unknown ones, and force-creates the
  required bindings.
- Config is independent of **admission**: configuring a library does not mount
  it — the load flag / office session gate still decides.
- The personality binds a secret profile to its toolsets with
  `configure_toolset_from_secret_profile(...)`; the secret binding is resolved
  from explicit `secret_binding` first, then `client.secrets`.

---

## 11. Quick-reference cheat sheet

```python
# Declare (toolset author) — my_tools/TOOLS.py
CONFIG_SCHEMA = MyPydanticConfig                 # or a dict / get_config_schema()

# Build client with required bindings (app entry point)
client = get_client_from_env(require_bindings=["llm", "secrets"])

# Resolve the secrets binding
secrets = client.get_modality_binding("secrets")
secrets.set_secret(SecretRef("my_tools:api_key"), "VALUE")

# Build a toolset config (fluent)
cfg = (ToolConfigBuilder("my_tools", MyConfigSchema)
       .set("plain_field", "x")
       .set_secret("api_key", "my_tools:api_key")
       .resolve_secrets(secrets)
       .build())

# …or build many at once from a secret profile
configs = build_configs_from_secret_profile(secrets, "profile", {"my_tools": MyConfigSchema}, {"my_tools": {...}})

# Hand to LCP + mount + chat
lcp = LCPBinding(tools_folders=[dir], host_tool_configs=configs)
client.tools = lcp
lcp.mount_tool_library_if_absent("my_tools")
discussion.chat("…", enable_tools=True)
```

See the runnable end-to-end example at
[`examples/lcp_config_and_secrets/lcp_config_and_secrets_example.py`](../../examples/lcp_config_and_secrets/lcp_config_and_secrets_example.py).
