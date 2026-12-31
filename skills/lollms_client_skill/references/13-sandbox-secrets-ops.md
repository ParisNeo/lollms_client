
# 13 — Sandbox, timeouts, secrets and operations

## Sandboxing code execution

When a tool runs Python or Node, the sandbox limits what it may touch.

- `authorized_folders` — the allowlist of folders the execution may read/write.
  Pass it as a `chat()` kwarg or a discussion-scoped default.
- `docs/SANDBOX_MODULE_ALLOWLIST.md` describes the allowed modules.
- `enable_code_execution=True` mounts the code-execution tools.

```python
res = discussion.chat(
    "Count the words in README.md.",
    enable_code_execution=True,
    authorized_folders=["/path/to/project"],
)
```

Semantics by autonomy level are documented in `docs/flags/authorized_folders.md`.

## Long-running execution timeouts

`execute_python` / `execute_node` and media renders share one policy, tri-state:

| Value | Behaviour |
|---|---|
| unset | defaults (`300s` for code execution, `120s` for confirm) or env override |
| `0` / `"none"` / `"off"` | disabled — unbounded |
| `> 0` | operator slice; elapsing keeps the child alive (never kills it) |

An unbounded wait emits a heartbeat so the UI shows progress. A confirm handler
is dispatched by **signature arity**, not by catching `TypeError`. TTV render
deadlines follow the same policy (`ENABLE_TTV_RENDER_TIMEOUT` env; explicit
`None`/`0`/`"off"` → unbounded).

## The secrets subsystem

Secrets are **pointers**, never plaintext. The subsystem is the 10th
`LollmsClient` modality:

```python
client.mount_secrets("vault", {"binding_name": "vault_file", "binding_config": {...}})
client.switch_secrets("vault")
client.ensure_secrets()
```

### Building blocks

- `LollmsSecretBinding` — abstract base for a backend.
- `SecretRef` — a pointer (safe to serialize into YAML, config, logs).
- `SecretProfile` — a credential mapping used by `mcp_matrix`.
- `TransportInjection` — how a resolved value is injected into a transport
  request; its `__repr__` is redacted.
- `LollmsSecretBindingManager` — managing several secret bindings.

### Backends

| Backend | Notes |
|---|---|
| `env_file` | reads from an environment file |
| `vault_file` | AES-GCM + Argon2id, locked by default, idle auto-lock |
| `os_keyring` | lazy keyring access, falls back to `vault_file` |

### Rules (normative)

1. Never embed a secret in code, a `description.yaml`, a handbag manifest or a
   log line.
2. Resolve a secret only at the transport boundary — the single place a
   plaintext value exists.
3. `__repr__` of any wrapper must redact the value.
4. Tenant-scoped vaults: the host sets the verified tenant context per request
   (`set_tenant_context`) and clears it afterwards.

## Secured MCP authentication

MCP server manifests (`my_handbag/mcp/*.yaml`) contain **no credentials** — they
contain `SecretRef` pointers mapped through a `SecretProfile`. The runtime
resolves them at call time. See `docs/SECRETS_AND_SECURED_MCP.md` and
`docs/GOOGLE_WORKSPACE_OAUTH_MCP.md` for a full OAuth walkthrough.

## Resource coordination

`docs/RESOURCE_COORDINATION.md` and the resource registry
(`src/lollms_client/data/.resource_registry.json`) coordinate shared local
daemons (whisper server, TTS servers, diffusion servers) so they are not
started twice.

## Shared modality daemon (Phenix)

`docs/phenix_docs/` documents the shared daemon: a port registry
(`MODALITY_PORT_REGISTRY.md`), an IPC contract (`SHARED_DAEMON_IPC.md`), and an
API reference (`API_REFERENCE.md`). Local modality bindings reuse one daemon per
modality rather than each starting its own process.

## Operational checklist

- Bound execution with `authorized_folders` before enabling `enable_code_execution`.
- Set a timeout for any tool you do not control.
- Prefer `vault_file` in single-user apps and `os_keyring` in desktop apps.
- Verify the resource registry has no stale PIDs after a crash.
- Log decisions, never secrets.

## Deep References

- `docs/SANDBOX_MODULE_ALLOWLIST.md`
- `docs/RESOURCE_COORDINATION.md`
- `docs/flags/authorized_folders.md`
- `docs/flags/long_running_execution_timeouts.md`
- `docs/execute_python_timeout_policy.md`
- `docs/SECRETS_AND_SECURED_MCP.md`
- `docs/GOOGLE_WORKSPACE_OAUTH_MCP.md`
- `docs/phenix_docs/*.md`
