
# 14 — Shipped apps, mesh runtime and drones

## Shipped applications (`src/lollms_client/apps/`)

| App | Entry point | Purpose |
|---|---|---|
| `lollms-code` | `lollms-code` | agentic coding assistant with a workspace, GUI, and multi-instance orchestration |
| `lollms-shell` | `lollms-shell` | persistent shell agent (privileged and sandboxed sessions) |
| `lollms-bot` | `lollms-bot` | multi-channel bot (telegram, discord, slack, whatsapp, webhook, fastapi) |
| `lollms-forge` | `lollms-forge` | connector builder: turns a CLI or OpenAPI surface into an LCP toolset |
| `lollms-config` | `lollms-config`, `lollms-config-wizard` | configuration and guided setup |

### lollms-code

- `lollms_code/cli.py` — global CLI options and subcommands.
- `spawn` starts a non-blocking instance and prints its record (id + pid);
  `list`, `wait`, `kill` manage tracked instances.
- `--llm-profile` selects the model profile.
- `save_config` persists the configuration.
- The GUI lives in `lollms_code/gui/` (chat page, deck page, settings, memory
  explorer); `python -m lollms_client.apps.lollms_code` starts it.
- Default handbag: `lollms_code/default_handbag/` (`SOUL.md` = "Optimus Codex").

### lollms-shell

Persistent shell sessions with a guard layer (`tools/shell_guard.py`,
`tools/shell_session.py`), clipboard image capture, and privileged mode.
Toolset: `lollms_shell/default_handbag/tools/shell_session.py`.

### lollms-bot

`daemon.py`, `connection_runtime.py`, and `connections/` wire the connection
bindings so one persona answers across channels. Each channel binding lives in
`connection_bindings/<channel>/`.

### lollms-forge

```
lollms-forge analyze <target> -o my_app.spec.json
lollms-forge generate my_app.spec.json -o ./my_app
lollms-forge validate ./my_app
lollms-forge list [dir]
```

`analyze` probes a CLI (`--help`, subcommands) or reads an OpenAPI file and
writes a credential-free **forge spec**. `generate` emits `TOOLS.py` plus a
three-tier `description.yaml`; `validate` imports the generated `TOOLS.py` and
cross-checks it against the manifest.

## The mesh (`apps/lollms_bot/mesh/`)

A symmetric swarm runtime where every peer is a `lollms_client` agent.

| Module | Responsibility |
|---|---|
| `agents.py` | agent definitions on the mesh |
| `blueprints.py` | reusable agent blueprints |
| `bus.py` | message bus |
| `connector.py` / `connection_adapter.py` | transport adapters |
| `handbag_io.py` | handbag exchange over the mesh |
| `instance.py` | a running mesh instance |
| `recorder.py` | event recording |
| `registry.py` | peer discovery |
| `remote.py` | remote peer access |
| `runtime.py` | lifecycle |
| `supervisor.py` | supervision of children |
| `types.py` | mesh data types |

GUI: `mesh/gui/server.py` + `gui/static/index.html`.

See `examples/mesh/` for a 4-step tutorial: minimal mesh → blueprints →
swarm connector → swarm with a real binding.

## Drones

A **drone** is a long-running `lollms_client` app installed on a host (see
`docs/DRONES.md`). Each drone keeps its state under its own folder and shares a
host-level configuration (`~/.lollms/config.yaml`).

## The mesh architecture doctrine

`docs/LOLLMS_MESH_ARCHITECTURE.md` states the invariants:

1. servers, drones and peers share one SDK surface;
2. an agent is a **handbag** (manifest with no credentials);
3. secrets go through `SecretRef` and a `SecretProfile` matrix;
4. bindings declare their contract in `description.yaml` (global params, model
   params, commands);
5. the host sets a verified tenant context for each request and clears it after.

## Deep References

- `docs/LOLLMS_CODE_SHELL_USAGE.md`
- `docs/LOLLMS_MESH_ARCHITECTURE.md`
- `docs/DRONES.md`
- `docs/AGENT_INTROSPECTION.md`
- `src/lollms_client/apps/lollms_forge/README.md`
- `src/lollms_client/apps/lollms_code/README.md`
- `examples/mesh/README.md`
