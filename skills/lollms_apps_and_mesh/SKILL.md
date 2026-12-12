---
name: Lollms Apps and Mesh
description: Use the shipped applications (lollms-code, lollms-shell, lollms-bot) and the mesh runtime for multi-agent swarms.
author: ParisNeo
version: 1.0.0
category: lollms_client/apps
tags: [lollms_client, apps, lollms_code, lollms_shell, lollms_bot, mesh, swarm]
visibility: loadable
modifiable: true
---

# Lollms Apps and Mesh

**When to use this skill**
- You want a ready-made agent instead of building one.
- You need a coding agent, a shell agent, or a chat-bot connector.
- You are coordinating several agents as a mesh.

Verified against `apps/`, `examples/mesh/` and `docs/LOLLMS_CODE_SHELL_USAGE.md`.

---

## 1. The console entry points

`pyproject.toml` installs five commands:

| Command | Target | Purpose |
|---|---|---|
| `lollms-code` | `lollms_client.apps.lollms_code.cli:main` | coding agent with a workspace, handbag and skills |
| `lollms-shell` | `lollms_client.apps.lollms_shell.cli:main` | shell agent with guard, persistent sessions, `/paste` |
| `lollms-bot` | `lollms_client.apps.lollms_bot.cli:main` | chat-bot over connections (telegram, discord, slack, whatsapp) |
| `lollms-config` | `lollms_client.apps.lollms_config.cli:main` | configuration inspector/editor |
| `lollms-config-wizard` | `lollms_client.lollms_config_cli_env:run_wizard_and_save` | interactive setup wizard |

The GUI extras are optional:

```bash
pip install "lollms_client[gui]"   # nicegui, pywebview, pygments
pip install "lollms_client[bot]"   # python-telegram-bot, discord.py, slack-bolt, fastapi, uvicorn
```

---

## 2. lollms-code

A coding agent rooted in a workspace, with a `default_handbag/` (`handbag.yaml`,
`SOUL.md`), a shipped `skills/` folder and a GUI.

```bash
lollms-code --help
```

```text
apps/lollms_code/
├── cli.py                 # the console entry point
├── instance_manager.py    # multiple agent instances/workspaces
├── sub_workspace.py       # nested workspaces
├── user_profile.py        # persistent user profile
├── zoo.py                 # model catalogue helpers
├── cli_attachments.py     # file/image attachments
├── default_handbag/       # the shipped persona
├── skills/                # shipped skills (git, files, docs, research…)
└── gui/                   # nicegui/pywebview front-end
```

Its GUI (`apps/lollms_code/gui/`) provides a chat page, a deck page, an env
config page, a memory explorer and a settings page.

---

## 3. lollms-shell

A shell agent. Two safety layers matter:

- `tools/shell_guard.py` screens commands before execution,
- `tools/shell_session.py` keeps persistent shell state,
- `privileged.py` gates elevated operations.

`/paste` reads an image from the clipboard (`clipboard_image.py` uses
`PIL.ImageGrab`, falling back to a win32 `CF_DIB` read with a synthesised
`BITMAPFILEHEADER`), saves a PNG under the app's attachment folder, and stages it
as a single-shot image for the next turn. The model must be vision-capable.

`shell_autonomy_level="safe"` plus a `confirm_handler` is the safe default —
see `lollms_sandbox_and_resources`.

---

## 4. lollms-bot

Wraps a `LollmsClient` behind `ConnectionBinding`s, so the same agent answers on
Telegram, Discord, Slack, WhatsApp, a FastAPI endpoint or a generic webhook.

```python
from lollms_client import LollmsClient

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
    connection_binding_name="telegram",
    connection_binding_config={},
)

print(client.list_connection_channels())
print(client.send_connection_message(channel_id, "hello"))
```

Connection bindings: `discord`, `slack`, `telegram`, `whatsapp`, `fastapi_api`,
`generic_webhook`, `lollms`.

---

## 5. Mesh (multi-agent)

`apps/lollms_bot/mesh/` is the swarm runtime:

| Module | Role |
|---|---|
| `instance.py` | a running agent instance |
| `registry.py` | instance discovery |
| `bus.py` | message bus between instances |
| `connector.py` / `connection_adapter.py` | bridging instances over connections |
| `blueprints.py` | declarative agent definitions |
| `agents.py` | agent workers |
| `supervisor.py` | lifecycle supervision |
| `runtime.py` | the run loop |
| `handbag_io.py` | handbag loading per instance |
| `recorder.py` | transcript recording |
| `remote.py` | remote instances |

Work through the examples in order — they are deliberately graduated:

```text
examples/mesh/01_minimal_mesh.py        # one instance, minimum wiring
examples/mesh/02_blueprint_agents.py    # blueprints for several agents
examples/mesh/03_swarm_connector.py     # instances talking over the bus
examples/mesh/04_swarm_with_real_binding.py  # a real LLM behind the swarm
```

```bash
python examples/mesh/01_minimal_mesh.py
```

---

## 6. Configuration

Never hand-write binding parameters in an app. Use the config layer:

```python
from lollms_client.lollms_config_cli_env import get_client_from_env

client = get_client_from_env()
if client is None:
    raise SystemExit("No lollms_client configuration found — run lollms-config-wizard")
```

The wizard and the CLI derive a binding's constructor config strictly from the
selected binding's own keys, so profiles, command keys and other bindings'
parameters never leak into a binding's config.

---

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `lollms-code: command not found` | package not installed / venv not active | `pip install -e .` in the project venv |
| GUI fails to start | `gui` extra missing | `pip install "lollms_client[gui]"` |
| Bot connects but never replies | no connection binding configured | set `connection_binding_name` |
| `/paste` says no image | clipboard empty or not gated on | copy an image; check the image flag |
| Shell agent refuses every command | `shell_autonomy_level="safe"` | supply a `confirm_handler` for approvals |
| Mesh instance never registers | two instances on the same identity | give each its own instance name/port |
| `get_client_from_env()` returns `None` | no config yet | run `lollms-config-wizard` |

## Deep References
Load these from the repository when you need exhaustive detail:
- `src/lollms_client/apps/lollms_code/README.md` — the coding agent
- `docs/LOLLMS_CODE_SHELL_USAGE.md` — shell/code agent usage contracts
- `src/lollms_client/apps/lollms_code/gui/README.md` — the GUI
- `examples/mesh/README.md` — the mesh/swarm walkthrough
