
# Drone Apps — Install, Configure & Use

> **Status:** user guide · **Owner:** ParisNeo · **Scope:** `lollms_client.apps` (drone apps)
> **See also:** [`LOLLMS_MESH_ARCHITECTURE.md`](./LOLLMS_MESH_ARCHITECTURE.md) · [`SECRETS_AND_SECURED_MCP.md`](./SECRETS_AND_SECURED_MCP.md) · [`UNIVERSAL_MODEL_PROFILES.md`](./UNIVERSAL_MODEL_PROFILES.md)

---

## 0. What a "drone" is

In the LoLLMs mesh there are two kinds of nodes:

- a **server** — owns the user model (identities, quotas, rate limits) and the studios;
- a **drone** — a local app running the *same* `lollms_client` SDK, working **for** a user
  on a project. A drone has no tenants; it talks to a server (or straight to a local
  binding) using a `service_key` or its own credentials.

Six drones ship inside the package, under `src/lollms_client/apps/`:

| App | Console script | One-liner |
| :--- | :--- | :--- |
| `lollms_code` | `lollms-code` | Autonomous coding agent — CLI + desktop GUI, edit/test/fix loops on a project. |
| `lollms_shell` | `lollms-shell` | Agentic shell REPL (and voice loop) — the model drives your terminal. |
| `lollms_bot` | `lollms-bot` | Mesh bot daemon — runs personas/coworkers and federates several bots. |
| `lollms_forge` | `lollms-forge` | Connector builder — turns any CLI or OpenAPI into a portable LCP toolset. |
| `lollms_app_builder` | `lollms-app-builder` | App builder — generates a runnable `lollms_client` application from the skill library. |
| `lollms_config` | `lollms-config` | Interactive configuration UI for bindings + profiles (plus `lollms-config-wizard`). |

Every drone that owns a per-project workspace is listed in
`lollms_client.drone_workspace.DRONE_IDS`; its files live under
`<workspace>/.lollms/<drone_id>/`.

---

## 1. Install

### 1.1 From PyPI (recommended)

```bash
pip install "lollms_client[app]"
```

This registers the console scripts listed above. After installing, verify:

```bash
lollms-code --help
lollms-shell --help
lollms-bot --help
lollms-forge --help
lollms-app-builder --help
lollms-config --help
```


### 1.2 From a checkout (editable)

```bash
git clone https://github.com/ParisNeo/lollms_client
cd lollms_client
pip install -e .          # or: pip install -e ".[app]"
```

### 1.3 When a console script is not on PATH

`pip` only generates the `lollms-*.exe` / `lollms-*` launcher at *install* time. If you added
a `[project.scripts]` entry and your environment predates it, either re-run the editable install:

```bash
pip install -e . --no-deps
```

…or run the app as a module — this always works without a reinstall:

```bash
python -m lollms_client.apps.lollms_forge --version
python -m lollms_client.apps.lollms_code --help
python -m lollms_client.apps.lollms_shell --help
python -m lollms_client.apps.lollms_bot --help
python -m lollms_client.apps.lollms_app_builder --help
```


---

## 2. Configure (once, shared by every drone)

Every drone resolves its settings through the same chain, so you configure **once** and all
apps inherit it:

1. **Environment variables** — highest precedence (e.g. `LLM_BINDING_NAME`, `LLM_MODEL_NAME`,
   `LLM_HOST_ADDRESS`, `SECRETS_*`, …). Prefix is the modality (`LLM_`, `TTI_`, `TTS_`, `STT_`,
   `TTM_`, `TTV_`, `CONNECTION_`, `RAG_`, `TOOLS_`, `SECRETS_`).
2. **`$LOLLMS_CONFIG_FILE`** — an explicit config path, if set.
3. **Project overlay — `./.lollms/lollms_code/config.yaml`** — optional, per-project. When
   present it is authoritative for that project (a directory carrying its own config is a
   deliberate choice).
4. **Global config — `~/.lollms/config.yaml`** — the machine-wide default.

> A `.lollms/` folder in a project holds *all* drone state (see §3). Put `.lollms` in
> `.gitignore` and nothing a drone writes is ever committed.

### 2.1 Interactive wizard

```bash
lollms-config-wizard          # or: python -m lollms_client.lollms_config_cli_env
lollms-config                 # same wizard, explicit entry point
lollms-config --env-file .env # write/read a flat .env instead of YAML
```

The wizard walks the two-tier **profile** system (binding profiles + model profiles) for each
modality and writes `~/.lollms/config.yaml`. See
[`UNIVERSAL_MODEL_PROFILES.md`](./UNIVERSAL_MODEL_PROFILES.md) for the profile schema.

### 2.2 Hand-written minimal config

```yaml
# ~/.lollms/config.yaml
LLM_BINDING_NAME: ollama
LLM_MODEL_NAME: llama3
LLM_HOST_ADDRESS: http://localhost:11434
```

Or the equivalent environment:

```env
LLM_BINDING_NAME=ollama
LLM_MODEL_NAME=llama3
LLM_HOST_ADDRESS=http://localhost:11434
```

### 2.3 From code

```python
from lollms_client.lollms_config_cli_env import get_client_from_env

client = get_client_from_env(create_llm=True)   # other modalities stay lazy
```

### 2.4 Credentials & secrets

Never put credentials in a config file or a prompt. Reference them through a **secret
binding** (`vault_file`, `os_keyring`, `env_file`) and let MCP servers / bindings pull them at
call time — see [`SECRETS_AND_SECURED_MCP.md`](./SECRETS_AND_SECURED_MCP.md).

---

## 3. Where drones keep their files

All project-local drone state lives under **one** hidden root:

```text
<workspace>/.lollms/
├── lollms_code/        # lollms-code state (memory, CURRENT.md, scratchpad.md, tools/, skills/, …)
├── lollms_shell/       # lollms-shell state
├── lollms_bot/         # lollms-bot state
├── lollms_forge/       # lollms-forge state
└── lollms_app_builder/ # lollms-app-builder state (generated apps, build reports)
```


Each drone's folder holds its own `sub_workspace/` — a place to drop reference material
(docs, code snippets, project skills) that is **not** shown to the model by default. Files
start *unloaded* (`[U]` in the index) and are pulled into context on demand when the agent
asks to unlock them. That keeps the context window lean while still making the material
available.

```text
<workspace>/.lollms/lollms_code/sub_workspace/
├── docs/api-spec.md
├── snippets/retry.py
└── skills/…/
```

Add this single line to your project's `.gitignore`:

```gitignore
.lollms/
```

An existing `.lollms_code/` folder (the old layout) is migrated automatically into
`.lollms/lollms_code/` the first time a drone resolves that workspace.

---

## 4. Each drone in detail

### 4.1 `lollms-code` — autonomous coding agent

```bash
lollms-code "Implement a REST API client with retry logic"
lollms-code --workspace ./myproject "add unit tests for all modules"
lollms-code gui                      # desktop GUI
lollms-code run "…"                  # headless run
lollms-code instances                # list / manage parallel sessions
```

Notable flags: `--workspace`, `--effort low|medium|high`, `--dynamic-effort`,
`--max-steps 0` (unbounded), `--debug`, `--config-path`, `--clear-history`,
`--auto-approve-python`, `--allow-computer-use`.

The agent keeps durable progress in `.lollms/lollms_code/` (`CURRENT.md`, `scratchpad.md`,
`memory/memory.db`), installs project tools into `.lollms/lollms_code/tools/` and project
skills into `.lollms/lollms_code/skills/`.

### 4.2 `lollms-shell` — agentic shell REPL

```bash
lollms-shell
lollms-shell --model llama3 --max-steps 8
```

A REPL where the model can run shell commands through the guarded shell session
(`--max-output-lines`, `--elevation-ttl`, `--handbag`). A voice loop is available via
`lollms_client.apps.lollms_shell.cli_voice`.

### 4.3 `lollms-bot` — mesh bot daemon

```bash
lollms-bot run                      # run a bot with the configured handbag
lollms-bot supervisor               # supervise a mesh of bots
lollms-bot status | list            # inspect running instances
lollms-bot start | stop | restart
lollms-bot hub | serve              # mesh hub / local web UI
lollms-bot nodes | add-node --url …
```

`lollms-bot` keeps its global home at `~/.lollms/lollms_bot/` (override with `--home` or
`$LOLLMS_BOT_HOME`): `config.yaml`, `meshes/`, `personas/`, `handbag/`. A project-local
`.lollms/lollms_bot/` is used when the bot runs inside a workspace.

### 4.4 `lollms-forge` — connector builder

```bash
lollms-forge analyze mycli -o my_app.spec.json     # probe a CLI or an OpenAPI file
lollms-forge generate my_app.spec.json -o ./my_app # emit TOOLS.py + description.yaml
lollms-forge validate ./my_app                     # self-test the generated toolset
lollms-forge list                                  # built-in example specs
```

`analyze` reads `--help` / subcommands (or an OpenAPI `.json`/`.yaml`), `generate` writes a
self-contained `tool_*` module plus a canonical three-tier `description.yaml` (no credentials
are ever embedded — only secret references), and `validate` imports and exercises the
result. Use `--yes` to overwrite an existing connector.

### 4.5 `lollms-app-builder` — application generator

```bash
lollms-app-builder --request "A tool-calling assistant with memory" --out ./my_app
lollms-app-builder --request "generate images and speech" --out ./my_app --dry-run
```

The app builder turns a plain-language request into a runnable `lollms_client`
application. Unlike `lollms-forge` (which builds a *connector* around an existing
CLI/API), the app builder writes a **new app** — typically `app.py` plus a
`requirements.txt`.

How it works:

1. **Skill routing** — it loads the skill library with `SkillsManager` and reads
   the master skill `Lollms Client (Master Skill)` (`skills/lollms_client_skill/`).
   Its `SKILL.md` is a routing table over the reference files.
2. **Reference selection** — reference files are scored against the request
   (keyword overlap + explicit hints) and only the top N are read via
   `SkillsManager.read_skill_reference`. The whole library is never loaded.
3. **Generation** — the selected references are injected into the prompt and the
   LLM returns the application as fenced code blocks.
4. **Export** — each block becomes a real file under `--out` (path traversal is
   rejected).

Flags: `--request/-r`, `--out/-o`, `--skills` (skill library root, default
`skills`), `--binding` (default `ollama`), `--model`, `--host`, `--service-key`,
`--max-references` (default 4), `--max-tokens` (default 4096), `--dry-run`
(show the selected references, never call an LLM).

`--dry-run` is the fast sanity check: it prints which reference files would be
used without touching a model.

```bash
# Which references answer "image + voice"?
lollms-app-builder --request "generate images and speech" --out ./tmp --dry-run
# -> references: 12-media-and-speech.md
```

From code:

```python
from lollms_client import LollmsClient
from lollms_client.apps.lollms_app_builder import AppBuilder

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
)
builder = AppBuilder(client, skills_dir="skills")
result = builder.build("A streaming chat CLI", out_dir="./my_app")
print(result.summary())
```

### 4.6 `lollms-config` — configuration UI

```bash
lollms-config
lollms-config --env-file .env
```

See §2.1.

---

## 5. Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `lollms-code: command not found` | Run `pip install -e . --no-deps` (or `pip install "lollms_client[app]"`), or use `python -m lollms_client.apps.lollms_code`. |
| Drone ignores my `.env` | Precedence: env vars beat the config file; check `$LOLLMS_CONFIG_FILE` and whether a project overlay `./.lollms/lollms_code/config.yaml` exists. |
| Model asks for credentials | Store them in a secret binding, reference them via `mcp:<server>:<key>`, never inline. See `SECRETS_AND_SECURED_MCP.md`. |
| Files I dropped in `sub_workspace/` aren't used | They start unloaded by design — ask the agent to unlock them (or call `load_file` on the manager). |
| Old `.lollms_code/` still on disk | It is migrated on first workspace resolution; if a file was locked the legacy folder is left in place and can be deleted manually. |
| `lollms-app-builder` complains "Master skill not found" | The `--skills` folder does not contain the `Lollms Client (Master Skill)` skill (`skills/lollms_client_skill/SKILL.md` with a `references/` folder). Point `--skills` at the library root. |
| `lollms-app-builder` produced no files | The model did not return fenced ` ```lang path ` blocks. Re-run with a stronger model or raise `--max-tokens`; use `--dry-run` first to confirm the references were selected. |
