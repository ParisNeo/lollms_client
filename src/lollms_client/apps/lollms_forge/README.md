
# lollms-forge — LoLLMs connector builder

**LoLLMs Forge** is the LoLLMs-native **connector builder**: a drone that turns
any local application or API — even one with no Model Context Protocol (MCP)
integration — into a portable, secret-free **LCP toolset** that any agent on the
mesh can drive. It is the LoLLMs answer to "CLI-Anything": instead of shipping a
heavy MCP server, you generate a small typed connector and give it to the agent.

## Why "forge"?

Because a connector is not shipped — it is *beaten into shape* from the target's
own surface. The drone inspects what the software can do, generates one
`tool_*` function per meaningful action, keeps every credential *referenced*
(never embedded), and self-tests the result.

## Workflow

```
lollms-forge analyze <target> -o my_app.spec.json     # 1. analyze the app
lollms-forge generate my_app.spec.json -o ./my_app    # 2. emit the toolset
lollms-forge validate ./my_app                         # 3. self-test it
```

| Command | What it does |
|---|---|
| `analyze <target>` | Probes a CLI (`--help`, subcommands) or reads an OpenAPI `.json`/`.yaml`; writes a *forge spec* JSON (no credentials in it, safe for git). |
| `generate <spec> -o <dir>` | Writes `TOOLS.py` + a canonical three-tier `description.yaml` into `<dir>`. Refuses to overwrite an existing connector unless `--yes`. |
| `validate <dir>` | Imports the generated `TOOLS.py`, lists its `tool_*` callables, and cross-checks them against `description.yaml`. |
| `list [dir]` | Enumerates generated connectors under `dir`. |

## The generated connector

```
my_app/
  TOOLS.py            one tool_* function per analysed command, {success, output, error} envelope
  description.yaml    canonical global_input_parameters / model_input_parameters / commands
```

**No secret is ever written.** A target that needs an API key or a token must be
declared as a *reference* — the runtime resolves the real value from the active
`secret_profiles` (your OS keyring in drone mode, a tenant-scoped encrypted
vault on a LoLLMs server). See `docs/SECRETS_AND_SECURED_MCP.md`.

## Security

- No credential is embedded or logged.
- Generated runtimes execute the target in a subprocess with a bounded timeout.
- The connector is a plain module — you can read it, diff it, and commit it to
  your handbag's `tools/` folder without leaking anything.

## Related

- `lollms_client.lollms_personality.forge_handbag/SOUL.md` — the agent that runs
  this workflow interactively.
- `docs/LOLLMS_MESH_ARCHITECTURE.md` — where the drone fits in the mesh.
- `docs/BINDING_COMMANDS.md` — the `description.yaml` tiers the connector uses.
