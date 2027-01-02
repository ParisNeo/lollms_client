
# 10 — Tool calling, LCP toolsets and MCP

## The wire format (tags are law)

Tool calls are **XML**, not JSON:

```xml
<tool name="tool_read_file">
  <path>src/main.py</path>
</tool>
```

- The tool name is the `name` attribute.
- One child tag per parameter; the body is **verbatim** (no escaping of newlines,
  quotes, backslashes or `<`/`>` inside the body is expected).
- Declared schema types are restored at parse time: a parameter declared `int`
  is coerced to an int even though XML only carries text.
- Illegal XML names and the reserved word `system` fall back to a canonically
  sanitized name.

Result envelope returned by a tool:

```python
{"success": True, "output": "...", "error": None}
```

The binding normalizes variants (`result`, `message`, `data`) into this envelope.

## The two calling tiers

| Tier | How it works | When used |
|---|---|---|
| **Native** | the model is given a JSON schema through the provider's native tool-calling API | binding advertises `native_tools_enabled` |
| **XML** | the model emits `<tool>` blocks parsed by the codec | every other case; universally portable |

Both tiers share the same dispatch and result envelope. Native adds schema
overhead to the context budget — counted in `get_context_status()`.

## LCP — the Local Control Panel binding

`tools_bindings/lcp/` implements the default tool protocol.

### Mounting

```python
client.mount_tools("lcp", {
    "binding_name": "lcp",
    "binding_config": {
        "tools_library_paths": ["path/to/tools"],
    },
})
client.switch_tools("lcp")
```

### Discovery pipeline

`00_OVERVIEW.md` → `02_TOOL_DISCOVERY_PIPELINE.md` describes the funnel:

1. enumerate candidate libraries (`TOOLS.py` files)
2. load each file (`_lazy_import_tools_file`, `_load_tool_file`)
3. read its `description.yaml` / `init_tools_library` config
4. apply session-flag **gating** — a library is admitted only when its declared
   flags are enabled (see `docs/lcp/03_SESSION_FLAGS_GATING.md`)
5. expose `tool_*` callables through `execute_tool`

There are two discovery seams; pick exactly one when authoring a toolset:
- a `TOOLS.py` next to a `description.yaml`, or
- a library registered programmatically with `init_tools_library(config)`.

### Execution seam

`execute_tool(name, params)` normalizes the result dict, manages CWD, and runs
`context_files` through the artefact pipeline. See
`docs/lcp/05_TOOL_EXECUTION_SEAM.md`.

### Session-flag gating

Toolsets advertise the flags that must be enabled for admission. Example: the
`execute_python` library requires `enable_code_execution`; the spreadsheet
library requires `enable_excel`. A library that declares no flag is always
admitted.

## Authoring an LCP toolset

Folder layout:

```
my_tools/
├── TOOLS.py            # tool_* functions + init_tools_library(config)
└── description.yaml    # metadata, gating flags, config fields
```

Conventions:

- every exported function is named `tool_*`;
- it returns `{"success": bool, "output": str, "error": Optional[str]}`;
- declare configuration under `description.yaml` (or via the init config), not
  as hard-coded constants;
- never embed credentials — declare a `SecretRef` and resolve it at runtime;
- sandbox-safe: no process-wide side effects, bounded runtime.

```python
def init_tools_library(config=None):
    """Entry point — receives the host's resolved configuration."""
    cfg = config or {}
    ...

def tool_word_count(path):
    try:
        with open(path, encoding="utf-8") as fh:
            n = len(fh.read().split())
        return {"success": True, "output": str(n)}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
```

## MCP — Model Context Protocol servers

`tools_bindings/mcp/` connects MCP servers as a tool binding.

- Server manifests are handbag files, e.g. `my_handbag/mcp/filesystem.yaml`.
- Tool names are `<server_alias>::<tool>`, e.g. `gmail::messages_list`.
- Credentials live in the secrets subsystem, never in the manifest — see
  `13-sandbox-secrets-ops.md` and `docs/SECRETS_AND_SECURED_MCP.md`.
- `lollms_mcp_security.py` enforces confirmation for destructive tools.

```python
client.mount_tools("mcp", {
    "binding_name": "mcp",
    "binding_config": {"servers": ["my_handbag/mcp/filesystem.yaml"]},
})
```

## Tool admission per modality

Some tools exist only when the matching modality binding is configured and a
default profile is set — e.g. `tool_text_to_speech` requires a TTS binding,
`tool_generate_image` a TTI binding. See `docs/BINDING_MODALITY_TOOLS.md`.

## Safety

- Never expose a tool that executes arbitrary shell commands without an
  allowlist and a confirmation seam.
- Long-running tools respect the timeout policy in `13-sandbox-secrets-ops.md`.
- Tool results are model input — do not inject secrets or untrusted HTML into
  the model's next prompt verbatim.

## Built-in LCP tool libraries (shipped in `default_tools/`)

Mount with `client.tools.mount_tool_library("<name>")` (or `…_if_absent`):

| Library | Gate flag | Tools |
|---|---|---|
| `models_tools` | `enable_auto_model_selection` | `tool_list_models`, `tool_switch_model`, `tool_spawn_child_agent`, `tool_get_child_agent_result` |
| `personality_tools` | `enable_auto_personality_select` | `tool_list_personalities`, `tool_select_personality` |
| `system_shell` | `enable_shell_execution` | `tool_execute_shell_command`, `tool_poll_shell_job`, `tool_get_shell_job_result`, … |
| `dev_tools`, `workspace_tools`, `skill_editor`, `skill_maker`, `tool_maker`, … | see `default_tools/` | inspected per folder |

**Host-injected context is NOT magic.** The LCP dispatcher injects exactly ONE
keyword into tool calls: `lollms_client_instance`. A tool that needs the
session's config/personality reads the host-attached runtime handle:

```python
client._lollms_code_runtime = {"config": config, "personality": personality}
```

`personality_tools` does that — it lists installed personalities through
`ZooManager.list_installed_items("personalities")` and switches via
`ZooManager.activate_persona_in_session(...)`, mutating
`runtime["personality"]` so the next round runs on the new persona.

## Stream vs panel: tool blocks are NEVER printed raw

`<tool name="…">…</tool>` payloads are rendered by the tool panel, not the
prose stream. Anything that streams model output must funnel it through a
stateful block filter (`lollms_agentic.harness.ReportStreamFilter`, which hides
both `<report>` and `<tool>` blocks) **and flush its lookahead tail at
end-of-round** — the filter holds back `len("<report") - 1` trailing chars while
it checks for an opener; skipping the flush silently drops the last characters
of every round.

## Error notices: model-facing text ≠ console text

When a guard rejects a malformed tool call (e.g. missing required parameters),
the FULL corrective text (with a `<tool name="…"><a>…</a></tool>` example) goes
into the tool result returned to the model. The console gets a **compact
one-liner** (`<tool>: missing required parameter(s) a, b`) — dumping the whole
instruction floods/crops the terminal (its XML renders as escaped markup).

## Deep References

- `docs/TOOLCALLING_FORMAT.md`
- `src/lollms_client/tools_bindings/lcp/default_tools/` (one folder per library)
- `docs/BINDING_MODALITY_TOOLS.md`
- `docs/lcp/00_OVERVIEW.md` … `docs/lcp/11_APP_CONFIG_AND_SECRETS_GUIDE.md`
- `docs/lcp_tool_resource_access.md`
- `tools_bindings/README.md`, `tools_bindings/lcp/README.md`
- `docs/MCP_HOOKS.md`, `tools_bindings/mcp/README.md`
