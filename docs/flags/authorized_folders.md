
# `authorized_folders` — Sandbox Authorized Folders (safe & strict modes)

## What it does

`authorized_folders` is a per-toolset **scope control** that declares a list of
directory paths the sandbox must treat exactly like the workspace while
`autonomy_level` is `safe` or `strict`. In `full_access` the sandbox is
deactivated entirely, so the list is moot (everything is already open).

Inside an authorized folder, the sandbox path guard permits reads and writes,
and the risky-path detector does not flag absolute path literals that resolve
there. Outside the workspace **and** outside the authorized folders, the guard
still blocks as before.

`authorized_folders` is **not** a permission: it widens *where* the sandbox
allows file access, never *what* operation families are permitted. A risky
operation family (network, process, delete, env, install) exercised inside an
authorized folder still follows the normal `autonomy_level` +
`family_permissions` ladder.

## Configuration

### Direct toolset config (`host_tool_configs`)

```python
client.tools.host_tool_configs["execute_python"] = {
    "autonomy_level": "safe",
    "authorized_folders": ["C:/data/shared", "D:/incoming"],
}
client.tools.host_tool_configs["system_shell"] = {
    "autonomy_level": "strict",
    "authorized_folders": ["C:/data/shared"],
}
```

Accepted value: an iterable of path-like strings (or a single string). Invalid
entries are ignored.

### Via `LollmsPersonality.chat()`

```python
personality.chat(
    prompt="Analyze the shared dataset.",
    enable_python_exec=True,
    enable_shell=True,
    python_autonomy_level="safe",
    python_authorized_folders=["C:/data/shared"],
    shell_authorized_folders=["C:/data/shared"],
)
```

### Via `init_tools_library(config)`

Each sandbox toolset also exposes `set_authorized_folders(folders)`, and its
`init_tools_library(config)` reads a `"authorized_folders"` key from the config
dict.

## Semantics by autonomy level

| autonomy_level | authorized_folders effect |
| --- | --- |
| `safe` | Folders are published as extra read/write roots in the path guard; absolute path literals inside them are not treated as filesystem escapes. |
| `strict` | Same path-scope widening, but every risky *operation family* is still refused outright and benign code still prompts (strict ignores `family_permissions`). |
| `full_access` | Sandbox is deactivated; the list is moot (everything is open). |

## Implementation notes

- `execute_python`: `set_authorized_folders` normalizes the paths;
  `_sync_approved_path_roots` publishes them as `set_extra_read_roots` /
  `set_extra_write_roots` to the sandbox kernel; `_looks_like_absolute_host_path`
  treats them as in-scope.
- `system_shell`: `_path_is_authorized` / `_command_paths_are_authorized` allow
  benign commands whose absolute path tokens all resolve inside an authorized
  folder. Network / destructive / interpreter escapes are rejected first, so
  only benign commands reach the authorized-folder allowance.
