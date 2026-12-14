# `enable_code_execution`

```python
enable_code_execution: bool = False
```

**Category**: Tools & Security

## What it does

Mounts the Python execution toolset: `tool_execute_python_code` (inline code,
max 2000 chars), `tool_execute_python_file` (runs an existing workspace script),
plus file-reading helpers (`tool_read_lines`, `tool_read_chars`,
`tool_grep_file`). **Security-sensitive — off by default.**

## What to expect

- Pair with `python_autonomy_level` (default `"safe"`), `python_family_permissions`,
  and a `confirm_handler` to control execution approval. (The old
  `auto_approve_python` boolean has been **removed** — see its migration stub.)
- `python_autonomy_level="full_access"` **deactivates the sandbox entirely** —
  the LLM gets unrestricted filesystem / network / process / `eval` access with
  no prompts. Use only in a trusted, disposable environment.
- `python_autonomy_level="strict"` **refuses all risky code outright** (network,
  process, filesystem, env, delete) — it BLOCKS rather than prompts, and
  `python_family_permissions` may only *deny* further, never auto-approve.
- In `"safe"` mode, supply `python_family_permissions` (a dict of
  family → `True`/`False` over `network`, `process`, `filesystem`, `env`,
  `delete`) to authorize or forbid operation families explicitly instead of
  being prompted. `True` runs silently, `False` hard-blocks; omitted families
  still prompt (unless a discussion-wide "always" grant already covers them).
  Without a dict the tool reverts to asking.

**Precedence**: `strict` (refuse all risky) > `full_access` (sandbox off) >
`safe` (per-family `python_family_permissions`).
- Execution runs with the discussion workspace as CWD.

## Recovering generated stuff

Scripts run with the working directory as CWD; any files they write are
auto-registered as artifacts by the workspace snapshot diffing
(`_sync_tool_artifacts`) — recovered via `discussion.artefacts` like any
artifact.

## Usage

```python
result = discussion.chat(
    "Run a script that computes fibonacci(30)",
    enable_code_execution=True,
)
```

## Related flags

- `auto_approve_python` — **removed** (breaking). Use an all-`True`
  `python_family_permissions` dict to silence prompts (sandbox stays on), or
  `python_autonomy_level="full_access"` to drop the sandbox. See
  [`auto_approve_python.md`](auto_approve_python.md) for the migration.
- `python_autonomy_level` (non-boolean) — autonomy tier
  (`"strict"` / `"safe"` / `"full_access"`). `"full_access"` turns the sandbox
  off completely.
- `python_family_permissions` (non-boolean dict) — explicit per-family
  allow/deny (`True`/`False`) that replaces the interactive prompt in
  `"safe"` / `"strict"` mode.