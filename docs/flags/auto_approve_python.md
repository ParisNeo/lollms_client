
# `auto_approve_python` — REMOVED

**Status**: ❌ **Removed (breaking change).**

The `auto_approve_python` boolean no longer exists. It was only ever shorthand
for "set every Python authorization family to `True`", so it has been replaced by
two explicit, orthogonal controls on `chat()`:

- `python_family_permissions` — the per-family **prompt** axis.
- `python_autonomy_level` — the **sandbox / decision** axis.

Passing `auto_approve_python` now raises / is ignored. Migrate as shown below.

## Migration

`auto_approve_python=True` was equivalent to silencing every prompt while **keeping
the sandbox on** (AST validation still ran). To reproduce that exactly:

```python
discussion.chat(
    task,
    enable_code_execution=True,
    python_family_permissions={
        "network": True,
        "process": True,
        "filesystem": True,
        "env": True,
        "delete": True,
    },
)
```

To instead **drop the sandbox entirely** (unrestricted filesystem / network /
process / `eval`, no validation, no prompts) — a strictly stronger grant — use:

```python
discussion.chat(
    task,
    enable_code_execution=True,
    python_autonomy_level="full_access",   # trusted, disposable host only
)
```

To go back to **asking on everything**, either omit the dict (default prompting)
or clamp down entirely:

```python
discussion.chat(task, python_family_permissions=None)   # default prompts
discussion.chat(task, python_autonomy_level="strict")   # refuse all risky ops
```

## The two axes (why one flag could never say enough)

| Axis | Parameter | Controls |
|------|-----------|----------|
| Sandbox / decision | `python_autonomy_level` | *Whether the sandbox runs, and how it decides to ask.* `"strict"` / `"safe"` / `"full_access"` |
| Per-family prompt policy | `python_family_permissions` | *Per operation family: silently allow, hard-block, or ask.* |

The ladder of freedom is `strict < safe(+family dict) < full_access`:

- **`"strict"`** refuses all risky operations outright; the family dict can only
  *deny*, never auto-approve.
- **`"safe"`** (default) consults `python_family_permissions`: `True` runs
  silently, `False` hard-blocks, an omitted family still prompts. `delete` and
  `env` are detected independently and always force a prompt unless explicitly
  declared.
- **`"full_access"`** deactivates the sandbox and ignores the family dict.

Canonical families: `network`, `process`, `filesystem`, `env`, `delete`.

## Related docs

- [`enable_code_execution.md`](enable_code_execution.md) — the flag you pair
  with these authorizations.
- `docs/CHAT_BOOLEAN_FLAGS.md` → *Python execution authorizations* section for
  the full ladder-of-power reference and copy-paste examples.
- `python_autonomy_level` — sandbox tier (`"strict"` / `"safe"` / `"full_access"`).
- `python_family_permissions` — explicit per-family allow/deny dict.

> **Note on I/O scope**: tool-side I/O (e.g. saving TTI outputs to the workspace)
> runs under the same permission scope as `python_family_permissions`. The
> dispatcher switches CWD to the discussion workspace before tool execution;
> returning workspace-relative paths keeps generated artefacts sandboxed.
