
# Discussion-Scoped Restriction Defaults

`lollms_client` lets a caller tolerates some behaviours for a single
discussion by passing an optional `restriction_defaults` map to
`LollmsClient.chat(...)`. The map declares, **per restriction family**, the
default status that applies: `"allow"`, `"ask"`, or `"deny"`.

This is fully optional and backward compatible: if the argument is omitted
(or `None` / `{}`), the library behaves exactly as before — every risky
operation prompts the operator (legacy behaviour).

## Quick Example

```python
client.chat(
    "Run this analysis",
    # Tolerate network + filesystem for THIS discussion only.
    restriction_defaults={
        "network": "allow",
        "filesystem": "allow",
        "subprocess": "deny",
    },
    autonomy_level="safe",
)
```

## Restriction Families

| Family       | Triggered by (examples)                              |
|--------------|------------------------------------------------------|
| `network`    | `import socket`, `requests`, outbound HTTP           |
| `subprocess` | `subprocess`, `os.system`, `os.popen`                |
| `filesystem` | absolute host paths, writes outside the workspace    |
| `env`        | `os.environ[...] = ...`, `os.putenv`                 |
| `delete`     | `os.remove`, `shutil.rmtree`, deletion operations    |

> Families are detected by the `execute_python` tool's risk classifier. The map
> is matched against the families present in the snippet being executed.

## Status Semantics

Each family may be set to one of three statuses:

- **`"allow"`** — snippets whose *only* risk families are all `allow` run
  without a prompt, exactly as if the operator had pre-approved those
  categories for the discussion. (An unlisted / not-`allow` family in the same
  snippet still prompts.)
- **`"ask"`** — the default: the operator is prompted when that family is
  present (behaves like legacy).
- **`"deny"`** — a hard block: execution is rejected **without a prompt** when
  a denied family is present. An explicit error is returned:
  `BLOCKED BY DISCUSSION RESTRICTION POLICY: <families>`.

Unknown family names or invalid statuses are silently ignored.

## Interaction With Autonomy

`restriction_defaults` is independent of `autonomy_level`:

- `autonomy_level="full_access"` bypasses **all** prompting *and* the
  `"deny"` policy (full access means the operator has already accepted the
  risk for the session).
- `autonomy_level="safe"` / `"strict"` honour `restriction_defaults`:
  `allow` skips the prompt, `ask` prompts, `deny` blocks.

## How It Flows

```
chat(restriction_defaults={...})
  └─ _mixin_chat: builds host_tool_configs["execute_python"]["restriction_defaults"]
       └─ LCP _apply_host_config_to_module -> init_tools_library(config)
            └─ execute_python: set_restriction_defaults(config["restriction_defaults"])
                 └─ _is_category_approved  (honours "allow")
                 └─ _denied_families       (honours "deny")
```

The map is applied on **every** execution path (fresh module load and cache
hit), so it is consistent for the whole discussion.

## Clearing

Pass `restriction_defaults=None` or `{}` to reset to legacy prompting.

## Related

- Full-access mode (`autonomy_level="full_access"`) never prompts for
  code execution and bypasses the `deny` policy.
- Category-scoped "Always allow" approvals granted interactively via the GUI
  compose with these defaults (both are unions of allowed families).
