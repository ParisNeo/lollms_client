---
name: Lollms Sandbox and Resources
description: Configure code execution safely — sandbox module allowlist, timeouts, autonomy levels, confirm handlers, and VRAM/resource coordination.
author: ParisNeo
version: 1.0.0
category: lollms_client/security
tags: [lollms_client, sandbox, security, code-execution, timeouts, resources, vram]
visibility: loadable
modifiable: true
---

# Lollms Sandbox and Resources

**When to use this skill**
- The agent must execute code and you need to bound the blast radius.
- A snippet fails on an import for no obvious reason.
- Two local models are fighting over VRAM.

Verified against `docs/SANDBOX_MODULE_ALLOWLIST.md`,
`docs/execute_python_timeout_policy.md`, `docs/RESOURCE_COORDINATION.md`,
`docs/lcp_tool_resource_access.md` and the `LollmsClient` constructor.

---

## 1. Code execution is opt-in, three times over

| Flag / level | Default | Meaning |
|---|---|---|
| `enable_code_execution` | `False` | mount the execution tool at all |
| `auto_approve_python` | `False` | skip per-run confirmation |
| `allow_dynamic_tools` | `False` | artefacts may register as executable tools |
| `python_autonomy_level` | `"safe"` | how much freedom the sandbox grants |
| `shell_autonomy_level` | `"safe"` | same, for the shell tool |
| `confirm_handler` | `None` | callback invoked before a risky operation |

```python
def confirm(source: str, script_label: str, argv: list) -> tuple[str, str]:
    """Return (decision, note). decision is "allow" or "deny"."""
    print(f"{source}: {script_label} {argv}")
    return ("allow", "reviewed")

discussion.chat(
    "Compute the correlation between the two columns.",
    enable_code_execution=True,
    python_autonomy_level="safe",
    confirm_handler=confirm,
)
```

Leaving `auto_approve_python=False` while supplying a `confirm_handler` gives you
human-in-the-loop execution.

---

## 2. Sandbox invariants

The sandbox enforces workspace opacity, and the prompt teaches it explicitly:

1. **Relative paths only.** The workspace root is `.`. Never emit or echo
   absolute host paths (`C:\…`, `/home/…`, `/Users/…`).
2. **No `sys.path` surgery.** Import workspace siblings directly —
   `from helpers import f` — the CWD is the workspace root.
3. **Tracebacks are sanitised.** Host paths appear as `<host-path>`; do not try to
   reconstruct them.
4. **Imports come from an allowlist** — an unlisted module fails even if it is
   installed in your environment.

Two consequences that bite in practice:

- Inline `execute_python_code` is capped (~2000 characters). Larger programs go
  through `tool_create_and_execute_python_file` or a written file.
- A subprocess's stdout may be dropped; write results to a file and read them
  back rather than trusting captured stdout.

---

## 3. Timeouts

Execution is bounded by a timeout policy (`docs/execute_python_timeout_policy.md`).
Design tools to finish well inside it: stream to a file, checkpoint progress, and
make long work resumable instead of raising the ceiling.

---

## 4. Resource coordination

`LollmsClient` exposes a cooperative VRAM mode:

```python
client = LollmsClient(
    cooperative_vram_management=True,
    llm_binding_profiles={...},
    llm_model_profiles={...},
)
```

With it enabled the client unloads other modality backends before a generation
(`_cooperative_unload_except("llm")` and friends), so a local LLM and a local TTI
model do not both hold the GPU.

Useful companions:

```python
client.free_local_binding_resources()
client.ensure_model_loaded(client.llm)
client.has_vision_capability()
client.has_native_tools_capability()
client.has_video_capability()
```

Lazy profile switching already avoids loading more than the default model; the
cooperative mode is for the case where you deliberately mount several.

---

## 5. Tool resource access

A tool declares what it needs; `docs/lcp_tool_resource_access.md` defines how a
toolset acquires workspace paths, client handles and discussion context. In
practice a tool should:

- resolve paths relative to the CWD it was given,
- accept `tool_context` if it needs the workspace root,
- never reach outside the workspace to "find" a file.

---

## 6. Hardened recipe

```python
from lollms_client import LollmsClient, LollmsDiscussion

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
    cooperative_vram_management=True,
)
discussion = LollmsDiscussion(client, workspace_path="sandbox_ws")

result = discussion.chat(
    "Profile the CSV and write a summary.md.",
    enable_code_execution=True,
    python_autonomy_level="safe",
    auto_approve_python=False,
    allow_dynamic_tools=False,
    enable_computer_use=False,
    context_compression_threshold=0.90,
)
print(result["ai_message"].content)
```

---

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError` for an installed package | not on the sandbox allowlist | use an allowlisted module or precompute outside the sandbox |
| Snippet rejected as too large | ~2000-char inline cap | write a file and execute it |
| Subprocess output empty | known stdout capture limitation | write to a file, read it back |
| Deletion of sandbox files appears to no-op | deletion is restricted | truncate instead, or manage the file outside the sandbox |
| Absolute path appears in output | tool echoed an OS path | keep everything CWD-relative; the sanitizer replaces paths with `<host-path>` |
| OOM when generating images after a chat | two local models resident | `cooperative_vram_management=True` |
| Agent runs a destructive command | autonomy too permissive | keep `"safe"`, supply a `confirm_handler` |

## Deep References
Load these from the repository when you need exhaustive detail:
- `docs/SANDBOX_MODULE_ALLOWLIST.md` — permitted modules
- `docs/execute_python_timeout_policy.md` — timeout contract
- `docs/RESOURCE_COORDINATION.md` — VRAM/resource arbitration
- `docs/lcp_tool_resource_access.md` — how tools access workspace resources
- `docs/flags/enable_code_execution.md`, `docs/flags/auto_approve_python.md`
