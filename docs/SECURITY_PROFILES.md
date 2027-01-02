
# Security Profiles — declarative capabilities for agents

A **security profile** answers *"what does this kind of agent legitimately need
to do?"* once, up front — instead of prompting the user on every tool call.
It is a plain dict matching the `CapabilityFlags` keys, so it plugs straight
into a personality.

```python
from lollms_client import LollmsPersonality
from lollms_client import get_security_profile

persona = LollmsPersonality.from_handbag(
    "my_handbag",
    lollms_client=client,
    workspace_path="./project",
    capabilities=get_security_profile("coder"),
)
```

On an existing personality:

```python
from lollms_client import apply_security_profile

apply_security_profile(persona, "coder")
```

```python
from lollms_client import list_security_profiles
print(list_security_profiles())
# ['coder', 'minimal', 'ops', 'researcher', 'researcher_exec', 'text_writer', 'unrestricted']
```

`get_security_profile(name)` returns a **copy** — tweak individual keys after
fetching it if a task needs one extra capability:

```python
profile = get_security_profile("coder")
profile["enable_external_file_access"] = True   # only for this one agent
```

An unknown name raises `KeyError` listing every valid profile.

---

## The profiles

Every profile sets **all 20** keys; anything not listed below is `False`
(sub-agents stay on, skill loading stays on, workspace tools stay on, because
those are the safe defaults).

### `coder`

What a coding agent legitimately needs: scouting the workspace, writing code,
building, running, inspecting logs / UI output, patching, testing, verifying.

| capability | value |
|---|---|
| `enable_code_execution` | **on** — run scripts, compilers, tests |
| `enable_networking` | **on** — package fetches (`cargo`, `npm`, `pip`) |
| `enable_workspace_tools` | on — read/write/list inside the workspace |
| `enable_skill_creation` | on — write project skills |
| `enable_image_generation` / `enable_image_editing` | on — screenshots / diagrams |
| `enable_external_file_access` | **off** — no reaching outside the workspace |
| `enable_computer_use` / `allow_computer_use` | **off** |
| `enable_tts`, `enable_stt`, `enable_ttm`, `enable_ttv`, `enable_connection` | off |

### `text_writer`

Producing and editing text. **No execution, no networking.**

| capability | value |
|---|---|
| `enable_code_execution` | **off** |
| `enable_networking` | **off** |
| `enable_workspace_tools` | on — read/write documents in the workspace |
| `enable_skill_creation` | on |
| everything else | off |

### `researcher`

Reading sources, querying the web, synthesising — no code execution.

| capability | value |
|---|---|
| `enable_networking` | **on** |
| `enable_code_execution` | **off** |
| `enable_workspace_tools` | on |
| everything else | off |

### `researcher_exec`

The researcher that may also run code (data analysis, notebook-style work).

| capability | value |
|---|---|
| `enable_networking` | **on** |
| `enable_code_execution` | **on** |
| everything else | off |

### `ops`

Operates machines and services: execution, networking, desktop automation.

| capability | value |
|---|---|
| `enable_code_execution` | **on** |
| `enable_networking` | **on** |
| `allow_computer_use` / `enable_computer_use` | **on** |
| `enable_skill_creation` | on |
| `enable_external_file_access` | **off** (the host may enable it) |

### `minimal`

The safest profile: read and answer, nothing more.

| capability | value |
|---|---|
| every dangerous capability | **off** |
| `enable_workspace_tools` | on (always safe) |
| `enable_skill_loading` | on |

### `unrestricted`

Everything on — for a trusted, already-sandboxed context only. `enable_external_file_access`,
all multimedia toggles, computer use, model switching, larger sub-agent limits.

---

## The keys

A profile dict carries the `CapabilityFlags` keys:

| key | meaning |
|---|---|
| `enable_code_execution` | run shells / python / subprocesses |
| `enable_external_file_access` | read/write files **outside** the workspace |
| `enable_networking` | internet / network tools |
| `enable_image_generation`, `enable_image_editing` | image modality |
| `enable_tts`, `enable_stt`, `enable_ttm`, `enable_ttv` | speech / music / video |
| `enable_connection` | send messages through a connection binding |
| `allow_computer_use`, `enable_computer_use` | desktop / UI automation |
| `enable_sub_agents`, `max_sub_agent_depth`, `max_sub_agents_per_turn` | sub-agent spawning |
| `enable_model_switching` | switch the active model |
| `enable_skill_creation`, `enable_skill_loading`, `skills_mode` | skill system |
| `enable_workspace_tools` | the always-safe workspace read/write/list tools |

---

## Using a profile in an app

```python
from lollms_client import LollmsPersonality, get_security_profile

def build_agent(client, kind: str, workspace: str):
    """Build an agent whose capabilities match what `kind` of work needs."""
    return LollmsPersonality.from_handbag(
        f"handbags/{kind}",
        lollms_client=client,
        workspace_path=workspace,
        capabilities=get_security_profile(kind),   # coder | text_writer | researcher | …
    )
```

The coding agent (`lollms-code`) uses the `coder` profile — it scouts, writes,
builds, runs and tests inside its workspace, and nothing outside it.

---

## Package installs

The `coder` profile allows installing packages (cargo/crates, uv/pip,
npm/node, C/C++ tooling). Installs run inside the sandbox and are subject
to the same confirmation seam as any other shell command; prefer pinned
versions in the project's manifests so a hijacked release is never adopted.

---

**See also:** [`CHAT_BOOLEAN_FLAGS.md`](./CHAT_BOOLEAN_FLAGS.md) ·
[`TOOLSET_STAGING_AND_SANDBOX.md`](./TOOLSET_STAGING_AND_SANDBOX.md) ·
[`SANDBOX_MODULE_ALLOWLIST.md`](./SANDBOX_MODULE_ALLOWLIST.md)
