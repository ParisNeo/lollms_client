---
name: Authoring LCP Toolsets
description: Write and edit an LCP toolset — TOOLS.py conventions, description.yaml, sandbox rules, staging edits, and the tool_maker/skill_maker agents.
author: ParisNeo
version: 1.0.0
category: lollms_client/tools
tags: [lollms_client, toolset, TOOLS.py, authoring, staging, sandbox, tool_maker]
visibility: loadable
modifiable: true
---

# Authoring LCP Toolsets

**When to use this skill**
- You are creating a new toolset or fixing an existing one.
- A tool crashes, returns the wrong shape, or is never admitted.
- You need the agent to edit a toolset inside a turn.

Verified against `tools_bindings/lcp/tool_layout.py`,
`default_tools/toolset_staging/`, `default_tools/tool_maker/` and
`docs/lcp/10_TOOLSET_AUTHORING_GUIDE.md`.

---

## 1. Folder layout

```text
my_toolset/
├── TOOLS.py            # required: the tool_* functions
└── description.yaml    # recommended: metadata + declared parameters
```

A toolset must be a **folder** to be editable by the staging editor
(`<name>/TOOLS.py`). Single-file toolsets are runnable but not stage-editable.

```text
default_tools/
└── unit_converter/
    ├── description.yaml
    └── TOOLS.py
```

---

## 2. TOOLS.py conventions

```python
"""Unit conversion helpers."""
from __future__ import annotations


def tool_convert_units(value: float, from_unit: str, to_unit: str) -> dict:
    """Convert a numeric value between two units.

    Parameters
    ----------
    value : float
        The quantity to convert.
    from_unit : str
        Source unit symbol, e.g. "km".
    to_unit : str
        Target unit symbol, e.g. "mi".
    """
    factors = {("km", "mi"): 0.621371, ("mi", "km"): 1.609344}
    key = (from_unit.lower(), to_unit.lower())
    if key not in factors:
        return {"success": False, "error": f"unsupported conversion {from_unit}->{to_unit}"}
    return {"success": True, "output": str(value * factors[key])}
```

Hard requirements the loader enforces:

- the module must contain **at least one top-level `def tool_*`**,
- the module must `ast.parse` cleanly (the staging editor validates before disk),
- each tool returns a **dict**; use `{"success": True, "output": ...}` or
  `{"success": False, "error": ...}`,
- docstrings are the tool description the model reads — write them for a model,
  not for a linter.

### Optional injected parameters

```python
def tool_process_dataset(file_name: str, tool_context=None) -> dict:
    workspace = tool_context.workspace_path if tool_context else None
    ...
    return {"success": True, "output": "ok"}
```

Declare `tool_context`, `discussion_instance` or `lollms_client_instance` only if
you use them — they are injected when declared (or when the signature has
`**kwargs`). Undeclared extra parameters are dropped with a warning.

### Returning files

Return created paths so the loop registers them as artefacts:

```python
return {"success": True, "output": "wrote report.md", "plot_filename": "report.png"}
```

`plot_filename` is special-cased: the model is told the exact real filename and
must not hallucinate a different one.

---

## 3. description.yaml

```yaml
title: Unit Converter
author: ParisNeo
description: >
  Convert numeric quantities between units.
tools:
  - name: tool_convert_units
    description: Convert a numeric value between two units.
    parameters:
      - name: value
        type: float
        description: The quantity to convert.
        mandatory: true
      - name: from_unit
        type: str
        description: Source unit symbol.
        mandatory: true
      - name: to_unit
        type: str
        description: Target unit symbol.
        mandatory: true
```

The file is metadata: `title`, `description`, optional `commands` (UI panels and
one-click templates) and the declared parameter list. It is the source of truth
for what a human sees; `TOOLS.py` is the source of truth for what runs.

---

## 4. Sandbox rules inside tools

Tools that execute code are subject to the sandbox policy:

- the working directory **is** the workspace — use relative paths,
- never reference absolute host paths in parameters, code or output,
- imports are restricted to the allowlist,
- execution has a timeout policy.

```python
# correct
open("data.csv", encoding="utf-8")

# wrong — leaks a host path and breaks sandbox opacity
open(r"C:\Users\me\project\data.csv", encoding="utf-8")
```

See `docs/SANDBOX_MODULE_ALLOWLIST.md` and
`docs/execute_python_timeout_policy.md`.

---

## 5. Editing a toolset inside a turn

```python
discussion.chat(
    "Fix the off-by-one in tool_convert_units.",
    enable_toolset_editing=True,
    toolset_editing_paths=["tools/"],       # extra folders beyond the workspace
)
```

That mounts `toolset_staging` and admits exactly the `tool_stage_*` family:

| Tool | Purpose |
|---|---|
| `tool_stage_list_stageable()` | enumerate candidates (carries `source` + `diagnosis`) |
| `tool_stage(name=...)` | stage **one** toolset (single focus slot) |
| `tool_stage_patch(patches=...)` | atomic Aider SEARCH/REPLACE edits |
| `tool_stage_rewrite(new_source=...)` | full-file replacement |
| `tool_stage_test(tool_name=..., arguments_json=...)` | run the edited tool |
| `tool_stage_unstage()` | release the focus slot |

Once staged, the current `TOOLS.py` appears in the prompt — the agent edits it
without a separate read call. Both write tools validate with `ast.parse` **and**
require a `def tool_*`, so a broken source never reaches disk.

**Forbidden writers**: `execute_python*`, SQL/data tools, `tool_write_file` and
`<artifact>` tags. The only sanctioned writers are `tool_stage_patch` and
`tool_stage_rewrite`.

---

## 6. Generating a toolset automatically

`tool_maker` (default flags: manipulation tools only) creates toolsets; the
act-phase tools `tool_run_test_agent` and `tool_commit_toolset` require
`enable_toolsmith=True`. `skill_maker` mirrors it for skills with
`enable_skillmaker=True`.

```python
discussion.chat(
    "Create a toolset that converts CSV to Parquet.",
    enable_toolsmith=True,
)
```

`toolset_editor` is the separate, older editor agent (see
`docs/TOOL_EDITOR_AGENT.md`).

---

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Toolset loads but exposes nothing | no top-level `def tool_*` | rename the functions with the `tool_` prefix |
| `ast.parse` error on save | syntax error in the patch | the editor rejects it — fix the patch, the file is untouched |
| Edits made but the model keeps the old behaviour | toolset not restaged | the staged region refreshes each round; do not re-stage just to see it |
| Tool writes outside the workspace | absolute path in the code | use CWD-relative paths |
| Tool result ignored | returned a non-dict | always return a dict with `success` |
| Model invents a filename | the tool returned a file without `plot_filename` | return the real name |
| `0 tool specs` for an office-like family | session flag gate closed | deliver the flag (see `lollms_lcp`) |
| Two toolsets edited at once | the staging slot is single-focus | stage → edit → test → unstage, one at a time |

## Deep References
Load these from the repository when you need exhaustive detail:
- `docs/lcp/10_TOOLSET_AUTHORING_GUIDE.md` — the authoritative authoring guide
- `docs/TOOL_EDITOR_AGENT.md` — the toolset editor agent
- `docs/TOOLSET_STAGING_AND_SANDBOX.md` — staging lifecycle and sandboxing
- `docs/CHAT_TOOLSET_EDITING.md`, `docs/flags/enable_toolset_editing.md`
