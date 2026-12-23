---
name: Lollms Artefacts and Workspace
description: Create and manage workspace files through artefact tags — types, visibility levels, versioning, patching, and the agentic custom-workspace mode.
author: ParisNeo
version: 1.0.0
category: lollms_client/conversation
tags: [lollms_client, artefacts, workspace, files, patching, versioning]
visibility: loadable
modifiable: true
---

# Lollms Artefacts and Workspace

**When to use this skill**
- The agent must write, edit, or read files inside a conversation.
- You need to control what the model can see (pinned / loaded / locked).
- Files are landing in the wrong place or being versioned unexpectedly.

Verified against `src/lollms_client/lollms_artefact/`, `CoreMixin`, and the
artefact dispatch paths of `ChatMixin.chat()`.

---

## 1. Artefacts are XML tags, not tools

```text
<artifact name="report.md" type="document">…</artifact>
<artifact name="app.py" type="code" language="python">…</artifact>
<artifact name="notes.md" type="note">…</artifact>
<artifact name="my-skill" type="skill" description="…" category="…">…</artifact>
```

- `type` selects the artefact family (`document`, `code`, `note`, `skill`, `image`).
- `language` drives syntax highlighting and the editor mode.
- `ephemeral="true"` marks a scratch artefact.

**Wrapping an artefact in a `<tool>` block is a mis-route.** The dispatcher
coerces it back into a real artefact write and tells the model to emit the tag
directly next time.

> Images are **not** created with `<artifact type="image">` — that only writes a
> text file with a `.png` name. Use `<generate_image>` / `<edit_image>`.

---

## 2. The two workspace modes

| Mode | Trigger | Layout |
|---|---|---|
| Managed (default) | no `workspace_path` | `./data_workspace/discussions/<id>/` with `workspace_data/`, `artefacts_metadata/`, `discussion.db` |
| Agentic (custom) | `workspace_path="…"` | that directory **is** the data root |

Agentic mode deliberately:

- disables artefact versioning (no `.versions/` snapshots, no `.lam` twins),
- skips the initial deep disk scan (a large repo would hang the UI),
- keeps bookkeeping in a **sibling** `<name>_artefacts/` folder so the user's
  tree stays byte-for-byte theirs,
- persists the path in `discussion_metadata["workspace_path"]` so a reload
  restores it.

```python
from lollms_client import LollmsClient, LollmsDiscussion

discussion = LollmsDiscussion(client, workspace_path="my_project")
print(discussion.get_workspace_path())       # the custom root
print(discussion.get_workspace_data_path())  # same root in agentic mode
```

Creation-time ingestion still runs (bounded to 2000 files in agentic mode) so a
new discussion over a populated workspace sees its files immediately.

---

## 3. Visibility levels

`ArtefactVisibility` controls what the model receives:

| Level | Effect |
|---|---|
| `PINNED` | always inlined in the prompt |
| `FULL` | fully loaded into context |
| `SINGLE_ROUND` | inlined for exactly the next round, then demoted |
| `TREE_LOCKED` / `TREE_UNLOCKABLE` | shown in the tree only, loadable via `<unlock_file>` |

```python
discussion.artefacts.set_visibility("report.md", ArtefactVisibility.FULL)
```

Loading on demand:

```text
<unlock_file>src/main.py</unlock_file>
```

Unlocking is a state change, not an answer: the loop injects the content and
gives the model a continuation round.

---

## 4. Reading and editing

Never rewrite a large file blindly. Use a SEARCH/REPLACE patch:

```text
<artifact name="app.py" type="code" language="python">
<<<<<<< SEARCH
def greet():
    print("hi")
=======
def greet(name: str) -> None:
    print(f"hi {name}")
>>>>>>> REPLACE
</artifact>
```

Rules the dispatcher enforces:

- an **empty body** is rejected (it would blank the file),
- a SEARCH block that does not match the current content fails with an explicit
  correction pointing at the loaded file contents,
- an empty *patch* body is reported distinctly from an empty *file* body.

### 4.1 Distinguishing patch vs. write-from-scratch (processing tag)

Every artefact write is wrapped in a system-generated `<processing type="artefact" ...>`
opener. When `enable_in_message_status` is on, the calling app can read these
attributes straight off the tag to know **how** the file is being written,
without parsing the body:

```xml
<processing type="artefact" title="app.py" artifact_type="code"
            language="python" operation="replace"
            is_patch="false" target_exists="true">
```

| Attribute | Values | Meaning |
| :--- | :--- | :--- |
| `operation` | `create` \| `replace` \| `patch` | `create` = new file from scratch; `replace` = full-body overwrite of an existing file; `patch` = Aider SEARCH/REPLACE edit. |
| `is_patch` | `true` \| `false` | Convenience boolean, `true` iff `operation == "patch"`. |
| `target_exists` | `true` \| `false` | Whether a file/artefact with this title already existed when the tag opened. |
| `artifact_type` | string | The declared artefact `type` (`code`, `document`, `note`, `skill`, …). |

The same keys (`operation`, `is_patch`, `target_exists`, `artifact_type`) are
also present in the `MSG_TYPE_ARTEFACT_BUILD_START` callback payload and the
`PROCESSING_TAG_MODE` / `MIXED_MODE` chunk events.

---


## 5. The artefact manager

`discussion.artefacts` is the `ArtefactManager`:

```python
discussion.artefacts.add(
    title="chart.png",
    artefact_type="image",
    content="…",
    active=True,
    visibility=ArtefactVisibility.FULL,
)
discussion.artefacts.build_artefacts_context_zone()   # the prompt zone
discussion.artefacts._get_all_raw()                    # raw records
discussion.sync_workspace_to_artefacts(enumerate_workspace=True)
```

`sync_workspace_to_artefacts()` walks the workspace and registers existing files
as artefacts. Without `enumerate_workspace=True` it is heal-only in agentic mode.

---

## 6. Turn output

`chat()` returns everything the turn produced:

```python
result = discussion.chat("Write util.py with a slugify function.")
for art in result["artefacts"]:
    print(art["title"], art.get("version"), art.get("visibility"))
```

---

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| "image" is a text file | used `<artifact type="image">` | use `<generate_image>` / `<edit_image>` |
| Patch "fails to apply" | SEARCH text does not match byte-for-byte | unlock the file first, copy the SEARCH block exactly |
| File blanked | empty artefact body | always include content or use a patch |
| Model re-reads a file it should see | visibility is `TREE_*` | set `FULL`, or emit `<unlock_file>` |
| `.artefacts_metadata/` polluting a repo | managed mode | pass `workspace_path` (agentic mode) |
| Whole repo scanned at startup | managed mode over a big tree | agentic mode skips the deep scan |
| Tool wrote a file the model cannot see | no artefact sync | the loop auto-registers tool-created files; check `result["artefacts"]` |

## Deep References
Load these from the repository when you need exhaustive detail:
- `src/lollms_client/lollms_artefact/README.md` — store, import/export, data files
- `docs/flags/enable_artefacts.md`, `docs/flags/auto_activate_artefacts.md`
- `docs/flags/forward_artefact_chunks.md`, `docs/flags/enable_in_message_status.md`
