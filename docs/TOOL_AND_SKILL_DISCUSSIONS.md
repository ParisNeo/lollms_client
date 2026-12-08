
# Discussions About a Tool or a Skill

A **workshop discussion** is a normal `LollmsDiscussion` whose *subject* is an LCP
toolset, a `SKILL.md` skill, or the skills that live in the workspace itself.

Once a subject is **autoloaded**, three things are true for every turn:

1. **It is a first-class artefact** — `type="tool"` / `type="skill"` at `FULL`
   visibility, so its source sits in the `=== ACTIVE ARTIFACTS ===` zone.
2. **It is bound to the LLM** — `chat()` mounts the sanctioned editor surface
   (`toolset_staging` for tools, `skill_editor` for skills) and admits the subject
   folder as an edit + test target. No per-turn flags to remember.
3. **Its current source is in the system prompt, re-read from disk every round** —
   an edit lands in the model's own context on the next round, with no reload.

The binding is persisted in `discussion_metadata["workshop_binding"]`, so a
session reload re-derives all of it.

---

## 1. Getting a client

Never hand-write binding parameters in a script. Read the environment
configuration — the same one the wizard writes (`~/.lollms/config.yaml` or a
project-local `.lollms_code/config.yaml`):

```python
from lollms_client import LollmsClient
from lollms_client.lollms_config_cli_env import get_client_from_env

lc: LollmsClient = get_client_from_env(create_tti=True)
```

`get_client_from_env()` resolves every modality from the effective config and
constructs the client for you. Pass `create_tti=True` (or `create_stt`,
`create_tts`, `create_rag`, …) only for the modalities you actually need — the
default is "do not create".

An application that needs its own configuration can pass it explicitly without
touching the global file:

```python
lc = get_client_from_env(
    conf_dict={"llm": {"binding_name": "ollama",
                       "binding_config": {"model_name": "qwen2.5-coder:7b"}}},
    create_tti=False,
)
```

> Run the configuration wizard once (`python -m lollms_client.lollms_config_cli_env`)
> and every script afterwards is three lines shorter.

---

## 2. Autoload — making a subject usable in one call

`autoload_toolset()` and `autoload_skill()` are the entry points. Each one binds
the subject *and* returns the arguments that make it callable this turn.

### 2.1 A toolset

```python
from pathlib import Path
from lollms_client.lollms_discussion import LollmsDiscussion

disc = LollmsDiscussion.create_new(
    lollms_client=lc,
    workspace_path=Path("workshop_csv_reader"),
    name="Fix the csv_reader toolset",
)

ts = disc.autoload_toolset("toolsets/csv_reader")
# ts["tool_paths"]     -> pass to chat(tools=[...]) to mount the library
# ts["staging_paths"]  -> folders that enable the staging editor (editable only)
# ts["entry_path"]     -> .../csv_reader/TOOLS.py
# ts["folder"]         -> .../csv_reader

disc.chat(
    "Read the staged TOOLS.py. Add a 10 MB size guard to tool_read_csv, then "
    "prove it with tool_stage_test on a small fixture.",
    tools=ts["tool_paths"],
)
```

`editable=False` binds the toolset for reading/testing but returns
`staging_paths == []`, so no editor surface is mounted.

### 2.2 A skill

```python
sk = disc.autoload_skill("skills/csv_inspector")
# sk["staged"]        -> False (the skill already lives in the workspace)
# sk["skill_title"]   -> title to use with tool_load_skill / the CRUD tools
# sk["staging_paths"] -> folders that enable the skill editor

disc.chat("Tighten the Steps section; keep every relative link valid.")
```

`visible=True` (the default) promotes the skill to the **ACTIVE SKILLS** region,
so its full body is in the prompt and the model can follow it without a
`tool_load_skill` round-trip.

### 2.3 A handbag skill (staged automatically)

A handbag is a **read-only bundle**, so `autoload_skill()` copies the folder into
`<workspace>/staged_skills/` first and sets `staged=True`:

```python
from lollms_client.lollms_personality.handbag import Handbag

handbag = Handbag("path/to/my_handbag")
sk = disc.autoload_skill("csv_inspector", handbag=handbag)
assert sk["staged"] is True          # work happens on the copy

...                                   # edit the staged copy

disc.commit_staged_skill(sk["name"])  # copies back, then DELETES the copy
```

---

## 3. Full example — editing a toolset

End to end: open the discussion, autoload, inspect, patch, test, verify.

```python
from pathlib import Path
from lollms_client.lollms_config_cli_env import get_client_from_env
from lollms_client.lollms_discussion import LollmsDiscussion

lc = get_client_from_env(create_tti=False)

disc = LollmsDiscussion.create_new(
    lollms_client=lc,
    workspace_path=Path("workshop_csv_reader"),
    name="csv_reader hardening",
)

# 1. Autoload — binds the toolset and returns chat()'s tools= argument.
ts = disc.autoload_toolset("toolsets/csv_reader")

# 2. Ask for the change. The subject's CURRENT source is already in the system
#    prompt, so the model does not waste rounds reading it.
result = disc.chat(
    """
    1. tool_stage_list_stageable() — confirm csv_reader is stageable.
    2. tool_stage_patch(...) — in tool_read_csv, reject any file whose size
       exceeds 10 MB with a clear error message. Keep the existing signature.
    3. tool_stage_test(tool_name="tool_read_csv", arguments_json='{"file_name": "big.csv"}')
       — prove the guard fires.
    4. tool_stage_test(tool_name="tool_read_csv", arguments_json='{"file_name": "small.csv"}')
       — prove the happy path still works.
    5. Report the diff. Do not unstage.
    """,
    tools=ts["tool_paths"],
)

# 3. The staged edit is already on disk. Sync the artefact view for the UI.
disc.refresh_workshop_artefacts()

# 4. The staged copy is the deliverable — commit it to the real toolset folder.
#    toolset_staging stages in place, so there is nothing to copy back; just
#    verify what the staging session wrote:
print("staged files:", disc.list_project_skills())      # project skills (if any)
print(disc.build_workshop_prompt_block()[:400])         # what the model sees
```

> **Toolsets stage in place.** Unlike a handbag skill, `toolset_staging` writes to
> the toolset folder itself, so there is no commit step. Review the diff and keep
> it, or `tool_stage_unstage()` to drop it.

### 3.1 Testing the edited toolset with a sub-agent

The orchestrator can spawn a worker to exercise the edit **without granting it
write access**. The worker inherits the workspace and the mounted toolset; the
conditioning is what forbids edits.

```python
disc.chat(
    """
    Spawn a sub-agent to test the csv_reader toolset you just changed.

    Call tool_spawn_sub_agent with:

      instruction:
        "You are testing a toolset. Use tool_read_csv on these files in the
         workspace: big.csv (must be REJECTED with a size error) and
         small.csv (must return rows). Report the exact result of each call
         and state whether the 10 MB guard works. Do not modify any file."

      personality_conditioning:
        "You are a READ-ONLY tester. You may CALL tools and read files.
         You must NEVER write, patch, stage, unstage or commit anything.
         You must NEVER use tool_stage_patch, tool_stage_rewrite,
         tool_edit_skill_patch or tool_edit_skill_rewrite, and you must not
         emit <artifact> tags. Your only output is a test report."

    Then read its report and tell me whether the guard holds.
    """,
    tools=ts["tool_paths"],
)
```

**Division of responsibility** — this is the rule the conditioning enforces:

| Actor | May call tools / read | May modify the subject |
|---|---|---|
| **Orchestrator** (this discussion) | ✅ | ✅ — the *only* writer |
| **Sub-agent** (spawned worker) | ✅ | ❌ — test only |

Sub-agents are governed by `enable_sub_agents`, `max_sub_agent_depth` and
`max_sub_agents_per_turn` on the app configuration.

---

## 4. Full example — editing a skill

### 4.1 A workspace skill

```python
disc = LollmsDiscussion.create_new(
    lollms_client=lc,
    workspace_path=Path("workshop_csv_inspector"),
    name="Improve the CSV Inspector skill",
)

sk = disc.autoload_skill("skills/csv_inspector")   # staged=False

disc.chat(
    """
    The skill body is in your prompt. Do this:
    1. tool_edit_skill_test() — confirm the current draft is valid.
    2. tool_edit_skill_patch(...) — in the Steps section, replace
       "Read the CSV file" with "Read the CSV file in streaming chunks".
    3. tool_edit_skill_test() — must still be valid.
    4. Report the final diff.
    """
)

disc.refresh_workshop_artefacts()
```

### 4.2 A handbag skill — the staged round-trip

```python
from lollms_client.lollms_personality.handbag import Handbag

handbag = Handbag("path/to/my_handbag")

disc = LollmsDiscussion.create_new(
    lollms_client=lc,
    workspace_path=Path("workshop_handbag_skill"),
    name="Harden a handbag skill",
)

# Copies the whole folder (SKILL.md + references/ + scripts/) into
# <workspace>/staged_skills/csv_inspector/ — the handbag is untouched.
sk = disc.autoload_skill("csv_inspector", handbag=handbag)
assert sk["staged"] is True

disc.chat(
    """
    Work on the STAGED copy only.
    1. In SKILL.md, add a "Guardrails" section: never modify the source CSV,
       always stream files over 10 MB.
    2. references/limits.md says 10 MB — update it to 25 MB.
    3. Keep every relative link in the body valid.
    4. Re-read your edit from disk and quote it back.
    """
)

# Your work is in <workspace>/staged_skills/csv_inspector/.
# Copy it back over the handbag AND delete the staged copy in one call:
disc.commit_staged_skill(sk["name"])

# ...or throw the work away, leaving the handbag untouched:
# disc.discard_staged_skill(sk["name"])
```

**Why the copy?** A handbag is a read-only resource bundle. Editing it in place
would corrupt a shared, versioned artefact. Staging gives you a normal workspace
folder with ordinary file semantics, and `commit_staged_skill()` is the single
explicit moment where the handbag changes.

### 4.3 Does the skill tolerate modification?

A skill declaring `modifiable: false` — or omitting the key, which is the safe
default — **refuses** staging, because staging is a write workflow:

```python
disc.autoload_skill("locked_skill", handbag=handbag)
# PermissionError: Skill 'locked_skill' declares `modifiable: false` ...
```

If you know what you are doing, force it. Write access is granted **in the copy
only**; the origin's frontmatter is never touched:

```python
sk = disc.autoload_skill("locked_skill", handbag=handbag, force=True)
sk["was_modifiable"]   # False — recorded so you can see it was forced
```

### 4.4 Testing the edited skill with a sub-agent

```python
disc.chat(
    """
    Spawn a sub-agent that follows the skill you just edited, on real data.

    Call tool_spawn_sub_agent with:

      instruction:
        "Load the skill 'csv_inspector' and follow its Steps exactly on
         workspace/sales.csv. Report the structure you found. If the skill
         tells you to consult references/, read them."

      personality_conditioning:
        "You are a READ-ONLY skill tester. Follow the skill's methodology and
         report what happened. You must NEVER edit, patch, stage or commit
         anything — no tool_edit_skill_*, no <artifact> tags."

    Then summarise whether the edited Steps were followable and correct.
    """
)
```

If the sub-agent gets confused, the methodology is unclear — that is the signal
to fix the skill, not the sub-agent.

---

## 5. Skill attachments — `references/` and `scripts/`

A skill folder may ship helpers beside `SKILL.md`:

```text
skills/csv_inspector/
├── SKILL.md
├── references/
│   ├── limits.md          # documentation the body links to
│   └── csv_dialects.md
└── scripts/
    └── profile_csv.py     # a callable helper
```

Both directories are discovered **recursively** and become first-class:

| Aspect | Behaviour |
|---|---|
| **Prompt** | The `ATTACHED FILES` section lists each reference with the exact read tag (`<unlock_file>` / `tool_read_lines`) and each script with the exact run tool (`tool_execute_python_file` for `.py`, the shell tool for `.sh`/`.ps1`). |
| **Artefacts** | Registered at `TREE_UNLOCKABLE` (in the tree, loaded on demand → no prompt inflation), mirrored at `physical_path = <name>/references/…`. Scripts get `type="code"` + a language hint. |
| **Link hygiene** | The prompt states that renaming or deleting an attachment must be reflected in the body in the SAME edit, and that new attachments belong under `references/` or `scripts/`. |

Files over 200 000 bytes are listed but not inlined (read them in a line window);
up to 40 attachments are inventoried.

---

## 6. Automatic refresh

At the head of **every round**, `chat()` stats the tracked files and compares
fingerprints:

- the bound subject's entry point (plus `references/` / `scripts/` for a skill);
- every project skill's `SKILL.md` and its attachments.

If any mtime or size changed, the skills index reloads, artefacts re-sync from
disk, and both prompt regions are re-rendered **before** the round's prompt is
built. Any writer is detected:

| Writer | Detected |
|---|---|
| `tool_update_skill` / `tool_append_to_skill` | ✅ |
| `tool_stage_patch` / `tool_stage_rewrite` | ✅ |
| `tool_edit_skill_patch` / `tool_edit_skill_rewrite` | ✅ |
| An `<artifact>` write to `TOOLS.py`, `SKILL.md`, a reference or a script | ✅ |
| An external editor / another process / a git checkout | ✅ |

One `stat()` per tracked file; a no-op when nothing changed. Outside `chat()`:

```python
if disc.refresh_workshop_state():
    print("sources changed — skills reloaded, artefacts re-synced")
```

### Prompt-region composition

Both regions are delimiter-owned (`=== BOUND WORKSHOP SUBJECT … ===`,
`=== PROJECT SKILLS (WORKSPACE-LOCAL) … ===`). `apply_workshop_prompt_regions()`
strips any previous copy before appending the fresh one, so repeated application
never stacks duplicates — that is what makes the per-round rebuild safe.

---

## 7. Project skills — skills that live in the workspace

A **project skill** is a skill stored at `<workspace>/skills/<slug>/SKILL.md`. It
needs no handbag and no personality: the discussion owns a `SkillsManager` over
that folder and `chat()` mounts its CRUD tools automatically.

```python
disc.create_project_skill(
    title="csv_inspector",
    content="# CSV Inspector\n\n## Steps\n1. Read the CSV file.\n",
    description="Inspect a CSV file and report its structure.",
    category="data",
)
disc.update_project_skill("csv_inspector", "# CSV Inspector\n\n## Steps\n1. Stream it.\n")
disc.append_project_skill("csv_inspector", "## Notes\nNever mutate the source.\n")
disc.remove_project_skill("csv_inspector")
```

The LLM gets the same operations as `tool_create_skill`, `tool_update_skill`,
`tool_append_to_skill`, `tool_remove_skill` (plus `tool_list_skills`,
`tool_load_skill`, `tool_unload_skill`), so an agent can author skills
mid-conversation.

New skills are written with `visibility: loadable` and are *promoted* to
`visible` by `autoload_skill(visible=True)` — that promotion is what puts the
body in the prompt.

The read/write contract is enforced by frontmatter: `modifiable: false` (or an
absent key) refuses every in-place write. `update_project_skill` /
`remove_project_skill` return `None` / `False`; the tools return
`{"success": false, "error": "... READ-ONLY ..."}`.

---

## 8. API reference

### Autoload

| Method | Returns | Notes |
|---|---|---|
| `autoload_toolset(ref, *, editable=True)` | `dict` | Binds + returns `tool_paths`, `staging_paths`, `entry_path`, `folder`. |
| `autoload_skill(ref, *, handbag=None, editable=True, visible=True, force=False)` | `dict` | Binds in place, or stages a handbag copy first. Returns `staged`, `skill_title`, `staging_paths`. |

### Binding

| Method | Returns | Notes |
|---|---|---|
| `bind_toolset(path, *, editable=True, seed_artefacts=True)` | `dict` | Resolve + persist + seed. |
| `bind_skill(path, *, editable=True, seed_artefacts=True)` | `dict` | Same, for skills. |
| `unbind_workshop()` | `bool` | `True` when a binding was cleared. |
| `get_workshop_binding()` | `dict \| None` | Fault-tolerant read. |
| `seed_workshop_artefacts()` / `refresh_workshop_artefacts()` | `list[str]` | Artefact sync. |
| `workshop_turn_kwargs()` / `build_workshop_prompt_block()` | `dict` / `str` | Consumed by `chat()`. |
| `apply_workshop_prompt_regions(base_prompt)` | `str` | Idempotent region rebuild. |
| `refresh_workshop_state()` | `bool` | `True` when disk content changed. |

### Staged handbag skills

| Method | Returns | Notes |
|---|---|---|
| `stage_handbag_skill(ref, *, handbag=None, force=False)` | `dict` | Copies the whole folder to `<workspace>/staged_skills/<slug>/`. |
| `commit_staged_skill(slug)` | `dict` | Replaces the origin folder, then deletes the copy. |
| `discard_staged_skill(slug)` | `bool` | Drops the copy; origin untouched. |
| `list_staged_skills()` | `list[dict]` | Each entry carries a `missing` drift flag. |
| `get_staged_skills_root()` | `Path \| None` | `<workspace>/staged_skills`. |

### Project skills

| Method | Returns | Notes |
|---|---|---|
| `get_project_skills_manager()` | `SkillsManager \| None` | Scans `<workspace>/skills` + `<workspace>/staged_skills`. |
| `list_project_skills()` | `list[dict]` | Each entry carries `references` and `scripts`. |
| `create/update/append/remove_project_skill(...)` | `Skill \| None` / `bool` | `None`/`False` when read-only. |

### Module-level

| Symbol | Purpose |
|---|---|
| `resolve_toolset_subject(path)` / `resolve_skill_subject(path)` | Path → subject descriptor. |
| `iter_skill_attachments(folder, entry_path)` | Inventory `references/**` + `scripts/**`. |
| `build_bound_prompt_block(disc)` / `project_skills_prompt_block(disc)` | Prompt regions. |
| `binding_turn_kwargs(disc)` | `chat()` flags from the binding. |
| `apply_workshop_regions(base_prompt, disc)` | Strip + re-append both regions. |
| `workshop_disk_signature(disc)` / `refresh_workshop_state(disc)` | Change detection. |
| `stage_handbag_skill(disc, ref, ...)` / `commit_staged_skill(disc, slug)` / `discard_staged_skill(disc, slug)` / `list_staged_skills(disc)` | Staging. |
| `autoload_toolset(disc, ref, ...)` / `autoload_skill(disc, ref, ...)` | One-call autoload. |
| `WORKSHOP_PROMPT_BEGIN/END`, `PROJECT_SKILLS_PROMPT_BEGIN/END`, `STAGED_SKILLS_METADATA_KEY` | Constants. |

### Enforcement summary

| Subject | Edit surface | Writers forbidden |
|---|---|---|
| Toolset | `tool_stage_patch`, `tool_stage_rewrite` | `execute_python`, `<artifact>`, file tools |
| Skill | `tool_edit_skill_patch`, `tool_edit_skill_rewrite` | `<artifact>`, file tools |
| Project skill (bulk) | `tool_update_skill`, `tool_append_to_skill` | — |

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ValueError: ... is not a toolset` | The folder has neither `TOOLS.py` nor `<folder>.py`. | Use the canonical `<name>/TOOLS.py` layout. |
| `ValueError: ... holds N skills` | You pointed at a skills root with several skills. | Pass the specific skill folder. |
| `FileNotFoundError: Could not resolve handbag skill` | The ref matched no path, title, or slug. | Pass the skill folder or `SKILL.md`. |
| The agent cannot edit the toolset | No LCP tools binding on the client. | Build the client with a tools binding (see `get_client_from_env`). |
| `stage_handbag_skill` raises `PermissionError` | The origin declares `modifiable: false` or omits it. | `force=True`, or set `modifiable: true` at the source. |
| The handbag is unchanged after editing | The staged copy was edited but never committed. | `disc.commit_staged_skill(slug)` — editing the copy alone writes nothing back. |
| The prompt region is empty | Unbound discussion, or `entry_path` vanished (a MISSING notice is rendered instead). | `disc.get_workshop_binding()`. |
| `commit_staged_skill` raises "Staged copy is missing" | The staged folder was deleted out-of-band. | `discard_staged_skill(slug)`, then re-stage. |
| A promoted skill is still not in the prompt | The manager is not in `mixed` mode, so tiers are clamped. | Use `disc.get_project_skills_manager()` (built `mixed`). |
| Warning: workspace mirror diverges from origin | An `<artifact>` write hit `<name>/references/…`. | Stage the skill, edit the copy, commit. |
| The sub-agent edited something | Its conditioning did not forbid writes. | Put the READ-ONLY clause in `personality_conditioning`. |
