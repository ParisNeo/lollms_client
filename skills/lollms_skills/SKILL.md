---
name: Lollms Skills System
description: Author and load SKILL.md skills — frontmatter contract, visibility tiers, references folders, and the SkillsManager tools an agent calls.
author: ParisNeo
version: 1.0.0
category: lollms_client/orchestration
tags: [lollms_client, skills, SKILL.md, visibility, skills_manager, prompt]
visibility: loadable
modifiable: true
---

# Lollms Skills System

**When to use this skill**
- You are writing or reviewing a `SKILL.md`.
- An agent must discover and load a skill on demand.
- A skill is not appearing, or is being injected when it should not be.

Verified against `lollms_personality/skill.py`, `skills_manager.py` and
`docs/SKILL_EDITOR_AGENT.md`.

---

## 1. File layout

A skill is a **folder**. The loader looks for `SKILL.md`:

```text
skills/
└── my_skill/
    ├── SKILL.md          # required
    ├── README.md         # optional, for humans
    ├── LICENSE.md        # optional
    ├── references/       # optional, load-on-demand deep docs
    │   └── detail.md
    └── scripts/          # optional, runnable helpers
```

The scanner descends one level: a directory **containing** `SKILL.md` is a
skill and is not descended into further. That makes `references/*.md` safe —
they are never mistaken for separate skills.

A loose `<name>.md` in the skills root is also accepted (excluding `README.md`).

The directory slug is indexed as an alias alongside the skill title, so
`load_skill("my_skill")` and `load_skill("My Skill")` both resolve.

---

## 2. The frontmatter contract

```yaml
---
name: My Skill
description: One sentence, under 200 characters, action-oriented.
author: ParisNeo
version: 1.0.0
category: lollms_client/conversation
tags: [lollms_client, chat, tools]
visibility: loadable
modifiable: true
required_tools: []
---
```

| Key | Required | Semantics |
|---|---|---|
| `name` (or `title`) | yes | display title and primary lookup key |
| `description` | yes | shown in the loadable list; keep it under ~190 chars |
| `category` | no | grouping label shown as `[category]` |
| `tags` | no | list, or a comma-separated string |
| `visibility` | no | `visible` \| `loadable` \| `searchable` (default `loadable`) |
| `always_visible: true` | no | legacy alias for `visibility: visible` |
| `modifiable` | **declare it** | absent ⇒ treated as read-only |
| `required_tools` (or `tools_required`) | no | skill is hidden unless those tools are active or loadable |

### `modifiable` matters

- `modifiable: true` → the file may be rewritten in place by the skill editor.
- `modifiable: false` → in-place writes are refused.
- **absent** → treated as **read-only**, and `SkillsManager` injects an explicit
  `modifiable: false` into the frontmatter on first load so the decision is
  durable. Only metadata is touched, never the body.

Declare it explicitly in every skill you author.

---

## 3. Visibility tiers

| Tier | Prompt cost | How the model gets it |
|---|---|---|
| `visible` | full body, always | it is already in ACTIVE SKILLS |
| `loadable` | name + description only | calls `tool_load_skill(title)` |
| `searchable` | nothing | calls `tool_search_skills(query)` then loads |

Budget guards apply to the visible tier: `max_visible_skills` and
`max_visible_tokens`. Visible skills that overflow are **demoted to loadable**
rather than dropped.

`required_tools` gating: if a declared tool is neither active nor loadable, the
skill is not offered at all. Use it to keep tool-dependent skills out of prompts
where their tools do not exist.

---

## 4. What the model sees

```text
=== ACTIVE SKILLS (Always Visible) ===
--- Skill: My Skill ---
Description: …
<full body>
--- End Skill: My Skill ---
=== END ACTIVE SKILLS ===

=== AVAILABLE SKILLS (Loadable on Demand) ===
There are 12 loadable skills. Use the `tool_load_skill` tool …
- **Other Skill** [category] (Read-Only): description…
=== END AVAILABLE SKILLS ===
```

Read-only skills are prefixed with an explicit READ-ONLY warning in both the
inline block and `load_skill()` output.

When the user's message matches a skill, the prompt additionally carries a
round-1 `RECOMMENDED SKILL` block naming it and instructing a `tool_load_skill`
call; from round 2 that block switches to an ACTIVE TASK SKILL directive telling
the model to stop loading and execute.

---

## 5. The skill tools

Built by `SkillsManager.build_skill_tools()`:

| Tool | Purpose |
|---|---|
| `tool_list_skills` | enumerate available skills |
| `tool_load_skill(title)` | inject a skill body into context |
| `tool_unload_skill` | free the slot |
| `tool_search_skills(query)` | search the searchable tier |
| `tool_create_skill` | create a new `SKILL.md` |
| `tool_update_skill` | rewrite in place (refused for read-only) |
| `tool_append_to_skill` | append a section |
| `tool_remove_skill` | delete a skill folder |

---

## 6. Authoring guidance that survives context limits

1. **Front-load the decision.** The first 5 lines tell the agent *when* to use
   the skill. If it is not obvious, the skill will be loaded too late.
2. **Keep the body a procedure, not a manual.** Move exhaustive detail into
   `references/*.md` and promise the exact paths in a final
   `## Deep References` section.
3. **Every code block must be runnable** — real imports, no placeholders.
4. **Name the exact API.** "Use the client to generate" is useless; name the
   method and its arguments.
5. **Include a pitfalls table.** Symptom → cause → fix is the highest-value
   section for an autonomous agent.
6. **Do not duplicate another skill.** Cross-reference by slug instead.

### Splitting a big topic

```text
lollms_lcp/
├── SKILL.md                    # ~250 lines: the decision path + core API
└── references/
    ├── 01_overview.md          # architecture
    ├── 02_toolset_authoring.md # how to write a toolset
    └── 03_library_catalog.md   # every shipped toolset
```

The SKILL.md stays loadable in one context window; the references are fetched
only if the task actually needs them.

---

## 7. Editing skills at runtime

Pass `enable_skill_editing=True` to `chat()` to mount the `skill_editor`
toolset, which exposes `tool_edit_skill_list / activate / read / patch /
rewrite / test / status / close`. It requires an LCP tools binding.

A skill can protect itself two ways:

- `modifiable: false` in the frontmatter, or
- `SKILL_LIBRARY_READONLY: true` in the frontmatter / `SKILL_LIBRARY_READONLY = True`
  in the body.

Both are re-checked at write time.

---

## 8. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Skill never listed | no `SKILL.md`, or frontmatter broken | verify the file starts with `---` and parses as YAML |
| Skill loaded too late to matter | vague opening lines | add an explicit "When to use this skill" block first |
| Skill silently ignored | `required_tools` unsatisfied | mount the tool, or drop the requirement |
| Visible skill truncated | visible budget exceeded | it was demoted to loadable — load it explicitly |
| `tool_update_skill` refuses | read-only (implicit default) | declare `modifiable: true` |
| `references/` files appear as skills | they were placed in the skills root, not inside a skill folder | move them under `<skill>/references/` |
| Skills never injected at all | the turn ran without a personality/skills manager | pass `personality=` or `enable_skills=True` |

## Deep References
Load these from the repository when you need exhaustive detail:
- `docs/SKILL_EDITOR_AGENT.md` — the skill-editing agent and its tool contract
- `docs/TOOL_AND_SKILL_DISCUSSIONS.md` — building a discussion *about* a skill
- `docs/flags/enable_skill_editing.md`, `docs/flags/enable_skills.md`
