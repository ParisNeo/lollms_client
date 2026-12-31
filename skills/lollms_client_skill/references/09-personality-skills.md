
# 09 — Personalities, handbags and the skills system

## Handbag — the persona folder

A **handbag** is a directory that fully describes a persona:

```
my_handbag/
├── handbag.yaml        # manifest: name, model, tools, rag, flags
├── SOUL.md             # the persona's identity and instructions
├── tools/              # LCP toolsets (each folder with TOOLS.py)
├── skills/             # SKILL.md skills (flat layout)
└── rag/                # knowledge bases
```

```python
from lollms_client import Handbag, LollmsPersonality

personality = LollmsPersonality.from_handbag(client, "my_handbag")
```

Register extra knowledge bases and skills programmatically:

```python
handbag = Handbag("my_handbag")
handbag.register_skills_dir("skills")
```

## `LollmsPersonality`

A personality wraps a discussion + handbag + tools + skills + memory.

```python
personality = LollmsPersonality.from_handbag(client, "my_handbag", extra_rag=["docs/"])
res = personality.chat("What do you know about this project?")
```

Key capabilities:

- `CapabilityFlags` — what this persona may do (tools, memory, artefacts).
- `Agent`, `AgentRole` — multi-role agents inside a personality.
- `ModelSwitcher` — switch the model mid-session.
- `BindingToolsBuilder`, `ToolsManager` — tool admission and execution.
- `SubAgentSpawner` — spawn sub-agents (see `11-agentic-and-workflows.md`).

## The skills system (`SkillsManager`)

A **skill** is a `SKILL.md` file with YAML frontmatter plus a Markdown body. It
teaches the agent a methodology.

### Frontmatter contract

```yaml
---
name: Human Readable Title
description: One action-oriented sentence, under 200 characters.
author: ParisNeo
version: 1.0.0
category: lollms_client/…
tags: [lollms_client, …]
visibility: loadable      # visible | loadable | searchable
modifiable: true          # absent ⇒ treated as read-only
---
```

### Visibility tiers

| Tier | Behaviour |
|---|---|
| `visible` | body is embedded in the prompt immediately |
| `loadable` | agent sees name + description; loads with `tool_load_skill` |
| `searchable` | hidden until `tool_search_skills` finds it |

Keep `visible` for at most a couple of small foundation skills — everything else
should be `loadable`.

### Layout rule (critical)

`SkillsManager._scan_directory` reads **only direct children** of the skills
root. Skills are flat:

```
skills/
├── my_skill/SKILL.md
└── other_skill/SKILL.md
```

Do **not** nest skills into category folders — use the `category` frontmatter
field for grouping instead.

### References inside a skill

A skill may ship a `references/` folder of deep documentation:

```
skills/my_skill/
├── SKILL.md
└── references/
    ├── 00-overview.md
    └── 01-details.md
```

`SkillsManager` exposes it automatically:

- `list_skill_references(title)` → `[{"path": "00-overview.md", "size": 1234}]`
- `read_skill_reference(title, path)` → `{"content": …, "truncated": bool}`
- tools: `tool_list_skill_references` / `tool_read_skill_reference`

Path confinement is enforced (no `..`, no absolute escape). Content is truncated
at `SkillsManager.MAX_REFERENCE_CHARS` with an explicit marker.

### Wiring `SkillsManager` in your app

```python
from lollms_client import SkillsManager

skills = SkillsManager(
    skills_dirs=["skills"],          # flat library root
    mode="loadable",                 # default visibility for loaded skills
    allow_llm_skill_writing=False,   # set True to let the agent create skills
)

skills.reload()
prompt_block = skills.build_context(current_query="build an app")
tools = skills.build_skill_tools()   # dict of tool specs with "callable"
```

To make the agent tools work, merge `tools` into the `tools` dict you pass to
`discussion.chat(..., tools=tools)`.

## Authoring a skill

1. Pick a slug (folder name) and a Title Case `name`.
2. Write frontmatter (all eight fields).
3. Body: `When to use` block → dense verified content → code blocks → tables →
   `## Deep References` naming the upstream docs.
4. Put long material in `references/*.md`, not in the body.
5. Verify with `SkillsManager(skills_dirs=["skills"]).get_skill("My Skill")`.

## Deep References

- `docs/PERSONALITIES_AND_HANDBAGS.md`
- `docs/TOOL_AND_SKILL_DISCUSSIONS.md`
- `docs/SKILL_EDITOR_AGENT.md`
- `src/lollms_client/lollms_personality/skills_manager.py`
- `src/lollms_client/lollms_personality/skill.py`
- `skills/README.md`
