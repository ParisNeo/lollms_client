
# lollms_client Master Skill — References

This folder contains the deep reference material for the **Lollms Client (Master
Skill)**. Each file covers one topic area; load only the file you need.

16 topic files (`00-…` → `15-…`) plus this index — 17 files total.

| File | Topic |
|---|---|
| `00-overview.md` | install, entry points, API surface, failure table |
| `01-client-and-profiles.md` | two-tier profiles, switching, persistence, tenant context |
| `02-bindings-catalog.md` | every binding by modality |
| `03-discussion-and-chat.md` | `LollmsDiscussion`, `chat()` result dict, branching |
| `04-chat-flags.md` | complete boolean flag table + gotchas |
| `05-context-and-tokens.md` | token reporting, zones, compression |
| `06-streaming.md` | `EventMode`, renderers, warm-up events |
| `07-artefacts-workspace.md` | artefact tags, visibility levels, workspace |
| `08-memory.md` | tiers, `mem_*` tags, episodic, dream cycle |
| `09-personality-skills.md` | handbags, `SOUL.md`, `SkillsManager` |
| `10-tools-lcp-mcp.md` | wire format, LCP toolsets, MCP |
| `11-agentic-and-workflows.md` | round budget, `<done/>`, sub-agents, workflows |
| `12-media-and-speech.md` | image, video, music, TTS, STT, VLM |
| `13-sandbox-secrets-ops.md` | sandbox, timeouts, secrets, resources |
| `14-apps-and-mesh.md` | shipped apps, mesh runtime, drones |
| `15-examples-cookbook.md` | runnable snippets by goal |

## How the skill surface exposes this folder

`SkillsManager` locates these files automatically for the skill
`Lollms Client (Master Skill)`:

```python
from lollms_client import SkillsManager

skills = SkillsManager(skills_dirs=["skills"])
skills.list_skill_references("Lollms Client (Master Skill)")
skills.read_skill_reference("Lollms Client (Master Skill)", "00-overview.md")
```

When the agent loads the master skill, it is told the reference count and told to
call `tool_list_skill_references` / `tool_read_skill_reference` to pull one in on
demand.

## Provenance

Each reference is distilled from the corresponding documents in `docs/` and the
modules under `src/lollms_client/`. The `## Deep References` section of each file
names the upstream sources.
