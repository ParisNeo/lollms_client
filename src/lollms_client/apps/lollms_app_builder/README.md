
# lollms-app-builder — a lollms_client-backed app generator

**lollms-app-builder** turns a plain-language request into a runnable
`lollms_client` application. It is deliberately small: its entire "intelligence"
comes from the **Lollms Client (Master Skill)** — a `SKILL.md` skill with a
`references/` folder of deep documentation.

## How it works

```
request ──▶ skill routing ──▶ reference selection ──▶ LLM generation ──▶ files on disk
```

1. **Skill routing** — the builder loads the skill library with `SkillsManager`
   and reads the master skill's `SKILL.md` (a routing table over the references).
2. **Reference selection** — it scores each reference file against the request
   (keyword overlap + explicit hints) and pulls only the top N via
   `SkillsManager.read_skill_reference`. The agent never sees the whole library.
3. **Generation** — the selected references are injected into the prompt and an
   LLM writes the application as a set of fenced `filename` code blocks.
4. **Export** — each block is written to the output folder as a real file.

## CLI

```bash
# Build a "weather bot" using a local Ollama model
python -m lollms_client.apps.lollms_app_builder \
    --request "A CLI chat app that streams answers and keeps a discussion history" \
    --out ./my_app \
    --binding ollama --model llama3.1:8b --host http://localhost:11434

# Just show which references would be selected, without calling an LLM
python -m lollms_client.apps.lollms_app_builder \
    --request "generate images and speech" \
    --out ./my_app --dry-run
```

## Library usage

```python
from lollms_client import LollmsClient
from lollms_client.apps.lollms_app_builder import AppBuilder

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
)

builder = AppBuilder(client, skills_dir="skills")
result = builder.build("A tool-calling assistant with memory", out_dir="./my_app")
print(result.summary())
```

## Why it is "lollms-backed"

The generator does not carry a hard-coded template of the API. Every verified
fact it needs — profile shape, `chat()` return keys, flag defaults, binding
names — is read from the skill references at build time. Updating the skill
updates the generator; there is nothing to sync.

## Security

- Generation only writes below `out_dir`; path traversal is rejected.
- No secret is read or written by the builder.
- The builder never executes generated code; run the output yourself.
