
# 15 — Examples cookbook (by goal)

Every snippet below is verified against the public API described in the other
references. Copy the smallest one that matches your task and grow from there.

## 1. One-shot generation

```python
from lollms_client import LollmsClient

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
)
print(client.generate_text("Explain SOLID in three bullets.", n_predict=300))
```

## 2. Streaming generation

```python
def on_chunk(chunk, msg_type=None):
    print(chunk, end="", flush=True)
    return True

client.generate_text("Write a haiku about rivers.", n_predict=128, streaming_callback=on_chunk)
```

## 3. Stateful chat loop

```python
from lollms_client import LollmsDiscussion

chat = LollmsDiscussion(client)
chat.system_prompt = "You are a concise Python tutor."
while (line := input("You> ").strip()) not in {"", "/exit"}:
    res = chat.chat(line)
    print(f"AI> {res['ai_message'].content}")
```

## 4. A chat with a workspace artefact

```python
res = chat.chat("Create src/greet.py with a greet(name) function.")
for title, art in res["artefacts"].items():
    print("wrote", title)
```

## 5. Tools from a folder of LCP toolsets

```python
client.mount_tools("lcp", {"binding_name": "lcp", "binding_config": {"tools_library_paths": ["tools"]}})
client.switch_tools("lcp")

res = chat.chat("Count the words in README.md.", tools={"lcp": client.get_modality_binding("tools")})
```

## 6. Skills library + skill tools

```python
from lollms_client import SkillsManager

skills = SkillsManager(skills_dirs=["skills"], mode="loadable", allow_llm_skill_writing=False)
skill_tools = skills.build_skill_tools()
res = chat.chat("Build a small app.", tools=skill_tools)
```

## 7. Reference-driven skill loading

```python
skills = SkillsManager(skills_dirs=["skills"])
refs = skills.list_skill_references("Lollms Client (Master Skill)")
first = skills.read_skill_reference("Lollms Client (Master Skill)", refs[0]["path"])
print(first["content"][:400])
```

## 8. Memory-enabled session

```python
res = chat.chat("Remember that I prefer dark mode.", enable_memory=True, enable_episodic_memory=True)
print(res["memory_report"])
```

## 9. Image generation

```python
client.mount_tti("local", {"binding_name": "sdcpp", "binding_config": {}})
client.switch_tti("local")
img = client.generate_image("a lighthouse at dusk", width=768, height=768)
```

## 10. Speech

```python
wav = client.generate_speech("Hello, world.")
text = client.transcribe_audio("meeting.wav")
```

## 11. Branching a conversation

```python
first = chat.chat("Give me a codename for the project.")
fork = chat.fork_from(first["ai_message"].id)
chat.chat("Give me another codename, shorter.")
```

## 12. Persisting and reloading a discussion

```python
chat.save(db_path="discussion.db")
chat = LollmsDiscussion.load(client, db_path="discussion.db")
```

## 13. Context budget check and compression

```python
print(chat.get_context_status()["percent"], "% full")
if chat.get_context_status()["percent"] > 90:
    print(chat.compress_context_with_llm(force=True))
```

## 14. Secrets

```python
client.mount_secrets("vault", {"binding_name": "vault_file", "binding_config": {}})
client.switch_secrets("vault")
client.ensure_secrets()
```

## 15. Persona from a handbag

```python
from lollms_client import LollmsPersonality

persona = LollmsPersonality.from_handbag(client, "my_handbag")
print(persona.chat("Hello!").get("ai_message"))
```

## Example index in the repository

- `examples/simple/` — full example, calculator handbag chat, artefact
  versioning, persona with TTI tools, debug helpers.
- `examples/discussion/` — simple chat, context inspector, state visualization.
- `examples/llamacpp/` — server, multi-model, parallel slots, vision-flux loop.
- `examples/mesh/` — the 4-step swarm tutorial.
- `examples/lcp_config_and_secrets/` — declarative toolset config + secrets.
- `examples/agentic_personality_tools_example.py`
- `examples/gmail_mcp_secrets_agent_example.py`
- `examples/google_workspace_oauth.py`

## Deep References

- `examples/README.md` — the complete example index
- `examples/simple/full_example.py`
- `examples/discussion/simple_chat.py`
- `examples/mesh/README.md`
- `docs/AUDIO_CPP_BINDINGS.md` (media pipeline demo)
