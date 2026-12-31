
# 00 — Overview: install, entry points, API surface

## Install

```bash
pip install lollms_client          # from PyPI
pip install -e .                   # from a clone
pip install "lollms_client[gui]"   # nicegui, pywebview, pygments
pip install "lollms_client[bot]"   # telegram, discord, slack, fastapi, uvicorn
```

- `requires-python = ">=3.7"` (`pyproject.toml`).
- Core deps: `httpx`, `requests`, `pyyaml`, `tiktoken`, `pydantic`, `numpy`,
  `pillow`, `sqlalchemy`, `jsonschema`, `filelock`, `pymupdf4llm`,
  `ascii-colors`, `pipmaster`.
- Console entry points: `lollms-bot`, `lollms-code`, `lollms-shell`,
  `lollms-config`, `lollms-config-wizard`.
- Current package version: `1.25.1`.

## The two entry points

| | `LollmsClient` | `LollmsDiscussion` |
|---|---|---|
| Purpose | Stateless transport + every modality call | Stateful conversation with history |
| Import | `from lollms_client import LollmsClient` | `from lollms_client import LollmsDiscussion` |
| Memory | none between calls | full message tree, branching, persistence |
| Use for | one-shot prompts, embeddings, images, speech, RAG | chat loops, tools, personalities, artefacts |
| Key methods | `generate_text`, `generate_from_messages`, `generate_with_tools`, `generate_image`, `generate_audio`, `query_rag` | `chat`, `add_message`, `fork_from`, `switch_branch` |

`LollmsClient.chat(discussion, *args, **kwargs)` is a thin delegate that forwards
straight to `discussion.chat(*args, **kwargs)`.

## API surface tour (from `src/lollms_client/__init__.py`)

Exported top-level names you can rely on:

```python
from lollms_client import (
    # core
    LollmsClient, LollmsBindingProfile, LollmsModelProfile,
    ELF_COMPLETION_FORMAT, MSG_TYPE,
    # conversation
    LollmsDiscussion, LollmsMessage, LollmsDataManager,
    # memory
    LollmsMemoryManager, MemoryConfig, FailureMemory, TieredMemory,
    SCOPE_GLOBAL, SCOPE_PERSONALITY, SCOPE_PROJECT, PUMP_TAGS, PUMP_BOOST,
    # personality / skills
    LollmsPersonality, Agent, AgentRole, RAGDataSource, CapabilityFlags,
    SkillsManager, Skill, Handbag, SubAgentSpawner, ModelSwitcher,
    BindingToolsBuilder, ToolsManager, PromptReshaper,
    # bindings
    LollmsLLMBinding, LollmsLLMBindingManager,
    LollmsToolBinding, LollmsTOOLBindingManager,
    LollmsConnectionBinding, LollmsConnectionBindingManager,
    # model install
    LocalModelInstaller, ModelEntry, ZooCapableMixin,
    # discovery
    list_bindings, get_binding_desc,
    # workflows (lazy)
    Workflow, WorkflowNode, WorkflowEdge, NodeType, WorkflowStatus,
    GuardType, WorkflowContext, WorkflowEngine, GuardViolationError,
    # streaming STT (lazy)
    StreamingSTTSession, StreamingSTTEvent, transcribe_stream,
    stream_transcribe_file, pcm_to_wav_bytes, binding_supports_native_streaming,
)
```

## Minimal client (verified two-tier profile API)

```python
from lollms_client import LollmsClient

client = LollmsClient(
    llm_binding_profiles={
        "local": {
            "binding_name": "ollama",
            "binding_config": {"host_address": "http://localhost:11434"},
        },
    },
    llm_model_profiles={
        "default": {
            "binding_profile_name": "local",
            "model_name": "llama3.1:8b",
            "is_default": True,
        },
    },
)

print(client.generate_text("Explain a Python generator in two sentences.", n_predict=256))
```

## Minimal stateful chat

```python
from lollms_client import LollmsClient, LollmsDiscussion

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
)

chat = LollmsDiscussion(client)
chat.system_prompt = "You are a concise Python tutor."      # property, NOT a kwarg
first = chat.chat("My name is Ada and I like chess.")
print(first["ai_message"].content)
```

## Streaming

```python
def on_chunk(chunk, msg_type=None):
    print(chunk, end="", flush=True)
    return True     # return True to keep streaming

client.generate_text("Count 1..5.", n_predict=128, streaming_callback=on_chunk)
```

See `06-streaming.md` for the full `EventMode` contracts.

## Failure table

| Symptom | Cause | Fix |
|---|---|---|
| `RuntimeError: LLM binding not initialized` | no resolved binding profile, or a missing extra/binary | supply both profile tiers; verify the binding constructed |
| Server default model used instead of yours | model profile has no `model_name` | set `model_name` on the model profile |
| Config appears ignored | passed a wrong kwarg (`binding_profiles=`) | use `llm_binding_profiles` / `llm_model_profiles` |
| Auth error on a cloud provider | key missing from `binding_config` and env | put `service_key` in `binding_config` or set the provider env var |
| Connection refused | server not running / wrong `host_address` | start the server; check the URL |
| `count_tokens` raises | called before any LLM binding exists | ensure the default model profile instantiated first |

## Deep References

- `src/lollms_client/__init__.py`
- `src/lollms_client/lollms_core.py`
- `examples/simple/full_example.py`
- `examples/discussion/simple_chat.py`
- `docs/` (topic root)
