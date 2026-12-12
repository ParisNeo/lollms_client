---
name: Lollms Client Quickstart
description: Install lollms_client, build a client with binding and model profiles, then run a first generation, streaming pass, and stateful chat.
author: ParisNeo
version: 1.0.0
category: lollms_client/foundation
tags: [lollms_client, quickstart, installation, LollmsClient, chat, generate]
visibility: loadable
modifiable: true
---

# Lollms Client Quickstart

**When to use this skill**
- You need to install `lollms_client` and run a first working generation.
- You must wire a provider (local or cloud) into a runnable script fast.
- You want the canonical app skeleton every other lollms_client skill builds on.

Read this fully before writing code. Every import, argument, and method below is
verified against `src/lollms_client/lollms_core.py` and `src/lollms_client/__init__.py`.

---

## 1. Install

```bash
pip install lollms_client
```

From a clone of the repository:

```bash
pip install -e .
```

- `requires-python = ">=3.7"` (`pyproject.toml`).
- Core dependencies already include `httpx`, `requests`, `pyyaml`, `tiktoken`,
  `pydantic`, `numpy`, `pillow`, `sqlalchemy`, `jsonschema`, `filelock`,
  `pymupdf4llm`, plus `ascii-colors` and `pipmaster`.
- Optional extras: `pip install "lollms_client[gui]"` (nicegui, pywebview,
  pygments) and `pip install "lollms_client[bot]"` (telegram, discord, slack,
  fastapi, uvicorn).

The package ships five console entry points: `lollms-bot`, `lollms-code`,
`lollms-shell`, `lollms-config`, `lollms-config-wizard`.

---

## 2. The two entry points

| | `LollmsClient` | `LollmsDiscussion` |
|---|---|---|
| Purpose | Stateless transport + all modality calls | Stateful conversation with history |
| Import | `from lollms_client import LollmsClient` | `from lollms_client import LollmsDiscussion` |
| Memory | None between calls | Full message tree, branching, persistence |
| Use for | One-shot prompts, embeddings, images, speech, RAG | Chat loops, tools, personalities, artefacts |
| Key methods | `generate_text`, `generate_from_messages`, `generate_with_tools`, `generate_image`, `generate_audio`, `query_rag` | `chat`, `add_message`, `fork_from`, `switch_branch` |

`LollmsClient.chat(discussion, *args, **kwargs)` is a thin delegate: it forwards
straight to `discussion.chat(*args, **kwargs)`.

---

## 3. Minimal client (verified two-tier profile API)

`LollmsClient` uses a **two-tier profile architecture**:

1. **Binding profile** (`llm_binding_profiles`) — *how to reach* the engine:
   `binding_name` plus `binding_config` (host, API key, TLS).
2. **Model profile** (`llm_model_profiles`) — *which model* and its behaviour:
   `binding_profile_name`, `model_name`, `is_default`.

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

response = client.generate_text("Explain what a Python generator is in two sentences.", n_predict=256)
print(response)
```

Same shape for any cloud provider — only the binding name and config keys change:

```python
from lollms_client import LollmsClient

cloud_client = LollmsClient(
    llm_binding_profiles={
        "openai": {
            "binding_name": "openai",
            "binding_config": {"service_key": "sk-...", "host_address": ""},
        },
    },
    llm_model_profiles={
        "gpt4o": {
            "binding_profile_name": "openai",
            "model_name": "gpt-4o",
            "is_default": True,
        },
    },
)
```

**Which keys does a binding accept?** Authoritative source is that binding's
`description.yaml`. It splits parameters into two groups:

- `global_input_parameters` → go into `binding_config` (transport, auth, TLS).
- `model_input_parameters` → go into the model profile / binding config where
  applicable (`model_name`, `vision_enabled`, `native_tools_enabled`, …).

### Legacy shorthand (still supported)

Passing `llm_binding_name` + `llm_binding_config` auto-registers a `"master"`
binding profile and a `"master"` model profile built from
`binding_config["model_name"]`:

```python
from lollms_client import LollmsClient

client = LollmsClient(
    llm_binding_name="ollama",
    llm_binding_config={"model_name": "llama3.1:8b", "host_address": "http://localhost:11434"},
)
```

Prefer the explicit profile form in new code: it supports multiple models per
binding and lazy switching.

---

## 4. Streaming

`generate_text` accepts `streaming_callback`. Return `True` to keep streaming.

```python
from lollms_client import LollmsClient

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
)

def on_chunk(chunk, msg_type=None):
    print(chunk, end="", flush=True)
    return True

client.generate_text("Count from 1 to 5, one number per line.", n_predict=128, streaming_callback=on_chunk)
print()
```

---

## 5. Minimal stateful chat

```python
from lollms_client import LollmsClient, LollmsDiscussion

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
)

# NOTE: the system prompt is a PROPERTY, not a constructor argument.
chat = LollmsDiscussion(client)
chat.system_prompt = "You are a concise Python tutor."

first = chat.chat("My name is Ada and I like chess.")
print(first["ai_message"].content)

second = chat.chat("What is my name and what do I like?")
print(second["ai_message"].content)
```

Two things to internalise:

1. `LollmsDiscussion(client)` takes **no** `system_prompt=` keyword — assigning
   `discussion.system_prompt` sets it.
2. `chat()` returns a **dict**, not a string. Read the answer from
   `result["ai_message"].content`. Other keys: `user_message`, `sources`,
   `artefacts`, `memory_report`, `dream_report`, `was_cancelled`,
   `tti_available`.

Context is carried automatically across turns — that is the whole point of
`LollmsDiscussion` versus raw `generate_text`.

---

## 6. Canonical app skeleton

Copy this as the starting point for any lollms_client application.

```python
"""Canonical lollms_client application skeleton."""
from __future__ import annotations

import argparse
import sys

from lollms_client import LollmsClient, LollmsDiscussion


def build_client(binding: str, model: str, host: str) -> LollmsClient:
    return LollmsClient(
        llm_binding_profiles={
            "main": {"binding_name": binding, "binding_config": {"host_address": host}},
        },
        llm_model_profiles={
            "default": {"binding_profile_name": "main", "model_name": model, "is_default": True},
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="lollms_client app skeleton")
    parser.add_argument("--binding", default="ollama")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--host", default="http://localhost:11434")
    args = parser.parse_args()

    try:
        client = build_client(args.binding, args.model, args.host)
    except Exception as exc:
        print(f"Client construction failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    discussion = LollmsDiscussion(client)
    discussion.system_prompt = "You are a helpful engineering companion."
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_input.lower() in {"", "/exit", "/quit"}:
            break
        result = discussion.chat(user_input)
        print(f"AI> {result['ai_message'].content}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

---

## 7. Common failure modes

| Symptom | Likely cause | Fix |
|---|---|---|
| `RuntimeError: LLM binding not initialized` | No binding profile resolved, or a required extra/binary is missing | Supply `llm_binding_profiles` + a model profile with `is_default: True`; check the binding actually constructed |
| `generate_text` returns server default model instead of yours | Model profile has no `model_name` | Set `model_name` on the model profile (the client warns about profiles missing it) |
| Config appears ignored | Passed the wrong keyword, e.g. `binding_profiles=` or `default_model_profile=` | The real parameters are `llm_binding_profiles` / `llm_model_profiles`; unknown kwargs are swallowed by `**kwargs` |
| Auth error on a cloud provider | Key not in `binding_config` and no env var set | Put `service_key` in `binding_config` (or set the provider's env var, e.g. `OPENAI_API_KEY`) |
| Connection refused on a local model | Server not running or wrong `host_address` | Start the server; verify `host_address` |
| `count_tokens` throws `RuntimeError` | Called before any LLM binding exists | Ensure the default model profile instantiated first |

---

## 8. Next steps

- `lollms_architecture` — module map and where to import from.
- `lollms_bindings_catalog` — every binding name per modality plus config keys.
- `lollms_models_and_servers` — install models, run llama.cpp/vLLM, attach vision projectors.
- `lollms_discussion` — history tree, branching, context compression, chat flags.
- `lollms_personality` — personas, handbags, skills, memory.
- `lollms_lcp` — tool calling with the LCP toolset system.
- `lollms_agentic` — multi-round agents, orchestration, workflows.

## Deep References
Load these from the repository when you need exhaustive detail:
- `examples/README.md` — the full example index
- `examples/simple/full_example.py` — one script demonstrating generation, streaming, chat, JSON and token counting
- `examples/simple/simple_chat.py` — streaming stateful chat
- `examples/simple/simple_tool_calling_agent.py` — tool calling without a discussion
