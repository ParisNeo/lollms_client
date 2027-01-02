---
name: Lollms Client Bindings Catalog
description: Pick and configure any LLM, image, speech, music, video, RAG, tools, or connection binding using verified binding names and config keys.
author: ParisNeo
version: 1.0.0
category: lollms_client/foundation
tags: [lollms_client, bindings, providers, llm, tti, tts, stt, configuration]
visibility: loadable
modifiable: true
---

# Lollms Client Bindings Catalog

**When to use this skill**
- You must choose a provider for a modality.
- You need the exact `binding_name` string and its config keys.
- You want one client wired to several modalities at once.

---

## 1. The binding naming scheme

`LollmsClient` accepts a **binding profile registry** per modality. The key of
each dict is a free-form alias you invent; the profile body names the plugin:

```python
from lollms_client import LollmsClient

client = LollmsClient(
    # ── LLM ────────────────────────────────────────────────
    llm_binding_profiles={
        "local": {
            "binding_name": "ollama",
            "binding_config": {"host_address": "http://localhost:11434"},
        },
    },
    llm_model_profiles={
        "chat": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True},
    },
    # ── Text to image ──────────────────────────────────────
    tti_binding_profiles={
        "paint": {"binding_name": "openai", "binding_config": {"service_key": "sk-..."}},
    },
    tti_model_profiles={
        "dalle": {"binding_profile_name": "paint", "model_name": "gpt-image-1", "is_default": True},
    },
    # ── Text to speech ─────────────────────────────────────
    tts_binding_profiles={
        "voice": {"binding_name": "piper_tts", "binding_config": {}},
    },
    tts_model_profiles={
        "default": {"binding_profile_name": "voice", "is_default": True},
    },
)
```

Per-modality parameter names (all real constructor arguments of `LollmsClient`):

| Modality | Binding profiles | Model profiles | Direct name/config |
|---|---|---|---|
| LLM | `llm_binding_profiles` | `llm_model_profiles` | `llm_binding_name` / `llm_binding_config` |
| Image | `tti_binding_profiles` | `tti_model_profiles` | `tti_binding_name` / `tti_binding_config` |
| Speech out | `tts_binding_profiles` | `tts_model_profiles` | `tts_binding_name` / `tts_binding_config` |
| Speech in | `stt_binding_profiles` | `stt_model_profiles` | `stt_binding_name` / `stt_binding_config` |
| Music | `ttm_binding_profiles` | `ttm_model_profiles` | `ttm_binding_name` / `ttm_binding_config` |
| Video | `ttv_binding_profiles` | `ttv_model_profiles` | `ttv_binding_name` / `ttv_binding_config` |
| RAG | `rag_binding_profiles` | `rag_model_profiles` | `rag_binding_name` / `rag_binding_config` |
| Tools | `tools_binding_profiles` | `tools_model_profiles` | `tools_binding_name` / `tools_binding_config` |
| Connection | `connection_binding_profiles` | `connection_model_profiles` | `connection_binding_name` / `connection_binding_config` |

Exactly one model profile per modality should carry `is_default: True`; the
client instantiates only that one eagerly and lazily mounts the rest when you
call `switch_model()` / `switch_tti()` / `switch_tts()` / `switch_rag()` /
`switch_tools()`.

### Profile dataclasses (typed alternative to dicts)

```python
from lollms_client import LollmsBindingProfile, LollmsModelProfile

bp = LollmsBindingProfile(
    name="local",
    binding_name="ollama",
    binding_config={"host_address": "http://localhost:11434"},
)
mp = LollmsModelProfile(
    name="chat",
    binding_profile_name="local",
    model_name="llama3.1:8b",
    is_default=True,
    vision_enabled=False,
    forced_context_size=None,
)
```

Useful `LollmsBindingProfile` fields: `is_default`, `video_enabled`,
`image_token_cost`, `thinking_enabled`, `supported_reasoning_efforts`,
`default_reasoning_effort`, `native_tools_enabled`.

> **Unified 0–100 effort.** `reasoning_effort` (and the `<effort level="..."/>`
> tag) accept either a token (`minimal`/`low`/`medium`/`high`/`max`) **or** a
> single integer 0–100 — banded (`0`→`none`, `1–19`→`minimal`, `20–39`→`low`,
> `40–69`→`medium`, `70–94`→`high`, `95–100`→`max`) and projected onto the
> profile's `supported_reasoning_efforts`. Helpers: `LollmsLLMBinding.effort_score_to_string`,
> `effort_string_to_score`, `coerce_effort_value`.

Useful `LollmsModelProfile` fields: `is_default`, `vision_enabled`,
`forced_context_size`, `routing_config`, `glm_image_embedding`,
`native_tools_enabled`, `thinking_enabled`, `default_reasoning_effort`,
`send_thinking_parameter`, `thinking_effort_keyword`.

---

## 2. `description.yaml` is the source of truth

Every binding folder ships a `description.yaml`. It splits parameters into:

- `global_input_parameters` → put these in `binding_config` (transport/auth).
- `model_input_parameters` → put these on the model profile where applicable.

It also lists `compatible_backends` and human `advisory` notes. Discover them at
runtime instead of guessing:

```python
from lollms_client import list_bindings, get_binding_desc

print(list_bindings("llm"))          # available llm binding folder names
print(get_binding_desc("llm", "openai"))  # full description.yaml payload
```

Example — the `openai` binding's global parameters are `auth_method`,
`service_key`, `host_address`, `oauth_credentials_path`, `oauth_agent_name`,
`oauth_auto_login`, `oauth_api_base`, `is_vllm`, `verify_ssl_certificate`,
`certificate_file_path`, `default_completion_format`; its model parameters are
`model_name`, `send_thinking_parameter`, `thinking_effort_keyword`,
`glm_image_embedding`, `video_enabled`, `supported_reasoning_efforts`.

Because the `openai` binding speaks the OpenAI-compatible wire protocol, it also
works against vLLM, llama.cpp server, LM Studio, LocalAI, SGLang, TensorRT-LLM
and OpenLLM by pointing `host_address` at their endpoint.

---

## 3. LLM bindings

### Local runtimes

`ollama`, `llama_cpp_server`, `vllm`, `sglang`, `transformers`,
`tensor_rt`, `lollms`, `openllm`

```python
from lollms_client import LollmsClient

local = LollmsClient(
    llm_binding_profiles={
        "ollama": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}},
    },
    llm_model_profiles={
        "small": {"binding_profile_name": "ollama", "model_name": "llama3.1:8b", "is_default": True},
    },
)
```

```python
from lollms_client import LollmsClient

llamacpp = LollmsClient(
    llm_binding_profiles={
        "cpp": {"binding_name": "llama_cpp_server", "binding_config": {"host_address": "http://localhost:8080"}},
    },
    llm_model_profiles={
        "gguf": {"binding_profile_name": "cpp", "model_name": "my-model.gguf", "is_default": True},
    },
)
```

### Cloud APIs

`openai`, `azure_openai`, `claude`, `gemini`, `grok`, `groq`, `mistral`,
`perplexity`, `novita_ai`, `open_router`, `hugging_face_inference_api`

```python
from lollms_client import LollmsClient

cloud = LollmsClient(
    llm_binding_profiles={
        "anthropic": {
            "binding_name": "claude",
            "binding_config": {"service_key": "sk-ant-..."},
        },
    },
    llm_model_profiles={
        "main": {"binding_profile_name": "anthropic", "model_name": "claude-sonnet-4-5", "is_default": True},
    },
)
```

### Gateways and aggregators

`litellm`, `smart_router`, `openwebui`, `lollms_webui`

```python
from lollms_client import LollmsClient

gateway = LollmsClient(
    llm_binding_profiles={
        "router": {"binding_name": "open_router", "binding_config": {"service_key": "sk-or-..."}},
    },
    llm_model_profiles={
        "cheap": {"binding_profile_name": "router", "model_name": "openai/gpt-4o-mini", "is_default": True},
    },
)
```

`smart_router` is the choice when you want the library itself to choose between
several registered model profiles via `routing_config`.

---

## 4. Other modalities

### Text to image (`tti_bindings/`)

`diffusers`, `gemini`, `gguf_diffusion`, `leonardo_ai`, `lollms`, `novita_ai`,
`open_router`, `openai`, `openimagegen`, `sdcpp`, `stability_ai`, `vllm_omni`

```python
from lollms_client import LollmsClient

painter = LollmsClient(
    tti_binding_profiles={
        "sd": {"binding_name": "diffusers", "binding_config": {}},
    },
    tti_model_profiles={
        "default": {"binding_profile_name": "sd", "model_name": "stabilityai/sdxl-turbo", "is_default": True},
    },
)
result = painter.generate_image("a lighthouse at dusk", width=768, height=768)
```

### Text to speech (`tts_bindings/`)

`bark`, `canvas_tts`, `FishSpeech`, `lollms`, `piper_tts`, `pocket_tts`,
`vibevoice`, `vllm_omni`, `voxtral`, `voxtral_cloud`, `xtts`

```python
from lollms_client import LollmsClient

speaker = LollmsClient(
    tts_binding_profiles={
        "piper": {"binding_name": "piper_tts", "binding_config": {}},
    },
    tts_model_profiles={
        "default": {"binding_profile_name": "piper", "is_default": True},
    },
)
speaker.generate_audio("Hello from lollms_client.")
# generate_speech(...) is an alias of generate_audio(...)
```

### Speech to text (`stt_bindings/`)

`lollms`, `whisper`, `whispercpp`

```python
text = transcribing_client.transcribe_audio("meeting.wav")
```

### Music (`ttm_bindings/`)

`audiocraft`, `beatoven_ai`, `diffusers`, `lollms`, `mozart_ai`, `replicate`,
`stability_ai`, `suno_ttm`, `topmediai`

### Video (`ttv_bindings/`)

`diffusers`, `lollms`, `novita_ai_ttv`, `sd.cpp`, `vllm_omni`

### RAG (`rag_bindings/`)

`safe_store`

```python
from lollms_client import LollmsClient

rag_client = LollmsClient(
    rag_binding_profiles={"store": {"binding_name": "safe_store", "binding_config": {}}},
    rag_model_profiles={"default": {"binding_profile_name": "store", "is_default": True}},
)
rag_client.add_text_to_rag("text", "lollms_client is a multi-binding LLM client library.")
hits = rag_client.query_rag("what is lollms_client?", top_k=5)
```

### Tools (`tools_bindings/`)

`lcp` (Lollms tool protocol, ships ~40 default toolsets), `mcp` (Model Context
Protocol client)

### Connection / messaging (`connection_bindings/`)

`discord`, `slack`, `telegram`, `whatsapp`, `fastapi_api`, `generic_webhook`,
`lollms`

```python
channels = connection_client.list_connection_channels()
```

---

## 5. Choosing a binding

- **Fully offline / private** → `ollama`, `llama_cpp_server`, `transformers`, `vllm`.
- **Highest throughput on GPU** → `vllm`, `sglang`, `tensor_rt`.
- **One interface across many providers** → `litellm`, `open_router`, `smart_router`.
- **Vision input** → set `vision_enabled: True` on the model profile; `ollama`,
  `openai`, `gemini`, `claude`, `vllm`, `llama_cpp_server` + mmproj all work.
- **Native tool calling** → set `native_tools_enabled: True`; otherwise the
  client uses the XML tool protocol (see `lollms_tool_calling`).
- **Reasoning / thinking models** → declare `thinking_enabled`,
  `supported_reasoning_efforts`, and (for vLLM) `is_vllm: True`.
- **Remote agentic sessions** → `lollms` or `lollms_webui` bindings unlock
  artefacts, personalities and discussion sync.

---

## 6. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Binding silently not created | Typo in `binding_name` | Check `list_bindings("<modality>")` for the exact folder name |
| `RuntimeError` on a modality call | No default model profile for that modality | Add `is_default: True` to one of that modality's model profiles |
| Unknown config key ignored | Key is a `model_input_parameters` entry placed in `binding_config`, or vice versa | Read `description.yaml`; put transport keys in `binding_config`, model keys on the profile |
| Two models fight over default | More than one `is_default: True` | The client keeps a non-`master` alias deterministically and demotes the rest — declare only one |
| vLLM reasoning models emit garbage | Chat template rejects `enable_thinking` | Set `send_thinking_parameter: False` on that model profile |
| Model nameless in profile | `model_name` omitted | The client warns; the server's default model is used instead |

## Deep References
Load these from the repository when you need exhaustive detail:
- `src/lollms_client/llm_bindings/<name>/description.yaml` — authoritative parameters for any LLM binding
- `src/lollms_client/tti_bindings/<name>/description.yaml` — same for text-to-image
- `src/lollms_client/tts_bindings/<name>/description.yaml` — same for text-to-speech
- `src/lollms_client/README.md` — the package README with configuration walkthroughs
