
# 02 — Bindings catalog (by modality)

Every binding is a module under `src/lollms_client/<modality>_bindings/<name>/`
with a `description.yaml`. Use `list_bindings()` / `get_binding_desc(name)` to
confirm what is installed in a given environment — the list below is the shipped
set as of version 1.25.1.

## LLM bindings (`llm_bindings/`)

| Binding name | Notes |
|---|---|
| `ollama` | local Ollama daemon (`host_address`) |
| `llama_cpp_server` | local llama.cpp server; has a **model zoo** (`zoo.yaml`, `zoo_hub.py`) |
| `vllm` | local vLLM OpenAI-compatible server |
| `sglang` | local SGLang server |
| `openllm` | local OpenLLM server |
| `openai` | OpenAI API (`service_key`) |
| `azure_openai` | Azure deployment endpoint |
| `open_router` | OpenRouter aggregator |
| `litellm` | LiteLLM proxy / router |
| `claude` | Anthropic |
| `gemini` | Google Gemini |
| `grok` | xAI |
| `groq` | Groq |
| `mistral` | Mistral AI |
| `novita_ai` | Novita AI |
| `perplexity` | Perplexity |
| `hugging_face_inference_api` | HF inference endpoints |
| `openwebui` | Open WebUI compatible endpoint |
| `tensor_rt` | TensorRT-LLM server |
| `transformers` | in-process Hugging Face transformers |
| `smart_router` | routes to the best local/remote model |
| `lollms` | LoLLMs server |
| `lollms_webui` | LoLLMs WebUI endpoint |

Shared helpers in `llm_bindings/`: `_tool_capability.py`,
`_tool_loop.py`, `_voice_capability.py`, `_dsml_utils.py`.

## TTI bindings (`tti_bindings/` — text to image)

`diffusers`, `gemini`, `gguf_diffusion`, `leonardo_ai`, `lollms`, `novita_ai`,
`open_router`, `openai`, `openimagegen`, `sdcpp` (stable-diffusion.cpp, has a
zoo), `stability_ai`, `vllm_omni`.

## TTS bindings (`tts_bindings/` — text to speech)

`audio_cpp`, `bark`, `canvas_tts`, `FishSpeech`, `lollms`, `piper_tts`,
`pocket_tts`, `vibevoice`, `vllm_omni`, `voxtral`, `voxtral_cloud`, `xtts`.

Every TTS binding implements `list_voices()` (live daemon query with a
static/local fallback — never raises) and `get_capabilities()`, returning a rich
envelope with an `audio` block.

## STT bindings (`stt_bindings/` — speech to text)

`audio_cpp`, `lollms`, `whisper`, `whispercpp`.

## TTM bindings (`ttm_bindings/` — text to music)

`acestep_cpp`, `audiocraft`, `beatoven_ai`, `diffusers`, `lollms`, `mozart_ai`,
`replicate`, `stability_ai`, `suno_ttm`, `topmediai`.

## TTV bindings (`ttv_bindings/` — text to video)

`diffusers`, `lollms`, `novita_ai_ttv`, `sd.cpp` (has a zoo), `vllm_omni`.

## RAG bindings (`rag_bindings/`)

- `safe_store` — the default vector store / knowledge base backend.

## Secrets bindings (`secret_bindings/`)

`env_file`, `vault_file` (AES-GCM + Argon2id, locked by default with idle
auto-lock), `os_keyring` (lazy keyring, falls back to `vault_file`).

Secrets are registered as the 10th `LollmsClient` modality
(`switch_secrets` / `mount_secrets` / `ensure_secrets` /
`update_secret_binding`). Registries must be named `global_input_parameters`,
not `input_parameters`.

## Tools bindings (`tools_bindings/`)

- `lcp` — the Local Control Panel tool protocol (default). Ships ~40 default
  toolsets under `tools_bindings/lcp/default_tools/`.
- `mcp` — Model Context Protocol servers, with `lollms_mcp_security.py` for
  secured authentication.

## Connection bindings (`connection_bindings/`)

`discord`, `fastapi_api`, `generic_webhook`, `lollms`, `slack`, `telegram`,
`whatsapp` — for `lollms-bot`-style multi-channel agents.

## Choosing a binding

1. **Local, no API key** → `ollama` (easiest), `llama_cpp_server` (GGUF zoo),
   `vllm` / `sglang` (server-grade throughput).
2. **Cloud, one key** → `openai`, `claude`, `gemini`, `mistral`.
3. **Many providers, one key** → `open_router` or `litellm`.
4. **Vision** → any binding with `vision_enabled` and a vision-capable model.
5. **Tools** → prefer bindings that advertise `native_tools_enabled`; otherwise
   the XML tool tier works everywhere.

## Deep References

- `src/lollms_client/llm_bindings/*/description.yaml`
- `src/lollms_client/tti_bindings/*/description.yaml`
- `src/lollms_client/tts_bindings/*/description.yaml`
- `src/lollms_client/stt_bindings/*/description.yaml`
- `src/lollms_client/ttm_bindings/*/description.yaml`
- `src/lollms_client/ttv_bindings/*/description.yaml`
- `src/lollms_client/secret_bindings/*/description.yaml`
- `src/lollms_client/lollms_bindings_utils.py`
- `docs/TTS_BINDINGS.md`, `docs/STT_BINDINGS.md`, `docs/TTV_VIDEO_GENERATION.md`, `docs/ttm_bindings.md`
