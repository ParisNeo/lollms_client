
# 01 — Client construction, profiles, switching, persistence

## The two profile tiers

`LollmsClient` separates **how to reach the engine** from **which model to use**.

| Tier | Constructor kwarg | Dataclass | Holds |
|---|---|---|---|
| Binding profile | `llm_binding_profiles` | `LollmsBindingProfile` | `binding_name`, `binding_config` (host, key, TLS, global params) |
| Model profile | `llm_model_profiles` | `LollmsModelProfile` | `binding_profile_name`, `model_name`, `is_default` |

Exactly one model profile must carry `is_default: True`.

```python
from lollms_client import LollmsClient

client = LollmsClient(
    llm_binding_profiles={
        "local":  {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}},
        "cloud":  {"binding_name": "openai", "binding_config": {"service_key": "sk-..."}},
    },
    llm_model_profiles={
        "fast":    {"binding_profile_name": "local", "model_name": "llama3.1:8b",     "is_default": True},
        "quality": {"binding_profile_name": "cloud", "model_name": "gpt-4o"},
    },
)
```

## Legacy shorthand (still supported)

Passing `llm_binding_name` + `llm_binding_config` auto-registers `"master"`
binding and model profiles:

```python
client = LollmsClient(
    llm_binding_name="ollama",
    llm_binding_config={"model_name": "llama3.1:8b", "host_address": "http://localhost:11434"},
)
```

Prefer the explicit two-tier form in new code — it supports several models per
binding and lazy switching.

## Lazy instantiation

The default model profile is instantiated eagerly; other profiles are created
lazily on first use. Methods:

- `switch_model(profile_name)` — swap the active model profile.
- `set_default_model_profile(name)` — change the default.
- `ensure_llm()` / `ensure_tti()` / `ensure_tts()` / `ensure_stt()` /
  `ensure_ttv()` / `ensure_ttm()` / `ensure_tools()` / `ensure_rag()` /
  `ensure_connection()` / `ensure_secrets()` — force-instantiate a modality.
- `get_llm_binding()` — the live binding instance (or `None`).
- `get_modality_binding("tts")` — generic variant.

## Modality bindings and switching

Every modality has `mount_*` (register a profile) and `switch_*` (activate):

```python
client.mount_tti("local_sd", {"binding_name": "sdcpp", "binding_config": {...}})
client.switch_tti("local_sd")
client.mount_tools("lcp", {"binding_name": "lcp", "binding_config": {...}})
client.switch_tools("lcp")
```

Modalities: `llm`, `tti`, `tts`, `stt`, `ttv`, `ttm`, `tools`, `rag`,
`connection`, `secrets`.

`update_*_binding(value)` updates the active binding of a modality in place.

## Reading a binding's config contract

The authoritative key names live in each binding's `description.yaml`:

- `global_input_parameters` → `binding_config`
- `model_input_parameters` → model profile / per-model config
- `commands` → runnable commands exposed to the host

```python
from lollms_client import list_bindings, get_binding_desc

for b in list_bindings():        # e.g. ["ollama", "openai", ...]
    print(b)
desc = get_binding_desc("llama_cpp_server")
```

## Persistence: `save_config()`

`client.save_config(...)` serializes the binding and model profile tables to a
config file, which `LollmsClient` can reload on startup. Use it to persist a
user's model selection across app runs.

## Environment variables

Binding configs may be supplied from env vars — the exact names per binding are
declared in its `description.yaml`. A typical convention is `<PROVIDER>_API_KEY`
(e.g. `OPENAI_API_KEY`). `examples/configure_env.py` demonstrates the pattern.

## Tenant context

For multi-user servers:

```python
client.set_tenant_context(tenant_context)   # per request
client.get_tenant_context()
client.clear_tenant_context()
```

The SDK contract is: the host sets the verified tenant context at request
boundaries; the SDK clears it afterwards. Never trust a tenant id from user
input — set it from your verified auth layer only.

## Token counting entry points

- `client.count_tokens(text)` — requires an instantiated LLM binding.
- `client.tokenize(text)` / `client.detokenize(tokens)`.
- `client.count_image_tokens(image, ...)`.
- `client.get_model_details()` — active model metadata.
- `client.get_ctx_size()` — the context window size of the active model.

## Profile → binding resolution rules (learned the hard way)

A model profile points at a **binding profile** through `binding_profile_name`
(preferred) or the legacy `binding_alias`. Readers must accept either.

1. **`binding_profile_name` is a key in `llm_binding_profiles`.** If the key
   exists there → that binding profile's `binding_name` is used.
2. **`binding_alias` may accidentally name ANOTHER *profile*** (a common
   mistake: `deepseek: {binding_alias: qwen_3_8_27b_q3}`). The config resolver
   (`lollms_config_cli_env._extract_profiles_from_env`) then inherits the
   sibling's `binding_name`. This is only valid when the pairing makes sense.
3. **Nonsensical pairing is REFUSED.** If the inherited binding is a LOCAL
   `llama_cpp*` binding but the model name is not a `.gguf/.ggml/.bin` file
   (i.e. a remote model name like `DeepSeekV4.1Flash`), the resolver refuses it,
   rebounds the profile to a REMOTE binding when one exists, and **persists the
   correction** into the effective YAML (`_autoheal_profile_binding_alias`,
   honouring `$LOLLMS_CONFIG_FILE`). Without that guard the harness would ask
   llama.cpp to load a remote model name and crash with `Model not found`.
4. **Switching is per-profile.** `client.switch_model(alias)` rebuilds the LLM
   binding from that profile — switching from a local binding to a remote one
   works, and an explicitly disabled model is refused (see the multi-agent
   `enabled` flag below).

## Deep References

- `src/lollms_client/lollms_core.py` (`LollmsClient.__init__`, `_register_binding_profiles`, `switch_model`)
- `src/lollms_client/lollms_config_cli_env.py` (`_extract_profiles_from_env`, `_autoheal_profile_binding_alias`)
- `docs/UNIVERSAL_MODEL_PROFILES.md`
- `docs/BINDING_CUSTOM_MODEL_CONFIG.md`
- `docs/BINDING_COMMANDS.md`
- `docs/MULTI_USER_ARCHITECTURE.md`
