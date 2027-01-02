# 📚 LollmsClient: Universal Profiles, Smart Routing & Text Processing Guide

The `lollms_client` library provides a unified, sovereign interface for interacting with Large Language Models (LLMs) and various modality bindings (TTS, TTI, STT, TTM, TTV, and Tools). This guide covers the **Universal Two-Tier Profile Architecture**, **Smart Router** auto-routing, comprehensive text processing utilities, and practical examples for all helper functions.

---

## 1. Universal Two-Tier Profile Architecture

The library implements a strict, decoupled architecture separating **Connection Layer** (bindings/servers) from **Execution Layer** (models). This enables lazy loading, efficient VRAM management, and seamless multi-model ecosystems.

### Core Concepts

1.  **Binding Profiles** (`*_binding_profiles`): Define connection parameters to backend engines (host, API keys, binding type). Think of these as "server connections."
2.  **Model Profiles** (`*_model_profiles`): Define specific models, routing metadata, and execution parameters. These reference a binding profile via `binding_profile_name`.

Only profiles marked `is_default=True` are instantiated at startup. All others are **lazy-loaded** on-demand when switched to via `switch_model()`, `switch_tti()`, etc.

### Basic Profile Setup

```python
from lollms_client import LollmsClient

client = LollmsClient(
    # 1. Connection Layer: Define your servers/engines
    llm_binding_profiles={
        "local_ollama": {
            "binding_name": "ollama",
            "binding_config": {"host_address": "http://localhost:11434"},
            "is_default": True
        },
        "openai_cloud": {
            "binding_name": "openai",
            "binding_config": {"service_key": "sk-...", "host_address": "https://api.openai.com/v1"}
        },
        "vllm_omni_server": {
            "binding_name": "vllm_omni",
            "binding_config": {"host_address": "http://localhost:8091"}
        }
    },
    
    # 2. Execution Layer: Define your models
    llm_model_profiles={
        "fast_local": {
            "binding_profile_name": "local_ollama",
            "model_name": "llama3.2:3b",
            "is_default": True,  # Eagerly loaded at startup
            "vision_enabled": False,
            "forced_context_size": 8192
        },
        "gpt4o": {
            "binding_profile_name": "openai_cloud",
            "model_name": "gpt-4o",
            "vision_enabled": True
        },
        "omni_reasoner": {
            "binding_profile_name": "vllm_omni_server",
            "model_name": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
            "vision_enabled": True,
            "video_enabled": True,
            "supported_reasoning_efforts": ["low", "medium", "high", "max"],
            "routing_config": {
                "description": "complex reasoning, math, coding, architecture",
                "complexity_tier": 3,
                "cost_per_1k_tokens": 0.0,
                "avg_latency_ms": 1500
            }
        },
        "glm_flash": {
            "binding_profile_name": "openai_cloud",
            "model_name": "zai-org/GLM-5.3-Flash",
            "vision_enabled": True,
            "video_enabled": True,
            "glm_image_embedding": True,
            "supported_reasoning_efforts": ["low", "high", "max"]
        }
    },
    
    # Other modalities follow the same pattern
    tti_binding_profiles={
        "local_diffusers": {
            "binding_name": "diffusers",
            "binding_config": {"model_name": "stabilityai/sdxl-turbo"}
        }
    },
    tti_model_profiles={
        "sdxl_turbo": {
            "binding_profile_name": "local_diffusers",
            "is_default": True
        }
    }
)
```

### Switching Models at Runtime

```python
# Switch to a different LLM profile (lazy-loads if not already instantiated)
client.switch_model("gpt4o")

# Check current active profile
print(f"Active LLM: {client.llm.model_name}")

# Switch TTI binding
client.switch_tti("sdxl_turbo")
```

### Legacy Compatibility

The client automatically maps legacy parameters to the new profile system:

```python
# Legacy style (auto-converted to "master" profiles)
client = LollmsClient(
    llm_binding_name="ollama",
    llm_binding_config={"model_name": "llama3", "host_address": "http://localhost:11434"}
)
# Equivalent to creating binding_profile "master" + model_profile "master"
```

---

## 2. Smart Router (Auto-Routing)

The `smart_router` binding is a meta-binding that routes generation requests to child bindings based on **TF-IDF subject matching**, **complexity heuristics**, and **cost/latency weights**.

### Configuration

```python
client = LollmsClient(
    llm_binding_profiles={
        "smart_router_engine": {
            "binding_name": "smart_router",
            "binding_config": {
                "routing_strategy": "balanced",  # or "cost_optimized", "quality_optimized"
                "model_profiles": {
                    "fast_cheap": {
                        "binding_name": "ollama",
                        "binding_config": {"model_name": "llama3.2:3b", "host_address": "http://localhost:11434"},
                        "routing_profile": {
                            "description": "simple chat, quick answers, casual conversation",
                            "complexity_tier": 1,
                            "cost_per_1k_tokens": 0.0,
                            "avg_latency_ms": 50,
                            "priority": 1
                        }
                    },
                    "balanced": {
                        "binding_name": "ollama",
                        "binding_config": {"model_name": "llama3.1:8b"},
                        "routing_profile": {
                            "description": "general purpose, coding, writing, analysis",
                            "complexity_tier": 2,
                            "cost_per_1k_tokens": 0.0,
                            "avg_latency_ms": 200,
                            "priority": 2
                        }
                    },
                    "reasoning": {
                        "binding_name": "vllm_omni",
                        "binding_config": {"model_name": "Qwen/Qwen3-Omni-30B-A3B-Instruct"},
                        "vision_enabled": True,
                        "routing_profile": {
                            "description": "complex reasoning, math, architecture, optimization, proof",
                            "complexity_tier": 3,
                            "cost_per_1k_tokens": 0.0,
                            "avg_latency_ms": 1500,
                            "priority": 3
                        }
                    }
                }
            }
        }
    },
    llm_model_profiles={
        "auto": {
            "binding_profile_name": "smart_router_engine",
            "is_default": True
        }
    }
)
```

### Routing Strategies

- **`balanced`**: Equal weight to subject match, complexity, cost, and latency (default: `{"subject": 0.35, "complexity": 0.35, "cost": 0.15, "latency": 0.15}`)
- **`cost_optimized`**: Prioritizes low-cost models (`{"subject": 0.2, "complexity": 0.2, "cost": 0.5, "latency": 0.1}`)
- **`quality_optimized`**: Prioritizes capability and low latency (`{"subject": 0.4, "complexity": 0.4, "cost": 0.0, "latency": 0.2}`)

### How Routing Works

1.  **Hard Filters**: If images are present, non-vision bindings are excluded.
2.  **Subject Matching**: TF-IDF cosine similarity between prompt and `routing_profile.description`.
3.  **Complexity Matching**: Prompt complexity (1-3) is compared to `complexity_tier` (1-3).
4.  **Scoring**: Weighted sum of subject match, complexity match, negative normalized cost, and latency penalty.
5.  **Tie-Breaking**: Higher `priority` wins if scores are equal.
6.  **Graceful Degradation**: If all models are filtered out, falls back to highest priority text model.

---

## 3. Fundamental LLM Operations

### Simple Text Generation

```python
response = client.generate_text(
    prompt="Explain the concept of sovereignty in software architecture.",
    temperature=0.7,
    n_predict=4096
)
```

### Streaming Generation

```python
from lollms_client.lollms_types import MSG_TYPE

def stream_callback(chunk: str, msg_type: MSG_TYPE, metadata: dict):
    print(chunk, end="", flush=True)
    return True  # Return False to abort generation

client.generate_text(
    prompt="Write a haiku about neural networks.",
    streaming_callback=stream_callback,
    temperature=0.5
)
```

### Chat-Formatted Generation

```python
messages = [
    {"role": "system", "content": "You are a strict technical auditor."},
    {"role": "user", "content": "What are critical vulnerabilities in legacy PHP?"}
]

response = client.generate_from_messages(
    messages=messages,
    temperature=0.2
)
```

### Cancellation

```python
client.llm.cancel()  # Signals the binding to abort generation immediately
```

---

## ⚡ Dynamic Mode: Autonomous Reasoning Effort, Temperature & Token Budgeting

Dynamic Mode is a tri-fold autonomous control system available across `LollmsDiscussion`, `LollmsPersonality`, the `lollms_code` CLI, and the desktop GUI. It continuously adapts model compute, sampling temperature, and token budgets to match task complexity at runtime.

### The Three Pillars of Dynamic Mode

| Pillar | Default Behavior | Dynamic Mode Behavior |
| :--- | :--- | :--- |
| **Reasoning Effort** | Fixed tier (e.g. `medium` or `high` for all turns) — or a unified **0–100** score | Starts deactivated (`none`) for speed; model escalates on-demand up to `high`/`max` via `<effort>` tags (token or 0–100 level) when tackling complex code or logic. |
| **Temperature** | Static float (e.g. `0.3`) | Task-adapted: `0.15` for code generation and Aider patches; `0.70` for dialogue; dynamically shaken up to `0.95` to break out of repetition traps. |
| **Token Ceilings** | Hard cut (e.g. 4096 / 8192) | Auto-calculated (`max_ctx - prompt_tokens - safety_margin`), allowing full-file generation without artificial truncation. |

---

### 1. In `LollmsDiscussion.chat()`

To activate Dynamic Mode in discussion sessions, pass `dynamic_effort=True`. The model can adjust its thinking depth between reasoning rounds using `<effort level="..."/>`:

```python
from lollms_client import LollmsClient, LollmsDiscussion, LollmsDataManager

client = LollmsClient(
    llm_binding_name="ollama",
    llm_binding_config={"model_name": "deepseek-r1:14b"}
)
db_manager = LollmsDataManager("sqlite:///discussion.db")
discussion = LollmsDiscussion.create_new(lollms_client=client, db_manager=db_manager)

# Execute chat turn with autonomous dynamic effort scaling
response = discussion.chat(
    user_message="Analyze this database schema and write an optimized migration script.",
    dynamic_effort=True,
    enable_artefacts=True,
    max_nb_rounds=15,
)
```

**How the Model Controls Its Effort:**
During multi-round deliberation, the model can emit the `<effort>` tag on a new line:
```xml
<effort level="high"/>
<!-- or on the unified 0-100 scale, e.g. <effort level="85"/> -->
```
The stream parser intercepts the tag, strips it from user-visible speech bubbles, and instructs the backend engine (Ollama, vLLM, OpenAI, etc.) to allocate full reasoning capacity starting from the very next round.

Supported effort levels (or pass a unified **0–100** integer, e.g. `<effort level="85"/>` — banded `0`→`none` … `95–100`→`max`):
- `level="none"`: Disables reasoning for fast execution, lookups, and conversational summaries.
- `level="low"`: Light reasoning for moderate validation checks.
- `level="medium"`: Standard deep reasoning for non-trivial logic.
- `level="high"`: Maximum reasoning depth for complex algorithms, proofs, or difficult refactoring.

---

### 2. In `LollmsPersonality.chat()` (Autonomous Agents)

In agentic workflows, Dynamic Mode pairs effort escalation with automatic temperature shifting and context-fitting tokens:

```python
from lollms_client.lollms_personality import LollmsPersonality

agent = LollmsPersonality.from_handbag("./my_coding_agent", lollms_client=client)

result = agent.chat(
    prompt="Refactor the authentication pipeline and write unit tests.",
    dynamic_effort=True,       # Autonomous reasoning escalation
    temperature=None,           # Auto-temperature (0.15 for code / 0.70 for chat)
    n_predict=0,                # Auto-token sizing based on remaining context
    max_reasoning_steps=20,
)
```

---

### 3. In `lollms_code` CLI & GUI

#### CLI Mode
- **Launch Flag**: `lollms-code --dynamic-effort "Implement feature X"`
- **Interactive REPL Slash Command**: Type `/dynamic` to toggle Dynamic Mode on/off at runtime.
- **Fast Effort Level**: Use `/effort dynamic` to switch reasoning to dynamic mode, or `/effort none|low|medium|high` (or a **0–100** score, e.g. `/effort 60`) to pin a fixed tier.

#### NiceGUI Desktop Interface
- **1-Click Header Toggle**: Click the `⚡ Dynamic: ON / OFF` button in the top navigation strip.
- **Fast Effort Selector**: Use the dropdown in the status strip to pick `🔄 Effort: Dynamic`.
- **Settings Dialog**: Navigate to **Agent Behavior & Reasoning Controls** to enable `Dynamic Effort Scaling (<effort level='...'/>)`.

---

## 4. Context Size Management & Measurement

Understanding and managing context windows is critical for preventing truncation and optimizing performance.

### 4.1 Retrieving Available Context Size

The `get_ctx_size()` method returns the maximum context window for the active model, respecting the following priority hierarchy:

**Priority Order:**
1. **Forced Override**: If `forced_context_size` is set in the model profile or via `set_forced_ctx_size()`, this value is returned immediately.
2. **Binding-Specific**: Delegates to the binding's internal `_get_ctx_size()` implementation (e.g., querying Ollama's API or reading GGUF metadata).
3. **Known Models Database**: Looks up the model in `assets/models_ctx_sizes.json` (exact match, then alias, then prefix matching).
4. **Default Fallback**: Returns `default_ctx_size` if configured, otherwise 4096.

```python
# Get context size for active model
ctx_size = client.get_ctx_size()
print(f"Active model context: {ctx_size} tokens")

# Get context size for a specific model (without switching)
ctx_size = client.get_ctx_size(model_name="llama3.1:8b")

# Force a specific context size at runtime (overrides all detection)
client.llm.set_forced_ctx_size(32768)

# Clear forced override to resume auto-detection
client.llm.set_forced_ctx_size(None)
```

**Configuration via Model Profile:**
```python
llm_model_profiles={
    "custom_model": {
        "binding_profile_name": "local_ollama",
        "model_name": "custom-model",
        "forced_context_size": 16384,  # Hard limit override
        "is_default": True
    }
}
```

### 4.2 Measuring Actual Token Usage

To measure the **actual** number of tokens in a text payload (prompt, discussion history, or generated content), use `count_tokens()`. This performs real tokenization using the active model's tokenizer, not estimation.

```python
# Measure a simple string
prompt = "Explain quantum computing in detail."
token_count = client.count_tokens(prompt)
print(f"Prompt uses {token_count} tokens")

# Measure conversation history
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi there!"}
]
total_tokens = sum(client.count_tokens(m["content"]) for m in messages)
print(f"Conversation history: {total_tokens} tokens")

# Measure image tokens (multimodal models)
image_path = "path/to/image.jpg"
image_tokens = client.count_image_tokens(image_path)
print(f"Image consumes {image_tokens} tokens")
```

### 4.3 Practical Context Management

Combine measurement with limits to implement safety checks:

```python
def safe_generate(client, prompt, system_prompt="", safety_margin=512):
    """Generate text with automatic context overflow protection."""

    # 1. Get limit
    max_ctx = client.get_ctx_size()
    if max_ctx is None:
        max_ctx = 4096  # Conservative fallback

    # 2. Measure actual usage
    prompt_tokens = client.count_tokens(prompt)
    system_tokens = client.count_tokens(system_prompt) if system_prompt else 0
    used_tokens = prompt_tokens + system_tokens

    # 3. Calculate available space for generation
    available = max_ctx - used_tokens - safety_margin

    if available <= 0:
        raise ValueError(
            f"Context overflow: {used_tokens} tokens used, "
            f"exceeds limit of {max_ctx} with safety margin."
        )

    # 4. Set generation limit
    return client.generate_text(
        prompt=prompt,
        system_prompt=system_prompt,
        n_predict=min(4096, available)  # Cap at available space
    )

# Usage
response = safe_generate(client, long_document_prompt)
```

### 4.4 Token Counting Caching

The client implements an **MD5-based in-memory cache** for `count_tokens()` to prevent redundant backend calls:

```python
# First call: hits the LLM backend (slow)
count1 = client.count_tokens("Very long text...")

# Second call with identical text: returns cached result (instant)
count2 = client.count_tokens("Very long text...")

assert count1 == count2  # Same result, zero network overhead
```

**Note:** The cache is in-memory only and resets when the client restarts. For persistent caching across sessions, implement your own disk-based wrapper.

---

## 5. Image Generation with TTI Bindings

### Classic Mode: Raw Bytes

```python
# Generate image
image_bytes = client.generate_image(
    prompt="A cyberpunk cat riding a motorcycle, neon lights, 8k",
    negative_prompt="blurry, low quality",
    width=1024,
    height=1024
)

with open("output/cat.png", "wb") as f:
    f.write(image_bytes)

# Edit image
edited_bytes = client.edit_image(
    images="input/photo.png",
    prompt="Turn the sky into a sunset",
    mask="input/mask.png"
)
```

### Omni Mode: Text + Images

Modern engines like vLLM-Omni can return descriptive text alongside images:

```python
result = client.generate_omni(
    prompt="Generate an image of a whale swimming through clouds above a city, and describe the mood.",
    width=1024,
    height=1024,
    modalities=["text", "image"]
)

print("Narration:", result.text)
for idx, img_bytes in enumerate(result.images):
    with open(f"output/whale_{idx}.png", "wb") as f:
        f.write(img_bytes)
```

---

## 4.5 Music & Full Song Generation (TTM with MiniMax Music 3)

The library provides first-class support for Text-to-Music (TTM) and complete song generation via the dedicated `diffusers` TTM binding (running a multi-user daemon on port `9637`):

```python
from lollms_client import LollmsClient, LollmsBindingProfile, LollmsModelProfile

client = LollmsClient(
    ttm_binding_profiles={
        "local_ttm": LollmsBindingProfile(
            name="local_ttm",
            binding_name="diffusers",
            binding_config={"host": "127.0.0.1", "port": 9637, "auto_start_server": True}
        )
    },
    ttm_model_profiles={
        "minimax_music": LollmsModelProfile(
            name="minimax_music",
            binding_profile_name="local_ttm",
            model_name="MiniMaxAI/MiniMax-Music3",
            is_default=True
        )
    }
)

# 1. Generate instrumental music
music_bytes = client.generate_music(
    prompt="Chill lo-fi study beat, gentle piano chords, vinyl crackle, warm bass",
    duration=30
)

# 2. Generate full song with vocals from lyrics
song_bytes = client.generate_song_from_lyrics(
    prompt="Energetic synthwave pop, driving bass, female lead vocals",
    lyrics="[Verse]\nNeon lights in the dark\n[Chorus]\nIgnite the spark",
    duration=60
)

with open("output/song.wav", "wb") as f:
    f.write(song_bytes)
```

---

## 4.6 Video Generation (TTV)

The Text-to-Video (TTV) modality generates video bytes (`mp4`) from a text prompt, and — on capable bindings — supports optional lip-sync and first/last-frame interpolation. It uses the same two-tier profile system as every other modality. See the full guide in [`docs/TTV_VIDEO_GENERATION.md`](../../docs/TTV_VIDEO_GENERATION.md).

### Configure TTV Profiles

```python
from lollms_client import LollmsClient

client = LollmsClient(
    ttv_binding_profiles={
        "local_ttv": {
            "binding_name": "diffusers",
            "binding_config": {"host": "127.0.0.1", "port": 14212, "auto_start_server": True},
        },
    },
    ttv_model_profiles={
        "svd": {
            "binding_profile_name": "local_ttv",
            "model_name": "stabilityai/stable-video-diffusion-img2vid-xt",
            "is_default": True,
        },
    },
)
```

### Text-to-Video

```python
video_bytes = client.generate_video(
    prompt="waves crashing on a rocky shore at sunset, cinematic",
    # optional kwargs a binding may honor:
    # negative_prompt="blurry, static", seed=42, fps=24, width=1024, height=576,
    # num_frames=64, num_inference_steps=25, guidance_scale=7.5
)

with open("output/shore.mp4", "wb") as f:
    f.write(video_bytes)
```

### Switching Bindings at Runtime

```python
# Lazy-load a different TTV model profile (reuses cache on later switches)
client.switch_ttv("svd")

# Legacy alias
client.mount_ttv("svd")
```

### Optional Capabilities (Opt-In per Binding)

Not every binding can do every task. Query capabilities before calling optional methods — the default base-class implementation **raises `NotImplementedError`**.

```python
caps = client.ttv.get_capabilities()
# {"text_to_video": True, "image_to_video": True, "lipsync": bool, "first_last_frame": bool}

if client.ttv.supports_lipsync():
    lipsync_bytes = client.ttv.generate_lipsync_video(
        image="portrait.png",          # path or raw bytes
        audio="speech.wav",            # path or raw bytes
        prompt="the subject speaks calmly",
    )

if client.ttv.supports_first_last_frame():
    flf_bytes = client.ttv.generate_video_first_and_last_frame(
        prompt="a flower blooming",
        start_image="bud.png",
        end_image="bloom.png",
    )
```

> Both `MediaInput` parameters accept either a filesystem `str`/`Path` **or** raw `bytes` (pass `image_ext` / `audio_ext` when using raw bytes).

### Model Discovery & Installation

```python
from lollms_client.lollms_ttv_binding import list_binding_models

# List models supported by a binding without instantiating a full client
models = list_binding_models(
    ttv_binding_name="diffusers",
    ttv_binding_config={"host": "127.0.0.1", "port": 14212},
)

# Download / install from the binding's model zoo
client.ttv.install_model("stabilityai/stable-video-diffusion-img2vid-xt")
client.ttv.pull_model("stabilityai/stable-video-diffusion-img2vid-xt")
```

### Available Bindings

Run `list_bindings("ttv")` (from `lollms_bindings_utils`) to enumerate installed TTV bindings. The repository ships with `diffusers`, `lollms`, `lollms_minimax_h3`, `minimaxh3`, `novita_ai_ttv`, `sd.cpp`, and `vllm_omni`.

### VRAM & Multi-Process

- TTV bindings run as their own server (via `auto_start_server` / a fixed port), so they participate in **cooperative VRAM management** — enabling `cooperative_vram_management=True` lets the LLM/TTI free VRAM before the TTV server loads its model.
- Multiple processes can share one TTV daemon by pointing multiple binding profiles at the same `host`/`port` (see the Phenix shared-daemon architecture).

---

## 5. Agentic Tool Calling

Enable autonomous tool use with `generate_with_tools`:

```python
def get_weather(location: str) -> dict:
    """Fetches the weather for a given location."""
    return {"location": location, "temperature": "22C", "condition": "Sunny"}

weather_tool = {
    "name": "get_weather",
    "description": "Get the current weather in a given location",
    "parameters": [
        {"name": "location", "type": "str", "description": "The city and state", "optional": False}
    ],
    "callable": get_weather
}

result = client.generate_with_tools(
    prompt="What should I wear today in Paris?",
    tools=[weather_tool],
    max_tool_rounds=5,
    temperature=0.7
)

print("Final Answer:", result["response"])
print("Tool Calls:", result["tool_calls"])
print("Tool Results:", result["tool_results"])
```

---

## 6. Advanced Text Processing & Helper Functions

The `LollmsTextProcessor` (accessible via `client.llm.tp` or client wrapper methods) provides robust utilities for code generation, structured output, and content extraction.

### Code Editing (`edit_code`)

Efficiently patches existing code using structured diffs rather than full regeneration:

```python
original_code = """
def calculate_total(items):
    total = 0
    for item in items:
        total += item['price']
    return total
"""

instruction = "Add type hints, a docstring, and handle the case where items is empty."

result = client.llm.tp.edit_code(
    original_code=original_code,
    edit_instruction=instruction,
    language="python",
    temperature=0.1
)

if result["success"]:
    print("Patched Code:")
    print(result["content"])
    print(f"Lines changed: {result.get('lines_changed', 'N/A')}")
else:
    print("Edit failed:", result.get("error"))
```

### Multi-File Code Generation (`generate_codes`)

Generate multiple code files in one pass:

```python
files_spec = [
    {"name": "main.py", "description": "Entry point with Flask app"},
    {"name": "models.py", "description": "SQLAlchemy database models"},
    {"name": "utils.py", "description": "Helper functions for validation"}
]

result = client.generate_codes(
    prompt="Create a simple REST API for a todo list",
    files_spec=files_spec,
    temperature=0.2
)

# result is a dict: {"main.py": "code...", "models.py": "code...", ...}
for filename, code in result.items():
    print(f"--- {filename} ---")
    print(code)
```

### Single Code Generation (`generate_code`)

```python
code = client.generate_code(
    prompt="Write a Python function to calculate Fibonacci numbers using memoization",
    language="python",
    temperature=0.1
)
print(code)
```

### Tag-Based Extraction (`generate_with_tag`)

Extract specific content blocks while allowing the LLM to "think out loud":

```python
prompt = """
Given the following database schema:
Table users (id, name, email, created_at)
Table orders (id, user_id, amount, status)

Write a query to find the top 5 users by total order amount.
"""

sql_query = client.generate_with_tag(
    prompt=prompt,
    tag="sql_query",
    temperature=0.1
)

print("Extracted SQL:")
print(sql_query)
```

### Multi-Tag Extraction (`generate_with_tags`)

Generate structured documents with multiple sections:

```python
prompt = "Create a simple Python REST API using Flask with a main file and a utils file."

files_dict = client.generate_with_tags(
    prompt=prompt,
    temperature=0.2
)

# Returns: {"main.py": "...", "utils.py": "..."}
for filename, code in files_dict.items():
    print(f"--- {filename} ---")
    print(code)
```

### Structured JSON Generation (`generate_structured_content`)

Force valid JSON conforming to a schema:

```python
schema = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
        "confidence": {"type": "number"},
        "keywords": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["sentiment", "confidence"]
}

result = client.generate_structured_content(
    prompt="Analyze: 'I love this new feature, it works great!'",
    schema=schema,
    max_retries=3
)
# Returns: {"sentiment": "positive", "confidence": 0.95, "keywords": ["love", "great"]}
```

### Pydantic Model Generation (`generate_structured_content_pydantic`)

```python
from pydantic import BaseModel
from typing import List

class SentimentResult(BaseModel):
    sentiment: str
    confidence: float
    keywords: List[str]

result = client.generate_structured_content_pydantic(
    prompt="Analyze the sentiment of: 'I love this new feature!'",
    model=SentimentResult
)
# Returns a validated SentimentResult instance
```

### Long Context Processing

Handle documents exceeding the context window via automatic chunking and synthesis:

```python
long_text = open("large_document.txt").read()

summary = client.long_context_processing(
    text_to_process=long_text,
    contextual_prompt="Summarize the key legal risks mentioned in this document.",
    processing_type="text",
    chunk_size_ratio=0.5,  # Use 50% of context window per chunk
    overlap_ratio=0.1      # 10% overlap between chunks
)
```

### Question Answering Helpers

```python
# Boolean yes/no
is_true = client.yes_no(
    question="Is Python a compiled language?",
    context="Python is an interpreted language."
)

# Multiple choice
answers = ["Paris", "London", "Berlin", "Madrid"]
index = client.multichoice_question(
    question="What is the capital of France?",
    possible_answers=answers
)
print(f"Answer: {answers[index]}")

# Ranking
ranked_indices = client.multichoice_ranking(
    question="Rank these programming languages by performance (fastest first):",
    possible_answers=["Python", "C++", "JavaScript", "Rust"]
)
```

### Code Block Extraction

```python
text_with_code = """
Here's the solution:
```python
def hello():
    print("world")
```
And some explanation.
"""

blocks = client.extract_code_blocks(text_with_code)
# Returns: [{"language": "python", "code": "def hello():\n    print(\"world\")"}]
```

### Dynamic Skill & Note Generation

Agents can learn continuously by creating persistent skills and notes during conversation turns:

```python
# Streaming callback with secondary channel handling
from lollms_client.lollms_types import MSG_TYPE

def my_stream_listener(chunk: str, msg_type: MSG_TYPE, meta: dict):
    if msg_type == MSG_TYPE.MSG_TYPE_SKILL_CHUNK:
        print(f"[Skill Streaming: {meta.get('title')}] {chunk}", end="", flush=True)
    elif msg_type == MSG_TYPE.MSG_TYPE_SKILL_DONE:
        print(f"\n[Skill Complete] {meta.get('title')} saved.")
    elif msg_type == MSG_TYPE.MSG_TYPE_CHUNK:
        print(chunk, end="", flush=True)
    return True

# If the personality is loaded from a Handbag, skills are saved to handbag/skills/
# If manual/stateless, skills are saved as discussion workspace artefacts.
response = discussion.chat(
    user_message="Teach yourself how to format YouTube Shorts and save it as a skill.",
    streaming_callback=my_stream_listener
)
```

### Thinking Block Extraction & Streaming

When using reasoning models (DeepSeek-R1, OpenAI o-series, GLM-5.3-Flash, Qwen), the client separates thoughts during streaming and preserves `<think>` tags:

```python
from lollms_client.lollms_types import MSG_TYPE

def stream_callback(chunk: str, msg_type: MSG_TYPE):
    if msg_type == MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK:
        print(f"\033[90m{chunk}\033[0m", end="", flush=True)  # Grey thought stream
    elif msg_type == MSG_TYPE.MSG_TYPE_CHUNK:
        print(chunk, end="", flush=True)  # Final answer
    return True

# Responses retain visible <think>...</think> tags
response = client.generate_text(
    "How many r's in strawberry?",
    streaming_callback=stream_callback,
    reasoning_effort="high"
)

# Extract reasoning traces cleanly
thoughts = client.extract_thinking_blocks(response)

# Strip thinking blocks when reprompting in conversations
clean_response = client.remove_thinking_blocks(response)
```

### Video Input Comprehension

Send videos directly to multimodal models (e.g. Qwen2.5-VL, GLM-5.3-Flash):

```python
# Check video capability
if client.has_video_capability():
    response = client.generate_text(
        prompt="Describe the actions in this video clip.",
        videos=["path/to/clip.mp4"]  # Accepts local file path, URL, or base64
    )
    print(response)
```

---

## 🚀 vLLM Server Mutualization & Recipe Presets

The `vllm` binding allows multiple independent processes (WebUI, CLI agents, background workers) to share a single GPU-resident vLLM model daemon. The first process automatically starts the OpenAI-compatible server on a dedicated port, and all subsequent processes attach to it with zero VRAM overhead.

### Using Recipe Presets in Code & Front-Ends

You can configure models using pre-validated optimization recipes directly via the `preset` parameter:

```python
from lollms_client import LollmsClient, LollmsBindingProfile, LollmsModelProfile

client = LollmsClient(
    llm_binding_profiles={
        "vllm_shared": LollmsBindingProfile(
            name="vllm_shared",
            binding_name="vllm",
            binding_config={"gpu_memory_utilization": 0.90}
        )
    },
    llm_model_profiles={
        # 1. DeepSeek R1 with Native Multi-Token Prediction (MTP)
        "deepseek_r1": LollmsModelProfile(
            name="deepseek_r1",
            binding_profile_name="vllm_shared",
            model_name="deepseek-ai/DeepSeek-R1",
            routing_config={"preset": "deepseek_r1_mtp"},
            is_default=True
        ),
        # 2. Qwen2.5-Coder with FP8 Quantized KV Cache
        "qwen_coder": LollmsModelProfile(
            name="qwen_coder",
            binding_profile_name="vllm_shared",
            model_name="Qwen/Qwen2.5-Coder-32B-Instruct",
            routing_config={"preset": "qwen2_5_coder_fp8_kv"}
        ),
        # 3. Consumer Low-VRAM (Single 24GB RTX 3090/4090)
        "local_coder": LollmsModelProfile(
            name="local_coder",
            binding_profile_name="vllm_shared",
            model_name="Qwen/Qwen2.5-Coder-7B-Instruct",
            routing_config={"preset": "low_vram_consumer"}
        )
    }
)
```

### Front-End Integration Guide (LoLLMS WebUI & NiceGUI)

Front-end applications can discover all available presets dynamically:

```python
from lollms_client.lollms_bindings_utils import get_binding_desc

desc = get_binding_desc("vllm", "llm")
presets = desc.get("presets", [])

# Render dropdown in your settings UI
preset_choices = {p["id"]: f"{p['title']} — {p['description']}" for p in presets}

def on_select_preset(preset_id: str):
    selected_preset = next(p for p in presets if p["id"] == preset_id)
    # Automatically pre-fill the form fields with recipe parameters
    for param_name, param_val in selected_preset["parameters"].items():
        update_ui_field(param_name, param_val)
```

### Strict Parameter Cleanliness Mandate
The binding guarantees that any parameter with a value of `None`, `""`, or `False` (for boolean flags) is **never passed** to the `vllm.entrypoints.openai.api_server` command line, ensuring zero argument parsing crashes.

---

## 7. VLM as a Tool (Vision Fallback)

When your primary model lacks vision capabilities, the `vlm_query` tool enables on-demand image analysis:

```python
# The LollmsDiscussion chat loop automatically mounts vlm_query if:
# 1. enable_vlm_query=True is passed to chat()
# 2. Active binding does NOT support vision
# 3. Another binding in lc.llms DOES support vision

result = client.chat(
    discussion,
    enable_vlm_query=True,
    images=["path/to/image.jpg"]
)
```

The LLM can then call `tool_vlm_query(image_index=0, query="What objects are in this image?")` to delegate vision tasks to a secondary VLM binding.

---

## 8. Binding Discovery & Inspection

### List Available Bindings

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager
from lollms_client.lollms_tti_binding import LollmsTTIBindingManager

llm_manager = LollmsLLMBindingManager()
print("Available LLM Bindings:", llm_manager.get_available_bindings())

tti_manager = LollmsTTIBindingManager()
print("Available TTI Bindings:", tti_manager.get_available_bindings())
```

### Inspect Binding Requirements

```python
from lollms_client.lollms_bindings_utils import get_binding_desc
import json

description = get_binding_desc("ollama", binding_type="llm")
print(json.dumps(description, indent=2))
```

---

## 9. Cooperative VRAM Management

For systems with limited VRAM, enable cooperative unloading to automatically free memory when switching modalities:

```python
client = LollmsClient(
    llm_binding_name="ollama",
    tti_binding_name="diffusers",
    cooperative_vram_management=True  # Unloads TTI when using LLM, and vice versa
)
```

---

## 10. Writing a New TTI Binding

Every TTI binding lives under `tti_bindings/<binding_name>/` and must expose:

- An `__init__.py` defining `BindingName = "YourBindingClass"` and the class itself, subclassing `LollmsTTIBinding`.
- A `description.yaml` declaring `global_input_parameters` and `model_input_parameters`.
- Implementations for `generate_image`, `edit_image`, `list_services`, `get_settings`, `set_settings`, and `list_models`.
- Optionally, override `generate()` for omni-support (set `supports_omni=True` in `__init__`).

```python
# tti_bindings/my_binding/__init__.py
from lollms_client.lollms_tti_binding import LollmsTTIBinding

BindingName = "MyBinding"

class MyBinding(LollmsTTIBinding):
    def __init__(self, **kwargs):
        super().__init__(binding_name="my_binding", supports_omni=False, **kwargs)

    def generate_image(self, prompt, negative_prompt="", width=512, height=512, **kwargs) -> bytes:
        # Implementation here
        pass

    def edit_image(self, images, prompt, negative_prompt="", mask=None, width=None, height=None, **kwargs) -> bytes:
        pass

    def list_services(self, **kwargs): ...
    def get_settings(self, **kwargs): ...
    def set_settings(self, settings, **kwargs): ...
    def list_models(self): ...
```

## ⏱️ Discussion Timestamps & Metadata

Every `LollmsDiscussion` carries two automatically maintained timestamps and a
free-form JSON metadata bag. Both are stored on the discussion row itself and
are exposed through the standard discussion API.

### Timestamps

| Field        | Type     | Meaning                                                     |
|--------------|----------|-------------------------------------------------------------|
| `created_at` | datetime | Set once at creation time. Never modified afterwards.        |
| `updated_at` | datetime | Bumped automatically on **every** mutation (message add, delete, title change, metadata set/remove, branch switch, memory update, prune, image add/remove, etc.). |

Both are stored as **UTC** datetimes. `LollmsDataManager.list_discussions()`
returns them as first-class keys `created_at` / `updated_at` on each summary row,
and discussions are ordered by `updated_at DESC` by default.

Because SQLAlchemy's `onupdate=` hook fires on every dirty UPDATE to the row,
any caller that persists a mutation through the normal commit path
(`discussion.commit()`, `discussion.touch()`, `<setter>` helpers) inherits the
`updated_at` bump for free — **no manual timestamping required**.

### Discussion Metadata

Discussions expose a free-form JSON metadata bag stored on the row itself
(`discussions.discussion_metadata`). External applications can embed identity,
tenancy, tracing, or tagging data without touching the LLM context.

```python
from lollms_client import LollmsClient, LollmsDiscussion, LollmsDataManager

client = LollmsClient(llm_binding_name="ollama")
db_manager = LollmsDataManager("sqlite:///discussion.db")
disc = LollmsDiscussion.create_new(lollms_client=client, db_manager=db_manager)

# --- write ---
disc.set_metadata_item("tenant_id", "acme-corp")
disc.set_metadata_item("trace_id", "trc_9f3a2c")
disc.set_metadata_item("tags", ["support", "billing"])

# --- read ---
assert disc.metadata.get("tenant_id") == "acme-corp"
assert disc.metadata.get("missing") is None

# --- list all ---
print(dict(disc.metadata))
# {'tenant_id': 'acme-corp', 'trace_id': 'trc_9f3a2c', 'tags': ['support', 'billing']}
```

**Semantics**
- Values are stored as JSON — scalars, lists, dicts are all fine.
- Every `set_metadata_item` call triggers a row UPDATE and therefore bumps
  `updated_at` automatically.
- Metadata is **not** injected into the prompt / LLM context. It is application
  state only.
- Setting a key to `None` stores `null` (reassign the metadata dict without the
  key to delete it).

### Migration

`discussions.discussion_metadata`, `created_at`, and `updated_at` are added
idempotently at startup (`LollmsDataManager.create_and_migrate_tables()`),
so pre-existing `.db` files upgrade transparently — no dump/restore needed.

### Legacy discussions (pre-timestamp rows)

Discussions created before `created_at` / `updated_at` were introduced are
handled transparently:

- On **first load** (`LollmsDataManager.get_discussion()`), any missing
  `created_at` is back-filled with the current UTC time, and any missing
  `updated_at` is set to `created_at`. The back-fill is committed to the
  database once, so subsequent reads return real datetimes — no repeated
  migration cost.
- `list_discussions()` and `search_discussions()` coerce any NULL timestamp
  to the sentinel `1970-01-01T00:00:00` (naive UTC) so sorting by
  `updated_at DESC` never raises and legacy rows sort last.
- `commit()` / `touch()` also back-fill both timestamps as a side-effect of
  the normal mutation path, so any user edit upgrades the row automatically.
- **No user action is required** — old `.db` files just work.

---

## 🔄 Turn Checkpointing & Resumption

`lollms_client` features native round-end state checkpointing across both `LollmsDiscussion` and `LollmsPersonality`.

- **Atomic Checkpoints**: At each round's end, tool results, artifact state, and virtual history are committed immediately to SQLite or JSON checkpoints.
- **Turn Resumption**: Call `discussion.resume_turn()` or `personality.chat(..., resume_turn=True)` to resume an interrupted turn from its exact round without repeating previously executed tools or recreating already written files.
- **Immediate Disk Materialization**: When an `<artifact>` closing tag arrives, the file is written to disk immediately, protecting work even during lengthy multi-minute tasks.

## Binding Commands

Bindings can expose management commands that are discovered and dispatched by
the binding manager and host UIs. A command requires **three aligned pieces**:

1. **YAML declaration** — in the binding's `description.yaml`, under the
   top-level `commands` key. Each entry declares `name`, `title`,
   `description`, `parameters` (with `mandatory` flags and defaults), and an
   `output` schema.
2. **Matching method** — the binding class must implement a public method with
   **exactly the same name** as the YAML `commands[].name` entry. The manager
   dispatches commands by calling `binding.<command_name>(**params)`.
3. **Dict return contract** — command methods must return a
   `{"status": bool, "message": str}` dict (optionally with extra keys such as
   `data`). Returning a bare `bool` breaks UI rendering.

Example (from the `llama_cpp_server` LLM binding):

```yaml
commands:
  - name: update
    title: Update llama.cpp Binaries
    description: "Downloads and reinstalls the latest llama.cpp server binaries."
    parameters: []
    output:
      - name: status
        type: bool
      - name: message
        type: str
```

```python
def update(self) -> dict:
    try:
        ...
        return {"status": True, "message": "llama.cpp binaries updated."}
    except Exception as e:
        return {"status": False, "message": f"Update failed: {e}"}
```

The `whisper` STT binding follows the same contract with `status`, `ps`,
`kill`, and `restart` commands for managing its shared daemon.