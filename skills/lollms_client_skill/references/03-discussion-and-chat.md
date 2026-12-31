
# 03 — LollmsDiscussion: stateful chat, branching, persistence

## Construction and system prompt

```python
from lollms_client import LollmsClient, LollmsDiscussion

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
)

discussion = LollmsDiscussion(client)          # NO system_prompt= argument
discussion.system_prompt = "You are a concise tutor."   # property assignment
```

## The `chat()` return contract

`chat()` returns a **dict**. The complete key set you can rely on:

| Key | Meaning |
|---|---|
| `ai_message` | `LollmsMessage` — the assistant reply. Read `.content` |
| `user_message` | `LollmsMessage` — the appended user turn |
| `sources` | RAG / web sources used for this turn |
| `artefacts` | dict of workspace artefacts produced this turn |
| `memory_report` | what the memory subsystem did (if enabled) |
| `dream_report` | background dream-cycle summary (if enabled) |
| `was_cancelled` | bool — the turn was cancelled |
| `tti_available` | bool — an image binding is available |

```python
res = discussion.chat("Explain Python generators.")
print(res["ai_message"].content)
```

## Optional keyword arguments

`chat()` accepts the boolean flags documented in `04-chat-flags.md`, plus
`tools`, `streaming_callback`, `system_prompt_override`-style per-turn knobs,
and `show_thinking`. Every flag is optional; defaults matter — see the flag
reference before assuming behaviour.

Two surfaces exist:

- **Client / discussion surface** — `client.chat(discussion, ...)` and
  `discussion.chat(...)` accept identical keyword arguments.
- **Personality surface** — `LollmsPersonality.chat(...)` forwards the same
  kwargs.

## Message tree and branching

`LollmsDiscussion` stores messages as a tree (`parent_id` links), so a
conversation can fork without losing history.

- `add_message(role, content, ...)` — append to the active branch tip.
- `fork_from(message_id)` — start a new branch from an earlier message.
- `switch_branch(branch_id)` — make another branch active.
- `get_branch(tip)` — walk back from a tip to collect the linear history.
- `regenerate_branch(...)` — replace the last assistant reply with a fresh one.
- `merge_branch(...)`, `compare_branches(...)`, `remove_branch(...)`.

```python
first_reply = discussion.chat("Give me a one-line tagline.")
forked = discussion.fork_from(first_reply["ai_message"].id)
discussion.chat("Now write a tagline in French.")
discussion.switch_branch(other_branch_id)
```

## Persistence

A discussion can be backed by a SQLite database (`discussion.db`) using
`LollmsDataManager`. Reloading restores the full message tree, branch pointers,
artefacts, and compression markers.

```python
discussion.save(db_path="discussion.db")      # save
discussion = LollmsDiscussion.load(client, db_path="discussion.db")  # restore
```

## Workspace and artefacts

A discussion carries a workspace (cwd) where artefact tags write files. See
`07-artefacts-workspace.md`. `discussion.artefacts` is the dict of artefacts
produced so far.

## Mixin layout (where behaviour lives)

`src/lollms_client/lollms_discussion/` is split into mixins:

| Mixin | Responsibility |
|---|---|
| `_mixin_core.py` | construction, message creation |
| `_mixin_chat.py` | the `chat()` loop, tool execution, warm-up events |
| `_mixin_prompt.py` | system prompt assembly, tool advertisement |
| `_mixin_history.py` | message-tree walking, branch switching |
| `_mixin_branch.py` | fork / merge / compare / remove |
| `_mixin_memory.py` | memory integration |
| `_mixin_compression.py` | context compression |
| `_mixin_web.py` | web search integration |
| `_mixin_workshop.py` | artefact / workspace editing |
| `_mixin_delegation.py` | sub-agent delegation |

## Common mistakes

1. Passing `system_prompt=` to the constructor — it is ignored; assign the
   property instead.
2. Treating `chat()` as returning a string — it returns a dict.
3. Reading `res["content"]` instead of `res["ai_message"].content`.
4. Assuming a turn ends when the model stops writing — in agentic mode turns
   end only on `<done/>` (see `11-agentic-and-workflows.md`).

## Deep References

- `src/lollms_client/lollms_discussion/_mixin_chat.py`
- `src/lollms_client/lollms_discussion/_mixin_history.py`
- `src/lollms_client/lollms_discussion/_mixin_branch.py`
- `src/lollms_client/lollms_discussion/METADATA.md`
- `docs/BRANCHING.md`
- `docs/DISCUSSION_RESTRICTION_DEFAULTS.md`
