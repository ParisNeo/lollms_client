---
name: Lollms Discussion and Chat
description: Drive stateful conversations with LollmsDiscussion — message tree, branching, chat() result dict, workspace, compression, and persistence.
author: ParisNeo
version: 1.0.0
category: lollms_client/conversation
tags: [lollms_client, discussion, chat, branching, history, context, workspace]
visibility: loadable
modifiable: true
---

# Lollms Discussion and Chat

**When to use this skill**
- You need a multi-turn conversation rather than one-shot generation.
- You must branch, fork, merge, or navigate alternative replies.
- You are wiring persistence, workspaces, or context compression.

Verified against `lollms_discussion/_mixin_core.py`, `_mixin_branch.py`,
`_mixin_chat.py`, `_message.py` and `docs/BRANCHING.md`.

---

## 1. Construction

```python
from lollms_client import LollmsClient, LollmsDiscussion

client = LollmsClient(
    llm_binding_profiles={"local": {"binding_name": "ollama", "binding_config": {"host_address": "http://localhost:11434"}}},
    llm_model_profiles={"default": {"binding_profile_name": "local", "model_name": "llama3.1:8b", "is_default": True}},
)

discussion = LollmsDiscussion(client)
discussion.system_prompt = "You are a terse, precise assistant."
```

Real signature (`CoreMixin.__init__`):

```text
LollmsDiscussion(
    lollmsClient,
    db_manager=None,
    discussion_id=None,
    db_discussion_obj=None,
    autosave=False,
    max_context_size=None,
    memory_manager=None,
    internet_config=None,
    workspace_path=None,
    auto_create_db=True,
    auto_sync_workspace=True,
)
```

### ⚠️ The two most common mistakes

1. **`system_prompt` is a property, not an argument.** `LollmsDiscussion(client,
   system_prompt="…")` raises `TypeError`. Assign `discussion.system_prompt = "…"`.
2. **`chat()` returns a `dict`, not a string.** The answer is
   `result["ai_message"].content`.

Workspace layout created automatically:

- Managed mode (no `workspace_path`): `./data_workspace/discussions/<id>/` with
  `workspace_data/`, `artefacts_metadata/` and an auto-created `discussion.db`.
- Agentic mode (`workspace_path="..."` supplied): that directory **is** the data
  root, artefact versioning is disabled, and deep disk scanning is skipped
  (bookkeeping goes to a sibling `<name>_artefacts/`). The path is persisted in
  `discussion_metadata["workspace_path"]` so it is restored on reload.

---

## 2. Messages

```python
from lollms_client import LollmsDiscussion

msg = discussion.add_message(
    sender="user",
    sender_type="user",
    content="What is an RPC?",
)
print(msg.id)
```

`LollmsMessage` fields: `id`, `discussion_id`, `parent_id`, `sender`,
`sender_type`, `content`, `thoughts`, `scratchpad`, `tokens`, `binding_name`,
`model_name`, `generation_speed`, `created_at`, `metadata`.

Image helpers on both the message and the discussion:

```python
msg.add_image("diagram.png")
msg.add_images(["a.png", "b.png"])
msg.get_all_images()
msg.get_active_images()
msg.toggle_image_activation("diagram.png")

discussion.add_discussion_image("chart.png")
discussion.get_discussion_images()
discussion.toggle_discussion_image_activation("chart.png")
discussion.remove_discussion_image("chart.png")
```

Navigation / mutation: `get_message(id)`, `get_branch(id)`,
`get_all_messages_flat()`, `remove_message(id)`, `delete_message(id)`,
`commit()`, `touch()`, `close()`, `create_new()`, `from_messages(...)`.

---

## 3. Running a turn

```python
result = discussion.chat("Explain REST constraints in three bullets.")

print(result["ai_message"].content)   # the answer
print(result["sources"])              # RAG / web citations
print(result["artefacts"])            # files created or modified
print(result["was_cancelled"])        # True if cancel_generation() fired
```

### Return contract

| Key | Type | Meaning |
|---|---|---|
| `user_message` | `LollmsMessage` | the user turn |
| `ai_message` | `LollmsMessage` | the assistant turn (`.content` is the answer) |
| `sources` | `list[dict]` | RAG / web search citations |
| `artefacts` | `list[dict]` | files created or updated this turn |
| `memory_report` | `dict` | memory operations, includes `searches` |
| `dream_report` | `dict \| None` | auto-dream consolidation result |
| `was_cancelled` | `bool` | cancellation observed |
| `tti_available` | `bool` | image generation reachable |

### The `chat()` argument surface

```python
discussion.chat(
    user_message,                # positional, required
    personality=None,            # a LollmsPersonality / Agent
    branch_tip_id=None,          # continue from a specific branch tip
    tools=None,                  # dict of tools OR list of tool names
    add_user_message=True,
    images=None,                 # list of paths / base64 / data URLs
    streaming_callback=None,     # cb(chunk, MSG_TYPE, meta) -> bool
    max_nb_rounds=None,          # defaults to 20; <=0 or inf = infinite
    tolerance_level="strict",
    memory_manager=None,
    context_compaction_threshold=0.85,
    context_compression_threshold=0.95,
    think=None,
    reasoning_effort=None,       # "minimal"|"low"|"medium"|"high"|"max" OR 0-100 int (banded)
    reasoning_summary=None,      # "auto" | "concise" | "detailed"
    shell_autonomy_level="safe",
    python_autonomy_level="safe",
    confirm_handler=None,        # cb(...) for risky operations
    event_mode=EventMode.PROCESSING_TAG_MODE,
    **kwargs,                    # forwarded to the binding (temperature, ...)
)
```

`max_reasoning_steps` still works as a deprecated alias of `max_nb_rounds`.

**Effort is a unified 0–100 scale.** Pass `reasoning_effort=70` (or any int 0–100)
instead of a token: `0`→`none`, `1–19`→`minimal`, `20–39`→`low`, `40–69`→`medium`,
`70–94`→`high`, `95–100`→`max`, then projected onto the model's
`supported_reasoning_efforts`. The `<effort level="..."/>` tag (with
`dynamic_effort=True`) accepts a numeric level too (`<effort level="70"/>`).

**`<done/>` is the only termination signal.** A round that produces prose
without `<done/>` is treated as non-compliant: the loop injects a correction and
continues. Pass `enforce_end_tag=True` to make this strict from round 1.

### Streaming

```python
def on_chunk(chunk, msg_type=None, meta=None):
    print(chunk, end="", flush=True)
    return True          # return False to abort

discussion.chat("Count to five.", streaming_callback=on_chunk)
```

### Cancellation and resumption

```python
discussion.cancel_generation()
discussion.is_generation_cancelled()
discussion.reset_cancel_state()

discussion.has_resumable_turn()
discussion.resume_turn()
discussion.submit_form_response(form_id, answers)
```

---

## 4. Branching

The conversation is a **tree**, not a list. Every message has a `parent_id`; a
branch is a path root → leaf; `active_branch_id` is the current tip.

```python
msg_user = discussion.add_message(sender="user", sender_type="user", content="What is an RPC?")
msg_ai = discussion.add_message(
    sender="assistant", sender_type="assistant",
    content="Remote Procedure Call.", parent_id=msg_user.id,
)

# Fork an alternative path from the user message
alt = discussion.fork_from(
    message_id=msg_user.id,
    label="REST instead",
    initial_content="Actually, explain REST.",
)

discussion.switch_branch(msg_ai.id)      # back to the RPC path
discussion.switch_to_sibling(alt.id)     # jump to the sibling reply
```

Full branch API:

| Method | Purpose |
|---|---|
| `get_children(id)` | direct children of a message |
| `get_siblings(id)` | alternative messages sharing a parent |
| `get_branch(id)` | ordered messages root → `id` |
| `get_branch_info(id)` / `list_branches()` | metadata for branches |
| `get_tree()` | full nested tree structure |
| `get_message_branches(id)` | branches passing through a message |
| `switch_branch(tip_id)` | make a branch active |
| `switch_to_sibling(id)` | move to a neighbouring alternative |
| `fork_from(message_id, label, initial_content)` | create an alternative |
| `set_branch_label(id, label)` | rename a branch |
| `prune_branch(...)` / `delete_branch(...)` | remove paths |
| `merge_branches(...)` | fold one branch into another |
| `branch_diff(...)` | compare two branches |

---

## 5. Context management

```python
discussion.max_context_size = 32768          # soft budget

report = discussion.compress_context(
    threshold=0.95,          # fraction of the budget that triggers compression
    strategy="auto",
    summarize_fn=None,
)
print(report["status"], report.get("freed_chars"))
```

The chat loop also compacts automatically: `context_compaction_threshold=0.85`
locks files and folds history via a summarizer, and
`context_compression_threshold=0.95` runs the deterministic pass (image cap →
file unload → chunked history fold).

Export the wire-format context at any time:

```python
messages = discussion.export(
    format_type="openai_chat",
    branch_tip_id=discussion.active_branch_id,
    suppress_system_prompt=False,
    suppress_images=False,
)
```

Data zones prepended to the prompt: `user_data_zone`, `discussion_data_zone`,
`personality_data_zone`, plus `get_full_data_zone()`.

---

## 6. Persistence

```python
from lollms_client import LollmsDataManager

db = LollmsDataManager("sqlite:///my_chats.db")
discussion = LollmsDiscussion(client, db_manager=db, autosave=True)
```

- `autosave=True` commits after each turn.
- `auto_create_db=True` (default) creates `discussion.db` inside the workspace
  even when no `db_manager` is supplied.
- `commit()` / `touch()` force a flush; `close()` releases the session.
- The workspace path is stored in `discussion_metadata["workspace_path"]` and
  restored on reload.
- `sync_workspace_to_artefacts(enumerate_workspace=True)` registers existing
  workspace files as artefacts (bounded to 2000 files in agentic mode).

---

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `TypeError: unexpected keyword 'system_prompt'` | System prompt passed to the constructor | `discussion.system_prompt = "…"` |
| Printing the reply shows a dict | `chat()` returns a result dict | Use `result["ai_message"].content` |
| Turn keeps looping after the answer | No `<done/>` emitted | The loop enforces it; avoid stripping `<done/>` from streams |
| History not saved | `autosave=False` and no `commit()` | Set `autosave=True` or call `commit()` |
| Branch switch appears to do nothing | Passing a message id instead of a branch tip | Use the leaf id, or `get_branch(id)[-1].id` |
| Workspace polluted with `.artefacts_metadata/` | Managed mode near a repo | Pass an explicit `workspace_path` (agentic mode) |

## Deep References
Load these from the repository when you need exhaustive detail:
- `src/lollms_client/lollms_discussion/README.md` — the authoritative discussion reference
- `docs/BRANCHING.md` — full branching and tree semantics
- `docs/CHAT_BOOLEAN_FLAGS.md` — every `chat()` flag and its default
- `src/lollms_client/lollms_discussion/METADATA.md` — persisted message/discussion metadata
