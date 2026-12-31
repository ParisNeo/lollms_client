
# `clean_reasoning_at_save` - REMOVED / renamed

**Status**: Does not exist. There is no `clean_reasoning_at_save` parameter on `chat()` (or anywhere in `lollms_client`).

The behaviour this page used to describe - stripping reasoning traces from the saved assistant message - is performed by `remove_thinking_blocks`, the real live `chat()` parameter:

```python
remove_thinking_blocks: bool = True
```

**Category**: Core loop

## What it does

When `True`, `chat()` strips the reasoning blocks from the assistant output before persisting the message:

```python
if remove_thinking_blocks:
    ai_msg.content = self.lollmsClient.remove_thinking_blocks(ai_msg.content)
```

## What to expect

- `True` (default): the persisted `ai_message.content` contains only the conversational answer; reasoning traces are dropped at save time.
- `False`: raw reasoning markup stays in the saved content.

## Usage

```python
discussion.chat(msg, remove_thinking_blocks=False)
```

## Related flags

- `stream` - reasoning is captured separately during streaming.
- `think` / `reasoning_effort` - control whether the model reasons at all.
