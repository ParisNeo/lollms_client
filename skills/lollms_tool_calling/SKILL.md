---
name: Lollms Tool Calling
description: The exact tool-call wire format, the two calling tiers, the tool_result envelope, and every anti-loop guard the chat loop enforces.
author: ParisNeo
version: 1.0.0
category: lollms_client/tools
tags: [lollms_client, tools, tool-calling, XML, tool_result, loop-guards, done]
visibility: loadable
modifiable: true
---

# Lollms Tool Calling

**When to use this skill**
- You must emit or parse a tool call correctly.
- Tools "are not called" or the model repeats one forever.
- You need to know why a call was blocked.

Verified against the dispatch loop and native-tool path of `ChatMixin.chat()` and
`docs/TOOLCALLING_FORMAT.md`.

---

## 1. Two tiers

| Tier | When | Wire format |
|---|---|---|
| **Native** | the binding advertises native tool calling and tools are active | provider-native structured tool calls (OpenAI-style schemas) |
| **Custom XML** | every other case | the `<tool>` XML grammar below |

The loop detects the tier per round:

```text
native_tools_enabled = binding_supports_native_tools(active_binding) and bool(active_tools)
```

In native mode the model receives a compact nudge; the binding owns schema
formatting and execution. In XML mode the full doctrine is rendered into the
system prompt.

You do not choose the tier — the binding does. Write tools so both work: one
call per turn, plain string parameters, and a JSON-safe return value.

---

## 2. The XML grammar

```text
<tool name="tool_read_file">
<path>src/main.py</path>
</tool>
```

Rules, all enforced by the parser and the doctrine:

1. The tool name goes in the **`name` attribute** of the `<tool>` tag.
2. **Each parameter is its own child tag**; the tag name *is* the parameter name.
3. Bodies are **raw and verbatim** — no quotes, no braces, no escaping. Real
   newlines inside a code or SQL body are correct.
4. **No markdown code fences** inside the call.
5. **No prose** before or after the call in that response.
6. **One tool call per turn.**
7. After all needed tools have run, write the final answer.

Illegal XML names and the reserved word `done` fall back to `<param>`.

### Why the legacy JSON body still "works"

`<tool>{"name": "...", "parameters": {...}}</tool>` is **still parsed** for
backward compatibility, but it is **never emitted**. Do not teach it, and do not
copy it from old transcripts — the loop echoes the canonical XML form back into
history specifically so the model stops imitating the JSON shape.

Single-source codec: `build_tool_call_xml(...)` renders, `parse_tool_call_text(...)`
parses, `render_tool_call_syntax_example(...)` produces doctrine examples.
Because XML carries text only, declared schema types are restored at parse time
from a per-round `param_types_map` built from the tool specs.

---

## 3. The result envelope

Results come back as a user-role message:

```text
<tool_result name="tool_read_file" status="SUCCESS">
…content…
</tool_result>
```

Failure uses `status="FAILED"`, and an infrastructure failure adds
`failure_kind="initialization"` plus a mandate to switch tools or report the
blocker rather than retry.

Oversized output is spilled: text above ~1500 tokens is written to
`tool_output_<tool>_<round>.log` (registered as an artefact) and the model
receives a pointer with instructions to use `tool_read_lines` /
`tool_read_chars` / `tool_grep_file` instead of re-running the tool.

RAG results are exempt from that spill: their `sources[].content` **is** the
retrieved material and is delivered inline with an explicit anchor telling the
model not to go looking for files that were never created.

---

## 4. Termination

`<done/>` on its own line is the **only** legal way to end a turn.

- A prose-only round without `<done/>` is non-compliant: the loop appends a
  correction and continues.
- Set `enforce_end_tag=True` to enforce it from round 1.
- A bare `<done/>` after a complete answer terminates cleanly (not an error).

---

## 5. Anti-loop guards (know these before you debug)

| Guard | Trigger | Effect |
|---|---|---|
| **Identical-call breaker** | same name + canonical params repeated | 2nd → skipped with a STOP correction; 3rd → loop terminated |
| **Observation-tool exemption** | `_REPEATABLE_OBSERVATION_TOOLS` | screenshots etc. may legitimately repeat |
| **Phantom-tool guard** | tool not in the active registry | blocked, corrected with the available-tool list |
| **Memory-tag misuse guard** | `mem_*` sent inside `<tool>` | blocked, corrected to the XML tag form |
| **Failure-signature breaker** (soft) | same normalized error across differing params/files | does **not** block; raises a temperature shake + a warning appended to the result; hard-stop only at 6 |
| **Periodic-cycle detector** | A→B→C→A rotation over a 9-action window with no workspace change | first strike → correction, second → loop break |
| **Success-repeat guard** | a call that already succeeded, identical params, unchanged workspace | blocked as a loop error |
| **Epoch gate** | failure retry with no intervening change | blocked until *something* changes |
| **Runaway repeat limit** | 3 blocked repeats of one signature | loop terminated |
| **Scratchpad runaway** | 3 consecutive blocked scratchpad writes | loop terminated |
| **Malformed-call breaker** | same malformed payload twice | loop terminated |

An **epoch bump** is the "something changed" signal. It advances on successful
side effects (file writes, artefact dispatch, context unlock, a fresh
observation) — deliberately **not** on failure.

---

## 6. Writing a tool the loop will run happily

```python
def tool_word_count(text: str) -> dict:
    """Count the words in a string."""
    if not isinstance(text, str):
        return {"success": False, "error": "text must be a string"}
    return {"success": True, "output": str(len(text.split()))}
```

- Return a **dict** with `success` and `output` (or `error`).
- Raise nothing for expected problems — return the error.
- Keep parameters JSON-friendly; XML delivers text, so accept strings and coerce.
- Declare `discussion_instance`, `lollms_client_instance` or `tool_context` in the
  signature only if you need them: the executor inspects the signature and
  injects them **only** when declared or via `**kwargs`. Undeclared extras are
  dropped with a warning.

---

## 7. `generate_with_tools` (no discussion needed)

For a one-off agentic run without a conversation:

```python
result = client.generate_with_tools(
    prompt="How many files are in this repo?",
    tools=[tool_list_files],
    system_prompt="You are a precise assistant.",
    max_tool_rounds=10,
    auto_execute=True,
)
print(result["response"], result["tool_calls"], result["tool_results"], result["rounds"])
```

`auto_execute=False` returns the pending call in `result["pending_tool"]` so you
can approve it yourself.

---

## 8. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Tool "not called" | prose announced without a tag | the loop blocks intent-only rounds; emit the tag in the same response |
| Call rejected every time | params fenced as JSON | use child tags with raw bodies |
| Same call blocked | identical repeat | change the parameters or the approach |
| Failure never retried | epoch did not advance | make an intervening change, then retry |
| Turn never ends | no `<done/>` | emit it on its own line |
| Tool receives `None` | declared a param the model omitted | give defaults or mark it optional in the spec |
| Unexpected kwargs dropped | tool signature too narrow | accept `**kwargs` or declare the injected names |

## Deep References
Load these from the repository when you need exhaustive detail:
- `docs/TOOLCALLING_FORMAT.md` — the full wire format and registry rules
- `docs/flags/allow_dynamic_tools.md` — tools registered from artefacts
