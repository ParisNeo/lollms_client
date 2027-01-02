# `dynamic_effort`

```python
dynamic_effort: bool = False
```

**Category**: Core loop

## What it does

Enables the `<effort level="..."/>` interception so the model can adjust its own
reasoning effort between agentic rounds.

## What to expect

- Round 1 uses the explicitly passed `reasoning_effort` (or `"none"` if unset).
- When the model emits `<effort level="high"/>`, subsequent rounds run with
  `reasoning_effort="high"` and `think=True`. Level `"none"/"off"` disables
  reasoning for subsequent rounds.
- The `<effort level="..."/>` value may also be a **unified 0–100 integer**
  (`<effort level="70"/>`), banded to `minimal`/`low`/`medium`/`high`/`max`
  (`0` → `none`).
- Requires a reasoning-capable binding to have any visible effect.

## Usage

```python
discussion.chat(task, dynamic_effort=True, reasoning_effort="medium")
# or with the unified 0-100 scale (0 = off, 100 = maximum)
discussion.chat(task, dynamic_effort=True, reasoning_effort=60)
```

## Unified 0–100 effort scale

`reasoning_effort` accepts, everywhere, either a token (`"low"`, `"medium"`,
`"high"`, `"max"`, `"minimal"`, `"none"`) **or** an integer 0–100. The score is
banded: `0` → `none`, `1–19` → `minimal`, `20–39` → `low`, `40–69` → `medium`,
`70–94` → `high`, `95–100` → `max`, then projected onto the model's
`supported_reasoning_efforts`. The mapping helpers live on `LollmsLLMBinding`
(`effort_score_to_string`, `effort_string_to_score`, `coerce_effort_value`).

## Where the effort levels come from

`dynamic_effort` switches *whether* the model is allowed to pick its own
effort level. Which levels exist is declared on the model profile via
`supported_reasoning_efforts` (default `low, medium, high`) and whether the
model can think at all is `thinking_enabled`. A profile with
`thinking_enabled=False` effectively disables this flag.

In multi-agent mode the harness (`MultiAgentHarness.reasoning_effort`) and the
orchestrator can also set the effort — run-wide and per-worker (`<delegate
effort="70">`, `<harness_directive><effort>70</effort>`).

## Related flags

- `think`, `reasoning_effort` (non-boolean companions).