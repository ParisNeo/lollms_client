
# Sandboxed Execution Timeout Policy

How the LCP `execute_python` and `execute_python_data_query` tools govern the
wall-clock runtime of the child process that executes user code, and how the
operator stays in control of long-running executions.

> **Applies to**: `execute_python/sandbox_kernel.py` (`run_in_sandboxed_child`),
> `execute_python/TOOLS.py`, `execute_python_data_query/TOOLS.py`,
> `execute_node/TOOLS.py`, `ttv_bindings/lollms`.
>
> **Companion doc**: [`SANDBOX_MODULE_ALLOWLIST.md`](SANDBOX_MODULE_ALLOWLIST.md)
> — which modules user code may import and how the `data_query` / `standard` /
> `authorized` profiles enforce it.
> **Flag reference**: [`flags/long_running_execution_timeouts.md`](../flags/long_running_execution_timeouts.md)
> — the concise `chat()`-flag view of this same policy.

---

## 1. The problem this solves

The sandboxed Python tools run the user's code inside an isolated **child
process** (see `sandbox_kernel.run_in_sandboxed_child`). The parent waits on
that child and, if it outlives its budget, must decide whether to keep waiting
or kill it.

Two failure modes drove the current design:

| Old behaviour | Failure mode |
|---|---|
| A **fixed 180 s / 3600 s hard deadline**, always a kill | Legitimate long-running work (model fitting, batch rendering, training) was discarded with a generic `TimeoutError` and no recourse. |
| A **1-hour silent wait** with no feedback | A genuinely *hung* child looked like an infinite freeze in GUI hosts that register no timeout handler. |

The policy below resolves both: a **short default slice** so a hung child
surfaces quickly, plus an **explicit opt-out** so genuine long jobs are never
killed.

---

## 2. The policy in one sentence

> The child runs up to a **300-second default slice**. When that slice elapses
> the **operator is asked** *"keep waiting or stop?"* — and an **explicitly
> configured positive slice** (or `full_access` / `0` / an env opt-out) never
> kills at all: the child is kept alive and the host receives a heartbeat.

---

## 3. Defaults and constants

| Constant | Value | Meaning |
|---|---|---|
| `_DEFAULT_EXECUTION_TIMEOUT_SECONDS` | **300.0** | Default wait slice for `execute_python` (and the sibling tools). |
| `_MAX_TIMEOUT_SECONDS` | **7 × 24 × 3600** (7 days) | Absolute cap on a configured positive slice. |
| floor | **10 s** | A positive slice below 10 s is bumped to 10 s. |
| `LOLLMS_EXECUTE_PYTHON_TIMEOUT` | env | Overrides the default when `execution_timeout_seconds` is unset. |
| `LOLLMS_NODE_TIMEOUT` | env | Same policy for `execute_node` (120 s default). |

The budget is a **slice**, not a total cap: on each expiry the decision
callback runs; a *"continue"* answer extends the wait by another full slice
(repeatable).

---

## 4. Tri-state configuration

`init_tools_library(config)` accepts `execution_timeout_seconds` in three states
(parsed by `_parse_timeout_token`):

| Value | Parsed as | Effective behaviour |
|---|---|---|
| **absent / `None` / `""`** | unset | Fall back to the env var, then the 300 s default. |
| **`0`**, or a string in `{"none", "off", "unlimited", "no", "disabled", "infinite", "inf"}` | `0.0` | **Explicitly disabled** → `_resolve_execution_timeout()` returns `None` → **unbounded wait** (heartbeat only). |
| **`> 0`** | seconds | The operator's own wall-clock slice. **Elapsing keeps the child alive** — see §5. |
| unparsable string | `None` + warning | Default applies (invalid config never silently loosens). |

```python
init_tools_library({
    "autonomy_level": "safe",
    "execution_timeout_seconds": 0,      # no timeout — let training finish
})
```

### 4.1 `_resolve_execution_timeout()` precedence

1. **`full_access`** → `None` (the sandbox, timeout included, is off — a
   training run must never be killed).
2. **operator config** (`execution_timeout_seconds`, via `init_tools_library`).
3. **env** `LOLLMS_EXECUTE_PYTHON_TIMEOUT` (same `0`/`none`/`off` semantics).
4. **the supplied default** (300 s).

A resolved value `<= 0` returns `None` (disabled). A positive value is
`max(10.0, min(value, _MAX_TIMEOUT_SECONDS))`.

---

## 5. Decision flow

```text
                   ┌──────────────────────────────┐
                   │  child started               │
                   │  slice = _resolve_…()        │
                   └──────────────┬───────────────┘
                                  │
                          slice is None? ──yes──► unbounded wait + heartbeat
                                  │                  (never killed)
                                  no
                                  │
                        wait(slice)
                                  │
             ┌────────────────────┴───────────────────┐
             │ child exits in time?                   │
             └───────┬───────────────────────┬────────┘
                    yes                      no
                     │                        │
              return envelope          _timeout_decision_prompt(label, elapsed)
                                              │
                        ┌─────────────────────┼─────────────────────┐
                        │                     │                     │
             configured positive slice   registered handler    TTY prompt /
                        │                     │              no channel
                        │                     │                     │
                   "continue"        handler's decision      "continue" | "stop"
                   (keep alive)      (continue/stop)         (fail-safe: "stop")
```

The elapsed value passed to the callback is the **real wall-clock wait**
(`time.monotonic()` delta), so a slow prompt for consent does not inflate it.

---

## 6. How the operator is asked

The prompting logic lives in the **parent** tool module (never inside the
sandboxed child) in `_timeout_decision_prompt(script_label, elapsed)`. Its
**priority order** is:

1. **Configured positive slice → `"continue"`.** If the operator explicitly
   configured `execution_timeout_seconds > 0` (or the env var), the slice
   elapsing is a *liveness check*, not a kill order — the child is kept alive
   and a status line is emitted. This is what lets a long workload survive a
   non-interactive host (GUI / IDE / CI) that can show no prompt.
2. **Registered `_CONFIRM_HANDLER`** — the host-provided callback (NiceGUI,
   WebUI, VS Code extension, a test harness, …). It is called with a
   structured payload:

   ```python
   {
       "tool_name": "execute_python",
       "action_type": "timeout",
       "script_label": "train_model.py",
       "elapsed_seconds": 3600.4,
   }
   ```

   The handler may return:
   - `"continue"` / `"wait"` / `"allow"` / `"always"` / `"y"` / `"yes"` / `True` → **keep waiting**
   - `"stop"` / `"kill"` / `"reject"` / `False` / anything else → **terminate**

   Legacy handlers that already implement the authorization prompts
   (`"allow"`/`"always"`/`"reject"`/`True`/`False`) work unchanged — the
   decision strings are mapped onto the timeout protocol.
3. **Headless (pytest / CI)** → `"stop"`. A blocking prompt in a headless suite
   would hang the entire run.
4. **Interactive TTY** → prompts the operator directly:

   ```text
   ⏱️  'train_model.py' has been running for 300s.
   Keep waiting? [c]ontinue / [s]top (default: continue):
   ```

5. **No interactive channel and no handler** → `"stop"` (fail-safe: never
   extend silently).

A broken handler is treated as `"stop"` — a hang is never the correct
consequence of a callback error.

### 6.1 Handler arity is resolved by signature inspection

`_timeout_decision_prompt` inspects the handler's signature (`inspect.signature`)
to decide how to call it — arity 0 → no args, arity 1 → the payload dict,
arity ≥ 2 (or `*args`) → `(payload, elapsed_seconds)`. It **does not** catch a
`TypeError` to guess at the signature: a `TypeError` raised *inside* a
dict-accepting handler is a real host bug and must not be silently retried with
a bare label.

---

## 7. Heartbeat while unbounded

While the child runs in an unbounded (or `full_access`) wait,
`run_in_sandboxed_child` invokes `progress_cb(elapsed)` every
`heartbeat_seconds` (default 30 s). The tool turns this into
`emit_progress(..., {"stream": "status", "phase": "running", "elapsed_seconds": N})`
so the host UI can show the job is alive without ever terminating it.

---

## 8. Implementation notes (why this is correct)

The retry loop is **not** implemented with `Popen.communicate()`. Calling
`communicate()` a second time on a process that has already raised
`TimeoutExpired` is undefined. The correct portable pattern is used instead:

1. **stdout / stderr are redirected to temp FILES, not pipes.** A child that
   writes more than the OS pipe buffer (64 KiB on many systems) to a pipe the
   parent is not draining blocks forever. A child writing to a file never
   blocks.
2. **`proc.wait(timeout=slice)` in a loop.** `wait()` is well-defined and
   repeatable on a live process on both POSIX and Windows.
3. **Output files are drained after exit** and cleaned up unconditionally.

---

## 9. Writing a timeout-aware confirm handler

```python
def my_confirm_handler(request):
    if isinstance(request, dict) and request.get("action_type") == "timeout":
        # Auto-continue for long jobs; ask the human only past a ceiling.
        if request.get("elapsed_seconds", 0) < 7200:
            return "continue"
        return ask_human_ui(request["script_label"], request["elapsed_seconds"])

    # ... existing authorization branch (allow / always / reject) ...
    return "allow"
```

Register it once, wherever you already register the authorization handler:

```python
from lollms_client import LollmsClient

client = LollmsClient(...)

client.discussion.chat(
    ...,
    confirm_handler=my_confirm_handler,   # authorizes execution AND governs timeouts
)
```

Handlers that only implement the authorization path need **no changes** — the
timeout protocol maps their returns and the safe default (`"stop"`) applies
when no decision can be made.

---

## 10. Media render timeouts (TTV)

`ttv_bindings/lollms` applies the same tri-state policy to its render deadline
(omitted → env `LOLLMS_TTV_TIMEOUT`, else 900 s; explicit `None`/`0`/`"off"` →
no deadline; `LOLLMS_TTV_AUTONOMY_LEVEL=full_access` → no deadline; a
per-request `timeout=` on any `generate_*` entry point overrides the binding
value). See [`flags/long_running_execution_timeouts.md`](../flags/long_running_execution_timeouts.md#media-render-timeouts-ttv).

---

## 11. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Child killed at ~300 s | No confirm handler, headless — expected fail-safe | Register a `confirm_handler`, or set `execution_timeout_seconds` positive / `0` |
| Child survives past its slice | Configured positive slice → `"continue"` by design | Set `execution_timeout_seconds=0` if you truly want no timeout, or enforce a ceiling in your handler |
| Prompt never appears in a GUI app | `sys.stdin.isatty()` is `False` inside GUI hosts | Register a `confirm_handler` — the interactive prompt requires a TTY |
| `TimeoutError: … exceeded the 300s hard timeout (total Ns)` | Operator (or handler) answered *"stop"* | Raise `execution_timeout_seconds` (≤ 7 days) or set `0` |
| No heartbeat in the UI | `tool_ctx.emit_progress` absent or host ignores `phase: "running"` | Ensure the tool is called with a `ToolContext` attached |

---

## 12. Cross-references

- [`flags/long_running_execution_timeouts.md`](../flags/long_running_execution_timeouts.md) — flag-level summary of the same policy incl. TTV.
- [`LOLLMS_CODE_SHELL_USAGE.md`](LOLLMS_CODE_SHELL_USAGE.md) §8 — flag ↔ `chat()` boolean mapping and the `env` (tool runtime context) contract.
- [`lcp_tool_resource_access.md`](lcp_tool_resource_access.md) — how tool code reaches LLM / TTI / TTS / discussion resources through the injected client. The confirm-handler registry (`_CONFIRM_HANDLER` / `set_confirm_handler`) is the same seam used by the timeout policy.
- [`lcp/00_OVERVIEW.md`](lcp/00_OVERVIEW.md) §6 — the canonical `env` contract; `env.confirm_handler` and `env.tool_context` are read by both the authorization and timeout prompts.
