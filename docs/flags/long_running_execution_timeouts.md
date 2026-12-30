
# Long-Running Execution Timeouts (execute_python / execute_node)

Long workloads — model training, dataset builds, ffmpeg encodes — must be able
to run to completion without the sandbox killing them mid-way.

## Policy

| Situation | Effective behaviour |
|---|---|
| `autonomy_level: "full_access"` | **Timeout disabled entirely** (unbounded wait). No prompt, no kill. |
| `execution_timeout_seconds: 0` (or `< 0`) | **Disabled** — unbounded wait in safe mode. |
| `LOLLMS_EXECUTE_PYTHON_TIMEOUT=0 \| none \| off \| unlimited \| inf` | **Disabled** — unbounded wait. |
| `execution_timeout_seconds: N` (positive) | The operator's own wall-clock slice. **When it elapses the child is KEPT ALIVE** (`"continue"`) — a configured slice is a liveness check, not a kill order. |
| nothing configured | 300s slice. In a non-interactive host (GUI / IDE / CI) the run is stopped, fail-safe. |

Positive values are floored at 10s and capped at **7 days** (`_MAX_TIMEOUT_SECONDS`).
The old 6h cap was too low for genuine training runs.

## Configuration

`init_tools_library(config)` accepts a tri-state `execution_timeout_seconds`:

* **absent / `None`** → unset; fall back to the env var, then the 300s default
* **`0` / `"none"` / `"off"`** → explicitly disabled (no timeout at all)
* **`> 0`** → the operator's slice in seconds

```python
init_tools_library({
    "autonomy_level": "safe",
    "execution_timeout_seconds": 0,      # no timeout — let training finish
})
```

`execute_node` mirrors the same policy (`LOLLMS_NODE_TIMEOUT`, 120s default).

## Media render timeouts (TTV)

`ttv_bindings/lollms` (the LoLLMS video API binding) applies the same
tri-state policy to its render deadline — a diffusion render is a long job and
must not be killed by a nominal budget:

* **omitted** → env `LOLLMS_TTV_TIMEOUT`, else **900s**
* **`None` / `0` / `"none"` / `"off"` / `"unlimited"`** → **no deadline**
  (passed to `requests` as `timeout=None`; the async poll loop also drops its
  `deadline`)
* **`LOLLMS_TTV_AUTONOMY_LEVEL=full_access`** → **no deadline**
* a per-request `timeout=` argument on any `generate_*` entry point overrides
  the binding value (`generate_video(..., timeout=1800)` or `timeout=None`).

The old failure `vLLM-Omni text-to-video timed out after 300s` came from a
hard read timeout with no way to disable it and from the per-request `timeout`
kwarg being swallowed by `**kwargs` (the error message advised a parameter that
did not exist). Both are fixed: the constructor accepts an explicit `None`
(sentinel-based, so an omitted arg still falls back to the env/default), and
every `generate_*` forwards `timeout=` into `_run` → `_submit_sync` /
`_submit_async_and_wait`.

## Heartbeat

While the child runs in unbounded mode, `run_in_sandboxed_child` invokes
`progress_cb(elapsed)` every `heartbeat_seconds` (default 30s). The tool turns
this into `emit_progress(..., {"phase": "running", "elapsed_seconds": N})` so
the host UI can show the job is alive without ever terminating it.

## Timeout prompt protocol

`_timeout_decision_prompt(script_label, elapsed)` decides what to do when a
**numeric** slice elapses. It resolves the confirm handler by **signature
inspection** (arity 0 → no args, 1 → payload dict, 2 → payload + elapsed).
A `TypeError` raised *inside* the handler is never mistaken for a signature
mismatch and retried with a bare label — that previously masked the host's
real error via a bogus `res = handler(script_label)` call.

Decision order:

1. **Configured positive slice** → `"continue"` (keep alive). This is what lets
   a training run survive a GUI/IDE host that has no TTY to prompt on.
2. Registered `_CONFIRM_HANDLER` → its decision (`continue`/`stop`, with legacy
   booleans and `allow`/`always`/`y` mapped).
3. Interactive TTY → prompt the operator.
4. No channel, nothing configured → `"stop"` (fail-safe).
