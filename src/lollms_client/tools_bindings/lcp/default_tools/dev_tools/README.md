
# dev_tools — Developer-Loop Toolset

Gives the assistant the senses it needs to **code side-by-side with you**: watch an
application's console, inspect visual output with screenshots, and run tests /
linters across languages.

Mounted automatically by the lollms-code GUI when *Settings → Enable Dev Tools*
is on (pref `enable_dev_tools`, default `True`).

## Console (live process output)

| Tool | Purpose |
|---|---|
| `tool_dev_console_start(command, cwd, session_id, env_vars)` | Launch a command, capture stdout+stderr into a log. Returns a `session_id`. |
| `tool_dev_console_read(session_id, tail_lines, grep, max_chars, since_start)` | Read **new** output since the last read (poll to watch). |
| `tool_dev_console_write(session_id, text, newline)` | Send stdin to the running process. |
| `tool_dev_console_search(session_id, pattern)` | Regex/substring search across the full session log. |
| `tool_dev_console_stop(session_id, force)` | Terminate (or kill) the session. |
| `tool_dev_console_list()` | List sessions with state / return code / log file. |

Logs are stored in `<workspace>/.lollms_dev_logs/<session_id>.log`.

## Log files (apps you didn't start)

| Tool | Purpose |
|---|---|
| `tool_dev_tail_log(path, lines, grep)` | Last N lines of any log file, optionally filtered. |
| `tool_dev_search_log(path, pattern)` | Search a log file (`max_hits`). |

## Visual output

`tool_dev_screenshot(output_path, region, window_title, delay, attach)`

- Captures the screen, a `window_title` window, or a `x,y,width,height` region.
- Saves a PNG under `<workspace>/.lollms_code/screenshots/` (or `output_path`).
- Attaches the image to the model's **visual context** (`image_b64` + `context_files`),
  so a vision-capable model can *see* the rendered UI / page and debug it.

## Tests & linting (multi-language)

`tool_dev_run_tests(path, language, command, args, timeout, filter_expr)`

Auto-detects the project and runs its suite:

| Language | Command |
|---|---|
| Python | `pytest` (or `unittest discover`) |
| Node / TS | `npm test`, `vitest run`, or `jest` |
| Go | `go test ./...` |
| Rust | `cargo test` |
| .NET | `dotnet test` |
| PHP | `phpunit` |
| Ruby | `rspec` |
| Java | `mvn test` / `gradle test` |
| C++ | `ctest --output-on-failure` |

Pass `command="…"` to override, `args` to append, and `filter_expr` to run a
subset (`-k` / `-run` / `--testNamePattern`). Returns `returncode`, parsed
`summary` (`passed` / `failed` / `errors` / `skipped`), `elapsed_s` and the output tail.

`tool_dev_lint(path, language, fix)` runs `ruff` (Python), `eslint` / `tsc`
(Node/TS), `go vet` (Go) or `cargo clippy` (Rust).

## Typical workflow

1. `tool_dev_console_start("python -m myapp")` → watch the server boot.
2. `tool_dev_screenshot(window_title="MyApp")` → *look* at the UI.
3. `tool_dev_run_tests()` → run the suite; fix failures.
4. `tool_dev_console_read(session_id)` → check the live log after a change.
