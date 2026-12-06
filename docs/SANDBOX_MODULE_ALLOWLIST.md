
# Sandbox Module Allowlist — Operator & Author Guide

How the `execute_python` / `execute_python_data_query` sandbox decides **which
Python modules user code may import**, where each decision lives, and how to
extend or reason about it safely.

> **Applies to**: `execute_python/sandbox_kernel.py` (constants block
> `FORBIDDEN_MODULES` … `DANGEROUS_BUILTINS`, the `_validate_*` functions, and
> `SandboxContext._filtered_import`). Companion docs:
> [`execute_python_timeout_policy.md`](execute_python_timeout_policy.md)
> (runtime budget) and
> [`TOOLSET_STAGING_AND_SANDBOX.md`](TOOLSET_STAGING_AND_SANDBOX.md) Part 5
> (risk-category consent model).

---

## 1. One sentence

The sandbox enforces the import policy in **two layers** — a **static AST gate**
(`validate_source`) that rejects disallowed code before it runs, and a
**runtime import hook** (`SandboxContext._filtered_import`) that re-checks every
`import`/`importlib`/`reload` executed from a user frame — and the policy
itself is one of **three profiles**: `data_query` (strict allowlist),
`standard` (denylist), and `authorized` (denylist minus operator-approved
surface).

---

## 2. The three profiles

`validate_source(source, profile)` accepts exactly one of three profile names
and dispatches to the matching validator. `SandboxContext.profile` carries the
same name into the child process, where `_filtered_import` reads
`is_strict = (profile == "data_query")`.

| Profile | Selection | Import policy | Validator |
|---|---|---|---|
| `data_query` | Always, for `execute_python_data_query` | **Allowlist** — only `DATA_QUERY_ALLOWED_MODULES` may be imported | `_validate_data_query` |
| `standard` | Default, for `execute_python` | **Denylist** — anything except `FORBIDDEN_MODULES` | `_validate_standard` |
| `authorized` | Only after the operator consents to a risky category | **Denylist minus approved** — `AUTHORIZED_MODULES` permitted, `AUTHORIZED_STILL_FORBIDDEN_MODULES` still blocked | `_validate_authorized` |

The three profiles do not nest: `authorized` is a *relaxation of `standard`*
(never of `data_query`). The data-query tool never leaves the strict allowlist,
regardless of consent — its job is analysis, not host access.

---

## 3. The constants (single source of truth)

All policy lives in module-level `frozenset`s at the top of
`sandbox_kernel.py`. Editing the sandbox means editing these sets, never the
control flow around them.

| Constant | Kind | Meaning |
|---|---|---|
| `DATA_QUERY_ALLOWED_MODULES` | allowlist | The **only** roots importable in `data_query`: analysis stack (`pandas`, `numpy`, `scipy`, `sklearn`, `statsmodels`, `seaborn`, `matplotlib`), office round-trip (`openpyxl`, `docx`, `pptx`, `xlrd`, `xlsxwriter`), local DB (`sqlalchemy`, `sqlite3`), and pure-stdlib data helpers (`json`, `csv`, `math`, `statistics`, `datetime`, `decimal`, `fractions`, `re`, `itertools`, `functools`, `collections`, `typing`, `string`, `textwrap`, `base64`, `hashlib`, `pathlib`, `io`, `os`, `uuid`). |
| `DATA_QUERY_SAFE_OS_ATTRS` | allowlist (attributes) | The only `os.*` names a `from os import X` may pull: `path`, `getcwd`, `listdir`, `sep`, `linesep`, `curdir`, `pardir`, `environ` (read-only; mutations are still blocked at runtime). |
| `FORBIDDEN_MODULES` | denylist | Blocked outright in `standard`: process (`subprocess`, `multiprocessing`, `pty`), network (`socket`, `ssl`, `requests`, `urllib*`, `http*`, `ftplib`, `smtplib`, `telnetlib`, `paramiko`), native (`ctypes`, `cffi`, `cryptography`), import machinery (`importlib`, `imp`, `pkgutil`, `runpy`, `zipimport`), Windows registry/COM (`winreg`, `win32*`, `pythoncom`), signals (`signal`, `resource`), introspection traps (`antigravity`, `this`). |
| `AUTHORIZED_MODULES` | authorization delta | The subset of `FORBIDDEN_MODULES` that operator consent *can* lift: process and network families, `psutil`, `webbrowser`, `importlib`. |
| `AUTHORIZED_STILL_FORBIDDEN_MODULES` | hard floor | Blocked **even under authorization** — primitives that escape the sandbox at the native level: `ctypes`, `cffi`, `cryptography`, `winreg`, `win32*`, `pythoncom`, `signal`, `resource`, `antigravity`, `this`. Consent cannot make these safe. |
| `PROCESS_ESCAPE_OS_ATTRS` | denylist (attributes) | The `os.*` surface that spawns or signals: `system`, `popen`, all `spawn*`/`exec*`, `kill*`, `setsid`, `fork*`, `startfile`, `abort`. Blocked in `standard`. |
| `AUTHORIZED_PERMITTED_PROCESS_OS_ATTRS` | authorization delta | The *spawn* columns of the above that consent lifts: `system`, `popen`, `spawn*`, `exec*`, `startfile`. |
| `AUTHORIZED_STILL_FORBIDDEN_OS_ATTRS` | hard floor (= `PROCESS_ESCAPE_OS_ATTRS − AUTHORIZED_PERMITTED_PROCESS_OS_ATTRS`) | Process-**escape** columns that stay blocked even under consent because they act on the *current* process/signals, not a child: `kill*`, `setsid`, `fork*`, `abort`. |
| `DANGEROUS_BUILTINS` | denylist (builtins) | `eval`, `exec`, `compile`, `__import__`, `input`, `breakpoint`, `help`, `exit`, `quit` — rejected in `data_query`. |
| `FORBIDDEN_SHUTIL_ATTRS` | denylist (attributes) | Reserved for `shutil` calls that must never run; currently **empty** — filesystem mutations are permitted here and bounded by the runtime path guard instead (see §6). |

> **Design rule.** When you add a capability, add it to the *smallest* set
> that expresses it: an allowlist root for `data_query`, a denylist entry for
> `standard`, and — if consent may lift it — an entry in the matching
> `AUTHORIZED_*` delta. Never special-case module names inside the validators.

---

## 4. Layer 1 — the static AST gate (`validate_source`)

`validate_source` parses the source with `ast.parse` and walks the tree *before*
any code executes. A `SyntaxError` returns `None` (the child re-raises the real
`SyntaxError` with a proper traceback); any policy breach returns a
`SandboxViolation` carrying `reason`, `snippet`, and `line`.

Three node kinds are inspected for imports:

- **`ast.Import`** (`import x`) — checks the root of every alias name.
- **`ast.ImportFrom`** (`from x import y`) — checks the module root, rejects
  empty/relative imports in `data_query`, and additionally restricts
  `from os import …` to `DATA_QUERY_SAFE_OS_ATTRS`.
- **`ast.Call`** — enforces `os.<attr>` (against the profile's `*_OS_ATTRS`
  sets), `shutil.<attr>`, and bare/`eval`/`exec`/`compile` builtin calls.

The pip-install surface is special-cased in `validate_source` **before** the
denylist runs: `_pip_install_packages(source)` detects a structured install
(`pip install …`, `subprocess([...pip...])`) and returns a `SandboxViolation`
with `requested_packages` set, so the tool layer can turn it into a discrete
operator prompt rather than a generic "process execution forbidden" rejection.
Installs never run without that consent gate.

---

## 5. Layer 2 — the runtime import hook (`_filtered_import`)

AST validation is necessary but not sufficient: a name can be imported
dynamically at runtime (`importlib.import_module`, `importlib.reload`, a
computed `__import__`). `SandboxContext._install` swaps the real import
functions for filtered versions that call
`_caller_is_user_code()` first, so **only** frames compiled from the user's
source are policed — the kernel's own imports are never touched.

For a user-frame import, `_filtered_import` applies, in order:

1. **Authorized branch** — if `profile == "authorized"`, reject only
   `AUTHORIZED_STILL_FORBIDDEN_MODULES`.
2. **Otherwise** — reject anything rooted in `FORBIDDEN_MODULES`.
3. **Strict allowlist** — if `is_strict` (`profile == "data_query"`), reject
   anything not matched by `_module_allowed_in_data_query`.

`_module_allowed_in_data_query(name)` matches on the **root** segment
(`name.split(".")[0]`) or the full dotted name, so importing a submodule such as
`matplotlib.pyplot` is allowed when its root `matplotlib` is listed.

`_filtered_import_module` (for `importlib.import_module`) and
`_filtered_reload` (for `importlib.reload`) mirror the same checks, closing the
dynamic-import gap that the AST gate cannot see.

---

## 6. What the sandbox deliberately does *not* block here

Import policy is only one half of containment. Filesystem **mutations**
(`os.makedirs`, `os.remove`, `shutil.*`, writes through `open`) are *not*
rejected by the import/denylist validators — doing so produced the historical
"can't even make a folder" bug. Instead they are **path-bounded at runtime**:
the `_bounded_*` guards and `_guarded_open` resolve every target against
`workspace_root` and reject anything outside it. Read-only opens likewise obey
`_compute_trusted_read_roots`. This is why `FORBIDDEN_SHUTIL_ATTRS` is empty:
the root boundary, not the import denylist, is the real control.

`os.environ` **reads** are always allowed; **mutations** are routed to the
`env` consent category (see `TOOLSET_STAGING_AND_SANDBOX.md` §5.2).

---

## 7. Author checklist

Before you add or relax a module:

- [ ] Decide the profile(s) it belongs to. Analysis library → add its root to
      `DATA_QUERY_ALLOWED_MODULES`. General-purpose stdlib/third-party →
      leave it out of `FORBIDDEN_MODULES` (i.e. it is already allowed in
      `standard`). Risky primitive → add it to `FORBIDDEN_MODULES`.
- [ ] Ask: *may operator consent lift it?* If yes and it is a safe child-process
      action, add it to `AUTHORIZED_MODULES` / `AUTHORIZED_PERMITTED_PROCESS_OS_ATTRS`.
      If it can escape at the native level (ctypes, winreg, signals), it stays
      in `AUTHORIZED_STILL_FORBIDDEN_*`.
- [ ] Verify both layers agree: the AST validator and `_filtered_import` must
      read the *same* set. Adding a name to a constant is enough — never branch
      on a literal module name in control flow.
- [ ] Add a regression test under `test/` (see
      `test_sandbox_python_kernel.py`, `test_execute_python_env_category.py`)
      asserting both the static rejection **and** the runtime rejection for a
      dynamically-imported case.
- [ ] Confirm `data_query` is unchanged for analysis code: `import pandas`,
      `import matplotlib.pyplot`, `from os import path` must still pass.
