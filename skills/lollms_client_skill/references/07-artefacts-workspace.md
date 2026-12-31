
# 07 — Artefacts and the workspace

## What an artefact is

An **artefact** is a file the model writes into the discussion workspace via an
artefact tag. It is the sanctioned way for the model to create or edit source
code, documents, images, data files, and even new tools.

Tag grammar:

```xml
<artifact type="python" title="src/auth.py">
def login(user, pw):
    ...
</artifact>
```

Attributes:

| Attribute | Meaning |
|---|---|
| `type` | file kind (`python`, `markdown`, `html`, `json`, `tool`, `image`, …) |
| `title` | path relative to the workspace (the file that will be written) |

Aliases: the tag name may be `artifact` or `artefact`; the runtime coerces a
malformed whole-tag head into a canonical artefact before execution.

## Visibility levels

Artefacts carry a visibility level that controls whether the model can read
them back in later rounds:

- **`TREE_UNLOCKABLE`** — listed in the workspace tree but content locked until
  explicitly unlocked.
- **`TREE_VISIBLE`** — listed and readable.
- **`AUTO_ACTIVE`** — written this session and immediately readable next round
  (the default when `auto_activate_artefacts=True`).

`<lock_file path="…"/>` locks a file so it is not re-read each round, saving
tokens.

## Where files go

The discussion has a workspace directory (the CWD passed at construction or set
by the host). Artefact titles resolve relative to it. `discussion.artefacts` is
a dict keyed by title — the source of truth after a turn.

```python
res = discussion.chat("Write a small python script that counts words in a file.")
for title, art in res["artefacts"].items():
    print(title, art.kind, len(art.content or ""))
```

## The `enable_artefacts` and `auto_activate_artefacts` flags

Default `True` for both. Turning `enable_artefacts` off means the model cannot
write files — use it for chat-only surfaces. Turning `auto_activate_artefacts`
off forces the model to explicitly unlock files to read back (token hygiene).

## Forwarding streams

`forward_artefact_chunks=True` sends incremental artefact chunks to the UI so a
live editor can show progress while the file is written.

## Recovering generated content

Possible sources after a turn:

1. `result["artefacts"]` — the dict of artefacts written this turn.
2. `discussion.artefacts` — cumulative artefacts for the discussion.
3. The workspace directory on disk — the real files.
4. `_debug_dumps/` — when `debug_export=True`, prompt/response dump files.

## The artefact storage module

`src/lollms_client/lollms_artefact/` handles artefact persistence:

- `lollms_artefact.py` — the `LollmsArtefact` type.
- `data_files.py` — binary/data artefacts.
- `file_import.py` — import existing files as artefacts.
- `internet_import.py` — import remote content.
- `export.py` — export artefacts out of the workspace.

## Patching vs rewriting

When editing an existing file, prefer a surgical patch over a full rewrite. The
artefact system supports update hunks — provide the exact old block and the new
block. A full rewrite of an existing file is only appropriate when the change is
wholesale.

## Tool file resources

Tools may access the workspace via the injected workspace directory, not via
process CWD. See `10-tools-lcp-mcp.md` and `docs/lcp_tool_resource_access.md`
for the access chain.

## Deep References

- `src/lollms_client/lollms_artefact/README.md`
- `src/lollms_client/lollms_discussion/_mixin_workshop.py`
- `docs/flags/enable_artefacts.md`
- `docs/flags/auto_activate_artefacts.md`
- `docs/flags/forward_artefact_chunks.md`
- `docs/flags/authorized_folders.md`
