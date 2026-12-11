# 04 — Library Catalog (`default_tools/`)

> **Purpose**: One section per tool library: its discovery seam, gate flag(s),
> tool inventory, and notable internal architecture. This is the reference
> map; deep dives with worked examples live in
> [08_LIBRARY_DEEP_DIVES.md](./08_LIBRARY_DEEP_DIVES.md) (Step 3).
> `word_tools` is the fully-verified exemplar and the reference implementation
> for every pattern described here.

---

## 0. Cross-cutting architecture (the office doctrine)

The office-family libraries (`word_tools`, `excel_tools`, `powerpoint_tools`,
`office_files_builder`) share a security and robustness doctrine, all verified
in `word_tools.py`:

### Recipe sandbox

LLM-authored "recipe" code snippets are executed inside a hardened sandbox:

- `_FORBIDDEN_TOKENS` — tokens that may never appear in a recipe.
- `_IMPORT_PREFIX_WHITELIST` — only whitelisted import prefixes allowed
  (e.g. `("docx.",)` in `word_tools`).
- `_SAFE_STDLIB_MODULES` — a curated set of safe standard-library modules.
- `_build_safe_builtins` — constructs the restricted builtins table.
- `_check_recipe` — validates a recipe before execution (forbidden tokens,
  import whitelist).
- `_exec_recipe` — executes the checked recipe in the sandbox.
- `_annotate_traceback` — converts sandbox tracebacks into LLM-actionable
  error text.
- `_MAX_RECIPE_CHARS` — hard size cap on recipe source.

### Workspace-only media anchoring

- `_candidate_working_dirs` — computes candidate working directories with the
  **workspace as sole root** (a `Path(".")` fallback exists only when no
  workspace is set).
- `_resolve_media_path` — resolves a media reference; **rejects absolute paths
  and `..` traversal**.
- `media()` / `list_media()` / `resolve_path()` — the ONLY sanctioned ways for
  a library (and the LLM via recipes) to reference workspace assets.

**The workspace rule**: every workspace asset reference MUST use
`media()`/`resolve_path()`; bare filenames resolve against the workspace,
never the process folder; NO `os.chdir` — ever.

### Transactional save with OOXML validation

- `_save_and_verify` — snapshot → save → validate → **rollback on failure**.
- `_validate_office_file` — three-layer OOXML structural validation.
- `OOXML_VALIDATORS` — per-format validator registry.
- `OFFICE_GUARD_FAILURE_CODE` / `OFFICE_GUARD_GUIDANCE` — the failure code and
  LLM guidance emitted when validation fails, so the model can self-correct.

---

## 1. `word_tools` — the exemplar library ✅ (fully verified)

- **Seam**: B — `get_tools()` returns 4 hand-authored spec dicts.
- **Gates**: `enable_word` (per-software gate).
- **File**: `default_tools/word_tools/word_tools.py` + `description.yaml`.

### Tools

| Tool | Purpose |
|---|---|
| `tool_build_word` | Build a complete Word document from structured content. Returns a 5-key dict. |
| `tool_edit_word` | Edit an existing Word document (find/replace, structural edits). 5-key output. |
| `tool_read_word` | Read/extract content from a Word document. 5-key output. |
| `tool_word_review` | Review a document: returns a 7-key dict including `comments`, `highlights`, `inventory`. |

### Architecture highlights

- **`init_tools_library(config=None)`** — never raises; pipmaster soft-fail
  for dependencies.
- **Real Word-comment engine** (not inline text hacks):
  - `_ensure_comments_part` — creates the OPC comments part if absent:
    `Part(PackURI('/word/comments.xml'), 'application/vnd...comments+xml', parse_xml('<w:comments %s/>' % nsdecls('w')), doc.part.package)`
    then `doc.part.relate_to(part, RT.COMMENTS)`.
  - `add_comment(doc, paragraph, text, author="Assistant", run=None)` —
    run-anchored comments using `commentRangeStart`/`commentRangeEnd`,
    collision-safe ids (`max(ids)+1`), UTC timestamps, `OxmlElement`-built
    text.
  - `_list_comments`, `_list_highlights` — enumerate existing
    comments/highlights.
  - `_resolve_run_for_text` / `resolve_comment_runs` — locate the runs to
    anchor a comment against.
  - Historical note: an older implementation fell back to inline
    `[COMMENT by X: ...]` text; the current engine writes real Word comments
    via `_ensure_comments_part`.
- **Full office doctrine**: recipe sandbox, workspace anchoring,
  `_save_and_verify` transactional save — see §0.

---

## 2. `excel_tools`

- **Seam**: B — `get_tools()` spec dicts.
- **Gates**: `enable_excel`.
- **Tools** (per verified chat-side admission set): includes
  `tool_excel_from_markdown` (markdown→xlsx pipeline) and the xlsx
  build/edit/read family — 4 tools in the chat-side office admission set.
- **Architecture**: recipe sandbox (`_IMPORT_PREFIX_WHITELIST` anchored on the
  xlsx library), workspace anchoring, transactional save. Deep dive: Step 3.

## 3. `powerpoint_tools`

- **Seam**: B — `get_tools()` spec dicts.
- **Gates**: `enable_powerpoint`.
- **Tools**: the pptx build/edit/read family — 5 tools in the chat-side office
  admission set.
- **Architecture**: same office doctrine (sandbox, anchoring, transactional
  save). Deep dive: Step 3.

## 3b. `powerbi_tools`

- **Seam**: B — `get_tools()` spec dicts (3 tools).
- **Gates**: `enable_powerbi` (per-software gate) + auto-admission on
  `.bim`/`.tmdl`/`.pbip` presence (`TOOL_LIBRARY_FILE_TYPES`).
- **File**: `default_tools/powerbi_tools/TOOLS.py` + `description.yaml`.

### Tools

| Tool | Purpose |
|---|---|
| `tool_powerbi_build_model` | Build a semantic model as `.bim` (TMSL JSON), `.tmdl`, or a `.pbip` project trio. |
| `tool_powerbi_edit_model` | Append tables / DAX measures / relationships, remove measures, set culture, append raw TMDL. |
| `tool_powerbi_read_model` | Structural inventory in `summary` / `measures` / `tables` / `full` modes. |

### Architecture highlights

- **Dependency-free**: stdlib only (`json` + hand-rendered TMDL). No COM, no
  Power BI desktop, no pip install — the produced text IS the model.
- **DAX-measures doctrine**: derived values are measures
  (`SUM(Sales[Amount])`, `DIVIDE(...)`); literals only for source data. DAX
  is validated **structurally** (balanced `()`/`[]`/quotes) and never
  evaluated — Power BI/Tabular Editor is the evaluating engine.
- **Spec normalization**: friendly type names map onto TMSL `dataType`, a
  valid `summarizeBy` is derived per type, and omitted table sources become a
  generated Power Query `M` CSV loader.
- **Referential integrity before writing**: relationship endpoints are
  cross-checked against declared tables/columns; measures must target a known
  table; duplicate table/column/measure names are rejected.
- **Transactional save**: `_WriteTransaction` snapshots every touched file (and
  the folders it creates for `.pbip`), writes, then validates with
  `_validate_output` (`_validate_bim_file` / `_validate_tmdl_text` /
  `_validate_pbip_project`). Failure restores the snapshot and returns
  `powerbi_model_failed_validation`.

## 3c. `outlook_tools`

- **Seam**: B — `get_tools()` spec dicts (4 tools).
- **Gates**: `enable_outlook` (per-software gate) + auto-admission on
  `.eml`/`.ics`/`.vcf` presence (`TOOL_LIBRARY_FILE_TYPES`).
- **File**: `default_tools/outlook_tools/TOOLS.py` + `description.yaml`.

### Tools

| Tool | Purpose |
|---|---|
| `tool_outlook_compose_email` | Real `.eml` (RFC 5322/MIME) — plain/HTML body, Cc/Bcc, workspace attachments. |
| `tool_outlook_create_meeting` | `.ics` VEVENT invitation — organizer, attendees, `UID`/`SEQUENCE`, `METHOD`. |
| `tool_outlook_create_contact` | `.vcf` vCard 3.0 contact card. |
| `tool_outlook_read_email` | Validate + read an `.eml` (headers, attachment metadata, bodies). |

### Architecture highlights

- **Dependency-free**: stdlib `email` (policy-aware MIME authoring + parsing)
  plus a hand-built iCalendar/vCard emitter. No COM, no Outlook install.
- **Real items, not previews**: the file is the deliverable and opens
  natively in Outlook/Thunderbird/Exchange/Google Calendar.
- **RFC compliance**: iCalendar lines use CRLF and are folded at 75 octets
  (`_fold_ics_line`), `TEXT` values are escaped (`_ics_escape`), invitees
  carry `CN`/`ROLE`, and HTML mail gets an automatic plain-text alternative.
- **Workspace-only attachments**: `_resolve_workspace_file` rejects absolute
  paths and `..` (workspace escape) and fails the call on a missing file.
- **Transactional save**: `_WriteTransaction` snapshot → write → re-parse
  (`_validate_eml_file` / `_validate_ics_text` / `_validate_vcf_text`) →
  rollback with `outlook_item_failed_validation` on failure.

## 4. `office_files_builder`

- **Seam**: B — `get_tools()` spec dicts (the "spec-dict builder" library).
- **Gates**: office-family any-flag rule.
- **Purpose**: building office files from structured specs.
- **Architecture**: same office doctrine. Deep dive: Step 3.

## 5. `document_editor`

- **Seam**: A — AST-parsed top-level `tool_*` functions with docstrings (the
  canonical Seam-A example).
- **Gates**: office-family any-flag rule (no per-software gate).
- **Tools** (per verified findings): `tool_find_text_in_document`,
  `tool_read_document_comments`, `tool_get_document_info`, plus precise
  docx highlighting (`_highlight_docx_text` with run-splitting) and real PDF
  annotations (`page.add_text_annot` / `set_info`).
- **Architecture**: document-agnostic inspection/editing across formats.
  Deep dive: Step 3.

## 6. `computer_use`

- **Seam**: per verified findings — screenshot backend injection
  (`cu._BACKEND` / `_BACKEND_ERROR`), gated.
- **Gates**: `enable_computer_use` (see
  [`../flags/enable_computer_use.md`](../flags/enable_computer_use.md)).
- **Purpose**: screen interaction (screenshots, input automation).
- Deep dive: Step 3.

## 7. `execute_python` / `execute_python_data_query` / `semantic_data_engineer`

- **Seam**: code-execution family.
- **Gates**: `enable_code_execution` / `enable_data_tools` (see
  [`../flags/enable_code_execution.md`](../flags/enable_code_execution.md),
  [`../flags/enable_data_tools.md`](../flags/enable_data_tools.md)).
- **Purpose**: running Python code, querying data files, semantic data
  engineering over workspace data.
- **Note**: `semantic_data_engineer` is the library the tools README calls out
  as dynamically mountable based on workspace context (data files detected).
- Deep dive: Step 3.

## 8. `as_is_document_tools` ✅ (fully verified)

- **Purpose**: Inspect, read, selectively search, and _visually_ render
  documents in the workspace without prompt-context bloat. Handles PDF,
  DOCX, XLSX, PPTX, and plain text.
- **Seam**: B — `get_tools()` spec dicts (6 tools).
- **Gates**: office-family any-flag rule (`enable_office_files` /
  `enable_powerpoint` / `enable_word` / `enable_excel`).
- **File**: `default_tools/as_is_document_tools/as_is_document_tools.py`
  \+ `description.yaml` (v1.2.0).

### Tools

| Tool | Purpose |
|---|---|
| `tool_inspect_document` | Returns structural metadata (page/sheet/slide/paragraph counts, headings). Call FIRST to plan the read/render. |
| `tool_read_document_content` | Extracts readable TEXT from a document (or page/sheet range) up to a char budget. Falls back to embedded-figure extraction when a page yields no text. |
| `tool_render_pdf_pages` | **Rasterizes PDF page(s) to images for ONE-SHOT visual inspection** — scanned pages, curves, plots, diagrams, schematics. Optionally also harvests embedded raster figures. Returns `images` + `image_media_types` + `prompt_injection` for the NEXT round only (`ephemeral=True`). |
| `tool_grep_document` | Keyword/regex search without loading the whole file. Returns match locations + snippets. |
| `tool_add_word_comment` | Adds a native Word review-pane comment anchored on `search_text` or `paragraph_index`. |
| `tool_get_word_comments` | Lists all native Word review comments in a `.docx`. |

### Architecture highlights — the ephemeral-render doctrine

The library's renderer is governed by four well-documented rules
(docstring + description.yaml + `prompt_injection` string):

1. **Ephemeral-by-design.** Rendered images are attached to the **next
   round only** via the vision-hydration payload. They are NOT persisted
   across rounds. A 200-page scanned PDF would otherwise permanently bloat
   the context; the model is explicitly told (in `prompt_injection`) to
   persist every finding into the scratchpad or an artifact **before the
   round ends**.
2. **Hard-capped rendering.** `_MAX_RENDER_PAGES = 12` is a hard ceiling
   per call. Requests for more pages are truncated with a `warning` key
   emitted in the result — the model must iterate with narrower selectors
   (`"1-10"`, then `"11-20"`) rather than dumping the whole document.
3. **Predictable token cost.** Every image is downscaled to
   `_PDF_RENDER_MAX_DIM = 1600` px on its longest side, then JPEG-encoded
   at `_PDF_RENDER_JPEG_Q = 85`. This keeps vision-token budgets stable
   across scanned vs. vector PDFs. `dpi` is user-tunable (clamped 72–300).
4. **Selector-driven.** `_parse_page_selector` accepts `"3"`, `"2-6"`,
   `"1,4,9-11"`, empty (= all pages). Out-of-range values are clamped,
   reversed ranges normalized, unparseable tokens ignored; on garbage
   input the function falls back to all pages so the caller never gets an
   empty selection.

**Encoding fallback** (`_resize_and_encode_image`):

- RGBA  → PNG (alpha preserved).
- RGB / L → JPEG @ `_PDF_RENDER_JPEG_Q`.
- Pillow unavailable / decode failure → returns raw bytes as `image/png`
  so the round never crashes on an exotic embedded codec.

**Result contract** (ricks through the standard pass-through keys — see
[10_TOOLSET_AUTHORING_GUIDE.md](./10_TOOLSET_AUTHORING_GUIDE.md) §5):

```python
{
    "success": True,
    "file_name": "scan.pdf",
    "total_pages": 42,
    "pages_rendered": [7],
    "image_count": 1,
    "content": "...",
    "output": "...",
    "images": ["<base64>"],
    "image_media_types": ["image/jpeg"],
    "ephemeral": True,
    "prompt_injection": "[SYSTEM: ... persist every useful finding ...]",
    "warning": "<present iff request was truncated>",
}
```

Deep dive: [08_LIBRARY_DEEP_DIVES.md](./08_LIBRARY_DEEP_DIVES.md) §8.

## 9. `models_tools`

- **Gates**: `list_available_models` (see
  [`../flags/list_available_models.md`](../flags/list_available_models.md)).
- **Purpose**: listing/inspecting available models.
- Deep dive: Step 3.

## 10. `git_manager` / `system_shell`

- **Purpose**: repository operations and shell command execution.
- **Caution**: highest-privilege libraries; admission is strictly flag-gated.
- Deep dive: Step 3.

## 11. `ros_turtlebot`

- **Purpose**: ROS/TurtleBot robotics control.
- Deep dive: Step 3.

## 12. Other libraries on disk

The `default_tools/` folder also contains: `debug_toolset`, `dummy_test_tool`,
`execute_multi_file_service`, `execute_sparql_query`, `execute_sql_query`,
`file_organizer`, `hue`, `inspect_text`, `matter_controller`,
`tool_maker`, `user_interaction_demo`, `user_interactive_tools`, `vlm_query`,
`workspace_tools`. These follow the same two-seam discovery and the same
fail-closed gating; per-library deep dives are extended in Step 3 where
hydrated ground truth permits. *(Surface-level entries — pending deeper
scouting.)*

---

## 13. Key invariants

- Every library uses exactly one discovery seam: AST (`tool_*` + docstrings)
  or `get_tools()` spec dicts — never both, never neither.
- The office doctrine (recipe sandbox, workspace-only media anchoring,
  transactional `_save_and_verify` + `_validate_office_file`) is shared by
  `word_tools`, `excel_tools`, `powerpoint_tools`, `office_files_builder`.
  `powerbi_tools` and `outlook_tools` share the same **transactional
  snapshot → validate → rollback** guarantee but need no recipe sandbox: they
  emit declarative text (TMSL/TMDL/iCalendar/vCard) rather than executing
  LLM-authored Python, and both are dependency-free.
- **Workspace rule**: asset references MUST use `media()`/`resolve_path()`;
  `_resolve_media_path` rejects absolute paths and `..`; no `os.chdir`.
- `word_tools`' comment engine writes **real Word comments**
  (`_ensure_comments_part` OPC part + `relate_to(RT.COMMENTS)`), with
  collision-safe ids and UTC timestamps — the inline `[COMMENT by X: ...]`
  fallback is historical.
- `init_tools_library(config=None)` in exemplar libraries never raises
  (pipmaster soft-fail).
- Libraries marked "surface-level — pending deeper scouting" are documented
  from verified findings only; no details are invented.