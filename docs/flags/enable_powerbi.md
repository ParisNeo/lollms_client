
# `enable_powerbi: bool = False`

**Category**: Tools & Security

## What it does

Mounts the `powerbi_tools` LCP toolset — build, edit and read Power BI
**semantic models** as text artifacts. Three tools:

- `tool_powerbi_build_model(file, tables, relationships, measures, ...)` —
  create a brand-new model as `.bim` (TMSL JSON), `.tmdl` (textual model) or
  `<name>.pbip` (Power BI Project folder trio).
- `tool_powerbi_edit_model(file, ...)` — append tables/DAX measures/
  relationships, remove measures, set the culture, or append raw TMDL; the
  pre-edit bytes are restored if validation fails.
- `tool_powerbi_read_model(file, mode)` — validate, then return an inventory
  (`summary` / `measures` / `tables` / `full`).

Supported artifacts: `.bim`, `.tmdl`, `.pbip` (the `.pbip` pointer file plus
its `<name>.SemanticModel/` and `<name>.Report/` folders).

## What to expect — DAX MEASURES ONLY (critical doctrine)

**NEVER hardcode a computed result as a column.** Any derived value MUST be a
DAX measure so the engine evaluates it at query time:

```python
measures=[
    {"name": "Total Sales", "expression": "SUM(Sales[Amount])",
     "table": "Sales", "format_string": "#,##0.00"},
    {"name": "Margin", "expression": "DIVIDE([Profit], [Total Sales])",
     "table": "Sales", "format_string": "0.0%"},
]
```

- **Literals ONLY for source input data**: raw values belong in the source
  columns the user provided. Every derived value is a measure.
- **DAX is validated structurally, never evaluated**: parentheses, brackets
  and string literals must balance. Power BI (or Tabular Editor) is the
  evaluating engine — the tool writes a model, it does not compute results.
- **Relationships are cross-checked**: a `from_*`/`to_*` pair that points at a
  table or column not declared in the model is rejected before any file is
  written.

Other behavior:

- **NO vision gate and NO pip install**: the mount is unconditional when the
  flag is set, and generation is stdlib-only (JSON + hand-rendered TMDL) — no
  COM, no Power BI desktop, no `openpyxl`-style dependency. Expect no slow
  first call.
- **Table sources**: omit `source` and the table loads `<table>.csv` through a
  generated Power Query `M` expression; pass
  `source={"type": "m", "expression": "..."}` for your own query.
- **Transactional saves**: every write snapshots the existing files, writes,
  then structurally validates (JSON parse + required TMSL keys for `.bim`;
  `model`/`table` blocks and balanced ` ``` ` fences for `.tmdl`; the full
  folder trio for `.pbip`). A failure restores the pre-save bytes and returns
  the machine-readable code `powerbi_model_failed_validation` — the model
  fixes the definition and retries.
- **Fail-closed LCP gate**: `powerbi_tools` is office-family and never
  auto-discovers — it appears only when this flag is set **or** a
  `.pbip`/`.bim`/`.tmdl` file is present in the workspace or the discussion's
  artifacts (file-type auto-admission).

## Recovering generated stuff

- Tools write into the discussion working directory
  (`tool_context["working_dir"]`, i.e. the discussion's `workspace_data_path`).
- Tool result keys: `workspace_file`, `file_name` (sanitized), `summary`
  (`table_count` / `measure_count` / `relationship_count`). For `.pbip`, the
  `workspace_file` is the pointer file and `context_files` carries it; the
  semantic model itself lives at `<name>.SemanticModel/model.bim`.
- Files are auto-registered as artifacts by `_sync_tool_artifacts` (workspace
  snapshot diffing) — recover via `discussion.artefacts.get(...)` or open
  `workspace_file` directly on disk.
- The turn result's `"artefacts"` array also lists them.

## Usage

```python
result = discussion.chat(
    "Build a Power BI semantic model over sales.csv: a Sales table, a Date "
    "dimension, one relationship, and DAX measures for total sales and margin",
    enable_powerbi=True,
)
# The model writes measures ([Total Sales] = SUM(Sales[Amount])), NOT literal
# result columns.
# Recover: discussion.artefacts.get("model.bim")
```

Validate a definition without writing anything:

```python
result = discussion.chat(
    "Check this model spec before we write it: two tables and one relationship",
    enable_powerbi=True,
)
# The model calls tool_powerbi_build_model(..., validate_only=True) and gets a
# structural report instead of a file.
```

## Related flags

- [`enable_excel`](enable_excel.md) — the spreadsheet workbook sibling
  (`openpyxl` recipes, formulas doctrine).
- [`enable_powerpoint`](enable_powerpoint.md) / [`enable_word`](enable_word.md)
  — the OOXML document toolsets.
- [`enable_outlook`](enable_outlook.md) — the Outlook mail/calendar sibling.
- [`enable_office_files`](enable_office_files.md) — deprecated legacy umbrella.
  It does **not** admit `powerbi_tools`: the legacy flag covers only the four
  OOXML/PDF toolsets.
