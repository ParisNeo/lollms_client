
"""
Power BI Tools — dedicated LCP toolset for Power BI semantic models.

Doctrine (read before building a model):
- A Power BI semantic model is DECLARATIVE metadata: tables, columns,
  relationships and DAX measures. NEVER hardcode computed results as columns:
  computed values MUST be DAX measures (SUM, DIVIDE, CALCULATE, ...) so the
  engine evaluates them at query time. Literal values are ONLY for source data.
- Three output shapes are supported, all text-based (no proprietary binary
  writer, no COM, no pip dependency):
    * ``.bim``   — TMSL JSON document (Tabular Editor / XMLA deploy / pbip).
    * ``.tmdl``  — TMDL textual model definition.
    * ``.pbip``  — Power BI Project folder: ``<name>.pbip`` pointer file plus
                   ``<name>.SemanticModel/`` (``.platform`` + ``model.bim``)
                   and ``<name>.Report/`` (``.platform`` + ``report.json``).
- Every write is transactional: pre-existing files are snapshotted and restored
  if structural validation fails, so a broken model never reaches the workspace.
- DAX expressions are validated STRUCTURALLY (balanced parentheses/brackets,
  balanced quotes, non-empty) — they are never evaluated here. Power BI (or
  Tabular Editor) is the evaluator.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ascii_colors import ASCIIColors

TOOL_LIBRARY_NAME = "Power BI Tools"
TOOL_LIBRARY_DESC = (
    "Build, edit and read Power BI semantic models as text: TMSL ``.bim`` JSON, "
    "``.tmdl`` textual models, and ``.pbip`` Power BI Project folders "
    "(pointer file + SemanticModel/Report). DOCTRINE: computed values are DAX "
    "MEASURES (SUM, DIVIDE, CALCULATE, ...) — never hardcoded result columns; "
    "literals are only for source data. Every write is transactional: files are "
    "snapshotted, structurally validated, and rolled back on failure so a broken "
    "model never lands in the workspace. DAX is validated structurally "
    "(parenthesis/bracket/quote balance), never evaluated."
)
TOOL_LIBRARY_ICON = "📊"
# Admitted by the LCP OFFICE-FAMILY SESSION GATE, exactly like word_tools /
# excel_tools / powerpoint_tools: the stem is registered in
# _OFFICE_LIBRARY_STEMS + _PER_SOFTWARE_GATES ("enable_powerbi") and
# _PER_SOFTWARE_FILE_TYPES (".bim/.tmdl/.pbip" auto-admission). Deliberately NO
# TOOL_LIBRARY_LOAD_FLAG here — that gate resolves against host_tool_configs /
# constructor kwargs only, which the chat layer does not populate, so declaring
# one would refuse every mount even when the session flag is live.
TOOL_LIBRARY_FILE_TYPES = [".pbip", ".bim", ".tmdl"]

_PBI_SUFFIXES = (".pbip", ".bim", ".tmdl")
_DEFAULT_BIM_NAME = "model.bim"
_DEFAULT_TMDL_NAME = "model.tmdl"
_DEFAULT_COMPATIBILITY_LEVEL = 1550
_MAX_BACKUP_BYTES = 32 * 1024 * 1024
_PBI_FAILURE_CODE = "powerbi_model_failed_validation"

_DATA_TYPE_MAP = {
    "string": "string",
    "text": "string",
    "str": "string",
    "int": "int64",
    "int32": "int64",
    "int64": "int64",
    "integer": "int64",
    "long": "int64",
    "double": "double",
    "float": "double",
    "number": "double",
    "real": "double",
    "decimal": "decimal",
    "currency": "decimal",
    "bool": "boolean",
    "boolean": "boolean",
    "date": "dateTime",
    "datetime": "dateTime",
    "datetimezone": "dateTime",
    "time": "dateTime",
}

_SUMMARIZE_VALUES = frozenset(
    {"none", "sum", "average", "min", "max", "count", "distinctCount"}
)
_NUMERIC_DATA_TYPES = frozenset({"int64", "double", "decimal"})

_M_NAME_SAFE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_IDENTIFIER_FORBIDDEN = ("\x00", "\n", "\r", '"', "'", "[", "]", "=")


def init_tools_library(config: dict = None) -> None:  # noqa: ANN001 - host contract
    """Never raises: this library has no third-party dependency."""
    try:
        _ = config
    except Exception as exc:  # noqa: BLE001 - init must never propagate
        ASCIIColors.warning(f"[powerbi_tools] init warning: {exc}")


# ────────────────────────── workspace plumbing ──────────────────────────


def _resolve_working_dir(discussion_instance: Optional[Any]) -> Path:
    """Workspace the tool reads from / writes to (discussion workspace or CWD)."""
    if discussion_instance is not None:
        workspace = getattr(discussion_instance, "workspace_data_path", None)
        if workspace:
            return Path(workspace)
    return Path(".")


def _sanitize_file_name(file: str, default: str) -> str:
    """Strips path components from a file name and applies the default when empty."""
    name = (file or "").strip()
    if not name:
        return default
    name = Path(name.replace("\\", "/")).name
    if not name or name in (".", ".."):
        return default
    return name


def _resolve_existing_file(ref: Any, working_dir: Path) -> Path:
    """Resolves a user-supplied reference to an existing model on disk.

    Tries the literal path first (absolute as-is, relative against the
    workspace), then re-anchors the basename onto the workspace so a reference
    built from the wrong folder still finds the file.
    """
    raw = str(ref or "").strip().strip('"').strip("'")
    candidate = Path(raw)
    literal = candidate if candidate.is_absolute() else (working_dir / candidate)
    if literal.exists():
        return literal

    basename = Path(raw.replace("\\", "/")).name
    if basename:
        for root in (working_dir, working_dir.parent):
            try:
                probe = (root / basename).resolve()
            except (OSError, RuntimeError):
                continue
            if probe.exists():
                return probe
    return literal


def _require_suffix(file: str, tool_name: str) -> Optional[Dict[str, Any]]:
    """Returns a structured failure when the file extension is not a Power BI one."""
    actual = Path(str(file or "")).suffix.lower()
    if actual not in _PBI_SUFFIXES:
        return {
            "success": False,
            "error": (
                f"{tool_name} requires a {'/'.join(_PBI_SUFFIXES)} file, got "
                f"'{actual or '(no extension)'}'."
            ),
            "code": "wrong_file_type_for_tool",
        }
    return None


def _as_list(value: Any) -> List[Any]:
    """Normalizes None / scalar / sequence into a list (never raises)."""
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return [value]
        if isinstance(parsed, (list, tuple)):
            return list(parsed)
        return [parsed]
    return [value]


def _as_dict(value: Any) -> Dict[str, Any]:
    """Normalizes a dict-or-JSON-string into a dict (empty dict otherwise)."""
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


# ────────────────────────── transactional writes ──────────────────────────


class _WriteTransaction:
    """Snapshot → write → validate → rollback-on-failure for files and folders."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._files: List[Tuple[Path, Optional[bytes]]] = []
        self._dirs: List[Path] = []

    def track_dir(self, directory: Path) -> None:
        """Records a directory so rollback can remove it when it ends up empty."""
        self._dirs.append(directory)

    def write_bytes(self, path: Path, payload: bytes) -> None:
        """Writes a file after snapshotting its previous bytes (if any)."""
        existed = path.is_file()
        if existed:
            size = path.stat().st_size
            if size > _MAX_BACKUP_BYTES:
                raise ValueError(
                    f"Refusing to overwrite '{path.name}' ({size} bytes): larger than "
                    f"the {_MAX_BACKUP_BYTES} byte backup budget."
                )
            self._files.append((path, path.read_bytes()))
        else:
            self._files.append((path, None))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    def write_text(self, path: Path, text: str) -> None:
        """Writes UTF-8 text (newline-normalised to ``\\n``)."""
        self.write_bytes(path, text.replace("\r\n", "\n").encode("utf-8"))

    def rollback(self) -> None:
        """Restores every snapshotted file and prunes directories it created."""
        for path, snapshot in reversed(self._files):
            try:
                if snapshot is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(snapshot)
            except OSError:
                continue
        for directory in reversed(self._dirs):
            try:
                if directory.is_dir() and not any(directory.iterdir()):
                    directory.rmdir()
            except OSError:
                continue


# ────────────────────────── schema normalisation ──────────────────────────


def _clean_identifier(value: Any, label: str) -> str:
    """Validates a table/column/measure name and returns it stripped."""
    name = str(value or "").strip()
    if not name:
        raise ValueError(f"{label} name must not be empty.")
    for forbidden in _IDENTIFIER_FORBIDDEN:
        if forbidden in name:
            raise ValueError(
                f"{label} name '{name}' contains the forbidden character "
                f"{forbidden!r}."
            )
    return name


def _normalize_data_type(raw: Any, table: str, column: str) -> str:
    """Maps a friendly type name onto a TMSL data type."""
    key = str(raw or "string").strip().lower()
    mapped = _DATA_TYPE_MAP.get(key)
    if mapped is None:
        raise ValueError(
            f"Column '{table}'[{column}] has unsupported data_type '{raw}'. "
            f"Supported: {', '.join(sorted(set(_DATA_TYPE_MAP.values())))}."
        )
    return mapped


def _normalize_summarize(raw: Any, data_type: str) -> str:
    """Returns a valid TMSL ``summarizeBy`` value for the column."""
    if raw is None or str(raw).strip() == "":
        return "sum" if data_type in _NUMERIC_DATA_TYPES else "none"
    value = str(raw).strip()
    for allowed in _SUMMARIZE_VALUES:
        if value.lower() == allowed.lower():
            return allowed
    raise ValueError(
        f"summarize_by '{raw}' is invalid. Supported: "
        f"{', '.join(sorted(_SUMMARIZE_VALUES))}."
    )


def _default_m_expression(table_name: str, source_path: str = "") -> str:
    """Builds a CSV-loading Power Query M expression for a table."""
    relative = (source_path or f"{table_name}.csv").replace("\\", "/")
    escaped = relative.replace('"', '""')
    return (
        f'let\n    Source = Csv.Document(File.Contents("{escaped}"),'
        "[Delimiter=\",\", Columns=null, Encoding=65001, QuoteStyle=QuoteStyle.Csv]),\n"
        "    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars=true])\n"
        "in\n    Promoted"
    )


def _normalize_columns(raw_columns: Any, table: str) -> List[Dict[str, Any]]:
    """Normalizes a table's column list into TMSL column objects."""
    entries = _as_list(raw_columns)
    if not entries:
        raise ValueError(
            f"Table '{table}' declares no columns. Provide at least one column "
            "({'name': 'Amount', 'data_type': 'double'})."
        )
    columns: List[Dict[str, Any]] = []
    seen: set = set()
    for entry in entries:
        if isinstance(entry, str):
            spec: Dict[str, Any] = {"name": entry}
        else:
            spec = _as_dict(entry)
        name = _clean_identifier(spec.get("name"), f"Table '{table}' column")
        if name.lower() in seen:
            raise ValueError(f"Table '{table}' declares column '{name}' twice.")
        seen.add(name.lower())
        data_type = _normalize_data_type(spec.get("data_type"), table, name)
        column: Dict[str, Any] = {
            "name": name,
            "dataType": data_type,
            "sourceColumn": str(spec.get("source_column") or name),
        }
        summarize_by = _normalize_summarize(spec.get("summarize_by"), data_type)
        if summarize_by != "sum":  # 'sum' is the engine default for numerics
            column["summarizeBy"] = summarize_by
        format_string = str(spec.get("format_string") or "").strip()
        if format_string:
            column["formatString"] = format_string
        if spec.get("hidden"):
            column["isHidden"] = True
        columns.append(column)
    return columns


def _validate_dax(expression: Any, measure_name: str) -> str:
    """Structural DAX validation: non-empty, balanced (), [], and quotes."""
    text = str(expression or "").strip()
    if not text:
        raise ValueError(f"Measure '{measure_name}' has an empty DAX expression.")
    pairs = {")": "(", "]": "["}
    stack: List[str] = []
    in_string = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == '"':
            if in_string and index + 1 < len(text) and text[index + 1] == '"':
                index += 2
                continue
            in_string = not in_string
            index += 1
            continue
        if in_string:
            index += 1
            continue
        if char in "([":
            stack.append(char)
        elif char in ")]":
            if not stack or stack.pop() != pairs[char]:
                raise ValueError(
                    f"Measure '{measure_name}' has unbalanced brackets near "
                    f"'{text[max(0, index - 20):index + 1]}'."
                )
        index += 1
    if in_string:
        raise ValueError(f"Measure '{measure_name}' has an unterminated string literal.")
    if stack:
        raise ValueError(
            f"Measure '{measure_name}' has unclosed {stack[-1]!r} — "
            f"{len(stack)} bracket(s) left open."
        )
    return text


def _normalize_measures(raw_measures: Any, default_table: str) -> Dict[str, List[Dict[str, Any]]]:
    """Groups normalized measure definitions by owning table name."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for entry in _as_list(raw_measures):
        spec = _as_dict(entry) if not isinstance(entry, str) else {"expression": entry}
        expression = spec.get("expression") or spec.get("dax")
        name = _clean_identifier(spec.get("name"), "Measure")
        table = str(spec.get("table") or default_table or "").strip()
        if not table:
            raise ValueError(
                f"Measure '{name}' does not declare a table and no default table "
                "is available (pass table='<TableName>')."
            )
        measure: Dict[str, Any] = {
            "name": name,
            "expression": _validate_dax(expression, name),
        }
        format_string = str(spec.get("format_string") or "").strip()
        if format_string:
            measure["formatString"] = format_string
        description = str(spec.get("description") or "").strip()
        if description:
            measure["description"] = description
        grouped.setdefault(table, []).append(measure)
    return grouped


def _normalize_relationships(raw_relationships: Any) -> List[Dict[str, Any]]:
    """Normalizes relationship definitions into TMSL relationship objects."""
    relationships: List[Dict[str, Any]] = []
    for index, entry in enumerate(_as_list(raw_relationships), start=1):
        spec = _as_dict(entry)
        from_table = _clean_identifier(spec.get("from_table"), "Relationship from_table")
        from_column = _clean_identifier(spec.get("from_column"), "Relationship from_column")
        to_table = _clean_identifier(spec.get("to_table"), "Relationship to_table")
        to_column = _clean_identifier(spec.get("to_column"), "Relationship to_column")
        cardinality = str(spec.get("cardinality") or "manyToOne").strip()
        cross_filter = str(spec.get("cross_filter") or "oneDirection").strip()
        relationship: Dict[str, Any] = {
            "name": str(spec.get("name") or f"rel_{from_table}_{to_table}_{index}"),
            "fromTable": from_table,
            "fromColumn": from_column,
            "toTable": to_table,
            "toColumn": to_column,
        }
        if cardinality != "manyToOne":
            relationship["fromCardinality"] = "many"
            relationship["toCardinality"] = {
                "oneToMany": "many",
                "oneToOne": "one",
            }.get(cardinality, "one")
        if cross_filter != "oneDirection":
            relationship["crossFilteringBehavior"] = cross_filter
        relationships.append(relationship)
    return relationships


def _normalize_tables(raw_tables: Any) -> List[Dict[str, Any]]:
    """Normalizes the table list (columns + partition + optional measures)."""
    entries = _as_list(raw_tables)
    if not entries:
        raise ValueError(
            "No tables provided. Pass tables=[{'name': 'Sales', 'columns': [...]}]."
        )
    tables: List[Dict[str, Any]] = []
    seen: set = set()
    for entry in entries:
        spec = _as_dict(entry)
        name = _clean_identifier(spec.get("name"), "Table")
        if name.lower() in seen:
            raise ValueError(f"Table '{name}' is declared twice.")
        seen.add(name.lower())
        columns = _normalize_columns(spec.get("columns"), name)
        source = _as_dict(spec.get("source"))
        source_type = str(source.get("type") or "m").strip().lower()
        if source_type != "m":
            raise ValueError(
                f"Table '{name}' source type '{source_type}' is unsupported. Use "
                "type='m' with an explicit Power Query expression, or omit source "
                "to load '<table>.csv'."
            )
        expression = str(source.get("expression") or "").strip()
        if not expression:
            expression = _default_m_expression(name, str(source.get("path") or ""))
        table: Dict[str, Any] = {
            "name": name,
            "columns": columns,
            "partitions": [
                {
                    "name": name,
                    "mode": "import",
                    "source": {"type": "m", "expression": expression},
                }
            ],
        }
        measures = _normalize_measures(spec.get("measures"), name).get(name, [])
        if measures:
            table["measures"] = measures
        description = str(spec.get("description") or "").strip()
        if description:
            table["description"] = description
        tables.append(table)
    return tables


def _attach_grouped_measures(
    tables: List[Dict[str, Any]], grouped: Dict[str, List[Dict[str, Any]]]
) -> None:
    """Attaches externally declared measures to their owning tables (in place)."""
    by_name = {table["name"].lower(): table for table in tables}
    for table_name, measures in grouped.items():
        target = by_name.get(table_name.lower())
        if target is None:
            raise ValueError(
                f"Measure(s) target table '{table_name}', which is not part of the model. "
                f"Known tables: {', '.join(t['name'] for t in tables)}."
            )
        existing = {m["name"].lower() for m in target.get("measures", [])}
        for measure in measures:
            if measure["name"].lower() in existing:
                raise ValueError(
                    f"Measure '{measure['name']}' is declared twice on table "
                    f"'{target['name']}'."
                )
            target.setdefault("measures", []).append(measure)
            existing.add(measure["name"].lower())


def _validate_relationship_targets(
    tables: Sequence[Dict[str, Any]], relationships: Sequence[Dict[str, Any]]
) -> None:
    """Ensures every relationship endpoint exists in the model (fail fast)."""
    columns_by_table = {
        table["name"].lower(): {c["name"].lower() for c in table["columns"]}
        for table in tables
    }
    for relationship in relationships:
        for side in ("from", "to"):
            table_name = relationship[f"{side}Table"]
            column_name = relationship[f"{side}Column"]
            known_columns = columns_by_table.get(table_name.lower())
            if known_columns is None:
                raise ValueError(
                    f"Relationship '{relationship['name']}' references unknown table "
                    f"'{table_name}'."
                )
            if column_name.lower() not in known_columns:
                raise ValueError(
                    f"Relationship '{relationship['name']}' references unknown column "
                    f"'{table_name}'[{column_name}]."
                )


def _build_tmsl_document(
    model_name: str,
    tables: List[Dict[str, Any]],
    relationships: List[Dict[str, Any]],
    culture: str,
    compatibility_level: int,
) -> Dict[str, Any]:
    """Assembles the TMSL (model.bim) document."""
    model: Dict[str, Any] = {
        "culture": culture,
        "tables": tables,
    }
    if relationships:
        model["relationships"] = relationships
    return {
        "name": model_name,
        "compatibilityLevel": int(compatibility_level),
        "model": model,
    }


def _tmdl_quote(name: str) -> str:
    """Quotes a TMDL identifier only when it is not a bare-word-safe name."""
    return name if _M_NAME_SAFE.match(name) else f"'{name}'"


def _render_tmdl(document: Dict[str, Any]) -> str:
    """Renders a TMSL document as TMDL text (tabs, model/table/column blocks)."""
    model = document.get("model", {})
    lines: List[str] = [
        f"model {_tmdl_quote(str(document.get('name') or 'Model'))}",
        f"\tculture: {model.get('culture', 'en-US')}",
    ]
    for table in model.get("tables", []):
        lines.append("")
        lines.append(f"\ttable {_tmdl_quote(table['name'])}")
        if table.get("description"):
            lines.append(f"\t\tdescription: {json.dumps(table['description'])}")
        for column in table.get("columns", []):
            lines.append("")
            lines.append(f"\t\tcolumn {_tmdl_quote(column['name'])}")
            lines.append(f"\t\t\tdataType: {column['dataType']}")
            lines.append(f"\t\t\tsourceColumn: {column['sourceColumn']}")
            if column.get("summarizeBy"):
                lines.append(f"\t\t\tsummarizeBy: {column['summarizeBy']}")
            if column.get("formatString"):
                lines.append(f"\t\t\tformatString: {column['formatString']}")
            if column.get("isHidden"):
                lines.append("\t\t\tisHidden")
        for measure in table.get("measures", []):
            lines.append("")
            lines.append(
                f"\t\tmeasure {_tmdl_quote(measure['name'])} = {measure['expression']}"
            )
            if measure.get("formatString"):
                lines.append(f"\t\t\tformatString: {measure['formatString']}")
            if measure.get("description"):
                lines.append(f"\t\t\tdescription: {json.dumps(measure['description'])}")
        for partition in table.get("partitions", []):
            lines.append("")
            lines.append(f"\t\tpartition {_tmdl_quote(partition['name'])} = m")
            lines.append(f"\t\t\tmode: {partition.get('mode', 'import')}")
            expression = partition.get("source", {}).get("expression", "")
            lines.append('\t\t\tsource = ```')
            for chunk in str(expression).splitlines() or [""]:
                lines.append(f"\t\t\t\t{chunk}")
            lines.append("\t\t\t```")
    for relationship in model.get("relationships", []):
        lines.append("")
        lines.append(f"\trelationship {_tmdl_quote(relationship['name'])}")
        lines.append(f"\t\tfromColumn: {_tmdl_quote(relationship['fromTable'])}.{_tmdl_quote(relationship['fromColumn'])}")
        lines.append(f"\t\ttoColumn: {_tmdl_quote(relationship['toTable'])}.{_tmdl_quote(relationship['toColumn'])}")
    return "\n".join(lines).strip() + "\n"


# ────────────────────────── validation ──────────────────────────


def _validate_tmsl_document(document: Any) -> Tuple[bool, str]:
    """Structural validation of a parsed TMSL document."""
    if not isinstance(document, dict):
        return False, "TMSL root is not a JSON object"
    if "compatibilityLevel" not in document:
        return False, "missing 'compatibilityLevel'"
    model = document.get("model")
    if not isinstance(model, dict):
        return False, "missing 'model' object"
    tables = model.get("tables")
    if not isinstance(tables, list) or not tables:
        return False, "'model.tables' must be a non-empty list"
    for table in tables:
        if not isinstance(table, dict) or not table.get("name"):
            return False, "a table entry is missing 'name'"
        columns = table.get("columns")
        if not isinstance(columns, list) or not columns:
            return False, f"table '{table.get('name')}' has no columns"
        for column in columns:
            if not isinstance(column, dict) or not column.get("name") or not column.get("dataType"):
                return False, f"table '{table.get('name')}' has an invalid column entry"
        for measure in table.get("measures", []) or []:
            if not isinstance(measure, dict) or not measure.get("name") or not measure.get("expression"):
                return False, f"table '{table.get('name')}' has an invalid measure entry"
        partitions = table.get("partitions")
        if not isinstance(partitions, list) or not partitions:
            return False, f"table '{table.get('name')}' has no partitions"
    return True, "ok"


def _validate_tmdl_text(text: str) -> Tuple[bool, str]:
    """Structural validation of TMDL text (model + table blocks + balanced fences)."""
    if not text.strip():
        return False, "TMDL document is empty"
    if not re.search(r"^\s*model\s+\S+", text, re.MULTILINE):
        return False, "missing 'model <Name>' header"
    if not re.search(r"^\s*table\s+\S+", text, re.MULTILINE):
        return False, "no 'table' block found"
    if text.count("```") % 2 != 0:
        return False, "unbalanced ``` source fence in a partition block"
    return True, "ok"


def _validate_bim_file(path: Path) -> Tuple[bool, str]:
    """Reads a ``.bim`` file and validates its TMSL structure."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"cannot read/parse JSON: {exc}"
    return _validate_tmsl_document(document)


def _validate_tmdl_file(path: Path) -> Tuple[bool, str]:
    """Reads a ``.tmdl`` file and validates its textual structure."""
    try:
        return _validate_tmdl_text(path.read_text(encoding="utf-8"))
    except OSError as exc:
        return False, f"cannot read file: {exc}"


def _validate_pbip_project(pointer: Path) -> Tuple[bool, str]:
    """Validates a ``.pbip`` project: pointer JSON, folders, and semantic model."""
    try:
        pointer_doc = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"cannot read/parse '{pointer.name}': {exc}"
    if not isinstance(pointer_doc, dict) or "artifacts" not in pointer_doc:
        return False, "pointer file is missing the 'artifacts' array"
    project_dir = pointer.parent
    stem = pointer.stem
    semantic_dir = project_dir / f"{stem}.SemanticModel"
    platform = semantic_dir / ".platform"
    if not semantic_dir.is_dir():
        return False, f"missing folder '{semantic_dir.name}'"
    if not platform.is_file():
        return False, f"missing '{semantic_dir.name}/.platform'"
    try:
        json.loads(platform.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"invalid '{semantic_dir.name}/.platform': {exc}"
    model_file = semantic_dir / _DEFAULT_BIM_NAME
    if not model_file.is_file():
        alt = semantic_dir / _DEFAULT_TMDL_NAME
        if not alt.is_file():
            return False, f"'{semantic_dir.name}' holds neither model.bim nor model.tmdl"
        return _validate_tmdl_file(alt)
    return _validate_bim_file(model_file)


def _validate_output(path: Path) -> Tuple[bool, str]:
    """Dispatches validation on the produced artifact's suffix."""
    suffix = path.suffix.lower()
    if suffix == ".bim":
        return _validate_bim_file(path)
    if suffix == ".tmdl":
        return _validate_tmdl_file(path)
    if suffix == ".pbip":
        return _validate_pbip_project(path)
    return False, f"unsupported artifact suffix '{suffix}'"


def _validation_failure(path: Path, reason: str, restored: str) -> Dict[str, Any]:
    """Builds the standard rolled-back failure payload."""
    return {
        "success": False,
        "error": (
            f"Power BI Model Integrity Failure [{_PBI_FAILURE_CODE}]: "
            f"'{path.name}' failed structural validation and was rolled back.\n"
            f"Reason: {reason}\n{restored}\n"
            "Fix the model definition and retry. Do NOT re-issue the identical call."
        ),
        "code": _PBI_FAILURE_CODE,
    }


def _success_result(path: Path, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Builds the standard success payload (workspace file + context files)."""
    resolved = path.resolve()
    result: Dict[str, Any] = {
        "success": True,
        "workspace_file": str(resolved),
        "context_files": [str(resolved)],
        "file_name": path.name,
        "output": f"Power BI artifact written and validated: {path.name}",
    }
    if extra:
        result.update(extra)
    return result


# ────────────────────────── TMSL read helpers ──────────────────────────


def _load_tmsl(path: Path) -> Dict[str, Any]:
    """Loads a TMSL document from a ``.bim`` file or a ``.pbip`` semantic model."""
    if path.suffix.lower() == ".bim":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix.lower() == ".pbip":
        semantic_dir = path.parent / f"{path.stem}.SemanticModel"
        model_file = semantic_dir / _DEFAULT_BIM_NAME
        if not model_file.is_file():
            raise ValueError(
                f"'{path.name}' has no '{_DEFAULT_BIM_NAME}' semantic model to edit "
                f"(found a TMDL model instead — edit '{_DEFAULT_TMDL_NAME}' directly)."
            )
        return json.loads(model_file.read_text(encoding="utf-8"))
    raise ValueError(
        f"'{path.name}' is a TMDL model — use append-style edits through "
        "tool_powerbi_edit_model with tmdl_append, or convert it to .bim first."
    )


def _save_tmsl(path: Path, document: Dict[str, Any], transaction: _WriteTransaction) -> Path:
    """Serializes a TMSL document into the right file for the artifact kind."""
    if path.suffix.lower() == ".bim":
        transaction.write_text(path, json.dumps(document, indent=2, ensure_ascii=False))
        return path
    if path.suffix.lower() == ".pbip":
        model_file = path.parent / f"{path.stem}.SemanticModel" / _DEFAULT_BIM_NAME
        transaction.write_text(model_file, json.dumps(document, indent=2, ensure_ascii=False))
        return model_file
    raise ValueError(f"Cannot serialize TMSL into '{path.suffix}'.")


def _model_tables(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Returns the model's table list (creating it when absent)."""
    model = document.setdefault("model", {})
    tables = model.setdefault("tables", [])
    if not isinstance(tables, list):
        raise ValueError("'model.tables' is not a list — the model is malformed.")
    return tables


def _model_relationships(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Returns the model's relationship list (creating it when absent)."""
    model = document.setdefault("model", {})
    relationships = model.setdefault("relationships", [])
    if not isinstance(relationships, list):
        raise ValueError("'model.relationships' is not a list.")
    return relationships


def _find_table(tables: List[Dict[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    """Case-insensitive table lookup."""
    for table in tables:
        if str(table.get("name", "")).lower() == name.lower():
            return table
    return None


# ────────────────────────── tools ──────────────────────────


def tool_powerbi_build_model(
    file: str = _DEFAULT_BIM_NAME,
    model_name: str = "Model",
    tables: Optional[Any] = None,
    relationships: Optional[Any] = None,
    measures: Optional[Any] = None,
    culture: str = "en-US",
    compatibility_level: int = _DEFAULT_COMPATIBILITY_LEVEL,
    validate_only: bool = False,
    discussion_instance: Optional[Any] = None,
    lollms_client_instance: Optional[Any] = None,
) -> Dict[str, Any]:
    """Builds a Power BI semantic model (``.bim`` / ``.tmdl`` / ``.pbip``) from a spec.

    DOCTRINE: computed values are DAX MEASURES — never hardcoded result columns.

    Args:
        file: Target artifact. ``model.bim`` (default), ``model.tmdl``, or
            ``<name>.pbip`` (a Power BI Project folder trio).
        model_name: Semantic model display name.
        tables: List of table specs:
            ``{"name": "Sales", "columns": [{"name": "Amount",
            "data_type": "double", "summarize_by": "sum"}],
            "source": {"type": "m", "expression": "..."} }``.
            Omit ``source`` to load ``<table>.csv`` from the workspace.
        relationships: List of ``{"from_table","from_column","to_table",
            "to_column","cardinality","cross_filter"}`` dicts.
        measures: List of ``{"name","expression","table","format_string"}``
            dicts (DAX). ``table`` defaults to the last table when omitted.
        culture: Model culture (default ``en-US``).
        compatibility_level: TMSL compatibility level (default 1550).
        validate_only: Build in memory, validate, report — write nothing.
        discussion_instance: Active discussion session instance.
        lollms_client_instance: Active client instance.
    """
    try:
        suffix_failure = _require_suffix(file, "tool_powerbi_build_model")
        if suffix_failure is not None:
            return suffix_failure

        file_name = _sanitize_file_name(file, _DEFAULT_BIM_NAME)
        suffix = Path(file_name).suffix.lower()
        try:
            normalized_tables = _normalize_tables(tables)
            default_table = normalized_tables[-1]["name"]
            grouped_measures = _normalize_measures(measures, default_table)
            _attach_grouped_measures(normalized_tables, grouped_measures)
            normalized_relationships = _normalize_relationships(relationships)
            _validate_relationship_targets(normalized_tables, normalized_relationships)
        except ValueError as spec_error:
            return {"success": False, "error": f"Invalid model specification: {spec_error}"}

        document = _build_tmsl_document(
            model_name=str(model_name or "Model").strip() or "Model",
            tables=normalized_tables,
            relationships=normalized_relationships,
            culture=str(culture or "en-US").strip() or "en-US",
            compatibility_level=compatibility_level,
        )
        ok, reason = _validate_tmsl_document(document)
        if not ok:
            return {"success": False, "error": f"Built TMSL is invalid: {reason}"}

        model_summary = {
            "model_name": document["name"],
            "table_count": len(normalized_tables),
            "measure_count": sum(len(t.get("measures", [])) for t in normalized_tables),
            "relationship_count": len(normalized_relationships),
        }
        if validate_only:
            return {
                "success": True,
                "validated": True,
                "file_name": file_name,
                "summary": model_summary,
                "note": "validate_only=true — no file was written.",
            }

        working_dir = _resolve_working_dir(discussion_instance)
        transaction = _WriteTransaction(working_dir)
        try:
            if suffix == ".bim":
                save_path = working_dir / file_name
                transaction.write_text(
                    save_path, json.dumps(document, indent=2, ensure_ascii=False)
                )
            elif suffix == ".tmdl":
                save_path = working_dir / file_name
                transaction.write_text(save_path, _render_tmdl(document))
            else:  # .pbip project trio
                save_path = working_dir / file_name
                stem = save_path.stem
                semantic_dir = working_dir / f"{stem}.SemanticModel"
                report_dir = working_dir / f"{stem}.Report"
                transaction.track_dir(report_dir)
                transaction.track_dir(semantic_dir)
                transaction.write_text(
                    save_path,
                    json.dumps(
                        {
                            "version": "1.0",
                            "artifacts": [{"report": {"path": f"{stem}.Report"}}],
                            "settings": {"enableAutoRecovery": True},
                        },
                        indent=2,
                    ),
                )
                transaction.write_text(
                    semantic_dir / ".platform",
                    json.dumps(
                        {
                            "version": "1.0",
                            "config": {"logicalId": str(uuid.uuid4())},
                            "metadata": {
                                "type": "SemanticModel",
                                "displayName": document["name"],
                            },
                        },
                        indent=2,
                    ),
                )
                transaction.write_text(
                    semantic_dir / _DEFAULT_BIM_NAME,
                    json.dumps(document, indent=2, ensure_ascii=False),
                )
                transaction.write_text(
                    report_dir / ".platform",
                    json.dumps(
                        {
                            "version": "1.0",
                            "config": {"logicalId": str(uuid.uuid4())},
                            "metadata": {"type": "Report", "displayName": stem},
                        },
                        indent=2,
                    ),
                )
                transaction.write_text(
                    report_dir / "report.json",
                    json.dumps(
                        {
                            "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/report/1.0.0/schema.json",
                            "theme": "CY24SU02",
                            "layout": [],
                            "resourcePackages": [],
                            "settings": {},
                        },
                        indent=2,
                    ),
                )
        except (OSError, ValueError) as write_error:
            transaction.rollback()
            return {"success": False, "error": f"Could not write the model: {write_error}"}

        ok, reason = _validate_output(save_path)
        if not ok:
            transaction.rollback()
            return _validation_failure(
                save_path,
                reason,
                "All files created by this call were removed (or restored to their "
                "previous bytes).",
            )
        return _success_result(save_path, {"summary": model_summary})
    except Exception as unexpected_err:  # noqa: BLE001 - tool boundary
        return {"success": False, "error": f"Unexpected failure building the model: {unexpected_err}"}


def tool_powerbi_edit_model(
    file: str,
    add_tables: Optional[Any] = None,
    add_measures: Optional[Any] = None,
    add_relationships: Optional[Any] = None,
    remove_measures: Optional[Any] = None,
    set_culture: Optional[str] = None,
    tmdl_append: str = "",
    discussion_instance: Optional[Any] = None,
    lollms_client_instance: Optional[Any] = None,
) -> Dict[str, Any]:
    """Edits an existing Power BI model in place (transactional, validated).

    Args:
        file: Existing ``.bim`` / ``.pbip`` / ``.tmdl`` artifact in the workspace.
        add_tables: Table specs to append (same shape as tool_powerbi_build_model).
        add_measures: DAX measure specs (``{"name","expression","table",
            "format_string"}``) to append to their owning tables.
        add_relationships: Relationship specs to append.
        remove_measures: List of measure names to delete (searched across tables).
        set_culture: New model culture string.
        tmdl_append: Raw TMDL text appended verbatim — only for ``.tmdl`` models.
        discussion_instance: Active discussion session instance.
        lollms_client_instance: Active client instance.
    """
    try:
        suffix_failure = _require_suffix(file, "tool_powerbi_edit_model")
        if suffix_failure is not None:
            return suffix_failure

        working_dir = _resolve_working_dir(discussion_instance)
        target = _resolve_existing_file(file, working_dir)
        if not target.exists():
            return {"success": False, "error": f"File not found: {target}"}
        suffix = target.suffix.lower()

        if suffix == ".tmdl":
            return _edit_tmdl(
                target, working_dir, add_measures, remove_measures, tmdl_append, set_culture
            )

        transaction = _WriteTransaction(working_dir)
        try:
            document = _load_tmsl(target)
            tables = _model_tables(document)
            relationships = _model_relationships(document)

            if set_culture:
                document.setdefault("model", {})["culture"] = str(set_culture).strip()

            if add_tables:
                for table in _normalize_tables(add_tables):
                    if _find_table(tables, table["name"]) is not None:
                        raise ValueError(f"Table '{table['name']}' already exists.")
                    tables.append(table)

            if add_measures:
                default_table = tables[-1]["name"] if tables else ""
                grouped = _normalize_measures(add_measures, default_table)
                _attach_grouped_measures(tables, grouped)

            if add_relationships:
                new_relationships = _normalize_relationships(add_relationships)
                existing = {str(r.get("name", "")).lower() for r in relationships}
                for relationship in new_relationships:
                    if relationship["name"].lower() in existing:
                        raise ValueError(
                            f"Relationship '{relationship['name']}' already exists."
                        )
                relationships.extend(new_relationships)

            if remove_measures:
                names = {str(n).strip().lower() for n in _as_list(remove_measures)}
                removed = 0
                for table in tables:
                    kept = []
                    for measure in table.get("measures", []) or []:
                        if str(measure.get("name", "")).lower() in names:
                            removed += 1
                            continue
                        kept.append(measure)
                    if kept:
                        table["measures"] = kept
                    else:
                        table.pop("measures", None)
                if removed == 0:
                    return {
                        "success": False,
                        "error": f"No measure matched {sorted(names)} — nothing was removed.",
                    }

            _validate_relationship_targets(tables, relationships)
            ok, reason = _validate_tmsl_document(document)
            if not ok:
                return {"success": False, "error": f"Edited TMSL is invalid: {reason}"}

            saved_model = _save_tmsl(target, document, transaction)
            ok, reason = _validate_output(target)
            if not ok:
                transaction.rollback()
                return _validation_failure(
                    target, reason, "The model was restored to its pre-edit bytes."
                )
        except (OSError, ValueError) as edit_error:
            transaction.rollback()
            return {"success": False, "error": f"Edit failed: {edit_error}"}

        return _success_result(
            target,
            {
                "model_file": str(saved_model.resolve()),
                "table_count": len(tables),
                "measure_count": sum(len(t.get("measures", [])) for t in tables),
            },
        )
    except Exception as unexpected_err:  # noqa: BLE001 - tool boundary
        return {"success": False, "error": f"Unexpected failure editing the model: {unexpected_err}"}


def _edit_tmdl(
    target: Path,
    working_dir: Path,
    add_measures: Optional[Any],
    remove_measures: Optional[Any],
    tmdl_append: str,
    set_culture: Optional[str],
) -> Dict[str, Any]:
    """Applies append/remove edits to a textual TMDL model (transactional)."""
    transaction = _WriteTransaction(working_dir)
    try:
        original = target.read_text(encoding="utf-8")
        text = original

        if set_culture:
            culture = str(set_culture).strip()
            if re.search(r"^\s*culture:", text, re.MULTILINE):
                text = re.sub(
                    r"^(\s*)culture:.*$",
                    lambda match: f"{match.group(1)}culture: {culture}",
                    text,
                    count=1,
                    flags=re.MULTILINE,
                )
            else:
                text = text.replace(
                    "\n", f"\n\tculture: {culture}\n", 1
                ) if "\n" in text else f"{text}\n\tculture: {culture}\n"

        if add_measures:
            default_table = ""
            table_match = re.findall(
                r"^\s*table\s+('[^'\n]+'|[^\s\n]+)", text, re.MULTILINE
            )
            if table_match:
                default_table = _clean_tmdl_identifier(table_match[-1])
            grouped = _normalize_measures(add_measures, default_table)
            for table_name, measures in grouped.items():
                block = _render_tmdl(
                    _build_tmsl_document(
                        "Model",
                        [{"name": table_name, "columns": [], "partitions": [],
                          "measures": measures}],
                        [],
                        "en-US",
                        _DEFAULT_COMPATIBILITY_LEVEL,
                    )
                )
                measure_lines = [
                    line for line in block.splitlines()
                    if line.strip().startswith("measure ")
                    or line.strip().startswith("formatString:")
                    or line.strip().startswith("description:")
                ]
                if not measure_lines:
                    raise ValueError(f"Could not render measures for table '{table_name}'.")
                # The rendered block is matched against the TMDL spelling of the
                # table, which is quoted ONLY when the name is not a bare word
                # (e.g. `table 'My Dim'`). Match either spelling.
                pattern = re.compile(
                    r"(^\s*table\s+(?:"
                    + re.escape(_tmdl_quote(table_name))
                    + "|"
                    + re.escape(table_name)
                    + r")\s*$)",
                    re.MULTILINE,
                )
                if many := pattern.search(text):
                    insertion = "\n" + "\n".join(f"\t\t{l.strip()}" for l in measure_lines)
                    text = text[: many.end()] + insertion + text[many.end():]
                else:
                    available = ", ".join(
                        _clean_tmdl_identifier(t) for t in table_match
                    ) or "none"
                    raise ValueError(
                        f"Table '{table_name}' not found in '{target.name}'. "
                        f"Available tables: {available}."
                    )

        if remove_measures:
            names = {str(n).strip() for n in _as_list(remove_measures)}
            removed = 0
            for name in names:
                pattern = re.compile(
                    r"^\s*measure\s+" + re.escape(name) + r"\b.*(?:\n\t{3,}.*)*",
                    re.MULTILINE,
                )
                text, count = pattern.subn("", text)
                removed += count
            if removed == 0:
                return {
                    "success": False,
                    "error": f"No measure matched {sorted(names)} — nothing was removed.",
                }

        if tmdl_append and tmdl_append.strip():
            text = text.rstrip("\n") + "\n\n" + tmdl_append.strip() + "\n"

        if text == original:
            return {"success": False, "error": "No edit was requested — nothing changed."}

        ok, reason = _validate_tmdl_text(text)
        if not ok:
            return {"success": False, "error": f"Edited TMDL is invalid: {reason}"}

        transaction.write_text(target, text)
        ok, reason = _validate_tmdl_file(target)
        if not ok:
            transaction.rollback()
            return _validation_failure(
                target, reason, "The model was restored to its pre-edit bytes."
            )
    except (OSError, ValueError) as edit_error:
        transaction.rollback()
        return {"success": False, "error": f"Edit failed: {edit_error}"}

    return _success_result(target, {"model_file": str(target.resolve())})


def tool_powerbi_read_model(
    file: str,
    mode: str = "summary",
    discussion_instance: Optional[Any] = None,
    lollms_client_instance: Optional[Any] = None,
) -> Dict[str, Any]:
    """Reads a Power BI model and returns a structured inventory.

    Args:
        file: Existing ``.bim`` / ``.pbip`` / ``.tmdl`` artifact in the workspace.
        mode: ``summary`` (counts + names), ``measures`` (DAX definitions),
            ``tables`` (columns per table), or ``full`` (everything).
        discussion_instance: Active discussion session instance.
        lollms_client_instance: Active client instance.
    """
    try:
        suffix_failure = _require_suffix(file, "tool_powerbi_read_model")
        if suffix_failure is not None:
            return suffix_failure

        working_dir = _resolve_working_dir(discussion_instance)
        target = _resolve_existing_file(file, working_dir)
        if not target.exists():
            return {"success": False, "error": f"File not found: {target}"}

        ok, reason = _validate_output(target)
        if not ok:
            return {
                "success": False,
                "error": (
                    f"Power BI Model Integrity Failure [{_PBI_FAILURE_CODE}]: "
                    f"'{target.name}' cannot be read safely.\nReason: {reason}"
                ),
            }

        normalized_mode = (mode or "summary").strip().lower()
        if normalized_mode not in ("summary", "measures", "tables", "full"):
            return {
                "success": False,
                "error": f"Invalid mode '{mode}'. Use summary, measures, tables, or full.",
            }

        if target.suffix.lower() == ".tmdl":
            return _read_tmdl(target, normalized_mode)

        document = _load_tmsl(target)
        model = document.get("model", {})
        tables = model.get("tables", []) or []
        relationships = model.get("relationships", []) or []

        table_summaries = [
            {
                "name": table.get("name"),
                "column_count": len(table.get("columns", []) or []),
                "measure_count": len(table.get("measures", []) or []),
            }
            for table in tables
        ]
        payload: Dict[str, Any] = {
            "success": True,
            "file_name": target.name,
            "workspace_file": str(target.resolve()),
            "model_name": document.get("name"),
            "compatibility_level": document.get("compatibilityLevel"),
            "culture": model.get("culture"),
            "table_count": len(tables),
            "relationship_count": len(relationships),
            "measure_count": sum(item["measure_count"] for item in table_summaries),
            "tables": table_summaries,
            "relationships": relationships,
        }
        if normalized_mode in ("measures", "full"):
            payload["measures"] = [
                {
                    "table": table.get("name"),
                    "name": measure.get("name"),
                    "expression": measure.get("expression"),
                    "format_string": measure.get("formatString"),
                }
                for table in tables
                for measure in (table.get("measures", []) or [])
            ]
        if normalized_mode in ("tables", "full"):
            payload["columns"] = {
                table.get("name"): table.get("columns", []) for table in tables
            }
        if normalized_mode == "full":
            payload["model_json"] = document
        payload["output"] = (
            f"{payload['table_count']} table(s), {payload['measure_count']} measure(s), "
            f"{payload['relationship_count']} relationship(s)."
        )
        return payload
    except Exception as unexpected_err:  # noqa: BLE001 - tool boundary
        return {"success": False, "error": f"Unexpected failure reading the model: {unexpected_err}"}


def _clean_tmdl_identifier(raw: str) -> str:
    """Strips surrounding whitespace and single quotes from a TMDL identifier."""
    return str(raw or "").strip().strip("'").strip()


def _read_tmdl(target: Path, mode: str) -> Dict[str, Any]:
    """Builds an inventory for a textual TMDL model (regex-scanned)."""
    text = target.read_text(encoding="utf-8")
    table_names = [
        _clean_tmdl_identifier(name)
        for name in re.findall(r"^\s*table\s+('[^'\n]+'|[^\s\n]+)", text, re.MULTILINE)
    ]
    measure_matches = re.findall(
        r"^\s*measure\s+('[^'\n]+'|[^=\n]+?)\s*=\s*(.+)$", text, re.MULTILINE
    )
    measures = [
        {"name": _clean_tmdl_identifier(name), "expression": expr.strip()}
        for name, expr in measure_matches
    ]
    column_count = len(re.findall(r"^\s*column\s+\S", text, re.MULTILINE))
    relationship_count = len(re.findall(r"^\s*relationship\s+\S", text, re.MULTILINE))

    payload: Dict[str, Any] = {
        "success": True,
        "file_name": target.name,
        "workspace_file": str(target.resolve()),
        "format": "tmdl",
        "table_count": len(table_names),
        "tables": [{"name": name} for name in table_names],
        "column_count": column_count,
        "relationship_count": relationship_count,
        "measure_count": len(measures),
        "output": (
            f"TMDL model: {len(table_names)} table(s), {column_count} column(s), "
            f"{len(measures)} measure(s), {relationship_count} relationship(s)."
        ),
    }
    if mode in ("measures", "full"):
        payload["measures"] = measures
    if mode == "full":
        payload["tmdl_source"] = text
    return payload


def get_tools() -> List[Dict[str, Any]]:
    """Returns the tool specifications for the Power BI Tools toolset."""
    return [
        {
            "name": "tool_powerbi_build_model",
            "description": (
                "Builds a Power BI semantic model from a declarative spec into a text "
                "artifact: .bim (TMSL JSON), .tmdl (textual model), or .pbip (Power BI "
                "Project folder trio). DOCTRINE: computed values are DAX MEASURES "
                "(SUM, DIVIDE, CALCULATE, ...) — NEVER hardcoded result columns; "
                "literals are only for source data. Tables carry columns (name, "
                "data_type, summarize_by, format_string) and an optional Power Query M "
                "source (default: load '<table>.csv'). Relationships and DAX measures "
                "are validated structurally and cross-checked against declared tables "
                "and columns. Every write is transactional: files are snapshotted, "
                "validated, and rolled back on failure. Set validate_only=true to check "
                "the spec in memory without writing."
            ),
            "parameters": [
                {"name": "file", "type": "str", "optional": True,
                 "description": "Target artifact: model.bim (default), model.tmdl, or <name>.pbip."},
                {"name": "model_name", "type": "str", "optional": True,
                 "description": "Semantic model display name (default 'Model')."},
                {"name": "tables", "type": "array", "optional": False,
                 "description": "Table specs: [{'name','columns':[{'name','data_type','summarize_by','format_string'}],'source':{'type':'m','expression':'...'}}]."},
                {"name": "relationships", "type": "array", "optional": True,
                 "description": "Relationships: [{'from_table','from_column','to_table','to_column','cardinality','cross_filter'}]."},
                {"name": "measures", "type": "array", "optional": True,
                 "description": "DAX measures: [{'name','expression','table','format_string'}]. DAX only — never literal results."},
                {"name": "culture", "type": "str", "optional": True,
                 "description": "Model culture (default 'en-US')."},
                {"name": "compatibility_level", "type": "int", "optional": True,
                 "description": "TMSL compatibility level (default 1550)."},
                {"name": "validate_only", "type": "bool", "optional": True,
                 "description": "Validate the spec in memory and report; write nothing."},
            ],
            "output": [
                {"name": "success", "type": "bool", "description": "Whether the build succeeded."},
                {"name": "workspace_file", "type": "str", "description": "Absolute path of the produced artifact."},
                {"name": "context_files", "type": "list", "description": "Context files (the artifact)."},
                {"name": "file_name", "type": "str", "description": "Name of the produced artifact."},
                {"name": "summary", "type": "object", "description": "Table/measure/relationship counts."},
                {"name": "error", "type": "str", "description": "Error message if failed."},
            ],
            "callable": tool_powerbi_build_model,
            "_source": "powerbi_tools",
            "_source_file": str(Path(__file__).resolve()),
        },
        {
            "name": "tool_powerbi_edit_model",
            "description": (
                "Edits an existing Power BI model in place (.bim / .pbip semantic model, "
                "or .tmdl). Appends tables, DAX measures and relationships, removes "
                "measures, changes the culture, or appends raw TMDL. Every edit is "
                "transactional: the pre-edit bytes are restored when structural "
                "validation fails. DOCTRINE: computed values stay DAX measures — never "
                "add hardcoded result columns."
            ),
            "parameters": [
                {"name": "file", "type": "str", "optional": False,
                 "description": "Existing .bim / .pbip / .tmdl artifact in the workspace."},
                {"name": "add_tables", "type": "array", "optional": True,
                 "description": "Table specs to append (same shape as tool_powerbi_build_model)."},
                {"name": "add_measures", "type": "array", "optional": True,
                 "description": "DAX measure specs to append: [{'name','expression','table','format_string'}]."},
                {"name": "add_relationships", "type": "array", "optional": True,
                 "description": "Relationship specs to append."},
                {"name": "remove_measures", "type": "array", "optional": True,
                 "description": "Measure names to delete (searched across all tables)."},
                {"name": "set_culture", "type": "str", "optional": True,
                 "description": "New model culture string."},
                {"name": "tmdl_append", "type": "str", "optional": True,
                 "description": "Raw TMDL text appended verbatim (.tmdl models only)."},
            ],
            "output": [
                {"name": "success", "type": "bool", "description": "Whether the edit succeeded."},
                {"name": "workspace_file", "type": "str", "description": "Absolute path of the edited artifact."},
                {"name": "model_file", "type": "str", "description": "Path of the model file actually written."},
                {"name": "table_count", "type": "int", "description": "Table count after the edit."},
                {"name": "measure_count", "type": "int", "description": "Measure count after the edit."},
                {"name": "error", "type": "str", "description": "Error message if failed."},
            ],
            "callable": tool_powerbi_edit_model,
            "_source": "powerbi_tools",
            "_source_file": str(Path(__file__).resolve()),
        },
        {
            "name": "tool_powerbi_read_model",
            "description": (
                "Reads a Power BI model (.bim / .pbip / .tmdl) after structural "
                "validation and returns an inventory: model name, culture, "
                "compatibility level, tables with column/measure counts, relationships, "
                "and — depending on mode — the DAX measures, the columns per table, or "
                "the full model JSON/TMDL source. Use it to inspect a model before "
                "editing it."
            ),
            "parameters": [
                {"name": "file", "type": "str", "optional": False,
                 "description": "Existing .bim / .pbip / .tmdl artifact in the workspace."},
                {"name": "mode", "type": "str", "optional": True,
                 "description": "summary (default) | measures | tables | full."},
            ],
            "output": [
                {"name": "success", "type": "bool", "description": "Whether the read succeeded."},
                {"name": "model_name", "type": "str", "description": "Semantic model name."},
                {"name": "table_count", "type": "int", "description": "Number of tables."},
                {"name": "measure_count", "type": "int", "description": "Number of DAX measures."},
                {"name": "relationship_count", "type": "int", "description": "Number of relationships."},
                {"name": "tables", "type": "list", "description": "Per-table summary entries."},
                {"name": "measures", "type": "list", "description": "DAX measure definitions (measures/full modes)."},
                {"name": "columns", "type": "object", "description": "Columns per table (tables/full modes)."},
                {"name": "error", "type": "str", "description": "Error message if failed."},
            ],
            "callable": tool_powerbi_read_model,
            "_source": "powerbi_tools",
            "_source_file": str(Path(__file__).resolve()),
        },
    ]
