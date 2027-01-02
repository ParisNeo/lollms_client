
"""Fully-XML tool-call wire format for the lollms custom (non-native) tool tier.

Why XML instead of JSON-inside-XML
----------------------------------
When a model cannot drive a provider's *native* tool-calling protocol, lollms
falls back to a prompt-rendered grammar that the runtime parses locally. That
grammar used to be a JSON object wedged inside an XML wrapper::

    <tool>{"name": "tool_run", "parameters": {"code": "print(2+2)"}}</tool>

The JSON body made payloads hostile to models. Every multi-line payload (code,
SQL, SPARQL, YAML, markdown, HTML, regex, Windows paths) had to be escaped:
newlines became literal ``\\n``, quotes became ``\\"``, backslashes doubled.
Small and quantized models routinely produced invalid JSON as a result — the
single largest source of phantom / malformed tool calls.

The wire format is now **pure XML** where *tags are law*::

    <tool name="tool_run">
    <code>print(2+2)</code>
    </tool>

Consequences that motivate the change:

* **No escaping.** A parameter body is verbatim text. Newlines, quotes,
  backslashes, ``<``, ``&`` and ``%`` all pass through untouched.
* **Schema-shaped.** Parameter names are the child tag names, so the model
  copies the signature it was shown instead of inventing a JSON tree.
* **Terminated by tags, not braces.** A missing ``}`` no longer corrupts the
  whole call; each parameter closes itself.
* **Stream-friendly.** The parser only needs the first ``</tool>``.

Known limitation (unchanged in spirit from the previous format)
--------------------------------------------------------------
A parameter whose value literally contains ``</tool>`` would terminate the call
early. Tools that must transport such text should accept a file path instead.

Parameter name encoding
-----------------------
A parameter name that is a legal XML element name is emitted naturally as
``<name>value</name>``. Names that are not (spaces, leading digits, or the
reserved word ``param``) fall back to ``<param name="the name">value</param>``
so every schema stays representable.

Everything here is a pure function over plain Python types: no I/O, no logging,
and no imports from the rest of the client — so bindings, the discussion mixin,
``LollmsPersonality`` and ``LollmsClient`` can all import it without cycles.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

# ── XML building blocks ──────────────────────────────────────────────────────
_XML_NAME_RE = re.compile(r"^[A-Za-z_][\w.\-]*$")

# `param` is the generic carrier tag; a parameter literally named "param" would
# otherwise be indistinguishable from it.
_RESERVED_CHILD_NAMES = frozenset({"param"})

_TOOL_OPEN_RE = re.compile(r"<tool\b([^>]*?)(/?)>", re.IGNORECASE | re.DOTALL)
_TOOL_CLOSE_RE = re.compile(r"</tool\s*>", re.IGNORECASE)
# The name attribute is *usually* a bare identifier, but a small model may
# inline a Python call expression carrying its own quotes:
#   <tool name="tool_show_workspace_tree(folder='')">
# A naive ``[\"']([^\"']*)[\"']`` stops at that inner apostrophe and truncates
# the name to ``tool_show_workspace_tree(folder=``. Match a quoted attribute
# whose body may hold the OTHER quote kind instead.
_TOOL_NAME_ATTR_RE = re.compile(
    r"\bname\s*=\s*"
    r"(?:"
    r'"(?P<dq>(?:[^"\\]|\\.)*)"'
    r"|'(?P<sq>(?:[^'\\]|\\.)*)'"
    r")",
    re.IGNORECASE,
)


def _extract_name_attr(opener_attrs: str) -> str:
    """Extract the ``name`` attribute value from a ``<tool …>`` attribute blob."""
    m = _TOOL_NAME_ATTR_RE.search(opener_attrs or "")
    if not m:
        return ""
    return (m.group("dq") if m.group("dq") is not None else m.group("sq") or "").strip()

# Top-level child opener inside a <tool> body.
_CHILD_OPEN_RE = re.compile(r"<([A-Za-z_][\w.\-]*)\b([^>]*?)(/?)>", re.DOTALL)
_PARAM_NAME_ATTR_RE = re.compile(r"\bname\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)

# Declared python type → coercion family.
_INT_TYPES = frozenset({"int", "integer"})
_FLOAT_TYPES = frozenset({"float", "double", "number"})
_BOOL_TYPES = frozenset({"bool", "boolean"})
_LIST_TYPES = frozenset({"list", "array", "tuple"})
_DICT_TYPES = frozenset({"dict", "object", "mapping"})
_JSON_TYPES = frozenset({"json"})
_PASSTHROUGH_TYPES = frozenset({"", "any", "str", "string", "text", "path", "file"})

_TRUE_TOKENS = frozenset({"true", "1", "yes", "on", "y"})
_FALSE_TOKENS = frozenset({"false", "0", "no", "off", "n"})


# ── Parameter type derivation ────────────────────────────────────────────────

def derive_param_types(tool_spec: Any) -> Dict[str, str]:
    """Extract ``{param_name: declared_type}`` from a tool registry entry.

    Accepts BOTH documented ``parameters`` shapes:

    1. legacy list-of-dicts — ``[{"name": "x", "type": "int"}, ...]``
    2. JSON Schema object  — ``{"type": "object", "properties": {...}}``

    Never raises; malformed entries are skipped.
    """
    if not isinstance(tool_spec, Mapping):
        return {}
    params = tool_spec.get("parameters")
    types: Dict[str, str] = {}

    if isinstance(params, Mapping):
        properties = params.get("properties")
        if isinstance(properties, Mapping):
            for p_name, p_spec in properties.items():
                if not isinstance(p_name, str) or not p_name:
                    continue
                declared = "any"
                if isinstance(p_spec, Mapping):
                    declared = str(p_spec.get("type") or "any")
                types[p_name] = declared
        return types

    if isinstance(params, (list, tuple)):
        for p in params:
            if not isinstance(p, Mapping):
                continue
            p_name = p.get("name")
            if not isinstance(p_name, str) or not p_name:
                continue
            types[p_name] = str(p.get("type") or "any")

    return types


def build_param_types_map(
    active_tools: Optional[Mapping[str, Any]],
) -> Dict[str, Dict[str, str]]:
    """Build ``{tool_name: {param: declared_type}}`` for an entire registry."""
    if not active_tools:
        return {}
    return {
        str(name): derive_param_types(spec)
        for name, spec in active_tools.items()
        if isinstance(name, str) and name
    }


def coerce_tool_parameters(
    params: Mapping[str, Any],
    tool_spec: Any,
) -> Dict[str, Any]:
    """Coerce a parsed parameter mapping against a tool's declared schema.

    XML delivers every parameter as text. Callers that parsed the canonical XML
    body can run the result through this helper to restore declared types
    (``int``, ``bool``, ``list`` …) using the live registry entry.

    Values already of a non-string type (for example a legacy JSON-in-XML call
    that carried real scalars) pass through untouched, so the helper is safe to
    apply unconditionally and never corrupts a typed payload.
    """
    if not isinstance(params, Mapping) or not params:
        return dict(params or {})
    param_types = derive_param_types(tool_spec)
    if not param_types:
        return dict(params)
    return {
        key: coerce_param_value(value, param_types.get(key))
        if isinstance(value, str)
        else value
        for key, value in params.items()
    }


# ── Value coercion ───────────────────────────────────────────────────────────

def coerce_param_value(raw: str, declared_type: Optional[str]) -> Any:
    """Convert one verbatim XML parameter body to its declared Python type.

    XML carries text only, so a tool declaring ``count: int`` would otherwise
    receive ``"5"``. Coercion is deliberately *conservative*: when the declared
    type is a string (or unknown) the text is returned untouched, and when a
    conversion fails the raw text is returned rather than raising — the tool's
    own validation then produces an error message the model can act on.
    """
    if not isinstance(raw, str):
        return raw
    declared = (declared_type or "").strip().lower()

    if declared in _PASSTHROUGH_TYPES:
        return raw

    stripped = raw.strip()
    try:
        if declared in _INT_TYPES:
            return int(stripped)
        if declared in _FLOAT_TYPES:
            return float(stripped)
        if declared in _BOOL_TYPES:
            token = stripped.lower()
            if token in _TRUE_TOKENS:
                return True
            if token in _FALSE_TOKENS:
                return False
            return raw
        if declared in _LIST_TYPES:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, list) else raw
        if declared in _DICT_TYPES:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else raw
        if declared in _JSON_TYPES:
            return json.loads(stripped)
    except (ValueError, TypeError):
        return raw

    return raw


# ── Emitting ─────────────────────────────────────────────────────────────────

def _stringify_param_value(value: Any) -> str:
    """Render a Python value as the verbatim XML body for one parameter."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) or isinstance(value, (list, tuple)):
        try:
            return json.dumps(value, ensure_ascii=False, indent=2)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _natural_tag_name(param_name: str) -> Optional[str]:
    """Return the natural child tag name, or ``None`` to use the attr form."""
    if not _XML_NAME_RE.match(param_name):
        return None
    if param_name in _RESERVED_CHILD_NAMES:
        return None
    return param_name


def build_tool_call_xml(tool_name: str, params: Optional[Mapping[str, Any]] = None) -> str:
    """Render one canonical XML tool call.

    Args:
        tool_name: Registered tool name (carried in the ``name`` attribute).
        params: Parameter mapping. Empty/``None`` renders a parameterless call.

    Returns:
        The ``<tool name="…">…</tool>`` block. Multi-line payloads are emitted
        verbatim — no escaping is applied anywhere.
    """
    name = str(tool_name or "").strip()
    lines: List[str] = [f'<tool name="{name}">']
    if params:
        for param_name, value in params.items():
            body = _stringify_param_value(value)
            natural = _natural_tag_name(str(param_name))
            if natural is None:
                lines.append(f'<param name="{param_name}">{body}</param>')
            else:
                lines.append(f"<{natural}>{body}</{natural}>")
    lines.append("</tool>")
    return "\n".join(lines)


def render_tool_call_syntax_example(
    tool_name: str = "tool_name",
    sample_params: Optional[Sequence[Tuple[str, str]]] = None,
) -> str:
    """Render an XML example suitable for a system-prompt instruction block."""
    pairs = list(sample_params or [("param1", "value1")])
    lines = [f'<tool name="{tool_name}">']
    lines.extend(f"<{p}>{v}</{p}>" for p, v in pairs)
    lines.append("</tool>")
    return "\n".join(lines)


# ── Parsing ──────────────────────────────────────────────────────────────────

def split_tool_tag(raw_tag_text: str) -> Tuple[str, str]:
    """Split a complete ``<tool …>…</tool>`` block into ``(opener, inner_body)``.

    The opener keeps its attributes (notably ``name``). For a truncated or
    unrecognizable block the whole text is returned as the opener with an empty
    body so callers can still surface a format error.
    """
    if not isinstance(raw_tag_text, str) or not raw_tag_text.strip():
        return "", ""
    open_match = _TOOL_OPEN_RE.search(raw_tag_text)
    if not open_match:
        return "", raw_tag_text.strip()
    opener = open_match.group(0)
    remainder = raw_tag_text[open_match.end():]
    close_match = _TOOL_CLOSE_RE.search(remainder)
    inner = remainder[:close_match.start()] if close_match else remainder
    return opener, inner


def _scan_children(body: str) -> List[Tuple[str, str, str]]:
    """Return the top-level ``(tag_name, attrs_text, verbatim_body)`` children.

    Only the outermost level is scanned: a parameter whose value contains
    further markup keeps that markup verbatim inside its body, which is exactly
    what a code / SQL / HTML payload needs.

    A child whose closing tag never arrived (stream truncated mid-payload) is
    still reported, with everything up to end-of-body as its value. Without this
    a truncated call would silently lose the final parameter, and the model
    would see an empty argument where it wrote real content.
    """
    children: List[Tuple[str, str, str]] = []
    cursor = 0
    while True:
        open_match = _CHILD_OPEN_RE.search(body, cursor)
        if not open_match:
            break
        tag_name = open_match.group(1)
        attrs_text = open_match.group(2) or ""
        content_start = open_match.end()
        if open_match.group(3) == "/":
            children.append((tag_name, attrs_text, ""))
            cursor = content_start
            continue
        close_match = re.compile(
            r"</" + re.escape(tag_name) + r"\s*>", re.IGNORECASE
        ).search(body, content_start)
        if not close_match:
            # Unterminated child: keep the remainder as its value and stop.
            children.append((tag_name, attrs_text, body[content_start:]))
            break
        children.append((tag_name, attrs_text, body[content_start:close_match.start()]))
        cursor = close_match.end()
    return children


def _parse_parameters(inner_body: str, param_types: Mapping[str, str]) -> Dict[str, Any]:
    """Convert a canonical XML call body into a typed parameter mapping."""
    parameters: Dict[str, Any] = {}
    for tag_name, attrs_text, raw_value in _scan_children(inner_body):
        if tag_name.lower() == "param":
            named = _PARAM_NAME_ATTR_RE.search(attrs_text)
            if not named:
                continue
            param_name = named.group(1)
        else:
            param_name = tag_name
        parameters[param_name] = coerce_param_value(
            raw_value, param_types.get(param_name)
        )
    return parameters


_CALL_EXPR_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$", re.DOTALL
)
_CALL_KW_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|[^,]+)",
    re.DOTALL,
)


def _normalize_call_expression_head(
    name: str,
) -> Tuple[str, Dict[str, Any]]:
    """Recover ``name(kw=val, ...)`` written into the tool ``name`` attribute.

    A small model sometimes inlines a Python call expression into the tag::

        <tool name="tool_show_workspace_tree(folder='')"> ... </tool>

    instead of the canonical ``<tool name="tool_show_workspace_tree">`` form.
    Left verbatim, that expression is looked up as a tool name, matches
    nothing, and the model loops forever re-emitting the same dead call.

    Returns ``(clean_name, recovered_params)``. When *name* is not a call
    expression the name is returned unchanged with an empty mapping.
    """
    m = _CALL_EXPR_RE.match(name or "")
    if not m:
        return name, {}
    clean_name = m.group(1)
    raw_args = (m.group(2) or "").strip()
    if not raw_args:
        return clean_name, {}

    params: Dict[str, Any] = {}
    for kw in _CALL_KW_RE.finditer(raw_args):
        key = kw.group(1)
        val = kw.group(2).strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        params[key] = val
    return clean_name, params


def parse_tool_call(
    opener: str,
    inner_body: str,
    param_types: Optional[Mapping[str, str]] = None,
    repair_json: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Parse one tool call from its XML opener and body.

    Handles the canonical XML shape *and* the legacy JSON-in-XML shape so
    discussions persisted before this migration keep replaying correctly.

    Args:
        opener: Opening tag text (``<tool name="…">``); may be ``""``.
        inner_body: Everything between the opening and closing tags.
        param_types: ``{param_name: declared_type}`` for the called tool.
        repair_json: Optional callable applied to a legacy JSON body before
            decoding (normally ``repair_llm_json``).

    Returns:
        ``{"name": str, "parameters": dict}`` — with an empty ``name`` when the
        call is malformed so the caller can emit a format correction — or
        ``None`` when nothing parseable could be recovered.
    """
    body = (inner_body or "").strip()
    opener_match = _TOOL_OPEN_RE.search(opener or "")
    name = ""
    if opener_match:
        name = _extract_name_attr(opener_match.group(1) or "")

    resolved_types = param_types or {}

    # ── Legacy JSON-in-XML body (backward compatibility) ──
    if body.startswith("{"):
        payload = body
        if repair_json is not None:
            try:
                payload = repair_json(body)
            except Exception:
                payload = body
        try:
            data = json.loads(payload)
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        legacy_name = str(data.get("name") or "").strip()
        nested = data.get("parameters")
        if isinstance(nested, dict):
            parameters = dict(nested)
        else:
            parameters = {k: v for k, v in data.items() if k != "name"}
        return {"name": legacy_name or name, "parameters": parameters}

    # ── Canonical XML body ──
    if not name:
        return {"name": "", "parameters": {}} if not body else None

    # Recover a Python-call-expression head (``tool_x(folder='')``) written
    # into the name attribute — see _normalize_call_expression_head.
    name, head_params = _normalize_call_expression_head(name)
    body_params = _parse_parameters(body, resolved_types) if body else {}
    if head_params:
        # Explicit XML children win over anything recovered from the head.
        merged = dict(head_params)
        merged.update(body_params)
        body_params = merged

    return {"name": name, "parameters": body_params}


def parse_tool_call_text(
    raw_tag_text: str,
    param_types: Optional[Mapping[str, str]] = None,
    repair_json: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Convenience wrapper: :func:`split_tool_tag` then :func:`parse_tool_call`."""
    opener, inner_body = split_tool_tag(raw_tag_text)
    return parse_tool_call(opener, inner_body, param_types, repair_json)


def _salvage_loose_sibling_params(
    tool_name: str,
    tail_text: str,
    declared: Mapping[str, str],
) -> Dict[str, Any]:
    """Recover bare ``<param>…</param>`` tags emitted *outside* the tool call.

    Small models frequently close the ``<tool>…</tool>`` block with an empty
    body and then emit the actual parameter tags as siblings right after it::

        <tool name="tool_write_file"></tool>
        <file_name>src/textsel.rs</file_name>
        <content>//! Text selection model …</content>

    The XML scanner only looks *inside* the tool block, so the call arrives
    with zero parameters and the required-parameter guard fires — the content
    is thrown away and the model is re-prompted to emit the exact same shape.

    This helper scans *tail_text* for `<name>…</name>` blocks whose ``name``
    matches a *declared* parameter of the tool (never an arbitrary tag, so no
    accidental capture of prose). Returns an empty mapping when nothing
    matches — the required-parameter guard still gets the final say.
    """
    if not tail_text or not declared:
        return {}
    found: Dict[str, Any] = {}
    for tag_name, _attrs, raw_value in _scan_children(tail_text):
        # Only the exact declared parameter name matches (case-insensitive).
        canon = next(
            (n for n in declared if n.lower() == tag_name.lower()),
            None,
        )
        if canon is None or canon in found:
            continue
        value = raw_value.strip("\r\n")
        found[canon] = coerce_param_value(value, declared.get(canon))
    return found


def iter_tool_calls(
    text: str,
    param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield every complete tool call found in *text*, in document order.

    Used by ``LollmsClient.generate_with_tools`` and by hosts that parse a full
    response themselves. Malformed blocks are skipped.

    When a tool call has an empty body but its parameter tags appear as bare
    siblings immediately after the ``</tool>`` close tag (a common small-model
    slip), those tags are recovered and bound to the call — see
    :func:`_salvage_loose_sibling_params`.
    """
    if not isinstance(text, str) or "<tool" not in text.lower():
        return
    cursor = 0
    while True:
        open_match = _TOOL_OPEN_RE.search(text, cursor)
        if not open_match:
            return
        close_match = _TOOL_CLOSE_RE.search(text, open_match.end())
        if not close_match:
            return
        raw_tag = text[open_match.start():close_match.end()]
        opener, inner_body = split_tool_tag(raw_tag)
        tool_name = _extract_name_attr(open_match.group(1) or "")
        types = (param_types_by_tool or {}).get(tool_name) or {}
        parsed = parse_tool_call(opener, inner_body, types)
        if parsed:
            # ── Loose sibling parameter recovery ──
            # Only when the in-block parse yielded nothing AND the tool
            # declares parameters: scan the text between this close tag and
            # the next opening tag (or end of text). Bound by declared names,
            # never by arbitrary prose tags.
            if not parsed.get("parameters") and types:
                next_open = _TOOL_OPEN_RE.search(text, close_match.end())
                tail_end = next_open.start() if next_open else len(text)
                tail = text[close_match.end():tail_end]
                recovered = _salvage_loose_sibling_params(
                    tool_name, tail, types
                )
                if recovered:
                    parsed["parameters"] = recovered
            yield parsed
        cursor = close_match.end()


__all__ = [
    "build_param_types_map",
    "build_tool_call_xml",
    "coerce_param_value",
    "coerce_tool_parameters",
    "derive_param_types",
    "iter_tool_calls",
    "parse_tool_call",
    "parse_tool_call_text",
    "render_tool_call_syntax_example",
    "split_tool_tag",
]
