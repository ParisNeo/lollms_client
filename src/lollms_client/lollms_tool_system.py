
"""Central lollms tool-calling system — ONE place for the whole tool tier.

This module is the single owner of everything the tool layer does, so no
binding, chat mixin, personality or CLI has to re-implement (or disagree on)
any of it:

* **Advertising** — :func:`render_tool_advertisement` and
  :func:`render_tool_call_syntax_example` produce the pure-XML grammar and the
  tool catalog shown to a model when it drives the *custom* (non-native) tier.
* **Tool lifecycle** — :class:`ToolRegistry` indexes tool specs and answers
  *search* → *load* → *unload*, exposing the active toolset in the schema shape
  both tiers consume.
* **Parsing** — :func:`parse_tool_call_block` / :func:`normalize_tool_call`
  turn a raw ``<tool>`` block into a canonical ``{"name", "parameters"}`` dict.
  Canonical pure XML (:mod:`lollms_client.lollms_tool_call_format`) is the
  primary grammar; the legacy ``<tool_name name="…"/>`` +
  ``<parameters>{json}</parameters>`` shapes are tolerated and normalised
  (for small models that drift), never emitted.
* **Tier selection** — :func:`resolve_tool_tier` decides ``"native"`` vs
  ``"xml"`` from the binding + model capability (:mod:`._tool_capability`), and
  :func:`build_native_tools_payload` prepares the OpenAI-compatible ``tools``
  array for bindings that speak the provider's native protocol.
* **Wire conversion** — :func:`to_native_tool_calls` / :func:`from_native_tool_calls`
  convert between the canonical dict shape and the OpenAI ``tool_calls`` wire
  shape the native tier exchanges.

The module is import-cycle free: it depends only on the pure codec
(:mod:`lollms_tool_call_format`) and the capability resolver
(:mod:`llm_bindings._tool_capability`), both of which are pure/side-effect-free.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from lollms_client.lollms_tool_call_format import (
    build_param_types_map,
    build_tool_call_xml,
    coerce_param_value,
    coerce_tool_parameters,
    derive_param_types,
    parse_tool_call,
    parse_tool_call_text,
    render_tool_call_syntax_example,
    split_tool_tag,
)

__all__ = [
    "TOOL_TIER_NATIVE",
    "TOOL_TIER_XML",
    "ToolRegistry",
    "build_native_tools_payload",
    "from_native_tool_calls",
    "normalize_tool_call",
    "parse_tool_call_block",
    "parse_tool_calls_in_text",
    "render_tool_advertisement",
    "render_tool_call_syntax_example",
    "resolve_tool_tier",
    "to_native_tool_calls",
]

# ── Tier constants ───────────────────────────────────────────────────────────
TOOL_TIER_NATIVE = "native"   # binding speaks the provider's native protocol
TOOL_TIER_XML = "xml"         # custom pure-XML grammar parsed locally


# ── Tier selection (native vs custom XML) ────────────────────────────────────

def resolve_tool_tier(
    binding: Any = None,
    model_name: Optional[str] = None,
    *,
    force: Optional[str] = None,
) -> str:
    """Return the tool tier to use for ``binding`` + ``model_name``.

    ``force`` short-circuits the probe when a caller explicitly pins a tier
    (``"native"`` / ``"xml"``).  Otherwise the decision delegates to
    :func:`llm_bindings._tool_capability.resolve_native_tool_support`, the
    single source of truth shared by the chat mixin and the personality loop.
    """
    if force:
        forced = str(force).strip().lower()
        if forced in (TOOL_TIER_NATIVE, TOOL_TIER_XML):
            return forced
    try:
        from lollms_client.llm_bindings._tool_capability import (
            resolve_native_tool_support,
        )
        return (
            TOOL_TIER_NATIVE
            if resolve_native_tool_support(binding, model_name)
            else TOOL_TIER_XML
        )
    except Exception:
        # Safe default: the XML tier works for every model.
        return TOOL_TIER_XML


# ── Canonical tool schema + OpenAI native payload ────────────────────────────

def _schema_to_tool_dict(name: str, spec: Any) -> Dict[str, Any]:
    """Normalise a registry entry into an OpenAI ``function`` description dict.

    Accepts the legacy list-of-dicts ``parameters`` shape and the JSON-Schema
    object shape; anything malformed degrades to a zero-argument function.
    """
    description = ""
    raw_params: Any = None
    if isinstance(spec, Mapping):
        description = str(spec.get("description") or "").strip()
        raw_params = spec.get("parameters")
    elif callable(spec):
        description = str(getattr(spec, "__doc__", "") or "").strip()
        raw_params = getattr(spec, "parameters", None)

    properties: Dict[str, Any] = {}
    required: List[str] = []

    if isinstance(raw_params, Mapping) and isinstance(raw_params.get("properties"), Mapping):
        for p_name, p_spec in raw_params["properties"].items():
            p_spec = p_spec if isinstance(p_spec, Mapping) else {}
            properties[str(p_name)] = {
                "type": str(p_spec.get("type") or "string"),
                "description": str(p_spec.get("description") or ""),
            }
        required = [str(p) for p in (raw_params.get("required") or []) if str(p) in properties]
    elif isinstance(raw_params, (list, tuple)):
        for p in raw_params:
            if not isinstance(p, Mapping):
                continue
            p_name = p.get("name")
            if not isinstance(p_name, str) or not p_name:
                continue
            properties[p_name] = {
                "type": str(p.get("type") or "string"),
                "description": str(p.get("description") or ""),
            }
            if not p.get("optional"):
                required.append(p_name)

    return {
        "type": "function",
        "function": {
            "name": str(name),
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def build_native_tools_payload(active_tools: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Build the OpenAI-compatible ``tools=[…]`` array for native tool calling.

    Returns ``[]`` when no tools are active so bindings can forward the result
    verbatim without a conditional.
    """
    if not active_tools:
        return []
    payload: List[Dict[str, Any]] = []
    for name, spec in active_tools.items():
        if not isinstance(name, str) or not name:
            continue
        payload.append(_schema_to_tool_dict(name, spec))
    return payload


def to_native_tool_calls(
    calls: Iterable[Mapping[str, Any]],
    id_prefix: str = "call_",
) -> List[Dict[str, Any]]:
    """Convert canonical ``{"name","parameters"}`` dicts to wire ``tool_calls``."""
    wire: List[Dict[str, Any]] = []
    for idx, call in enumerate(calls or []):
        if not isinstance(call, Mapping):
            continue
        name = str(call.get("name") or "").strip()
        if not name:
            continue
        params = call.get("parameters")
        if not isinstance(params, Mapping):
            params = {}
        try:
            args_str = json.dumps(dict(params), ensure_ascii=False)
        except (TypeError, ValueError):
            args_str = "{}"
        wire.append(
            {
                "id": str(call.get("id") or f"{id_prefix}{idx}"),
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return wire


def from_native_tool_calls(tool_calls: Iterable[Any]) -> List[Dict[str, Any]]:
    """Convert OpenAI-native ``tool_calls`` entries into canonical call dicts."""
    out: List[Dict[str, Any]] = []
    for tc in tool_calls or []:
        try:
            if isinstance(tc, Mapping):
                fn = tc.get("function") or {}
                name = fn.get("name") or ""
                raw_args = fn.get("arguments") or ""
                call_id = tc.get("id")
            else:
                fn = getattr(tc, "function", None)
                name = getattr(fn, "name", "") or ""
                raw_args = getattr(fn, "arguments", "") or ""
                call_id = getattr(tc, "id", None)
            if not name:
                continue
            # ── Recover a call-expression name written into `function.name` ──
            # A small model sometimes emits the whole Python call as the native
            # function name (`tool_show_workspace_tree(folder='')`) with empty
            # `arguments`. Left verbatim, that name matches no tool, nothing
            # runs, and the model loops forever re-emitting the dead call.
            from lollms_client.lollms_tool_call_format import (
                _normalize_call_expression_head,
            )
            name_str, head_params = _normalize_call_expression_head(str(name))
            try:
                params = json.loads(raw_args) if raw_args else {}
            except (json.JSONDecodeError, TypeError):
                params = {"raw": raw_args}
            if not isinstance(params, Mapping):
                params = {"value": params}
            if head_params:
                # Explicit `arguments` JSON wins over recovered head params,
                # but when arguments is empty/{} the head is all we have.
                merged = dict(head_params)
                merged.update(dict(params))
                params = merged
            entry: Dict[str, Any] = {"name": str(name_str), "parameters": dict(params)}
            if call_id:
                entry["id"] = str(call_id)
            out.append(entry)
        except Exception:
            continue
    return out


# ── Parsing: canonical pure XML first, legacy shapes tolerated ───────────────

# Legacy `<tool_name name="x"/>` / `<tool_name name="x"></tool_name>` opener.
_LEGACY_TOOL_NAME_RE = re.compile(
    r"<tool_name\b[^>]*\bname\s*=\s*[\"']([^\"']+)[\"'][^>]*>", re.IGNORECASE
)
# Legacy `<parameters>{…}</parameters>` or `<parameter name="x">v</parameter>`.
_LEGACY_PARAMS_JSON_RE = re.compile(
    r"<parameters\s*>(.*?)</parameters\s*>", re.DOTALL | re.IGNORECASE
)
_LEGACY_PARAMETER_RE = re.compile(
    r"<parameter\b[^>]*\bname\s*=\s*[\"']([^\"']+)[\"'][^>]*>(.*?)</parameter\s*>",
    re.DOTALL | re.IGNORECASE,
)
# The name attribute may carry a Python call expression with its own quotes
# (`<tool name="tool_show_workspace_tree(folder='')">`). Match a quoted value
# whose body may contain the OTHER quote kind, so the name is not truncated at
# the inner apostrophe.
_TOOL_OPEN_NAME_ATTR_RE = re.compile(
    r"<tool\b[^>]*\bname\s*=\s*"
    r"(?:\"(?P<dq>(?:[^\"\\]|\\.)*)\"|'(?P<sq>(?:[^'\\]|\\.)*)')",
    re.IGNORECASE,
)
_TOOL_OPEN_NAME_GROUP_ERROR = "named groups only — use .group('dq') / .group('sq')"


def _opener_name_attr(opener: str) -> str:
    """Extract the ``name`` attribute from a ``<tool …>`` opener, quote-safe."""
    m = _TOOL_OPEN_NAME_ATTR_RE.search(opener or "")
    if not m:
        return ""
    return (m.group("dq") if m.group("dq") is not None else m.group("sq") or "").strip()


def _legacy_parse(inner_body: str) -> Optional[Dict[str, Any]]:
    """Recover the pre-centralisation tool-call shapes (small-model drift).

    Handles the historic ``<tool_name name="x"/>`` + ``<parameters>{json}</parameters>``
    form and the ``<parameter name="k">v</parameter>`` form, both of which some
    models still emit. Never raises.
    """
    body = inner_body or ""
    name_match = _LEGACY_TOOL_NAME_RE.search(body)
    name = name_match.group(1).strip() if name_match else ""
    params: Dict[str, Any] = {}

    json_match = _LEGACY_PARAMS_JSON_RE.search(body)
    if json_match:
        raw = json_match.group(1).strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping):
                params.update(parsed)
        except (json.JSONDecodeError, ValueError):
            pass

    for m in _LEGACY_PARAMETER_RE.finditer(body):
        params[m.group(1).strip()] = m.group(2).strip()

    if not name:
        return None
    return {"name": name, "parameters": params}


def parse_tool_call_block(
    raw_block: str,
    param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
    repair_json: Optional[Callable[[str], str]] = None,
    tool_name_hint: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Parse one raw ``<tool …>…</tool>`` block into a canonical call dict.

    Resolution order:
      1. canonical pure XML via :func:`parse_tool_call` (typed via the param
         types map when known);
      2. legacy ``<tool_name …/>`` / ``<parameters>`` shapes;
      3. a ``name`` hint supplied by the opener when the body is empty.

    Returns ``{"name": str, "parameters": dict}`` (``name`` may be empty, which
    the caller renders as a format correction), or ``None`` if nothing at all
    could be recovered.
    """
    if not isinstance(raw_block, str) or not raw_block.strip():
        return None

    opener, inner_body = split_tool_tag(raw_block)
    if not opener and raw_block.lstrip().startswith("<"):
        opener = raw_block.split(">", 1)[0] + ">"
        inner_body = raw_block.split(">", 1)[1] if ">" in raw_block else ""
    elif not opener:
        opener = raw_block.split(">", 1)[0] + ">"
        inner_body = raw_block.split(">", 1)[1] if ">" in raw_block else ""

    # Tool name from the opener (`<tool name="…">`) — used for typed coercion.
    opener_name = _opener_name_attr(opener or "") or (tool_name_hint or "")
    types = {}
    if param_types_by_tool and opener_name:
        types = dict(param_types_by_tool.get(opener_name) or {})

    # 1. Canonical pure XML (+ legacy JSON-in-XML body handled inside).
    try:
        parsed = parse_tool_call(opener, inner_body, types, repair_json)
    except Exception:
        parsed = None
    if parsed and parsed.get("name"):
        # Coerce declared types when the canonical body produced raw strings.
        params = parsed.get("parameters") or {}
        if not isinstance(params, dict):
            params = {}
        return {"name": str(parsed["name"]).strip(), "parameters": params}

    # 2. Legacy `<tool_name name="…"/>` / `<parameters>` shape.
    legacy = _legacy_parse(inner_body or raw_block)
    if legacy:
        return legacy

    # 3. Body-less tool call: name comes solely from the opener.
    if opener_name and not (inner_body or "").strip():
        return {"name": opener_name, "parameters": {}}

    # 4. Body is a bare tool name (e.g. `<tool>tool_list_files</tool>`).
    stripped = (inner_body or "").strip()
    if stripped and " " not in stripped and "<" not in stripped and "\n" not in stripped:
        return {"name": stripped, "parameters": {}}

    return parsed


def parse_tool_calls_in_text(
    text: str,
    param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
    repair_json: Optional[Callable[[str], str]] = None,
) -> List[Dict[str, Any]]:
    """Parse every ``<tool>…</tool>`` block in ``text`` (document order).

    Tolerates unterminated trailing blocks (stream truncation): the remainder is
    parsed as a best-effort final call rather than dropped.
    """
    if not isinstance(text, str) or "<tool" not in text.lower():
        return []

    results: List[Dict[str, Any]] = []
    cursor = 0
    open_re = re.compile(r"<tool\b[^>]*>", re.IGNORECASE)
    close_re = re.compile(r"</tool\s*>", re.IGNORECASE)

    while True:
        open_match = open_re.search(text, cursor)
        if not open_match:
            break
        close_match = close_re.search(text, open_match.end())
        if close_match:
            raw_block = text[open_match.start():close_match.end()]
            cursor = close_match.end()
        else:
            # Unterminated final block: take the remainder and stop.
            raw_block = text[open_match.start():]
            cursor = len(text)
        parsed = parse_tool_call_block(raw_block, param_types_by_tool, repair_json)
        if parsed and parsed.get("name"):
            results.append(parsed)
        if cursor >= len(text):
            break
    return results


def normalize_tool_call(
    name: str,
    parameters: Optional[Mapping[str, Any]] = None,
    param_types: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Coerce ``parameters`` against ``param_types`` → canonical call dict."""
    params = dict(parameters or {})
    if param_types:
        params = {
            k: coerce_param_value(v, param_types.get(k)) if isinstance(v, str) else v
            for k, v in params.items()
        }
    return {"name": str(name or "").strip(), "parameters": params}


# ── Advertisement (what the model is shown) ──────────────────────────────────

def _format_param_line(p_name: str, p_spec: Mapping[str, Any]) -> str:
    p_type = str(p_spec.get("type") or "str")
    required_marker = "" if not p_spec.get("optional") else " (optional)"
    p_desc = str(p_spec.get("description") or "").strip()
    line = f"    <{p_name}>{p_type}{required_marker}</{p_name}>"
    if p_desc:
        line += f" — {p_desc}"
    return line


def render_tool_advertisement(
    active_tools: Optional[Mapping[str, Any]],
    *,
    include_syntax_example: bool = True,
    max_description_chars: int = 400,
) -> str:
    """Render the tool catalog + calling grammar block for the custom XML tier.

    Empty registry → empty string (nothing to advertise, no grammar noise).
    """
    if not active_tools:
        return ""

    blocks: List[str] = [
        "### Available tools",
        "Call a tool by emitting a `<tool>` block. Parameter bodies are VERBATIM "
        "text — write code, JSON, paths and quotes exactly as they are, without "
        "escaping. One child tag per parameter:",
        "",
    ]
    if include_syntax_example:
        blocks.append(
            render_tool_call_syntax_example("tool_name", [("param1", "value1")])
        )
        blocks.append("")

    for tool_name, spec in active_tools.items():
        if not isinstance(tool_name, str) or not tool_name:
            continue
        description = ""
        params_spec: Any = None
        if isinstance(spec, Mapping):
            description = str(spec.get("description") or "").strip()
            params_spec = spec.get("parameters")
        elif callable(spec):
            description = str(getattr(spec, "__doc__", "") or "").strip()
            params_spec = getattr(spec, "parameters", None)

        if description and len(description) > max_description_chars:
            description = description[: max_description_chars - 1].rstrip() + "…"
        blocks.append(f"- **{tool_name}**: {description or 'No description.'}")

        param_lines: List[str] = []
        if isinstance(params_spec, Mapping) and isinstance(params_spec.get("properties"), Mapping):
            required = set(str(p) for p in (params_spec.get("required") or []))
            for p_name, p_spec in params_spec["properties"].items():
                p_spec = p_spec if isinstance(p_spec, Mapping) else {}
                enriched = dict(p_spec)
                enriched.setdefault("optional", str(p_name) not in required)
                param_lines.append(_format_param_line(str(p_name), enriched))
        elif isinstance(params_spec, (list, tuple)):
            for p in params_spec:
                if isinstance(p, Mapping) and p.get("name"):
                    param_lines.append(_format_param_line(str(p["name"]), p))
        if param_lines:
            blocks.extend(param_lines)
        blocks.append("")

    return "\n".join(blocks).strip() + "\n"


# ── Tool lifecycle: search / load / unload ───────────────────────────────────

class ToolRegistry:
    """In-memory registry owning tool advertising, search, load and unload.

    Callers register a pool of candidate tool specs (``available``) plus an
    explicit active subset; ``search``/``load``/``unload`` move tools between the
    two so the prompt/schema always reflects exactly the active toolset.
    """

    def __init__(self, available: Optional[Mapping[str, Any]] = None) -> None:
        self._available: Dict[str, Any] = dict(available or {})
        self._active: Dict[str, Any] = {}

    # — pool management —
    def set_available(self, available: Mapping[str, Any]) -> None:
        self._available = {str(k): v for k, v in (available or {}).items() if k}

    def register(self, name: str, spec: Any, *, activate: bool = False) -> None:
        if not name:
            return
        self._available[str(name)] = spec
        if activate:
            self._active[str(name)] = spec

    def search(self, query: str = "", *, limit: Optional[int] = None) -> List[str]:
        """Return candidate tool names matching ``query`` (substring, case-insensitive)."""
        needle = (query or "").strip().lower()
        names = [
            name for name in self._available
            if not needle or needle in name.lower()
            or needle in str(
                (self._available[name] or {}).get("description", "")
                if isinstance(self._available[name], Mapping)
                else getattr(self._available[name], "__doc__", "") or ""
            ).lower()
        ]
        names.sort()
        return names if limit is None else names[: max(0, limit)]

    def load(self, name: str) -> bool:
        """Activate a tool from the available pool. Returns True when activated."""
        if name in self._active:
            return True
        if name in self._available:
            self._active[name] = self._available[name]
            return True
        return False

    def unload(self, name: str) -> bool:
        """Deactivate an active tool. Returns True when it was active."""
        return self._active.pop(name, None) is not None

    def clear(self) -> None:
        self._active.clear()

    # — introspection —
    @property
    def active(self) -> Dict[str, Any]:
        return dict(self._active)

    @property
    def available(self) -> Dict[str, Any]:
        return dict(self._available)

    def is_active(self, name: str) -> bool:
        return name in self._active

    def param_types(self) -> Dict[str, Dict[str, str]]:
        return build_param_types_map(self._active)

    def render_advertisement(self, **kwargs: Any) -> str:
        return render_tool_advertisement(self._active, **kwargs)

    def native_payload(self) -> List[Dict[str, Any]]:
        return build_native_tools_payload(self._active)

    def parse_block(self, raw_block: str, repair_json: Optional[Callable[[str], str]] = None) -> Optional[Dict[str, Any]]:
        return parse_tool_call_block(raw_block, self.param_types(), repair_json)

    def parse_text(self, text: str, repair_json: Optional[Callable[[str], str]] = None) -> List[Dict[str, Any]]:
        return parse_tool_calls_in_text(text, self.param_types(), repair_json)
