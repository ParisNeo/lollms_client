
"""Unified, UI-agnostic schema for binding commands and profile commands.

This module is the single source of truth that normalizes a binding's
``description.yaml`` command declarations into a stable, self-describing
structure consumed by *every* front-end (the CLI wizard, the settings GUI,
``lollms_config_api`` headless consumers, and ``LollmsBaseBinding``).

It defines two peer command families:

* **Binding commands** — declared under ``commands:`` — operate on the binding
  instance itself (install runtime, download a model, unload, ...). Their
  methods are called as ``binding.<name>(**params)``.
* **Profile commands** — declared under ``profile_commands:`` — operate on a
  *specific model profile* (upload/clone a voice, pick from a model's voice
  catalogue, set a profile-scoped parameter, ...). Their methods are called as
  ``binding.<name>(profile=<profile dict>, **params)``.

Both families share the exact same entry schema, so normalizers, runners and
renderers work uniformly. Profile commands simply carry ``scope="profile"``.

Beyond normalisation this module documents — as machine-readable constants — the
cross-binding *parameter type* vocabulary (so a UI knows how to render a file
picker, an audio recorder, a password field, ...) and the *rich output type*
vocabulary (the universal result envelope a binding may return so an advanced
UI can render an audio player, an image, a downloadable file, a dynamically
refreshed option list, etc.).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# ──────────────────────────────────────────────────────────────────────────────
# Vocabularies (documented, cross-binding)
# ──────────────────────────────────────────────────────────────────────────────

#: Scalar parameter types (coerced from their env/UI string representation).
SCALAR_PARAM_TYPES = ("str", "int", "float", "bool")

#: Rich parameter types a UI may render with a specialised widget. They are
#: all string-valued on the wire (a path, a JSON string, a base64 payload, ...),
#: but carry semantic meaning so an advanced UI can offer a better control:
#:
#: ``file``      — a filesystem path (generic file picker)
#: ``dir``       — a directory path
#: ``audio``     — an audio file path / recorded clip (audio picker OR recorder)
#: ``image``     — an image file path (image picker / preview)
#: ``voice``     — a voice id chosen from a catalogue (like ``select`` with a
#:                 voice preview; paired with ``options_from``)
#: ``select``    — a closed choice (dropdown); its ``options`` may be static or
#:                 generated dynamically via ``options_from``
#: ``multiselect`` — several values from a closed choice
#: ``password``  — a secret value rendered masked
#: ``textarea``  — multi-line text
#: ``json``      — a JSON blob (rendered as an editable code area)
#: ``color``     — a colour value
RICH_PARAM_TYPES = (
    "file", "dir", "audio", "image", "voice", "select",
    "multiselect", "password", "textarea", "json", "color",
)

SUPPORTED_PARAM_TYPES = SCALAR_PARAM_TYPES + RICH_PARAM_TYPES

#: Rich output item types a command may return inside its ``outputs`` list.
#: Each item is a small, self-describing dict whose keys document how a UI
#: should render it. A plain ``status``/``message`` result still works; the
#: rich envelope is *additive*.
#:
#: ``text``      — {type, text, title?}
#: ``markdown``  — {type, markdown, title?}
#: ``json``      — {type, value, title?}            (arbitrary structured data)
#: ``table``     — {type, columns?, rows: [...]}    (tabular data)
#: ``file``      — {type, path, label?, mime?}      (downloadable/attachable file)
#: ``path``      — {type, path, label?}              (a filesystem location)
#: ``url``       — {type, url, label?}               (an external link)
#: ``image``     — {type, src|path|data, mime?, label?, width?, height?}
#: ``audio``     — {type, src|path|data, mime?, label?, sample_rate?,
#:                 duration_s?}                       (playable audio clip)
#: ``video``     — {type, src|path|data, mime?, label?, poster?}
#: ``options``   — {type, name, options: [{value, label?, preview?}],
#:                 selected?, target_param?, label?}  (live option list — a UI
#:                 can refresh a parameter's dropdown/voice catalogue with it)
#: ``link``      — {type, href, text?}               (alias of url)
#: ``action``    — {type, action, label?, args?}     (suggested follow-up action)
#: ``progress``  — {type, stage?, message?, completed?, total?, percent?}
SUPPORTED_OUTPUT_TYPES = (
    "text", "markdown", "json", "table", "file", "path", "url",
    "image", "audio", "video", "options", "link", "action", "progress",
)

#: The two command scopes.
SCOPE_BINDING = "binding"
SCOPE_PROFILE = "profile"
SUPPORTED_SCOPES = (SCOPE_BINDING, SCOPE_PROFILE)


# ──────────────────────────────────────────────────────────────────────────────
# Normalisation helpers
# ──────────────────────────────────────────────────────────────────────────────

def normalize_parameter(param: Any) -> Dict[str, Any]:
    """Normalizes one parameter declaration into a stable, self-describing dict.

    Tolerates ``None`` and partial entries. Any declared field beyond the
    documented set is preserved under ``extra`` only when needed for backward
    compatibility; the canonical keys are always present.
    """
    param = param if isinstance(param, dict) else {}
    return {
        "name": str(param.get("name", "") or ""),
        "type": str(param.get("type", "str") or "str").lower(),
        "description": str(param.get("description", "") or ""),
        "mandatory": bool(param.get("mandatory", False)),
        "default": param.get("default"),
        # Static closed choices.
        "options": param.get("options"),
        # Dynamic choices: a binding method name invoked to build the option
        # list from live data. For a profile command the method receives the
        # full profile (see ``invoke_profile_aware``).
        "options_from": param.get("options_from") or param.get("choices_from"),
        # Dynamic default: a binding method name whose return value seeds the
        # default (e.g. the currently-selected voice of the profile).
        "default_from": param.get("default_from"),
        # Conditional visibility: {other_param: value|[...]}.
        "show_if": param.get("show_if"),
        # Explicit widget override for advanced UIs (e.g. "audio-recorder").
        "widget": param.get("widget"),
        # Secret / masked input.
        "is_secret": bool(param.get("is_secret", False)),
    }


def normalize_output_field(field: Any) -> Dict[str, Any]:
    """Normalizes an ``output`` / ``callback`` documentation entry."""
    return normalize_parameter(field)


def normalize_command(cmd: Any, *, scope: str, invocable: bool) -> Dict[str, Any]:
    """Normalizes one command declaration into a stable help dict.

    Args:
        cmd: the raw ``description.yaml`` entry.
        scope: ``"binding"`` or ``"profile"`` (recorded on the result).
        invocable: whether the binding actually exposes the method.
    """
    cmd = cmd if isinstance(cmd, dict) else {}
    name = str(cmd.get("name", "") or "")
    templates = cmd.get("templates") if isinstance(cmd.get("templates"), list) else []
    co_commands = cmd.get("co_commands")
    if not isinstance(co_commands, list):
        co_commands = [cmd["co_command"]] if cmd.get("co_command") else []
    output = cmd.get("output")
    callback = cmd.get("callback")
    validate = _normalize_validation_block(cmd.get("validate"))
    return {
        "name": name,
        "title": str(cmd.get("title") or name),
        "description": str(cmd.get("description", "") or ""),
        "scope": scope,
        "interactive": bool(cmd.get("interactive", False)),
        "parameters": [normalize_parameter(p) for p in (cmd.get("parameters") or [])],
        "output": [normalize_output_field(p) for p in output] if output else None,
        "callback": [normalize_output_field(p) for p in callback] if callback else None,
        "validate": validate,
        "templates": templates,
        "co_commands": co_commands,
        "invocable": bool(name) and invocable,
    }


def _normalize_validation_block(raw: Any) -> Optional[Dict[str, Any]]:
    """Normalizes a command's optional ``validate:`` declaration.

    A binding may declare validation *rules* for its command's parameters in
    ``description.yaml`` so that any host (CLI wizard, GUI dialog, headless API
    consumer) can reject bad arguments before invoking the method::

        commands:
          - name: rotate_key
            parameters: [...]
            validate:
              # optional: named rules, applied in order
              required_any: [key_name]
              pattern:
                key_name: "^[A-Za-z0-9_-]+$"
              min_length:
                key_name: 3
              custom: check_rotate_key_args   # callable name on the binding, if any

    Returns the normalized dict (always a dict when a declaration exists) or
    ``None`` when the command carries no ``validate:`` block. Unknown keys are
    preserved so hosts can read their own custom rules without a schema bump.
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        return {"enforce": bool(raw)}
    if isinstance(raw, str):
        return {"custom": raw}
    if not isinstance(raw, dict):
        return None
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        key = str(k)
        if key in ("required_any", "required") and isinstance(v, list):
            out[key] = [str(x) for x in v if str(x).strip()]
        elif key in ("pattern", "min_length", "max_length", "choices") and isinstance(v, dict):
            out[key] = {str(pk): pv for pk, pv in v.items()}
        elif key == "custom" and isinstance(v, str):
            out[key] = v.strip()
        elif key == "enforce":
            out[key] = bool(v)
        else:
            out[key] = v
    return out


def validate_command_args(command: Dict[str, Any], args: Dict[str, Any]) -> List[str]:
    """Validates ``args`` against a normalized command declaration.

    Returns a list of human-readable error strings (empty = valid). The check
    is purely declarative and never invokes binding code: it enforces
    ``mandatory`` parameters plus the command's ``validate:`` rules
    (``required_any``, ``pattern``, ``min_length``, ``max_length``, ``choices``).

    ``custom`` is a hook NAME only — the caller (which owns the binding) is the
    one that resolves and calls it; this function merely reports its presence.
    """
    errors: List[str] = []
    if not isinstance(command, dict):
        return errors
    args = args if isinstance(args, dict) else {}

    # 1) mandatory parameters (from the normalized `parameters` list)
    for p in command.get("parameters") or []:
        if not isinstance(p, dict):
            continue
        if p.get("mandatory") and args.get(p.get("name")) in (None, ""):
            errors.append(f"Parameter '{p.get('name')}' is required.")

    # 2) declared `validate:` rules
    rules = command.get("validate")
    if not isinstance(rules, dict):
        return errors

    required_any = rules.get("required_any") or rules.get("required") or []
    if required_any and not any(args.get(k) not in (None, "") for k in required_any):
        errors.append(
            f"At least one of {', '.join(str(k) for k in required_any)} is required."
        )

    for rule_name in ("pattern", "min_length", "max_length", "choices"):
        per_arg = rules.get(rule_name)
        if not isinstance(per_arg, dict):
            continue
        for pname, rule in per_arg.items():
            val = args.get(pname)
            if val in (None, ""):
                continue
            if rule_name == "pattern":
                import re
                try:
                    if not re.match(str(rule), str(val)):
                        errors.append(f"Parameter '{pname}' must match pattern {rule}.")
                except re.error:
                    errors.append(f"Invalid pattern declared for '{pname}': {rule}")
            elif rule_name == "min_length":
                if len(str(val)) < int(rule):
                    errors.append(f"Parameter '{pname}' must be at least {rule} characters long.")
            elif rule_name == "max_length":
                if len(str(val)) > int(rule):
                    errors.append(f"Parameter '{pname}' must be at most {rule} characters long.")
            elif rule_name == "choices":
                choices = rule if isinstance(rule, (list, tuple)) else [rule]
                if val not in choices:
                    errors.append(f"Parameter '{pname}' must be one of: {', '.join(map(str, choices))}.")

    return errors


def iter_declared_commands(description: Dict[str, Any]) -> List[tuple]:
    """Yields ``(scope, raw_entry)`` pairs from a parsed ``description.yaml``.

    Reads BOTH ``commands:`` (binding scope) and ``profile_commands:`` (profile
    scope) so callers enumerate every declared command uniformly.
    """
    description = description if isinstance(description, dict) else {}
    pairs: List[tuple] = []
    for scope, key in ((SCOPE_BINDING, "commands"), (SCOPE_PROFILE, "profile_commands")):
        block = description.get(key)
        if isinstance(block, list):
            for entry in block:
                if isinstance(entry, dict) and str(entry.get("name") or "").strip():
                    pairs.append((scope, entry))
    return pairs


def is_invocable(binding: Any, name: str) -> bool:
    """True when ``binding`` exposes a callable attribute ``name``."""
    if not binding or not name:
        return False
    return callable(getattr(binding, name, None))


# ──────────────────────────────────────────────────────────────────────────────
# Profile-aware dynamic hook invocation
# ──────────────────────────────────────────────────────────────────────────────

def invoke_profile_aware(fn: Any, profile: Optional[Dict[str, Any]] = None,
                         extra_kwargs: Optional[Dict[str, Any]] = None) -> Any:
    """Calls a dynamic hook (``options_from`` / ``default_from`` / ``co_command``)
    forwarding ``profile`` when the callable accepts it.

    Dynamic hooks that *control* a profile's parameters need the whole profile
    so they know which model they are acting for (e.g. a TTS binding computing
    the valid voice ids for *this* model). Hooks that only need the binding
    instance are called with no arguments — detected by introspecting the
    signature for a ``profile`` parameter (or ``**kwargs``).
    """
    if not callable(fn):
        return None
    import inspect
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        # Cannot introspect: try the profile-aware call, fall back to bare.
        try:
            return fn(profile=profile)
        except TypeError:
            return fn()

    params = sig.parameters
    accepts_profile = (
        "profile" in params
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    )
    kwargs: Dict[str, Any] = {}
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    if accepts_profile:
        kwargs["profile"] = profile
    return fn(**kwargs)


def resolve_options(
    binding: Any,
    param: Dict[str, Any],
    profile: Optional[Dict[str, Any]] = None,
) -> List[Any]:
    """Resolves a parameter's options, honouring ``options_from`` dynamically.

    Returns the static ``options`` list when no dynamic resolver applies, or the
    binding-produced list when ``options_from`` names a callable method. Any
    failure degrades silently to the static options (never raises).
    """
    options = param.get("options")
    options_from = param.get("options_from")
    if options_from and binding is not None:
        fn = getattr(binding, str(options_from), None)
        if callable(fn):
            try:
                dyn = invoke_profile_aware(fn, profile=profile)
                if isinstance(dyn, dict):
                    dyn = list(dyn.keys())
                elif isinstance(dyn, (list, tuple, set)):
                    dyn = list(dyn)
                if dyn:
                    return dyn
            except Exception:
                pass
    return options if isinstance(options, (list, tuple)) else (options or [])


def resolve_default(
    binding: Any,
    param: Dict[str, Any],
    profile: Optional[Dict[str, Any]] = None,
) -> Any:
    """Resolves a parameter's default, honouring ``default_from`` dynamically."""
    default = param.get("default")
    default_from = param.get("default_from")
    if default_from and binding is not None:
        fn = getattr(binding, str(default_from), None)
        if callable(fn):
            try:
                dyn = invoke_profile_aware(fn, profile=profile)
                if dyn is not None:
                    return dyn
            except Exception:
                pass
    return default


# ──────────────────────────────────────────────────────────────────────────────
# Rich output envelope
# ──────────────────────────────────────────────────────────────────────────────

def extract_rich_outputs(result: Any) -> List[Dict[str, Any]]:
    """Extracts the documented ``outputs`` list from a command result.

    A binding may return::

        {"status": True, "message": "done",
         "outputs": [
             {"type": "audio", "path": "/x/voice.wav", "label": "Voice sample"},
             {"type": "options", "name": "voice",
              "options": [{"value": "af_heart", "label": "Heart"}]},
         ]}

    Returns the ``outputs`` list (normalised so every item has a ``type``),
    or ``[]`` when the result carries none. Never raises.
    """
    if not isinstance(result, dict):
        return []
    raw = result.get("outputs")
    if not isinstance(raw, list):
        return []
    items: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "text").lower()
        if itype not in SUPPORTED_OUTPUT_TYPES:
            itype = "json"
        norm = dict(item)
        norm["type"] = itype
        items.append(norm)
    return items


def is_command_success(result: Any) -> bool:
    """Interprets a command return value as success/failure.

    Mirrors the runner contract: a dict with ``status``/``success`` is judged by
    that flag (a truthy ``error`` forces failure); a plain ``bool`` is itself;
    anything else is treated as success.
    """
    if isinstance(result, dict):
        status = result.get("status", result.get("success"))
        if status is None:
            return not bool(result.get("error"))
        return bool(status) and not bool(result.get("error"))
    if isinstance(result, bool):
        return result
    return True
