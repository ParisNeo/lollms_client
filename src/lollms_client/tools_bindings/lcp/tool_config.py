
"""Declarative configuration for LCP tool libraries.

This module gives every LCP toolset a first-class way to declare the
parameters it accepts at ``init_tools_library(config)`` time, and gives hosts a
typed, validated way to assemble that configuration (including credentials that
live in the secrets subsystem rather than in plain files).

Three cooperating pieces:

* :class:`ToolConfigSchema` — a pydantic ``BaseModel`` subclass a toolset can
  use to declare its parameters with types, defaults, required flags and a
  ``secret`` marker. A toolset may alternatively expose a plain JSON-schema
  ``dict`` or a pydantic model class; :func:`schema_from_module` normalises all
  three shapes to a single :class:`ToolConfigSchema`.
* :class:`ToolConfigBuilder` — a fluent builder that collects values (plain or
  secret-backed), validates them against the schema and emits the plain
  ``dict`` that LCP passes to ``init_tools_library``.
* :func:`bind_secret_field` / :func:`resolve_config_secrets` — bind a config
  field to a :class:`~lollms_client.secret_bindings.SecretRef` and resolve the
  credential from a :class:`~lollms_client.secret_bindings.LollmsSecretBinding`
  at build time, so secrets never round-trip through YAML/manifests/logs.

Fully backward compatible: a toolset that declares no schema keeps working
exactly as before (``init_tools_library(config)`` simply receives the raw host
dict).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Type

try:  # pydantic is the preferred declaration mechanism (available in-repo).
    from pydantic import BaseModel, Field, ValidationError, create_model
    PYDANTIC_AVAILABLE = True
except Exception:  # pragma: no cover - pydantic is present in this workspace
    BaseModel = object  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]
    ValidationError = Exception  # type: ignore[assignment]
    create_model = None  # type: ignore[assignment]
    PYDANTIC_AVAILABLE = False


# ── Field metadata ───────────────────────────────────────────────────────────


class ConfigFieldSpec:
    """Normalised description of one toolset config parameter."""

    def __init__(
        self,
        name: str,
        type_: Any = "str",
        default: Any = None,
        required: bool = False,
        description: str = "",
        secret: bool = False,
    ) -> None:
        self.name = name
        self.type_ = type_
        self.default = default
        self.required = required
        self.description = description
        # `secret=True` marks a credential-bearing field: its value must be
        # supplied via the secrets subsystem (a SecretRef), never inline.
        self.secret = secret

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": getattr(self.type_, "__name__", str(self.type_)),
            "default": self.default,
            "required": self.required,
            "description": self.description,
            "secret": self.secret,
        }


# ── Schema abstraction ───────────────────────────────────────────────────────


class ToolConfigSchema:
    """A normalised, JSON-schema-style description of a toolset's config.

    Built either from a pydantic model class, a JSON-schema dict, or a list of
    :class:`ConfigFieldSpec`. Exposes ``fields`` (ordered) and helpers to build
    a validated dict.
    """

    def __init__(self, library: str, fields: List[ConfigFieldSpec], model: Optional[Any] = None):
        self.library = library
        self.fields: List[ConfigFieldSpec] = fields
        self._model = model

    # -- introspection ------------------------------------------------------

    def field_names(self) -> List[str]:
        return [f.name for f in self.fields]

    def get(self, name: str) -> Optional[ConfigFieldSpec]:
        for f in self.fields:
            if f.name == name:
                return f
        return None

    def secret_fields(self) -> List[ConfigFieldSpec]:
        return [f for f in self.fields if f.secret]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "library": self.library,
            "fields": [f.to_dict() for f in self.fields],
        }

    # -- validation ---------------------------------------------------------

    def validate(self, values: Dict[str, Any]) -> Dict[str, Any]:
        """Validate *values* against the schema. Raises ``ValueError`` on error.

        Missing required fields and unknown fields are reported together so an
        operator can fix everything in one pass. When the schema was built from
        a pydantic model, pydantic performs the type coercion/validation and its
        structured errors are surfaced.
        """
        if not isinstance(values, dict):
            raise ValueError(
                f"[{self.library}] config must be a dict, got {type(values).__name__}"
            )
        values = dict(values)
        errors: List[str] = []

        known = set(self.field_names())
        if known:
            for key in values:
                if key not in known:
                    errors.append(f"unknown field '{key}'")

        for f in self.fields:
            present = f.name in values and values[f.name] not in (None, "")
            if f.required and not present and f.default is None:
                errors.append(f"missing required field '{f.name}'")

        if errors:
            raise ValueError(f"[{self.library}] invalid config: " + "; ".join(errors))

        # Apply defaults for absent optional fields.
        for f in self.fields:
            if f.name not in values and f.default is not None:
                values[f.name] = f.default

        if self._model is not None and PYDANTIC_AVAILABLE:
            try:
                obj = self._model(**values)
                return obj.model_dump() if hasattr(obj, "model_dump") else obj.dict()
            except ValidationError as ve:
                raise ValueError(f"[{self.library}] config validation failed: {ve}") from ve
        return values


# ── Schema construction helpers ──────────────────────────────────────────────


def schema_from_pydantic(library: str, model_cls: Type[Any]) -> ToolConfigSchema:
    """Build a :class:`ToolConfigSchema` from a pydantic model class.

    A field is treated as a credential when its default carries
    ``json_schema_extra={"secret": True}`` OR the field name ends with
    ``_key``/``_secret``/``_token``/``_password``.
    """
    fields: List[ConfigFieldSpec] = []
    secret_suffixes = ("_key", "_secret", "_token", "_password", "apikey", "api_key")
    model_fields = getattr(model_cls, "model_fields", None) or {}
    for name, finfo in model_fields.items():
        annotation = getattr(finfo, "annotation", str)
        default = getattr(finfo, "default", None)
        if default is not None and str(type(default)).endswith("PydanticUndefinedType'>"):
            default = None
        required = bool(getattr(finfo, "is_required", lambda: False)())
        description = getattr(finfo, "description", "") or ""
        extra = getattr(finfo, "json_schema_extra", None) or {}
        secret = bool(extra.get("secret")) if isinstance(extra, dict) else False
        if not secret and any(name.lower().endswith(s) for s in secret_suffixes):
            secret = True
        fields.append(
            ConfigFieldSpec(
                name=name,
                type_=annotation,
                default=default,
                required=required,
                description=description,
                secret=secret,
            )
        )
    return ToolConfigSchema(library, fields, model=model_cls)


def schema_from_dict(library: str, schema_dict: Dict[str, Any]) -> ToolConfigSchema:
    """Build a :class:`ToolConfigSchema` from a JSON-schema-like dict.

    Accepted shapes::

        {"fields": [{"name": "bridge_ip", "type": "str", "required": True}, ...]}
        {"properties": {"bridge_ip": {"type": "string", "secret": false}}, "required": [...]}
    """
    fields: List[ConfigFieldSpec] = []
    if "fields" in schema_dict and isinstance(schema_dict["fields"], list):
        for raw in schema_dict["fields"]:
            if not isinstance(raw, dict) or not raw.get("name"):
                continue
            fields.append(
                ConfigFieldSpec(
                    name=str(raw["name"]),
                    type_=raw.get("type", "str"),
                    default=raw.get("default"),
                    required=bool(raw.get("required", False)),
                    description=str(raw.get("description", "")),
                    secret=bool(raw.get("secret", False)),
                )
            )
    elif "properties" in schema_dict and isinstance(schema_dict["properties"], dict):
        required_set = set(schema_dict.get("required") or [])
        for name, prop in schema_dict["properties"].items():
            if not isinstance(prop, dict):
                prop = {}
            fields.append(
                ConfigFieldSpec(
                    name=str(name),
                    type_=prop.get("type", "string"),
                    default=prop.get("default"),
                    required=name in required_set,
                    description=str(prop.get("description", "")),
                    secret=bool(prop.get("secret", False)),
                )
            )
    return ToolConfigSchema(library, fields)


def schema_from_module(library: str, module: Any) -> Optional[ToolConfigSchema]:
    """Discover and normalise a schema declared by a toolset module.

    Resolution order (first match wins):

    1. ``module.get_config_schema()`` returning a :class:`ToolConfigSchema`,
       pydantic model class, or dict.
    2. ``module.CONFIG_SCHEMA`` — a pydantic model class or dict.
    3. ``module.CONFIG_MODEL``  — a pydantic model class.

    Returns ``None`` when the toolset declares no schema (fully supported —
    the toolset is then configured with the raw host dict as before).
    """
    candidate = None
    getter = getattr(module, "get_config_schema", None)
    if callable(getter):
        try:
            candidate = getter()
        except Exception:
            candidate = None
    if candidate is None:
        candidate = getattr(module, "CONFIG_SCHEMA", None)
    if candidate is None:
        candidate = getattr(module, "CONFIG_MODEL", None)

    if candidate is None:
        return None
    if isinstance(candidate, ToolConfigSchema):
        return candidate
    if isinstance(candidate, dict):
        return schema_from_dict(library, candidate)
    if PYDANTIC_AVAILABLE and isinstance(candidate, type) and issubclass(candidate, BaseModel):
        return schema_from_pydantic(library, candidate)
    return None


# ── Builder ──────────────────────────────────────────────────────────────────


class ToolConfigBuilder:
    """Fluent builder that assembles + validates a toolset's config.

    Example::

        cfg = (
            ToolConfigBuilder("hue", HueConfig)
            .set("bridge_ip", "192.168.1.10")
            .set_secret("api_key", "hue:bridge:api_key", secret_binding=binding)
            .build()
        )
        lcp = LCPBinding(host_tool_configs={"hue": cfg})
    """

    def __init__(self, library: str, schema: Any):
        self.library = library
        if isinstance(schema, ToolConfigSchema):
            self.schema = schema
        elif isinstance(schema, dict):
            self.schema = schema_from_dict(library, schema)
        elif PYDANTIC_AVAILABLE and isinstance(schema, type) and issubclass(schema, BaseModel):
            self.schema = schema_from_pydantic(library, schema)
        else:
            raise TypeError(
                f"ToolConfigBuilder requires a ToolConfigSchema, pydantic model "
                f"or dict; got {type(schema).__name__}"
            )
        self._values: Dict[str, Any] = {}
        # secret-key -> resolved value, filled at build() via a secret binding.
        self._secret_refs: Dict[str, str] = {}

    def set(self, name: str, value: Any) -> "ToolConfigBuilder":
        """Set a plain (non-secret) field value."""
        self._values[name] = value
        return self

    def set_many(self, **values: Any) -> "ToolConfigBuilder":
        self._values.update(values)
        return self

    def set_secret(self, name: str, secret_ref: str) -> "ToolConfigBuilder":
        """Bind field *name* to a secret reference key (resolved at build)."""
        self._secret_refs[name] = secret_ref
        return self

    def resolve_secrets(self, secret_binding: Any) -> "ToolConfigBuilder":
        """Resolve every bound secret ref through *secret_binding* into values.

        The raw credential is placed in ``_values`` (in memory only) so the
        final ``build()`` emits a plain dict for ``init_tools_library``. The
        binding must expose ``get_secret(SecretRef)`` — the standard secret
        binding API. Raises ``KeyError`` when a referenced secret is missing
        (fail-closed; a credential is never silently blank).
        """
        if not self._secret_refs:
            return self
        if secret_binding is None or not hasattr(secret_binding, "get_secret"):
            raise KeyError(
                f"[{self.library}] cannot resolve secrets: no secret binding available."
            )
        from lollms_client.secret_bindings import SecretRef

        for field_name, ref_key in self._secret_refs.items():
            ref = SecretRef.parse(ref_key)
            value = secret_binding.get_secret(ref)
            if value is None:
                raise KeyError(
                    f"[{self.library}] secret '{ref_key}' not found in the active "
                    f"secret backend."
                )
            self._values[field_name] = value
        return self

    def build(self) -> Dict[str, Any]:
        """Validate and return the plain config dict for ``init_tools_library``."""
        merged = dict(self._values)
        return self.schema.validate(merged)


# ── Secret-profile → tool-config binding ─────────────────────────────────────


def build_configs_from_secret_profile(
    secret_binding: Any,
    profile_name: str,
    tool_schemas: Dict[str, Any],
    plain_values: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build validated per-toolset configs from a named :class:`SecretProfile`.

    This is the bridge between a personality's *secret profile* and its LCP
    toolsets: credential-bearing config fields are resolved from the profile's
    ``mcp_matrix`` (which maps a library/field id to a :class:`SecretRef` key),
    while non-credential fields come from *plain_values*.

    Args:
        secret_binding: A :class:`~lollms_client.secret_bindings.LollmsSecretBinding`.
        profile_name:   Name of the registered secret profile to resolve against.
        tool_schemas:   ``{library_name: ToolConfigSchema | pydantic model | dict}``
                        declaring each toolset's configurable parameters (a field
                        marked ``secret=True`` is resolved from the profile).
        plain_values:   Optional ``{library_name: {field: value}}`` for the
                        non-credential fields.

    Returns:
        ``{library_name: validated_config_dict}`` ready for ``host_tool_configs``.

    The profile's ``mcp_matrix`` is keyed by a *secret id* (e.g. ``"hue"`` or
    ``"hue:api_key"`` / ``"hue.bridge_ip"``); for a secret field ``api_key`` of
    library ``hue`` we probe, in order, ``"hue:api_key"``, ``"hue.api_key"``,
    ``"hue"``.
    """
    if secret_binding is None:
        raise KeyError("build_configs_from_secret_profile requires a secret binding.")
    from lollms_client.secret_bindings import SecretRef

    profile = secret_binding.get_profile(profile_name)
    plain_values = plain_values or {}

    built: Dict[str, Dict[str, Any]] = {}
    for library, schema_obj in tool_schemas.items():
        if isinstance(schema_obj, ToolConfigSchema):
            schema = schema_obj
        elif isinstance(schema_obj, dict):
            schema = schema_from_dict(library, schema_obj)
        else:
            schema = schema_from_pydantic(library, schema_obj)

        builder = ToolConfigBuilder(library, schema)
        # Non-credential values the caller supplied.
        for k, v in (plain_values.get(library) or {}).items():
            builder.set(k, v)

        # Credential fields → look up the ref in the profile's matrix.
        for f in schema.secret_fields():
            candidate_ids = (f"{library}:{f.name}", f"{library}.{f.name}", library)
            ref_key = None
            for cid in candidate_ids:
                if cid in profile.mcp_matrix:
                    ref_key = profile.mcp_matrix[cid]
                    break
            if ref_key is None:
                # Fall back to a conventional key even if not explicitly mapped.
                ref_key = f"mcp:{library}:{f.name}"
            ref = SecretRef.parse(ref_key)
            value = secret_binding.get_secret(ref)
            if value is None:
                raise KeyError(
                    f"[{library}] credential field '{f.name}' references secret "
                    f"'{ref_key}' which is not present in backend "
                    f"'{getattr(secret_binding, 'binding_name', '?')}'."
                )
            builder.set(f.name, value)

        built[library] = builder.build()
    return built
