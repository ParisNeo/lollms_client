# lollms_client/lollms_tools_binding.py
from abc import abstractmethod
import importlib
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Callable, Tuple, Set
from ascii_colors import trace_exception, ASCIIColors
import yaml
from lollms_client.lollms_base_binding import LollmsBaseBinding


class Env:
    """
    Unified, chat-system-independent runtime context injected into LCP tools.

    Replaces the legacy, mutually exclusive ``lollms_client_instance`` /
    ``discussion_instance`` injections. Both chat systems (Discussion chat
    mixin and Personality chat) deliver the exact same object shape.

    Each modality exposes a canonical triple:
        ``<modality>``                 active backend handle (None if unconfigured)
        ``<modality>_model_profiles``  Dict[str, Any] of switchable profiles
        ``<modality>_switch(profile)`` hot-swap the active backend; returns bool

    Contract (normative):
    - ``env`` itself is NEVER None.
    - Unconfigured modalities: handle is ``None``, profiles dict is ``{}``,
      switch returns ``False`` — never missing attributes.
    - ``env.llm`` is the same object the host's active conversation uses;
      switching it affects the host conversation (intentional identity).
    - ``env.discussion`` is the Optional[LollmsDiscussion]; None under
      personality chat. Tools must feature-check before use.
    """

    #: Supported modalities following the handle/registry/switch triple pattern.
    #: ``secrets`` is included so ``env.secrets`` / ``env.secrets_switch`` come
    #: for free — a secret backend reaches every tool through the same slot the
    #: other modalities use (no special-casing required in tool code).
    _MODALITIES = ("llm", "tti", "ttv", "tts", "ttm", "secrets")

    def __init__(self, client: Any = None, discussion: Any = None,
                 tool_context: Any = None, custom: Optional[Dict[str, Any]] = None):
        self.client = client
        self.discussion = discussion
        self.tool_context = tool_context
        #: App-owned free-form slot: host applications attach arbitrary payload
        #: here before invocation; tools read it with defensive defaults.
        self.custom: Dict[str, Any] = custom if custom is not None else {}
        for modality in self._MODALITIES:
            setattr(self, modality, self._resolve_backend_handle(modality))
            setattr(self, f"{modality}_model_profiles", self._resolve_registry(modality))

    # ------------------------------------------------------------------
    # Resolution helpers (never raise)
    # ------------------------------------------------------------------

    def _resolve_backend_handle(self, modality: str) -> Any:
        """Return the active backend handle for a modality, or None."""
        if self.client is None:
            return None
        return getattr(self.client, modality, None) or getattr(self.client, f"{modality}_binding", None)

    def _resolve_registry(self, modality: str) -> Dict[str, Any]:
        """Return the modality's model-profiles registry, or an empty dict."""
        if self.client is None:
            return {}
        registry = getattr(self.client, f"{modality}_model_profiles_registry", None)
        return registry if registry is not None else {}

    def _switch(self, profile: str, method_names: tuple) -> bool:
        """Delegate a hot-swap to the first available client switch method."""
        if self.client is None:
            return False
        for method_name in method_names:
            handler = getattr(self.client, method_name, None)
            if callable(handler):
                try:
                    return bool(handler(profile))
                except Exception as exc:
                    ASCIIColors.warning(f"Env: {method_name}('{profile}') failed: {exc}")
                    return False
        return False

    # ------------------------------------------------------------------
    # Hot-swap switches (one per modality; atomic, non-destructive on failure)
    # ------------------------------------------------------------------

    def llm_switch(self, profile: str) -> bool:
        return self._switch(profile, ("switch_model", "switch_llm", "switch_llm_model"))

    def tti_switch(self, profile: str) -> bool:
        return self._switch(profile, ("switch_tti",))

    def ttv_switch(self, profile: str) -> bool:
        return self._switch(profile, ("switch_ttv",))

    def tts_switch(self, profile: str) -> bool:
        return self._switch(profile, ("switch_tts",))

    def ttm_switch(self, profile: str) -> bool:
        return self._switch(profile, ("switch_ttm",))

    def secrets_switch(self, profile: str) -> bool:
        return self._switch(profile, ("switch_secrets",))

    # ------------------------------------------------------------------
    # Host-facing accessors (context entries carried by env)
    # ------------------------------------------------------------------

    def get_client(self) -> Any:
        """Return the host LollmsClient instance, or None."""
        return self.client

    def get_discussion(self) -> Any:
        """Return the Optional[LollmsDiscussion]; None under personality chat."""
        return self.discussion

    def get_tool_context(self) -> Any:
        """Return the host tool context, or None."""
        return self.tool_context

    def get_security_context(self) -> Optional[Dict[str, Any]]:
        """Return an opaque, read-only view of the active tenant context.

        Contains NO secret material — only the verified identity tag (`tenant_id`,
        `verified_by`, `expires_at`, `scopes`). Tools may use the tenant id for
        authorization decisions; the actual credential must come from
        ``env.secrets.resolve_for_mcp(...)`` inside the transport layer.
        """
        client = self.client
        if client is None:
            return None
        getter = getattr(client, "get_tenant_context", None)
        if callable(getter):
            try:
                ctx = getter()
                return ctx.to_opaque() if ctx is not None and hasattr(ctx, "to_opaque") else None
            except Exception:
                return None
        return None

    def set_custom(self, key: str, value: Any) -> None:
        """Attach an arbitrary host-app payload entry readable by tools."""
        self.custom[key] = value

    def get_custom(self, key: str, default: Any = None) -> Any:
        """Read a host-app payload entry with a defensive default."""
        return self.custom.get(key, default)


def build_env(client: Any = None, discussion: Any = None,
              tool_context: Any = None, custom: Optional[Dict[str, Any]] = None,
              security_profile: Optional[str] = None) -> Env:
    """
    Construct the unified tool runtime context. Guaranteed to return an Env
    instance (never None, never raises) even when no client is available.

    ``security_profile`` (the *name* of the personality's active security
    profile, never a secret value) is stored in the ``custom`` slot so the MCP
    binding can pick it up during transport auth resolution without requiring
    a second argument on ``execute_tool``.
    """
    custom_map: Dict[str, Any] = dict(custom) if custom else {}
    if security_profile:
        custom_map.setdefault("security_profile", security_profile)
    return Env(client=client, discussion=discussion, tool_context=tool_context, custom=custom_map)


class LollmsToolBinding(LollmsBaseBinding):
    """
    Abstract Base Class for LOLLMS Model Context Protocol (MCP) Bindings.
    """

    def __init__(self,
                 binding_name: str,
                 debug:Optional[bool] = False,
                 **kwargs
                 ):
        """
        Initialize the LollmsToolBinding.
        """
        super().__init__(binding_name=binding_name, debug=debug, **kwargs)
        self.settings = kwargs
        # ── Chat-spec memoization ────────────────────────────────────────
        # ``to_chat_tool_specs()`` is invoked on every prompt (once per
        # discussion turn by the chat mixin) to forward tool schemas to the
        # LLM backend. Re-serializing the JSON Schema → flat param list,
        # rebuilding the per-tool ``callable`` closure, and re-normalising
        # descriptions on every turn adds measurable latency *before* the
        # LLM ever sees the prompt (and LCP's underlying ``discover_tools``
        # may re-walk the tool folder each call). We memoize the produced
        # spec dict keyed by the tool-signature so subsequent calls in the
        # same conversation are O(1).
        self._chat_specs_cache: Optional[Dict[str, Dict[str, Any]]] = None
        self._chat_specs_signature: Optional[Tuple[Any, ...]] = None

    @staticmethod
    def _spec_cache_signature(raw_tools: List[Dict[str, Any]]) -> Tuple[Any, ...]:
        """Cheap structural signature of a raw tool list.

        Detects when the tool set has structurally changed (name, description,
        parameters, input_schema, output) so the memoized spec dict in
        :meth:`to_chat_tool_specs` can be reused across turns without
        re-translating JSON Schema, rebuilding closures, or re-hashing
        descriptions on every prompt.
        """
        signature: List[Any] = []
        for tool in raw_tools:
            if not isinstance(tool, dict):
                signature.append(repr(tool))
                continue
            signature.append((
                tool.get("name", ""),
                hash(tool.get("description", "")),
                repr(tool.get("parameters")),
                repr(tool.get("input_schema")),
                repr(tool.get("output")),
            ))
        return tuple(signature)

    def invalidate_chat_specs_cache(self) -> None:
        """Force the next :meth:`to_chat_tool_specs` call to rebuild specs.

        Subclasses (e.g. LCP) MUST call this after mounting or unmounting a
        tool library so the next prompt sees the new tool set instead of
        waiting for the structural-signature check to detect the change.
        """
        self._chat_specs_cache = None
        self._chat_specs_signature = None

    @abstractmethod
    def discover_tools(self, **kwargs) -> List[Dict[str, Any]]:
        """
        Discover available tools compliant with the MCP specification.
        Returns a list of raw tool definitions.
        """
        pass

    @abstractmethod
    def list_tools(self, **kwargs) -> List[Dict[str, Any]]:
        """
        Return a list of tools formatted for consumption by the discussion chat module.

        Each dictionary should contain at least:
            - "name": Unique tool identifier (string)
            - "description": Human‑readable description (string)
            - "parameters": List of parameter specifications, where each parameter is a dict with
                "name", "type", "description", "optional" (bool) and optionally "default".
            - "output": List of output field specifications (optional)

        The returned list can be a subset or a transformed view of the data produced by
        ``discover_tools``; its purpose is to provide a ready‑to‑use schema for the chat
        system.
        """
        pass

    @abstractmethod
    def execute_tool(self, tool_name: str, params: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Executes a tool on the underlying binding.

        Subclasses must override this in order to actually run tools. Base
        implementation raises so misuse is loud, not silently broken.
        """
        raise NotImplementedError(f"'{self.__class__.__name__}' does not implement execute_tool().")
    def to_chat_tool_specs(self, **discover_kwargs) -> Dict[str, Dict[str, Any]]:
        """
        Convert this binding's tools into the ``tools`` dict format expected by
        ``LollmsDiscussion.chat()``.

        Returns a dict keyed by tool name where every value is a spec dict
        compatible with the ``tools`` parameter of ``chat()``:

        .. code-block:: python

            {
                "alias::tool_name": {
                    "name":        "alias::tool_name",
                    "description": "...",
                    "parameters":  [{"name": "p", "type": "str", ...}, ...],
                    "output":      [],
                    "callable":    <bound execute function>,
                }
            }

        The ``callable`` is a closure over ``self.execute_tool`` so that the
        ``chat()`` agentic loop can call it transparently without knowing about
        the underlying binding.

        Raw MCP ``input_schema`` (JSON Schema) is translated to the flat
        parameter-list format used by ``chat()``.  If a tool already exposes
        the flat ``parameters`` list (e.g. ``local_mcp`` style), it is used
        as-is.
        """
        discover_kwargs.pop("force_refresh", None)
        raw_tools = self.discover_tools(force_refresh=False, **discover_kwargs)

        # Hot-path short-circuit: if the discovered tool set is structurally
        # unchanged since the last conversion, return the memoized spec dict.
        # This avoids JSON-Schema → param-list translation, closure rebuild,
        # and hash-per-description for every prompt in the same discussion.
        try:
            signature = self._spec_cache_signature(raw_tools)
        except Exception:
            signature = None
        if (
            signature is not None
            and self._chat_specs_cache is not None
            and signature == self._chat_specs_signature
        ):
            return self._chat_specs_cache

        specs: Dict[str, Dict[str, Any]] = {}

        for tool in raw_tools:
            name = tool.get("name", "")
            if not name:
                continue

            description = tool.get("description", f"Execute {name}")

            # ── Parameter list ────────────────────────────────────────────────
            # Two formats arrive here:
            #   A) flat list  – already in chat() format: list of {"name","type",...}
            #   B) input_schema – JSON Schema object (from MCP/OpenAPI style bindings)
            if "parameters" in tool and isinstance(tool["parameters"], list):
                # Format A – use as-is
                parameters = tool["parameters"]
            elif "input_schema" in tool and isinstance(tool["input_schema"], dict):
                # Format B – convert JSON Schema properties → flat list
                parameters = _json_schema_to_param_list(tool["input_schema"])
            else:
                parameters = []

            output = tool.get("output", [])

            # ── Callable closure ──────────────────────────────────────────────
            # Capture tool_name by value so the lambda is safe inside the loop.
            def _make_callable(tool_name: str) -> Callable[..., Dict[str, Any]]:
                def _call(**kwargs: Any) -> Dict[str, Any]:
                    try:
                        disc_inst = kwargs.get("discussion_instance")
                        host_tool_context = kwargs.get("tool_context")

                        # Strip host-injected handles so the clean parameters go to the tool
                        clean_params = {k: v for k, v in kwargs.items() if k not in ("discussion_instance", "lollms_client_instance", "tool_context", "env")}

                        # Build the unified runtime context once per call; always present.
                        # `security_profile` is threaded from the host's ToolContext
                        # (populated by the personality) — it is a NAME, never a secret.
                        env_obj = build_env(
                            client=kwargs.get("lollms_client_instance"),
                            discussion=disc_inst,
                            tool_context=host_tool_context,
                            security_profile=getattr(host_tool_context, "security_profile", None),
                        )
                        result = self.execute_tool(
                            tool_name,
                            clean_params,
                            env=env_obj
                        )
                        # Normalise: always return a dict
                        if not isinstance(result, dict):
                            result = {"output": result}
                        if "success" not in result:
                            result["success"] = "error" not in result or not result.get("error")
                        return result
                    except Exception as exc:
                        return {"error": str(exc), "success": False}
                return _call

            specs[name] = {
                "name":        name,
                "description": description,
                "parameters":  parameters,
                "output":      output,
                "callable":    _make_callable(name),
                # Keep raw metadata for introspection / show_tools
                "_source":     "personality_tools",
                "_binding":    self.binding_name,
                "_source_file": tool.get("_python_file_path") or tool.get("_source_file"),
                "_python_file_path": tool.get("_python_file_path"),
            }

        # Store for future turns; only reached on cache miss.
        if signature is not None:
            self._chat_specs_cache = specs
            self._chat_specs_signature = signature
        return specs

    # ------------------------------------------------------------------

    def get_binding_config(self) -> Dict[str, Any]:
        """
        Returns the configuration of the binding.
        """
        return self.settings

    def list_models(self) -> List[Any]:
        """
        For MCP, list_models returns an empty list as it primarily deals with tools.
        Or could be implemented to return available tools as models if desired.
        """
        return []
    
    def get_zoo(self) -> List[Dict[str, Any]]:
        """
        Returns a list of models available for download.
        each entry is a dict with:
        name, description, size, type, link
        """
        return []

    def download_from_zoo(self, index: int, progress_callback: Callable[[dict], None] = None) -> dict:
        """
        Downloads a model from the zoo using its index.
        """
        return {"status": False, "message": "Not implemented"}


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

class LollmsCompositeToolBinding(LollmsToolBinding):
    """Fans tool discovery and execution across several child bindings.

    Composed when a personality manages more than one tool surface (for example
    an LCP toolset plus an MCP binding for the handbag's ``mcp/`` servers). The
    composite is transparent: :meth:`discover_tools` merges every child's
    discovered tools, and :meth:`execute_tool` routes each call to the child
    whose tool-name set matches.

    Discovery failures in one child never abort the others — the composite is
    fail-soft by design, exactly like the LCP loader.
    """

    def __init__(self, bindings: Optional[List[Any]] = None, **kwargs: Any):
        super().__init__(binding_name="composite", **kwargs)
        #: Children to delegate to. Order matters: the first child that
        #: declares a given tool name wins.
        self._bindings: List[Any] = [b for b in (bindings or []) if b is not None]

    def add_binding(self, binding: Any) -> None:
        """Append a child binding (no-op for ``None``)."""
        if binding is not None and binding not in self._bindings:
            self._bindings.append(binding)
            try:
                self.invalidate_chat_specs_cache()
            except Exception:
                pass

    def children(self) -> List[Any]:
        """Return the list of child bindings (ordered)."""
        return list(self._bindings)

    def discover_tools(self, specific_tool_names: Optional[List[str]] = None, **kwargs: Any) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        seen: set = set()
        for child in self._bindings:
            try:
                tools = child.discover_tools(**kwargs) or []
            except Exception as exc:
                ASCIIColors.warning(
                    f"[composite] child '{getattr(child, 'binding_name', '?')}' "
                    f"discover_tools failed: {exc}"
                )
                continue
            for tool in tools:
                name = (tool or {}).get("name")
                if not name or name in seen:
                    continue
                seen.add(name)
                merged.append(tool)
        if specific_tool_names:
            return [t for t in merged if t.get("name") in specific_tool_names]
        return merged

    def list_tools(self, **kwargs: Any) -> List[Dict[str, Any]]:
        return self.discover_tools(**kwargs)

    def execute_tool(self, tool_name: str, params: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        for child in self._bindings:
            try:
                known = {t.get("name") for t in (child.discover_tools() or [])}
            except Exception:
                known = set()
            if tool_name in known:
                return child.execute_tool(tool_name, params, **kwargs)
        return {"success": False, "error": f"Unknown composite tool: '{tool_name}'."}

    def drop_auth_scope(self, scope_prefix: str) -> int:
        """Propagate a credential invalidation to every child that supports it."""
        touched = 0
        for child in self._bindings:
            fn = getattr(child, "drop_auth_scope", None)
            if callable(fn):
                try:
                    touched += int(fn(scope_prefix) or 0)
                except Exception:
                    pass
        return touched

    def set_ambient_identity(self, **kwargs: Any) -> None:
        """Forward the discovery-time identity to every child that supports it.

        The personality calls this when it attaches a binding or changes
        security profile; MCPBinding uses the ambient identity during tool
        discovery, which runs before any per-call ``env`` exists.
        """
        for child in self._bindings:
            fn = getattr(child, "set_ambient_identity", None)
            if callable(fn):
                try:
                    fn(**kwargs)
                except Exception:
                    pass

    def close(self) -> None:
        """Close every child binding that exposes a ``close()`` method."""
        for child in self._bindings:
            fn = getattr(child, "close", None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass


def _json_schema_to_param_list(schema: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Convert a JSON Schema ``object`` definition into the flat parameter list
    used by ``chat()``.

    Handles ``properties``, ``required``, ``description``, ``default``, and
    ``enum`` fields.  Nested objects are represented as ``type: object`` with
    no further recursion (the LLM receives the full schema in the description).
    """
    properties: Dict[str, Any] = schema.get("properties", {})
    required_set = set(schema.get("required", []))
    params: List[Dict[str, Any]] = []

    _JSON_TO_PYTHON: Dict[str, str] = {
        "string":  "str",
        "integer": "int",
        "number":  "float",
        "boolean": "bool",
        "array":   "list",
        "object":  "dict",
        "null":    "None",
    }

    for prop_name, prop_schema in properties.items():
        raw_type = prop_schema.get("type", "any")
        # Handle {"type": ["string", "null"]} union style
        if isinstance(raw_type, list):
            non_null = [t for t in raw_type if t != "null"]
            raw_type = non_null[0] if non_null else "any"

        py_type  = _JSON_TO_PYTHON.get(raw_type, raw_type)
        is_optional = prop_name not in required_set

        desc_parts = []
        if prop_schema.get("description"):
            desc_parts.append(prop_schema["description"])
        if prop_schema.get("enum"):
            desc_parts.append(f"Allowed values: {prop_schema['enum']}")

        entry: Dict[str, Any] = {
            "name":        prop_name,
            "type":        py_type,
            "description": " ".join(desc_parts),
            "optional":    is_optional,
        }
        if "default" in prop_schema:
            entry["default"] = prop_schema["default"]

        params.append(entry)

    return params


class LollmsTOOLBindingManager:
    """
    Manages discovery and instantiation of MCP bindings.
    """

    def __init__(self, tools_bindings_dir: Union[str, Path] = Path(__file__).parent / "tools_bindings"):
        """
        Initialize the LollmsTOOLBindingManager.
        """
        self.tools_bindings_dir = Path(tools_bindings_dir)
        if not self.tools_bindings_dir.is_absolute():
            self.tools_bindings_dir = (Path(__file__).parent / tools_bindings_dir).resolve()

        self.available_bindings: Dict[str, type[LollmsToolBinding]] = {}


    def _load_binding_class(self, binding_name: str) -> Optional[type[LollmsToolBinding]]:
        """
        Dynamically load a specific MCP binding class.
        """
        binding_dir = self.tools_bindings_dir / binding_name
        if binding_dir.is_dir():
            init_file_path = binding_dir / "__init__.py"
            if init_file_path.exists():
                try:
                    module_spec = importlib.util.spec_from_file_location(
                        f"lollms_client.tools_bindings.{binding_name}",
                        str(init_file_path)
                    )
                    if module_spec and module_spec.loader:
                        module = importlib.util.module_from_spec(module_spec)
                        module_spec.loader.exec_module(module)
                        
                        if not hasattr(module, 'BindingName'):
                            ASCIIColors.warning(f"Binding '{binding_name}' __init__.py does not define BindingName variable.")
                            return None
                            
                        binding_class_name = module.BindingName
                        if not hasattr(module, binding_class_name):
                            ASCIIColors.warning(f"Binding '{binding_name}' __init__.py defines BindingName='{binding_class_name}', but class not found.")
                            return None

                        binding_class = getattr(module, binding_class_name)
                        if not issubclass(binding_class, LollmsToolBinding):
                             ASCIIColors.warning(f"Class {binding_class_name} in {binding_name} is not a subclass of LollmsToolBinding.")
                             return None
                        return binding_class
                    else:
                        ASCIIColors.warning(f"Could not create module spec for MCP binding '{binding_name}'.")
                except Exception as e:
                    ASCIIColors.error(f"Failed to load MCP binding '{binding_name}': {e}")
                    trace_exception(e)
        return None

    def create_binding(self,
                       binding_name: str,
                       **kwargs
                       ) -> Optional[LollmsToolBinding]:
        """
        Create an instance of a specific MCP binding.
        """
        if binding_name not in self.available_bindings:
            binding_class = self._load_binding_class(binding_name)
            if binding_class:
                self.available_bindings[binding_name] = binding_class
            else:
                ASCIIColors.error(f"TOOLS binding '{binding_name}' class not found or failed to load.")
                return None
        
        binding_class_to_instantiate = self.available_bindings.get(binding_name)
        if binding_class_to_instantiate:
            try:
                return binding_class_to_instantiate(
                    **kwargs
                )
            except Exception as e:
                ASCIIColors.error(f"Failed to instantiate MCP binding '{binding_name}': {e}")
                trace_exception(e)
                return None
        return None


    def get_available_bindings(self) -> List[str]:
        """
        Return list of available MCP binding names.
        """
        available = []
        if self.tools_bindings_dir.is_dir():
            for item in self.tools_bindings_dir.iterdir():
                if item.is_dir() and (item / "__init__.py").exists():
                    available.append(item.name)
        return available

    def get_binding_description(self, binding_name: str) -> Optional[Dict[str, Any]]:
        """
        Loads and returns the content of the description.yaml file for a given binding.
        """
        binding_dir = self.tools_bindings_dir / binding_name
        description_file = binding_dir / "description.yaml"

        if not description_file.exists():
            ASCIIColors.warning(f"No description.yaml found for MCP binding '{binding_name}'.")
            return None

        try:
            with open(description_file, 'r', encoding='utf-8') as f:
                description = yaml.safe_load(f)
            return description
        except yaml.YAMLError as e:
            ASCIIColors.error(f"Error parsing description.yaml for MCP binding '{binding_name}': {e}")
            trace_exception(e)
            return None
        except Exception as e:
            ASCIIColors.error(f"Error reading description.yaml for MCP binding '{binding_name}': {e}")
            trace_exception(e)
            return None

def list_binding_models(tools_binding_name: str, tools_binding_config: Optional[Dict[str, any]]|None = None, tools_bindings_dir: str|Path = Path(__file__).parent / "tools_bindings") -> List[Dict]:
    """
    Lists all available models/tools for a specific binding.
    """
    binding = LollmsTOOLBindingManager(tools_bindings_dir).create_binding(
        binding_name=tools_binding_name,
        **{
            k: v
            for k, v in (tools_binding_config or {}).items()
            if k != "binding_name"
        }
    )

    return binding.discover_tools() if binding else []
