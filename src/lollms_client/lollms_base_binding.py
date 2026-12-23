from abc import ABC, abstractmethod
from typing import Optional, Dict, List, Any, Union
from pathlib import Path
import os
import yaml
import inspect
from ascii_colors import ASCIIColors

from lollms_client.lollms_paths import get_data_folder as _resolve_default_data_folder
from lollms_client.lollms_resource_manager import (
    get_resource_manager,
    ResourceFootprint,
    PRIORITY_CRITICAL,
    PRIORITY_NORMAL,
)

class LollmsBaseBinding(ABC):
    """
    Base class for all LOLLMS bindings (LLM, TTI, TTS, STT, TTM, TTV, MCP).
    Enforces a unified initialization, resource lifecycle management, and
    strict separation between the system configuration directory (~/.lollms_client)
    and the project workspace.
    """
    def __init__(self, binding_name: str, debug: Optional[bool] = False, **kwargs):
        """
        Initialize the binding.
        
        Args:
            binding_name (str): The name of the binding.
            debug (Optional[bool]): Enable debug logging.
            **kwargs: Configuration parameters passed from the manager/app.
        """
        self.binding_name = binding_name
        self.debug = debug
        self.config = kwargs
        self._last_error: Optional[str] = None

        # 📂 Client-wide data folder. Resolved via the centralized policy in
        # ``lollms_paths``: the app-provided kwarg wins, then the permanent
        # ``$LOLLMS_DATA_FOLDER`` env override, then the shared default
        # ``~/.lollms/data``. This keeps storage on a machine-wide, user-scoped
        # location so apps do not depend on where the code tree lives.
        _data_kwarg = kwargs.get("lollms_data_folder")
        try:
            self.lollms_data_folder = _resolve_default_data_folder(_data_kwarg)
        except (TypeError, ValueError, OSError):
            # Absolute last-resort fallback: never let path resolution crash init.
            self.lollms_data_folder = (Path.home() / ".lollms" / "data").resolve()
            try:
                self.lollms_data_folder.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

        # Optional override for bindings root/cwd. If not provided, defaults to Path(".") (current directory)
        base_override = (
            kwargs.get("system_dir")
            or kwargs.get("lollms_path")
            or kwargs.get("bindings_path")
            or kwargs.get("cwd")
            or os.getenv("LOLLMS_SYSTEM_PATH")
        )
        if base_override:
            self.system_dir = Path(base_override).expanduser().resolve()
            self.system_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.system_dir = Path(".").resolve()

        self.binding_dir = self._get_binding_dir()
        self.description = self._load_description()

        # 🤝 Opt-in participation in the process-wide resource coordinator.
        # Every binding inherits a generic, defensible resource contract
        # (priority/footprint/release) so the ResourceManager can reason about
        # it. Remote bindings self-report as not-local and are never touched.
        try:
            manager = get_resource_manager()
            # Bind the cross-process registry to the SAME shared data folder every
            # worker resolves, so multi-process apps (e.g. uvicorn --workers N)
            # can see and evict each other's resident models.
            manager.bind_shared_folder(self.lollms_data_folder)
            manager.register(self.binding_name, self)
        except Exception:  # coordination is best-effort; never block init
            pass

    @staticmethod
    def get_system_dir() -> Path:
        """
        Returns the root system directory for LOLLMS shared resources (binaries, models, caches).
        Defaults to ~/.lollms_client (or overridden via LOLLMS_SYSTEM_PATH environment variable).
        """
        env_path = os.getenv("LOLLMS_SYSTEM_PATH")
        if env_path:
            p = Path(env_path).expanduser().resolve()
        else:
            p = (Path.home() / ".lollms_client").resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def resolve_system_path(self, relative_or_absolute_path: Union[str, Path]) -> Path:
        """
        Resolves a path relative to self.system_dir (which defaults to current working directory,
        or an explicit override when provided).
        """
        p = Path(relative_or_absolute_path).expanduser()
        if p.is_absolute():
            return p.resolve()
        return (self.system_dir / p).resolve()

    def get_data_folder(self) -> Path:
        """Returns the client-wide data folder forwarded to this binding."""
        return self.lollms_data_folder

    def resolve_data_path(self, *parts: Union[str, Path]) -> Path:
        """Resolves a path under the client-wide data folder (created lazily)."""
        return self.lollms_data_folder.joinpath(*parts).resolve()
        
    def _get_binding_dir(self) -> Path:
        """
        Locates the directory of the concrete binding class.
        """
        try:
            return Path(inspect.getfile(self.__class__)).parent
        except Exception:
            return Path(".")

    def _load_description(self) -> Dict:
        """
        Loads the description.yaml file from the binding directory.
        """
        desc_file = self.binding_dir / "description.yaml"
        if desc_file.exists():
            try:
                with open(desc_file, 'r', encoding='utf-8') as f:
                    return yaml.safe_load(f)
            except Exception as e:
                ASCIIColors.error(f"Failed to load description.yaml for {self.binding_name}: {e}")
        return {}

    def get_command_help(self, command_name: Optional[str] = None,
                         scope: str = "binding") -> Union[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Return UI-ready help metadata for this binding's ``description.yaml`` commands.

        The ``commands`` block of a binding's ``description.yaml`` already
        declares, per command: ``name``, ``title``, ``description``,
        ``parameters`` (each with ``name``/``type``/``description``/``mandatory``/
        ``default``/``options``), optional ``output`` and ``callback`` schemas,
        and ready-made ``templates``. This method normalizes that raw YAML into a
        stable, self-describing structure so the UI can render a command list,
        a detail/help panel, and one-click templates **without** hard-coding any
        binding-specific knowledge.

        Args:
            command_name: When given, return only that command's help dict (or
                ``None`` if unknown). When omitted, return a list with every
                command's help dict.

        Returns:
            A list of command-help dicts (or a single dict / ``None``). Each dict
            contains:
              - ``name``: command id (used to invoke it)
              - ``title``: short human label (falls back to ``name``)
              - ``description``: help text (may be empty)
              - ``parameters``: list of parameter-help dicts, each with
                ``name``/``type``/``description``/``mandatory``/``default``/
                ``options``
              - ``output``: optional list of output-field descriptions
              - ``callback``: optional list of streaming-callback field descriptions
              - ``templates``: optional list of ``{name, description, size, parameters}``
              - ``co_commands``: optional list of helpers that generate text shown
                BEFORE the command runs (static str, callable, or
                ``{title, method, text?, args?}``; e.g. ``list_voices``); a
                parameter may also carry ``options_from`` = a binding method name
                whose return value builds its select menu dynamically
              - ``scope``: ``"binding"`` (this block) or ``"profile"`` (when
                called through ``get_profile_command_help``)
              - ``interactive``: whether optional params are deferred to a
                mid-run ``request_input`` prompt
              - ``invocable``: whether the binding actually exposes the command as
                a callable method (helps the UI gray out declared-but-missing ones)

            A parameter entry additionally carries ``options_from``,
            ``default_from``, ``show_if``, ``widget`` and ``is_secret`` — see
            ``lollms_command_schema.normalize_parameter``.
        """
        from lollms_client.lollms_command_schema import (
            normalize_command,
            is_invocable,
            SCOPE_BINDING,
            SCOPE_PROFILE,
        )

        # Scope selects which declared block is read: binding ``commands:``
        # (default, backward compatible) or ``profile_commands:``.
        if scope == SCOPE_PROFILE:
            raw_commands = (self.description or {}).get("profile_commands")
            eff_scope = SCOPE_PROFILE
        else:
            raw_commands = (self.description or {}).get("commands")
            eff_scope = SCOPE_BINDING
        if not isinstance(raw_commands, list):
            return None if command_name else []

        def _norm(cmd: Dict[str, Any]) -> Dict[str, Any]:
            name = str((cmd or {}).get("name", "") or "")
            return normalize_command(cmd, scope=eff_scope, invocable=is_invocable(self, name))

        if command_name:
            match = next((c for c in raw_commands if (c or {}).get("name") == command_name), None)
            return _norm(match) if match is not None else None

        return [_norm(c) for c in raw_commands]

    def get_profile_command_help(self, command_name: Optional[str] = None) -> Union[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Return UI-ready help metadata for this binding's ``profile_commands``.

        Profile commands operate on a specific model profile and are invoked as
        ``binding.<name>(profile=<profile dict>, **params)``. Each returned dict
        carries ``scope="profile"`` and has the same shape as a binding command.
        """
        return self.get_command_help(command_name=command_name, scope="profile")

    # ── Resource Management Contract ──────────────────────────────────────────

    def is_local(self) -> bool:
        """
        Indicates whether this binding runs locally on the host machine and consumes
        local RAM/VRAM resources. Remote/API bindings (e.g., OpenAI, Claude, Groq)
        return False. Local server/in-process bindings (e.g., llama_cpp_server, diffusers, whisper)
        return True.
        """
        return False

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        """
        Checks if the specified model (or active model) is currently loaded in memory/VRAM.
        For remote bindings, returns True (always available).
        For local bindings, returns True only if actively loaded and ready for inference.
        """
        return True if not self.is_local() else False

    def load_model(self, model_name: Optional[str] = None) -> bool:
        """
        Loads the specified model into memory/VRAM.
        Returns True on success, False if loading failed (e.g. out of VRAM/RAM or file missing).
        """
        return True

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        """
        Unloads the specified model (or all models) from memory/VRAM.
        Default base/remote implementation simulates freeing 0 bytes.
        """
        target = model_name or getattr(self, "model_name", "unknown")
        ASCIIColors.info(f"[{self.binding_name}] Simulating model unload for remote/unsupported binding. Liberated model '{target}' with 0 bytes.")
        return True

    def get_loaded_models(self) -> List[str]:
        """
        Returns the list of model identifiers currently occupying local memory/VRAM.
        Remote bindings return an empty list.
        """
        return []

    def has_active_resources(self) -> bool:
        """
        Checks if this binding is currently holding local memory/VRAM/process resources.
        """
        if not self.is_local():
            return False
        return bool(self.get_loaded_models())

    # ── Resource Coordination Contract (ResourceManager) ──────────────────────

    def resource_priority(self) -> int:
        """
        Returns this binding's keep-priority for the ResourceManager.

        The LLM family (the most frequently used modality) is ``PRIORITY_CRITICAL``
        and is therefore never auto-released to make room for a lower-tier
        modality. Every other local modality (STT/TTS/TTI/TTV) is
        ``PRIORITY_NORMAL``. Remote bindings are ``PRIORITY_LOW`` (they hold no
        local memory anyway).
        """
        if not self.is_local():
            return PRIORITY_NORMAL
        # LLM bindings live under ``llm_bindings`` and are the critical tier.
        try:
            parts = {p.lower() for p in self.binding_dir.parts}
        except Exception:
            parts = set()
        if "llm_bindings" in parts:
            return PRIORITY_CRITICAL
        return PRIORITY_NORMAL

    def resource_footprint(self) -> "ResourceFootprint":
        """
        Reports a coarse, best-effort resource footprint for coordination.

        Registration-safety contract (IMPORTANT):
            ``LollmsBaseBinding.__init__`` calls ``manager.register(self)`` BEFORE
            a subclass's own ``__init__`` body runs. ``register()`` synchronously
            queries this method to publish an initial registry entry. Therefore
            this method MUST be side-effect free and MUST NOT call methods that
            touch the network or read subclass attributes that are only
            assigned later in the subclass ``__init__``.

            Concretely: NEVER call ``self.ps()`` here. Many remote bindings
            implement ``ps()`` by hitting ``list_models()`` over HTTP (e.g.
            ``LollmsBinding.ps`` → ``list_models`` → ``_ensure_client`` →
            ``_init_client``), which needs attributes like
            ``open_ai_host_address`` / ``service_key`` that do not exist yet
            during base-class registration. That re-entrancy previously raised
            ``AttributeError: 'LollmsBinding' object has no attribute
            'open_ai_host_address'`` at server startup.

        Footprint is derived exclusively from in-memory lifecycle state
        (``is_model_loaded`` / ``get_loaded_models``). Bindings that can report a
        precise device/size should OVERRIDE this method with a cheap, I/O-free
        implementation (in-memory attribute reads only).
        """
        try:
            loaded = bool(self.is_model_loaded())
        except Exception:
            loaded = False

        # Derive device purely from already-loaded in-memory model records —
        # never from ``ps()`` (which may perform network I/O for remote
        # bindings). ``get_loaded_models`` is expected to be a cheap in-memory
        # read; guard it defensively so a not-yet-initialised subclass cannot
        # break registration.
        device = "unknown"
        if loaded:
            try:
                records = self.get_loaded_models()
            except Exception:
                records = None
            if isinstance(records, (list, tuple)):
                for entry in records:
                    if isinstance(entry, dict) and entry.get("is_loaded"):
                        device = str(entry.get("device", "unknown"))
                        break

        return ResourceFootprint(device=device, estimated_bytes=0, loaded=loaded)

    def release_resources(self) -> bool:
        """
        Frees this binding's resident model(s) to relieve memory pressure.

        Generic implementation delegates to :meth:`unload_model`. Bindings that
        can unload more cheaply (e.g. a warm daemon ``/unload`` without a full
        restart) should override this.
        """
        try:
            if not self.has_active_resources():
                return False
            return bool(self.unload_model())
        except Exception:
            return False

    def request_capacity(self, needed_bytes: int = 0) -> bool:
        """
        Asks the ResourceManager to free memory from idle lower/equal-priority
        holders before this binding loads a model.

        The critical LLM tier is protected: when a normal-tier modality calls
        this, idle LLM holders are never evicted. When an LLM binding calls it,
        idle lower-tier modality holders (STT/TTS/TTI) may be reclaimed.
        """
        try:
            return get_resource_manager().ensure_capacity(
                self.binding_name, needed_bytes=needed_bytes
            )
        except Exception:
            return False

    def mark_resource_used(self) -> None:
        """Records that this binding was just used (refreshes its idle timer)."""
        try:
            get_resource_manager().mark_used(self.binding_name)
        except Exception:
            pass

    def resource_port(self) -> Optional[int]:
        """
        Returns the loopback port of this binding's shared daemon, if any.

        Used for cross-process eviction: another worker process can POST to the
        daemon's unload endpoint to reclaim its VRAM. Returns ``None`` for
        bindings that have no HTTP daemon (in-process or remote).
        """
        return None

    def resource_unload_endpoint(self) -> Optional[str]:
        """
        Returns the HTTP path that unloads this binding's resident model.

        Defaults to ``None`` (no cross-process unload possible). Daemon bindings
        override this with the exact endpoint their server exposes.
        """
        return None

    def get_last_error(self) -> Optional[str]:
        """
        Returns the last error message encountered during model loading or inference.
        """
        return self._last_error

    @abstractmethod
    def list_models(self) -> List[Any]:
        """
        List available models or resources provided by this binding.
        Must be implemented by all bindings.
        """
        pass

    def ps(self) -> List[Dict[str, Any]]:
        """
        Verify resources or processes associated with this binding.
        Returns a list of status information. Default remote/API simulation.
        """
        target = getattr(self, "model_name", "unknown")
        return [{
            "model_name": target,
            "is_loaded": True,
            "device": "cloud/api" if not self.is_local() else "local",
            "vram_size": 0,
            "gpu_usage_percent": 0.0,
            "cpu_usage_percent": 0.0,
            "ref_count": 1,
            "status": "active"
        }]

    def get_server_logs(self) -> str:
        """
        This method returns the logs for bindings that spin out a background server.
        """
        return ""