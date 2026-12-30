# lollms_client/lollms_core.py
# author: ParisNeo
# description: LollmsClient definition file
import requests
import json
import re
import base64
import os
import numpy as np
import uuid
import hashlib
import time
import warnings
from pathlib import Path
from enum import Enum
from typing import List, Optional, Callable, Union, Dict, Any, Tuple, cast
from dataclasses import dataclass, field
import urllib3
import ascii_colors as logging  # type: ignore[import-untyped]  # pyright: ignore[reportMissingImports]
from ascii_colors import ASCIIColors, trace_exception  # type: ignore[import-untyped]  # pyright: ignore[reportMissingImports]

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings("ignore", message="Unverified HTTPS request is being made")
logging.getLogger("urllib3").setLevel(logging.ERROR)
from lollms_client.lollms_types import MSG_TYPE, ELF_COMPLETION_FORMAT
from lollms_client.lollms_utilities import robust_json_parser, build_image_dicts, dict_to_markdown
from lollms_client.lollms_text_processing import repair_llm_json
from lollms_client.lollms_tool_call_format import (
    parse_tool_call_text,
    render_tool_call_syntax_example,
)
from lollms_client.lollms_llm_binding import LollmsLLMBinding, LollmsLLMBindingManager
from lollms_client.lollms_tts_binding import LollmsTTSBinding, LollmsTTSBindingManager
from lollms_client.lollms_tti_binding import LollmsTTIBinding, LollmsTTIBindingManager
from lollms_client.lollms_stt_binding import LollmsSTTBinding, LollmsSTTBindingManager
from lollms_client.lollms_ttv_binding import LollmsTTVBinding, LollmsTTVBindingManager
from lollms_client.lollms_ttm_binding import LollmsTTMBinding, LollmsTTMBindingManager
from lollms_client.lollms_tools_binding import LollmsToolBinding, LollmsTOOLBindingManager
from lollms_client.lollms_connection_binding import LollmsConnectionBinding, LollmsConnectionBindingManager
try:
    from lollms_client.lollms_rag_binding import LollmsRAGBinding, LollmsRAGBindingManager
except ImportError:
    LollmsRAGBinding = None  # type: ignore[assignment, misc]
    LollmsRAGBindingManager = None  # type: ignore[assignment, misc]
from lollms_client.lollms_personality.lollms_personality import ToolsManager
from lollms_client.lollms_base_binding import LollmsBaseBinding

from lollms_client.lollms_discussion import LollmsDiscussion

_DEFAULT_EFFORTS = ("low", "medium", "high")
_EFFORT_OFF_TOKENS = {"", "none", "off", "disabled", "false", "0", "no"}


def _normalize_effort_list(value) -> List[str]:
    """Accepts None, a comma-separated string, or a list. Returns a clean list."""
    if value is None:
        return list(_DEFAULT_EFFORTS)
    if isinstance(value, str):
        value = value.split(",")
    out: List[str] = []
    for item in value:
        s = str(item).strip().lower()
        if s and s not in _EFFORT_OFF_TOKENS and s not in out:
            out.append(s)
    return out or list(_DEFAULT_EFFORTS)


@dataclass
class LollmsBindingProfile:
    """
    Declarative profile for a modality binding engine/server (Connection Layer).
    Defines the backend connection (e.g., host, api_key, binding library).
    """
    name: str
    binding_name: str
    binding_config: Dict[str, Any] = field(default_factory=dict)
    is_default: bool = False
    video_enabled: bool = False
    image_token_cost: int = 256
    thinking_enabled: bool = False
    supported_reasoning_efforts: Optional[List[str]] = None
    default_reasoning_effort: Optional[str] = None
    native_tools_enabled: bool = False

    def __post_init__(self):
        self.supported_reasoning_efforts = _normalize_effort_list(
            getattr(self, "supported_reasoning_efforts", None)
        )
        if self.default_reasoning_effort:
            self.default_reasoning_effort = str(self.default_reasoning_effort).strip().lower()
        if not self.thinking_enabled:
            self.default_reasoning_effort = None
            
            
@dataclass
class LollmsModelProfile:
    """
    Declarative profile for a specific model (Execution Layer).
    References a binding profile and defines model-specific execution parameters.
    """
    name: str
    binding_profile_name: str
    model_name: Optional[str] = None
    is_default: bool = False
    vision_enabled: bool = False
    forced_context_size: Optional[int] = None
    routing_config: Optional[Dict[str, Any]] = None
    glm_image_embedding: bool = False
    supported_reasoning_efforts: Optional[List[str]] = None
    video_enabled: bool = False
    image_token_cost: int = 256
    thinking_enabled: bool = False
    default_reasoning_effort: Optional[str] = None
    native_tools_enabled: bool = False
    send_thinking_parameter: Optional[bool] = None
    thinking_effort_keyword: Optional[str] = None

    def __post_init__(self):
        self.supported_reasoning_efforts = _normalize_effort_list(
            getattr(self, "supported_reasoning_efforts", None)
        )
        if self.default_reasoning_effort:
            self.default_reasoning_effort = str(self.default_reasoning_effort).strip().lower()
        if not self.thinking_enabled:
            # Capability is declared but inert when is off.
            self.default_reasoning_effort = None
        if self.send_thinking_parameter is not None and isinstance(
            self.send_thinking_parameter, str
        ):
            self.send_thinking_parameter = (
                self.send_thinking_parameter.lower().strip()
                not in ("false", "0", "no", "off", "")
            )


class LollmsClient():
    """
    Core client class for interacting with LOLLMS services, including LLM, TTS, TTI, STT, TTV, and TTM.
    Provides a unified interface to manage and use different bindings for various modalities.
    """
    def __init__(self,
        # Optional Modality Binding Names
        llm_binding_name: Optional[str] = None,
        tts_binding_name: Optional[str] = None,
        tti_binding_name: Optional[str] = None,
        stt_binding_name: Optional[str] = None,
        ttv_binding_name: Optional[str] = None,
        ttm_binding_name: Optional[str] = None,
        tools_binding_name: Optional[str] = None,
        connection_binding_name: Optional[str] = None,
        rag_binding_name: Optional[str] = None,
        secret_binding_name: Optional[str] = None,

        # Modality Binding Directories
        llm_bindings_dir: Path = Path(__file__).parent / "llm_bindings",
        tts_bindings_dir: Path = Path(__file__).parent / "tts_bindings",
        tti_bindings_dir: Path = Path(__file__).parent / "tti_bindings",
        stt_bindings_dir: Path = Path(__file__).parent / "stt_bindings",
        ttv_bindings_dir: Path = Path(__file__).parent / "ttv_bindings",
        ttm_bindings_dir: Path = Path(__file__).parent / "ttm_bindings",
        tools_bindings_dir: Path = Path(__file__).parent / "tools_bindings",
        connection_bindings_dir: Path = Path(__file__).parent / "connection_bindings",
        rag_bindings_dir: Path = Path(__file__).parent / "rag_bindings",
        secret_bindings_dir: Path = Path(__file__).parent / "secret_bindings",

        # Configurations
        llm_binding_config: Optional[Dict[str, Any]] = None,
        tts_binding_config: Optional[Dict[str, Any]] = None,
        tti_binding_config: Optional[Dict[str, Any]] = None,
        stt_binding_config: Optional[Dict[str, Any]] = None,
        ttv_binding_config: Optional[Dict[str, Any]] = None,
        ttm_binding_config: Optional[Dict[str, Any]] = None,
        tools_binding_config: Optional[Dict[str, Any]] = None,
        connection_binding_config: Optional[Dict[str, Any]] = None,
        rag_binding_config: Optional[Dict[str, Any]] = None,
        secret_binding_config: Optional[Dict[str, Any]] = None,
        user_name ="user",
        ai_name = "assistant",
        callback: Optional[Callable[[str, MSG_TYPE, Optional[Dict]], bool]] = None,

        # 📂 Root data folder forwarded to every binding instance.
        # Defaults to <package_dir>/data so apps have a stable, discoverable
        # place to store models, caches, venvs and databases. Users may point
        # this to another disk when the code volume is small.
        lollms_data_folder: Optional[Union[str, Path]] = None,

        debug: Optional[bool] = True,
        cooperative_vram_management: Optional[bool] = False,

        # 🧠 Modern Lazy Profiles (Universal across all modalities)
        llm_binding_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsBindingProfile']]] = None,
        tti_binding_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsBindingProfile']]] = None,
        tts_binding_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsBindingProfile']]] = None,
        stt_binding_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsBindingProfile']]] = None,
        ttv_binding_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsBindingProfile']]] = None,
        ttm_binding_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsBindingProfile']]] = None,
        connection_binding_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsBindingProfile']]] = None,
        rag_binding_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsBindingProfile']]] = None,
        tools_binding_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsBindingProfile']]] = None,
        secret_binding_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsBindingProfile']]] = None,

        llm_model_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsModelProfile']]] = None,
        tti_model_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsModelProfile']]] = None,
        tts_model_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsModelProfile']]] = None,
        stt_model_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsModelProfile']]] = None,
        ttv_model_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsModelProfile']]] = None,
        ttm_model_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsModelProfile']]] = None,
        connection_model_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsModelProfile']]] = None,
        rag_model_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsModelProfile']]] = None,
        tools_model_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsModelProfile']]] = None,
        secret_model_profiles: Optional[Dict[str, Union[Dict[str, Any], 'LollmsModelProfile']]] = None,

        # Modalities whose default model should NOT be instantiated eagerly at
        # construction (lazy-mounted on first use). ``None`` ⇒ legacy behavior
        # (eagerly instantiate every modality's default). GUI apps pass the
        # non-LLM modalities here to keep client construction fast at project open.
        lazy_modalities: Optional[set] = None,

        **kwargs
        ):
        """
        Initialize the LollmsClient with LLM and optional modality bindings.

        This client implements a strict, decoupled, lazy-loaded Two-Tier Profile Architecture:

        1. Connection Layer (`*_binding_profiles`): Defines the backend engine/server configuration
           (e.g., host address, API keys, binding library name). Declared once per server.
        2. Execution Layer (`*_model_profiles`): Defines specific models, routing rules, and vision flags.
           References a binding profile via `binding_profile_name`.

        Only the model profile marked as `is_default=True` is eagerly instantiated at startup.
        All other models are instantiated lazily on-demand when switched to, preserving RAM and VRAM.

        Backward Compatibility:
        - Legacy parameters like `llm_binding_name` and `llm_binding_config` are automatically
          registered as the `"master"` binding and model profiles.
        - The legacy `extra_llms` kwarg is mapped into the new two-tier system automatically.
        """

        self.debug = debug

        system_dir_arg = kwargs.get("system_dir") or kwargs.get("lollms_system_path") or kwargs.get("cwd")
        if system_dir_arg:
            self.system_dir = Path(system_dir_arg).expanduser().resolve()
            self.system_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.system_dir = None

        # 📂 Resolve and materialize the client-wide data folder.
        if lollms_data_folder:
            self.lollms_data_folder = Path(lollms_data_folder).expanduser().resolve()
        else:
            self.lollms_data_folder = (Path(__file__).parent / "data").resolve()
        try:
            self.lollms_data_folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            ASCIIColors.warning(
                f"[LollmsClient] Could not create data folder '{self.lollms_data_folder}': {exc}"
            )

        self.cooperative_vram_management = cooperative_vram_management
        if callback: callback("🚀 Initializing **Lollms Client**...", MSG_TYPE.MSG_TYPE_INIT_PROGRESS, {})

        self.llm_binding_manager = LollmsLLMBindingManager(llm_bindings_dir)
        self.tts_binding_manager = LollmsTTSBindingManager(tts_bindings_dir)
        self.tti_binding_manager = LollmsTTIBindingManager(tti_bindings_dir)
        self.stt_binding_manager = LollmsSTTBindingManager(stt_bindings_dir)
        self.ttv_binding_manager = LollmsTTVBindingManager(ttv_bindings_dir)
        self.ttm_binding_manager = LollmsTTMBindingManager(ttm_bindings_dir)
        self.tools_binding_manager = LollmsTOOLBindingManager(tools_bindings_dir)
        self.connection_binding_manager = LollmsConnectionBindingManager(connection_bindings_dir)
        self.rag_binding_manager = LollmsRAGBindingManager(rag_bindings_dir) if LollmsRAGBindingManager else None
        # Secret-binding manager (a family like every other; lazy — the package
        # may be absent on a stripped install, so import defensively).
        try:
            from lollms_client.secret_bindings import LollmsSecretBindingManager
            self.secret_binding_manager = LollmsSecretBindingManager(secret_bindings_dir)
        except Exception as _sm_err:
            self.secret_binding_manager = None
            ASCIIColors.warning(
                f"[LollmsClient] secret_bindings family unavailable: {_sm_err}"
            )

        self.llm: Optional[LollmsLLMBinding] = None
        self.tts: Optional[LollmsTTSBinding] = None
        self.tti: Optional[LollmsTTIBinding] = None
        self.stt: Optional[LollmsSTTBinding] = None
        self.ttv: Optional[LollmsTTVBinding] = None
        self.ttm: Optional[LollmsTTMBinding] = None
        self.tools: Optional[LollmsToolBinding] = None
        self.connection: Optional[LollmsConnectionBinding] = None
        self.rag: Optional[LollmsRAGBinding] = None
        self.secrets: Optional[Any] = None

        # Multi-Binding Registries (Instantiated Models)
        self.llms: Dict[str, LollmsLLMBinding] = {}
        self.ttis: Dict[str, LollmsTTIBinding] = {}
        self.tts_bindings: Dict[str, LollmsTTSBinding] = {}
        self.stts: Dict[str, LollmsSTTBinding] = {}
        self.ttvs: Dict[str, LollmsTTVBinding] = {}
        self.ttms: Dict[str, LollmsTTMBinding] = {}
        self.toolss: Dict[str, LollmsToolBinding] = {}
        self.connections: Dict[str, LollmsConnectionBinding] = {}
        self.rags: Dict[str, LollmsRAGBinding] = {}
        self.secretss: Dict[str, Any] = {}

        self._active_llm_alias: Optional[str] = None
        self._active_tti_alias: Optional[str] = None
        self._active_tts_alias: Optional[str] = None
        self._active_stt_alias: Optional[str] = None
        self._active_ttv_alias: Optional[str] = None
        self._active_ttm_alias: Optional[str] = None
        self._active_tools_alias: Optional[str] = None
        self._active_connection_alias: Optional[str] = None
        self._active_rag_alias: Optional[str] = None
        self._active_secret_alias: Optional[str] = None

        # 🖼️ VLM Image Description Cache (Image Hash -> Text Description)
        self._image_description_cache: Dict[str, str] = {}

        # ⚡ Fast token estimation (CLI mode): bypass remote tokenizer round-trips
        self.use_fast_token_estimate: bool = False
        self._fast_token_coefficient: float = self._parse_fast_token_coefficient()

        self._binding_init_errors: Dict[str, str] = {}

        # 🔐 Verified tenant isolation context (see secret_bindings._tenant).
        # Populated ONLY by the host after its own authority has validated an
        # identity (JWT/session middleware). The secret resolver refuses
        # tenant-scoped references without a valid, non-expired context.
        self._tenant_context: Optional[Any] = None

        # 🧠 Profile Registries (Declarative Configs - Universal Two-Tier Architecture)
        self.llm_binding_profiles_registry: Dict[str, LollmsBindingProfile] = {}
        self.tti_binding_profiles_registry: Dict[str, LollmsBindingProfile] = {}
        self.tts_binding_profiles_registry: Dict[str, LollmsBindingProfile] = {}
        self.stt_binding_profiles_registry: Dict[str, LollmsBindingProfile] = {}
        self.ttv_binding_profiles_registry: Dict[str, LollmsBindingProfile] = {}
        self.ttm_binding_profiles_registry: Dict[str, LollmsBindingProfile] = {}
        self.tools_binding_profiles_registry: Dict[str, LollmsBindingProfile] = {}
        self.connection_binding_profiles_registry: Dict[str, LollmsBindingProfile] = {}
        self.rag_binding_profiles_registry: Dict[str, LollmsBindingProfile] = {}
        self.secrets_binding_profiles_registry: Dict[str, LollmsBindingProfile] = {}

        self.llm_model_profiles_registry: Dict[str, LollmsModelProfile] = {}
        self.tti_model_profiles_registry: Dict[str, LollmsModelProfile] = {}
        self.tts_model_profiles_registry: Dict[str, LollmsModelProfile] = {}
        self.stt_model_profiles_registry: Dict[str, LollmsModelProfile] = {}
        self.ttv_model_profiles_registry: Dict[str, LollmsModelProfile] = {}
        self.ttm_model_profiles_registry: Dict[str, LollmsModelProfile] = {}
        self.tools_model_profiles_registry: Dict[str, LollmsModelProfile] = {}
        self.connection_model_profiles_registry: Dict[str, LollmsModelProfile] = {}
        self.rag_model_profiles_registry: Dict[str, LollmsModelProfile] = {}
        self.secrets_model_profiles_registry: Dict[str, LollmsModelProfile] = {}

        # Backward compatibility: Map legacy extra_llms to llm_model_profiles
        legacy_extra_llms = kwargs.pop("extra_llms", None)
        if legacy_extra_llms:
            if llm_model_profiles is None:
                llm_model_profiles = {}
            for alias, profile_data in legacy_extra_llms.items():
                if alias not in llm_model_profiles:
                    # Create a master binding profile if it doesn't exist
                    if "legacy_master_binding" not in (llm_binding_profiles or {}):
                        if llm_binding_profiles is None: llm_binding_profiles = {}
                        llm_binding_profiles["legacy_master_binding"] = LollmsBindingProfile(
                            name="legacy_master_binding",
                            binding_name=profile_data.get("binding_name"),
                            binding_config=profile_data.get("binding_config", {})
                        )
                    llm_model_profiles[alias] = {
                        "binding_profile_name": "legacy_master_binding",
                        "model_name": profile_data.get("binding_config", {}).get("model_name")
                    }

        # User and AI names are important for prompt construction
        self.user_name = user_name
        self.ai_name = ai_name

        # 1. Register Connection Layer Profiles (Bindings) — including CONNECTION & RAG
        self._register_binding_profiles(llm_binding_profiles, self.llm_binding_profiles_registry, "LLM", llm_binding_name, llm_binding_config)
        self._register_binding_profiles(tts_binding_profiles, self.tts_binding_profiles_registry, "TTS", tts_binding_name, tts_binding_config)
        self._register_binding_profiles(tti_binding_profiles, self.tti_binding_profiles_registry, "TTI", tti_binding_name, tti_binding_config)
        self._register_binding_profiles(stt_binding_profiles, self.stt_binding_profiles_registry, "STT", stt_binding_name, stt_binding_config)
        self._register_binding_profiles(ttv_binding_profiles, self.ttv_binding_profiles_registry, "TTV", ttv_binding_name, ttv_binding_config)
        self._register_binding_profiles(ttm_binding_profiles, self.ttm_binding_profiles_registry, "TTM", ttm_binding_name, ttm_binding_config)
        self._register_binding_profiles(connection_binding_profiles, self.connection_binding_profiles_registry, "CONNECTION", connection_binding_name, connection_binding_config)
        self._register_binding_profiles(rag_binding_profiles, self.rag_binding_profiles_registry, "RAG", rag_binding_name, rag_binding_config)
        self._register_binding_profiles(tools_binding_profiles, self.tools_binding_profiles_registry, "TOOLS", tools_binding_name, tools_binding_config)
        self._register_binding_profiles(secret_binding_profiles, self.secrets_binding_profiles_registry, "SECRET", secret_binding_name, secret_binding_config)

        # 2. Register Execution Layer Profiles (Models / Stores) — including CONNECTION & RAG
        self._register_model_profiles(llm_model_profiles, self.llm_model_profiles_registry, "LLM", self.llm_binding_profiles_registry)
        self._register_model_profiles(tts_model_profiles, self.tts_model_profiles_registry, "TTS", self.tts_binding_profiles_registry)
        self._register_model_profiles(tti_model_profiles, self.tti_model_profiles_registry, "TTI", self.tti_binding_profiles_registry)
        self._register_model_profiles(stt_model_profiles, self.stt_model_profiles_registry, "STT", self.stt_binding_profiles_registry)
        self._register_model_profiles(ttv_model_profiles, self.ttv_model_profiles_registry, "TTV", self.ttv_binding_profiles_registry)
        self._register_model_profiles(ttm_model_profiles, self.ttm_model_profiles_registry, "TTM", self.ttm_binding_profiles_registry)
        self._register_model_profiles(connection_model_profiles, self.connection_model_profiles_registry, "CONNECTION", self.connection_binding_profiles_registry)
        self._register_model_profiles(rag_model_profiles, self.rag_model_profiles_registry, "RAG", self.rag_binding_profiles_registry)
        self._register_model_profiles(tools_model_profiles, self.tools_model_profiles_registry, "TOOLS", self.tools_binding_profiles_registry)
        self._register_model_profiles(secret_model_profiles, self.secrets_model_profiles_registry, "SECRET", self.secrets_binding_profiles_registry)

        # 3. Tools binding remains direct (not part of the two-tier profile system yet)
        if tools_binding_name:
            if callback: callback(f"🔌 Initializing **MCP** binding: `{tools_binding_name}`...", MSG_TYPE.MSG_TYPE_INIT_PROGRESS, {})
            try:
                tools_cfg = dict(tools_binding_config or {})
                if getattr(self, "lollms_data_folder", None):
                    tools_cfg.setdefault('lollms_data_folder', str(self.lollms_data_folder))
                self.tools = self.tools_binding_manager.create_binding(binding_name=tools_binding_name, **tools_cfg)
                # NOTE: secret binding is NOT created here — it goes through the
                # two-tier profile path below (secret_binding_name → master binding
                # profile → master model profile → _maybe_eager). Keeping the SECRET
                # modality on the profile path ensures switch/mount/ensure behave
                # identically to every other modality.
                if self.tools is None:
                    msg = f"Failed to create MCP binding: {tools_binding_name}"
                    if callback: callback(f"❌ {msg}", MSG_TYPE.MSG_TYPE_ERROR, {})
                    ASCIIColors.warning(msg)
                elif callback:
                    callback(f"✅ **MCP** binding ready.", MSG_TYPE.MSG_TYPE_INIT_PROGRESS, {})
            except Exception as e:
                trace_exception(e)
                self.tools = None
                if callback: callback(f"❌ Error initializing MCP: {e}", MSG_TYPE.MSG_TYPE_ERROR, {})

        if callback: callback("✨ **Lollms Client** Initialization Complete.", MSG_TYPE.MSG_TYPE_INIT_PROGRESS, {})

        # 4. Eagerly instantiate ONLY the default models for all modalities
        resolved_defaults_to_save: Dict[str, Tuple[str, List[str]]] = {}

        def _eagerly_instantiate_default(model_registry: dict, switch_method: Callable, modality_name: str):
            """
            Instantiates ONLY the single active default profile for the modality.

            Resolution order (deterministic, never order-fragile):
              1. If exactly one profile carries ``is_default=True``, honour it.
              2. If several do (defensive — the registration layer has already
                 collapsed them, but we stay resilient), prefer a non-``master``
                 alias so an explicit user-selected model always wins over a
                 legacy ``master`` profile.
              3. Fall back to ``master`` (legacy callers), then the first entry.
            """
            default_aliases = [a for a, p in model_registry.items() if p.is_default]
            target_alias: Optional[str] = None

            if len(default_aliases) > 1:
                non_master = [a for a in default_aliases if a != "master"]
                chosen_default = non_master[0] if non_master else default_aliases[0]
                demoted = [a for a in default_aliases if a != chosen_default]
                ASCIIColors.info(
                    f"[LollmsClient] {modality_name}: resolved multiple defaults "
                    f"{default_aliases} -> '{chosen_default}' (preferring non-'master'). "
                    f"Demoting {demoted}."
                )
                for alias in demoted:
                    model_registry[alias].is_default = False
                resolved_defaults_to_save[modality_name.lower()] = (chosen_default, demoted)
                target_alias = chosen_default
            elif len(default_aliases) == 1:
                target_alias = default_aliases[0]
            elif "master" in model_registry:
                target_alias = "master"
            elif model_registry:
                target_alias = next(iter(model_registry))
                model_registry[target_alias].is_default = True
                resolved_defaults_to_save[modality_name.lower()] = (target_alias, [])

            if target_alias:
                bound_model = getattr(model_registry.get(target_alias), "model_name", None) or "(server default)"
                ASCIIColors.debug(
                    f"[LollmsClient] Active {modality_name} default: "
                    f"'{target_alias}' -> model '{bound_model}'."
                )
                switch_method(target_alias, callback=callback)

        missing_model_names = [
            alias for alias, prof in self.llm_model_profiles_registry.items()
            if not prof.model_name and alias != "master"
        ]
        if missing_model_names:
            ASCIIColors.warning(
                f"[LollmsClient] LLM model profiles without a model_name: {missing_model_names}. "
                "These profiles will fall back to the server's default model."
            )

        _lazy = {str(m).lower() for m in (lazy_modalities or set())}

        def _is_lazy(modality_name: str) -> bool:
            """True when the caller opted this modality out of eager mounting.

            The ``secrets`` family is spelled ``SECRET`` in the registries but
            ``secrets`` in the modality naming used by callers/config maps, so
            both spellings must match.
            """
            key = modality_name.lower()
            if key in _lazy:
                return True
            return key == "secret" and "secrets" in _lazy

        def _maybe_eager(registry, switch_method, modality_name):
            if _is_lazy(modality_name):
                return
            _eagerly_instantiate_default(registry, switch_method, modality_name)

        _maybe_eager(self.llm_model_profiles_registry, self.switch_model, "LLM")
        _maybe_eager(self.tts_model_profiles_registry, self.switch_tts, "TTS")
        _maybe_eager(self.tti_model_profiles_registry, self.switch_tti, "TTI")
        _maybe_eager(self.stt_model_profiles_registry, self.switch_stt, "STT")
        _maybe_eager(self.ttv_model_profiles_registry, self.switch_ttv, "TTV")
        _maybe_eager(self.ttm_model_profiles_registry, self.switch_ttm, "TTM")
        _maybe_eager(self.connection_model_profiles_registry, self.switch_connection, "CONNECTION")
        _maybe_eager(self.rag_model_profiles_registry, self.switch_rag, "RAG")
        _maybe_eager(self.tools_model_profiles_registry, self.switch_tools, "TOOLS")
        _maybe_eager(self.secrets_model_profiles_registry, self.switch_secrets, "SECRET")

        # Post-init: Surface silent failures for modalities with profiles but no active binding
        modalities_to_check = [
            ("TTI", self.tti_model_profiles_registry, self.tti, "tti"),
            ("TTS", self.tts_model_profiles_registry, self.tts, "tts"),
            ("STT", self.stt_model_profiles_registry, self.stt, "stt"),
            ("TTV", self.ttv_model_profiles_registry, self.ttv, "ttv"),
            ("TTM", self.ttm_model_profiles_registry, self.ttm, "ttm"),
            ("TOOLS", self.tools_model_profiles_registry, self.tools, "tools"),
            ("SECRET", self.secrets_model_profiles_registry, self.secrets, "secrets"),
        ]
        for name, registry, binding, key in modalities_to_check:
            # Skip modalities the caller asked to lazy-instantiate: their binding
            # being None at construction is intentional (mounted on first use).
            if _is_lazy(key):
                continue
            if not binding and registry:
                err = self._binding_init_errors.get(key, "Unknown initialization error")
                ASCIIColors.error(
                    f"[LollmsClient] {name} binding failed to initialize despite existing profiles. "
                    f"Error: {err}. Check your configuration or server status."
                )

        # Automatically persist resolved single defaults to disk so warnings never repeat
        if resolved_defaults_to_save:
            self._save_single_default_profiles_to_disk(resolved_defaults_to_save)

    def _register_binding_profiles(self, profiles_dict: Optional[Dict], registry: Dict[str, LollmsBindingProfile], modality_name: str, legacy_binding_name: Optional[str] = None, legacy_binding_config: Optional[Dict] = None):
        """Registers connection layer profiles (binding engines/servers)."""
        if profiles_dict:
            for alias, p_data in profiles_dict.items():
                if isinstance(p_data, LollmsBindingProfile):
                    profile = p_data
                else:
                    hoisted_config = dict(p_data.get("binding_config", {}) or {})
                    for ssl_key in ("verify_ssl_certificate", "certificate_file_path"):
                        if ssl_key in p_data and ssl_key not in hoisted_config:
                            hoisted_config[ssl_key] = p_data[ssl_key]
                    profile = LollmsBindingProfile(
                        name=alias,
                        binding_name=p_data.get("binding_name"),
                        binding_config=hoisted_config,
                        is_default=p_data.get("is_default", False),
                        video_enabled=p_data.get("video_enabled", False),
                        image_token_cost=p_data.get("image_token_cost", 256),
                        thinking_enabled=p_data.get("thinking_enabled", False),
                        supported_reasoning_efforts=p_data.get("supported_reasoning_efforts"),
                        default_reasoning_effort=p_data.get("default_reasoning_effort"),
                        native_tools_enabled=bool(
                            p_data.get("native_tools_enabled", p_data.get("native_tools", False))
                        ),
                    )
                registry[alias] = profile

        # Backward compatibility: auto-register legacy direct binding params as "master"
        if legacy_binding_name and "master" not in registry:
            registry["master"] = LollmsBindingProfile(
                name="master",
                binding_name=legacy_binding_name,
                binding_config=legacy_binding_config or {},
                is_default=not bool(registry)
            )

    def _register_model_profiles(self, profiles_dict: Optional[Dict], registry: Dict[str, LollmsModelProfile], modality_name: str, binding_registry: Dict[str, LollmsBindingProfile]):
        """
        Registers execution-layer profiles (models) and resolves the single default.

        When the incoming configuration declares more than one ``is_default=True``
        (very common: a stale ``master`` profile from an earlier config write
        coexists with the user's freshly-selected model), the winner is chosen
        deterministically:

          1. Any non-``master`` alias flagged as default WINS.
          2. Otherwise, ``master`` wins (legacy path).
          3. With no explicit default, no profile is marked default here;
             ``_eagerly_instantiate_default`` picks one afterwards.

        This ensures the model a user selects in the UI can NEVER be silently
        demoted in favour of a legacy ``master`` profile, regardless of dict
        iteration order.

        Auto-creates a ``master`` profile only when a legacy ``master`` *binding*
        exists and the caller supplied none — and it never competes with an
        already-registered explicit default.
        """
        if profiles_dict:
            # ── Pass 1: collect raw `is_default` declarations ─────────
            declared_defaults: List[str] = []
            for alias, p_data in profiles_dict.items():
                if isinstance(p_data, LollmsModelProfile):
                    if p_data.is_default:
                        declared_defaults.append(alias)
                elif isinstance(p_data, dict) and p_data.get("is_default", False):
                    declared_defaults.append(alias)

            # ── Pass 2: deterministic single-default winner ───────────
            winner_alias: Optional[str] = None
            if declared_defaults:
                non_master = [a for a in declared_defaults if a != "master"]
                winner_alias = non_master[0] if non_master else declared_defaults[0]
                if len(declared_defaults) > 1:
                    losers = [a for a in declared_defaults if a != winner_alias]
                    ASCIIColors.info(
                        f"[LollmsClient] {modality_name}: multiple default profiles "
                        f"declared {declared_defaults}. Keeping '{winner_alias}' "
                        f"(preferring non-'master') and demoting {losers}."
                    )

            # ── Pass 3: build profiles with the resolved default ──────
            for alias, p_data in profiles_dict.items():
                if isinstance(p_data, LollmsModelProfile):
                    profile = p_data
                    profile.is_default = (alias == winner_alias)
                else:
                    raw_efforts = p_data.get("supported_reasoning_efforts") or p_data.get("reasoning_efforts")
                    if isinstance(raw_efforts, str) and raw_efforts.strip():
                        parsed_efforts = [s.strip() for s in raw_efforts.split(",") if s.strip()]
                    elif isinstance(raw_efforts, list):
                        parsed_efforts = raw_efforts
                    else:
                        parsed_efforts = None

                    profile = LollmsModelProfile(
                        name=alias,
                        binding_profile_name=p_data.get("binding_profile_name") or p_data.get("binding_alias") or "master",
                        model_name=p_data.get("model_name"),
                        is_default=(alias == winner_alias),
                        vision_enabled=p_data.get("vision_enabled", False),
                        forced_context_size=p_data.get("forced_context_size"),
                        routing_config=p_data.get("routing_config") or p_data.get("routing_profile"),
                        glm_image_embedding=p_data.get("glm_image_embedding", False),
                        supported_reasoning_efforts=parsed_efforts,
                        video_enabled=p_data.get("video_enabled", False),
                        image_token_cost=p_data.get("image_token_cost", 256),
                        thinking_enabled=p_data.get("thinking_enabled", False),
                        default_reasoning_effort=p_data.get("default_reasoning_effort", None),
                        native_tools_enabled=bool(
                            p_data.get("native_tools_enabled", p_data.get("native_tools", False))
                        ),
                    )
                registry[alias] = profile

        # ── Backward compatibility: create a `master` model profile only for
        #    legacy `llm_binding_name=` callers that supplied NO model profiles.
        #    It must never displace an already-declared explicit default.
        if "master" in binding_registry and "master" not in registry:
            model_name = binding_registry["master"].binding_config.get("model_name")
            has_default = any(p.is_default for p in registry.values())
            registry["master"] = LollmsModelProfile(
                name="master",
                binding_profile_name="master",
                model_name=model_name,
                is_default=not has_default,
            )

    def _save_single_default_profiles_to_disk(self, resolved_defaults: Dict[str, Tuple[str, List[str]]]) -> None:
        """
        Persists resolved single default profiles to configuration files on disk
        so multiple-default warnings do not recur on subsequent app launches.
        """
        if not resolved_defaults:
            return

        candidate_yamls = [
            Path.home() / ".lollms_client" / "config.yaml",
            Path.cwd() / ".lollms/lollms_code" / "config.yaml",
        ]
        if self.system_dir:
            candidate_yamls.insert(0, Path(self.system_dir) / "config.yaml")

        candidate_envs = [
            Path.home() / ".lollms_client" / ".env",
            Path.cwd() / ".lollms/lollms_code" / ".env",
        ]
        if self.system_dir:
            candidate_envs.insert(0, Path(self.system_dir) / ".env")

        # 1. Update YAML configuration files
        for yaml_path in candidate_yamls:
            if not yaml_path.exists():
                continue
            try:
                import yaml as _yaml
                with open(yaml_path, "r", encoding="utf-8") as f:
                    cfg = _yaml.safe_load(f) or {}

                if not isinstance(cfg, dict):
                    continue

                changed = False
                for mod_name, (chosen_default, demoted_list) in resolved_defaults.items():
                    mod_data = cfg.get(mod_name)
                    if not isinstance(mod_data, dict):
                        continue
                    profiles_data = mod_data.get("profiles")
                    if not isinstance(profiles_data, dict):
                        continue

                    # If a phantom 'master' profile was saved in yaml without model_name, purge it
                    if "master" in profiles_data and not profiles_data["master"].get("model_name"):
                        profiles_data.pop("master", None)
                        changed = True

                    for p_alias, p_info in profiles_data.items():
                        if not isinstance(p_info, dict):
                            continue
                        if p_alias == chosen_default:
                            if not p_info.get("is_default", False):
                                p_info["is_default"] = True
                                changed = True
                        elif p_alias in demoted_list or p_info.get("is_default", False):
                            p_info["is_default"] = False
                            changed = True

                if changed:
                    with open(yaml_path, "w", encoding="utf-8") as f:
                        _yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
                    ASCIIColors.success(f"[LollmsClient] Saved single default profiles to: {yaml_path}")
            except Exception as e:
                ASCIIColors.warning(f"[LollmsClient] Could not update {yaml_path}: {e}")

        # 2. Update .env configuration files
        for env_path in candidate_envs:
            if not env_path.exists():
                continue
            try:
                lines = env_path.read_text(encoding="utf-8").splitlines()
                new_lines = []
                changed = False

                for line in lines:
                    stripped = line.strip()
                    updated_line = line
                    upper_line = stripped.upper()
                    for mod_name, (chosen_default, demoted_list) in resolved_defaults.items():
                        mod_prefix = f"{mod_name.upper()}_PROFILES_"
                        clean_chosen = re.sub(r"[^A-Za-z0-9_]", "_", chosen_default.upper())
                        chosen_key = f"{mod_prefix}{clean_chosen}_IS_DEFAULT"

                        # Promote the chosen alias if it exists on disk but reads false.
                        if upper_line.startswith(f"{chosen_key}="):
                            if "=TRUE" not in upper_line:
                                updated_line = f"{chosen_key}=true"
                                changed = True
                            break

                        # Demote every other `*_IS_DEFAULT=true` line for this modality.
                        if upper_line.startswith(mod_prefix) and "IS_DEFAULT=TRUE" in upper_line:
                            key_part = stripped.split("=", 1)[0]
                            updated_line = f"{key_part}=false"
                            changed = True
                    new_lines.append(updated_line)

                if changed:
                    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                    ASCIIColors.success(f"[LollmsClient] Saved single default profiles to: {env_path}")
            except Exception as e:
                ASCIIColors.warning(f"[LollmsClient] Could not update {env_path}: {e}")

    def _instantiate_binding_from_profile(self, alias: str, model_profile: LollmsModelProfile, manager: Any, modality: str, callback=None) -> Optional[Any]:
        """Instantiates a binding from a model profile, merging the referenced binding profile config."""
        binding_registry = getattr(self, f"{modality}_binding_profiles_registry")
        binding_profile = binding_registry.get(model_profile.binding_profile_name)

        if not binding_profile:
            ASCIIColors.error(f"{modality.upper()} binding profile '{model_profile.binding_profile_name}' not found for model '{alias}'.")
            return None

        # Base connection config from the binding profile. Only transport/auth
        # settings are passed to the constructor. Per-model behaviour is applied
        # afterwards through the binding's load_model_profile() hook so that
        # binding creation stays decoupled from model-profile construction.
        b_config = binding_profile.binding_config.copy() if binding_profile.binding_config else {}

        _ssl_debug = os.getenv("LOLLMS_DEBUG_SSL", "").lower() in ("1", "true", "yes")
        if _ssl_debug:
            ASCIIColors.yellow(f"[LollmsClient][SSL-DEBUG] instantiating {modality.upper()} '{alias}' from binding profile '{binding_profile.name}' (binding_name='{binding_profile.binding_name}')")
            ASCIIColors.yellow(f"[LollmsClient][SSL-DEBUG] b_config BEFORE sanitize: {b_config}")

        if "verify_ssl_certificate" in b_config and isinstance(b_config["verify_ssl_certificate"], str):
            b_config["verify_ssl_certificate"] = b_config["verify_ssl_certificate"].lower().strip() in ("true", "1", "yes", "y", "on")

        # Per-model settings that belong to the model profile (not the binding).
        # Collected here and applied through load_model_profile() after the
        # binding is constructed.
        model_params: Dict[str, Any] = {
            "glm_image_embedding": model_profile.glm_image_embedding,
            "video_enabled": model_profile.video_enabled,
            "supported_reasoning_efforts": model_profile.supported_reasoning_efforts,
            "thinking_enabled": model_profile.thinking_enabled,
            "default_reasoning_effort": model_profile.default_reasoning_effort,
        }
        model_params["send_thinking_parameter"] = model_profile.send_thinking_parameter
        model_params["thinking_effort_keyword"] = model_profile.thinking_effort_keyword
        model_params = {k: v for k, v in model_params.items() if v is not None}

        # For secondary non-LLM modalities, ensure server spawning does not block the caller's main thread
        if modality != "llm":
            b_config.setdefault("wait_for_server", False)

        if _ssl_debug:
            ASCIIColors.yellow(f"[LollmsClient][SSL-DEBUG] b_config AFTER sanitize: {b_config}")

        # Inject model_name if specified at the model profile level
        if model_profile.model_name:
            b_config['model_name'] = model_profile.model_name
            if modality == "rag":
                b_config.setdefault('db_path', model_profile.model_name)
                b_config.setdefault('store_name', model_profile.model_name)

        # Inject LLM-specific configs if applicable
        if modality == "llm":
            b_config['user_name'] = self.user_name
            b_config['ai_name'] = self.ai_name
        elif modality == "rag":
            b_config['lollms_client'] = self

        b_config['debug'] = self.debug
        if self.system_dir:
            b_config.setdefault('system_dir', str(self.system_dir))
            b_config.setdefault('cwd', str(self.system_dir))
        # 📂 Forward the client-wide data folder to every binding instance so
        # bindings know where to persist models/caches/venvs safely.
        if getattr(self, "lollms_data_folder", None):
            b_config['lollms_data_folder'] = str(self.lollms_data_folder)

        try:
            binding = manager.create_binding(
                binding_name=binding_profile.binding_name,
                **{k: v for k, v in b_config.items() if k != "binding_name"}
            )
            if binding:
                setattr(binding, "vision_enabled", model_profile.vision_enabled or getattr(binding, "vision_enabled", False))
                setattr(binding, "video_enabled", model_profile.video_enabled or getattr(binding, "video_enabled", False))
                setattr(binding, "image_token_cost", int(getattr(model_profile, "image_token_cost", 256)))
                if hasattr(binding, "forced_context_size"):
                    setattr(binding, "forced_context_size", model_profile.forced_context_size)
                if hasattr(binding, "routing_config"):
                    setattr(binding, "routing_config", model_profile.routing_config)
                setattr(binding, "glm_image_embedding", model_profile.glm_image_embedding or getattr(binding, "glm_image_embedding", False))
                # Thinking capability now flows FROM the profile TO the binding.
                # The binding's own kwargs defaults are only a fallback for
                # guests that construct a binding without a profile.
                try:
                    _efforts = list(getattr(model_profile, "supported_reasoning_efforts", None) or [])
                    if _efforts:
                        setattr(binding, "supported_reasoning_efforts", _efforts)
                    setattr(binding, "thinking_enabled", bool(getattr(model_profile, "thinking_enabled", False)))
                    setattr(binding, "default_reasoning_effort", getattr(model_profile, "default_reasoning_effort", None))
                except Exception:
                    pass
                # Native tool calling: the profile flag is a capability hint.
                # The binding's own capability probe (e.g. server --jinja,
                # provider tool API) may downgrade it — we OR with whatever
                # the binding already exposes so the binding stays authoritative.
                try:
                    _profile_flag = bool(getattr(model_profile, "native_tools_enabled", False))
                    _binding_flag = bool(getattr(binding, "native_tools_enabled", False))
                    setattr(binding, "native_tools_enabled", _profile_flag or _binding_flag)
                except Exception:
                    pass
                # Decoupled application of per-model settings: prefer the
                # binding's load_model_profile() hook (model-profile layer).
                # Bindings that do not implement it keep their construction
                # kwargs fallback and are untouched here.
                if model_params:
                    loader = getattr(binding, "load_model_profile", None)
                    if callable(loader):
                        try:
                            loader(model_profile.model_name or "", **model_params)
                        except Exception as _load_err:
                            trace_exception(_load_err)
                return binding
        except Exception as e:
            trace_exception(e)
            self._binding_init_errors[modality] = str(e)
            if callback: callback(f"❌ Failed to instantiate {modality.upper()} '{alias}': {e}", MSG_TYPE.MSG_TYPE_ERROR, {})
        return None

    def _switch_modality(self, alias: str, model_registry: dict, binding_registry: dict, instance_cache: dict, manager: Any, modality: str, attr_name: str, active_alias_attr: str, callback=None) -> bool:
        """Generic switch method for all modalities, operating on the two-tier profile system."""
        if alias not in model_registry:
            available = list(model_registry.keys())
            self._binding_init_errors[modality] = (
                f"profile '{alias}' not found (available: {available})"
            )
            ASCIIColors.error(f"{modality.upper()} model profile '{alias}' not found. Available: {available}")
            return False

        if alias in instance_cache:
            current_binding = instance_cache[alias]
            object.__setattr__(self, attr_name, current_binding)
        else:
            model_profile = model_registry[alias]
            current_binding = self._instantiate_binding_from_profile(alias, model_profile, manager, modality, callback)
            if not current_binding:
                # Record a reason: a silent None made the caller report only
                # "could not be mounted" with no actionable detail.
                self._binding_init_errors.setdefault(
                    modality,
                    f"binding for profile '{alias}' could not be instantiated "
                    f"(no binding class returned a live instance)",
                )
                return False

            instance_cache[alias] = current_binding
            object.__setattr__(self, attr_name, current_binding)

            if callback: callback(f"✅ Instantiated & mounted {modality.upper()}: `{alias}`", MSG_TYPE.MSG_TYPE_INIT_PROGRESS, {})

        if modality == "llm":
            self._remote_tokenizer_healthy = True
            if hasattr(self, "_ctx_size_cache"):
                self._ctx_size_cache = {}

        # Ensure model is ready (triggering resource reclamation if local and needed)
        if getattr(current_binding, "is_local", lambda: False)():
            model_name = getattr(model_registry.get(alias), "model_name", None)
            self.ensure_model_loaded(current_binding, model_name)

        object.__setattr__(self, active_alias_attr, alias)
        ASCIIColors.info(f"[LollmsClient] Active {modality.upper()} switched to '{alias}'.")
        return True

    def switch_model(self, alias: str, callback=None) -> bool:
        return self._switch_modality(alias, self.llm_model_profiles_registry, self.llm_binding_profiles_registry, self.llms, self.llm_binding_manager, "llm", "llm", "_active_llm_alias", callback)

    def switch_tti(self, alias: str, callback=None) -> bool:
        return self._switch_modality(alias, self.tti_model_profiles_registry, self.tti_binding_profiles_registry, self.ttis, self.tti_binding_manager, "tti", "tti", "_active_tti_alias", callback)

    def switch_tts(self, alias: str, callback=None) -> bool:
        return self._switch_modality(alias, self.tts_model_profiles_registry, self.tts_binding_profiles_registry, self.tts_bindings, self.tts_binding_manager, "tts", "tts", "_active_tts_alias", callback)

    def switch_stt(self, alias: str, callback=None) -> bool:
        return self._switch_modality(alias, self.stt_model_profiles_registry, self.stt_binding_profiles_registry, self.stts, self.stt_binding_manager, "stt", "stt", "_active_stt_alias", callback)

    def switch_ttv(self, alias: str, callback=None) -> bool:
        return self._switch_modality(alias, self.ttv_model_profiles_registry, self.ttv_binding_profiles_registry, self.ttvs, self.ttv_binding_manager, "ttv", "ttv", "_active_ttv_alias", callback)

    def switch_ttm(self, alias: str, callback=None) -> bool:
        return self._switch_modality(alias, self.ttm_model_profiles_registry, self.ttm_binding_profiles_registry, self.ttms, self.ttm_binding_manager, "ttm", "ttm", "_active_ttm_alias", callback)

    def switch_tools(self, alias: str, callback=None) -> bool:
        return self._switch_modality(alias, self.tools_model_profiles_registry, self.tools_binding_profiles_registry, self.toolss, self.tools_binding_manager, "tools", "tools", "_active_tools_alias", callback)

    def switch_connection(self, alias: str, callback=None) -> bool:
        return self._switch_modality(alias, self.connection_model_profiles_registry, self.connection_binding_profiles_registry, self.connections, self.connection_binding_manager, "connection", "connection", "_active_connection_alias", callback)

    def switch_rag(self, alias: str, callback=None) -> bool: return self._switch_modality(alias, self.rag_model_profiles_registry, self.rag_binding_profiles_registry, self.rags, self.rag_binding_manager, "rag", "rag", "_active_rag_alias", callback)

    def switch_secrets(self, alias: str, callback=None) -> bool:
        return self._switch_modality(
            alias, self.secrets_model_profiles_registry, self.secrets_binding_profiles_registry,
            self.secretss, self.secret_binding_manager, "secrets", "secrets",
            "_active_secret_alias", callback,
        )
    def set_default_model_profile(self, alias: str, modality: str = "llm") -> bool:
        """
        Marks the given execution-layer profile as the SOLE persistent default
        for its modality, mounts it, and writes the choice back to disk
        (``config.yaml`` and ``.env``) so it survives a process restart.

        This is the canonical API for UI "Set as default" buttons. Calling
        ``switch_model(alias)`` alone only affects the CURRENT session; a
        subsequent launch re-reads the on-disk flags and can revert to the
        previously persisted default (typically a stale ``master`` profile).

        Args:
            alias: The profile alias to promote (e.g. ``"qwen"``).
            modality: One of llm, tti, tts, stt, ttv, ttm, tools, connection, rag.

        Returns:
            True if the profile was found, persisted AND successfully mounted.
        """
        modality_key = modality.lower()
        model_registry: Dict[str, LollmsModelProfile] = getattr(
            self, f"{modality_key}_model_profiles_registry", {}
        )

        if alias not in model_registry:
            ASCIIColors.error(
                f"[LollmsClient] Cannot set default: {modality_key.upper()} profile "
                f"'{alias}' not found. Available: {list(model_registry.keys())}"
            )
            return False

        demoted: List[str] = []
        for other_alias, profile in model_registry.items():
            if other_alias == alias:
                profile.is_default = True
            elif profile.is_default:
                profile.is_default = False
                demoted.append(other_alias)

        # Persist promote+demote atomically to every existing config file.
        self._save_single_default_profiles_to_disk({modality_key: (alias, demoted)})

        switch_method_name = {
            "llm": "switch_model",
            "tti": "switch_tti",
            "tts": "switch_tts",
            "stt": "switch_stt",
            "ttv": "switch_ttv",
            "ttm": "switch_ttm",
            "tools": "switch_tools",
            "connection": "switch_connection",
            "rag": "switch_rag",
        }.get(modality_key)

        if not switch_method_name:
            ASCIIColors.error(f"[LollmsClient] Unknown modality '{modality}'.")
            return False

        bound_model = getattr(model_registry[alias], "model_name", None) or "(server default)"
        ASCIIColors.success(
            f"[LollmsClient] Persisted {modality_key.upper()} default -> "
            f"'{alias}' (model '{bound_model}'). Demoted: {demoted or 'none'}."
        )
        return getattr(self, switch_method_name)(alias)

    # Legacy aliases
    def mount_llm(self, alias: str) -> bool: return self.switch_model(alias)
    def mount_rag(self, alias: str) -> bool: return self.switch_rag(alias)
    def mount_tti(self, alias: str) -> bool: return self.switch_tti(alias)
    def mount_tts(self, alias: str) -> bool: return self.switch_tts(alias)
    def mount_stt(self, alias: str) -> bool: return self.switch_stt(alias)
    def mount_ttv(self, alias: str) -> bool: return self.switch_ttv(alias)
    def mount_ttm(self, alias: str) -> bool: return self.switch_ttm(alias)
    def mount_connection(self, alias: str) -> bool: return self.switch_connection(alias)
    def mount_tools(self, alias: str) -> bool: return self.switch_tools(alias)

    def mount_secrets(self, alias: str) -> bool: return self.switch_secrets(alias)

    # --- Lazy LLM mounting (parity with ensure_tti/ensure_tts/...) ---
    def ensure_llm(self, alias: Optional[str] = None) -> bool:
        """Ensure the LLM binding is instantiated, mounting it lazily if needed.

        LLM bindings are lazily loaded: ``self.llm`` stays ``None`` until the
        active (or default) model profile is mounted via ``switch_model``.
        Administrative / maintenance callers that need the raw binding instance
        (e.g. to run binding commands like ``update`` or ``pull_model``) must
        not assume ``self.llm`` is already populated. This method mounts the
        requested alias (or the currently-active alias, or the default/first
        profile) and returns ``True`` once ``self.llm`` holds a live instance.

        Args:
            alias: Optional model-profile alias to mount. When omitted the
                active alias is used, then the default profile, then the first
                registered profile.

        Returns:
            True if an LLM binding instance is available after the call.
        """
        if self.llm is not None:
            return True
        if not self.llm_model_profiles_registry:
            return False

        target_alias = alias
        if not target_alias or target_alias not in self.llm_model_profiles_registry:
            active_alias = getattr(self, "_active_llm_alias", None)
            if active_alias and active_alias in self.llm_model_profiles_registry:
                target_alias = active_alias
            else:
                target_alias = next(
                    (a for a, p in self.llm_model_profiles_registry.items() if p.is_default),
                    next(iter(self.llm_model_profiles_registry)),
                )

        ASCIIColors.warning(
            f"[LollmsClient] LLM binding is None. Attempting lazy mount of '{target_alias}'..."
        )
        success = self.switch_model(target_alias)
        if success:
            ASCIIColors.success(f"[LollmsClient] Lazy LLM mount succeeded for '{target_alias}'.")
        else:
            err = self._binding_init_errors.get("llm", "Unknown error")
            ASCIIColors.error(f"[LollmsClient] Lazy LLM mount failed for '{target_alias}': {err}")
        return success

    def get_llm_binding(self, alias: Optional[str] = None) -> Optional["LollmsLLMBinding"]:
        """Return a live LLM binding instance, mounting it lazily if required.

        Decorrelated accessor: callers should use this instead of reading
        ``self.llm`` directly, because the binding is lazily mounted.
        """
        if self.llm is not None and (alias is None or alias == getattr(self, "_active_llm_alias", None)):
            return self.llm
        if not self.ensure_llm(alias):
            return None
        return self.llm

    # --- Properties delegating to LLM ---
    @property
    def start_header_id_template(self): return self.llm.start_header_id_template if self.llm else "!@>"
    @property
    def end_header_id_template(self): return self.llm.end_header_id_template if self.llm else ": "
    @property
    def system_message_template(self): return self.llm.system_message_template if self.llm else "system"
    @property
    def system_full_header(self): return self.llm.system_full_header if self.llm else f"!@>system: "
    @property
    def user_full_header(self): return self.llm.user_full_header if self.llm else f"!@>{self.user_name}: "
    @property
    def ai_full_header(self): return self.llm.ai_full_header if self.llm else f"!@>{self.ai_name}: "

    def sink(self, s=None,i=None,d=None): pass

    def get_data_folder(self) -> Path:
        """
        Returns the client-wide data folder forwarded to every binding.

        Apps should use this (or pass it explicitly to a binding) as the root
        for any persistent artifact (models, caches, virtual-envs, DBs) so a
        user can relocate storage to a larger disk without moving the code.
        """
        return self.lollms_data_folder

    # --- Binding Updates ---
    def _update_binding(self, binding_name: str, config: Optional[Dict[str, Any]], binding_registry: dict, model_registry: dict, instance_cache: dict, switch_method: Callable, modality: str):
        """Generic update method for all modality bindings, respecting the two-tier architecture."""
        config = dict(config or {})
        if getattr(self, "lollms_data_folder", None):
            config.setdefault('lollms_data_folder', str(self.lollms_data_folder))
        binding_registry["master"] = LollmsBindingProfile(
            name="master",
            binding_name=binding_name,
            binding_config=config,
            is_default=True
        )
        # Ensure a default model profile exists that points to the master binding
        if "master" not in model_registry:
            model_registry["master"] = LollmsModelProfile(
                name="master",
                binding_profile_name="master",
                is_default=True
            )
        if "master" in instance_cache:
            del instance_cache["master"]
        return switch_method("master")

    def update_llm_binding(self, binding_name: str, config: Optional[Dict[str, Any]] = None):
        return self._update_binding(binding_name, config, self.llm_binding_profiles_registry, self.llm_model_profiles_registry, self.llms, self.switch_model, "LLM")

    def update_tts_binding(self, binding_name: str, config: Optional[Dict[str, Any]] = None):
        return self._update_binding(binding_name, config, self.tts_binding_profiles_registry, self.tts_model_profiles_registry, self.tts_bindings, self.switch_tts, "TTS")

    def update_tti_binding(self, binding_name: str, config: Optional[Dict[str, Any]] = None):
        return self._update_binding(binding_name, config, self.tti_binding_profiles_registry, self.tti_model_profiles_registry, self.ttis, self.switch_tti, "TTI")

    def update_stt_binding(self, binding_name: str, config: Optional[Dict[str, Any]] = None):
        return self._update_binding(binding_name, config, self.stt_binding_profiles_registry, self.stt_model_profiles_registry, self.stts, self.switch_stt, "STT")

    def update_ttv_binding(self, binding_name: str, config: Optional[Dict[str, Any]] = None):
        return self._update_binding(binding_name, config, self.ttv_binding_profiles_registry, self.ttv_model_profiles_registry, self.ttvs, self.switch_ttv, "TTV")

    def update_ttm_binding(self, binding_name: str, config: Optional[Dict[str, Any]] = None):
        return self._update_binding(binding_name, config, self.ttm_binding_profiles_registry, self.ttm_model_profiles_registry, self.ttms, self.switch_ttm, "TTM")

    def update_tools_binding(self, binding_name: str, config: Optional[Dict[str, Any]] = None):
        return self._update_binding(
            binding_name,
            config,
            self.tools_binding_profiles_registry,
            self.tools_model_profiles_registry,
            self.toolss,
            self.switch_tools,
            "TOOLS",
        )

    def update_secret_binding(self, binding_name: str, config: Optional[Dict[str, Any]] = None):
        return self._update_binding(
            binding_name,
            config,
            self.secrets_binding_profiles_registry,
            self.secrets_model_profiles_registry,
            self.secretss,
            self.switch_secrets,
            "SECRETS",
        )

    # ── Host-verified tenant isolation contract ─────────────────────────
    def set_tenant_context(
        self,
        *,
        tenant_id: str,
        verified_by: str,
        ttl_seconds: Optional[int] = None,
        scopes: Optional[tuple] = None,
    ) -> "TenantContext":
        """Register an authority-verified tenant context for the current session.

        MUST be called only after the host application has validated the
        caller's identity through its own strong authority (signed JWT,
        validated session cookie, mTLS identity, …). NEVER pass a user id that
        was read verbatim from an untrusted request body — this would enable
        privilege escalation across secret profiles.

        Args:
            tenant_id:   Verified tenant / user identifier.
            verified_by: Opaque provenance tag (e.g. ``"jwt:sha256"``).
            ttl_seconds: Optional override of the default 1h lifetime.
            scopes:      Optional tuple of scope labels.

        Returns:
            The constructed :class:`TenantContext` (also stored on ``self``).
        """
        from lollms_client.secret_bindings import build_tenant_context, DEFAULT_TTL_SECONDS

        ctx = build_tenant_context(
            tenant_id=tenant_id,
            verified_by=verified_by,
            ttl_seconds=ttl_seconds or DEFAULT_TTL_SECONDS,
            scopes=scopes,
        )
        self._tenant_context = ctx
        return ctx

    def clear_tenant_context(self) -> None:
        """Remove the active tenant context (e.g. when a request finishes)."""
        self._tenant_context = None

    def get_tenant_context(self) -> Optional[Any]:
        """Return the active :class:`TenantContext`, or ``None``.

        An expired context is transparently cleared and ``None`` is returned —
        callers see the same "no context" state they would get after an
        explicit :meth:`clear_tenant_context`.
        """
        ctx = getattr(self, "_tenant_context", None)
        if ctx is not None and getattr(ctx, "is_expired", lambda: False)():
            self._tenant_context = None
            return None
        return ctx
    def update_connection_binding(self, binding_name: str, config: Optional[Dict[str, Any]] = None):
        return self._update_binding(binding_name, config, self.connection_binding_profiles_registry, self.connection_model_profiles_registry, self.connections, self.switch_connection, "CONNECTION")

    def update_rag_binding(self, binding_name: str, config: Optional[Dict[str, Any]] = None):
        return self._update_binding(binding_name, config, self.rag_binding_profiles_registry, self.rag_model_profiles_registry, self.rags, self.switch_rag, "RAG")

    # --- Core LLM Methods (Delegated) ---
    def tokenize(self, text: str) -> list:
        if text is None:
            text = ""
        if self.llm: return self.llm.tokenize(text)
        raise RuntimeError("LLM binding not initialized.")

    def detokenize(self, tokens: list) -> str:
        if self.llm: return self.llm.detokenize(tokens)
        raise RuntimeError("LLM binding not initialized.")

    def enable_fast_token_estimate(self, coefficient: Optional[float] = None) -> None:
        """
        Activates local heuristic token estimation (no remote tokenizer calls).

        Used by latency-sensitive entry points (lollms-code CLI) where a rough
        estimate is acceptable and remote tokenization blocks generation start.
        """
        self.use_fast_token_estimate = True
        if coefficient is not None:
            self._fast_token_coefficient = self._sanitize_coefficient(coefficient)
        ASCIIColors.debug(
            f"[LollmsClient] ⚡ Fast token estimation enabled "
            f"(coefficient: {self._fast_token_coefficient})."
        )

    def disable_fast_token_estimate(self) -> None:
        """Restores exact remote tokenization for all subsequent calls."""
        self.use_fast_token_estimate = False
        ASCIIColors.debug("[LollmsClient] Exact remote tokenization restored.")

    @staticmethod
    def _sanitize_coefficient(value: float) -> float:
        """Clamps a coefficient into a safe range to guard against bad inputs."""
        return min(max(value, 0.5), 5.0)

    @staticmethod
    def _parse_fast_token_coefficient() -> float:
        """
        Reads LOLLMS_FAST_TOKEN_COEFFICIENT from the environment with strict
        sanitization. Falls back to 1.0 on any malformed or out-of-range value.
        """
        raw = os.getenv("LOLLMS_FAST_TOKEN_COEFFICIENT")
        if raw is None:
            return 1.0
        try:
            parsed = float(raw)
        except (TypeError, ValueError):
            ASCIIColors.warning(
                f"[LollmsClient] Invalid LOLLMS_FAST_TOKEN_COEFFICIENT '{raw}'. Using 1.0."
            )
            return 1.0
        if not 0.5 <= parsed <= 5.0:
            ASCIIColors.warning(
                f"[LollmsClient] LOLLMS_FAST_TOKEN_COEFFICIENT '{parsed}' out of range [0.5, 5.0]. Using 1.0."
            )
            return 1.0
        return parsed

    @staticmethod
    def _estimate_tokens_locally(text: str, coefficient: float) -> int:
        """
        Heuristic estimator: tokens ≈ (words + indentation_chars / 4) × coefficient.

        The indentation term accounts for 4-space indents (one token per level),
        matching observed tokenizer behavior on formatted source code.
        """
        if not text:
            return 0
        word_count = len(text.split())
        indent_chars = len(re.findall(r"[ \t]+", text))
        return int((word_count + indent_chars / 4.0) * coefficient)

    def count_tokens(self, text: str) -> int:
        if text is None:
            text = ""

        if getattr(self, "use_fast_token_estimate", False):
            return self._estimate_tokens_locally(text, self._fast_token_coefficient)

        # Fast in-memory token count caching to prevent redundant tokenizer round-trips
        cache_key = f"{len(text)}:{hash(text)}"
        if not hasattr(self, "_token_count_cache"):
            self._token_count_cache = {}

        cached = self._token_count_cache.get(cache_key)
        if cached is not None:
            return cached

        if self.llm:
            if not getattr(self, "_remote_tokenizer_healthy", True):
                count = len(text) // 4
                self._token_count_cache[cache_key] = count
                return count
            try:
                count = self.llm.count_tokens(text)
                self._remote_tokenizer_healthy = True
                self._token_count_cache[cache_key] = count
                return count
            except Exception:
                self._remote_tokenizer_healthy = False
                count = len(text) // 4
                self._token_count_cache[cache_key] = count
                return count
        raise RuntimeError("LLM binding not initialized.")

    def count_image_tokens(self, image: str) -> int:
        if self.llm: return self.llm.count_image_tokens(image)
        raise RuntimeError("LLM binding not initialized.")

    def get_model_details(self) -> dict:
        if self.llm: return self.llm.get_model_info()
        raise RuntimeError("LLM binding not initialized.")

    def switch_active_model(self, model_name: str) -> bool:
        if self.llm: return self.llm.load_model(model_name)
        raise RuntimeError("LLM binding not initialized.")

    def get_available_llm_bindings(self) -> List[str]:
        return self.llm_binding_manager.get_available_bindings()

    def free_local_binding_resources(self, except_binding: Optional[Any] = None) -> bool:
        """
        Audits all instantiated bindings across all modalities. If any local binding
        (other than except_binding) is holding resources (active daemon/models in RAM/VRAM),
        asks it to unload its models.
        Returns True if any resources were successfully liberated.
        """
        freed = False
        all_instances = (
            list(self.llms.values()) + list(self.ttis.values()) +
            list(self.ttms.values()) + list(self.tts_bindings.values()) +
            list(self.stts.values()) + list(self.ttvs.values())
        )

        for b in all_instances:
            if b is None or b == except_binding:
                continue
            is_loc = getattr(b, "is_local", lambda: False)()
            has_res = getattr(b, "has_active_resources", lambda: False)()
            if is_loc and has_res:
                loaded = getattr(b, "get_loaded_models", lambda: [])()
                b_name = getattr(b, "binding_name", "unknown")
                ASCIIColors.warning(f"[Resource Manager] Asking {b_name} to unload models {loaded} to liberate local VRAM/RAM...")
                try:
                    if b.unload_model():
                        freed = True
                        ASCIIColors.green(f"[Resource Manager] Successfully liberated resources from {b_name}.")
                except Exception as ex:
                    ASCIIColors.warning(f"[Resource Manager] Failed unloading models from {b_name}: {ex}")

        if freed:
            try:
                import gc
                gc.collect()
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        return freed

    def ensure_model_loaded(self, binding: Any, model_name: Optional[str] = None) -> bool:
        """
        Verifies if a model is loaded in the specified binding.
        If it is not loaded, attempts to load it. If loading fails (due to VRAM/RAM),
        coordinates with other local bindings to unload their resources, then retries.
        Remote bindings (is_local() == False) pass through immediately.
        """
        if not binding:
            return False

        if not getattr(binding, "is_local", lambda: False)():
            return True

        target_model = model_name or getattr(binding, "model_name", None)
        if not target_model:
            return True

        if getattr(binding, "is_model_loaded", lambda m=None: False)(target_model):
            return True

        b_name = getattr(binding, "binding_name", "binding")
        ASCIIColors.info(f"[{b_name}] Model '{target_model}' not loaded. Attempting to load...")
        if binding.load_model(target_model):
            return True

        # First attempt failed. Check if any other local bindings are consuming resources
        last_err = getattr(binding, "get_last_error", lambda: "")() or ""
        ASCIIColors.warning(f"[{b_name}] Initial load of '{target_model}' failed ({last_err}). Initiating resource reclamation...")

        freed = self.free_local_binding_resources(except_binding=binding)
        if freed:
            ASCIIColors.info(f"[{b_name}] Resources liberated. Retrying model load for '{target_model}'...")
            time.sleep(1.0)
            if binding.load_model(target_model):
                ASCIIColors.success(f"[{b_name}] Model '{target_model}' loaded successfully after resource reclamation.")
                return True

        ASCIIColors.error(f"[{b_name}] Could not load model '{target_model}'.")
        return False

    def _cooperative_unload_except(self, active_modality: str):
        if not getattr(self, "cooperative_vram_management", False):
            return

        modalities = {
            "llm": self.llm,
            "tts": self.tts,
            "tti": self.tti,
            "stt": self.stt,
            "ttv": self.ttv,
            "ttm": self.ttm,
            "tools": self.tools,
        }
        active_b = modalities.get(active_modality)
        self.free_local_binding_resources(except_binding=active_b)

    def _cooperative_unload_tti(self):
        self._cooperative_unload_except("llm")

    def _cooperative_unload_llm(self):
        self._cooperative_unload_except("tti")

    def has_vision_capability(self, binding: Optional[Any] = None) -> bool:
        """
        Checks if the specified binding (or the currently active LLM) has vision capabilities.
        """
        target_binding = binding or self.llm
        if not target_binding:
            return False

        if getattr(target_binding, "vision_enabled", False) is True:
            return True
        if getattr(target_binding, "supports_vision", False) is True:
            return True
        if getattr(target_binding, "video_enabled", False) is True:
            return True
        if getattr(target_binding, "glm_image_embedding", False) is True:
            return True

        models_dir = getattr(target_binding, "models_dir", None)
        find_mmproj_fn = getattr(target_binding, "_find_mmproj", None)
        model_name = getattr(target_binding, "model_name", None)
        if (
            not hasattr(target_binding, "_mock_return_value")
            and isinstance(models_dir, Path)
            and isinstance(model_name, str)
            and callable(find_mmproj_fn)
        ):
            try:
                model_p = models_dir / model_name
                if model_p.exists() and find_mmproj_fn(model_p) is not None:
                    setattr(target_binding, "vision_enabled", True)
                    return True
            except Exception:
                pass

        child_bindings = getattr(target_binding, "child_bindings", None)
        if isinstance(child_bindings, dict) and child_bindings:
            if any(
                getattr(child, "vision_enabled", False) or getattr(child, "supports_vision", False)
                for child in child_bindings.values()
            ):
                return True

        # The active profile's DECLARED vision flag is authoritative (the user
        # explicitly set VISION_ENABLED=true). It must win over a binding-level
        # probe (e.g. llama.cpp mmproj detection) and over an empty-false
        # router child scan above.
        if hasattr(self, "_active_llm_alias") and self._active_llm_alias in self.llm_model_profiles_registry:
            active_profile = self.llm_model_profiles_registry[self._active_llm_alias]
            if getattr(active_profile, "vision_enabled", False):
                return True

        return False

    def has_native_tools_capability(self, binding: Optional[Any] = None) -> bool:
        """
        Checks if the specified binding (or the currently active LLM) supports
        native tool calling (OpenAI-style ``tools=`` / ``tool_choice=``).

        Resolution order (mirrors ``has_vision_capability``):
          1. ``binding.native_tools_enabled`` (set by ``_instantiate_binding_from_profile``
             from the model profile's ``native_tools_enabled`` hint ORed with the
             binding's own capability probe).
          2. ``binding.supports_native_tools`` (optional alternative attribute some
             bindings may expose).
          3. Router child bindings (``child_bindings`` dict) — True if any child
             exposes the capability.
          4. The active model profile's ``native_tools_enabled`` flag (fallback
             for bindings that do not expose the attribute themselves).

        Callers (chat mixin, agents) SHOULD prefer this accessor over introspecting
        ``type(binding).generate_from_messages`` — the binding is the single source
        of truth for the *resolved* capability.
        """
        target_binding = binding or self.llm
        if not target_binding:
            return False

        if getattr(target_binding, "native_tools_enabled", False) is True:
            return True
        if getattr(target_binding, "supports_native_tools", False) is True:
            return True

        child_bindings = getattr(target_binding, "child_bindings", None)
        if isinstance(child_bindings, dict):
            return any(
                getattr(child, "native_tools_enabled", False)
                or getattr(child, "supports_native_tools", False)
                for child in child_bindings.values()
            )

        if hasattr(self, "_active_llm_alias") and self._active_llm_alias in self.llm_model_profiles_registry:
            active_profile = self.llm_model_profiles_registry[self._active_llm_alias]
            if getattr(active_profile, "native_tools_enabled", False):
                return True

        return False

    def has_video_capability(self, binding: Optional[Any] = None) -> bool:
        """
        Checks if the specified binding (or the currently active LLM) has video input capabilities.
        """
        target_binding = binding or self.llm
        if not target_binding:
            return False

        if getattr(target_binding, "video_enabled", False) is True:
            return True
        if getattr(target_binding, "supports_video", False) is True:
            return True

        child_bindings = getattr(target_binding, "child_bindings", None)
        if isinstance(child_bindings, dict):
            return any(getattr(child, "video_enabled", False) or getattr(child, "supports_video", False)
                       for child in child_bindings.values())

        if hasattr(self, "_active_llm_alias") and self._active_llm_alias in self.llm_model_profiles_registry:
            active_profile = self.llm_model_profiles_registry[self._active_llm_alias]
            if getattr(active_profile, "video_enabled", False):
                return True

        return False

    def find_available_vlm(self) -> Optional[Any]:
        """
        Discovers a vision-capable LLM binding from the instantiated registry,
        model profiles, or router children.
        """
        # 1. Check active LLM router child bindings
        child_bindings = getattr(self.llm, "child_bindings", None) if self.llm else None
        if isinstance(child_bindings, dict):
            for child in child_bindings.values():
                if getattr(child, "vision_enabled", False) or getattr(child, "supports_vision", False):
                    return child

        # 2. Check instantiated models cache
        for alias, binding in self.llms.items():
            if alias != self._active_llm_alias:
                if getattr(binding, "vision_enabled", False) or getattr(binding, "supports_vision", False):
                    return binding

        # 3. Check declared model profiles and instantiate VLM lazily if available
        for alias, profile in self.llm_model_profiles_registry.items():
            if alias != self._active_llm_alias and getattr(profile, "vision_enabled", False):
                vlm_binding = self._instantiate_binding_from_profile(alias, profile, self.llm_binding_manager, "llm")
                if vlm_binding:
                    self.llms[alias] = vlm_binding
                    return vlm_binding

        return None

    def get_or_generate_image_description(self, image: Union[str, Dict[str, Any], bytes]) -> str:
        """
        Generates and caches a textual description of an image using an available VLM in the bundle.
        If no VLM is available, returns a clean summary indicator.
        """
        raw_str = ""
        if isinstance(image, dict):
            raw_str = image.get("data") or image.get("url") or str(image)
        elif isinstance(image, bytes):
            raw_str = base64.b64encode(image).decode("utf-8")
        else:
            raw_str = str(image)

        image_hash = hashlib.sha256(raw_str.encode("utf-8", errors="ignore")).hexdigest()

        if not hasattr(self, "_image_description_cache"):
            self._image_description_cache = {}

        if image_hash in self._image_description_cache:
            return self._image_description_cache[image_hash]

        vlm = self.find_available_vlm()
        if not vlm:
            desc = "[Image attached (non-vision model)]"
            self._image_description_cache[image_hash] = desc
            return desc

        try:
            ASCIIColors.info("[LollmsClient] Non-vision active model detected. Generating image description using VLM...")
            prompt = "Describe this image in detail, including all visible text, layout, objects, and relationships. Be concise, objective, and precise."

            # Format image parameter appropriately for VLM
            img_payload = [raw_str]
            description = ""
            if hasattr(vlm, "generate_text"):
                res = vlm.generate_text(prompt=prompt, images=img_payload, temperature=0.1, n_predict=512)
                description = str(res).strip()
            elif hasattr(vlm, "generate_from_messages"):
                messages = [
                    {"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{raw_str}" if not raw_str.startswith("http") else raw_str}}]}
                ]
                res = vlm.generate_from_messages(messages=messages, temperature=0.1, n_predict=512)
                description = str(res).strip()

            if not description:
                description = "[Image attached]"

            formatted_desc = f"[Image Description: {description}]"
            self._image_description_cache[image_hash] = formatted_desc
            return formatted_desc
        except Exception as e:
            ASCIIColors.warning(f"[LollmsClient] VLM image description generation failed: {e}")
            desc = "[Image attached]"
            self._image_description_cache[image_hash] = desc
            return desc

    def _sanitize_images_for_active_llm(self, text: str, images: Optional[List[Any]]) -> Tuple[str, Optional[List[Any]]]:
        """
        If the active LLM lacks vision, strips all raw images, substitutes descriptions from VLM,
        and appends descriptions to the prompt text.
        """
        if not images:
            return text, None

        if self.has_vision_capability():
            return text, images

        descriptions = []
        for img in images:
            desc = self.get_or_generate_image_description(img)
            descriptions.append(desc)

        desc_block = "\n\n".join(descriptions)
        updated_text = f"{text}\n\n{desc_block}" if text else desc_block
        return updated_text, None

    def _sanitize_messages_for_active_llm(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        If the active LLM lacks vision, strips image blocks and replaces them with cached VLM descriptions.
        """
        if not messages:
            return messages

        if self.has_vision_capability():
            return messages

        sanitized_messages = []
        for msg in messages:
            msg_copy = dict(msg)
            content = msg_copy.get("content", "")

            # 1. Handle structured content list (OpenAI-style text and image_url blocks)
            if isinstance(content, list):
                new_content_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        img_info = part.get("image_url", {})
                        img_data = img_info.get("url", "")
                        if img_data.startswith("data:image"):
                            _, b64 = img_data.split(",", 1)
                            img_data = b64
                        desc = self.get_or_generate_image_description(img_data)
                        new_content_parts.append({"type": "text", "text": desc})
                    else:
                        new_content_parts.append(part)
                msg_copy["content"] = new_content_parts

            # 2. Handle direct images field attached to the message
            if "images" in msg_copy and msg_copy["images"]:
                raw_images = msg_copy.pop("images", [])
                descriptions = [self.get_or_generate_image_description(img) for img in raw_images]
                desc_text = "\n\n".join(descriptions)
                if isinstance(msg_copy["content"], str):
                    msg_copy["content"] = f"{msg_copy['content']}\n\n{desc_text}".strip()
                elif isinstance(msg_copy["content"], list):
                    msg_copy["content"].append({"type": "text", "text": desc_text})

            if "active_images" in msg_copy:
                msg_copy.pop("active_images", None)

            if not self.has_video_capability():
                if "videos" in msg_copy and msg_copy["videos"]:
                    msg_copy.pop("videos", None)
                    vid_note = "[Video attached (non-video model)]"
                    if isinstance(msg_copy["content"], str):
                        msg_copy["content"] = f"{msg_copy['content']}\n\n{vid_note}".strip()
                    elif isinstance(msg_copy["content"], list):
                        msg_copy["content"].append({"type": "text", "text": vid_note})

            sanitized_messages.append(msg_copy)

        return sanitized_messages

    def generate_text(self, *args,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
        **kwargs
    ) -> Union[str, dict]:
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        self._cooperative_unload_except("llm")
        if not self.llm:
            raise RuntimeError("LLM binding not initialized. Cannot use generate_text.")

        if getattr(self.llm, "is_local", lambda: False)():
            self.ensure_model_loaded(self.llm)

        think_arg = kwargs.get("think")
        effort_arg = kwargs.get("reasoning_effort")

        if self.llm:
            reasoning_effort = self.llm.get_effective_reasoning_effort(
                think=think_arg,
                reasoning_effort=effort_arg
            )
        else:
            reasoning_effort = LollmsLLMBinding.normalize_reasoning_effort(
                think_arg, effort_arg
            )

        kwargs.pop("reasoning_summary", None)

        is_thinking_deactivated = (
            think_arg is not True
            or reasoning_effort is None
            or str(reasoning_effort).strip().lower() in ("none", "off", "disabled", "false", "0", "")
        )

        if is_thinking_deactivated:
            kwargs["think"] = False
            kwargs["reasoning_effort"] = None
            m_name = getattr(getattr(self, "llm", None), "model_name", "") or ""
            extra_body = kwargs.setdefault("extra_body", {})
            if isinstance(extra_body, dict):
                extra_body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
                extra_body.setdefault("chat_template_kwargs", {})["thinking"] = False
                if "glm" in m_name.lower():
                    extra_body["thinking"] = {"type": "disabled"}
                else:
                    extra_body["thinking"] = False
        else:
            kwargs["think"] = True
            kwargs["reasoning_effort"] = reasoning_effort

        ASCIIColors.debug(
            f"[LollmsClient.generate_text] think={kwargs.get('think')} (input: {think_arg}), "
            f"reasoning_effort={kwargs.get('reasoning_effort')} (input: {effort_arg})"
        )

        # Non-vision model image stripping and VLM substitution
        prompt: str = str(kwargs.get("prompt", args[0] if len(args) > 0 else "") or "")
        images = cast(Optional[List[Any]], kwargs.get("images"))
        if images is not None or not self.has_vision_capability():
            new_prompt, new_images = self._sanitize_images_for_active_llm(prompt, images)
            if "prompt" in kwargs:
                kwargs["prompt"] = new_prompt
            elif len(args) > 0:
                args = (new_prompt,) + args[1:]
            if "images" in kwargs:
                kwargs["images"] = new_images

        return self.llm.generate_text(*args, **kwargs)  # type: ignore

    def generate(self, *args,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
        **kwargs
    ) -> Union[str, dict]:
        return self.generate_text(*args, tools=tools, tool_choice=tool_choice, **kwargs)

    def generate_from_messages(self, *args,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
        **kwargs
    ) -> Union[str, dict]:
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        self._cooperative_unload_except("llm")
        if not self.llm:
            raise RuntimeError("LLM binding not initialized. Cannot use generate_from_messages.")

        if getattr(self.llm, "is_local", lambda: False)():
            self.ensure_model_loaded(self.llm)

        think_arg = kwargs.get("think")
        effort_arg = kwargs.get("reasoning_effort")

        if self.llm:
            reasoning_effort = self.llm.get_effective_reasoning_effort(
                think=think_arg,
                reasoning_effort=effort_arg
            )
        else:
            reasoning_effort = LollmsLLMBinding.normalize_reasoning_effort(
                think_arg, effort_arg
            )

        kwargs.pop("reasoning_summary", None)

        is_thinking_deactivated = (
            think_arg is not True
            or reasoning_effort is None
            or str(reasoning_effort).strip().lower() in ("none", "off", "disabled", "false", "0", "")
        )

        if is_thinking_deactivated:
            kwargs["think"] = False
            kwargs["reasoning_effort"] = None
            m_name = getattr(getattr(self, "llm", None), "model_name", "") or ""
            extra_body = kwargs.setdefault("extra_body", {})
            if isinstance(extra_body, dict):
                extra_body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
                extra_body.setdefault("chat_template_kwargs", {})["thinking"] = False
                if "glm" in m_name.lower():
                    extra_body["thinking"] = {"type": "disabled"}
                else:
                    extra_body["thinking"] = False
        else:
            kwargs["think"] = True
            kwargs["reasoning_effort"] = reasoning_effort

        ASCIIColors.debug(
            f"[LollmsClient.generate_from_messages] think={kwargs.get('think')} (input: {think_arg}), "
            f"reasoning_effort={kwargs.get('reasoning_effort')} (input: {effort_arg})"
        )

        # Non-vision model message sanitization and VLM substitution
        messages: List[Dict[str, Any]] = cast(List[Dict[str, Any]], kwargs.get("messages", args[0] if len(args) > 0 else []))
        if messages:
            sanitized_messages = self._sanitize_messages_for_active_llm(messages)
            if "messages" in kwargs:
                kwargs["messages"] = sanitized_messages
            elif len(args) > 0:
                args = (sanitized_messages,) + args[1:]

        images = kwargs.get("images")
        if images is not None:
            _, new_images = self._sanitize_images_for_active_llm("", cast(List[Any], images))
            kwargs["images"] = new_images

        return self.llm.generate_from_messages(*args, **kwargs)  # type: ignore

    def generate_with_tools(
        self,
        prompt: str,
        tools: List[Union[str, Path, Dict[str, Any]]],
        system_prompt: str = "",
        temperature: float = 0.7,
        n_predict: Optional[int] = None,
        max_tool_rounds: int = 10,
        streaming_callback: Optional[Callable] = None,
        auto_execute: bool = True,
        **extra,
    ) -> Dict[str, Any]:
        """
        Generate a response with access to tools (file-based or inline).
        """

        if self.llm is None:
            raise RuntimeError("LLM binding not initialized.")

        # ── 1. Build unified tool registry ──────────────────────────────
        tools_mgr = ToolsManager()
        inline_tools = tools_mgr.build_inline_tools_dict(tools)

        if not inline_tools:
            # No valid tools — fall back to plain generation
            return {
                "response": self.generate_text(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    n_predict=n_predict,
                    streaming_callback=streaming_callback,
                    **extra,
                ),
                "tool_calls": [],
                "tool_results": [],
                "rounds": 0,
            }

        # ── 2. Build tool descriptions for the system prompt ──────────────
        tool_descriptions: List[str] = []
        for name, spec in inline_tools.items():
            params = spec.get("parameters", [])
            param_sig = ", ".join([f"{p.get('name', 'param')}: {p.get('type', 'any')}" for p in params]) if params else ""
            param_details = []
            for p in params:
                opt = " (optional)" if p.get("optional") else ""
                param_details.append(f"`{p.get('name', 'param')}: {p.get('type', 'any')}`{opt}")
            param_desc = ", ".join(param_details) if param_details else "none"
            desc = (spec.get("description") or f"Execute {name}").strip()

            tool_entry = (
                f"#### 🛠️ **`{name}`**\n"
                f"- **Signature**: `{name}({param_sig})`\n"
                f"- **Parameters**: {param_desc}\n"
                f"- **Description**:\n  {desc}\n"
            )
            tool_descriptions.append(tool_entry)

        tool_header = (
            "=== TOOL USE - MANDATORY FORMAT ===\n"
            "You have external tools. To use one you MUST use EXACTLY this format:\n"
            f"{render_tool_call_syntax_example('tool_name', [('key', 'value')])}\n\n"
            "CRITICAL RULES:\n"
            "1. The tool name goes in the `name` attribute of the <tool> tag.\n"
            "2. Each parameter is its OWN child tag; the tag name IS the parameter name.\n"
            "3. Write parameter bodies RAW and VERBATIM - no quotes, no braces, no "
            "escaping. Real newlines inside a code/SQL body are correct.\n"
            "4. NO markdown code fences (no ```json).\n"
            "5. NO explanations before or after the tool call.\n"
            "6. ONLY output the <tool> block when calling a tool.\n"
            "7. One tool call per response turn.\n"
            "8. After calling ALL needed tools, write your final answer.\n"
            "9. If the user explicitly asks you to use a tool, USE IT.\n"
            "=== END TOOL USE RULES ===\n\n"
            "### Available Tools:\n\n"
        )

        tool_block = tool_header + "\n".join(tool_descriptions) + "\n=== END TOOLS AVAILABLE ===\n"

        # ── 3. Prepare conversation state ─────────────────────────────────
        full_system = system_prompt.rstrip()
        if full_system:
            full_system += "\n\n"
        full_system += tool_block

        conversation: List[Dict[str, str]] = [
            {"role": "system", "content": full_system},
            {"role": "user", "content": prompt},
        ]

        all_tool_calls: List[Dict[str, Any]] = []
        all_tool_results: List[Dict[str, Any]] = []
        rounds = 0

        # ── 4. Agentic loop ───────────────────────────────────────────────
        while rounds < max_tool_rounds:
            rounds += 1

            # Generate response
            gen_kwargs: Dict[str, Any] = {
                "temperature": temperature,
                "n_predict": n_predict,
                **extra,
            }
            if streaming_callback:
                gen_kwargs["streaming_callback"] = streaming_callback

            try:
                raw_response = self.generate_from_messages(
                    messages=conversation,
                    **gen_kwargs,
                )
            except Exception as e:
                if self.debug:
                    trace_exception(e)
                ASCIIColors.error(f"generate_with_tools: generation failed: {e}")
                return {
                    "response": f"[Error during generation: {e}]",
                    "tool_calls": all_tool_calls,
                    "tool_results": all_tool_results,
                    "rounds": rounds,
                }

            if not isinstance(raw_response, str):
                raw_response = str(raw_response) if raw_response is not None else ""

            # ── 5. Parse tool calls (fully-XML grammar) ──────────────────────
            tool_call_pattern = re.compile(
                r'<tool\b[^>]*>.*?</tool\s*>',
                re.DOTALL | re.IGNORECASE,
            )
            matches = list(tool_call_pattern.finditer(raw_response))

            raw_tool_block = None
            visible_response = raw_response.strip()

            if matches:
                match = matches[0]
                raw_tool_block = match.group(0)
                visible_response = raw_response[:match.start()].strip()

            if not raw_tool_block:
                cleaned = tool_call_pattern.sub('', raw_response).strip()
                return {
                    "response": cleaned,
                    "tool_calls": all_tool_calls,
                    "tool_results": all_tool_results,
                    "rounds": rounds,
                }

            conversation.append({"role": "assistant", "content": raw_tool_block})

            call_data = parse_tool_call_text(raw_tool_block, repair_json=repair_llm_json)
            if not call_data or not str(call_data.get("name") or "").strip():
                ASCIIColors.warning(
                    f"Failed to parse tool call: {raw_tool_block[:200]!r}"
                )
                conversation.append({
                    "role": "user",
                    "content": (
                        "Error: unparseable tool call. Expected:\n"
                        + render_tool_call_syntax_example("tool_name", [("param", "value")])
                    ),
                })
                continue

            tool_name = call_data.get("name", "")
            tool_params = call_data.get("parameters", {})

            call_record = {
                "round": rounds,
                "name": tool_name,
                "parameters": tool_params,
                "raw": raw_tool_block,
            }
            all_tool_calls.append(call_record)

            if not auto_execute:
                return {
                    "response": visible_response,
                    "tool_calls": all_tool_calls,
                    "tool_results": all_tool_results,
                    "pending_tool": call_record,
                    "rounds": rounds,
                }

            # ── 6. Execute tool ─────────────────────────────────────────────
            if tool_name not in inline_tools:
                error_msg = f"Error: Tool '{tool_name}' not found in registry."
                ASCIIColors.warning(error_msg)
                result = {"error": error_msg, "success": False}
            else:
                tool_spec = inline_tools[tool_name]
                fn = tool_spec.get("callable")
                if not callable(fn):
                    error_msg = f"Error: Tool '{tool_name}' has no callable."
                    ASCIIColors.warning(error_msg)
                    result = {"error": error_msg, "success": False}
                else:
                    try:
                        try:
                            result = fn(**tool_params)
                        except TypeError as te:
                            if "unexpected keyword argument" in str(te):
                                result = fn(tool_params)
                            else:
                                raise

                        if isinstance(result, str):
                            result = {"output": result, "success": True}
                        elif not isinstance(result, dict):
                            result = {"output": str(result), "success": True}

                    except Exception as e:
                        error_msg = f"Error executing {tool_name}: {e}"
                        if self.debug:
                            trace_exception(e)
                            ASCIIColors.warning(error_msg)
                        result = {"error": error_msg, "success": False}

            result_record = {
                "round": rounds,
                "name": tool_name,
                "result": result,
            }
            all_tool_results.append(result_record)

            if isinstance(result, dict) and result.get("success"):
                result_text = result.get("output", json.dumps(result, indent=2))
            else:
                result_text = json.dumps(result, indent=2, ensure_ascii=False)

            max_result_len = 4000
            if len(result_text) > max_result_len:
                result_text = result_text[:max_result_len] + f"\n... [{len(result_text) - max_result_len} chars truncated]"

            conversation.append({
                "role": "user",
                "content": (
                    f'<tool_result name="{tool_name}">\n'
                    f"{result_text}\n"
                    f"</tool_result>"
                ),
            })

        # ── 7. Max rounds exceeded — force final answer ───────────────────
        ASCIIColors.warning(f"generate_with_tools: max rounds ({max_tool_rounds}) exceeded")
        conversation.append({
            "role": "user",
            "content": (
                "[SYSTEM] Maximum tool rounds reached. "
                "Provide your final answer now without calling any more tools."
            ),
        })

        try:
            final_response = self.generate_from_messages(
                messages=conversation,
                temperature=temperature,
                n_predict=n_predict,
                **{k: v for k, v in extra.items() if k not in ("temperature", "n_predict")},
            )
        except Exception as e:
            final_response = f"[Error generating final answer: {e}]"

        cleaned = tool_call_pattern.sub('', str(final_response)).strip()
        return {
            "response": cleaned,
            "tool_calls": all_tool_calls,
            "tool_results": all_tool_results,
            "rounds": rounds,
        }

    def chat(self, discussion, *args, **kwargs) -> Union[str, dict]:
        self._cooperative_unload_tti()
        if discussion:
            images = kwargs.get("images")
            if images is not None:
                ASCIIColors.debug(f"[LollmsClient.chat] Forwarding 'images' to binding: count={len(images)}, types={[type(img).__name__ for img in images[:5]]}")
            else:
                ASCIIColors.debug("[LollmsClient.chat] No 'images' parameter found in kwargs")
            return discussion.chat(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def embed(self, *args, **kwargs):
        if self.llm: return self.llm.embed(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def get_ctx_size(self, model_name: Optional[str] = None) -> Optional[int]:
        """
        Retrieves the context size for the active model.
        Delegates directly to the active LLM binding.
        """
        if self.llm:
            active_model = model_name or getattr(self.llm, "model_name", "default")
            cache_key = f"ctx_size_{active_model}"

            if not hasattr(self, "_ctx_size_cache"):
                self._ctx_size_cache = {}

            if cache_key in self._ctx_size_cache:
                return self._ctx_size_cache[cache_key]

            try:
                ctx_size = self.llm.get_ctx_size(model_name)
                if ctx_size and ctx_size > 0:
                    self._ctx_size_cache[cache_key] = ctx_size
                    return ctx_size
                self._ctx_size_cache[cache_key] = 32000
                return 32000
            except Exception:
                if cache_key not in self._ctx_size_cache:
                    self._ctx_size_cache[cache_key] = 32000
                    return 32000
                return self._ctx_size_cache[cache_key]
        return 4096

    def list_models(self) -> List[Any]:
        models: List[Any] = []
        if self.llm: models += self.llm.list_models()
        if self.tti: models += self.tti.list_models()
        if self.tts: models += self.tts.list_models()
        if self.stt: models += self.stt.list_models()
        if self.ttm: models += self.ttm.list_models()
        if self.ttv: models += self.ttv.list_models()
        if self.tools and hasattr(self.tools, "list_models"): models += self.tools.list_models()
        return models

    def get_tti_engine_status(self) -> Optional[Dict[str, Any]]:
        """
        Returns a structured status report of the TTI engine without raising errors.
        Used by configuration wizards and chat interfaces to verify image readiness.
        """
        if self.tti is None:
            # Lazy-recovery attempt: if profiles exist but binding failed silently,
            # attempt to switch to the first available profile once.
            if self.tti_model_profiles_registry:
                first_alias = next(iter(self.tti_model_profiles_registry))
                ASCIIColors.warning(
                    f"[LollmsClient] TTI binding is None. Attempting lazy re-instantiation of '{first_alias}'..."
                )
                if self.switch_tti(first_alias):
                    ASCIIColors.success(f"[LollmsClient] Lazy TTI recovery succeeded for '{first_alias}'.")
                else:
                    ASCIIColors.error(f"[LollmsClient] TTI lazy re-instantiation failed for '{first_alias}'.")
                    return {
                        "status": "instantiation_failed",
                        "binding": None,
                        "models": [],
                        "error": self._binding_init_errors.get("tti", "Unknown initialization error")
                    }
            else:
                return {
                    "status": "unconfigured",
                    "binding": None,
                    "models": [],
                    "error": "No TTI model profiles registered"
                }

        # Binding object exists; verify model availability.
        try:
            models = self.tti.list_models()
            return {
                "status": "ready" if models else "no_models",
                "binding": type(self.tti).__name__,
                "models": models,
                "error": None
            }
        except Exception as ex:
            trace_exception(ex)
            return {
                "status": "listing_failed",
                "binding": type(self.tti).__name__,
                "models": [],
                "error": str(ex)
            }

    def listMountedPersonalities(self) -> Union[List[Dict], Dict]:
        if self.llm:
            fn = getattr(self.llm, "lollms_listMountedPersonalities", None)
            if callable(fn):
                return fn()
        return {"status": False, "error": "Functionality not available for the current binding"}

    # --- High Level Text Operations (Delegated to LLM Binding) ---
    def generate_codes(self, *args, **kwargs):
        if self.llm: return self.llm.tp.generate_codes(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def generate_code(self, *args, **kwargs):
        if self.llm: return self.llm.tp.generate_code(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def update_code(self, *args, **kwargs):
        if self.llm:
            return getattr(self.llm.tp, "update_code")(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def generate_structured_content(self, *args, **kwargs) -> dict:
        if self.llm:
            result = self.llm.tp.generate_structured_content(*args, **kwargs)
            return result if isinstance(result, dict) else {}
        raise RuntimeError("LLM binding not initialized.")

    def generate_structured_content_pydantic(self, *args, **kwargs):
        if self.llm:
            return getattr(self.llm.tp, "generate_structured_content_pydantic")(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def yes_no(self, *args, **kwargs):
        if self.llm: return self.llm.tp.yes_no(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def multichoice_question(self, *args, **kwargs):
        if self.llm: return self.llm.tp.multichoice_question(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def multichoice_ranking(self, *args, **kwargs):
        if self.llm: return self.llm.tp.multichoice_ranking(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def extract_code_blocks(self, *args, **kwargs):
        if self.llm: return self.llm.tp.extract_code_blocks(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def extract_thinking_blocks(self, *args, **kwargs):
        if self.llm: return self.llm.tp.extract_thinking_blocks(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def remove_thinking_blocks(self, *args, **kwargs):
        if self.llm: return self.llm.tp.remove_thinking_blocks(*args, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    # --- Wrappers for other Modality Bindings ---
    def install_model(self, model_name: str, modality: str = "tti", **kwargs) -> dict:
        """Install/download a model on the specified modality.

        Normalises the model identity across bindings: *model_name* may be a
        canonical zoo id (``binding:repo/file``), a repo filename, a flat
        index, or a legacy name. When no live binding is mounted the unified
        :class:`~lollms_client.lollms_model_installer.LocalModelInstaller` is
        used so "install model X" works identically from any app.
        """
        binding = getattr(self, modality, None)
        if binding is not None:
            if hasattr(binding, "install_model"):
                try:
                    return binding.install_model(model_name, **kwargs)
                except TypeError:
                    pass
            if hasattr(binding, "pull_model"):
                return binding.pull_model(model_name, **kwargs)

        # Fallback: unified installer (no binding mounted yet).
        try:
            from lollms_client.lollms_model_installer import LocalModelInstaller
            installer = LocalModelInstaller()
            entries = installer.list(modality=modality, only_fitting=False)
            target = None
            key = str(model_name)
            for e in entries:
                if e.id == key or e.title == key or e.family == key or any(
                    a.filename == key for a in e.artifacts
                ):
                    target = e
                    break
            if target is None and isinstance(model_name, int) and 0 <= model_name < len(entries):
                target = entries[model_name]
            if target is None:
                return {"status": False, "message": f"Model '{model_name}' not found in zoo."}
            cfg = kwargs.get("config_map")
            last = {}
            for ev in installer.install(target, config_map=cfg, progress_callback=kwargs.get("progress_callback")):
                last = ev
            return {"status": last.get("error") is None,
                    "message": last.get("message", ""), "entry": target.to_dict()}
        except Exception as e:
            raise RuntimeError(
                f"Modality '{modality}' binding not initialized or does not support "
                f"install_model ({e})."
            )

    def pull_model(self, model_name: str, modality: str = "tti", **kwargs) -> dict:
        """Alias for install_model."""
        return self.install_model(model_name, modality=modality, **kwargs)

    def ensure_tti(self, alias: Optional[str] = None) -> bool:
        """
        Ensures the TTI binding is instantiated. If None and profiles exist,
        attempts lazy mounting using the default or first available profile.
        Returns True if tti is ready after this call.
        """
        if self.tti is not None:
            return True
        if not self.tti_model_profiles_registry:
            return False

        target_alias = alias if (alias and alias in self.tti_model_profiles_registry) else next(
            (a for a, p in self.tti_model_profiles_registry.items() if p.is_default),
            next(iter(self.tti_model_profiles_registry))
        )
        ASCIIColors.warning(
            f"[LollmsClient] TTI binding is None. Attempting lazy mount of '{target_alias}'..."
        )
        success = self.switch_tti(target_alias)
        if success:
            ASCIIColors.success(f"[LollmsClient] Lazy TTI mount succeeded for '{target_alias}'.")
        else:
            err = self._binding_init_errors.get("tti", "Unknown error")
            ASCIIColors.error(f"[LollmsClient] Lazy TTI mount failed for '{target_alias}': {err}")
        return success

    def generate_image(self, *args, **kwargs):
        self._cooperative_unload_except("tti")
        if not self.ensure_tti():
            raise RuntimeError("TTI binding not initialized and no profiles available for lazy mounting.")
        return self.tti.generate_image(*args, **kwargs)

    def edit_image(self, *args, **kwargs):
        self._cooperative_unload_except("tti")
        if not self.ensure_tti():
            raise RuntimeError("TTI binding not initialized and no profiles available for lazy mounting.")
        return self.tti.edit_image(*args, **kwargs)

    # --- 🎵 Music / Speech / Video Generation & Editing Facade (chat-mixin tags) ---

    def ensure_tts(self, alias: Optional[str] = None) -> bool:
        """
        Ensures the TTS binding is instantiated. If None and profiles exist,
        attempts lazy mounting using the default or first available profile.
        Returns True if tts is ready after this call.
        """
        if self.tts is not None:
            return True
        if not self.tts_model_profiles_registry:
            return False

        target_alias = alias if (alias and alias in self.tts_model_profiles_registry) else next(
            (a for a, p in self.tts_model_profiles_registry.items() if p.is_default),
            next(iter(self.tts_model_profiles_registry))
        )
        ASCIIColors.warning(
            f"[LollmsClient] TTS binding is None. Attempting lazy mount of '{target_alias}'..."
        )
        success = self.switch_tts(target_alias)
        if success:
            ASCIIColors.success(f"[LollmsClient] Lazy TTS mount succeeded for '{target_alias}'.")
        else:
            err = self._binding_init_errors.get("tts", "Unknown error")
            ASCIIColors.error(f"[LollmsClient] Lazy TTS mount failed for '{target_alias}': {err}")
        return success

    def ensure_ttm(self, alias: Optional[str] = None) -> bool:
        """
        Ensures the TTM binding is instantiated. If None and profiles exist,
        attempts lazy mounting using the default or first available profile.
        Returns True if ttm is ready after this call.
        """
        if self.ttm is not None:
            return True
        if not self.ttm_model_profiles_registry:
            return False

        target_alias = alias if (alias and alias in self.ttm_model_profiles_registry) else next(
            (a for a, p in self.ttm_model_profiles_registry.items() if p.is_default),
            next(iter(self.ttm_model_profiles_registry))
        )
        ASCIIColors.warning(
            f"[LollmsClient] TTM binding is None. Attempting lazy mount of '{target_alias}'..."
        )
        success = self.switch_ttm(target_alias)
        if success:
            ASCIIColors.success(f"[LollmsClient] Lazy TTM mount succeeded for '{target_alias}'.")
        else:
            err = self._binding_init_errors.get("ttm", "Unknown error")
            ASCIIColors.error(f"[LollmsClient] Lazy TTM mount failed for '{target_alias}': {err}")
        return success

    def ensure_ttv(self, alias: Optional[str] = None) -> bool:
        """
        Ensures the TTV binding is instantiated. If None and profiles exist,
        attempts lazy mounting using the default or first available profile.
        Returns True if ttv is ready after this call.
        """
        if self.ttv is not None:
            return True
        if not self.ttv_model_profiles_registry:
            return False

        target_alias = alias if (alias and alias in self.ttv_model_profiles_registry) else next(
            (a for a, p in self.ttv_model_profiles_registry.items() if p.is_default),
            next(iter(self.ttv_model_profiles_registry))
        )
        ASCIIColors.warning(
            f"[LollmsClient] TTV binding is None. Attempting lazy mount of '{target_alias}'..."
        )
        success = self.switch_ttv(target_alias)
        if success:
            ASCIIColors.success(f"[LollmsClient] Lazy TTV mount succeeded for '{target_alias}'.")
        else:
            err = self._binding_init_errors.get("ttv", "Unknown error")
            ASCIIColors.error(f"[LollmsClient] Lazy TTV mount failed for '{target_alias}': {err}")
        return success

    def _ensure_modality_binding(self, modality: str, alias: Optional[str] = None) -> bool:
        """Generic alias-aware lazy mount for a modality binding.

        Shared implementation for the per-modality ``ensure_*`` helpers so every
        modality (including STT/RAG/CONNECTION/TOOLS) resolves consistently and
        honours an explicit profile alias instead of always mounting the default.
        """
        attr = modality.lower()
        registry = getattr(self, f"{attr}_model_profiles_registry", {})
        current = getattr(self, attr, None)
        if current is not None:
            return True
        if not registry:
            return False

        target_alias = alias if (alias and alias in registry) else next(
            (a for a, p in registry.items() if p.is_default),
            next(iter(registry)),
        )
        ASCIIColors.warning(
            f"[LollmsClient] {modality.upper()} binding is None. "
            f"Attempting lazy mount of '{target_alias}'..."
        )
        # The LLM switch method is named ``switch_model`` (not ``switch_llm``).
        switch_name = "switch_model" if attr == "llm" else f"switch_{attr}"
        switch_fn = getattr(self, switch_name, None)
        if not callable(switch_fn):
            return False
        success = switch_fn(target_alias)
        if success:
            ASCIIColors.success(
                f"[LollmsClient] Lazy {modality.upper()} mount succeeded for '{target_alias}'."
            )
        else:
            err = self._binding_init_errors.get(attr, "Unknown error")
            ASCIIColors.error(
                f"[LollmsClient] Lazy {modality.upper()} mount failed for '{target_alias}': {err}"
            )
        return success

    def ensure_stt(self, alias: Optional[str] = None) -> bool:
        """Ensure the STT binding is instantiated, mounting it lazily if needed."""
        return self._ensure_modality_binding("stt", alias)

    def ensure_rag(self, alias: Optional[str] = None) -> bool:
        """Ensure the RAG binding is instantiated, mounting it lazily if needed."""
        return self._ensure_modality_binding("rag", alias)

    def ensure_connection(self, alias: Optional[str] = None) -> bool:
        """Ensure the CONNECTION binding is instantiated, mounting it lazily if needed."""
        return self._ensure_modality_binding("connection", alias)

    def ensure_tools(self, alias: Optional[str] = None) -> bool:
        """Ensure the TOOLS binding is instantiated, mounting it lazily if needed."""
        return self._ensure_modality_binding("tools", alias)

    def ensure_secrets(self, alias: Optional[str] = None) -> bool:
        """Ensure the SECRET binding is instantiated, mounting it lazily if needed."""
        return self._ensure_modality_binding("secrets", alias)

    def get_modality_binding(self, modality: str, alias: Optional[str] = None):
        """Return a mounted binding instance for *modality*, mounting on demand.

        Decorrelated accessor: never read ``self.<modality>`` directly when the
        binding may be lazily loaded — use this instead.
        """
        attr = modality.lower()
        ensure_fn = getattr(self, f"ensure_{attr}", None)
        if callable(ensure_fn):
            try:
                ensure_fn(alias)
            except TypeError:
                ensure_fn()
        return getattr(self, attr, None)

    def generate_music(self, *args, **kwargs):
        self._cooperative_unload_except("ttm")
        if not self.ensure_ttm():
            raise RuntimeError("TTM binding not initialized and no profiles available for lazy mounting.")
        return self.ttm.generate_music(*args, **kwargs)

    def edit_music(self, *args, **kwargs):
        self._cooperative_unload_except("ttm")
        if not self.ensure_ttm():
            raise RuntimeError("TTM binding not initialized and no profiles available for lazy mounting.")
        edit_fn = getattr(self.ttm, "edit_music", None)
        if not callable(edit_fn):
            raise RuntimeError(
                "The active TTM binding does not support music editing (no 'edit_music' method)."
            )
        return edit_fn(*args, **kwargs)

    def generate_speech(self, *args, **kwargs):
        self._cooperative_unload_except("tts")
        if not self.ensure_tts():
            raise RuntimeError("TTS binding not initialized and no profiles available for lazy mounting.")
        return self.tts.generate_audio(*args, **kwargs)

    def edit_speech(self, *args, **kwargs):
        self._cooperative_unload_except("tts")
        if not self.ensure_tts():
            raise RuntimeError("TTS binding not initialized and no profiles available for lazy mounting.")
        edit_fn = getattr(self.tts, "edit_audio", None) or getattr(self.tts, "edit_speech", None)
        if not callable(edit_fn):
            raise RuntimeError(
                "The active TTS binding does not support speech editing (no 'edit_audio'/'edit_speech' method)."
            )
        return edit_fn(*args, **kwargs)

    def generate_video(self, *args, **kwargs):
        self._cooperative_unload_except("ttv")
        if not self.ensure_ttv():
            raise RuntimeError("TTV binding not initialized and no profiles available for lazy mounting.")
        return self.ttv.generate_video(*args, **kwargs)

    def edit_video(self, *args, **kwargs):
        self._cooperative_unload_except("ttv")
        if not self.ensure_ttv():
            raise RuntimeError("TTV binding not initialized and no profiles available for lazy mounting.")
        edit_fn = getattr(self.ttv, "edit_video", None)
        if not callable(edit_fn):
            raise RuntimeError(
                "The active TTV binding does not support video editing (no 'edit_video' method)."
            )
        return edit_fn(*args, **kwargs)

    def generate_omni(self, *args, **kwargs):
        """
        Unified TTI/Omni generation. Returns a TTIGenerationResult
        (images list + optional text) instead of raw bytes.
        Falls back cleanly for legacy bindings since the base class
        provides a default generate() wrapper.
        """
        self._cooperative_unload_except("tti")
        if self.tti:
            return self.tti.generate(*args, **kwargs)
        raise RuntimeError("TTI binding not initialized.")

    def send_connection_message(self, content: str, channel_alias: Optional[str] = None, sender_name: Optional[str] = None, **kwargs):
        """
        Send a message via a connection binding.
        """
        if channel_alias and channel_alias != self._active_connection_alias:
            self.switch_connection(channel_alias)

        if self.connection:
            return self.connection.send_message(content, sender_name=sender_name, **kwargs)
        raise RuntimeError(
            "Connection binding not initialized. Configure connection_binding_name or connection_model_profiles."
        )

    def list_connection_channels(self) -> list:
        """List available channels on the active connection binding."""
        if self.connection:
            return self.connection.list_channels()
        return []

    # --- Delegated RAG Operations ---

    def query_rag(
        self,
        query: str,
        top_k: int = 5,
        store_alias: Optional[str] = None,
        hybrid: bool = True,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        """
        Executes a query against the active or specified RAG data store.
        """
        if store_alias and store_alias != self._active_rag_alias:
            self.switch_rag(store_alias)

        if not self.rag:
            raise RuntimeError("RAG binding not initialized. Configure rag_binding_name or rag_binding_profiles.")

        if hybrid and hasattr(self.rag, "hybrid_query"):
            return self.rag.hybrid_query(query, top_k=top_k, **kwargs)
        return self.rag.query(query, top_k=top_k, **kwargs)

    def add_document_to_rag(
        self,
        file_path: Union[str, Path],
        store_alias: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any
    ) -> bool:
        """
        Ingests a document file into the active or specified RAG data store.
        """
        if store_alias and store_alias != self._active_rag_alias:
            self.switch_rag(store_alias)

        if not self.rag:
            raise RuntimeError("RAG binding not initialized. Configure rag_binding_name or rag_binding_profiles.")

        return self.rag.add_document(file_path, metadata=metadata, **kwargs)

    def add_text_to_rag(
        self,
        text: str,
        unique_id: Optional[str] = None,
        store_alias: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any
    ) -> bool:
        """
        Ingests text into the active or specified RAG data store.
        """
        if store_alias and store_alias != self._active_rag_alias:
            self.switch_rag(store_alias)

        if not self.rag:
            raise RuntimeError("RAG binding not initialized. Configure rag_binding_name or rag_binding_profiles.")

        return self.rag.add_text(text, unique_id=unique_id, metadata=metadata, **kwargs)

    def query_sparql(
        self,
        sparql_query: str,
        store_alias: Optional[str] = None,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """
        Executes a SPARQL 1.1 query on the active or specified RAG knowledge graph.
        """
        if store_alias and store_alias != self._active_rag_alias:
            self.switch_rag(store_alias)

        if not self.rag:
            raise RuntimeError("RAG binding not initialized. Configure rag_binding_name or rag_binding_profiles.")

        return self.rag.query_sparql(sparql_query, **kwargs)

    def get_rag_info(self, store_alias: Optional[str] = None) -> Dict[str, Any]:
        """
        Retrieves database diagnostic statistics and metadata from the active RAG store.
        """
        if store_alias and store_alias != self._active_rag_alias:
            self.switch_rag(store_alias)

        if not self.rag:
            return {"error": "RAG binding not initialized."}

        return self.rag.get_database_info()

    def generate_audio(self, *args, **kwargs):
        self._cooperative_unload_except("tts")
        if self.tts: return self.tts.generate_audio(*args, **kwargs)
        raise RuntimeError("TTS binding not initialized.")

    def generate_speech(self, *args, **kwargs):
        """Alias for generate_audio (speech synthesis via the active TTS binding)."""
        return self.generate_audio(*args, **kwargs)

    def transcribe_audio(self, *args, **kwargs):
        self._cooperative_unload_except("stt")
        if self.stt: return self.stt.transcribe_audio(*args, **kwargs)
        raise RuntimeError("STT binding not initialized.")

    def transcribe_audio_with_diarization(self, *args, **kwargs):
        """
        Transcribes audio with speaker diarization, identifying distinct speakers,
        mapping them to ordered participants or biometric voice samples, and
        returning a list of dialogue turns.
        """
        self._cooperative_unload_except("stt")
        if self.stt:
            return self.stt.transcribe_audio_with_diarization(*args, **kwargs)
        raise RuntimeError("STT binding not initialized.")

    def generate_video(self, *args, **kwargs):
        self._cooperative_unload_except("ttv")
        if not self.ensure_ttv():
            raise RuntimeError("TTV binding not initialized and no profiles available for lazy mounting.")
        return self.ttv.generate_video(*args, **kwargs)

    def generate_music(self, *args, **kwargs):
        self._cooperative_unload_except("ttm")
        if self.ttm: return self.ttm.generate_music(*args, **kwargs)
        raise RuntimeError("TTM binding not initialized.")

    def generate_song(self, *args, **kwargs):
        self._cooperative_unload_except("ttm")
        if self.ttm: return self.ttm.generate_song(*args, **kwargs)
        raise RuntimeError("TTM binding not initialized.")

    def generate_song_from_lyrics(self, *args, **kwargs):
        self._cooperative_unload_except("ttm")
        if self.ttm: return self.ttm.generate_song_from_lyrics(*args, **kwargs)
        raise RuntimeError("TTM binding not initialized.")

    def long_context_processing(self, text_to_process: str, contextual_prompt: str, **kwargs) -> str:
        if self.llm:
            return self.llm.tp.long_context_processing(text_to_process, contextual_prompt, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def generate_with_tag(self, prompt:str, tag:str, **kwargs):
        if self.llm:
            return self.llm.tp.generate_with_tag(prompt, tag, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def generate_with_tags(self, prompt:str, **kwargs):
        if self.llm:
            return self.llm.tp.generate_with_tags(prompt, **kwargs)
        raise RuntimeError("LLM binding not initialized.")

    def cancel(self) -> None:
        """Signal the active LLM binding to abort generation immediately."""
        if self.llm and hasattr(self.llm, "cancel"):
            self.llm.cancel()

    def save_config(self, path, format: str = "yaml") -> Path:
        """
        Serializes the live Two-Tier Profile Architecture to a portable file.
        """
        import yaml as _yaml

        if format != "yaml":
            raise ValueError(f"Unsupported config format: {format!r}. Only 'yaml' is supported.")

        def _binding_dict(p: "LollmsBindingProfile") -> Dict[str, Any]:
            out: Dict[str, Any] = {
                "binding_name": p.binding_name,
                "binding_config": dict(p.binding_config or {}),
                "is_default": p.is_default,
            }
            if p.video_enabled:
                out["video_enabled"] = p.video_enabled
            if p.image_token_cost != 256:
                out["image_token_cost"] = p.image_token_cost
            if p.thinking_enabled:
                out["thinking_enabled"] = p.thinking_enabled
            if p.supported_reasoning_efforts and p.supported_reasoning_efforts != ["low", "medium", "high"]:
                out["supported_reasoning_efforts"] = list(p.supported_reasoning_efforts)
            if p.default_reasoning_effort:
                out["default_reasoning_effort"] = p.default_reasoning_effort
            if p.native_tools_enabled:
                out["native_tools_enabled"] = p.native_tools_enabled
            return out

        def _model_dict(p: "LollmsModelProfile") -> Dict[str, Any]:
            out: Dict[str, Any] = {
                "binding_profile_name": p.binding_profile_name,
                "model_name": p.model_name,
                "is_default": p.is_default,
                "vision_enabled": p.vision_enabled,
            }
            if p.forced_context_size is not None:
                out["forced_context_size"] = p.forced_context_size
            if p.routing_config:
                out["routing_config"] = p.routing_config
            if p.glm_image_embedding:
                out["glm_image_embedding"] = p.glm_image_embedding
            if p.supported_reasoning_efforts:
                out["supported_reasoning_efforts"] = list(p.supported_reasoning_efforts)
            if p.video_enabled:
                out["video_enabled"] = p.video_enabled
            if p.image_token_cost != 256:
                out["image_token_cost"] = p.image_token_cost
            if p.thinking_enabled:
                out["thinking_enabled"] = p.thinking_enabled
            if p.default_reasoning_effort:
                out["default_reasoning_effort"] = p.default_reasoning_effort
            if p.native_tools_enabled:
                out["native_tools_enabled"] = p.native_tools_enabled
            if p.is_vllm is not None:
                out["is_vllm"] = p.is_vllm
            if p.send_thinking_parameter is not None:
                out["send_thinking_parameter"] = p.send_thinking_parameter
            if p.thinking_effort_keyword is not None:
                out["thinking_effort_keyword"] = p.thinking_effort_keyword
            return out

        modality_registries = {
            "llm": (self.llm_binding_profiles_registry, self.llm_model_profiles_registry),
            "tti": (self.tti_binding_profiles_registry, self.tti_model_profiles_registry),
            "tts": (self.tts_binding_profiles_registry, self.tts_model_profiles_registry),
            "stt": (self.stt_binding_profiles_registry, self.stt_model_profiles_registry),
            "ttv": (self.ttv_binding_profiles_registry, self.ttv_model_profiles_registry),
            "ttm": (self.ttm_binding_profiles_registry, self.ttm_model_profiles_registry),
            "tools": (self.tools_binding_profiles_registry, self.tools_model_profiles_registry),
            "connection": (self.connection_binding_profiles_registry, self.connection_model_profiles_registry),
            "rag": (self.rag_binding_profiles_registry, self.rag_model_profiles_registry),
            "secrets": (self.secrets_binding_profiles_registry, self.secrets_model_profiles_registry),
        }

        document: Dict[str, Any] = {}
        for modality, (binding_reg, model_reg) in modality_registries.items():
            if not binding_reg and not model_reg:
                continue
            document[modality] = {
                "bindings": {alias: _binding_dict(p) for alias, p in binding_reg.items()},
                "profiles": {alias: _model_dict(p) for alias, p in model_reg.items()},
            }

        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(target, "w", encoding="utf-8") as f:
                _yaml.safe_dump(document, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
        except OSError as e:
            raise OSError(f"Failed to write config to {target}: {e}") from e
        return target


def chunk_text(text, tokenizer, detokenizer, chunk_size, overlap, use_separators=True):
    tokens = tokenizer(text)
    chunks = []
    start_idx = 0
    while start_idx < len(tokens):
        end_idx = min(start_idx + chunk_size, len(tokens))
        chunks.append(detokenizer(tokens[start_idx:end_idx]))
        start_idx += chunk_size - overlap
        if start_idx >= len(tokens): break
        start_idx = max(0, start_idx)
    return chunks