# lollms_config_api.py
# Headless configuration engine for building custom UI configuration systems.
#
# This module exposes the resolution/saving machinery used by the CLI wizard
# as pure functions with zero terminal dependencies. Any frontend (PyQt/PySide,
# NiceGUI, Vue/React via a REST backend, etc.) drives the full lifecycle:
#
#   discover_bindings(modality)              -> available binding names
#   get_binding_schema(binding, modality)    -> parameter schema for form building
#   load_config_map(...)                     -> flat env-style config map
#   set_binding_params / set_profile_params  -> mutate the map (headless "wizard")
#   set_default_profile(modality, alias)     -> exclusive default promotion
#   delete_binding / delete_profile          -> remove entries
#   save_config_map(map, path)               -> persist (yaml/json/env)
#   build_client_config(map)                 -> LollmsClient kwargs
#
# The config map is a flat Dict[str, str] (LLM_BINDINGS_LOCAL_HOST_ADDRESS=...)
# which serializes losslessly to/from the Two-Tier YAML schema, a database
# JSON column, or an HTTP payload.
#
# SINGLE-DEFAULT INVARIANT: exactly one profile per modality may be flagged
# IS_DEFAULT. set_default_profile()/set_profile_params(is_default=True)
# enforce exclusivity at write time; build_client_config() auto-promotes the
# first profile at read time when none is flagged.

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ascii_colors import ASCIIColors

from lollms_client.lollms_config_cli_env import (
    _flatten_dict_to_env,
    _sanitize_alias,
    _serialize_config_map_to_yaml,
    load_json_file,
    load_yaml_file,
    _get_binding_description,
    _get_configured_aliases,
    _extract_bindings_from_env,
    _extract_profiles_from_env,
)

__all__ = [
    "SUPPORTED_MODALITIES",
    "discover_bindings",
    "get_binding_schema",
    "load_config_map",
    "config_map_to_dict",
    "dict_to_config_map",
    "get_configured_bindings",
    "get_configured_profiles",
    "get_binding_params",
    "get_profile_params",
    "get_data_folder",
    "set_data_folder",
    "get_config_file_path",
    "set_config_file_path",
    "get_model_profile_schema",
    "get_binding_commands",
    "get_profile_commands",
    "get_configured_commands",
    "set_binding_params",
    "set_profile_params",
    "set_default_profile",
    "delete_binding",
    "delete_profile",
    "save_config_map",
    "build_client_config",
    "build_client_from_map",
]


SUPPORTED_MODALITIES: Tuple[str, ...] = ("llm", "tti", "tts", "stt", "ttm", "ttv", "connection", "secrets")


#: Maps a config-map modality key to the ``LollmsClient`` kwarg prefix.
#: Every modality is singular-safe with the exception of ``secrets`` whose
#: constructor kwarg is ``secret_*`` (``secret_binding_profiles`` etc.) — the
#: modality string keeps the plural form to stay homogeneous with the other
#: families while the client exposes the canonical singular prefix.
_MODALITY_KWARG_PREFIX: Dict[str, str] = {
    "llm": "llm",
    "tti": "tti",
    "tts": "tts",
    "stt": "stt",
    "ttm": "ttm",
    "ttv": "ttv",
    "connection": "connection",
    "secrets": "secret",
}


def _modality_kwarg_prefix(modality: str) -> str:
    """Returns the ``LollmsClient`` constructor kwarg prefix for a modality."""
    return _MODALITY_KWARG_PREFIX.get(modality, modality)

def _resolve_global_config_file() -> Path:
    """Returns the shared configuration file via the centralized path policy.

    Honors ``$LOLLMS_CONFIG_FILE`` and defaults to ``~/.lollms/config.yaml``.
    Kept as a function so env changes during a session are picked up eagerly.
    """
    try:
        from lollms_client.lollms_paths import get_config_file
        return get_config_file()
    except Exception:
        return (Path.home() / ".lollms" / "config.yaml").resolve()


def _validate_modality(modality: str) -> str:
    normalized = modality.lower().strip()
    if normalized not in SUPPORTED_MODALITIES:
        raise ValueError(
            f"Unknown modality '{modality}'. Supported: {', '.join(SUPPORTED_MODALITIES)}"
        )
    return normalized


def discover_bindings(modality: str) -> List[Dict[str, Any]]:
    """
    Returns the available binding names for a modality.

    Returns:
        [{"name": "ollama"}, ...] — empty list when nothing is installed.
    """
    modality = _validate_modality(modality)

    if modality == "connection":
        try:
            from lollms_client.lollms_connection_binding import get_available_bindings
            names = [
                b.get("binding_name") or b.get("title", "")
                for b in get_available_bindings()
                if b
            ]
        except Exception:
            names = []
    else:
        try:
            from lollms_client.lollms_bindings_utils import list_bindings
            names = [
                b if isinstance(b, str) else b.get("name")
                for b in list_bindings(modality)
                if b
            ]
        except Exception:
            names = []

    seen: set = set()
    unique_names: List[str] = []
    for name in names:
        if name and name not in seen:
            seen.add(name)
            unique_names.append(name)

    return [{"name": n} for n in unique_names]


def get_binding_schema(binding_name: str, modality: str) -> List[Dict[str, Any]]:
    """
    Returns the parameter schema for a binding, ready to drive auto-generated
    UI forms (name / type / mandatory / default / description).
    """
    modality = _validate_modality(modality)
    binding_name = binding_name.strip()

    desc = _get_binding_description(binding_name, modality)
    if desc is None:
        return [
            {
                "name": "host_address",
                "type": "str",
                "mandatory": False,
                "default": "http://localhost:9642",
                "description": "Server host address",
            },
            {
                "name": "service_key",
                "type": "str",
                "mandatory": False,
                "default": "",
                "description": "API / Service key",
            },
            {
                "name": "verify_ssl_certificate",
                "type": "bool",
                "mandatory": False,
                "default": False,
                "description": "Verify SSL certificate",
            },
        ]

    schema: List[Dict[str, Any]] = []
    seen: set = set()
    for p in desc.get("global_input_parameters", []) + desc.get("model_input_parameters", []):
        pname = p.get("name", "")
        if not pname or pname == "model_name" or pname in seen:
            continue
        seen.add(pname)
        entry = {
            "name": pname,
            "type": p.get("type", "str"),
            "mandatory": bool(p.get("mandatory", False)),
            "default": p.get("default", ""),
            "description": p.get("description", ""),
        }
        # Forward optional UI hints (masked input, selectable options, …) so
        # the generated form can render the parameter properly.
        if p.get("options"):
            entry["options"] = p.get("options")
        if p.get("is_secret") or p.get("sensitive"):
            entry["is_secret"] = True
        if p.get("informational"):
            entry["informational"] = True
        schema.append(entry)
    return schema


from pathlib import Path
from typing import Any, Dict, Optional, Union
from lollms_client.lollms_config_cli_env import load_yaml_file, _flatten_dict_to_env
from ascii_colors import ASCIIColors

def load_config_map(
    conf_file: Optional[Union[str, Path]] = None,
    conf_dict: Optional[Dict[str, Any]] = None,
    global_config: bool = True,
) -> Dict[str, str]:
    """
    Loads a flat, env-style configuration map from layered sources.

    Resolution order (later sources override earlier ones):
        1. ~/.lollms_client/config.yaml (global config)
        2. conf_dict (nested structured dict, e.g. from a database JSON column)
        3. conf_file (yaml / json dict)

    Returns:
        Dict[str, str]: flat map like {"LLM_BINDINGS_MASTER_HOST_ADDRESS": "..."}
    """
    config_map: Dict[str, str] = {}

    # Load global config first
    global_file = _resolve_global_config_file()
    if global_config and global_file.exists():
        try:
            config_map.update(_flatten_dict_to_env(load_yaml_file(global_file)))
        except Exception as e:
            ASCIIColors.warning(f"[lollms_config_api] Failed to parse {global_file}: {e}")

    # Then conf_dict overrides
    if conf_dict:
        config_map.update(_flatten_dict_to_env(conf_dict))

    # Finally, the specified conf_file overrides if provided
    if conf_file:
        p = Path(conf_file).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Configuration file not found: {p}")

        if p.suffix in (".yaml", ".yml", ".json"):
            if p.suffix == ".json":
                file_data = _flatten_dict_to_env(load_json_file(p))
            else:
                file_data = _flatten_dict_to_env(load_yaml_file(p))
            config_map.update(file_data)
        else:
            raise ValueError(f"Unsupported configuration format: {p.suffix}. Use .yaml, .yml, or .json")

    return config_map


def get_data_folder(config_map: Dict[str, str]) -> Optional[str]:
    """Returns the configured client-wide data folder, or None for the default."""
    return config_map.get("LOLLMS_DATA_FOLDER") or None


def get_config_file_path(config_map: Optional[Dict[str, str]] = None) -> str:
    """
    Returns the active configuration file path.

    Honors, in order: an in-map override (``LOLLMS_CONFIG_FILE`` key, highest
    priority for UI-driven overrides), then ``$LOLLMS_CONFIG_FILE`` from the
    process env, then the shared default ``~/.lollms/config.yaml``.
    """
    if config_map:
        override = config_map.get("LOLLMS_CONFIG_FILE")
        if override:
            return str(Path(override).expanduser().resolve())
    return str(_resolve_global_config_file())


def set_config_file_path(
    config_map: Dict[str, str],
    path: Optional[Union[str, Path]],
    persist_globally: bool = False,
) -> Dict[str, str]:
    """
    Sets (or clears when ``path`` is empty/None) the config file path.

    Args:
        config_map: the flat map to mutate.
        path: new config file path, or None/empty to clear.
        persist_globally: when True, also persists the value as the user-scope
            env var ``LOLLMS_CONFIG_FILE`` so all future sessions comply.

    Returns:
        The updated ``config_map``.
    """
    cleaned = str(path).strip() if path else ""
    if not cleaned:
        config_map.pop("LOLLMS_CONFIG_FILE", None)
        if persist_globally:
            try:
                from lollms_client.lollms_paths import (
                    ENV_CONFIG_FILE,
                    unset_env_var_permanently,
                )
                unset_env_var_permanently(ENV_CONFIG_FILE)
            except Exception:
                pass
        return config_map

    resolved = Path(cleaned).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    config_map["LOLLMS_CONFIG_FILE"] = str(resolved)

    if persist_globally:
        try:
            from lollms_client.lollms_paths import (
                ENV_CONFIG_FILE,
                set_env_var_permanently,
            )
            set_env_var_permanently(ENV_CONFIG_FILE, str(resolved))
        except Exception:
            pass
    return config_map


def set_data_folder(config_map: Dict[str, str], folder: Optional[Union[str, Path]]) -> Dict[str, str]:
    """
    Sets (or clears when ``folder`` is empty/None) the client-wide data folder.

    When provided, the folder is created on disk. Values are stored under the
    top-level ``LOLLMS_DATA_FOLDER`` key and serialized as ``lollms_data_folder``
    in the YAML root (see ``config_map_to_dict``).
    """
    cleaned = str(folder).strip() if folder else ""
    if not cleaned:
        config_map.pop("LOLLMS_DATA_FOLDER", None)
        return config_map

    resolved = Path(cleaned).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    config_map["LOLLMS_DATA_FOLDER"] = str(resolved)
    return config_map


def config_map_to_dict(config_map: Dict[str, str]) -> Dict[str, Any]:
    """
    Converts a flat env-style config map back into the structured Two-Tier
    dict (modality -> bindings/profiles -> alias -> params). Canonical shape
    for storing the config inside a database JSON column.
    """
    return _serialize_config_map_to_yaml(config_map)


def dict_to_config_map(structured: Dict[str, Any]) -> Dict[str, str]:
    """
    Converts a structured Two-Tier dict back into a flat env-style config map.
    Inverse of config_map_to_dict.
    """
    return _flatten_dict_to_env(structured)


def get_configured_bindings(config_map: Dict[str, str], modality: str) -> List[str]:
    """Returns the sanitized aliases of all configured bindings for a modality."""
    modality = _validate_modality(modality)
    return _get_configured_aliases(modality, config_map, "BINDINGS")


def get_configured_profiles(config_map: Dict[str, str], modality: str) -> List[str]:
    """Returns the sanitized aliases of all configured profiles for a modality."""
    modality = _validate_modality(modality)
    return _get_configured_aliases(modality, config_map, "PROFILES")


def get_binding_params(config_map: Dict[str, str], modality: str, alias: str) -> Dict[str, str]:
    """Returns the raw parameters of a configured binding (without the env prefix)."""
    modality = _validate_modality(modality)
    alias = _sanitize_alias(alias)
    prefix = f"{modality.upper()}_BINDINGS_{alias.upper()}_"
    return {k[len(prefix):]: v for k, v in config_map.items() if k.upper().startswith(prefix)}


def get_model_profile_schema(modality: str, binding_name: str) -> List[Dict[str, Any]]:
    """
    Returns the *per-model* parameter schema declared by a binding in its
    ``description.yaml`` under ``model_input_parameters``.

    These are the parameters the app sends to the binding to define a profile
    — the model identity plus per-model launch knobs (e.g. ``n_gpu_layers``,
    ``context_size``, ``flash_attn`` for ``llama_cpp_server``) — distinct from
    the binding-instance parameters returned by ``get_binding_schema``.
    Bindings that still declare a legacy ``model_profiles_input_parameters``
    block are read from there as a fallback.

    Args:
        modality: one of SUPPORTED_MODALITIES.
        binding_name: canonical binding implementation name (e.g. "llama_cpp_server").

    Returns:
        A list of dicts with keys ``name`` / ``type`` / ``mandatory`` /
        ``default`` / ``description``. Empty list when the binding declares
        no per-model parameters (backward compatible).
    """
    from lollms_client.lollms_config_cli_env import _get_model_profile_schema

    modality = _validate_modality(modality)
    binding_name = (binding_name or "").strip()
    if not binding_name:
        return []
    return _get_model_profile_schema(modality, binding_name)


def get_binding_commands(modality: str, binding_name: str) -> List[Dict[str, Any]]:
    """
    Returns the *binding-scoped* commands a binding declares in its
    ``description.yaml`` under ``commands:``.

    Each entry is normalized (see :mod:`lollms_client.lollms_command_schema`)
    and carries ``name``, ``title``, ``description``, ``scope="binding"``,
    ``parameters`` (rich parameter types + dynamic hooks), ``output``,
    ``callback``, ``templates`` and ``co_commands``. This is the *declaration*
    (what the binding can offer); to know which commands are currently *enabled*
    in a map, use :func:`get_configured_commands`.
    """
    from lollms_client.lollms_config_cli_env import _get_binding_commands

    modality = _validate_modality(modality)
    binding_name = (binding_name or "").strip()
    if not binding_name:
        return []
    return _get_binding_commands(binding_name, modality, scope="binding")


def get_profile_commands(modality: str, binding_name: str) -> List[Dict[str, Any]]:
    """
    Returns the *profile-scoped* commands a binding declares in its
    ``description.yaml`` under ``profile_commands:``.

    Profile commands operate on a specific model profile — upload/clone a voice,
    pick from a model's voice catalogue, tune a profile-specific parameter — and
    are invoked as ``binding.<name>(profile=<profile dict>, **params)``. Each
    returned entry has the same shape as :func:`get_binding_commands` but with
    ``scope="profile"``.
    """
    from lollms_client.lollms_config_cli_env import _get_binding_commands

    modality = _validate_modality(modality)
    binding_name = (binding_name or "").strip()
    if not binding_name:
        return []
    return _get_binding_commands(binding_name, modality, scope="profile")


def get_configured_commands(
    config_map: Dict[str, str],
    modality: str,
    binding_alias: str,
) -> Dict[str, Dict[str, str]]:
    """
    Returns the commands currently enabled for a given binding instance.

    Keys in the returned dict are the **command aliases** (the per-command
    identifier without the binding prefix), and values are the raw parameter
    maps (``NAME``, ``TITLE``, ``DESCRIPTION``, plus any declared parameters
    that were set at enable-time).

    Command env keys live at ``<MOD>_CMDS_<binding_alias>_<command_alias>_<PARAM>``.
    """
    modality = _validate_modality(modality)
    binding_alias = _sanitize_alias(binding_alias)
    prefix = f"{modality.upper()}_CMDS_{binding_alias.upper()}_"

    commands: Dict[str, Dict[str, str]] = {}
    for k, v in config_map.items():
        ku = k.upper()
        if not ku.startswith(prefix):
            continue
        remainder = ku[len(prefix):]
        if "_" not in remainder:
            continue
        cmd_alias, _, param = remainder.partition("_")
        if not cmd_alias or not param:
            continue
        commands.setdefault(cmd_alias.lower(), {})[param] = v
    return commands


def get_profile_params(config_map: Dict[str, str], modality: str, alias: str) -> Dict[str, str]:
    """
    Returns the raw parameters of a configured profile (without the env prefix).
    Includes the aggregated IS_DEFAULT flag so UIs can highlight the default.
    """
    modality = _validate_modality(modality)
    alias = _sanitize_alias(alias)
    prefix = f"{modality.upper()}_PROFILES_{alias.upper()}_"
    return {k[len(prefix):]: v for k, v in config_map.items() if k.upper().startswith(prefix)}


def set_binding_params(
    config_map: Dict[str, str],
    modality: str,
    alias: str,
    binding_name: str,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    Creates or updates a binding instance in the config map.

    Args:
        config_map: the flat map to mutate.
        modality: one of SUPPORTED_MODALITIES.
        alias: user-facing alias for this binding instance.
        binding_name: canonical binding implementation name (e.g. "ollama").
        params: binding parameters (host_address, service_key, ...) — values
            are coerced to their env string form.
    """
    modality = _validate_modality(modality)
    alias = _sanitize_alias(alias)
    prefix = f"{modality.upper()}_BINDINGS_{alias.upper()}_"

    config_map[prefix + "BINDING_NAME"] = binding_name.strip()
    for pname, value in (params or {}).items():
        if value is None:
            continue
        pname_clean = str(pname).strip().upper()
        if not pname_clean or pname_clean == "BINDING_NAME":
            continue
        config_map[prefix + pname_clean] = "true" if isinstance(value, bool) else str(value)

    return config_map


def set_profile_params(
    config_map: Dict[str, str],
    modality: str,
    alias: str,
    binding_alias: str,
    model_name: Optional[str] = None,
    instance_name: Optional[str] = None,
    is_default: bool = False,
    vision_enabled: bool = False,
    video_enabled: bool = False,
    glm_image_embedding: bool = False,
    supported_reasoning_efforts: Optional[Union[str, List[str]]] = None,
    forced_context_size: Optional[int] = None,
    routing_config: Optional[Dict[str, Any]] = None,
    extra_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    Creates or updates a model profile in the config map. When is_default is
    True, the SINGLE-DEFAULT INVARIANT is enforced: every other profile of the
    same modality loses its default flag.
    """
    modality = _validate_modality(modality)
    alias = _sanitize_alias(alias)
    binding_alias = _sanitize_alias(binding_alias)
    prefix = f"{modality.upper()}_PROFILES_{alias.upper()}_"

    config_map[prefix + "BINDING_ALIAS"] = binding_alias
    if model_name is not None:
        config_map[prefix + "MODEL_NAME"] = str(model_name)
    if instance_name is not None:
        config_map[prefix + "INSTANCE_NAME"] = str(instance_name)
    config_map[prefix + "VISION_ENABLED"] = "true" if vision_enabled else "false"
    config_map[prefix + "VIDEO_ENABLED"] = "true" if video_enabled else "false"
    config_map[prefix + "GLM_IMAGE_EMBEDDING"] = "true" if glm_image_embedding else "false"
    if supported_reasoning_efforts is not None:
        if isinstance(supported_reasoning_efforts, list):
            config_map[prefix + "SUPPORTED_REASONING_EFFORTS"] = ", ".join(supported_reasoning_efforts)
        else:
            config_map[prefix + "SUPPORTED_REASONING_EFFORTS"] = str(supported_reasoning_efforts).strip()
    if forced_context_size is not None:
        config_map[prefix + "FORCED_CONTEXT_SIZE"] = str(int(forced_context_size))
    for rkey, rvalue in (routing_config or {}).items():
        rkey_clean = str(rkey).strip().upper()
        if rkey_clean:
            config_map[prefix + "ROUTING_" + rkey_clean] = str(rvalue)

    # Binding-declared / universal per-profile parameters (temperature, top_p,
    # n_gpu_layers, …) live as plain ``<PARAM>`` keys on the profile and are
    # merged into the binding_config at resolution time.
    from lollms_client.lollms_config_cli_env import _PROFILE_KNOWN_KEYS

    for pkey, pvalue in (extra_params or {}).items():
        if pvalue is None:
            continue
        pkey_clean = str(pkey).strip().upper()
        if not pkey_clean or pkey_clean in _PROFILE_KNOWN_KEYS:
            continue
        config_map[prefix + pkey_clean] = "true" if isinstance(pvalue, bool) else str(pvalue)

    config_map[prefix + "IS_DEFAULT"] = "true" if is_default else "false"
    if is_default:
        set_default_profile(config_map, modality, alias)

    return config_map


def set_default_profile(config_map: Dict[str, str], modality: str, alias: str) -> Dict[str, str]:
    """
    Promotes a profile to be THE default for its modality (exclusive).
    All other profiles of the same modality lose their default flag.
    Raises KeyError if the profile does not exist in the map.
    """
    modality = _validate_modality(modality)
    alias = _sanitize_alias(alias)
    profile_prefix = f"{modality.upper()}_PROFILES_"
    target_key = f"{profile_prefix}{alias.upper()}_IS_DEFAULT"

    if not any(k.upper().startswith(f"{profile_prefix}{alias.upper()}_") for k in config_map):
        raise KeyError(
            f"Profile '{alias}' not found in {modality} config map. "
            f"Create it first with set_profile_params()."
        )

    for key in list(config_map.keys()):
        if key.upper().startswith(profile_prefix) and key.upper().endswith("_IS_DEFAULT"):
            config_map[key] = "true" if key.upper() == target_key else "false"
    config_map[target_key] = "true"

    return config_map


def delete_binding(config_map: Dict[str, str], modality: str, alias: str) -> Dict[str, str]:
    """
    Removes a binding instance and all profiles referencing it.

    Args:
        config_map (Dict[str, str]): The configuration map.
        modality (str): The modality (e.g., llm, tti).
        alias (str): The alias of the binding to delete.

    Returns:
        Dict[str, str]: Updated configuration map.
    """
    modality = _validate_modality(modality)
    alias = _sanitize_alias(alias)

    binding_prefix = f"{modality.upper()}_BINDINGS_{alias.upper()}_"
    profile_prefix = f"{modality.upper()}_PROFILES_"

    # 1. Delete the binding keys
    for key in [k for k in list(config_map.keys()) if k.startswith(binding_prefix)]:
        del config_map[key]

    # 2. Find and delete profiles referencing this binding
    for key in [k for k in list(config_map.keys()) if k.endswith("_BINDING_ALIAS") and k.startswith(profile_prefix)]:
        profile_alias_key = key.replace("_BINDING_ALIAS", "")
        if config_map.get(key, "").lower() == alias:
            for profile_key in [k for k in list(config_map.keys()) if k.startswith(profile_alias_key)]:
                del config_map[profile_key]

    return config_map


def delete_profile(config_map: Dict[str, str], modality: str, alias: str) -> Dict[str, str]:
    """
    Removes a profile. If the deleted profile was the default, the first
    remaining profile is auto-promoted so the modality never loses its default.
    """
    modality = _validate_modality(modality)
    alias = _sanitize_alias(alias)
    prefix = f"{modality.upper()}_PROFILES_{alias.upper()}_"

    was_default = any(
        k.upper() == f"{prefix}IS_DEFAULT" and config_map[k].lower() in ("true", "1", "yes", "y", "on")
        for k in config_map
    )
    for key in [k for k in list(config_map.keys()) if k.upper().startswith(prefix)]:
        del config_map[key]

    if was_default:
        remaining = get_configured_profiles(config_map, modality)
        if remaining:
            set_default_profile(config_map, modality, remaining[0])

    return config_map


def save_config_map(
    config_map: Dict[str, str],
    path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Persists a config map to disk. When `path` is None, saves to the global
    machine-wide config (~/.lollms_client/config.yaml).

    Returns:
        Path: the resolved path the configuration was written to.
    """
    import yaml

    target = Path(path).expanduser() if path else _resolve_global_config_file()
    target.parent.mkdir(parents=True, exist_ok=True)

    suffix = target.suffix.lower()
    if suffix in (".yaml", ".yml"):
        yaml_data = _serialize_config_map_to_yaml(config_map)
        with open(target, "w", encoding="utf-8") as f:
            yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
    elif suffix == ".json":
        with open(target, "w", encoding="utf-8") as f:
            json.dump(_serialize_config_map_to_yaml(config_map), f, indent=2)
    else:
        raise ValueError(f"Unsupported configuration format: {suffix}. Use .yaml, .yml, or .json")

    return target


def build_client_config(config_map: Dict[str, str], **modalities: bool) -> Dict[str, Any]:
    """
    Translates a flat config map into the exact kwargs LollmsClient expects.
    Modalities default to llm-only unless explicitly enabled via keyword
    (e.g. build_client_config(cfg, tts=True, stt=True)).
    """
    kwargs: Dict[str, Any] = {}

    # 📂 Client-wide data folder — hoisted out of the flat map so it never leaks
    # into modality resolution and is forwarded to every binding instance.
    data_folder = config_map.get("LOLLMS_DATA_FOLDER")
    if data_folder:
        kwargs["lollms_data_folder"] = data_folder
    for modality in SUPPORTED_MODALITIES:
        enabled = modalities.get(modality, modality == "llm")
        if not enabled:
            continue
        prefix = modality.upper()
        kwarg_prefix = _modality_kwarg_prefix(modality)

        bindings = _extract_bindings_from_env(prefix, config_map)
        profiles = _extract_profiles_from_env(prefix, bindings, config_map)

        if bindings:
            kwargs[f"{kwarg_prefix}_binding_profiles"] = bindings
        if profiles:
            kwargs[f"{kwarg_prefix}_model_profiles"] = profiles

        binding_name = None
        if "master" in bindings and bindings["master"].get("binding_name"):
            binding_name = bindings["master"].get("binding_name")
        elif bindings:
            first_alias = next(iter(bindings))
            binding_name = bindings[first_alias].get("binding_name")
        else:
            binding_name = (
                config_map.get(f"{prefix}_BINDINGS_MASTER_BINDING_NAME")
                or config_map.get(f"{prefix}_BINDING_NAME")
            )

        if binding_name:
            default_profile = next((p for p in profiles.values() if p.get("is_default")), None)
            model_name = None
            if default_profile and default_profile.get("model_name"):
                model_name = default_profile["model_name"]
            elif profiles:
                first_p = next(iter(profiles.values()))
                model_name = first_p.get("model_name")

            binding_config: Dict[str, Any] = {}
            if "master" in bindings:
                binding_config = dict(bindings["master"].get("binding_config", {}))
            elif bindings:
                first_alias = next(iter(bindings))
                binding_config = dict(bindings[first_alias].get("binding_config", {}))

            if model_name and "model_name" not in binding_config:
                binding_config["model_name"] = model_name

            kwargs[f"{kwarg_prefix}_binding_name"] = binding_name
            kwargs[f"{kwarg_prefix}_binding_config"] = binding_config

    return kwargs


def build_client_from_map(config_map: Dict[str, str], **modalities: bool) -> "LollmsClient":
    """
    Builds a fully instantiated LollmsClient from a config map.
    """
    from lollms_client import LollmsClient

    client_kwargs = build_client_config(config_map, **modalities)
    return LollmsClient(**client_kwargs)