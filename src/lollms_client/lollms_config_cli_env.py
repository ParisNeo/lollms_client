"""
lollms_config_cli_env.py
Interactive configuration wizard and unified configuration resolver for Lollms Client.
Supports Multi-Source Ingestion (env, json, yaml, ini) and the Two-Tier Profile System.
"""
import os
import re
import sys
import json
import functools
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from lollms_client import LollmsClient

from ascii_colors import ASCIIColors, Menu  # type: ignore

try:
    import yaml
except ImportError:
    yaml = None

try:
    import configparser
except ImportError:
    configparser = None

# ─────────────────────────────────────────────────────────────────────────────
# 1. Configuration Loading Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_default_config_file() -> Path:
    """Returns the shared global configuration file (respects $LOLLMS_CONFIG_FILE).

    This is the wizard's historical save target. It is what the wizard and
    most callers write into by default.
    """
    try:
        from lollms_client.lollms_paths import get_config_file
        return get_config_file()
    except Exception:
        return (Path.home() / ".lollms" / "config.yaml").resolve()


def _get_project_config_file() -> Path:
    """Returns the caller's project-local config path (``./.lollms_code/config.yaml``).

    A host app (e.g. ``lollms-code``) can drop a ``.lollms_code/config.yaml``
    next to the workspace. It is only *read* when ``LOLLMS_PROJECT_CONFIG=1``
    is set — see ``get_client_from_env`` — but it exists on disk regardless,
    so the wizard must be able to display it and let the user edit it.
    """
    return Path.cwd() / ".lollms/lollms_code" / "config.yaml"


def _is_project_config_enabled() -> bool:
    """True when the project-local config overlay is permitted for this process.

    Semantics (inverted from the previous behaviour so the wizard, the
    runtime, and workspace-resident apps all agree on the SAME file):

      * No env var set, ``./.lollms_code/config.yaml`` exists -> **enabled**
        (default). Running an app from a workspace that carries its own
        ``.lollms_code/config.yaml`` is a deliberate per-project choice;
        that file IS the project config, not a forgotten leftover.
      * ``LOLLMS_PROJECT_CONFIG=0`` (or ``false``/``no``/``off``) -> disabled.
        Explicit opt-out for users who want a single shared global config
        across every workspace.
      * ``LOLLMS_PROJECT_CONFIG=1`` (or ``true``/``yes``/``on``) -> enabled
        (unchanged from the opt-in behaviour).
    """
    raw = os.getenv("LOLLMS_PROJECT_CONFIG", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    # Any other value (unset, "1", "true", "yes", "on", "") means enabled.
    return True


#: Per-process dedup so an auto-healed binding_alias is only reported once.
_AUTOHEAL_DONE: set = set()


def _autoheal_profile_binding_alias(p_alias: str, new_binding_alias: str,
                                    config_file: Optional[Union[str, Path]] = None) -> bool:
    """Persist a corrected ``binding_alias`` for ONE LLM profile into the
    effective YAML config, so the resolver warning never repeats.

    Only touches ``llm.profiles.<p_alias>.binding_alias``. Silently returns
    False when no writable YAML config exists or the value is already correct.
    """
    key = (str(p_alias), str(new_binding_alias))
    if key in _AUTOHEAL_DONE:
        return False
    _AUTOHEAL_DONE.add(key)
    try:
        cfg_path = Path(config_file).expanduser() if config_file else _get_effective_config_file()
        if not cfg_path.exists():
            return False
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            return False
        llm = raw.get("llm")
        if not isinstance(llm, dict):
            return False
        profiles = llm.get("profiles")
        if not isinstance(profiles, dict):
            return False
        prof = None
        for k, v in profiles.items():
            if isinstance(v, dict) and str(k).lower() == str(p_alias).lower():
                prof = v
                break
        if prof is None or not isinstance(prof, dict):
            return False
        if str(prof.get("binding_alias") or "") == str(new_binding_alias):
            return False
        prof["binding_alias"] = str(new_binding_alias)
        cfg_path.write_text(
            yaml.safe_dump(raw, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        ASCIIColors.info(
            f"[config-resolver] ✓ Fixed '{p_alias}': binding_alias → "
            f"'{new_binding_alias}' in {_compact_path(cfg_path)}"
        )
        return True
    except Exception:
        return False


def _get_effective_config_file() -> Path:
    """Returns the file that ``get_client_from_env`` will *actually* use.

    Resolution order (identical to ``_load_existing_env_to_map`` and
    ``get_client_from_env``):

      1. ``$LOLLMS_CONFIG_FILE`` — explicit, highest-priority override.
      2. ``./.lollms_code/config.yaml`` — project-local, authoritative for
         the current working directory **when it exists** and the project
         overlay is not explicitly disabled (``LOLLMS_PROJECT_CONFIG=0``).
         This is what makes ``/config`` in a workspace app like
         ``lollms-code`` edit the SAME file the app mounts.
      3. ``~/.lollms/config.yaml`` — shared fallback when no project file
         is present.
    """
    env_override = os.getenv("LOLLMS_CONFIG_FILE", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    project_yaml = _get_project_config_file()
    if project_yaml.exists() and _is_project_config_enabled():
        return project_yaml.resolve()
    return _get_default_config_file()


def _discover_config_sources() -> List[Path]:
    """Lists every on-disk config that could be the effective one, in
    precedence order. Used by the wizard banner to show the divergence at
    a glance (users can then fix it or import/export between them).

    The ordering mirrors ``_get_effective_config_file``:
      * ``$LOLLMS_CONFIG_FILE`` (highest priority).
      * ``./.lollms_code/config.yaml`` (project-local).
      * ``~/.lollms/config.yaml`` (shared fallback).
    """
    sources: List[Path] = []
    env_override = os.getenv("LOLLMS_CONFIG_FILE", "").strip()
    if env_override:
        sources.append(Path(env_override).expanduser().resolve())
    project_yaml = _get_project_config_file()
    if project_yaml.exists():
        sources.append(project_yaml.resolve())
    default_yaml = _get_default_config_file()
    if default_yaml.exists() and default_yaml.resolve() not in sources:
        sources.append(default_yaml.resolve())
    return sources


def _compact_path(p: Union[str, Path]) -> str:
    """Shortens an absolute path so it fits comfortably on a single menu line."""
    try:
        path = Path(p).expanduser()
        try:
            return f"~/{path.relative_to(Path.home())}"
        except ValueError:
            return str(path)
    except Exception:
        return str(p)


def describe_active_config(
    cli_env_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Returns a structured report of the ACTIVE configuration landscape.

    This is the single source of truth used by the wizard's on-menu diagnostic
    row, its startup banner, and any embedding application (``lollms-code``'s
    ``/config``, ``lollms-bot``'s ``--config``) that wants to show the user
    *which file they will actually be editing*.

    Contract — critical invariant for embedding hosts:

      * When ``cli_env_path`` is provided, that pinned path is **authoritative**.
        It overrides ``_get_effective_config_file()`` everywhere (this is what
        ``lollms-code`` passes: its per-project ``.lollms_code/config.yaml``).
      * Otherwise the effective file is derived from the standard precedence
        chain (``$LOLLMS_CONFIG_FILE`` → project-local → shared global).

    Keys returned:
      ``cwd``                     — current working directory.
      ``effective_file``          — file the wizard writes to / client reads from.
      ``effective_exists``        — whether that file currently exists on disk.
      ``pinned_cli_env_path``     — caller-supplied override (``None`` if unset).
      ``candidates``              — list of ``{path, exists, active}`` for every
                                    on-disk config that could be the effective one.
      ``project_overlay_enabled`` — ``LOLLMS_PROJECT_CONFIG`` state.
      ``project_config_exists``   — whether ``./.lollms_code/config.yaml`` exists.
    """
    pinned: Optional[Path] = Path(cli_env_path).expanduser().resolve() if cli_env_path else None
    effective: Path = pinned if pinned else _get_effective_config_file()

    candidates: List[Dict[str, Any]] = []
    seen: set = set()

    def _add(candidate: Optional[Path]) -> None:
        if candidate is None:
            return
        try:
            rp = candidate.expanduser()
            rp = rp.resolve() if rp.exists() else rp
        except Exception:
            rp = candidate
        key = str(rp)
        if key in seen:
            return
        seen.add(key)
        candidates.append({"path": rp, "exists": Path(key).exists(), "active": rp == effective})

    _add(pinned)
    _add(_get_project_config_file())
    env_override = os.getenv("LOLLMS_CONFIG_FILE", "").strip()
    if env_override:
        _add(Path(env_override).expanduser())
    _add(_get_default_config_file())

    return {
        "cwd": str(Path.cwd()),
        "effective_file": str(effective),
        "effective_exists": effective.exists(),
        "pinned_cli_env_path": str(pinned) if pinned else None,
        "candidates": candidates,
        "project_overlay_enabled": _is_project_config_enabled(),
        "project_config_exists": _get_project_config_file().exists(),
    }


def _print_active_config_report(cli_env_path: Optional[Union[str, Path]] = None) -> None:
    """Renders the full active-configuration inventory to the terminal.

    Called by (a) the wizard's on-menu diagnostic entry, and (b) embedding
    hosts (``lollms-code``'s ``/config``) that want a rich, on-demand report.
    """
    info = describe_active_config(cli_env_path)

    ASCIIColors.rich_print("\n[bold magenta]── Active Configuration ──[/bold magenta]")
    ASCIIColors.rich_print(f"[dim]Working directory: {info['cwd']}[/dim]")

    if info["pinned_cli_env_path"]:
        ASCIIColors.success(
            f"  📌 Pinned target file (this session — will be saved to): "
            f"{info['pinned_cli_env_path']}"
        )
    else:
        ASCIIColors.success(
            f"  📌 Effective target file (resolved from precedence chain): "
            f"{info['effective_file']}"
            + ("" if info["effective_exists"] else "  [dim](does not exist — will be created on save)[/dim]")
        )

    ASCIIColors.rich_print("[dim]All candidate configs, precedence order:[/dim]")
    for cand in info["candidates"]:
        marker = "🟢 ACTIVE" if cand["active"] else "  present"
        if not cand["exists"] and cand["active"]:
            marker = "🟢 ACTIVE (to be created)"
        elif not cand["exists"]:
            marker = "  missing"
        ASCIIColors.info(f"   {marker}  {cand['path']}")

    if info["project_config_exists"] and not info["project_overlay_enabled"]:
        ASCIIColors.warning(
            "  ⚠  Project-local config exists but LOLLMS_PROJECT_CONFIG=0 "
            "forces the shared global file. Remove the opt-out to use the project file."
        )
    elif info["project_overlay_enabled"] and not info["project_config_exists"] and not info["pinned_cli_env_path"]:
        ASCIIColors.info(
            "  ℹ  Project overlay is enabled but no .lollms_code/config.yaml is present "
            "(falling back to the shared global config)."
        )


def resolve_env_file(cli_env_path: Optional[Union[str, Path]] = None) -> Tuple[Optional[Path], bool]:
    """Resolves the active configuration file path (config.yaml only)."""
    if cli_env_path:
        p = Path(cli_env_path)
        if p.exists():
            return p, False

    default_yaml = _get_default_config_file()
    if default_yaml.exists():
        return default_yaml, False

    return None, True


def load_env_file(env_path: Optional[Union[str, Path]] = None) -> Dict[str, str]:
    """Parses a classic .env file into a flat KEY=VALUE string map.

    Legacy compatibility shim: the configuration system is YAML-first, but
    callers (e.g. lollms_code CLI) still consume flat .env maps. Supports
    'KEY=VALUE' lines, '#' comments, optional 'export ' prefixes, and strips
    surrounding quotes from values. Missing or unreadable files yield an
    empty dict (soft-fail, consistent with the module's philosophy).
    """
    if not env_path:
        return {}

    env_map: Dict[str, str] = {}
    try:
        env_file = Path(env_path).expanduser()
        if not env_file.is_file():
            return {}

        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export ") or line.startswith("set "):
                line = line.split(None, 1)[1].strip()
            if "=" not in line:
                continue

            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key:
                env_map[key] = value
    except Exception as e:
        ASCIIColors.warning(f"Failed to parse env file '{env_path}': {e}")
        return {}

    return env_map

_SERIALIZATION_PROFILE_SUFFIXES = (
    "_BINDING_ALIAS", "_BINDING_NAME", "_MODEL_NAME", "_IS_DEFAULT",
    "_VISION_ENABLED", "_VIDEO_ENABLED", "_IMAGE_TOKEN_COST",
    "_THINKING_ENABLED", "_TOOL_CALLING_ENABLED",
    "_SUPPORTED_REASONING_EFFORTS", "_DEFAULT_REASONING_EFFORT",
    "_FORCED_CONTEXT_SIZE", "_VERIFY_SSL_CERTIFICATE",
    "_INSTANCE_NAME",
)

# ── Secret detection for config export ───────────────────────────────────────
# A leaf parameter whose name contains one of these *segments* (split on ``_``)
# is treated as a secret (API keys, bearer tokens, passwords, credentials). The
# export flow strips such keys by default; the user must explicitly opt in to
# include them. Segment matching (not substring) avoids false positives like
# ``THINKING_EFFORT_KEYWORD`` or ``CERTIFICATE_FILE_PATH``.
_SECRET_KEY_SEGMENTS = frozenset({
    "KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "PWD", "PASSPHRASE",
    "CREDENTIAL", "CREDENTIALS", "AUTH",
})
# Explicit whole-leaf names that are always sensitive even if the segment rule
# would not catch them.
_SECRET_EXACT_LEAVES = frozenset({"SERVICE_KEY", "API_KEY", "ACCESS_KEY"})


def _config_key_leaf(key: str) -> str:
    """Returns the trailing parameter name of a flat env config key.

    Keys are shaped ``<MOD>_<CATEGORY>_<alias>_<PARAM>``. For secret detection
    we only care about the leaf ``<PARAM>`` — but aliases may contain
    underscores, so we rely on the segment rule over the *last* underscore-run
    rather than guessing the alias boundary. Scanning every segment of the leaf
    region is robust: any credential word anywhere in the trailing name flags it.
    """
    return str(key or "").upper()


def _is_secret_config_key(key: str) -> bool:
    """True when a flat config key likely holds a secret that must not be
    exported by default (API key, token, password, credentials, …)."""
    upper = _config_key_leaf(key)
    if upper in _SECRET_EXACT_LEAVES:
        return True
    # The tail after the last alias category marker is the parameter leaf.
    tail = upper
    for marker in ("_BINDINGS_", "_PROFILES_", "_CMDS_"):
        idx = upper.find(marker)
        if idx != -1:
            tail = upper[idx + len(marker):]
            break
    segments = [seg for seg in tail.split("_") if seg]
    return any(seg in _SECRET_KEY_SEGMENTS for seg in segments)


def _strip_secret_keys(config_map: Dict[str, str]) -> tuple:
    """Returns ``(filtered_map, removed_keys)`` with secret keys dropped."""
    filtered: Dict[str, str] = {}
    removed: List[str] = []
    for k, v in config_map.items():
        if _is_secret_config_key(k):
            removed.append(k)
        else:
            filtered[k] = v
    return filtered, removed


def _serialize_config_map_to_yaml(config_map: Dict[str, str]) -> Dict[str, Any]:
    """
    Reconstructs a structured dictionary adhering to the Two-Tier profile schema:
    <modality>:
      bindings:
        <alias>:
          <param_name>: <value>
      profiles:
        <alias>:
          <param_name>: <value>

    Special first-class keys handled here:
      * ``LOLLMS_DATA_FOLDER``    -> ``lollms_data_folder`` at YAML root.
      * ``LLM_ACTIVE_PROFILE``    -> ``llm.active_profile`` (authoritative default).

    Pre-discovers configured aliases so aliases containing underscores
    (e.g. local_ollama, qwen_2_5) are preserved without truncation.
    """
    yaml_data: Dict[str, Any] = {}

    def _convert_scalar(value: Any) -> Any:
        if isinstance(value, bool):
            return value
        value_str = str(value).strip()
        if value_str.lower() in ("true", "yes", "1", "on"):
            return True
        if value_str.lower() in ("false", "no", "0", "off"):
            return False
        try:
            return int(value_str)
        except ValueError:
            try:
                return float(value_str)
            except ValueError:
                return value_str

    known_aliases_by_modality: Dict[str, Dict[str, List[str]]] = {}
    for mod in ("llm", "tti", "tts", "stt", "ttm", "ttv", "connection", "rag", "secrets"):
        known_aliases_by_modality[mod] = {
            "bindings": _get_configured_aliases(mod, config_map, "BINDINGS"),
            "profiles": _get_configured_aliases(mod, config_map, "PROFILES"),
        }

    for k, v in config_map.items():
        if v is None or (isinstance(v, str) and v.strip() == ""):
            continue

        k_upper = k.upper().strip()

        # 📂 Top-level client-wide data folder (never parsed as a modality entry).
        if k_upper == "LOLLMS_DATA_FOLDER":
            yaml_data["lollms_data_folder"] = str(v).strip()
            continue

        # 🎯 Explicit active-LLM selection. Persisted as ``llm.active_profile``
        # so ``get_client_from_env`` can authoritatively resolve which model to
        # mount, regardless of stale `is_default` flags left on disk.
        if k_upper == "LLM_ACTIVE_PROFILE":
            yaml_data.setdefault("llm", {})["active_profile"] = str(v).strip()
            continue

        parts = k_upper.split("_", 2)
        if len(parts) < 3:
            continue

        modality = parts[0].lower()
        category = parts[1].lower()
        if category not in ("bindings", "profiles"):
            continue

        remainder = parts[2]
        known_aliases = known_aliases_by_modality.get(modality, {}).get(category, [])

        alias: Optional[str] = None
        param_name: Optional[str] = None

        for known_alias in sorted(known_aliases, key=len, reverse=True):
            marker = f"{known_alias.upper()}_"
            if remainder.startswith(marker):
                alias = known_alias
                param_name = remainder[len(marker):].lower()
                break

        if not alias:
            if category == "profiles":
                for suffix in _SERIALIZATION_PROFILE_SUFFIXES:
                    if remainder.endswith(suffix):
                        alias = remainder[: -len(suffix)]
                        param_name = suffix.lstrip("_").lower()
                        break
                if param_name is None and "_ROUTING_" in remainder:
                    idx = remainder.find("_ROUTING_")
                    alias = remainder[:idx]
                    param_name = remainder[idx + 1:].lower()
            elif remainder.endswith("_BINDING_NAME"):
                alias = remainder[:-len("_BINDING_NAME")]
                param_name = "binding_name"

        if not alias or not param_name:
            continue

        alias = _sanitize_alias(alias)
        yaml_data.setdefault(modality, {}).setdefault(category, {}).setdefault(alias, {})[param_name] = _convert_scalar(v)

    return yaml_data

def load_json_file(file_path: Path) -> Dict[str, Any]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_yaml_file(file_path: Path) -> Dict[str, Any]:
    if not yaml:
        raise ImportError("PyYAML is required to parse YAML configurations.")
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def load_ini_file(file_path: Path, entry: Optional[str] = None) -> Dict[str, Any]:
    if not configparser:
        raise ImportError("configparser is required to parse INI configurations.")
    config = configparser.ConfigParser()
    config.read(file_path)

    if entry:
        if entry in config:
            return dict(config[entry])
        return {}

    data = {}
    for section in config.sections():
        for key, val in config.items(section):
            data[f"{section.upper()}_{key.upper()}"] = val
    return data

def _descend_into_entry(data: Dict[str, Any], entry: Optional[str]) -> Dict[str, Any]:
    """Safely descends into nested dictionary keys (e.g., 'app.llms')."""
    if not entry:
        return data
    current = data
    for part in entry.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return {}
    return current if isinstance(current, dict) else {}

def _flatten_dict_to_env(d: Dict[str, Any], parent_key: str = "", sep: str = "_") -> Dict[str, str]:
    """Flattens nested dicts into environment-style keys (e.g. A_B_C = val).
    Keys are normalized to UPPERCASE so every downstream consumer can rely on
    a single canonical casing regardless of the source yaml/json casing."""
    items = []
    for k, v in d.items():
        base_key = f"{parent_key}{sep}{str(k).upper()}" if parent_key else str(k).upper()
        new_key = base_key
        if isinstance(v, dict):
            items.extend(_flatten_dict_to_env(v, new_key, sep=sep).items())
        elif isinstance(v, list):
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    items.extend(_flatten_dict_to_env(item, f"{new_key}{sep}{i}", sep=sep).items())
                else:
                    items.append((f"{new_key}{sep}{i}", str(item)))
        else:
            items.append((new_key, str(v)))
    return dict(items)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Binding/Profile Parsing
# ─────────────────────────────────────────────────────────────────────────────

def _convert_to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.lower().strip() in ("true", "1", "yes", "y", "on")
    return False


def _find_first_upper_param_boundary(remainder: str) -> int:
    """
    Given a string like "GENERAL_TIMEOUT" or "MY_ALIAS_TIMEOUT",
    find the position where the alias ends and the parameter key begins.

    Convention: The alias may contain any chars (including underscores).
    The parameter key starts at the first substring that matches
    a known binding_config key pattern (all-uppercase word starting
    with a standard key like HOST_ADDRESS, SERVICE_KEY, MODEL_NAME,
    TIMEOUT, VERIFY_SSL_CERTIFICATE, etc.).

    Simple heuristic: find the first "_" followed by a substring that
    looks like a parameter key (starts with a known prefix or is a
    common connection/LLM config key).
    """
    # Common keys we look for as potential parameter starts
    KNOWN_KEYS = {
        "HOST_ADDRESS", "SERVICE_KEY", "TIMEOUT", "MODEL_NAME",
        "INSTANCE_NAME", "VERIFY_SSL_CERTIFICATE", "CERTIFICATE_FILE_PATH",
        "BINDING_NAME", "N_THREADS", "VERIFY", "SSL", "MODEL",
        "INSTANCE", "TOKEN", "KEY", "URL", "PORT", "HOST",
    }
    # We look for "_" followed by a word that is a known key start
    parts = remainder.split("_")
    for i in range(1, len(parts)):
        candidate_key = "_".join(parts[i:])
        if candidate_key.upper() in KNOWN_KEYS or any(candidate_key.upper().startswith(k) for k in KNOWN_KEYS):
            # Reconstruct position: find the index of this "_" in remainder
            pos = 0
            for _ in range(i):
                pos = remainder.find("_", pos)
                pos += 1
            return pos - 1  # Return index of the "_" before the key
    # Fallback: first underscore splits alias from key
    return remainder.find("_")



def _sanitize_alias(alias: str) -> str:
    """Normalizes a profile/binding alias into an env-safe, case-insensitive registry key."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(alias).strip().lower())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"a_{cleaned}"
    return cleaned


def _extract_bindings_from_env(prefix: str, env_data: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    clean_prefix = prefix.rstrip("_").upper()
    binding_prefix = f"{clean_prefix}_BINDINGS_"

    # Step 1: Discover all genuine binding aliases defined by BINDING_NAME
    known_aliases: Dict[str, str] = {}
    for k, v in env_data.items():
        k_upper = k.upper()
        if k_upper.startswith(binding_prefix) and k_upper.endswith("_BINDING_NAME"):
            raw_alias = k_upper[len(binding_prefix):-len("_BINDING_NAME")]
            if raw_alias:
                known_aliases[raw_alias] = _sanitize_alias(raw_alias)

    if not known_aliases:
        return {}

    bindings: Dict[str, Dict[str, Any]] = {}
    for raw_alias, sanitized in known_aliases.items():
        bindings[sanitized] = {}

    sorted_aliases = sorted(known_aliases.keys(), key=len, reverse=True)

    # Step 2: Match parameters to verified aliases
    for k, v in env_data.items():
        k_upper = k.upper()
        if not k_upper.startswith(binding_prefix):
            continue
        remainder = k_upper[len(binding_prefix):]

        matched_raw_alias = None
        param_key = None

        for a in sorted_aliases:
            marker = f"{a}_"
            if remainder.startswith(marker):
                matched_raw_alias = a
                param_key = remainder[len(marker):].lower()
                break

        if not matched_raw_alias or not param_key:
            continue

        alias = known_aliases[matched_raw_alias]

        if param_key == "binding_name":
            bindings[alias]["binding_name"] = v
        elif param_key == "verify_ssl_certificate":
            bool_ssl = _convert_to_bool(v)
            bindings[alias]["verify_ssl_certificate"] = bool_ssl
            bindings[alias].setdefault("binding_config", {})["verify_ssl_certificate"] = bool_ssl
        elif param_key == "certificate_file_path":
            cert_val = str(v).strip()
            bindings[alias]["certificate_file_path"] = cert_val
            bindings[alias].setdefault("binding_config", {})["certificate_file_path"] = cert_val
        else:
            bindings[alias].setdefault("binding_config", {})[param_key] = v

    return {a: b for a, b in bindings.items() if b.get("binding_name")}

# Profile keys that are LLM-only: capabilities and launch knobs that make no
# sense for a TTS / STT / TTI / TTV / TTM / connection profile. They MUST NOT
# be written into (or edited on) non-LLM profiles — see
# ``_purge_llm_keys_from_non_llm_profiles`` for the self-healing pass.
_LLM_ONLY_PROFILE_KEYS = frozenset({
    "VISION_ENABLED", "VIDEO_ENABLED", "IMAGE_TOKEN_COST",
    "THINKING_ENABLED", "TOOL_CALLING_ENABLED",
    "SUPPORTED_REASONING_EFFORTS", "DEFAULT_REASONING_EFFORT",
    "FORCED_CONTEXT_SIZE",
})

_PROFILE_KNOWN_KEYS = (
    "BINDING_ALIAS", "BINDING_NAME", "MODEL_NAME", "IS_DEFAULT",
    "VISION_ENABLED", "VIDEO_ENABLED", "IMAGE_TOKEN_COST",
    "THINKING_ENABLED", "TOOL_CALLING_ENABLED",
    "SUPPORTED_REASONING_EFFORTS", "DEFAULT_REASONING_EFFORT",
    "FORCED_CONTEXT_SIZE", "VERIFY_SSL_CERTIFICATE",
    "INSTANCE_NAME",
)

# Keys whose values must be coerced when edited via the wizard.
_PROFILE_BOOL_KEYS = frozenset({
    "VISION_ENABLED", "VIDEO_ENABLED", "IS_DEFAULT",
    "VERIFY_SSL_CERTIFICATE", "THINKING_ENABLED", "TOOL_CALLING_ENABLED",
})
_PROFILE_INT_KEYS = frozenset({"IMAGE_TOKEN_COST", "FORCED_CONTEXT_SIZE"})

# Defaults backfilled into existing LLM profiles so the edit menu always
# exposes the full set of profile-level attributes.
_LLM_PROFILE_DEFAULTS = {
    "VISION_ENABLED": "false",
    "VIDEO_ENABLED": "false",
    "IMAGE_TOKEN_COST": "256",
    "THINKING_ENABLED": "false",
    "TOOL_CALLING_ENABLED": "false",
    "SUPPORTED_REASONING_EFFORTS": "low, medium, high",
    "DEFAULT_REASONING_EFFORT": "",
    # Backfilled empty so the edit menu ALWAYS surfaces the context-size knob for
    # LLM profiles (an empty value means "unset" — the serializer skips it and
    # the extractor ignores it). Without this a profile created before the key
    # existed could never have its context size set from the wizard.
    "FORCED_CONTEXT_SIZE": "",
}


def _auto_promote_default(
    profiles: Dict[str, Dict[str, Any]],
    registry_order: List[str],
    active_profile_hint: Optional[str] = None,
) -> None:
    """
    READ-TIME AUTO-PROMOTION (SINGLE-DEFAULT INVARIANT, read side).

    Resolution precedence (highest first):
      1. ``active_profile_hint`` — an explicit, authoritative alias recorded in
         the YAML root by the wizard (``llm.active_profile``). It is the ONLY
         source of truth that survives stale ``is_default: true`` flags
         left over from a previous session, so a wizard-saved choice can
         never be silently overridden by dictionary iteration order.
      2. A single profile carrying ``is_default: true`` (already consistent —
         return without touching anything).
      3. First flagged profile (legacy fallback when hint is missing).
      4. First profile in registry order (legacy fallback when no flags at all).

    This mutates ``profiles`` in memory only — disk persistence is the
    responsibility of the Save flow (``_save_and_validate``).
    """
    if not profiles:
        return

    flagged = [
        alias for alias, p_data in profiles.items()
        if isinstance(p_data, dict) and p_data.get("is_default")
    ]

    hint = (active_profile_hint or "").strip().lower() or None
    if hint and hint in profiles:
        owner = hint
    elif len(flagged) == 1:
        return
    else:
        owner = flagged[0] if flagged else registry_order[0]

    for alias, p_data in profiles.items():
        if isinstance(p_data, dict):
            p_data["is_default"] = (alias == owner)


def _extract_profiles_from_env(
    prefix: str,
    bindings: Dict[str, Dict[str, Any]],
    env_data: Dict[str, str],
    active_profile_hint: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Extracts profiles from the flat env map.

    ``active_profile_hint`` (optional) is the authoritative default alias
    recorded by the wizard (see ``llm.active_profile``). When provided, it
    silently overrides any stale ``is_default`` flags during promotion.

    Profiles whose ``binding_alias`` does not resolve to a defined binding are
    still **skipped** (LollmsClient requires a binding_name to instantiate),
    but we now emit a loud, actionable warning naming both the profile alias
    and the unresolvable binding alias. This prevents the silent fallback to
    an unrelated default profile that made the wizard/client divergence look
    inexplicable.
    """
    clean_prefix = prefix.rstrip("_").upper()
    profiles = {}
    profile_prefix = f"{clean_prefix}_PROFILES_"
    default_flag_counter = 0

    for k, v in env_data.items():
        k_upper = k.upper()
        if not k_upper.startswith(profile_prefix):
            continue
        remainder = k_upper[len(profile_prefix):]

        alias = None
        key = None
        for known_key in _PROFILE_KNOWN_KEYS:
            marker = f"_{known_key}"
            if remainder.endswith(marker):
                alias = remainder[:-len(marker)]
                key = known_key
                break
        if key is None and "_ROUTING_" in remainder:
            idx = remainder.find("_ROUTING_")
            alias = remainder[:idx]
            key = "ROUTING"
        if alias is None or not alias:
            continue

        p_alias = _sanitize_alias(alias)
        if not p_alias:
            continue
        if p_alias not in profiles:
            profiles[p_alias] = {}

        if key == "BINDING_ALIAS":
            profiles[p_alias]["binding_alias"] = _sanitize_alias(v)
        elif key == "BINDING_NAME":
            profiles[p_alias]["binding_name"] = v
        elif key == "MODEL_NAME":
            profiles[p_alias]["model_name"] = v
        elif key == "INSTANCE_NAME":
            profiles[p_alias]["instance_name"] = v
        elif key == "IS_DEFAULT":
            profiles[p_alias]["is_default"] = _convert_to_bool(v)
            profiles[p_alias]["_default_flag_order"] = default_flag_counter
            default_flag_counter += 1
        elif key == "VISION_ENABLED":
            profiles[p_alias]["vision_enabled"] = _convert_to_bool(v)
        elif key == "VIDEO_ENABLED":
            profiles[p_alias]["video_enabled"] = _convert_to_bool(v)
        elif key == "IMAGE_TOKEN_COST":
            try:
                profiles[p_alias]["image_token_cost"] = int(v)
            except (TypeError, ValueError):
                pass
        elif key == "THINKING_ENABLED":
            profiles[p_alias]["thinking_enabled"] = _convert_to_bool(v)
        elif key == "TOOL_CALLING_ENABLED":
            profiles[p_alias]["tool_calling_enabled"] = _convert_to_bool(v)
        elif key == "SUPPORTED_REASONING_EFFORTS":
            raw = str(v or "").strip()
            if raw:
                efforts = [s.strip().lower() for s in raw.split(",") if s.strip()]
                profiles[p_alias]["supported_reasoning_efforts"] = efforts or ["low", "medium", "high"]
            else:
                profiles[p_alias]["supported_reasoning_efforts"] = ["low", "medium", "high"]
        elif key == "DEFAULT_REASONING_EFFORT":
            sv = str(v or "").strip().lower()
            profiles[p_alias]["default_reasoning_effort"] = sv or None
        elif key == "FORCED_CONTEXT_SIZE":
            try:
                profiles[p_alias]["forced_context_size"] = int(v)
            except (TypeError, ValueError):
                pass
        elif key == "ROUTING":
            routing_key = remainder[idx + len("_ROUTING_"):].lower()
            profiles[p_alias].setdefault("routing_config", {})[routing_key] = v
        elif key == "VERIFY_SSL_CERTIFICATE":
            profiles[p_alias].setdefault("binding_config", {})["verify_ssl_certificate"] = _convert_to_bool(v)

    # 🧩 Second pass — binding-declared per-model params (e.g. N_GPU_LAYERS,
    # CONTEXT_SIZE, FLASH_ATTN, CHAT_FORMAT). These are not in
    # ``_PROFILE_KNOWN_KEYS`` (they're binding-specific), so the first pass
    # ignored them. Attribute them to a known profile alias using the longest
    # alias match, then store under the *lowercased* declared name inside the
    # profile's ``binding_config`` so spawner bindings receive them verbatim.
    if profiles:
        known_profile_aliases = sorted(
            (a.upper() for a in profiles.keys()),
            key=len,
            reverse=True,
        )
        for k, v in env_data.items():
            k_upper = k.upper()
            if not k_upper.startswith(profile_prefix):
                continue
            remainder = k_upper[len(profile_prefix):]
            matched_alias: Optional[str] = None
            param_key: Optional[str] = None
            for raw_alias in known_profile_aliases:
                marker = f"{raw_alias}_"
                if remainder.startswith(marker):
                    matched_alias = raw_alias
                    param_key = remainder[len(marker):]
                    break
            if not matched_alias or not param_key:
                continue
            # Skip keys already consumed by the first pass (framework-managed).
            if param_key in _PROFILE_KNOWN_KEYS:
                continue
            if "_ROUTING_" in param_key:
                # Handled by first pass when alias was recognizable.
                continue
            p_alias = _sanitize_alias(matched_alias)
            profiles[p_alias].setdefault("binding_config", {})[param_key.lower()] = v

    resolved_profiles = {}
    if profiles:
        _auto_promote_default(
            profiles,
            registry_order=list(profiles.keys()),
            active_profile_hint=active_profile_hint,
        )

        for p_alias, p_data in profiles.items():
            b_alias = _sanitize_alias(p_data.get("binding_alias") or "") or None
            b_info = bindings.get(b_alias, {}) if b_alias else {}
            # A profile may name ANOTHER PROFILE as its ``binding_alias`` (e.g.
            # ``deepseek`` → ``binding_alias: qwen_3_8_27b_q3`` where that is a
            # llama_cpp profile alias, not a ``*_BINDING_NAME`` binding alias).
            # Previously such a profile was dropped entirely, so it never
            # reached the model ranking / selector. Fall back to inheriting the
            # sibling profile's binding + binding_config (one level only, to
            # avoid cycles) when the alias matches a profile instead of a
            # binding — UNLESS that would pair a LOCAL llama-cpp binding with a
            # remote-looking model name (a guaranteed "Model not found" crash).
            if not b_info and b_alias and b_alias != p_alias and b_alias in profiles:
                b_alias_orig_display = b_alias
                sibling = profiles[b_alias] or {}
                sib_b_alias = _sanitize_alias(sibling.get("binding_alias") or "") or None
                if sib_b_alias and sib_b_alias != b_alias:
                    sib_info = bindings.get(sib_b_alias, {}) or {}
                    if not sib_info.get("binding_name") and sib_b_alias in profiles:
                        # two levels (profile → profile → binding); resolve once more
                        sib2 = profiles[sib_b_alias] or {}
                        sib2_b_alias = _sanitize_alias(sib2.get("binding_alias") or "") or None
                        if sib2_b_alias and sib2_b_alias in bindings:
                            sib_info = bindings.get(sib2_b_alias, {}) or {}
                    if sib_info.get("binding_name"):
                        _sib_binding = str(sib_info.get("binding_name") or "")
                        _model_name = str(p_data.get("model_name") or "").strip()
                        _is_local_llama = "llama_cpp" in _sib_binding.lower()
                        _looks_remote = bool(_model_name) and not _model_name.lower().endswith(
                            (".gguf", ".ggml", ".bin")
                        )
                        if _is_local_llama and _looks_remote:
                            # Nonsense pairing: a LOCAL llama-cpp binding (loads a
                            # .gguf from disk) for a REMOTE model name — llama
                            # would crash with "Model not found: .../DeepSeekV4.1Flash".
                            # Self-heal by rebinding the profile to a REMOTE binding:
                            #   1. a remote binding whose alias matches binding_alias
                            #   2. the remote binding most other profiles point at
                            #   3. the first remote binding
                            # If no remote binding exists, keep refusing (skip).
                            def _is_remote_bn(bn: str) -> bool:
                                s = str(bn or "").lower()
                                return bool(s) and "llama" not in s and "ollama" not in s

                            _remote_aliases = [
                                a for a, info in bindings.items()
                                if a and a != b_alias
                                and _is_remote_bn((info or {}).get("binding_name", ""))
                            ]
                            _chosen_remote = None
                            if b_alias and b_alias not in _remote_aliases and b_alias in bindings:
                                _chosen_remote = None  # b_alias itself is local
                            # 1. exact alias match among remote bindings
                            if b_alias in _remote_aliases:
                                _chosen_remote = b_alias
                            if _chosen_remote is None and _remote_aliases:
                                # 2. remote binding referenced by the most profiles
                                _counts: dict = {a: 0 for a in _remote_aliases}
                                for _other in profiles.values():
                                    _ob = _sanitize_alias(
                                        (_other or {}).get("binding_alias") or ""
                                    ) or None
                                    if _ob in _counts:
                                        _counts[_ob] += 1
                                _best = max(_counts.items(), key=lambda kv: kv[1])
                                if _best[1] > 0:
                                    _chosen_remote = _best[0]
                            if _chosen_remote is None and _remote_aliases:
                                # 3. first remote binding
                                _chosen_remote = _remote_aliases[0]

                            if _chosen_remote:
                                b_info = bindings.get(_chosen_remote, {}) or {}
                                b_alias = _chosen_remote
                                if not p_data.get("binding_name"):
                                    p_data = {
                                        **p_data,
                                        "binding_name": b_info.get("binding_name"),
                                    }
                                # Self-heal: persist the corrected binding_alias into
                                # the effective YAML config so this warning never
                                # repeats on the next run.
                                _healed = _autoheal_profile_binding_alias(
                                    p_alias, _chosen_remote
                                )
                                if not _healed:
                                    ASCIIColors.warning(
                                        f"[config-resolver] {clean_prefix} profile '{p_alias}' "
                                        f"set binding_alias='{b_alias_orig_display}' ← a sibling "
                                        f"PROFILE using the local '{_sib_binding}' binding, but "
                                        f"its model_name '{_model_name}' is not a .gguf file. "
                                        f"Rebound it to the REMOTE binding '{_chosen_remote}' "
                                        f"(binding_name='{b_info.get('binding_name')}'). "
                                        f"Set '{p_alias}' → binding_alias: {_chosen_remote} "
                                        f"to silence this."
                                    )
                            else:
                                ASCIIColors.warning(
                                    f"[config-resolver] {clean_prefix} profile '{p_alias}' "
                                    f"sets a local llama_cpp binding via sibling profile "
                                    f"'{b_alias}' for non-.gguf model '{_model_name}', and "
                                    f"NO remote binding exists. Profile skipped — define a "
                                    f"remote binding (binding_name 'lollms'/'openai'/…) and "
                                    f"point '{p_alias}' at it."
                                )
                                b_info = {}
                        else:
                            b_info = sib_info
                            b_alias = sib_b_alias if sib_b_alias in bindings else None
                            if not p_data.get("binding_name"):
                                p_data = {
                                    **p_data,
                                    "binding_name": sibling.get("binding_name")
                                    or sib_info.get("binding_name"),
                                }

            binding_name = p_data.get("binding_name") or b_info.get("binding_name")
            base_b_config = b_info.get("binding_config", {})
            # The second extraction pass stores binding-declared per-model
            # params (n_gpu_layers, context_size, …) under a nested
            # ``binding_config`` dict on ``p_data``. Flatten it into the
            # merged dict instead of treating it as a sibling key — otherwise
            # ``merged_b_config`` would carry ``binding_config`` as a nested
            # value and lose every declared param at the top level, which is
            # exactly where spawner bindings read them from.
            profile_nested_b_config = p_data.get("binding_config") or {}
            profile_b_config = {
                k: v for k, v in p_data.items() if k not in {
                    "binding_alias", "is_default",
                    "vision_enabled", "video_enabled", "image_token_cost",
                    "thinking_enabled", "supported_reasoning_efforts", "default_reasoning_effort",
                    "forced_context_size", "model_name", "instance_name",
                    "binding_name", "routing_config", "binding_config",
                    "tool_calling_enabled", "_default_flag_order",
                }
            }
            merged_b_config = {**base_b_config, **profile_nested_b_config, **profile_b_config}
            if "model_name" in p_data:
                merged_b_config["model_name"] = p_data["model_name"]
            # For connection bindings, instance_name maps to model_name conceptually
            elif "instance_name" in p_data:
                merged_b_config["model_name"] = p_data["instance_name"]
            if not binding_name:
                # Previously a silent `continue`, which caused a healthy-looking
                # fallback to the FIRST remaining profile (typically an unrelated
                # legacy default) whenever a user's chosen profile referenced a
                # binding that didn't exist in the merged config. Surface it so
                # the effective diff is diagnosable.
                ASCIIColors.warning(
                    f"[config-resolver] {clean_prefix} profile '{p_alias}' "
                    f"references unknown binding alias '{b_alias}' — profile "
                    f"skipped (no usable binding_name). Verify the binding "
                    f"alias is spelled correctly and its *_BINDING_NAME key is "
                    f"present in the effective configuration."
                )
                continue

            # Use instance_name as model_name for connections when model_name not set
            effective_model_name = p_data.get("model_name") or p_data.get("instance_name")

            resolved_profiles[p_alias] = {
                "binding_name": binding_name,
                "binding_alias": b_alias,
                "binding_profile_name": b_alias,
                "binding_config": merged_b_config,
                "model_name": effective_model_name,
                "is_default": p_data.get("is_default", False),
                "vision_enabled": p_data.get("vision_enabled", False),
                "video_enabled": p_data.get("video_enabled", False),
                "image_token_cost": p_data.get("image_token_cost", 256),
                "thinking_enabled": p_data.get("thinking_enabled", False),
                "tool_calling_enabled": p_data.get("tool_calling_enabled", False),
                "supported_reasoning_efforts": p_data.get("supported_reasoning_efforts") or ["low", "medium", "high"],
                "default_reasoning_effort": p_data.get("default_reasoning_effort") or None,
                "forced_context_size": p_data.get("forced_context_size"),
                "routing_config": p_data.get("routing_config", {})
            }
    return resolved_profiles

def _get_configured_aliases(binding_type: str, config_map: Dict[str, str], category: str = "BINDINGS") -> List[str]:
    cat = category.upper()
    prefix = f"{binding_type.rstrip('_').upper()}_{cat}_"
    aliases = set()

    if cat == "BINDINGS":
        # Discovered strictly from _BINDING_NAME declaration
        for k, v in config_map.items():
            k_upper = k.upper()
            if k_upper.startswith(prefix) and k_upper.endswith("_BINDING_NAME"):
                alias = k_upper[len(prefix):-len("_BINDING_NAME")]
                if alias:
                    aliases.add(alias)
        return sorted(aliases)

    elif cat == "PROFILES":
        # Discovered strictly from _BINDING_ALIAS or known profile keys
        for k, v in config_map.items():
            k_upper = k.upper()
            if not k_upper.startswith(prefix):
                continue
            remainder = k_upper[len(prefix):]
            if remainder.endswith("_BINDING_ALIAS"):
                alias = remainder[:-len("_BINDING_ALIAS")]
                if alias:
                    aliases.add(alias)
            else:
                for known_key in _PROFILE_KNOWN_KEYS:
                    marker = f"_{known_key}"
                    if remainder.endswith(marker):
                        alias = remainder[:-len(marker)]
                        if alias:
                            aliases.add(alias)
                        break
                if "_ROUTING_" in remainder:
                    idx = remainder.find("_ROUTING_")
                    if idx > 0:
                        alias = remainder[:idx]
                        if alias:
                            aliases.add(alias)
        return sorted(aliases)

    return sorted(aliases)

def _get_binding_keys(binding_type: str, alias: str, config_map: Dict[str, str]) -> Dict[str, str]:
    prefix = f"{binding_type.rstrip('_').upper()}_BINDINGS_{alias.upper()}_"
    return {k[len(prefix):].upper(): v for k, v in config_map.items() if k.upper().startswith(prefix)}

def _get_profile_keys(binding_type: str, alias: str, config_map: Dict[str, str]) -> Dict[str, str]:
    prefix = f"{binding_type.rstrip('_').upper()}_PROFILES_{alias.upper()}_"
    return {k[len(prefix):].upper(): v for k, v in config_map.items() if k.upper().startswith(prefix)}

def _get_configured_command_aliases(binding_type: str, config_map: Dict[str, str]) -> List[str]:
    """Returns the ``<binding_alias>_<command_alias>`` identifiers currently mapped.

    Command env keys live at ``<MOD>_CMDS_<binding_alias>_<command_alias>_<PARAM>``.
    We discover them by scanning for key suffixes that mark a well-formed
    command entry: ``_NAME`` (required) — this is what ``_extract_commands_from_env``
    uses too. The returned identifiers are the *full* aliases (including the
    binding alias prefix), because the wizard routes them back through
    ``_edit_keys_menu`` which builds ``<MOD>_CMDS_<alias>_`` prefixes.
    """
    mod = binding_type.rstrip("_").upper()
    common_prefix = f"{mod}_CMDS_"
    aliases: set = set()
    for k in config_map:
        ku = k.upper()
        if not ku.startswith(common_prefix) or not ku.endswith("_NAME"):
            continue
        remainder = ku[len(common_prefix):-len("_NAME")]
        if remainder:
            aliases.add(remainder.lower())
    return sorted(aliases)

def _get_binding_commands(b_name: str, b_type: str, scope: str = "all") -> List[Dict[str, Any]]:
    """Returns the command declarations from a binding's description.yaml.

    Reads BOTH ``commands:`` (binding scope) and ``profile_commands:`` (profile
    scope) unless ``scope`` narrows it to ``"binding"`` or ``"profile"``. Each
    returned entry is normalised through the shared
    :mod:`lollms_client.lollms_command_schema` so the wizard, the GUI and
    ``lollms_config_api`` all agree on the schema.

    Every entry carries a ``scope`` field (``"binding"`` | ``"profile"``), a
    normalised ``parameters`` list (rich parameter types + dynamic hooks) and
    the ``interactive`` / ``co_commands`` / ``templates`` metadata. Returns
    ``[]`` when the binding declares no commands or the descriptor is
    unavailable.
    """
    if not b_name:
        return []
    try:
        desc = _get_binding_description(b_name, b_type) or {}
    except Exception:
        return []
    from lollms_client.lollms_command_schema import (
        SCOPE_BINDING,
        SCOPE_PROFILE,
        normalize_command,
    )

    wanted = None
    if scope in (SCOPE_BINDING, SCOPE_PROFILE):
        wanted = scope

    commands: List[Dict[str, Any]] = []
    seen: set = set()
    for block_key, block_scope in (("commands", SCOPE_BINDING),
                                   ("profile_commands", SCOPE_PROFILE)):
        if wanted and block_scope != wanted:
            continue
        raw = desc.get(block_key)
        if not isinstance(raw, list):
            continue
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            dedup = (block_scope, name.strip().upper())
            if dedup in seen:
                continue
            seen.add(dedup)

            # Normalise the templates (tolerate list-of-{name,value} form and
            # preserve optional size).
            raw_templates = entry.get("templates") or []
            templates: List[Dict[str, Any]] = []
            if isinstance(raw_templates, list):
                for t in raw_templates:
                    if not isinstance(t, dict):
                        continue
                    tname = t.get("name")
                    if not isinstance(tname, str) or not tname.strip():
                        continue
                    raw_tparams = t.get("parameters") or {}
                    if isinstance(raw_tparams, list):
                        raw_tparams = {
                            str(tp.get("name")): tp.get("value")
                            for tp in raw_tparams
                            if isinstance(tp, dict) and tp.get("name")
                        }
                    if not isinstance(raw_tparams, dict):
                        raw_tparams = {}
                    clean_params = {
                        str(k).strip(): v
                        for k, v in raw_tparams.items()
                        if str(k).strip()
                    }
                    tmpl = {
                        "name": tname.strip(),
                        "description": str(t.get("description") or "").strip(),
                        "parameters": clean_params,
                    }
                    if t.get("size"):
                        tmpl["size"] = str(t.get("size")).strip()
                    templates.append(tmpl)

            # Forward extra declarations the shared normalizer understands.
            entry_with_templates = dict(entry)
            entry_with_templates["templates"] = templates
            commands.append(
                normalize_command(
                    entry_with_templates,
                    scope=block_scope,
                    invocable=True,  # wizard assumes declared == implemented
                )
            )
    if not commands and wanted in (None, SCOPE_PROFILE) and str(b_type or "").lower() == "llm":
        commands.extend(_universal_llm_profile_commands())
    return commands


def _universal_llm_profile_commands() -> List[Dict[str, Any]]:
    """Profile-scoped commands available on every LLM binding.

    LLM bindings rarely declare ``profile_commands`` yet every binding inherits
    the ``LollmsLLMBinding`` methods these commands map to, so the profile modal
    exposes them uniformly (model info, context window, token counting).
    """
    from lollms_client.lollms_command_schema import SCOPE_PROFILE, normalize_command

    declarations: List[Dict[str, Any]] = [
        {
            "name": "get_model_info",
            "title": "Model Info",
            "description": "Returns metadata reported by the binding for this profile's model.",
            "parameters": [],
            "output": [
                {"name": "status", "type": "bool"},
                {"name": "data", "type": "dict"},
            ],
        },
        {
            "name": "get_ctx_size",
            "title": "Context Size",
            "description": "Reports the effective context window (tokens) for this profile's model.",
            "parameters": [
                {
                    "name": "model_name",
                    "type": "str",
                    "description": "Override model name (blank = the profile's model).",
                    "mandatory": False,
                }
            ],
            "output": [
                {"name": "status", "type": "bool"},
                {"name": "data", "type": "int"},
            ],
        },
        {
            "name": "count_tokens",
            "title": "Count Tokens",
            "description": "Counts the tokens of a text snippet using this profile's model tokenizer.",
            "parameters": [
                {
                    "name": "text",
                    "type": "textarea",
                    "description": "Text to tokenize.",
                    "mandatory": True,
                }
            ],
            "output": [
                {"name": "status", "type": "bool"},
                {"name": "data", "type": "int"},
            ],
        },
    ]
    return [
        normalize_command(d, scope=SCOPE_PROFILE, invocable=True)
        for d in declarations
    ]

# ─────────────────────────────────────────────────────────────────────────────
# 3. Unified Client Resolver
# ─────────────────────────────────────────────────────────────────────────────

_LAZY_MODALITIES = frozenset({"tti", "tts", "stt", "ttm", "ttv", "connection", "rag", "secrets"})


def _demote_non_llm_defaults(
    b_type: str,
    profiles: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Prevents eager instantiation of non-LLM modalities at client startup.

    ``LollmsClient.__init__`` calls ``_eagerly_instantiate_default`` for every
    modality whose registry contains a profile flagged ``is_default=True``.
    For local spawner bindings (e.g. diffusers) this spawns a subprocess
    daemon even when the user only intended to use a remote LLM/TTI profile.

    This function strips ``is_default`` from all profiles of non-LLM
    modalities so the client constructor skips them.  Actual instantiation
    is deferred to the first explicit ``switch_*()`` call or modality use.

    LLM is intentionally untouched — it is the core engine and must be
    eagerly available.
    """
    if b_type in _LAZY_MODALITIES:
        for p_data in profiles.values():
            if isinstance(p_data, dict) and p_data.get("is_default"):
                p_data["is_default"] = False
    return profiles


def _is_modality_configured(b_type: str, env_data: Dict[str, str]) -> bool:
    prefix = b_type.upper()
    if env_data.get(f"{prefix}_BINDING_NAME"):
        return True
    for k, v in env_data.items():
        ku = k.upper()
        if not v:
            continue
        if ku.startswith(f"{prefix}_BINDINGS_") and ku.endswith("_BINDING_NAME"):
            return True
        if ku.startswith(f"{prefix}_PROFILES_") and (ku.endswith("_BINDING_ALIAS") or ku.endswith("_BINDING_NAME") or ku.endswith("_MODEL_NAME")):
            return True
    return False

def get_client_from_env(
    cli_env_path: Optional[str] = None,
    conf_dict: Optional[Dict[str, Any]] = None,
    conf_file: Optional[Union[str, Path]] = None,
    entry: Optional[str] = None,
    create_llm: bool = True,
    create_tti: Optional[bool] = None,
    create_stt: Optional[bool] = None,
    create_tts: Optional[bool] = None,
    create_ttm: Optional[bool] = None,
    create_ttv: Optional[bool] = None,
    create_connection: Optional[bool] = None,
    create_rag: Optional[bool] = None,
    create_secrets: Optional[bool] = None,
    run_wizard_if_fail: bool = True,
    require_bindings: Optional[List[str]] = None,
) -> "LollmsClient":
    """Build a LollmsClient from the environment/config files.

    Args:
        require_bindings: Optional list of modality names that MUST be
            configured (e.g. ``["llm", "secrets"]``). Any missing required
            modality triggers the interactive wizard (when
            ``run_wizard_if_fail`` is True) and, if still missing afterwards,
            raises ``ValueError``. Requiring a modality also forces its
            ``create_*`` flag on so it is actually instantiated.
    """
    from lollms_client import LollmsClient

    resolved_env: Dict[str, str] = {}
    config_sources: List[Path] = []

    # Track provenance of every file that contributes to the effective config.
    # This is the anti-confusion mechanism: printing it makes it obvious that
    # the wizard's `~/.lollms/config.yaml` is being overridden by a stray
    # per-project file when the user reports "lollms-code uses the wrong model".

    # Prioritize the shared, machine-wide config file (respects $LOLLMS_CONFIG_FILE).
    home_yaml = _get_default_config_file()
    if home_yaml.exists():
        try:
            yaml_data = load_yaml_file(home_yaml)
            resolved_env.update(_flatten_dict_to_env(yaml_data))
            config_sources.append(home_yaml)
        except Exception as e:
            ASCIIColors.warning(f"Failed to parse global config at {home_yaml}: {e}")

    # Local `.lollms_code/config.yaml` — PROJECT-LOCAL, authoritative by default.
    #
    # Running an app (lollms-code, lollms-bot in a workspace, …) from a
    # directory that carries its own `.lollms_code/config.yaml` is a deliberate
    # per-project choice. That file must therefore be the effective config for
    # this process, so `/config`, the wizard's save, and the runtime all target
    # the SAME file. `LOLLMS_PROJECT_CONFIG=0` disables this if a user wants to
    # lock every workspace to the shared global file.
    #
    # Note on precedence: the project file is loaded *after* the global file so
    # its keys naturally override via dict.update(). This is what makes
    # project-scoped selections (LLM_ACTIVE_PROFILE, per-profile is_default,
    # binding configs) win over the shared global values.
    local_yaml = _get_project_config_file()
    if local_yaml.exists():
        if _is_project_config_enabled():
            try:
                yaml_data = load_yaml_file(local_yaml)
                resolved_env.update(_flatten_dict_to_env(yaml_data))
                config_sources.append(local_yaml)
            except Exception as e:
                ASCIIColors.warning(f"Failed to parse project config at {local_yaml}: {e}")
        else:
            ASCIIColors.warning(
                f"[config-resolver] Project-local config at '{local_yaml}' is "
                f"present but explicitly disabled (LOLLMS_PROJECT_CONFIG=0). "
                f"The shared global config is authoritative for this process."
            )

    # Finally, the specified conf_file (if any)
    if conf_file:
        p = Path(conf_file).expanduser()
        if p.exists() and p.suffix in (".yaml", ".yml"):
            try:
                yaml_data = load_yaml_file(p)
                data = _descend_into_entry(yaml_data, entry)
                resolved_env.update(_flatten_dict_to_env(data))
                config_sources.append(p)
            except Exception as e:
                ASCIIColors.warning(f"Failed to parse configuration at {conf_file}: {e}")

    if config_sources:
        ASCIIColors.info(
            f"[config-resolver] Effective configuration sources: "
            f"{[str(p) for p in config_sources]}"
        )

    # Apply conf_dict overrides
    if conf_dict:
        resolved_env.update(_flatten_dict_to_env(conf_dict))

    # 📂 Pop the client-wide data folder out of the flat map so it does not
    # leak into modality resolution.
    lollms_data_folder = resolved_env.pop("LOLLMS_DATA_FOLDER", None)

    # 🎯 Pop the authoritative active-LLM selection if present. This is the
    # wizard's persisted "user clicked Set as default" marker
    # (``llm.active_profile`` in YAML, flattened to ``LLM_ACTIVE_PROFILE``).
    # It overrides every other heuristic — a stale ``is_default: true`` flag
    # from a prior session cannot win against it.
    llm_active_profile = (resolved_env.pop("LLM_ACTIVE_PROFILE", "") or "").strip().lower() or None

    if create_llm and not _is_modality_configured("llm", resolved_env):
        if run_wizard_if_fail:
            ASCIIColors.yellow("⚠️ LLM Configuration incomplete. Starting wizard...")
            run_wizard_and_save()
            home_yaml = _get_default_config_file()
            if home_yaml.exists():
                try:
                    yaml_data = load_yaml_file(home_yaml)
                    resolved_env.update(_flatten_dict_to_env(yaml_data))
                except Exception:
                    pass
            if not _is_modality_configured("llm", resolved_env):
                raise ValueError("Wizard completed but LLM configuration is still missing.")
        else:
            raise ValueError("LLM configuration is missing.")

    # ── REQUIRED BINDINGS ("require this type or run the wizard") ─────────────
    # A caller can demand that specific modalities be configured (e.g.
    # require_bindings=["llm", "secrets"]). Any missing required modality runs
    # the interactive wizard once (when allowed), then re-validates; if it is
    # still missing we fail with an actionable error. Requiring a modality also
    # forces its create_* flag on so it is genuinely instantiated.
    if require_bindings:
        _req = [str(b).strip().lower() for b in require_bindings if str(b).strip()]
        _known_modalities = {
            "llm", "tti", "tts", "stt", "ttm", "ttv",
            "connection", "rag", "secrets",
        }
        _unknown = [m for m in _req if m not in _known_modalities]
        if _unknown:
            raise ValueError(
                f"Unknown modality name(s) in require_bindings: {', '.join(_unknown)}. "
                f"Valid modalities: {', '.join(sorted(_known_modalities))}."
            )
        _missing = [m for m in _req if not _is_modality_configured(m, resolved_env)]
        if _missing:
            if run_wizard_if_fail:
                ASCIIColors.yellow(
                    f"Required binding(s) not configured: {', '.join(_missing)}. "
                    "Starting wizard..."
                )
                run_wizard_and_save()
                home_yaml = _get_default_config_file()
                if home_yaml.exists():
                    try:
                        yaml_data = load_yaml_file(home_yaml)
                        resolved_env.update(_flatten_dict_to_env(yaml_data))
                    except Exception:
                        pass
                _missing = [m for m in _req if not _is_modality_configured(m, resolved_env)]
            if _missing:
                raise ValueError(
                    f"Required binding(s) still not configured after wizard: "
                    f"{', '.join(_missing)}. Configure them via `lollms-client-config`."
                )
        # Force-create every required modality so it is actually instantiated.
        if "llm" in _req:
            create_llm = True
        if "tti" in _req:
            create_tti = True
        if "tts" in _req:
            create_tts = True
        if "stt" in _req:
            create_stt = True
        if "ttm" in _req:
            create_ttm = True
        if "ttv" in _req:
            create_ttv = True
        if "connection" in _req:
            create_connection = True
        if "rag" in _req:
            create_rag = True
        if "secrets" in _req:
            create_secrets = True

    auto_detect_map = {
        "tti": create_tti, "tts": create_tts, "stt": create_stt,
        "ttm": create_ttm, "ttv": create_ttv, "connection": create_connection,
        "rag": create_rag, "secrets": create_secrets,
    }
    # Opt-in semantics: None means "do not create". Only True triggers loading.
    for mod, flag in auto_detect_map.items():
        if flag is None:
            auto_detect_map[mod] = False

    kwargs = {}
    binding_types = {
        "llm": create_llm,
        **auto_detect_map,
    }

    for b_type, should_create in binding_types.items():
        if not should_create:
            continue
        prefix = b_type.upper()

        bindings = _extract_bindings_from_env(prefix, resolved_env)
        # The active-profile hint is LLM-specific (the wizard only records
        # `llm.active_profile`). Non-LLM modalities keep the legacy heuristic.
        profiles = _extract_profiles_from_env(
            prefix,
            bindings,
            resolved_env,
            active_profile_hint=(llm_active_profile if b_type == "llm" else None),
        )

        # ``secrets`` maps to the singular ``secret_*`` kwarg prefix on LollmsClient.
        kwarg_prefix = "secret" if b_type == "secrets" else b_type
        if bindings:
            kwargs[f"{kwarg_prefix}_binding_profiles"] = bindings
        if profiles:
            kwargs[f"{kwarg_prefix}_model_profiles"] = profiles

        if bindings or profiles:
            ASCIIColors.info(f"[get_client_from_env] Hydrated {b_type.upper()} profiles into client.")

        default_profile = next((p for p in profiles.values() if p.get("is_default")), None)
        if not default_profile and profiles:
            default_profile = next(iter(profiles.values()))

        binding_name = None
        binding_config = {}

        if default_profile:
            binding_name = default_profile.get("binding_name")
            binding_config = dict(default_profile.get("binding_config", {}))
        elif bindings:
            first_alias = next(iter(bindings))
            binding_name = bindings[first_alias].get("binding_name")
            binding_config = dict(bindings[first_alias].get("binding_config", {}))

        if binding_name:
            if default_profile and default_profile.get("model_name") and "model_name" not in binding_config:
                binding_config["model_name"] = default_profile["model_name"]

            kwargs[f"{kwarg_prefix}_binding_name"] = binding_name
            kwargs[f"{kwarg_prefix}_binding_config"] = binding_config

        # LLM-specific diagnostics: confirm what was actually resolved so the
        # user can immediately compare `/config` (effective) with the wizard
        # (on-disk global config).
        if b_type == "llm":
            resolved_alias: Optional[str] = None
            if default_profile is not None:
                for a, p in profiles.items():
                    if p is default_profile:
                        resolved_alias = a
                        break
            if resolved_alias:
                ASCIIColors.info(
                    f"[config-resolver] Resolved LLM profile: '{resolved_alias}' "
                    f"-> binding='{binding_name}' model='{default_profile.get('model_name')}' "
                    f"(requested active_profile='{llm_active_profile}')"
                )
            if llm_active_profile and resolved_alias != llm_active_profile:
                ASCIIColors.error(
                    f"[config-resolver] Requested LLM alias '{llm_active_profile}' "
                    f"was NOT usable. Usable profiles: {list(profiles.keys())}. "
                    f"See warnings above (likely a missing binding reference in "
                    f"one of the source files). Falling back to "
                    f"'{resolved_alias or binding_name}'."
                )

    if lollms_data_folder:
        kwargs["lollms_data_folder"] = lollms_data_folder

    return LollmsClient(**kwargs)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Interactive Wizard
# ─────────────────────────────────────────────────────────────────────────────

def _list_llm_bindings() -> List[str]:
    try:
        from lollms_client.lollms_bindings_utils import list_bindings
        return [b if isinstance(b, str) else b.get("name") for b in list_bindings("llm") if b]
    except: return ["ollama", "openai", "lollms", "vllm", "llama_cpp_server"]

def _list_bindings_by_type(b_type: str) -> List[str]:
    try:
        from lollms_client.lollms_bindings_utils import list_bindings
        return [b if isinstance(b, str) else b.get("name") for b in list_bindings(b_type) if b]
    except: return []

def _list_connection_bindings() -> List[str]:
    """List connection bindings by scanning the connection_bindings directory."""
    try:
        from lollms_client.lollms_connection_binding import get_available_bindings
        return [b.get("binding_name") or b.get("title", "") for b in get_available_bindings() if b]
    except Exception:
        return []

def _get_binding_description(b_name: str, b_type: str) -> Optional[Dict[str, Any]]:
    try:
        from lollms_client.lollms_bindings_utils import get_binding_desc
        d = get_binding_desc(b_name, b_type)
        return d if isinstance(d, dict) and "error" not in d else None
    except: return None

def _convert_value(raw: str, p_type: str) -> Any:
    from lollms_client.lollms_utilities import to_int, to_float

    if p_type == "bool": return raw.lower() in ("true", "1", "yes", "y")
    elif p_type in ("password", "secret", "passphrase", "str"):
        return raw
    elif p_type == "int":
        coerced = to_int(raw)
        return coerced if coerced is not None else raw
    elif p_type == "float":
        coerced = to_float(raw)
        return coerced if coerced is not None else raw
    return raw

def _format_env_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)

def _safe_input(prompt: str, default: str = "") -> str:
    try:
        val = input(f"{prompt} [{default}]: ").strip()
        return val if val else default
    except EOFError: return default

def _safe_input_or_back(prompt: str, default: str = "") -> Optional[str]:
    """Text input where entering 'b' or 'back' (case-insensitive) returns None to go back."""
    try:
        val = input(f"{prompt} [{default}] (b=back): ").strip()
        if val.lower() in ("b", "back"):
            return None
        return val if val else default
    except EOFError: return default

def _safe_select(prompt: str, choices: List[str], allow_back: bool = True) -> Optional[str]:
    """Interactive selection with an explicit Back/Cancel escape entry.

    Returns the selected choice string, or None when the user goes back.
    """
    escape_label = "↩ Back" if allow_back else "🚫 Cancel"
    choices_with_escape = list(choices) + [escape_label]
    try:
        menu = Menu(prompt, mode=Menu.MODE_RETURN)
        menu.set_intro("Use arrow keys to navigate. Select an option and press Enter.")
        for c in choices_with_escape: menu.add_choice(c, value=c)
        selection = menu.run()
        if selection == escape_label:
            return None
        return selection
    except:
        ASCIIColors.yellow(f"\n(Fallback) {prompt}")
        for i, c in enumerate(choices_with_escape): ASCIIColors.cyan(f"  {i+1}. {c}")
        raw = _safe_input("Enter number", str(len(choices_with_escape)))
        try:
            val = int(raw)
            if 1 <= val <= len(choices):
                return choices[val-1]
            return None
        except: return None

def _safe_confirm(prompt: str, default: bool = False) -> bool:
    """Plain-text confirmation. Deliberately avoids the interactive Menu so it
    can be safely invoked from inside another menu's callback (nested menus
    corrupt the terminal state and silently return defaults)."""
    raw = _safe_input(f"{prompt} (y/n)", "y" if default else "n")
    return raw.lower().startswith("y")

_BACK_SENTINEL = "__WIZARD_BACK__"
_BACK_VALUE = "__BACK__"


def _is_back_choice(selection: Any) -> bool:
    """Checks whether the user's menu selection represents a Back or Exit action."""
    if selection is None or selection is False or selection == _BACK_VALUE:
        return True
    if isinstance(selection, str):
        clean = selection.strip()
        if clean in (
            _BACK_VALUE, "↩ Back", "Back", "back", "b", "↩",
            "🚪 Exit without Saving", "↩ Back to Chat", "↩ Back to Main Menu"
        ):
            return True
        if clean.endswith("Back") or clean.startswith("↩"):
            return True
    if isinstance(selection, dict):
        val = selection.get("value") or selection.get("name") or selection.get("title")
        return _is_back_choice(val)
    return False


def _prompt_param(name: str, desc: str, ptype: str, mandatory: bool, default: Any, options: Optional[List[Any]] = None) -> Any:
    from lollms_client.lollms_utilities import to_int, to_float

    ASCIIColors.rich_print(f"\n[bold cyan]── {name} ──[/bold cyan]")
    if desc: ASCIIColors.rich_print(f"[dim]{desc[:120]}{'...' if len(desc)>120 else ''}[/dim]")
    ASCIIColors.rich_print(f"Type: [yellow]{ptype}[/yellow] {'[red](required)[/red]' if mandatory else '[dim](optional)[/dim]'}")

    # Declared choice list -> render a numbered selectable menu instead of free text.
    if options:
        labels = [str(o) for o in options]
        picked = _safe_select(f"Select {name}", labels)
        if picked is None:
            return _BACK_SENTINEL
        idx = labels.index(picked)
        raw = options[idx]
        if ptype in ("int", "float"):
            return to_int(raw) if ptype == "int" else to_float(raw)
        if ptype == "bool":
            return str(raw).lower() in ("true", "1", "yes", "on")
        return raw

    if ptype == "bool":
        return _safe_confirm(f"Enable {name} (yes/no):", default if isinstance(default, bool) else False)
    elif ptype in ("password", "secret", "passphrase"):
        # Masked entry for secrets (vault passphrase, tokens, …). Falls back to
        # plain visible input when the terminal cannot hide input (e.g. piped).
        import sys as _sys
        if _sys.stdin.isatty():
            try:
                import getpass
                hidden = getpass.getpass(f"Enter {name}" + (" (leave blank to keep locked)" if not mandatory else "") + ": ")
                return _convert_value(hidden, ptype)
            except Exception:
                pass
        ans = _safe_input_or_back(f"Enter {name}", "")
        if ans is None:
            return _BACK_SENTINEL
        return _convert_value(ans, ptype)
    elif ptype in ("file", "path_file", "audio_file", "file_path"):
        # File-path parameter (e.g. a reference audio clip for voice cloning).
        # The CLI asks for a path; the GUI renders a file picker for the same type.
        ASCIIColors.rich_print("[dim]Enter a file path (use ~ for your home directory).[/dim]")
        ans = _safe_input_or_back(f"Enter {name}", str(default) if default is not None else "")
        if ans is None:
            return _BACK_SENTINEL
        if not ans.strip() and mandatory:
            ASCIIColors.red("  ⚠ Required. Please enter a file path.")
            return _prompt_param(name, desc, ptype, mandatory, default)
        if ans.strip():
            ans = str(Path(ans.strip()).expanduser())
        return ans
    elif ptype in ("int", "float"):
        ans = _safe_input_or_back(f"Enter {name}", str(default) if default is not None else "")
        if ans is None:
            return _BACK_SENTINEL
        if not ans.strip() and mandatory:
            ASCIIColors.red("  ⚠ Required. Please enter a numeric value.")
            return _prompt_param(name, desc, ptype, mandatory, default)
        coerced = to_int(ans) if ptype == "int" else to_float(ans)
        if coerced is None:
            if mandatory:
                ASCIIColors.red("  ⚠ Not a valid number. Please enter a numeric value.")
                return _prompt_param(name, desc, ptype, mandatory, default)
            return _convert_value(ans, ptype)
        return coerced
    else:
        ans = _safe_input_or_back(f"Enter {name}", str(default) if default is not None else "")
        if ans is None:
            return _BACK_SENTINEL
        if not ans.strip() and mandatory:
            ASCIIColors.red("  ⚠ Required. Please enter a value.")
            return _prompt_param(name, desc, ptype, mandatory, default)
        return _convert_value(ans, ptype)

def _normalize_legacy_input_parameters(entries: Any) -> List[Dict[str, Any]]:
    if not isinstance(entries, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for entry in entries:
        if isinstance(entry, dict) and entry.get("name"):
            item = dict(entry)
            # Preserve the legacy `default` key AND expose it under
            # `default_value` so both the modern prompt reader (which reads
            # `default`) and any `default_value`-based consumers keep working.
            # Dropping `default` here silently lost every binding's defaults.
            if "default" in item and "default_value" not in item:
                item["default_value"] = item["default"]
            normalized.append(item)
    return normalized


def _normalize_legacy_parameters_dict(desc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Rebuilds a modern `parameters` dict from a legacy `input_parameters` list.

    Legacy schema: list of {'name', 'type', 'description', 'default', ...}.
    Modern schema: dict keyed by parameter name.
    """
    params_dict: Dict[str, Dict[str, Any]] = {}
    for item in _normalize_legacy_input_parameters(desc.get("input_parameters", [])):
        params_dict[item["name"]] = item
    return params_dict


def _configure_binding_instance(b_type: str, b_name: str, alias: str, config_map: Dict[str, str]):
    prefix = f"{b_type.upper()}_BINDINGS_{alias.upper()}_"
    temp_params: Dict[str, str] = {"BINDING_NAME": b_name}
    ASCIIColors.green(f"\n  ✓ Selected {b_type.upper()} binding: {b_name} (Alias: {alias})")

    desc = _get_binding_description(b_name, b_type)
    if desc:
        # BINDING-instance configuration only. Per the schema contract,
        # ``global_input_parameters`` describes the *server / binding* itself
        # (host, ports, auth, SSL, launch modes) and is what this wizard must
        # ask for. ``model_input_parameters`` describes a *specific model*
        # (per-model launch knobs, sampling defaults, capability flags) and is
        # prompted separately by ``_configure_model_profile_parameters`` — so
        # it MUST NOT be merged in here (otherwise the user is asked for
        # model-level values while configuring the binding, and they land in
        # the binding instance config instead of the model profile).
        raw_params = list(desc.get("global_input_parameters", []))
        # Legacy ``input_parameters`` is the binding-instance block for families
        # that predate the global/model split (secret bindings among them). It
        # must be merged in even when ``global_input_parameters`` is empty —
        # otherwise a binding declaring only a per-model ``profiles`` dict would
        # silently skip its own instance parameters (vault_path, argon2_* …).
        if desc.get("input_parameters"):
            raw_params = _normalize_legacy_input_parameters(desc.get("input_parameters", [])) + raw_params
        if not raw_params:
            raw_params = _normalize_legacy_input_parameters(desc.get("input_parameters", []))

        seen_names = set()
        params = []
        for p in raw_params:
            pname = p.get("name", "")
            if not pname or pname == "model_name":
                continue
            # Composite (dict/list) declarations (e.g. the secrets binding's
            # ``profiles`` matrix) are not scalar wizard prompts — they belong
            # to the profile or are edited programmatically, never typed in.
            if str(p.get("type", "str")).lower() in ("dict", "list"):
                continue
            name_key = pname.lower()
            if name_key in seen_names:
                continue
            seen_names.add(name_key)
            params.append(p)
        for p in params:
            pname = p.get("name", "")
            ptype = str(p.get("type", "str"))
            # Secret parameters (declared ``is_secret: true``) are prompted with
            # masked input so their value never echoes to the console.
            if p.get("is_secret") or p.get("sensitive"):
                ptype = "password"
            val = _prompt_param(pname, p.get("description", ""), ptype, p.get("mandatory", False), p.get("default"))
            if val is _BACK_SENTINEL:
                ASCIIColors.yellow("\n  ⚠️ Binding configuration cancelled.")
                return
            temp_params[pname.upper()] = _format_env_value(val)
    else:
        ASCIIColors.yellow("\n  No description.yaml found. Using standard server configuration.\n")
        default_host = "http://localhost:9642" if b_type in ("tti", "tts", "stt") else "http://localhost:8000"
        host_val = _prompt_param("host_address", f"The host address of the {b_type.upper()} server", "str", False, default_host)
        if host_val is _BACK_SENTINEL:
            ASCIIColors.yellow("\n  ⚠️ Binding configuration cancelled.")
            return
        temp_params["HOST_ADDRESS"] = _format_env_value(host_val)

        key_val = _prompt_param("service_key", f"API / Service Key for the {b_type.upper()} server (leave blank if none)", "str", False, "")
        if key_val is _BACK_SENTINEL:
            ASCIIColors.yellow("\n  ⚠️ Binding configuration cancelled.")
            return
        if key_val:
            temp_params["SERVICE_KEY"] = _format_env_value(key_val)

        ssl_val = _prompt_param("verify_ssl_certificate", "Verify SSL certificate", "bool", False, False)
        if ssl_val is _BACK_SENTINEL:
            ASCIIColors.yellow("\n  ⚠️ Binding configuration cancelled.")
            return
        temp_params["VERIFY_SSL_CERTIFICATE"] = _format_env_value(ssl_val)

    for k, v in temp_params.items():
        config_map[prefix + k] = v
    ASCIIColors.green(f"\n  ✓ Successfully configured {b_type.upper()} binding '{alias}'.")

def _generate_unique_alias(base: str, existing_aliases: List[str]) -> str:
    """Generates a unique alias by auto-incrementing if the base name already exists.

    If 'master' exists, returns 'master_2', 'master_3', etc.
    The sanitized base is used for collision detection.
    """
    sanitized_base = _sanitize_alias(base)
    if sanitized_base not in existing_aliases:
        return sanitized_base

    counter = 2
    while f"{sanitized_base}_{counter}" in existing_aliases:
        counter += 1
    return f"{sanitized_base}_{counter}"


def _add_binding_flow(b_type: str, config_map: Dict[str, str]):
    bindings = _list_bindings_by_type(b_type)
    if not bindings: return
    selected = _safe_select(f"Select a {b_type.upper()} binding:", bindings)
    if not selected:
        ASCIIColors.yellow("\n  ⚠️ Binding selection cancelled.")
        return
    existing = _get_configured_aliases(b_type, config_map, "BINDINGS")
    raw_alias = _safe_input_or_back("Enter an alias for this binding", "master")
    if raw_alias is None:
        ASCIIColors.yellow("\n  ⚠️ Binding creation cancelled.")
        return
    if not raw_alias.strip():
        alias = _generate_unique_alias("master", existing)
        ASCIIColors.info(f"  ℹ️ Auto-named binding: {alias}")
    else:
        alias = _generate_unique_alias(raw_alias, existing)
        if alias != _sanitize_alias(raw_alias):
            ASCIIColors.info(f"  ℹ️ Name collision resolved: {alias}")
    if alias: _configure_binding_instance(b_type, selected, alias, config_map)

def _rename_entry(b_type: str, category: str, old_alias: str, config_map: Dict[str, str]) -> Optional[str]:
    """
    Renames a binding or profile alias by rewriting all keys in config_map.
    Example: LLM_BINDINGS_MASTER_HOST -> LLM_BINDINGS_NEW_ALIAS_HOST.
    Ensures referential integrity for profiles pointing to renamed bindings.
    """
    cat_upper = category.upper()
    old_alias_clean = _sanitize_alias(old_alias)
    raw_alias = _safe_input_or_back(f"Enter new instance name for '{old_alias}'", old_alias_clean)
    if raw_alias is None:
        ASCIIColors.yellow("\n  ⚠️ Rename cancelled.")
        return None

    new_alias = _sanitize_alias(raw_alias)
    if new_alias != raw_alias.strip().lower():
        ASCIIColors.info(f"  ℹ️ Sanitized alias to: '{new_alias}'")

    if new_alias == old_alias_clean:
        ASCIIColors.yellow("\n  ⚠️ Alias unchanged.")
        return None

    existing = _get_configured_aliases(b_type, config_map, cat_upper)
    if any(_sanitize_alias(a) == new_alias for a in existing):
        ASCIIColors.red(f"\n  ❌ Instance name '{new_alias}' already exists for {b_type.upper()} {cat_upper.lower()}.")
        return None

    old_prefix = f"{b_type.upper()}_{cat_upper}_{old_alias_clean}_"
    new_prefix = f"{b_type.upper()}_{cat_upper}_{new_alias}_"

    # We must do exact uppercase matching on keys to prevent substring collisions
    keys_to_rename = [k for k in config_map.keys() if k.upper().startswith(old_prefix.upper())]
    if not keys_to_rename:
        ASCIIColors.yellow(f"\n  ⚠️ No keys found for instance '{old_alias}'.")
        return None

    for k in keys_to_rename:
        suffix = k[len(old_prefix):]
        config_map[new_prefix + suffix] = config_map.pop(k)

    # Ensure referential integrity across profiles for the given modality
    profile_prefix = f"{b_type.upper()}_PROFILES_"
    for k in list(config_map.keys()):
        if k.upper().startswith(profile_prefix) and k.upper().endswith("_BINDING_ALIAS"):
            current_ref = _sanitize_alias(config_map[k])
            if current_ref == old_alias_clean:
                config_map[k] = new_alias
                ASCIIColors.info(f"  ℹ️ Updated profile reference '{k}' to point to '{new_alias}'")

    if cat_upper != "BINDINGS":
        _enforce_single_default_profile(b_type, config_map)

    label = "binding" if cat_upper == "BINDINGS" else "profile"
    ASCIIColors.green(f"\n  🏷️ Renamed {label} '{old_alias}' → '{new_alias}'.")
    return new_alias

def _bindings_menu(b_type: str, config_map: Dict[str, str]):
    while True:
        menu = Menu(f"{b_type.upper()} Bindings", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro("Add a new binding, edit, or delete an existing one.")
        menu.add_choice("➕ Add new binding", value=lambda: _add_binding_flow(b_type, config_map))

        existing_aliases = _get_configured_aliases(b_type, config_map, "BINDINGS")
        for alias in existing_aliases:
            menu.add_choice(f"✏️ Edit binding: {alias}", value=lambda a=alias: _edit_keys_menu(b_type, "BINDINGS", a, config_map))

        menu.add_choice("↩ Back", value=_BACK_VALUE)

        selection = menu.run()
        if _is_back_choice(selection):
            break
        if callable(selection):
            selection()

def _commands_menu(b_type: str, binding_alias: str, config_map: Dict[str, str]) -> None:
    """Interactive menu to run a binding's declared commands.

    Commands are declared in the binding's description.yaml under ``commands:``
    and map 1:1 to methods on the binding object (e.g. ``pull_model``,
    ``update``, ``unload_model``, ``bind_multimodal_model``). This menu lists
    every declared command, prompts for its parameters, and invokes it
    immediately — there is no "enable" step: a declared command is always
    runnable.
    """
    binding_prefix = f"{b_type.upper()}_BINDINGS_{_sanitize_alias(binding_alias).upper()}_"
    binding_name: Optional[str] = None
    for k, v in config_map.items():
        if k.upper() == f"{binding_prefix}BINDING_NAME":
            binding_name = v
            break
    if not binding_name:
        ASCIIColors.red(f"\n  ❌ Binding '{binding_alias}' has no BINDING_NAME.")
        return

    declared = _get_binding_commands(binding_name, b_type, scope="binding")
    if not declared:
        ASCIIColors.warning(
            f"\n  ⚠️ Binding '{binding_name}' declares no commands in description.yaml."
        )
        return

    while True:
        ASCIIColors.rich_print("\n[bold cyan]── Commands ──[/bold cyan]")
        ASCIIColors.rich_print(
            f"[dim]Binding: {binding_name} (alias '{binding_alias}')\n"
            f"Declared commands: {len(declared)}[/dim]"
        )
        labels = [f"▶️ {c['name']} — {c['title']}" for c in declared]
        picked = _safe_select(f"Run a command on '{binding_alias}':", labels)
        if not picked:
            return
        target = declared[labels.index(picked)]
        _execute_binding_command(
            b_type, binding_alias, binding_name, target, config_map
        )

def _build_profile_dict(
    b_type: str,
    profile_alias: str,
    config_map: Dict[str, str],
) -> Dict[str, Any]:
    """Builds the profile dict forwarded to profile commands.

    Aggregates every ``<MOD>_PROFILES_<ALIAS>_*`` key (BINDING_ALIAS, MODEL_NAME,
    per-profile knobs, …) into a lower-cased-key dict plus an ``alias`` entry.
    This is the *whole profile* a dynamic hook receives so it knows which model
    it is acting for.
    """
    raw = _get_profile_keys(b_type, profile_alias, config_map)
    profile: Dict[str, Any] = {"alias": profile_alias}
    for k, v in raw.items():
        profile[str(k).lower()] = v
    return profile


def _profile_commands_menu(
    b_type: str,
    profile_alias: str,
    config_map: Dict[str, str],
) -> None:
    """Interactive menu to run a binding's ``profile_commands`` for a profile.

    Profile commands operate on a specific model profile (e.g. upload/clone a
    voice, select a static voice from the model's catalogue, tune a
    profile-specific parameter). The full profile is forwarded to each command
    and to any dynamic parameter hooks it declares.
    """
    p_prefix = f"{b_type.upper()}_PROFILES_{_sanitize_alias(profile_alias).upper()}_"
    binding_alias: Optional[str] = None
    model_name: Optional[str] = None
    for k, v in config_map.items():
        ku = k.upper()
        if ku == f"{p_prefix}BINDING_ALIAS":
            binding_alias = v
        elif ku == f"{p_prefix}MODEL_NAME":
            model_name = v
    if not binding_alias:
        ASCIIColors.red(f"\n  ❌ Profile '{profile_alias}' has no BINDING_ALIAS.")
        return

    b_prefix = f"{b_type.upper()}_BINDINGS_{_sanitize_alias(binding_alias).upper()}_"
    binding_name = None
    for k, v in config_map.items():
        if k.upper() == f"{b_prefix}BINDING_NAME":
            binding_name = v
            break
    if not binding_name:
        ASCIIColors.red(f"\n  ❌ Binding '{binding_alias}' has no BINDING_NAME.")
        return

    declared = _get_binding_commands(binding_name, b_type, scope="profile")
    if not declared:
        ASCIIColors.warning(
            f"\n  ⚠️ Binding '{binding_name}' declares no profile_commands."
        )
        return

    profile = _build_profile_dict(b_type, profile_alias, config_map)

    while True:
        ASCIIColors.rich_print("\n[bold cyan]── Profile Commands ──[/bold cyan]")
        ASCIIColors.rich_print(
            f"[dim]Profile: {profile_alias} (model '{model_name or '?'}') via "
            f"'{binding_name}' — {len(declared)} profile command(s)[/dim]"
        )
        labels = [f"▶️ {c['name']} — {c['title']}" for c in declared]
        picked = _safe_select(f"Run a profile command on '{profile_alias}':", labels)
        if not picked:
            return
        target = declared[labels.index(picked)]
        _execute_binding_command(
            b_type, binding_alias, binding_name, target, config_map,
            profile=profile,
        )
def _binding_config_from_alias(
    b_type: str,
    binding_alias: str,
    binding_name: str,
    config_map: Dict[str, str],
) -> Dict[str, Any]:
    """Builds a binding-constructor config dict strictly scoped to one alias.

    Only keys declared under ``<MOD>_BINDINGS_<ALIAS>_`` are considered, so
    profile keys, command keys, or other bindings' parameters can never leak
    into the binding config (the historical bug: a catch-all ``<MOD>_`` prefix
    strip polluted the config and built the client against the wrong settings).
    Values are coerced using the parameter types declared in the binding's
    ``description.yaml`` (``global_input_parameters`` + ``model_input_parameters``).
    """
    desc = _get_binding_description(binding_name, b_type) or {}
    params_meta = {
        p.get("name", "").lower(): p
        for p in (
            desc.get("global_input_parameters", [])
            + desc.get("model_input_parameters", [])
        )
    }

    # ``_get_binding_keys`` returns UPPER-cased param names with the alias prefix
    # stripped, matched case-insensitively against ``<MOD>_BINDINGS_<ALIAS>_``.
    alias_keys = _get_binding_keys(b_type, binding_alias, config_map)

    b_config: Dict[str, Any] = {}
    for key_upper, v in alias_keys.items():
        if not v:
            continue
        key_lower = key_upper.lower()
        if key_lower == "binding_name":
            continue

        p_type = str(params_meta.get(key_lower, {}).get("type", "str")).lower()

        if p_type == "bool":
            b_config[key_lower] = _convert_to_bool(v)
        elif p_type == "int":
            try:
                b_config[key_lower] = int(v)
            except (TypeError, ValueError):
                pass
        elif p_type == "float":
            try:
                b_config[key_lower] = float(v)
            except (TypeError, ValueError):
                pass
        elif isinstance(v, str) and v.strip().lower() in ("null", "none"):
            b_config[key_lower] = None
        else:
            b_config[key_lower] = v

    return b_config


#: Modalities whose ``LollmsClient`` constructor kwarg prefix differs from the
#: modality key used in the config map / wizard menus. Only ``secrets`` is
#: singular (``secret_binding_name``, ``secret_binding_config``, ...).
_MODALITY_KWARG_PREFIX: Dict[str, str] = {
    "secrets": "secret",
}

#: Modalities whose binding family folder name differs from ``{modality}_bindings``.
_MODALITY_BINDINGS_FOLDER: Dict[str, str] = {
    "secrets": "secret_bindings",
}


def _modality_kwarg_prefix(b_type: str) -> str:
    """Returns the ``LollmsClient`` constructor kwarg prefix for a modality."""
    return _MODALITY_KWARG_PREFIX.get(b_type, b_type)


def _modality_bindings_folder(b_type: str) -> str:
    """Returns the on-disk folder name holding a modality's bindings."""
    return _MODALITY_BINDINGS_FOLDER.get(b_type, f"{b_type}_bindings")


def _build_client_from_binding_alias(
    b_type: str,
    binding_alias: str,
    binding_name: str,
    config_map: Dict[str, str],
):
    """Constructs a LollmsClient bound to a specific binding alias's saved config.

    Uses :func:`_binding_config_from_alias` so the client is built strictly from
    the selected binding instance's own parameters (never profile/command/foreign
    keys). Returns the raw binding object (e.g. ``client.llm``) so the caller can
    invoke declared commands (``pull_model``, ``update``, ``bind_multimodal_model``
    …) which live as methods on the binding itself.

    Raises RuntimeError if the binding cannot be instantiated.
    """
    from lollms_client import LollmsClient

    b_config = _binding_config_from_alias(b_type, binding_alias, binding_name, config_map)

    kwarg_prefix = _modality_kwarg_prefix(b_type)
    try:
        client = LollmsClient(
            **{
                f"{kwarg_prefix}_binding_name": binding_name,
                f"{kwarg_prefix}_binding_config": b_config,
            }
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not instantiate {b_type.upper()} binding '{binding_name}': {exc}"
        ) from exc

    binding = getattr(client, b_type, None)
    if binding is None:
        # LollmsClient can swallow binding import failures and leave the
        # modality attribute as None — surface the *real* underlying cause by
        # re-importing the binding module so the wizard's error message points
        # to the actual syntax/dependency problem instead of a bare "not
        # exposed" sentinel.
        mod_path = f"lollms_client.{_modality_bindings_folder(b_type)}.{binding_name}"
        try:
            import importlib as _importlib
            _importlib.import_module(mod_path)
        except Exception as import_exc:
            raise RuntimeError(
                f"Binding module '{mod_path}' failed to import: {import_exc}"
            ) from import_exc
        raise RuntimeError(
            f"LollmsClient did not expose a '{b_type}' binding for '{binding_name}'."
        )
    return binding


def _render_command_summary(
    cmd_name: str,
    binding_alias: str,
    binding_name: str,
    raw_params: Dict[str, Any],
) -> None:
    """Renders the parameter table shown before a command is executed."""
    ASCIIColors.rich_print("\n[bold magenta]── Command Summary ──[/bold magenta]")
    ASCIIColors.rich_print(
        f"[dim]Command: {cmd_name}  |  Binding: {binding_alias} ({binding_name})[/dim]"
    )
    if not raw_params:
        ASCIIColors.rich_print("[dim](this command takes no parameters)[/dim]")
        return
    rows = [
        [name, "" if val is None else str(val)]
        for name, val in raw_params.items()
    ]
    try:
        # ``ASCIIColors.table`` prints the table as a side effect AND returns
        # it; we print the returned string ourselves so the summary survives a
        # pure ``table()`` implementation (no double render either way).
        _rendered_summary = ASCIIColors.table(
            "Parameter", "Value",
            rows=rows,
            title=f"Configured parameters for '{cmd_name}'",
            box="rounded",
        )
        if _rendered_summary:
            ASCIIColors.rich_print(_rendered_summary)
    except Exception:
        for name, val in raw_params.items():
            ASCIIColors.info(f"   • {name} = {val}")


def _choose_command_template(command: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Lets the user pick a command template or opt to enter params manually.

    Returns:
        A template dict (with ``name`` / ``description`` / ``parameters``) when
        the user picks one; ``{}`` when the user chooses "custom parameters";
        ``None`` when the user cancels/backs out.
    """
    templates = command.get("templates") or []
    if not templates:
        return {}
    labels: List[str] = []
    for t in templates:
        label = f"⚡ {t['name']}"
        if t.get("description"):
            label += f" — {t['description']}"
        labels.append(label)
    labels.append("✍️ Use custom parameters")
    picked = _safe_select(
        f"Pick a template for '{command.get('title') or command['name']}'?",
        labels,
    )
    if not picked:
        return None
    if picked == "✍️ Use custom parameters":
        return {}
    for t, label in zip(templates, labels):
        if label == picked:
            return t
    return {}


def _param_condition_met(cond: Any, values: Dict[str, Any]) -> bool:
    """Evaluates a parameter's ``show_if`` condition against collected values.

    ``cond`` is a mapping ``{param_name: expected}`` where ``expected`` is a
    scalar or a list (match ANY). ALL keys must match (AND). Comparison is
    string-normalised so ``True`` and ``"true"`` compare equal.
    Returns True when ``cond`` is empty/not a mapping (no condition = shown).
    """
    if not isinstance(cond, dict) or not cond:
        return True
    for key, expected in cond.items():
        actual = values.get(key)
        actual_norm = str(actual).strip().lower() if isinstance(actual, bool) else str(actual).strip()
        if isinstance(expected, (list, tuple, set)):
            options = [
                str(e).strip().lower() if isinstance(e, bool) else str(e).strip()
                for e in expected
            ]
            if actual_norm not in options:
                return False
        else:
            exp_norm = str(expected).strip().lower() if isinstance(expected, bool) else str(expected).strip()
            if actual_norm != exp_norm:
                return False
    return True


def _collect_command_params(
    command: Dict[str, Any],
    preset: Optional[Dict[str, Any]] = None,
    template_mode: bool = False,
    b_type: Optional[str] = None,
    binding_alias: Optional[str] = None,
    binding_name: Optional[str] = None,
    config_map: Optional[Dict[str, str]] = None,
    profile: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Collects a command's parameter values.

    Two modes are supported:

    * **Custom mode** (``template_mode=False``): every declared parameter is
      prompted interactively (except any name present in ``preset``).
    * **Template mode** (``template_mode=True``): a template was chosen and is
      treated as the complete parameter set. Values present in ``preset`` are
      used verbatim, non-mandatory parameters missing from the template are
      silently defaulted, and only missing **mandatory** parameters are
      prompted.

    Args:
        command: The declared command descriptor.
        preset: Template-supplied values keyed by parameter name.
        template_mode: When True, apply the fast-path defaulting described
            above. Ignored when ``preset`` is empty.
        profile: For a *profile* command, the full profile dict. Forwarded to
            dynamic hooks (``options_from`` / ``default_from``) so they can
            compute values for this specific model.

    Returns:
        The assembled kwargs dict, or ``None`` when the user backed out of a
        prompt. Empty optional strings are omitted so binding defaults apply.
    """
    raw_params: Dict[str, Any] = {}
    preset = preset or {}
    effective_template_mode = template_mode and bool(preset)

    # Lazily instantiate the binding once so every dynamic hook can reuse it.
    _binding_obj = None
    _binding_tried = False

    def _get_binding():
        nonlocal _binding_obj, _binding_tried
        if _binding_tried:
            return _binding_obj
        _binding_tried = True
        if b_type and binding_alias and binding_name and config_map is not None:
            try:
                _binding_obj = _build_client_from_binding_alias(
                    b_type, binding_alias, binding_name, config_map
                )
            except Exception:
                _binding_obj = None
        return _binding_obj

    from lollms_client.lollms_command_schema import resolve_options, resolve_default

    for p in command.get("parameters", []) or []:
        if not isinstance(p, dict):
            continue
        pname = str(p.get("name") or "").strip()
        if not pname:
            continue
        # Template pre-fill: skip the prompt and preserve the value.
        if pname in preset:
            raw_params[pname] = preset[pname]
            continue
        # Conditional visibility: `show_if: {other_param: value|[...]}` hides
        # this parameter unless the referenced value(s) match what was already
        # collected. Evaluated against collected values.
        if p.get("show_if") and not _param_condition_met(p.get("show_if"), raw_params):
            continue
        mandatory = bool(p.get("mandatory", False))

        # Interactive commands: an OPTIONAL declared parameter that has no
        # default is intentionally deferred to the command itself, which will
        # ask for it mid-run with a richer prompt.
        if command.get("interactive") and not mandatory and p.get("default") is None and not p.get("default_from"):
            continue

        # Resolve dynamic default/options (profile-aware) BEFORE the fast path so
        # template mode can also benefit from a computed default.
        binding_for_hooks = _get_binding()
        default = resolve_default(binding_for_hooks, p, profile=profile)
        options = resolve_options(binding_for_hooks, p, profile=profile)
        if options and not isinstance(options, (list, tuple)):
            options = [options]
        options = list(options) if options else options

        # Fast path: a template was chosen, the parameter isn't in it, and it's
        # optional ? do not prompt. Fall back to the declared default.
        if effective_template_mode and not mandatory:
            if default is not None:
                raw_params[pname] = default
            continue

        ptype = str(p.get("type") or "str").lower()
        # Rich string-valued types collapse to a plain text/select prompt on the
        # CLI (the GUI renders dedicated widgets).
        if ptype in ("bool", "bool"):
            default_bool = (
                bool(default) if isinstance(default, bool)
                else str(default).lower() in ("true", "1", "yes", "on")
            )
            val = _prompt_param(
                pname, p.get("description", ""), "bool", mandatory, default_bool, options
            )
            if val is _BACK_SENTINEL:
                return None
            raw_params[pname] = bool(val)
        elif ptype in ("int", "float"):
            default_str = "" if default is None else str(default)
            val = _prompt_param(
                pname, p.get("description", ""), ptype, mandatory, default_str, options
            )
            if val is _BACK_SENTINEL:
                return None
            raw_params[pname] = val
        else:
            # select/voice -> show options; file/audio/dir/... -> free text path.
            prompt_type = "str"
            default_str = "" if default is None else str(default)
            val = _prompt_param(
                pname, p.get("description", ""), prompt_type, mandatory, default_str, options
            )
            if val is _BACK_SENTINEL:
                return None
            if val == "" and not mandatory:
                continue
            raw_params[pname] = val
    return raw_params


def _cli_ask_numbered(prompt: str, options: List[str]) -> Optional[str]:
    """Numbered choice prompt that works even under redirected stdout.

    Unlike :func:`_safe_select` (which drives a full-screen arrow-key Menu and
    can corrupt state when called mid-command) this always uses a plain list +
    numeric prompt, writing to the REAL console so a running command's captured
    stdout never swallows the visible prompt.
    """
    if not options:
        return _safe_input_or_back(prompt, "")
    ASCIIColors.rich_print(f"\n[bold cyan]{prompt}[/bold cyan]")
    for i, opt in enumerate(options, 1):
        ASCIIColors.rich_print(f"  [yellow]{i}[/yellow]. {opt}")
    raw = _safe_input_or_back("Enter number (b=back)", "1")
    if raw is None:
        return None
    try:
        idx = int(str(raw).strip())
        if 1 <= idx <= len(options):
            return options[idx - 1]
    except (ValueError, TypeError):
        pass
    # Treat a typed value that matches an option verbatim as a direct answer.
    if str(raw).strip() in options:
        return str(raw).strip()
    return options[0]


def _prompt_input_request(spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Render an interactive command's ``request_input`` spec on the CLI.

    Mirrors the web UI's interactive form: each ``spec['fields']`` entry becomes
    a select (numbered list), a yes/no (bool), a numeric prompt, or a free-text
    prompt. Returns a ``{field_name: value}`` dict, or ``None`` if the user backs
    out — which the command treats as a cancelled interaction.
    """
    if not isinstance(spec, dict):
        return None
    title = spec.get("title") or "Input required"
    message = spec.get("message")
    fields = spec.get("fields") or []

    ASCIIColors.rich_print(
        f"\n[bold magenta]?? {title} ??[/bold magenta]"
    )
    if message:
        ASCIIColors.rich_print(f"[dim]{message}[/dim]")

    answers: Dict[str, Any] = {}
    for field in fields:
        if not isinstance(field, dict):
            continue
        fname = str(field.get("name") or "").strip()
        if not fname:
            continue
        label = field.get("label") or fname
        ftype = str(field.get("type") or "text").lower()
        help_text = field.get("help")
        required = bool(field.get("required"))
        default = field.get("default")

        if help_text:
            ASCIIColors.rich_print(f"[dim]  {help_text}[/dim]")

        if ftype == "select":
            raw_options = field.get("options") or []
            options: List[str] = []
            for opt in raw_options:
                if isinstance(opt, dict):
                    options.append(str(opt.get("label") or opt.get("value") or ""))
                else:
                    options.append(str(opt))
            options = [o for o in options if o]
            if not options:
                ASCIIColors.yellow(f"  ? No options available for '{label}'. Skipping.")
                # Fall back to free text so the user can still type a value.
                val = _safe_input_or_back(f"Enter {label}", str(default) if default is not None else "")
                if val is None:
                    return None
                answers[fname] = val
                continue
            choice = _cli_ask_numbered(f"{label}:", options)
            if choice is None:
                return None
            answers[fname] = choice
        elif ftype == "bool":
            answers[fname] = _safe_confirm(
                f"{label}", bool(default) if isinstance(default, bool) else False
            )
        elif ftype in ("int", "number"):
            val = _prompt_param(fname, help_text or label, "int", required, default if default is not None else "")
            if val is _BACK_SENTINEL:
                return None
            answers[fname] = val
        elif ftype == "float":
            val = _prompt_param(fname, help_text or label, "float", required, default if default is not None else "")
            if val is _BACK_SENTINEL:
                return None
            answers[fname] = val
        else:  # text / textarea
            val = _prompt_param(fname, help_text or label, "str", required, default if default is not None else "")
            if val is _BACK_SENTINEL:
                return None
            answers[fname] = val
    return answers


class _ProgressCallback:
    """Renders a binding command's progress messages with tqdm when available.

    A single tqdm bar is created lazily on the first byte-progress payload
    (``{"completed": .., "total": ..}``) and refreshed on subsequent ones.
    Plain status messages (``{"message": ..}`` / ``"text"``) are written above
    the bar so they never corrupt it. When ``total`` is unknown an
    indeterminate bar is shown instead. When tqdm cannot be imported the
    callback silently falls back to plain console printing.
    """

    def __init__(self) -> None:
        self._tqdm = None
        self._bar = None
        self._indeterminate = False
        self._last_stage = ""
        try:
            from tqdm import tqdm as _tqdm  # type: ignore

            self._tqdm = _tqdm
        except Exception:
            self._tqdm = None

    def _write(self, message: str) -> None:
        """Emits a status line above the active bar (or directly)."""
        if not message:
            return
        if self._bar is not None and self._tqdm is not None:
            self._tqdm.write(f"  {message}")
        else:
            ASCIIColors.rich_print(f"[dim]  ? {message}[/dim]")

    def _ensure_bar(self, desc: str, total: Optional[int]) -> None:
        if self._tqdm is None:
            return
        if self._bar is not None:
            if desc and self._bar.desc != desc:
                self._bar.set_description(desc)
            return
        if total and total > 0:
            self._bar = self._tqdm(
                total=total,
                desc=desc or "downloading",
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                leave=True,
            )
        else:
            self._indeterminate = True
            self._bar = self._tqdm(
                total=None,
                desc=desc or "working",
                bar_format="{desc} {elapsed}",
                leave=True,
            )

    def __call__(self, data: Any) -> None:
        try:
            if isinstance(data, dict):
                self._handle_dict(data)
            elif isinstance(data, str):
                self._write(data)
        except Exception:
            # Progress rendering must never break the command itself.
            pass

    def _handle_dict(self, data: Dict[str, Any]) -> None:
        msg = str(data.get("message") or "")
        stage = str(data.get("stage") or "")
        total = data.get("total")
        completed = data.get("completed")

        if isinstance(total, (int, float)) and isinstance(completed, (int, float)) and total > 0:
            self._ensure_bar(msg or stage or "downloading", int(total))
            if self._bar is not None:
                self._bar.n = int(completed)
                if msg:
                    self._bar.set_description(msg, refresh=False)
                self._bar.refresh()
            else:
                # No tqdm: fall back to percentage lines.
                pct = int(completed / total * 100)
                ASCIIColors.rich_print(f"[dim]    {msg} {pct}%[/dim]")
            return

        if msg:
            if msg != self._last_stage:
                self._write(msg)
                self._last_stage = msg
            if self._tqdm is not None:
                self._ensure_bar(stage or "working", None)

    def close(self) -> None:
        if self._bar is not None:
            try:
                self._bar.close()
            except Exception:
                pass
            self._bar = None


def _build_progress_callback() -> _ProgressCallback:
    """Factory kept small so the capture function stays readable."""
    return _ProgressCallback()


def _run_command_capture_output(
    b_type: str,
    binding_alias: str,
    binding_name: str,
    cmd_name: str,
    raw_params: Dict[str, Any],
    config_map: Dict[str, str],
    profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Instantiates the binding, runs the command, captures stdout/stderr.

    When ``profile`` is provided (profile-scoped commands), it is injected into
    the method as a ``profile`` kwarg when the method declares such a parameter
    (or accepts ``**kwargs``).

    Returns a dict with:
      ``ok``            - True when the method returned truthy ``status``/``success``
                          (or a non-dict payload without an error flag).
      ``result``        - the raw return value (or None when thread was killed).
      ``stdout``        - captured standard output stream.
      ``stderr``        - captured standard error stream.
      ``error``         - human-readable error message (empty when ok).
      ``duration_sec``  - wall-clock time spent running.
    """
    import contextlib
    import io
    import time as _time

    outcome: Dict[str, Any] = {
        "ok": False,
        "result": None,
        "stdout": "",
        "stderr": "",
        "error": "",
        "duration_sec": 0.0,
    }
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    started = _time.monotonic()
    progress_hook = _build_progress_callback()
    try:
        ASCIIColors.info(
            f"\n  ⏳ Instantiating binding '{binding_name}' for '{cmd_name}' …"
        )
        binding = _build_client_from_binding_alias(
            b_type, binding_alias, binding_name, config_map
        )
        method = getattr(binding, cmd_name, None)
        if not callable(method):
            outcome["error"] = (
                f"Binding '{binding_name}' does not implement '{cmd_name}'."
            )
            return outcome

        ASCIIColors.info(f"  🚀 Running '{cmd_name}' now — waiting for completion…")
        ASCIIColors.rich_print(
            "[dim]  (download / install progress will appear below; please wait)[/dim]"
        )
        ASCIIColors.rich_print(
            "[yellow]  ??? command output ?????????????????????????????????[/yellow]"
        )

        # Introspect the method and inject interactive hooks it declares:
        #   * ``request_input`` -> prompt the user mid-command (CLI form);
        #   * ``callback``      -> print progress updates live to the console.
        import inspect as _inspect
        import sys as _sys

        call_kwargs = dict(raw_params)
        try:
            sig = _inspect.signature(method)
            sig_params = sig.parameters
        except (TypeError, ValueError):
            sig_params = {}

        if "request_input" in sig_params or any(
            p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        ):
            def _request_input(spec, timeout: float = 600.0):  # noqa: ARG001 (timeout unused on CLI)
                # Prompts must reach the REAL console, not the captured buffer.
                real_out = _sys.__stdout__
                real_err = _sys.__stderr__
                prev_out, prev_err = _sys.stdout, _sys.stderr
                _sys.stdout, _sys.stderr = real_out, real_err
                try:
                    return _prompt_input_request(spec)
                finally:
                    _sys.stdout, _sys.stderr = prev_out, prev_err
            call_kwargs["request_input"] = _request_input

        # Profile-scoped command: inject the full profile when the method
        # declares a ``profile`` parameter (or accepts **kwargs).
        if profile is not None and (
            "profile" in sig_params
            or any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        ):
            call_kwargs["profile"] = profile

        # ``progress_hook`` (created above) is shared by both ``callback`` and
        # ``progress_callback`` because bindings name this hook differently.
        if "callback" in sig_params:
            call_kwargs["callback"] = progress_hook
        if "progress_callback" in sig_params:
            call_kwargs["progress_callback"] = progress_hook

        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            result = method(**call_kwargs)
        outcome["result"] = result

        # Interpret dict-typed returns (status/message/success/error).
        if isinstance(result, dict):
            status = result.get("status", result.get("success"))
            message = (
                result.get("message")
                or result.get("error")
                or result.get("result")
                or ""
            )
            # Normalize: missing status but present message -> treat message as error only when
            # the dict carries a truthy 'error' key.
            if status is None and result.get("error"):
                outcome["error"] = str(result["error"])
            elif status is False:
                outcome["error"] = str(message or "Command reported failure.")
            else:
                outcome["ok"] = True
        elif isinstance(result, bool):
            outcome["ok"] = result
            if not result:
                outcome["error"] = f"'{cmd_name}' returned False."
        else:
            # Non-dict, non-bool: assume success unless it looks like an error string.
            outcome["ok"] = True
    except Exception as exc:
        outcome["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        progress_hook.close()
        outcome["duration_sec"] = _time.monotonic() - started
        outcome["stdout"] = stdout_buf.getvalue().strip()
        outcome["stderr"] = stderr_buf.getvalue().strip()
    return outcome


def _render_command_outcome(
    cmd_name: str,
    outcome: Dict[str, Any],
) -> None:
    """Displays the captured stdout/stderr, rich outputs and status.

    In addition to the plain ``stdout``/``stderr`` streams, a command may
    return a rich ``outputs`` envelope (audio clips, files, option lists,
    tables, …). Those are rendered here in a legible, type-aware way so the
    CLI surfaces the same information a GUI would.
    """
    ASCIIColors.rich_print(
        "[yellow]  ─── end of output ────────────────────────────────────[/yellow]"
    )
    if outcome["stdout"]:
        ASCIIColors.rich_print("[bold cyan]── Captured stdout ──[/bold cyan]")
        ASCIIColors.rich_print(outcome["stdout"])
    if outcome["stderr"]:
        ASCIIColors.rich_print("[bold yellow]── Captured stderr ──[/bold yellow]")
        ASCIIColors.rich_print(outcome["stderr"])

    # Rich structured outputs (type-aware rendering).
    _render_rich_outputs(outcome.get("result"))

    duration = outcome.get("duration_sec") or 0.0
    if outcome["ok"]:
        ASCIIColors.green(
            f"\n  ✅ '{cmd_name}' completed successfully in {duration:.1f}s."
        )
    else:
        ASCIIColors.red(
            f"\n  ❌ '{cmd_name}' failed after {duration:.1f}s."
        )
        if outcome["error"]:
            ASCIIColors.error(f"  {outcome['error']}")


def _apply_command_actions(
    result: Any,
    b_type: str,
    default_alias: Optional[str],
    config_map: Dict[str, str],
) -> None:
    """Persists any ``action`` items a binding command returned into ``config_map``.

    Binding/profile commands (e.g. audio_cpp ``set_voice``) return a rich
    ``outputs`` envelope containing ``{"type": "action", "action":
    "set_profile_param", "args": {"profile": alias, "parameter": "voice_id",
    "value": voice}}``. The CLI previously *rendered* that action as JSON but
    never wrote it to the config map, so a voice selected via a profile command
    silently failed to persist and lollms-code fell back to the default voice.
    This applies the supported actions so the selection actually saves.

    Supported now: ``set_profile_param`` (single key) and ``set_profile_params``
    (mapping of keys). Values are written as ``<MOD>_PROFILES_<ALIAS>_<KEY>``
    (upper-cased), matching the flat env-map shape the extractor reads.
    """
    if not isinstance(result, dict):
        return
    try:
        from lollms_client.lollms_command_schema import extract_rich_outputs
    except Exception:
        return

    def _write(alias: Optional[str], parameter: Optional[str], value: Any) -> None:
        if not parameter:
            return
        target_alias = (alias or default_alias or "").strip()
        if not target_alias:
            return
        key = (
            f"{b_type.upper()}_PROFILES_"
            f"{_sanitize_alias(target_alias).upper()}_"
            f"{str(parameter).strip().upper()}"
        )
        config_map[key] = _format_env_value(value)
        ASCIIColors.green(
            f"  ✓ Saved profile '{target_alias}' setting {str(parameter).strip()} = "
            f"{str(value)[:60]}"
        )

    try:
        outputs = extract_rich_outputs(result)
    except Exception:
        outputs = []
    for item in outputs or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "action":
            continue
        action_name = str(item.get("action") or "").strip()
        args = item.get("args") if isinstance(item.get("args"), dict) else {}
        if action_name == "set_profile_param":
            _write(args.get("profile"), args.get("parameter"), args.get("value"))
        elif action_name == "set_profile_params":
            alias = args.get("profile")
            params = args.get("parameters")
            if isinstance(params, dict):
                for p_name, p_val in params.items():
                    _write(alias, p_name, p_val)


def _render_rich_outputs(result: Any) -> None:
    """Renders a command's rich ``outputs`` envelope legibly on the CLI.

    Understands the cross-binding output-type vocabulary from
    :mod:`lollms_client.lollms_command_schema` (audio, image, file, path, url,
    options, table, markdown, json, …). Unknown/none shapes are skipped.
    """
    try:
        from lollms_client.lollms_command_schema import extract_rich_outputs
        outputs = extract_rich_outputs(result)
    except Exception:
        return
    if not outputs:
        return
    ASCIIColors.rich_print("[bold magenta]── Outputs ──[/bold magenta]")
    for item in outputs:
        otype = item.get("type")
        label = item.get("label") or item.get("name") or ""
        if otype == "text":
            ASCIIColors.rich_print(str(item.get("text") or ""))
        elif otype == "markdown":
            ASCIIColors.rich_print(str(item.get("markdown") or ""))
        elif otype in ("file", "path"):
            path = item.get("path") or item.get("src") or ""
            ASCIIColors.info(f"  📄 {label or 'file'}: {path}")
        elif otype == "audio":
            src = item.get("src") or item.get("path") or item.get("data") or ""
            dur = item.get("duration_s")
            extra = f" ({dur}s)" if dur else ""
            ASCIIColors.info(f"  🔊 {label or 'audio'}{extra}: {src}")
        elif otype == "image":
            src = item.get("src") or item.get("path") or ""
            ASCIIColors.info(f"  🖼️ {label or 'image'}: {src}")
        elif otype == "video":
            src = item.get("src") or item.get("path") or ""
            ASCIIColors.info(f"  🎬 {label or 'video'}: {src}")
        elif otype in ("url", "link"):
            u = item.get("url") or item.get("href") or ""
            ASCIIColors.info(f"  🔗 {label or 'link'}: {u}")
        elif otype == "options":
            opts = item.get("options") or []
            selected = item.get("selected")
            name = item.get("name") or "options"
            if not isinstance(opts, list):
                opts = []
            ASCIIColors.info(
                f"  🔽 {label or name} ({len(opts)} option(s)"
                + (f", selected={selected}" if selected is not None else "") + "):"
            )
            for o in opts[:40]:
                if isinstance(o, dict):
                    v = o.get("value", "")
                    l = o.get("label")
                    ASCIIColors.info(f"     • {v}" + (f" — {l}" if l else ""))
                else:
                    ASCIIColors.info(f"     • {o}")
        elif otype == "table":
            rows = item.get("rows") or []
            cols = item.get("columns")
            if rows and isinstance(rows, list):
                ASCIIColors.info(f"  📊 {label or 'table'} ({len(rows)} row(s)):")
                for r in rows[:40]:
                    if isinstance(r, dict):
                        ASCIIColors.info("     " + ", ".join(f"{k}={v}" for k, v in r.items()))
                    else:
                        ASCIIColors.info(f"     {r}")
        elif otype == "progress":
            pct = item.get("percent")
            msg = item.get("message") or item.get("stage") or ""
            ASCIIColors.info(f"  ⏳ {msg}" + (f" ({pct}%)" if pct is not None else ""))
        elif otype in ("json", "action"):
            try:
                import json as _json
                ASCIIColors.info(f"  {json.dumps(item, ensure_ascii=False, default=str)}")
            except Exception:
                ASCIIColors.info(f"  {item}")
        else:
            ASCIIColors.info(f"  {item}")


def _format_co_command_payload(payload: Any) -> str:
    """Renders a co_command's generated payload as display text.

    Accepts a plain string (returned as-is) or any iterable (list/tuple/set)
    which is rendered as a bulleted list — the natural shape for things like
    the list of supported TTS voices.
    """
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload.strip()
    if isinstance(payload, (list, tuple, set)):
        lines = []
        for item in payload:
            text = str(item).strip()
            if text:
                lines.append(f"  • {text}")
        return "\n".join(lines)
    return str(payload).strip()


def _run_co_command(
    co_cmd: Any,
    b_type: str,
    binding_alias: str,
    binding_name: str,
    config_map: Dict[str, str],
    profile: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Resolves one co_command entry and returns the text it generates.

    A command may NAME a binding method to call to build its display message
    (e.g. ``co_command: list_voices``). Supported entry shapes:
      * ``str``  -> the NAME of a binding method to call; its return value is
        formatted as the message. If the instantiated binding exposes no such
        method the string is shown verbatim instead (static text fallback).
      * ``dict`` -> ``{"title": str, "method": str, "text"?: str, "args"?: dict}``.
        When ``method`` is set, the declared binding is instantiated and that
        method called (no args unless ``args`` is given); its return value is
        formatted as display text. ``text`` is an optional static preamble.
        ``title`` (default: the method name) labels the shown block.
      * ``callable`` (in-code command specs) -> called with no args, its
        return value is formatted as text.
    Returns ``None`` when nothing could be produced.
    """
    if co_cmd is None:
        return None
    if isinstance(co_cmd, str):
        method_name = co_cmd.strip()
        if not method_name:
            return None
        try:
            binding = _build_client_from_binding_alias(
                b_type, binding_alias, binding_name, config_map
            )
            fn = getattr(binding, method_name, None)
            if callable(fn):
                from lollms_client.lollms_command_schema import invoke_profile_aware
                formatted = _format_co_command_payload(invoke_profile_aware(fn, profile=profile))
                if formatted:
                    return formatted
        except Exception as exc:  # noqa: BLE001 - display helpers must not crash
            ASCIIColors.warning(f"  ⚠ co_command '{method_name}' failed: {exc}")
        # Not a binding method (or it produced nothing): treat as static text.
        return method_name
    if callable(co_cmd):
        try:
            return _format_co_command_payload(co_cmd()) or None
        except Exception as exc:  # noqa: BLE001 - display helpers must not crash
            ASCIIColors.warning(f"  ⚠ co_command callable failed: {exc}")
            return None
    if isinstance(co_cmd, dict):
        title = co_cmd.get("title") or co_cmd.get("method") or "Command helper"
        parts: List[str] = []
        if co_cmd.get("text"):
            parts.append(str(co_cmd["text"]).strip())
        method_name = co_cmd.get("method")
        if method_name:
            try:
                binding = _build_client_from_binding_alias(
                    b_type, binding_alias, binding_name, config_map
                )
                fn = getattr(binding, method_name, None)
                if callable(fn):
                    from lollms_client.lollms_command_schema import invoke_profile_aware
                    args = co_cmd.get("args") or {}
                    payload = invoke_profile_aware(fn, profile=profile, extra_kwargs=args if isinstance(args, dict) else None)
                    formatted = _format_co_command_payload(payload)
                    if formatted:
                        parts.append(formatted)
                else:
                    parts.append(f"(binding has no method '{method_name}')")
            except Exception as exc:  # noqa: BLE001
                ASCIIColors.warning(
                    f"  ⚠ co_command method '{method_name}' failed: {exc}"
                )
        if not parts:
            return None
        body = "\n".join(p for p in parts if p)
        return f"[bold]{title}[/bold]\n{body}" if body else None
    return None


def _render_co_commands(
    command: Dict[str, Any],
    b_type: str,
    binding_alias: str,
    binding_name: str,
    config_map: Dict[str, str],
    profile: Optional[Dict[str, Any]] = None,
) -> None:
    """Displays every co_command attached to ``command`` before execution.

    A command may declare ``co_commands`` (a list) and/or ``co_command``
    (a single entry). Each generates text — statically or dynamically by
    calling a binding method (e.g. ``list_voices``) — so the user has live
    context (supported options, current state, …) when picking parameters.
    When ``profile`` is given the dynamic hook receives it, so a profile
    command can render model-specific context.
    """
    entries: List[Any] = []
    plural = command.get("co_commands")
    if isinstance(plural, list):
        entries.extend(plural)
    elif plural:
        entries.append(plural)
    single = command.get("co_command")
    if single:
        entries.append(single)
    for entry in entries:
        text = _run_co_command(
            entry, b_type, binding_alias, binding_name, config_map,
            profile=profile,
        )
        if text:
            try:
                ASCIIColors.panel(
                    text,
                    title="[bold blue]📎 Context[/bold blue]",
                    border_style="blue",
                )
            except Exception:
                ASCIIColors.rich_print(text)


def _execute_binding_command(
    b_type: str,
    binding_alias: str,
    binding_name: str,
    command: Dict[str, Any],
    config_map: Dict[str, str],
    profile: Optional[Dict[str, Any]] = None,
) -> None:
    """Interactive command lifecycle for a declared binding/profile command.

    When ``profile`` is provided, the command is treated as profile-scoped: the
    profile is forwarded to parameter hooks (``options_from``/``default_from``)
    and injected into the command method when it accepts a ``profile`` kwarg.

    Loop:
      1. Prompt for parameters (fresh each iteration so "modify" can refine).
      2. Show the parameter summary and ask Execute / Cancel.
      3. Run the command (capturing stdout/stderr), display the full result.
      4. Offer a post-run menu:
           ✅ Validate result         → return to the commands menu.
           🔁 Modify parameters & re-run → loop back to step 1.
           ↩ Back                     → exit without further action.
    """
    cmd_name = command["name"]
    has_templates = bool(command.get("templates"))

    while True:
        ASCIIColors.rich_print(
            f"\n[bold cyan]── Execute: {command.get('title') or cmd_name} ──[/bold cyan]"
        )
        if command.get("description"):
            ASCIIColors.rich_print(f"[dim]{command['description']}[/dim]")
        if profile:
            _profile_label = profile.get("alias") or profile.get("model_name") or "profile"
            ASCIIColors.rich_print(f"[dim]Profile: {_profile_label}[/dim]")

        # Optional co_commands: dynamically generated context (supported
        # voices, available models, …) shown BEFORE parameters are collected
        # so the user can make an informed choice.
        try:
            _render_co_commands(
                command, b_type, binding_alias, binding_name, config_map,
                profile=profile,
            )
        except Exception as _co_err:  # noqa: BLE001 - never block execution
            ASCIIColors.warning(f"  ⚠ co_command rendering failed: {_co_err}")

        # Template picker runs on every iteration so "Modify parameters & re-run"
        # also lets the user switch templates or drop into fully-custom mode.
        template_name: Optional[str] = None
        preset: Dict[str, Any] = {}
        template_mode = False
        if has_templates:
            chosen = _choose_command_template(command)
            if chosen is None:
                ASCIIColors.yellow("\n  ⚠️ Command execution cancelled.")
                return
            preset = dict(chosen.get("parameters") or {})
            if preset:
                template_name = chosen.get("name")
                template_mode = True
                ASCIIColors.rich_print(
                    f"[dim]📋 Using template: [bold]{template_name}[/bold] "
                    f"({len(preset)} parameter(s) pre-filled — other params "
                    f"use declared defaults).[/dim]"
                )

        raw_params = _collect_command_params(
            command,
            preset=preset,
            template_mode=template_mode,
            b_type=b_type,
            binding_alias=binding_alias,
            binding_name=binding_name,
            config_map=config_map,
            profile=profile,
        )
        if raw_params is None:
            ASCIIColors.yellow("\n  ⚠️ Command execution cancelled.")
            return

        _render_command_summary(cmd_name, binding_alias, binding_name, raw_params)
        action = _safe_select(
            f"Run '{cmd_name}' now?", ["▶️ Execute", "✖️ Cancel"]
        )
        if action != "▶️ Execute":
            ASCIIColors.info("\n  ℹ️ Command cancelled. No action was taken.")
            return

        outcome = _run_command_capture_output(
            b_type, binding_alias, binding_name, cmd_name, raw_params, config_map,
            profile=profile,
        )
        _render_command_outcome(cmd_name, outcome)
        # Persist any profile-param actions the command returned (e.g. set_voice
        # → set_profile_param) so the selection actually saves to the config map.
        try:
            _apply_command_actions(
                outcome.get("result"), b_type,
                (profile or {}).get("alias"), config_map,
            )
        except Exception as _act_err:  # noqa: BLE001 - never block the command flow
            ASCIIColors.warning(f"  ⚠ Could not persist command action: {_act_err}")

        # Post-run decision — always shown, so the user is never dropped
        # silently back into the parent menu.
        post_action = _safe_select(
            "What next?",
            [
                "✅ Validate result (return)",
                "🔁 Modify parameters & re-run",
            ],
        )
        if post_action == "🔁 Modify parameters & re-run":
            continue
        return


def _edit_keys_menu(b_type: str, category: str, alias: str, config_map: Dict[str, str]):
    # Backfill profile-level defaults so pre-existing profiles expose the
    # full editable attribute set (vision/video/image_token_cost/...).
    if category.upper() == "PROFILES" and b_type == "llm":
        prefix_upper = f"{b_type.upper()}_{category.upper()}_{alias.upper()}_"
        existing_upper = {k.upper() for k in config_map if k.upper().startswith(prefix_upper)}
        for default_key, default_val in _LLM_PROFILE_DEFAULTS.items():
            full_key = f"{prefix_upper}{default_key}"
            if full_key not in existing_upper:
                config_map[full_key] = default_val

    # 🧩 Backfill declared per-model parameters for existing profiles so the
    # edit menu surfaces them even if the profile was created before the
    # binding started declaring them. Existing user values are preserved.
    if category.upper() == "PROFILES":
        # Self-heal stale LLM-only keys that may have leaked into a non-LLM
        # profile (historic round-trip bug) so the edit menu never offers them.
        _purge_llm_keys_from_non_llm_profiles(config_map)
        profile_binding_alias = config_map.get(
            f"{b_type.upper()}_PROFILES_{alias.upper()}_BINDING_ALIAS"
        )
        if profile_binding_alias:
            bound_binding_name = config_map.get(
                f"{b_type.upper()}_BINDINGS_{_sanitize_alias(profile_binding_alias).upper()}_BINDING_NAME"
            )
            if bound_binding_name:
                for declared in _get_model_profile_schema(b_type, bound_binding_name):
                    pkey = f"{b_type.upper()}_PROFILES_{alias.upper()}_{declared['name'].upper()}"
                    if pkey in config_map:
                        continue
                    default = declared.get("default")
                    # An empty-string (or missing) default means "no value to
                    # backfill" — writing "" would create a phantom key the
                    # user never set and the serializer would skip anyway.
                    if default is None or (isinstance(default, str) and default == ""):
                        continue
                    config_map[pkey] = _format_env_value(default)

    while True:
        prefix_upper = f"{b_type.upper()}_{category.upper()}_{alias.upper()}_"

        # Snapshot the editable keys once per loop iteration (used by both the
        # BINDINGS branch and the generic edit branch below). Computing this
        # unconditionally avoids the UnboundLocalError caused by assigning it
        # only inside the non-BINDINGS branch.
        keys: Dict[str, str] = {}
        for k, v in config_map.items():
            if k.upper().startswith(prefix_upper):
                raw_k = k[len(prefix_upper):]
                keys[raw_k] = v
        self_keys_for_edit = keys

        if not keys:
            ASCIIColors.yellow(f"\n  ⚠️ No keys found for {alias}.")
            return

        if category.upper() == "BINDINGS":
            menu = Menu(
                f"Edit {b_type.upper()} {category.capitalize()}: {alias}",
                mode=Menu.MODE_RETURN,
                exit_text="↩ Back",
            )
            menu.set_intro(
                "Select a key to edit, add a custom key, rename this instance, "
                "or auto-generate model profiles from this binding."
            )
            label_str = "binding"
            menu.add_choice(f"🏷️ Rename this {label_str} instance : {alias}", value="__RENAME_ENTRY__")
            menu.add_choice(
                f"🚀 Scan binding & create missing model profiles ('{alias}')",
                value="__AUTOGEN_PROFILES__",
            )
            menu.add_choice(
                f"🔁 Re-scan & apply inferred defaults to existing profiles ('{alias}')",
                value="__REAPPLY_INFERENCE__",
            )
            menu.add_choice(
                f"▶️ Execute Commands ('{alias}')",
                value="__COMMANDS__",
            )
            for k, v in self_keys_for_edit.items():
                if k != "BINDING_NAME":  # binding name is not editable
                    menu.add_choice(
                        f"✏️ Edit {k}: {str(v)[:40]}",
                        value=lambda k=k: _edit_single_key(b_type, category, alias, k, config_map),
                    )
            menu.add_choice("➕ Add custom key", value=lambda: _add_custom_key(b_type, category, alias, config_map))
            menu.add_choice(f"🗑️ Delete this {label_str}", value="__DELETE_ENTRY__")
            menu.add_choice("↩ Back", value=_BACK_VALUE)

            selection = menu.run()
            if _is_back_choice(selection):
                break
            if selection == "__RENAME_ENTRY__":
                new_alias = _rename_entry(b_type, category, alias, config_map)
                if new_alias:
                    alias = new_alias
            elif selection == "__AUTOGEN_PROFILES__":
                _autogenerate_profiles_for_binding(b_type, alias, config_map)
            elif selection == "__REAPPLY_INFERENCE__":
                _reapply_inference_to_existing_profiles(b_type, alias, config_map)
            elif selection == "__COMMANDS__":
                _commands_menu(b_type, alias, config_map)
            elif selection == "__DELETE_ENTRY__":
                if _delete_entry(b_type, category, alias, config_map):
                    return
            elif callable(selection):
                selection()
            continue

        menu = Menu(f"Edit {b_type.upper()} {category.capitalize()}: {alias}", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro("Select a key to edit, add a custom key, or rename this instance.")
        label_str = "binding" if category.upper() == "BINDINGS" else "profile"
        menu.add_choice(f"🏷️ Rename this {label_str} instance : {alias}", value="__RENAME_ENTRY__")
        # Hide LLM-only capability keys on non-LLM profiles: they have no
        # meaning for TTS/STT/TTI/TTV/TTM and only confuse the operator.
        _hide_llm_only = (
            category.upper() == "PROFILES" and b_type.upper() != "LLM"
        )
        for k, v in keys.items():
            if k != "BINDING_NAME": # we can't update the binding name
                if _hide_llm_only and k.upper() in _LLM_ONLY_PROFILE_KEYS:
                    continue
                _shown = str(v)[:40] if str(v).strip() else "(unset)"
                menu.add_choice(
                    f"✏️ Edit {k}: {_shown}",
                    value=lambda k=k: _edit_single_key(b_type, category, alias, k, config_map),
                )
        menu.add_choice("➕ Add custom key", value=lambda: _add_custom_key(b_type, category, alias, config_map))
        if category.upper() == "PROFILES":
            _is_def_key = f"{b_type.upper()}_PROFILES_{alias.upper()}_IS_DEFAULT"
            _is_default = str(config_map.get(_is_def_key, "")).lower() in ("true", "1", "yes", "y", "on")
            if not _is_default:
                menu.add_choice(f"⭐ Set as default: {alias}", value="__SET_DEFAULT__")
            # Profile-scoped commands (upload/clone a voice, pick from the
            # model's catalogue, tune a profile-specific knob, …).
            menu.add_choice(
                f"⚙️ Run profile commands ('{alias}')",
                value="__PROFILE_COMMANDS__",
            )
        menu.add_choice(f"🗑️ Delete this {label_str}", value="__DELETE_ENTRY__")
        menu.add_choice("↩ Back", value=_BACK_VALUE)

        selection = menu.run()
        if _is_back_choice(selection):
            break
        if selection == "__RENAME_ENTRY__":
            new_alias = _rename_entry(b_type, category, alias, config_map)
            if new_alias:
                # Update the local alias loop to ensure the next UI iteration
                # shows the new name in the title and selections
                alias = new_alias
        elif selection == "__SET_DEFAULT__":
            _set_default_profile_action(b_type, alias, config_map)
            # Re-render the edit menu so the set-default option disappears
            # (the profile is now default) and the badge state refreshes.
            continue
        elif selection == "__PROFILE_COMMANDS__":
            _profile_commands_menu(b_type, alias, config_map)
            continue
        elif selection == "__DELETE_ENTRY__":
            if _delete_entry(b_type, category, alias, config_map):
                # Entry was deleted — exit the edit loop so the caller
                # re-renders the list without the removed entry.
                return
        elif callable(selection):
            selection()

def _edit_single_key(b_type: str, category: str, alias: str, key: str, config_map: Dict[str, str]):
    prefix_upper = f"{b_type.upper()}_{category.upper()}_{alias.upper()}_"
    target_key = f"{prefix_upper}{key.upper()}"
    found_key = None
    for k in config_map:
        if k.upper() == target_key:
            found_key = k
            break
    curr_val = config_map.get(found_key or target_key, "")
    _prompt = f"Enter new value for {key}"
    if key.upper() == "FORCED_CONTEXT_SIZE":
        _prompt += " (context size in tokens, e.g. 32768; empty = unset)"
    elif key.upper() in _PROFILE_INT_KEYS:
        _prompt += " (integer)"
    new_val = _safe_input_or_back(_prompt, curr_val)
    if new_val is None:
        return

    key_upper = key.upper()
    if key_upper in _PROFILE_BOOL_KEYS:
        new_val = _format_env_value(_convert_to_bool(new_val))
    elif key_upper in _PROFILE_INT_KEYS:
        # An empty answer CLEARS an optional numeric knob (e.g. context size
        # back to auto). Keep the key present-but-blank so the edit menu keeps
        # offering it; the serializer skips blank values on save.
        if str(new_val).strip() == "":
            if found_key:
                config_map[found_key] = ""
            else:
                config_map[target_key] = ""
            ASCIIColors.green(f"  ✓ Cleared {key}")
            return
        try:
            new_val = str(int(new_val))
        except (TypeError, ValueError):
            ASCIIColors.red(f"  ⚠ '{new_val}' is not a valid integer for {key}. Value unchanged.")
            return

    if found_key:
        config_map[found_key] = new_val
    else:
        config_map[target_key] = new_val
    ASCIIColors.green(f"  ✓ Updated {key}")

def _add_custom_key(b_type: str, category: str, alias: str, config_map: Dict[str, str]):
    new_key = _safe_input_or_back("Enter the name of the new key (e.g., SERVICE_KEY)", "")
    if new_key is not None and new_key.strip():
        new_key_clean = new_key.strip().upper()
        new_val = _safe_input_or_back(f"Enter value for {new_key_clean}", "")
        if new_val is not None:
            config_map[f"{b_type.upper()}_{category.upper()}_{alias.upper()}_{new_key_clean}"] = new_val
            ASCIIColors.green(f"  ✓ Added {new_key_clean}")

def _delete_entry(b_type: str, category: str, alias: str, config_map: Dict[str, str]) -> bool:
    """Deletes a binding or profile and all its keys after explicit confirmation.

    Returns True when the entry was deleted, False when cancelled or when no
    matching keys were found. Callers (e.g. the edit submenu) use the return
    value to decide whether to exit the edit loop.
    """
    cat_upper = category.upper()
    prefix = f"{b_type.upper()}_{cat_upper}_{alias}_".upper()
    keys_to_delete = [k for k in list(config_map.keys()) if k.upper().startswith(prefix)]

    if not keys_to_delete:
        ASCIIColors.yellow(f"\n  ⚠️ No {category.lower()[:-1]} found with alias '{alias}'.")
        return False

    label = "binding" if cat_upper == "BINDINGS" else "profile"
    if not _safe_confirm(
        f"Are you sure you want to delete {label} '{alias}' and all its {len(keys_to_delete)} keys?",
        default=False,
    ):
        ASCIIColors.info(f"\n  ℹ️ Deletion of {label} '{alias}' cancelled. No changes were made.")
        return False

    was_default = False
    for k in keys_to_delete:
        if k.upper().endswith("_IS_DEFAULT") and str(config_map[k]).lower() in ("true", "1", "yes", "y", "on"):
            was_default = True
        del config_map[k]
    ASCIIColors.green(f"\n  🗑️ Deleted {label}: {alias}")

    if cat_upper == "BINDINGS":
        # Find and delete profiles referencing this binding
        profile_prefix = f"{b_type.upper()}_PROFILES_"
        orphaned_profiles = []
        for k, v in list(config_map.items()):
            if k.upper().startswith(profile_prefix) and k.upper().endswith("_BINDING_ALIAS") and v.upper() == alias.upper():
                profile_alias = k[len(profile_prefix):-len("_BINDING_ALIAS")].rstrip("_")
                orphaned_profiles.append(profile_alias)

        for profile_alias in orphaned_profiles:
            profile_keys = [k for k in list(config_map.keys()) if k.startswith(f"{profile_prefix}{profile_alias.upper()}_")]
            for pk in profile_keys:
                del config_map[pk]
            ASCIIColors.info(f"  🗑️ Deleted associated profile: {profile_alias}")

        if was_default:
            ASCIIColors.info("  ℹ️ Default binding deleted; first remaining binding promoted.")
    elif cat_upper == "PROFILES":
        _enforce_single_default_profile(b_type, config_map)
        if was_default:
            ASCIIColors.info("  ℹ️ Default profile deleted; first remaining profile promoted.")

    return True

def _extract_model_name(m: Any) -> Optional[str]:
    """Robustly extracts model name string from raw items (string or dict)."""
    if not m:
        return None
    if isinstance(m, str):
        name = m.strip()
        return name if name else None
    if isinstance(m, dict):
        for key in ("model_name", "name", "id", "model", "voice_name", "title"):
            val = m.get(key)
            if val and isinstance(val, str) and val.strip():
                return val.strip()
    return None

def _fetch_available_models(b_type: str, b_name: str, config_map: Dict[str, str], b_alias: Optional[str] = None, include_zoo: bool = True) -> List[str]:
    """Fetches available model names for a given binding instance.

    ``include_zoo=True`` (default, used by the auto-scan) allows falling back
    to a binding's installable zoo when nothing is installed yet. Set it to
    ``False`` for a model *picker* that must show only installed models.

    The temporary client is built strictly from the selected binding instance's
    own parameters (``<MOD>_BINDINGS_<ALIAS>_*``) via
    :func:`_binding_config_from_alias`. When no alias is given (legacy callers),
    only bare, *declared* ``<MOD>_<PARAM>`` keys are accepted — profile, command
    and other bindings' keys are ignored so they can never poison the config.
    """
    try:
        from lollms_client import LollmsClient

        desc = _get_binding_description(b_name, b_type) or {}
        declared_params = list(
            desc.get("global_input_parameters", [])
            + desc.get("model_input_parameters", [])
        )
        # Legacy ``input_parameters`` (binding-instance block, e.g. secret
        # bindings) must be merged in even when ``model_input_parameters`` is
        # present — see ``_configure_binding_instance``.
        if desc.get("input_parameters"):
            declared_params = (
                _normalize_legacy_input_parameters(desc.get("input_parameters", []))
                + declared_params
            )
        params_meta = {
            p.get("name", "").lower(): p
            for p in declared_params
        }

        if b_alias:
            b_config = _binding_config_from_alias(b_type, b_alias, b_name, config_map)
        else:
            # Legacy path: no alias-scoped block available. Accept only bare
            # ``<MOD>_<PARAM>`` keys that match a *declared* parameter, never
            # ``<MOD>_PROFILES_*`` / ``<MOD>_BINDINGS_*`` / ``<MOD>_CMDS_*``.
            mod_prefix = f"{b_type.upper()}_"
            b_config = {}
            for k, v in config_map.items():
                if not v:
                    continue
                k_upper = k.upper()
                if not k_upper.startswith(mod_prefix):
                    continue
                key_upper = k_upper[len(mod_prefix):]
                if "_" in key_upper:
                    # Composite key (PROFILES/BINDINGS/CMDS) — not a bare param.
                    continue
                key_lower = key_upper.lower()
                if key_lower == "binding_name" or key_lower not in params_meta:
                    continue
                p_type = str(params_meta[key_lower].get("type", "str")).lower()
                if p_type == "bool":
                    b_config[key_lower] = _convert_to_bool(v)
                elif p_type == "int":
                    try:
                        b_config[key_lower] = int(v)
                    except (TypeError, ValueError):
                        pass
                elif p_type == "float":
                    try:
                        b_config[key_lower] = float(v)
                    except (TypeError, ValueError):
                        pass
                elif isinstance(v, str) and v.strip().lower() in ("null", "none"):
                    b_config[key_lower] = None
                else:
                    b_config[key_lower] = v

        kwarg_prefix = _modality_kwarg_prefix(b_type)
        kwargs = {f"{kwarg_prefix}_binding_name": b_name, f"{kwarg_prefix}_binding_config": b_config}
        temp_client = LollmsClient(**kwargs)

        raw_models = []
        if b_type == "llm" and temp_client.llm:
            raw_models = temp_client.llm.list_models()
        elif b_type == "tti" and temp_client.tti:
            raw_models = temp_client.tti.list_models()
        elif b_type == "tts" and temp_client.tts:
            # Installed models first (list_models = on-disk only). Fall back to
            # the zoo only when nothing is installed so the auto-scan can still
            # propose installable models. Voices are a per-profile preset, never
            # model profiles.
            if hasattr(temp_client.tts, "list_models"):
                raw_models = temp_client.tts.list_models()
            if not raw_models and include_zoo and hasattr(temp_client.tts, "list_zoo_models"):
                raw_models = temp_client.tts.list_zoo_models()
            elif not raw_models and include_zoo and hasattr(temp_client.tts, "get_zoo"):
                raw_models = [e.get("link") or e.get("name") for e in temp_client.tts.get_zoo()]
            # NOTE: never fall back to list_voices() here — voices are a per-profile
            # preset, not model profiles. An empty installed list is valid: the
            # picker then offers only the "install from zoo" / manual escapes.
        elif b_type == "stt" and temp_client.stt:
            raw_models = temp_client.stt.list_models()
        elif b_type == "ttm" and temp_client.ttm:
            raw_models = temp_client.ttm.list_models()
        elif b_type == "ttv" and temp_client.ttv:
            raw_models = temp_client.ttv.list_models()
        elif b_type == "secrets" and getattr(temp_client, "secrets", None):
            # A secret binding enumerates its *secret profiles* as its "models".
            raw_models = temp_client.secrets.list_models()

        model_names = []
        for m in raw_models:
            name = _extract_model_name(m)
            if name:
                model_names.append(name)

        return sorted(list(set(model_names)))
    except Exception as e:
        ASCIIColors.warning(f"Could not automatically fetch models for {b_name}: {e}")
        return []

def _get_model_profile_schema(b_type: str, binding_name: Optional[str]) -> List[Dict[str, Any]]:
    """Returns the per-model (per-profile) parameter declarations for a binding.

    A binding declares, in its ``description.yaml`` under
    ``model_input_parameters``, the parameters the app sends to *define a
    profile*: the model identity plus any per-model launch knobs. Each entry
    has the same shape as ``global_input_parameters``
    (``name``/``type``/``mandatory``/``default``/``description``).

    These keys belong to *each profile* of the binding — not to the binding
    instance itself — so spawning bindings (llama_cpp_server, llama_cpp, vLLM,
    etc.) can vary ``n_gpu_layers``, ``context_size``, ``flash_attn``, ... per
    model without duplicating the whole binding configuration.

    For backward compatibility, bindings that still split their per-model
    knobs into a legacy ``model_profiles_input_parameters`` block are merged
    in (deduplicated by name) so both declarations are honoured.

    Returns an empty list when the binding does not declare any per-model
    parameters (backward compatible with existing descriptions).
    """
    if not binding_name:
        return []
    try:
        desc = _get_binding_description(binding_name, b_type) or {}
    except Exception:
        return []
    # ``model_input_parameters`` is the single canonical declaration of the
    # parameters the app sends to the binding to *define a profile* (model
    # identity + per-model launch knobs). Some existing bindings still split
    # their extra knobs into a legacy ``model_profiles_input_parameters`` block,
    # so we merge BOTH lists (deduplicated by name) to stay backward compatible
    # while converging on the unified block over time.
    merged: List[Any] = []
    for key in ("model_input_parameters", "model_profiles_input_parameters"):
        block = desc.get(key)
        if isinstance(block, list):
            merged.extend(block)
    normalized: List[Dict[str, Any]] = []
    seen: set = set()
    for entry in merged:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not name or not isinstance(name, str):
            continue
        clean = name.strip()
        if not clean or clean.lower() in seen:
            continue
        seen.add(clean.lower())
        # Skip keys that are framework-managed; they must not be overridden
        # by a raw model-profile parameter (would conflict with routing/alias).
        if clean.upper() in _PROFILE_KNOWN_KEYS:
            continue
        normalized.append({
            "name": clean,
            "type": entry.get("type", "str"),
            "mandatory": bool(entry.get("mandatory", False)),
            "default": entry.get("default"),
            "description": entry.get("description", "") or "",
            "options": entry.get("options"),
        })
    return normalized


def _configure_model_profile_parameters(
    b_type: str,
    b_name: Optional[str],
    b_alias: Optional[str],
    temp_profile: Dict[str, str],
) -> None:
    """Prompts for a binding's declared per-model parameters.

    Bindings declare these under the ``model_input_parameters`` block in
    ``description.yaml`` (the model identity plus every per-model launch knob);
    a legacy ``model_profiles_input_parameters`` block is merged in
    transparently by :func:`_get_model_profile_schema`. This routine walks the
    merged schema and asks the user for each value, writing ``<KEY_UPPER>``
    directly into the in-progress profile dict. Blank / back inputs fall
    through to the declared ``default`` so every profile ends up with all
    required keys populated — critically important for local spawner bindings,
    where a partial profile yields an unbootable server.
    """
    schema = _get_model_profile_schema(b_type, b_name)
    if not schema:
        return

    # Resolve dynamic voice presets once (if the binding exposes list_voices)
    # so a ``voice_id`` parameter can be offered as a selectable list rather
    # than free text. Best-effort: any failure simply leaves the param as text.
    dynamic_voice_options: Optional[List[str]] = None
    _voice_param_names = {"voice_id", "voice", "voice_preset", "default_voice"}
    if any(str(p.get("name", "")).lower() in _voice_param_names for p in schema):
        try:
            _tmp = _build_client_from_binding_alias(
                b_type, b_alias or "", b_name or "", {}
            )
            _tts_obj = getattr(_tmp, b_type) if _tmp else None
            if _tts_obj is not None and hasattr(_tts_obj, "list_voices"):
                voices = _tts_obj.list_voices()
                if voices:
                    dynamic_voice_options = [str(v) for v in voices]
        except Exception:
            dynamic_voice_options = None

    ASCIIColors.rich_print("\n[bold magenta]── Per-Model Parameters ──[/bold magenta]")
    ASCIIColors.rich_print(
        "[dim]These values apply to this specific model profile only and are\n"
        "passed to the binding as part of its per-profile `binding_config`.[/dim]"
    )

    for param in schema:
        pname = param["name"]
        ptype = str(param.get("type") or "str").lower()
        default = param.get("default")
        mandatory = bool(param.get("mandatory", False))
        desc = param.get("description") or ""
        options = param.get("options")
        if not options and pname.lower() in _voice_param_names and dynamic_voice_options:
            options = dynamic_voice_options

        if ptype == "bool":
            default_bool = bool(default) if isinstance(default, bool) else str(default).lower() in ("true", "1", "yes", "on")
            val = _prompt_param(pname, desc, "bool", mandatory, default_bool, options)
            if val is _BACK_SENTINEL:
                temp_profile[pname.upper()] = _format_env_value(default_bool)
            else:
                temp_profile[pname.upper()] = _format_env_value(bool(val))
        elif ptype in ("int", "float"):
            default_str = "" if default is None else str(default)
            val = _prompt_param(pname, desc, ptype, mandatory, default_str, options)
            if val is _BACK_SENTINEL:
                if default is not None:
                    temp_profile[pname.upper()] = _format_env_value(default)
            else:
                temp_profile[pname.upper()] = _format_env_value(val)
        else:
            default_str = "" if default is None else str(default)
            val = _prompt_param(pname, desc, "str", mandatory, default_str, options)
            if val is _BACK_SENTINEL:
                if default is not None and str(default) != "":
                    temp_profile[pname.upper()] = _format_env_value(default)
            elif val != "" or isinstance(val, str):
                temp_profile[pname.upper()] = _format_env_value(val)

    # Bindings may declare optional overrides for vision/thinking/etc. via
    # their defaults here, but those are normally inferred. Nothing further
    # to do — the caller merges into config_map and serialization just works.


def _install_from_zoo_flow(
    b_type: str,
    binding_alias: str,
    binding_name: str,
    config_map: Dict[str, str],
) -> None:
    """Interactive "install from zoo" step used by the profile model picker.

    Instantiates the binding (alias-scoped config), lists its zoo entries via
    ``get_zoo()`` and lets the user pick one to download using the binding's
    install command (``download_from_zoo`` / ``install_zoo_model`` /
    ``download_model``). Best-effort: any failure is reported, never raised.
    """
    try:
        binding = _build_client_from_binding_alias(b_type, binding_alias, binding_name, {})
        obj = getattr(binding, b_type) if binding else None
        if obj is None:
            ASCIIColors.warning("\n  ⚠️ Could not instantiate the binding for the zoo.")
            return

        zoo = []
        if hasattr(obj, "get_zoo"):
            try:
                zoo = obj.get_zoo() or []
            except Exception as exc:
                ASCIIColors.warning(f"  ⚠️ get_zoo failed: {exc}")
        if not zoo:
            ASCIIColors.yellow("\n  ⚠️ This binding exposes no zoo entries.")
            return

        labels = []
        for entry in zoo:
            if isinstance(entry, dict):
                name = entry.get("name") or entry.get("id") or "?"
                size = entry.get("size", "")
                labels.append(f"{name}  [{size}]" if size else str(name))
            else:
                labels.append(str(entry))

        picked = _safe_select("Select a model to install from the zoo:", labels)
        if not picked:
            return
        idx = labels.index(picked)

        # Prefer an explicit index-based API, then a name-based one.
        result = None
        try:
            if hasattr(obj, "download_from_zoo"):
                entry = zoo[idx]
                name = entry.get("id") or entry.get("name") or entry.get("link") if isinstance(entry, dict) else picked
                try:
                    result = obj.download_from_zoo(index=idx)
                except Exception:
                    result = obj.download_from_zoo(model_name=name)
            elif hasattr(obj, "install_zoo_model"):
                entry = zoo[idx]
                name = entry.get("id") or entry.get("name") if isinstance(entry, dict) else picked
                result = obj.install_zoo_model(model_name=name)
            elif hasattr(obj, "install_model"):
                entry = zoo[idx]
                name = entry.get("id") or entry.get("name") if isinstance(entry, dict) else picked
                result = obj.install_model(model_name=name)
        except Exception as exc:
            ASCIIColors.error(f"  ❌ Zoo install failed: {exc}")
            return

        if isinstance(result, dict):
            ok = result.get("status", result.get("success", True))
            msg = result.get("message") or result.get("error") or ""
            if ok:
                ASCIIColors.success(f"  ✓ {msg or 'Model installed.'}")
            else:
                ASCIIColors.error(f"  ❌ {msg or 'Zoo install failed.'}")
        else:
            ASCIIColors.success("  ✓ Model installed.")
    except Exception as exc:
        ASCIIColors.error(f"  ❌ Zoo install error: {exc}")


def _configure_profile_instance(b_type: str, alias: str, config_map: Dict[str, str]):
    profile_prefix = f"{b_type.upper()}_PROFILES_{alias.upper()}_"

    configured_bindings = _get_configured_aliases(b_type, config_map, "BINDINGS")
    if not configured_bindings:
        ASCIIColors.yellow(f"\n  ⚠️ No {b_type.upper()} bindings configured. Please add a binding first.")
        return

    selected_b_alias = _safe_select(f"Select binding for profile '{alias}':", configured_bindings)
    if not selected_b_alias:
        ASCIIColors.yellow(f"\n  ⚠️ Binding selection cancelled for profile '{alias}'.")
        return

    temp_profile: Dict[str, str] = {"BINDING_ALIAS": selected_b_alias}

    b_name = config_map.get(f"{b_type.upper()}_BINDINGS_{selected_b_alias.upper()}_BINDING_NAME")
    if b_name:
        # Picker shows INSTALLED models only (include_zoo=False). When a binding
        # supports a zoo, offer an inline "install from zoo" escape so the user
        # can download a model without leaving the wizard.
        available_models = _fetch_available_models(
            b_type, b_name, config_map, selected_b_alias, include_zoo=False
        )
        has_zoo = False
        try:
            _zc = _build_client_from_binding_alias(b_type, selected_b_alias, b_name, {})
            _obj = getattr(_zc, b_type) if _zc else None
            has_zoo = bool(_obj and (hasattr(_obj, "get_zoo") or hasattr(_obj, "download_from_zoo")))
        except Exception:
            has_zoo = False

        MANUAL_OPTION = "✍️ Enter model name manually"
        INSTALL_OPTION = "📥 Install a model from the zoo"

        while True:
            choices = list(available_models)
            if has_zoo:
                choices.append(INSTALL_OPTION)
            choices.append(MANUAL_OPTION)
            selected_model = _safe_select(f"Select {b_type.upper()} Model for '{alias}':", choices)
            if not selected_model:
                ASCIIColors.yellow(f"\n  ⚠️ Model selection cancelled for profile '{alias}'.")
                return
            if selected_model == INSTALL_OPTION:
                _install_from_zoo_flow(b_type, selected_b_alias, b_name, config_map)
                # Re-fetch installed models after the install attempt.
                available_models = _fetch_available_models(
                    b_type, b_name, config_map, selected_b_alias, include_zoo=False
                )
                continue
            if selected_model == MANUAL_OPTION:
                m_name = _safe_input_or_back("Enter model name manually", "")
                if m_name is None:
                    return
                if m_name:
                    temp_profile["MODEL_NAME"] = m_name
                break
            temp_profile["MODEL_NAME"] = selected_model
            break

    existing_profiles = _get_configured_aliases(b_type, config_map, "PROFILES")
    is_first = len(existing_profiles) == 0 or (len(existing_profiles) == 1 and existing_profiles[0].upper() == alias.upper())
    if _safe_confirm(f"Make '{alias}' the default profile?", default=(alias.lower() == "master" or is_first)):
        temp_profile["IS_DEFAULT"] = "true"
    else:
        temp_profile["IS_DEFAULT"] = "false"

    if b_type == "llm":
        if _safe_confirm(f"Does profile '{alias}' support vision?", default=False):
            temp_profile["VISION_ENABLED"] = "true"
        if _safe_confirm(f"Does profile '{alias}' support video input?", default=False):
            temp_profile["VIDEO_ENABLED"] = "true"
        img_cost = _safe_input_or_back("Tokens per image (leave blank for default 256)", "")
        if img_cost is not None and img_cost.strip():
            temp_profile["IMAGE_TOKEN_COST"] = img_cost.strip()
        if _safe_confirm(f"Does profile '{alias}' support thinking / reasoning mode?", default=False):
            temp_profile["THINKING_ENABLED"] = "true"
        efforts = _safe_input_or_back(
            "Supported reasoning efforts (comma-separated, blank = low, medium, high)", ""
        )
        if efforts is not None and efforts.strip():
            temp_profile["SUPPORTED_REASONING_EFFORTS"] = efforts.strip()
        default_effort = _safe_input_or_back(
            "Default reasoning effort (blank = middle of list)", ""
        )
        if default_effort is not None and default_effort.strip():
            temp_profile["DEFAULT_REASONING_EFFORT"] = default_effort.strip().lower()
        ctx = _safe_input_or_back("Force context size? (leave blank for auto)", "")
        if ctx is not None and ctx.strip():
            temp_profile["FORCED_CONTEXT_SIZE"] = ctx.strip()

        if _safe_confirm("Configure Smart Router metadata (optional)?", default=False):
            ASCIIColors.rich_print("\n[bold magenta]── Smart Router Metadata ──[/bold magenta]")
            r_desc = _safe_input_or_back("Routing description (keywords)", "")
            if r_desc: temp_profile["ROUTING_DESCRIPTION"] = r_desc
            r_cost = _safe_input_or_back("Cost per 1k tokens (0.0 for local)", "0.0")
            if r_cost: temp_profile["ROUTING_COST"] = r_cost
            r_lat = _safe_input_or_back("Average latency (ms)", "100")
            if r_lat: temp_profile["ROUTING_LATENCY"] = r_lat
            r_comp = _safe_select("Complexity tier (1=simple, 3=complex)", ["1", "2", "3"])
            if r_comp: temp_profile["ROUTING_COMPLEXITY"] = r_comp

        # 🧩 Per-model parameters declared by the binding in description.yaml.
        # For local spawner bindings (llama_cpp_server, ...) these distinguish
        # one model profile from another: n_gpu_layers, context_size, n_batch,
        # flash_attn, chat_format, etc. Skip if the binding does not declare any.
        _configure_model_profile_parameters(b_type, b_name, selected_b_alias, temp_profile)

    for k, v in temp_profile.items():
        config_map[profile_prefix + k] = v

    _enforce_single_default_profile(b_type, config_map)
    ASCIIColors.green(f"\n  ✓ Saved profile: {alias}")

def _enforce_single_default_profile(b_type: str, config_map: Dict[str, str]) -> None:
    """
    Enforces the SINGLE-DEFAULT INVARIANT for profiles of a modality.
    Ensures exactly one profile carries IS_DEFAULT=true; clears others,
    and promotes the first if none/multiple exist.
    Mutates config_map in place and keeps YAML consistent.
    """
    profile_prefix = f"{b_type.upper()}_PROFILES_"
    default_suffix = "_IS_DEFAULT"

    default_keys = [k for k in config_map if k.startswith(profile_prefix) and k.endswith(default_suffix)]
    if not default_keys:
        return

    sorted_keys = sorted(default_keys)
    chosen_profile_key = None

    # First, honor any explicitly defaulted profiles
    for k in sorted_keys:
        if config_map.get(k) and config_map[k].strip().lower() == "true":
            chosen_profile_key = k
            break

    # Fallback to first if none are default
    if not chosen_profile_key:
        chosen_profile_key = sorted_keys[0]

    chosen_alias = chosen_profile_key.replace(profile_prefix, "").removesuffix(default_suffix)

    # Rewrite the map cleanly: only keep the chosen default as true
    new_map = dict(config_map)
    for k in default_keys:
        new_map[k] = "false"
    new_map[chosen_profile_key] = "true"

    # Promote alias if needed for consistency (alias keys like PROFILES_ALIAS)
    alias_key = f"{b_type.upper()}_PROFILES_{chosen_alias}_BINDING_ALIAS"
    # Ensure BINDING_NAME is normalized before alias assignment
    if alias_key not in new_map:
        binding_alias_fallback = f"{b_type.upper()}_BINDINGS_{chosen_alias}"
        new_map[alias_key] = new_map.get(binding_alias_fallback, "")

    config_map.clear()
    config_map.update(new_map)

    # 🎯 Persist the authoritative active-LLM alias alongside the profile's
    # `IS_DEFAULT=true` flag. This disambiguates resolution on the client
    # side when old `is_default: true` entries coexist with the new one.
    if b_type == "llm":
        config_map["LLM_ACTIVE_PROFILE"] = chosen_alias.lower()


def _set_default_profile_action(b_type: str, alias: str, config_map: Dict[str, str]):
    profile_prefix = f"{b_type.upper()}_PROFILES_"
    for a in _get_configured_aliases(b_type, config_map, "PROFILES"):
        target_key = f"{profile_prefix}{a.upper()}_IS_DEFAULT"
        found_key = None
        for k in list(config_map.keys()):
            if k.upper() == target_key:
                found_key = k
                break
        val = "true" if a.upper() == alias.upper() else "false"
        if found_key:
            config_map[found_key] = val
        else:
            config_map[target_key] = val

    # 🎯 Record the authoritative active-LLM alias. Persisted in YAML as
    # `llm.active_profile` by `_serialize_config_map_to_yaml`, and honoured
    # by `get_client_from_env` as the ground-truth default on next launch.
    if b_type == "llm":
        config_map["LLM_ACTIVE_PROFILE"] = _sanitize_alias(alias)

    ASCIIColors.green(f"\n  ✓ Profile '{alias}' set as default for {b_type.upper()}.")


def _add_profile_flow(b_type: str, config_map: Dict[str, str]):
    existing = _get_configured_aliases(b_type, config_map, "PROFILES")
    raw_alias = _safe_input_or_back("Enter alias for the profile", "master")
    if raw_alias is None:
        ASCIIColors.yellow("\n  ⚠️ Profile creation cancelled.")
        return
    if not raw_alias.strip():
        alias = _generate_unique_alias("master", existing)
        ASCIIColors.info(f"  ℹ️ Auto-named profile: {alias}")
    else:
        alias = _generate_unique_alias(raw_alias, existing)
        if alias != _sanitize_alias(raw_alias):
            ASCIIColors.info(f"  ℹ️ Name collision resolved: {alias}")
    if alias: _configure_profile_instance(b_type, alias, config_map)


def _profiles_menu(b_type: str, config_map: Dict[str, str]):
    while True:
        menu = Menu(f"{b_type.upper()} Profiles", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro("Add a new profile, edit, set as default, or delete an existing one.")
        menu.add_choice("➕ Add new profile", value=lambda: _add_profile_flow(b_type, config_map))

        existing_aliases = _get_configured_aliases(b_type, config_map, "PROFILES")
        for alias in existing_aliases:
            is_def = config_map.get(f"{b_type.upper()}_PROFILES_{alias.upper()}_IS_DEFAULT", "").lower() in ("true", "1", "yes", "y", "on")
            def_badge = " ⭐ [DEFAULT]" if is_def else ""
            menu.add_choice(f"{alias}{def_badge}", value=lambda a=alias: _edit_keys_menu(b_type, "PROFILES", a, config_map))

        menu.add_choice("↩ Back", value=_BACK_VALUE)

        selection = menu.run()
        if _is_back_choice(selection):
            break
        if callable(selection):
            selection()


# ─────────────────────────────────────────────────────────────────────────────
# Automatic model-profile generation from a binding
# ─────────────────────────────────────────────────────────────────────────────

# Name-based capability inference table.
# Ordering matters: the first match wins. Keys are lowercase substrings of
# the model name (the canonical identifier returned by list_models()).
_MODEL_FAMILY_HINTS: List[Tuple[Tuple[str, ...], Dict[str, Any]]] = [
    # Vision-capable multimodal families (LLM-agnostic identifiers)
    # Qwen multimodal family. The `qwen*-vl` names are explicit, but the newer
    # Qwen releases fold vision into the base model name (Qwen3.5 / Qwen4 /
    # "omni") — list those too so auto-generated profiles declare vision.
    (("qwen2.5-vl", "qwen2-vl", "qwen-vl", "qwen3-vl", "qwen3.5-vl",
      "qwen3.5-vision", "qwen-omni", "qwen2-omni", "qwen3-omni",
      "qwen3.5", "qwen4", "qwen-4"),
     {"vision_enabled": True, "video_enabled": True, "image_token_cost": 512}),
    (("gpt-4o", "gpt-4.1", "gpt-4-turbo", "gpt-5", "o4"),
     {"vision_enabled": True, "image_token_cost": 512}),
    (("claude-3", "claude-4", "claude-sonnet", "claude-opus", "claude-haiku"),
     {"vision_enabled": True, "image_token_cost": 1024}),
    (("gemini-1.5", "gemini-2", "gemini-pro-vision", "gemini-flash", "gemini-exp"),
     {"vision_enabled": True, "video_enabled": True, "image_token_cost": 258}),
    (("llava", "llava-next", "bakllava", "llama3.2-vision", "llama-3.2-11b-vision"),
     {"vision_enabled": True, "image_token_cost": 576}),
    (("pixtral", "idefics", "moondream", "llama-3-vision", "llama3-vision"),
     {"vision_enabled": True, "image_token_cost": 1024}),
    (("phi-3-vision", "phi-3.5-vision", "phi-4-vision", "phi4-multimodal"),
     {"vision_enabled": True, "image_token_cost": 144}),
    # GLM-V gives Vision + video for GLM-4V-Plus up; InternVL 2.5+/3 & MiniCPM-V 2.6 accept video too.
    (("internvl", "minicpm-v", "minicpm-o", "cogvlm",
      "glm-4v", "glm-4.1v", "glm-4.5v", "glm-4.6v", "glm-5v", "glm5v"),
     {"vision_enabled": True, "video_enabled": True, "image_token_cost": 256}),
    (("gemma-3", "gemma3"), {"vision_enabled": True, "image_token_cost": 256}),
    (("smolvlm",), {"vision_enabled": True, "image_token_cost": 64}),
    # Meta's Llama 4 generation ships native vision in every variant.
    (("llama-4", "llama4", "llama-3.2-vision", "llama-3.3-vision"),
     {"vision_enabled": True, "image_token_cost": 512}),
    # Dedicated video-language models (VideoLLaMA, LLaVA-Video, Qwen-VL-Video, …).
    (("videollama", "llava-video", "llava-next-video", "video-llava",
      "video-chatgpt", "video-llama", "videollama2", "videollama3"),
     {"vision_enabled": True, "video_enabled": True, "image_token_cost": 512}),

    # Reasoning / hybrid-reasoning families
    (("deepseek-r1", "deepseek-reasoner", "qwq", "qwen3-thinking"),
     {"thinking_enabled": True, "supported_reasoning_efforts": ["low", "medium", "high"],
      "default_reasoning_effort": "medium"}),
    (("o1", "o3", "o4-mini", "gpt-5-thinking"),
     {"thinking_enabled": True, "supported_reasoning_efforts": ["low", "medium", "high"],
      "default_reasoning_effort": "medium"}),
    (("magistral", "phi-4-reasoning", "phi-4-reason"),
     {"thinking_enabled": True, "supported_reasoning_efforts": ["low", "medium", "high"],
      "default_reasoning_effort": "medium"}),
    (("qwen3", "qwen-3"),
     {"thinking_enabled": True, "supported_reasoning_efforts": ["low", "medium", "high"]}),
    (("gemma-3n", "gemma3n"),
     {"thinking_enabled": True, "supported_reasoning_efforts": ["low", "medium"]}),
    (("claude-3.7", "claude-sonnet-4-thinking"),
     {"thinking_enabled": True, "supported_reasoning_efforts": ["low", "medium", "high"]}),
]

# Best-effort context-size guesser (in tokens). Ordered — first match wins.
# Values chosen to reflect the *base* advertised context of each family;
# users can override with forced_context_size later.
_MODEL_CTX_HINTS: List[Tuple[str, int]] = [
    ("gpt-4o", 128_000), ("gpt-4.1", 1_000_000), ("gpt-5", 400_000),
    ("gpt-4-turbo", 128_000), ("gpt-4", 8_192), ("gpt-3.5", 16_385),
    ("o1", 200_000), ("o3", 200_000), ("o4", 200_000),
    ("claude-3", 200_000), ("claude-4", 200_000), ("claude-sonnet", 200_000),
    ("claude-opus", 200_000), ("claude-haiku", 200_000),
    ("gemini-1.5", 1_000_000), ("gemini-2", 1_000_000),
    ("qwen2.5-vl", 128_000), ("qwen2-vl", 32_768), ("qwen3", 131_072),
    ("qwen2.5", 32_768), ("qwen2", 32_768),
    ("llama-3.3", 128_000), ("llama-3.2", 128_000), ("llama-3.1", 128_000),
    ("llama-3", 8_192), ("llama-2", 4_096),
    ("mistral-nemo", 128_000), ("mistral-large", 128_000),
    ("mistral-small", 32_768), ("mixtral", 32_768), ("mistral", 8_192),
    ("deepseek-r1", 128_000), ("deepseek-v2", 128_000), ("deepseek", 64_000),
    ("gemma-3", 128_000), ("gemma3", 128_000), ("gemma-2", 8_192), ("gemma", 8_192),
    ("phi-4", 16_384), ("phi-3", 128_000), ("phi3", 128_000), ("phi-2", 2_048),
    ("command-r", 128_000), ("command", 4_096),
    ("dbrx", 32_768), ("solar", 32_768),
    ("tinyllama", 2_048),
]


def _load_ctx_size_map() -> Dict[str, int]:
    """Loads the optional assets/models_ctx_sizes.json registry (best-effort)."""
    try:
        assets_path = Path(__file__).parent / "assets" / "models_ctx_sizes.json"
        if not assets_path.is_file() or not json:
            return {}
        with open(assets_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return {}
        result: Dict[str, int] = {}
        for k, v in raw.items():
            try:
                result[str(k).lower()] = int(v)
            except (TypeError, ValueError):
                continue
        return result
    except Exception:
        return {}


def _binding_capability_hints(b_type: str, binding_name: str) -> List[Dict[str, Any]]:
    """Loads optional ``model_capability_hints`` from description.yaml.

    Shape honored:
        model_capability_hints:
          - match: ["qwen2.5", "qwen3"]
            vision_enabled: true
            image_token_cost: 512
    """
    desc = _get_binding_description(binding_name, b_type) or {}
    hints = desc.get("model_capability_hints")
    return hints if isinstance(hints, list) else []


# ── Tool-calling inference table (regex patterns over lowercased model names) ─
#
# Many names encode tool-calling capability implicitly through their family.
# The table is deliberately explicit (not just "any instruct") so we don't
# promise tool use where it isn't supported.
_TOOL_CALLING_HINTS: List[Tuple[Tuple[str, ...], bool]] = [
    # Excluded explicitly: reasoning-only families that historically lack tool calls.
    (("deepseek-r1", "deepseek-reasoner", "qwq", "o1-preview", "o1-mini"),  False),
    # Full-function-calling flagship families.
    (("qwen2.5", "qwen2_5", "qwen2-vl", "qwen3", "qwen-3", "qwq-32b-preview"), True),
    (("llama-3.1", "llama-3.2", "llama3.1", "llama3.2", "llama-3.3", "llama3.3"), True),
    (("llama-4", "llama4"), True),
    (("mistral-small", "mistral-large", "ministral", "devstral",
      "magistral", "mistral-nemo", "mistral-medium"), True),
    (("mixtral",), True),
    (("deepseek-v2", "deepseek-v3", "deepseek-chat"), True),
    (("command-r", "command-r-plus"), True),
    (("phi-4",), True),
    (("glm-4", "glm4"), True),
    (("granite-3", "granite3"), True),
    (("hermes-2", "hermes-3", "nous-hermes"), True),
    (("toolace", "toolbench", "-tools-", "-tool-"), True),
    (("gpt-4o", "gpt-4.1", "gpt-5", "claude-3", "claude-4",
      "claude-sonnet", "claude-opus", "claude-haiku",
      "gemini-1.5", "gemini-2"), True),
    (("smollm2", "smollm-2"), True),
    (("internlm2", "internlm-2", "yi-1.5", "yi-34b", "amber"), True),
]


def _infer_tool_calling(model_name: str) -> bool:
    """Returns True when the model name strongly suggests native tool calling."""
    name_lc = str(model_name or "").lower()
    for patterns, supported in _TOOL_CALLING_HINTS:
        if any(p in name_lc for p in patterns):
            return supported
    return False


def _infer_model_capabilities(
    model_name: str,
    b_type: str = "llm",
    binding_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Infers profile fields for a model name (regex-driven, overridable).

    Inference priority (highest first):
      1. ``model_capability_hints`` declared in the binding's description.yaml.
      2. Built-in family tables (``_MODEL_FAMILY_HINTS``, ``_TOOL_CALLING_HINTS``).
      3. Conservative defaults (all capability flags False, cost=256).

    Always returns a dict with keys:
      vision_enabled, video_enabled, thinking_enabled, tool_calling_enabled,
      image_token_cost, supported_reasoning_efforts,
      default_reasoning_effort, forced_context_size
      (``forced_context_size`` is ``None`` when unknown).
    """
    name_lc = str(model_name or "").lower()
    caps: Dict[str, Any] = {
        "vision_enabled": False,
        "video_enabled": False,
        "thinking_enabled": False,
        "tool_calling_enabled": False,
        "image_token_cost": 256,
        "supported_reasoning_efforts": ["low", "medium", "high"],
        "default_reasoning_effort": None,
        "forced_context_size": None,
    }

    # 1. Description.yaml hints (highest priority — authors know their binding).
    if binding_name:
        for hint in _binding_capability_hints(b_type, binding_name):
            if not isinstance(hint, dict):
                continue
            patterns = hint.get("match") or hint.get("matches") or hint.get("contains") or []
            if isinstance(patterns, str):
                patterns = [patterns]
            if not any(str(p).lower() in name_lc for p in patterns if p):
                continue
            for key in (
                "vision_enabled", "video_enabled", "thinking_enabled",
                "tool_calling_enabled", "image_token_cost",
                "supported_reasoning_efforts",
                "default_reasoning_effort", "forced_context_size",
            ):
                if key in hint and hint[key] is not None:
                    caps[key] = hint[key]
            break

    # 2. Built-in family table.
    for patterns, inferred in _MODEL_FAMILY_HINTS:
        if any(p in name_lc for p in patterns):
            for key, value in inferred.items():
                # Do not overwrite a description.yaml-provided value.
                if caps.get(key) in (None, False, 256, ["low", "medium", "high"]):
                    caps[key] = value
            break

    # 2a. GENERIC multimodal-token safety net (after explicit families, so a
    # curated entry still wins). Vision capability has become the default for a
    # large class of model families and naming conventions evolve faster than
    # this table. Any model whose identifier carries a well-known multimodal
    # marker (`-vl`, `_vl`, `-vision`, `-omni`, `multimodal`, `4v`, `4.1v`, …)
    # is almost certainly vision-capable — treat it as such unless the family
    # table above explicitly claimed the model first.
    if not caps.get("vision_enabled"):
        _VL_TOKENS = (
            "-vl", "_vl", "vl-", "/vl", "-vision", "_vision", "vision-",
            "-omni", "_omni", "omni-", "multimodal", "multi-modal",
            "llava", "pixtral", "internvl", "minicpm-v", "cogvlm",
            "-4v", "_4v", "4.1v", "4v-", "-4.5v", "glm-4v", "gemma-3",
            "gemma3", "smolvlm", "qwen-vl",
        )
        if any(_tok in name_lc for _tok in _VL_TOKENS):
            caps["vision_enabled"] = True
            if caps.get("image_token_cost") in (None, 0, 256):
                caps["image_token_cost"] = 512

    # 2b. GENERIC video-capability safety net. Video input is standard on most
    # current multimodal families (Qwen-VL/Omni, Gemini, GLM-4V+, InternVL,
    # MiniCPM-V, VideoLLaMA, …) — any identifier that advertises video support
    # (either a `video`/`vid` token or an `omni` marker) is treated as
    # video-capable unless the family table above already claimed the model.
    if not caps.get("video_enabled"):
        _VIDEO_TOKENS = (
            "-video", "_video", "video-", "/video", "videollama",
            "llava-video", "llava-next-video", "video-llama",
            "video-chatgpt", "-vid", "_vid", "vid-", "/vid",
            "-omni", "_omni", "omni-", "gemini-1.5", "gemini-2",
            "qwen2.5-vl", "qwen2-vl", "qwen3-vl", "qwen3.5-vl", "qwen-vl",
            "glm-4v", "glm-4.1v", "glm-4.5v", "glm-4.6v", "glm-5v", "glm5v",
            "internvl", "minicpm-v", "minicpm-o",
        )
        if any(_tok in name_lc for _tok in _VIDEO_TOKENS):
            caps["video_enabled"] = True


    # 2b. Tool-calling inference (independent of the vision/thinking tables).
    if not caps.get("tool_calling_enabled"):
        caps["tool_calling_enabled"] = _infer_tool_calling(model_name)

    # 3. Context size (only when not already provided).
    if caps.get("forced_context_size") is None:
        ctx_map = _load_ctx_size_map()
        for known_name, size in ctx_map.items():
            if known_name in name_lc:
                caps["forced_context_size"] = size
                break
        if caps["forced_context_size"] is None:
            for marker, size in _MODEL_CTX_HINTS:
                if marker in name_lc:
                    caps["forced_context_size"] = size
                    break

    return caps


def _profile_alias_taken(b_type: str, alias: str, config_map: Dict[str, str]) -> bool:
    """True if a profile with this alias already exists for the modality."""
    prefix = f"{b_type.upper()}_PROFILES_{alias.upper()}_"
    return any(k.upper().startswith(prefix) for k in config_map)


def _unique_profile_alias(b_type: str, base: str, config_map: Dict[str, str]) -> str:
    """Returns a unique, sanitized profile alias (adds _2, _3, … on collision)."""
    sanitized = _sanitize_alias(base) or "profile"
    if not _profile_alias_taken(b_type, sanitized, config_map):
        return sanitized
    counter = 2
    while _profile_alias_taken(b_type, f"{sanitized}_{counter}", config_map):
        counter += 1
    return f"{sanitized}_{counter}"


def _autogenerate_profiles_for_binding(
    b_type: str,
    binding_alias: str,
    config_map: Dict[str, str],
) -> None:
    """Auto-creates one model profile per model exposed by a binding instance.

    Behaviour:
      * Skips profiles that already reference the same binding + model.
      * Populates each new profile with capability hints inferred from the
        model name (vision / video / thinking / image token cost / context).
      * Preserves an existing default profile; otherwise promotes the first
        generated profile so the modality keeps a default.
      * Idempotent: re-running after adding new models only adds the new ones.
    """
    MAX_PROFILES = 50

    binding_prefix = f"{b_type.upper()}_BINDINGS_{binding_alias.upper()}_"
    binding_name: Optional[str] = None
    for k, v in config_map.items():
        if k.upper() == f"{binding_prefix}BINDING_NAME":
            binding_name = v
            break
    if not binding_name:
        ASCIIColors.red(f"\n  ❌ Binding '{binding_alias}' has no BINDING_NAME.")
        return

    ASCIIColors.info(f"\n  🔎 Scanning models exposed by '{binding_name}' ({binding_alias})...")
    try:
        models = _fetch_available_models(b_type, binding_name, config_map, binding_alias) or []
    except Exception as exc:
        ASCIIColors.red(f"\n  ❌ Failed to list models: {exc}")
        return

    if not models:
        ASCIIColors.yellow("\n  ⚠️ The binding reported no models. Nothing to generate.")
        return

    models = sorted({m for m in models if isinstance(m, str) and m.strip()})
    if len(models) > MAX_PROFILES:
        ASCIIColors.warning(
            f"\n  ⚠️ {len(models)} models found; only the first {MAX_PROFILES} will be processed."
        )
        models = models[:MAX_PROFILES]

    # Index existing profiles by (binding_alias, model_name).
    existing_pairs: set = set()
    existing_default_alias: Optional[str] = None
    profile_prefix = f"{b_type.upper()}_PROFILES_"
    for k, v in config_map.items():
        ku = k.upper()
        if not ku.startswith(profile_prefix):
            continue
        if ku.endswith("_IS_DEFAULT") and str(v).strip().lower() in ("true", "1", "yes", "y", "on"):
            existing_default_alias = ku[len(profile_prefix):-len("_IS_DEFAULT")].lower()
        # We consolidate below using a single pass over per-alias keys.
    # Index existing profiles by (binding_alias, model_name). Matching is
    # normalised (case-insensitive, basename-only) so a hand-made profile that
    # references the SAME model is honoured and the auto-scanner never creates
    # a duplicate `MASTER_KOKORO_...` alongside an existing `MASTER` profile.
    def _model_norm(m: Any) -> str:
        return Path(str(m or "").strip()).name.lower()

    existing_aliases_by_pair: Dict[tuple, str] = {}
    for palias in _get_configured_aliases(b_type, config_map, "PROFILES"):
        p_prefix = f"{profile_prefix}{palias.upper()}_"
        p_binding_alias = None
        p_model = None
        for k, v in config_map.items():
            ku = k.upper()
            if not ku.startswith(p_prefix):
                continue
            if ku.endswith("_BINDING_ALIAS"):
                p_binding_alias = _sanitize_alias(v)
            elif ku.endswith("_MODEL_NAME"):
                p_model = v
        if p_binding_alias and p_model:
            pair = (p_binding_alias.lower(), _model_norm(p_model))
            existing_pairs.add(pair)
            existing_aliases_by_pair.setdefault(pair, palias.lower())

    _binding_norm = _sanitize_alias(binding_alias).lower()
    to_create = [m for m in models if (_binding_norm, _model_norm(m)) not in existing_pairs]
    covered = [m for m in models if (_binding_norm, _model_norm(m)) in existing_pairs]
    if covered:
        ASCIIColors.info(
            f"\n  ℹ️ {len(covered)} model(s) already covered by an existing profile "
            f"(not duplicated): " + ", ".join(sorted({existing_aliases_by_pair[(_binding_norm, _model_norm(m))] for m in covered})[:8])
        )
    if not to_create:
        ASCIIColors.info(
            f"\n  ℹ️ All {len(models)} model(s) already have profiles for binding '{binding_alias}'. Nothing to add."
        )
        return

    ASCIIColors.rich_print("\n[bold cyan]── Auto-Generate Model Profiles ──[/bold cyan]")
    ASCIIColors.rich_print(
        f"[dim]Binding: {binding_name} (alias '{binding_alias}')\n"
        f"Models found: {len(models)}  |  New profiles to create: {len(to_create)}[/dim]"
    )
    preview = ", ".join(to_create[:8]) + (" ..." if len(to_create) > 8 else "")
    ASCIIColors.rich_print(f"[dim]Will create profiles for: {preview}[/dim]")
    if not _safe_confirm(
        f"Create {len(to_create)} profile(s) with auto-inferred capabilities?",
        default=True,
    ):
        ASCIIColors.info("\n  ℹ️ Auto-generation cancelled. No changes were made.")
        return

    created_aliases: List[str] = []
    promote_first = existing_default_alias is None

    for model_name in to_create:
        caps = _infer_model_capabilities(model_name, b_type, binding_name)
        base = f"{binding_alias}_{model_name}"
        alias = _unique_profile_alias(b_type, base, config_map)
        prefix = f"{b_type.upper()}_PROFILES_{alias.upper()}_"

        config_map[prefix + "BINDING_ALIAS"] = _sanitize_alias(binding_alias)
        config_map[prefix + "MODEL_NAME"] = model_name
        # LLM-only capability keys; skipped for TTS/STT/TTI/... profiles.
        if b_type == "llm":
            config_map[prefix + "VISION_ENABLED"] = "true" if caps["vision_enabled"] else "false"
            config_map[prefix + "VIDEO_ENABLED"] = "true" if caps["video_enabled"] else "false"
            config_map[prefix + "THINKING_ENABLED"] = "true" if caps["thinking_enabled"] else "false"
            config_map[prefix + "TOOL_CALLING_ENABLED"] = "true" if caps["tool_calling_enabled"] else "false"
            config_map[prefix + "IMAGE_TOKEN_COST"] = str(int(caps["image_token_cost"]))
            efforts = caps.get("supported_reasoning_efforts") or ["low", "medium", "high"]
            config_map[prefix + "SUPPORTED_REASONING_EFFORTS"] = ", ".join(efforts)
            if caps.get("default_reasoning_effort"):
                config_map[prefix + "DEFAULT_REASONING_EFFORT"] = str(caps["default_reasoning_effort"]).lower()
            if caps.get("forced_context_size"):
                config_map[prefix + "FORCED_CONTEXT_SIZE"] = str(int(caps["forced_context_size"]))
        config_map[prefix + "IS_DEFAULT"] = "false"
        created_aliases.append(alias)

    if promote_first and created_aliases:
        # Promote only the first newly created profile; otherwise leave the
        # existing default untouched.
        config_map[f"{b_type.upper()}_PROFILES_{created_aliases[0].upper()}_IS_DEFAULT"] = "true"

    _enforce_single_default_profile(b_type, config_map)

    # 🧩 Backfill per-model parameters declared by the binding into every
    # newly created profile using the schema defaults. `ctx_size` in
    # particular is overridden by the *inferred* context of each model, so
    # spawner bindings (llama_cpp_server, ...) boot with a sensible per-model
    # context already in place. Everything else falls back to the declared
    # default so generated profiles are immediately runnable.
    schema = _get_model_profile_schema(b_type, binding_name)
    if schema:
        declared_by_name = {d["name"].lower(): d for d in schema}
        for model_name, alias in zip(to_create, created_aliases):
            p_prefix = f"{b_type.upper()}_PROFILES_{alias.upper()}_"
            inferred = _infer_model_capabilities(model_name, b_type, binding_name)
            for declared in schema:
                key_upper = declared["name"].upper()
                if (p_prefix + key_upper) in config_map:
                    continue
                value: Optional[Any] = None
                # Per-profile ctx_size: prefer the inferred context size when known.
                if declared["name"].lower() == "ctx_size" and inferred.get("forced_context_size"):
                    value = int(inferred["forced_context_size"])
                else:
                    value = declared.get("default")
                if value is None:
                    continue
                config_map[p_prefix + key_upper] = _format_env_value(value)
    # Avoid unused-variable lint when no schema is declared.
    _ = declared_by_name if schema else None

    ASCIIColors.green(
        f"\n  ✓ Created {len(created_aliases)} profile(s) for binding '{binding_alias}'."
        + (f" Default: {created_aliases[0]}" if promote_first and created_aliases else "")
    )
    for a in created_aliases[:5]:
        ASCIIColors.info(f"     • {a}")
    if len(created_aliases) > 5:
        ASCIIColors.info(f"     • … and {len(created_aliases) - 5} more")


def _reapply_inference_to_existing_profiles(
    b_type: str,
    binding_alias: str,
    config_map: Dict[str, str],
) -> None:
    """Re-runs capability inference on every profile of a binding instance and
    updates only the fields a user hasn't diverged from.

    "Diverged" means the current value no longer matches the previously
    inferred default for the model. In that case the value is preserved so a
    user who manually toggled tool-calling or bumped context size keeps their
    choice.

    Only fields formalised by inference are touched: ``VISION_ENABLED``,
    ``VIDEO_ENABLED``, ``THINKING_ENABLED``, ``TOOL_CALLING_ENABLED``,
    ``IMAGE_TOKEN_COST``, ``FORCED_CONTEXT_SIZE``, plus the binding-declared
    ``ctx_size`` (when the binding exposes it as a per-model parameter).
    """
    binding_prefix = f"{b_type.upper()}_BINDINGS_{binding_alias.upper()}_"
    binding_name: Optional[str] = None
    for k, v in config_map.items():
        if k.upper() == f"{binding_prefix}BINDING_NAME":
            binding_name = v
            break
    if not binding_name:
        ASCIIColors.red(f"\n  ❌ Binding '{binding_alias}' has no BINDING_NAME.")
        return

    schema = _get_model_profile_schema(b_type, binding_name)
    schema_names = {d["name"].lower() for d in schema}

    # Index profiles that belong to this binding instance, by (alias, model).
    targets: List[Tuple[str, str]] = []
    profile_prefix = f"{b_type.upper()}_PROFILES_"
    for p_alias in _get_configured_aliases(b_type, config_map, "PROFILES"):
        p_prefix = f"{profile_prefix}{p_alias.upper()}_"
        p_binding_alias = None
        p_model = None
        for k, v in config_map.items():
            ku = k.upper()
            if not ku.startswith(p_prefix):
                continue
            if ku.endswith("_BINDING_ALIAS"):
                p_binding_alias = _sanitize_alias(v)
            elif ku.endswith("_MODEL_NAME"):
                p_model = v
        if p_binding_alias == _sanitize_alias(binding_alias) and p_model:
            targets.append((p_alias, p_model))

    if not targets:
        ASCIIColors.info(
            f"\n  ℹ️ No profiles reference binding '{binding_alias}'. Nothing to re-infer."
        )
        return

    ASCIIColors.rich_print("\n[bold cyan]── Re-Scan & Apply Inference ──[/bold cyan]")
    ASCIIColors.rich_print(
        f"[dim]Binding: {binding_name} (alias '{binding_alias}')\n"
        f"Profiles to re-evaluate: {len(targets)}[/dim]"
    )
    if not _safe_confirm(
        f"Re-apply inference rules to {len(targets)} profile(s)? "
        f"Manual overrides will be preserved.",
        default=True,
    ):
        ASCIIColors.info("\n  ℹ️ Re-inference cancelled. No changes were made.")
        return

    # Shared framework defaults used to detect "still untouched" values.
    # A field whose current value matches one of these (case-insensitively)
    # has not been tuned by the user and may be refreshed by (re-)inference.
    _FRAMEWORK_DEFAULTS: Dict[str, str] = {
        "VISION_ENABLED": "false",
        "VIDEO_ENABLED": "false",
        "THINKING_ENABLED": "false",
        "TOOL_CALLING_ENABLED": "false",
        "IMAGE_TOKEN_COST": "256",
    }

    def _coerce_compare(value: Any) -> str:
        """Normalizes a scalar for equality comparison (bool/int vs str)."""
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value).strip().lower()

    updated_count = 0
    changed_fields = 0
    for p_alias, model_name in targets:
        caps = _infer_model_capabilities(model_name, b_type, binding_name)
        p_prefix = f"{profile_prefix}{p_alias.upper()}_"

        # 🔍 Profile-level user-tuning detection.
        #
        # The re-apply action must accomplish BOTH:
        #   * preserved behaviour for a profile the user has manually tuned,
        #   * refresh capability for profiles that still carry (possibly
        #     stale) framework defaults from an earlier run.
        #
        # These two states are indistinguishable field-by-field — a user
        # who sets TOOL_CALLING_ENABLED=false looks identical to one who
        # never touched it. The reliable signal is *whether ANY field
        # diverges from what (re-)inference would produce*. A single clear
        # divergence (e.g. a hand-tuned CTX_SIZE of 65536 where inference
        # would say 32768) tells us the profile is user-curated; in that
        # case we preserve every existing value and only fill blank fields.
        # Otherwise the profile is considered untouched, so fields still at
        # framework defaults get refreshed.
        user_tuned = False
        inferred_ctx = caps.get("forced_context_size")
        for key, default_val in _FRAMEWORK_DEFAULTS.items():
            current = config_map.get(p_prefix + key)
            if current is None or str(current).strip() == "":
                continue
            if _coerce_compare(current) != _coerce_compare(default_val):
                user_tuned = True
                break
        if not user_tuned and inferred_ctx:
            for ctx_key in ("FORCED_CONTEXT_SIZE", "CTX_SIZE"):
                current_ctx = config_map.get(p_prefix + ctx_key)
                if current_ctx is None or str(current_ctx).strip() == "":
                    continue
                if _coerce_compare(current_ctx) != str(int(inferred_ctx)):
                    user_tuned = True
                    break

        def _maybe_update(key: str, new_value: str, framework_default: Optional[str]) -> None:
            """Fill blanks always; overwrite equal-to-default values only when
            the profile is *not* user-tuned; otherwise preserve existing."""
            nonlocal changed_fields
            full = p_prefix + key
            current = config_map.get(full)
            if current is None or str(current).strip() == "":
                if new_value == "":
                    return
                config_map[full] = str(new_value)
                changed_fields += 1
                return
            if user_tuned:
                return  # profile is user-curated → preserve all present values
            if framework_default is not None and _coerce_compare(current) != _coerce_compare(framework_default):
                return  # user diverged on this specific field → preserve
            if str(current) != str(new_value):
                config_map[full] = str(new_value)
                changed_fields += 1

        # Track whether anything actually changed for this profile: compare
        # a snapshot before vs after the _maybe_update calls.
        snapshot = {k: v for k, v in config_map.items() if k.startswith(p_prefix)}

        # LLM-only capability keys (skipped for TTS/STT/TTI/... profiles).
        if b_type == "llm":
            _maybe_update("VISION_ENABLED", "true" if caps["vision_enabled"] else "false", "false")
            _maybe_update("VIDEO_ENABLED", "true" if caps["video_enabled"] else "false", "false")
            _maybe_update("THINKING_ENABLED", "true" if caps["thinking_enabled"] else "false", "false")
            _maybe_update("TOOL_CALLING_ENABLED", "true" if caps["tool_calling_enabled"] else "false", "false")
            _maybe_update("IMAGE_TOKEN_COST", str(int(caps["image_token_cost"])), "256")
        if b_type == "llm":
            if caps.get("forced_context_size"):
                _maybe_update(
                    "FORCED_CONTEXT_SIZE",
                    str(int(caps["forced_context_size"])),
                    None,
                )
            if "ctx_size" in schema_names and caps.get("forced_context_size"):
                _maybe_update(
                    "CTX_SIZE",
                    str(int(caps["forced_context_size"])),
                    None,
                )

        post_snapshot = {k: v for k, v in config_map.items() if k.startswith(p_prefix)}
        if post_snapshot != snapshot:
            updated_count += 1

    if updated_count:
        ASCIIColors.green(
            f"\n  ✓ Updated {updated_count} profile(s) ({changed_fields} field change(s))."
        )
    else:
        ASCIIColors.info(
            "\n  ℹ️ No changes needed — all profiles already match the inferred defaults."
        )

def _edit_data_folder(config_map: Dict[str, str]) -> None:
    """Prompt for the client-wide data folder and persist it in the map.

    Stored as the top-level env key ``LOLLMS_DATA_FOLDER`` which the serializer
    writes back as ``lollms_data_folder`` in the YAML root. Empty input clears
    the override so the shared default (``~/.lollms/data``, or
    ``$LOLLMS_DATA_FOLDER`` when set) is used.
    """
    try:
        from lollms_client.lollms_paths import get_data_folder
        default_folder = str(get_data_folder())
    except Exception:
        default_folder = str((Path.home() / ".lollms" / "data").resolve())

    current = config_map.get("LOLLMS_DATA_FOLDER", "")
    ASCIIColors.rich_print("\n[bold cyan]── Client Data Folder ──[/bold cyan]")
    ASCIIColors.rich_print(
        "[dim]Root folder forwarded to every binding for models, caches, venvs, DBs.\n"
        "Leave blank to use the shared default (~/.lollms/data, or $LOLLMS_DATA_FOLDER).[/dim]"
    )
    new_val = _safe_input_or_back("Enter data folder path", current or default_folder)
    if new_val is None:
        return

    cleaned = new_val.strip()
    if not cleaned:
        config_map.pop("LOLLMS_DATA_FOLDER", None)
        ASCIIColors.green("\n  ✓ Cleared override. Shared default data folder will be used.")
        return

    try:
        resolved = Path(cleaned).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        ASCIIColors.red(f"\n  ❌ Cannot use folder '{cleaned}': {exc}")
        return

    config_map["LOLLMS_DATA_FOLDER"] = str(resolved)
    ASCIIColors.green(f"\n  ✓ Data folder set to: {resolved}")


def _export_config_to_file(config_map: Dict[str, str]) -> Optional[str]:
    """Exports the full live configuration to a portable YAML file.

    Designed for migrating / sharing an entire setup between machines: the
    resulting file restores bindings, profiles, and the data folder, after which
    the import flow can reinstall bindings and download pending models.

    Secrets (API keys, tokens, passwords, credentials) are STRIPPED by default.
    The user is asked explicitly whether to include them; only an affirmative
    answer keeps them in the file.

    Returns ``_BACK_VALUE`` on a successful write so the menu is re-rendered
    (keeps the wizard loop consistent), ``None`` on cancel or error.
    """
    if not yaml:
        ASCIIColors.red("\n  ❌ PyYAML is required to export configuration files.")
        return None

    ASCIIColors.rich_print("\n[bold cyan]── Export Configuration File ──[/bold cyan]")
    ASCIIColors.rich_print(
        "[dim]Save the current configuration to a portable YAML file that can be\n"
        "imported on another PC to reconfigure the whole setup.[/dim]"
    )
    if not config_map:
        ASCIIColors.yellow("\n  ⚠️ No configuration is currently loaded. Nothing to export.")
        return None

    default_name = "lollms_config_export.yaml"
    raw_path = _safe_input_or_back(
        "Path to write the exported YAML file", default_name
    )
    if raw_path is None:
        return None
    cleaned = (raw_path or "").strip() or default_name

    try:
        target = Path(cleaned).expanduser()
        if target.suffix.lower() not in (".yaml", ".yml"):
            target = target.with_suffix(".yaml")
        target = target.resolve()
    except (OSError, ValueError) as exc:
        ASCIIColors.red(f"\n  ❌ Invalid path '{cleaned}': {exc}")
        return None

    # Secret scrubbing — default SAFE (exclude secrets).
    filtered_map, secret_keys = _strip_secret_keys(config_map)
    include_secrets = False
    if secret_keys:
        ASCIIColors.warning(
            f"\n  🔒 {len(secret_keys)} secret value(s) detected (API keys, tokens, "
            f"credentials)."
        )
        include_secrets = _safe_confirm(
            "Include these secrets in the exported file? "
            "(choose No for a safe, shareable export)",
            default=False,
        )

    export_map = config_map if include_secrets else filtered_map

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        yaml_data = _serialize_config_map_to_yaml(export_map)
        with open(target, "w", encoding="utf-8") as f:
            yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
    except Exception as exc:
        ASCIIColors.red(f"\n  ❌ Failed to write export file: {exc}")
        return None

    secret_note = (
        "including secrets" if include_secrets
        else f"secrets excluded ({len(secret_keys)})"
    )
    ASCIIColors.green(
        f"\n  ✓ Configuration exported to: {target}\n"
        f"    ({len(export_map)} keys written; {secret_note})"
    )
    if not include_secrets and secret_keys:
        ASCIIColors.info(
            "    ℹ️ Secret values were left out. Re-enter API keys after importing "
            "on the other machine."
        )
    return _BACK_VALUE


# Binding methods (in priority order) that download/install a missing model.
_PENDING_MODEL_INSTALL_METHODS = (
    "pull_model",
    "download_model",
    "install_model",
    "download_from_zoo",
    "install_zoo_model",
)


def _reinstall_pending_models(config_map: Dict[str, str]) -> None:
    """Reinstalls/downloads models referenced by profiles that are not yet
    present locally — used after importing a config on a new machine.

    For each configured modality, each profile's binding is instantiated and
    the model is checked against the binding's installed list. When the model
    is missing and the binding exposes a recognized install/download method, it
    is invoked to fetch the model. Best-effort: every failure is reported and
    never raised, so a single bad profile cannot halt the whole restore.
    """
    modalities = ("llm", "tti", "tts", "stt", "ttm", "ttv", "secrets")

    # Collect (modality, profile_alias, binding_alias, binding_name, model_name).
    pending: List[Tuple[str, str, str, str, str]] = []
    for b_type in modalities:
        profile_prefix = f"{b_type.upper()}_PROFILES_"
        for p_alias in _get_configured_aliases(b_type, config_map, "PROFILES"):
            p_prefix = f"{profile_prefix}{p_alias.upper()}_"
            binding_alias = None
            model_name = None
            for k, v in config_map.items():
                ku = k.upper()
                if not ku.startswith(p_prefix):
                    continue
                if ku.endswith("_BINDING_ALIAS"):
                    binding_alias = _sanitize_alias(v)
                elif ku.endswith("_MODEL_NAME"):
                    model_name = str(v).strip()
                elif ku.endswith("_INSTANCE_NAME") and not model_name:
                    model_name = str(v).strip()
            if not binding_alias or not model_name:
                continue
            b_name_key = (
                f"{b_type.upper()}_BINDINGS_{binding_alias.upper()}_BINDING_NAME"
            )
            binding_name = config_map.get(b_name_key)
            if not binding_name:
                continue
            pending.append((b_type, p_alias, binding_alias, binding_name, model_name))

    if not pending:
        ASCIIColors.info("\n  ℹ️ No model profiles to check for pending downloads.")
        return

    if not _safe_confirm(
        f"Check {len(pending)} profile(s) and download any missing models now?",
        default=True,
    ):
        ASCIIColors.info("\n  ℹ️ Skipped model download check.")
        return

    ASCIIColors.rich_print("\n[bold cyan]── Reinstall Pending Models ──[/bold cyan]")
    downloaded = 0
    skipped = 0
    failed = 0
    for b_type, p_alias, binding_alias, binding_name, model_name in pending:
        label = f"{b_type.upper()}:{p_alias} ({binding_name} → {model_name})"
        try:
            binding_obj = _build_client_from_binding_alias(
                b_type, binding_alias, binding_name, config_map
            )
        except Exception as exc:
            ASCIIColors.warning(f"  ⚠ {label}: cannot instantiate binding — {exc}")
            failed += 1
            continue

        # Determine whether the model is already installed.
        installed: List[str] = []
        try:
            if hasattr(binding_obj, "list_models"):
                installed = [
                    str(_extract_model_name(m))
                    for m in (binding_obj.list_models() or [])
                    if _extract_model_name(m)
                ]
        except Exception:
            installed = []
        if model_name in installed:
            skipped += 1
            continue

        # Find a recognized install/download method on the binding.
        method = None
        method_name = ""
        for candidate in _PENDING_MODEL_INSTALL_METHODS:
            fn = getattr(binding_obj, candidate, None)
            if callable(fn):
                method = fn
                method_name = candidate
                break
        if method is None:
            ASCIIColors.info(f"  ↷ {label}: no install method; skipped.")
            skipped += 1
            continue

        ASCIIColors.info(f"  ⏳ {label}: downloading via '{method_name}' …")
        try:
            result = method(model_name=model_name)
            ok = True
            if isinstance(result, dict):
                ok = bool(result.get("status", result.get("success", True)))
            if ok:
                downloaded += 1
                ASCIIColors.success(f"  ✓ {label}: downloaded.")
            else:
                failed += 1
                ASCIIColors.error(f"  ❌ {label}: download failed.")
        except Exception as exc:
            failed += 1
            ASCIIColors.warning(f"  ⚠ {label}: download error — {exc}")

    ASCIIColors.green(
        f"\n  ✓ Model reinstall pass complete: {downloaded} downloaded, "
        f"{skipped} already present/skipped, {failed} failed."
    )


def _import_config_from_file(config_map: Dict[str, str]) -> Optional[str]:
    """Imports an existing YAML configuration and merges it into the live map.

    Use case: users migrating from another machine, a colleague's shared
    config, an exported wizard file, or an app-specific config. The imported
    flat env-keys are merged into the in-memory ``config_map`` — nothing is
    written to disk here; the standard Save/Save & Exit flow handles that.

    After a successful merge the user is offered to (a) persist the imported
    configuration to disk and (b) reinstall bindings and download any models
    referenced by the imported profiles that are not yet installed locally.

    Returns:
        ``_BACK_VALUE`` when the merge succeeded, so the caller closes the
        current menu and re-renders it against the updated ``config_map``
        (the menu's entries are computed at build time — an in-place mutation
        without a rebuild would leave the UI stale). ``None`` on cancel/error
        so the menu keeps showing and the user can retry.
    """
    if not yaml:
        ASCIIColors.red("\n  ❌ PyYAML is required to import configuration files.")
        return None

    ASCIIColors.rich_print("\n[bold cyan]── Import Configuration File ──[/bold cyan]")
    ASCIIColors.rich_print(
        "[dim]Load a YAML configuration and merge it into the current session.\n"
        "Nothing is written to disk until you Save.[/dim]"
    )
    raw_path = _safe_input_or_back("Path to YAML file to import", "")
    if raw_path is None:
        return None
    cleaned = raw_path.strip()
    if not cleaned:
        ASCIIColors.yellow("\n  ⚠️ No path provided. Import cancelled.")
        return None

    try:
        src = Path(cleaned).expanduser().resolve()
    except (OSError, ValueError) as exc:
        ASCIIColors.red(f"\n  ❌ Invalid path '{cleaned}': {exc}")
        return None

    if not src.is_file():
        ASCIIColors.red(f"\n  ❌ File not found: {src}")
        return None
    if src.suffix.lower() not in (".yaml", ".yml"):
        ASCIIColors.red(f"\n  ❌ Only .yaml/.yml files can be imported (got '{src.suffix}').")
        return None

    try:
        data = load_yaml_file(src)
    except Exception as exc:
        ASCIIColors.red(f"\n  ❌ Failed to parse '{src}': {exc}")
        return None
    if not isinstance(data, dict):
        ASCIIColors.red(f"\n  ❌ Expected a YAML mapping at the top level, got {type(data).__name__}.")
        return None

    try:
        flat = _flatten_dict_to_env(data)
    except Exception as exc:
        ASCIIColors.red(f"\n  ❌ Failed to flatten configuration: {exc}")
        return None

    merged = 0
    for key, value in flat.items():
        if value is None or (isinstance(value, str) and value.strip() == ""):
            continue
        config_map[key] = value
        merged += 1

    ASCIIColors.green(
        f"\n  ✓ Imported {merged} entries from {src.name}. "
        f"Active config now has {len(config_map)} keys total."
    )

    # Offer to persist the imported configuration so it survives a restart.
    if _safe_confirm(
        "Save the imported configuration to disk now?",
        default=True,
    ):
        _save_and_validate(config_map)

    # Offer to reinstall bindings / download models referenced by the imported
    # profiles that are not yet present on this machine.
    if _safe_confirm(
        "Reinstall bindings and download any pending (missing) models now?",
        default=True,
    ):
        _reinstall_pending_models(config_map)

    # Signal to the outer wizard loop that the live map changed and the menu
    # must be rebuilt so imported bindings/profiles/defaults become visible.
    return _BACK_VALUE


def _change_config_file_path() -> Optional[str]:
    """Changes the active configuration file path globally via env var.

    Persists ``LOLLMS_CONFIG_FILE`` at user scope using
    ``lollms_paths.set_env_var_permanently`` so every future Python session
    inherits the new path without editing the app. The current session also
    picks it up immediately via ``os.environ``. Offers a reset-to-default
    option that removes the env var.

    Returns:
        ``_BACK_VALUE`` when the env var was successfully changed (or cleared),
        so the caller closes the current menu and re-renders it — the header
        banner and any subsequent "save to" labels pick up the new path.
        ``None`` on cancel/error.
    """
    try:
        from lollms_client.lollms_paths import (
            ENV_CONFIG_FILE,
            get_config_file,
            set_env_var_permanently,
            unset_env_var_permanently,
        )
    except Exception as exc:
        ASCIIColors.red(f"\n  ❌ Cannot access path policy: {exc}")
        return None

    current = str(get_config_file())
    ASCIIColors.rich_print("\n[bold cyan]── Change Config File Path ──[/bold cyan]")
    ASCIIColors.rich_print(
        f"[dim]Current active config: {current}[/dim]\n"
        "[dim]Persists the location as a user-scope env var (LOLLMS_CONFIG_FILE) so all\n"
        "future sessions use it. Leave blank for default (~/.lollms/config.yaml).[/dim]"
    )
    new_val = _safe_input_or_back("Enter new config file path (blank = reset to default)", current)
    if new_val is None:
        return None

    cleaned = new_val.strip()
    if not cleaned:
        result = unset_env_var_permanently(ENV_CONFIG_FILE)
        if result.get("ok"):
            ASCIIColors.green(f"\n  ✓ Cleared LOLLMS_CONFIG_FILE override.")
            ASCIIColors.info(f"  {result.get('message', '')}")
            return _BACK_VALUE
        ASCIIColors.red(f"\n  ❌ {result.get('message', 'Failed to unset env var.')}")
        return None

    try:
        resolved = Path(cleaned).expanduser().resolve()
    except (OSError, ValueError) as exc:
        ASCIIColors.red(f"\n  ❌ Invalid path '{cleaned}': {exc}")
        return None

    if resolved.suffix.lower() not in (".yaml", ".yml"):
        ASCIIColors.red(
            f"\n  ❌ Configuration file must use .yaml or .yml (got '{resolved.suffix}')."
        )
        return None

    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        ASCIIColors.red(f"\n  ❌ Cannot create parent folder for '{resolved}': {exc}")
        return None

    result = set_env_var_permanently(ENV_CONFIG_FILE, str(resolved))
    if result.get("ok"):
        ASCIIColors.green(f"\n  ✓ Config file path set to: {resolved}")
        persisted_to = result.get("persisted_to") or []
        if persisted_to:
            ASCIIColors.info(f"  Persisted at user scope in: {', '.join(persisted_to)}")
        ASCIIColors.info(
            "  Note: already-open terminals/editors may need a restart to see the new value."
        )
        return _BACK_VALUE
    ASCIIColors.yellow(f"\n  ⚠️ {result.get('message', 'Persistence failed.')}")
    ASCIIColors.info("  The current session still uses the new path via os.environ.")
    # Even on persistence failure the session-level change took effect via
    # os.environ; rebuild so the banner reflects the new active path.
    return _BACK_VALUE


def _modality_menu(b_type: str, config_map: Dict[str, str]):
    if b_type == "connection":
        _connection_modality_menu(config_map)
        return

    while True:
        menu = Menu(f"{b_type.upper()} Configuration", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro(f"Configure {b_type.upper()} Bindings and Profiles.")
        menu.add_choice(f"🔌 Configure {b_type.upper()} Bindings", value=lambda: _bindings_menu(b_type, config_map))
        menu.add_choice(f"📋 Configure {b_type.upper()} Profiles", value=lambda: _profiles_menu(b_type, config_map))
        menu.add_choice("↩ Back", value=_BACK_VALUE)
        selection = menu.run()
        if _is_back_choice(selection):
            break
        if callable(selection):
            selection()


def _connection_modality_menu(config_map: Dict[str, str]):
    """Specialized modality menu for CONNECTION bindings (uses instance_name, not model_name)."""
    while True:
        menu = Menu("CONNECTION Configuration", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro(
            "Configure Connection Bindings (Discord, Telegram, Slack, Webhook, etc.) "
            "and Instance Profiles (which channel to send to)."
        )
        menu.add_choice("🔗 Add Connection Binding", value=lambda: _add_connection_binding_flow(config_map))
        menu.add_choice("📱 Add Instance Profile (Channel)", value=lambda: _add_connection_profile_flow(config_map))
        menu.add_choice("✏️ Edit Existing", value=lambda: _connection_edit_menu(config_map))
        menu.add_choice("↩ Back", value=_BACK_VALUE)

        existing = _get_configured_aliases("connection", config_map, "BINDINGS")
        existing_profiles = _get_configured_aliases("connection", config_map, "PROFILES")
        if existing:
            ASCIIColors.info(f"\n  Configured bindings: {', '.join(existing)}")
        if existing_profiles:
            ASCIIColors.info(f"  Configured profiles: {', '.join(existing_profiles)}")

        selection = menu.run()
        if _is_back_choice(selection):
            break
        if callable(selection):
            selection()


def _add_connection_binding_flow(config_map: Dict[str, str]):
    """Add a new connection binding (e.g., generic_webhook) with an alias."""
    conn_bindings = _list_connection_bindings()
    if not conn_bindings:
        ASCIIColors.warning("No connection bindings available. Check connection_bindings/ directory.")
        return

    selected = _safe_select("Select a connection binding:", conn_bindings)
    if not selected:
        return

    existing = _get_configured_aliases("connection", config_map, "BINDINGS")
    raw_alias = _safe_input_or_back("Enter an alias for this connection (e.g., 'slack-main', 'discord-ops')", "main")
    if raw_alias is None:
        ASCIIColors.yellow("\n  ⚠️ Connection binding creation cancelled.")
        return
    if not raw_alias.strip():
        alias = _generate_unique_alias("main", existing)
        ASCIIColors.info(f"  ℹ️ Auto-named binding: {alias}")
    else:
        alias = _generate_unique_alias(raw_alias, existing)
        if alias != _sanitize_alias(raw_alias):
            ASCIIColors.info(f"  ℹ️ Name collision resolved: {alias}")
    if not alias:
        return

    _configure_connection_binding_instance(selected, alias, config_map)


def _configure_connection_binding_instance(b_name: str, alias: str, config_map: Dict[str, str]):
    """Configure a specific connection binding's global parameters."""
    prefix = f"CONNECTION_BINDINGS_{alias}_"
    config_map[prefix + "BINDING_NAME"] = b_name
    ASCIIColors.green(f"\n  ✓ Selected CONNECTION binding: {b_name} (Alias: {alias})")

    # Try to load description.yaml for the binding
    desc = _get_connection_binding_description(b_name)
    if desc:
        params = desc.get("global_input_parameters", [])
        for p in params:
            pname = p.get("name", "")
            if not pname:
                continue
            val = _prompt_param(pname, p.get("description", ""), p.get("type", "str"), p.get("mandatory", False), p.get("default"))
            if val is _BACK_SENTINEL:
                ASCIIColors.yellow("\n  ⚠️ Connection binding configuration cancelled. Rolling back partial keys.")
                for k in [k for k in config_map if k.startswith(prefix)]:
                    del config_map[k]
                return
            config_map[prefix + pname.upper()] = _format_env_value(val)
    else:
        # Fallback: prompt for standard connection params
        ASCIIColors.yellow("\n  No description.yaml found. Using standard connection parameters.\n")
        host_val = _prompt_param("host_address", "Platform API base URL or webhook endpoint", "str", False, "")
        if host_val is _BACK_SENTINEL:
            ASCIIColors.yellow("\n  ⚠️ Connection binding configuration cancelled. Rolling back partial keys.")
            for k in [k for k in config_map if k.startswith(prefix)]:
                del config_map[k]
            return
        if host_val:
            config_map[prefix + "HOST_ADDRESS"] = _format_env_value(host_val)
        key_val = _prompt_param("service_key", "API key, bot token, or webhook URL (includes credentials)", "str", False, "")
        if key_val is _BACK_SENTINEL:
            ASCIIColors.yellow("\n  ⚠️ Connection binding configuration cancelled. Rolling back partial keys.")
            for k in [k for k in config_map if k.startswith(prefix)]:
                del config_map[k]
            return
        if key_val:
            config_map[prefix + "SERVICE_KEY"] = _format_env_value(key_val)
        timeout_val = _prompt_param("timeout", "HTTP timeout in seconds", "int", False, 30)
        if timeout_val is _BACK_SENTINEL:
            ASCIIColors.yellow("\n  ⚠️ Connection binding configuration cancelled. Rolling back partial keys.")
            for k in [k for k in config_map if k.startswith(prefix)]:
                del config_map[k]
            return
        config_map[prefix + "TIMEOUT"] = _format_env_value(timeout_val)


def _get_connection_binding_description(b_name: str) -> Optional[Dict[str, Any]]:
    """Load description.yaml for a specific connection binding."""
    try:
        from lollms_client.lollms_connection_binding import LollmsConnectionBindingManager
        bindings_dir = Path(LollmsConnectionBindingManager.__init__.__code__.co_filename).parent / "connection_bindings" / b_name
        desc_file = bindings_dir / "description.yaml"
        if desc_file.exists():
            import yaml
            with open(desc_file, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
    except Exception:
        pass
    return None


def _add_connection_profile_flow(config_map: Dict[str, str]):
    """Add a new instance profile (channel/conversation) for a connection binding."""
    connection_bindings = _get_configured_aliases("connection", config_map, "BINDINGS")
    if not connection_bindings:
        ASCIIColors.warning("No connection bindings configured yet. Add a binding first.")
        return

    selected_binding = _safe_select("Select connection binding:", connection_bindings)
    if not selected_binding:
        return

    existing = _get_configured_aliases("connection", config_map, "PROFILES")
    raw_alias = _safe_input_or_back(
        "Enter alias for this instance/channel (e.g., 'general', 'alerts', 'support')",
        "general"
    )
    if raw_alias is None:
        ASCIIColors.yellow("\n  ⚠️ Connection profile creation cancelled.")
        return
    if not raw_alias.strip():
        alias = _generate_unique_alias("general", existing)
        ASCIIColors.info(f"  ℹ️ Auto-named profile: {alias}")
    else:
        alias = _generate_unique_alias(raw_alias, existing)
        if alias != _sanitize_alias(raw_alias):
            ASCIIColors.info(f"  ℹ️ Name collision resolved: {alias}")
    if not alias:
        return

    _configure_connection_profile_instance(selected_binding, alias, config_map)


def _configure_connection_profile_instance(binding_alias: str, instance_alias: str, config_map: Dict[str, str]):
    """Configure a connection instance profile (which channel/conversation to target)."""
    prefix = f"CONNECTION_PROFILES_{instance_alias}_"
    config_map[prefix + "BINDING_ALIAS"] = binding_alias

    # Prompt for instance_name (channel name/chat ID)
    instance_name = _safe_input(
        "Enter the channel name or conversation ID "
        "(e.g., '#general', 'my-group-chat', or a numeric chat_id)",
        "general"
    )
    if not instance_name.strip():
        ASCIIColors.warning("Instance name is required. Skipping profile creation.")
        return
    config_map[prefix + "INSTANCE_NAME"] = instance_name.strip()

    if _safe_confirm(f"Make '{instance_alias}' the default instance profile?", default=(instance_alias == "general")):
        config_map[prefix + "IS_DEFAULT"] = "true"
        _enforce_single_default_profile("connection", config_map)
    else:
        config_map[prefix + "IS_DEFAULT"] = "false"
        _enforce_single_default_profile("connection", config_map)

    ASCIIColors.green(f"\n  ✓ Saved connection instance profile: {instance_alias} (→ {binding_alias}:{instance_name})")


def _connection_edit_menu(config_map: Dict[str, str]):
    """Edit an existing connection binding or instance profile."""
    bindings = _get_configured_aliases("connection", config_map, "BINDINGS")
    profiles = _get_configured_aliases("connection", config_map, "PROFILES")

    all_choices = []
    for b in bindings:
        all_choices.append(f"Binding: {b}")
        all_choices.append(f"Rename Binding Instance: {b}")
    for p in profiles:
        all_choices.append(f"Profile: {p}")
        all_choices.append(f"Rename Profile Instance: {p}")

    if not all_choices:
        ASCIIColors.warning("No connection bindings or profiles to edit.")
        return

    selected = _safe_select("Select what to edit:", all_choices)
    if not selected:
        return

    if selected.startswith("Binding:"):
        alias = selected.split(": ", 1)[1].strip()
        _edit_keys_menu("connection", "BINDINGS", alias, config_map)
    elif selected.startswith("Profile:"):
        alias = selected.split(": ", 1)[1].strip()
        _edit_keys_menu("connection", "PROFILES", alias, config_map)
    elif selected.startswith("Rename Binding Instance:"):
        alias = selected.split(": ", 1)[1].strip()
        _rename_entry("connection", "BINDINGS", alias, config_map)
    elif selected.startswith("Rename Profile Instance:"):
        alias = selected.split(": ", 1)[1].strip()
        _rename_entry("connection", "PROFILES", alias, config_map)


def _connection_delete_menu(config_map: Dict[str, str]):
    """Delete an existing connection binding or instance profile."""
    bindings = _get_configured_aliases("connection", config_map, "BINDINGS")
    profiles = _get_configured_aliases("connection", config_map, "PROFILES")

    all_choices = []
    for b in bindings:
        all_choices.append(f"Binding: {b}")
    for p in profiles:
        all_choices.append(f"Profile: {p}")

    if not all_choices:
        ASCIIColors.warning("No connection bindings or profiles to delete.")
        return

    selected = _safe_select("Select what to delete:", all_choices)
    if not selected:
        return

    if selected.startswith("Binding:"):
        alias = selected.split(": ", 1)[1].strip()
        _delete_entry("connection", "BINDINGS", alias, config_map)
    elif selected.startswith("Profile:"):
        alias = selected.split(": ", 1)[1].strip()
        _delete_entry("connection", "PROFILES", alias, config_map)




def _show_tool_registry(persona) -> None:
    """Discovers and lists available tools on the personality."""
    from lollms_client.lollms_personality.lollms_personality import LollmsPersonality
    active = persona._discover_tools(None, None) if isinstance(persona, LollmsPersonality) else {}
    print("\n🔧 Available Tools:")
    for t_name, t_spec in active.items():
        params = t_spec.get("parameters", [])
        param_str = ", ".join(p["name"] for p in params)
        print(f"   🛠️  {t_name}({param_str})")
        print(f"      {t_spec.get('description', '')[:80]}")

def build_client_with_connection() -> "LollmsClient":
    """
    Builds a LollmsClient with both LLM and CONNECTION profiles.
    Resolution order:
      1. Try get_client_from_env with create_connection=True (uses saved wizard config).
      2. If no connection profiles found, fall back to interactive webhook prompt.
    """
    from lollms_client import LollmsClient
    from lollms_client.lollms_config_cli_env import get_client_from_env

    ASCIIColors.info("🔧 Resolving LLM + Connection configuration...")

    # First attempt: Load everything from saved config (including CONNECTION profiles)
    try:
        full_client = get_client_from_env(
            create_llm=True,
            create_connection=True,
            run_wizard_if_fail=True,
        )
        if full_client.connection:
            ASCIIColors.success("✅ Connection loaded from saved configuration.")
            return full_client
    except Exception as e:
        ASCIIColors.warning(f"Full-config load (with connection) failed: {e}")
        ASCIIColors.info("Falling back to LLM-only load + interactive webhook setup...")

    # Second attempt: LLM only, then prompt for webhook
    try:
        llm_client = get_client_from_env(
            create_llm=True,
            run_wizard_if_fail=True,
        )
    except Exception as e:
        ASCIIColors.error(f"LLM config failed: {e}")
        sys.exit(1)

    active_binding = getattr(llm_client.llm, 'binding_name', '?')
    active_model = getattr(llm_client.llm, 'model_name', '?')
    ASCIIColors.success(f"✅ LLM ready: {active_binding} / {active_model}")

    # ── Interactive Connection Setup ──────────────────────────────────
    webhook_url = os.getenv("LOLLMS_WEBHOOK_URL", "").strip()

    if not webhook_url:
        print()
        ASCIIColors.info("No webhook URL found in LOLLMS_WEBHOOK_URL env var.")
        ASCIIColors.info("You can also create one via the wizard: python -m lollms_client.lollms_config_cli_env")
        ASCIIColors.info("  - Slack:  https://hooks.slack.com/services/T.../B.../XXX")
        ASCIIColors.info("  - Discord: (Server Settings → Integrations → Webhooks)")
        ASCIIColors.info("  - Test:   https://webhook.site")
        webhook_url = input("\n  Enter webhook URL (or press Enter to skip): ").strip()

    # Re-create the client with connection profiles injected
    conn_binding_profiles: Dict[str, Any] = {}
    conn_model_profiles: Dict[str, Any] = {}

    if webhook_url:
        ASCIIColors.info(f"📡 Using webhook: {webhook_url[:70]}...")
        conn_binding_profiles = {
            "webhook-main": {
                "binding_name": "generic_webhook",
                "binding_config": {
                    "service_key": webhook_url,
                    "timeout": 30,
                },
                "is_default": True,
            }
        }

        conn_model_profiles = {
            "webhook-default": {
                "binding_profile_name": "webhook-main",
                "model_name": "default",
                "is_default": True,
            },
            "webhook-alerts": {
                "binding_profile_name": "webhook-main",
                "model_name": "alerts",
                "is_default": False,
            },
        }

    client = LollmsClient(
        llm_binding_name=active_binding or "ollama",
        llm_binding_config={
            "model_name": active_model,
        },
        user_name="You",
        ai_name="Assistant",
        connection_binding_profiles=conn_binding_profiles if conn_binding_profiles else None,
        connection_model_profiles=conn_model_profiles if conn_model_profiles else None,
        debug=True,
    )

    return client

def _deduplicate_binding_keys(config_map: Dict[str, str]) -> None:
    """
    Removes duplicate keys in config_map that differ only by case (e.g., VERIFY_SSL_CERTIFICATE vs verify_ssl_certificate).
    Prefers the UPPERCASE version as the canonical key.
    """
    upper_map = {}
    for k in config_map.keys():
        k_upper = k.upper()
        if k_upper not in upper_map:
            upper_map[k_upper] = k
        else:
            # If we already have a key with this upper name, check if the current one is UPPERCASE
            existing_key = upper_map[k_upper]
            if k == k_upper and existing_key != k_upper:
                # Current key is UPPERCASE, existing is not. Prefer current.
                upper_map[k_upper] = k

    # Delete keys that are not the preferred (UPPERCASE or first) one
    for k in list(config_map.keys()):
        k_upper = k.upper()
        preferred = upper_map.get(k_upper)
        if preferred != k:
            del config_map[k]

def _normalize_config_map_keys(config_map: Dict[str, str]) -> None:
    """Normalizes all keys in config_map to UPPERCASE, resolving casing conflicts."""
    new_map = {}
    for k, v in config_map.items():
        new_map[k.upper()] = v
    config_map.clear()
    config_map.update(new_map)


def _purge_llm_keys_from_non_llm_profiles(config_map: Dict[str, str]) -> int:
    """Removes LLM-only capability keys from every non-LLM profile.

    A profile's modality is encoded in its key prefix (``<MODALITY>_PROFILES_``).
    Only ``LLM_`` profiles legitimately carry vision/video/thinking/tool-calling/
    image-token-cost/forced-context keys. Historic runs wrote those keys into
    TTS/STT/TTI/TTV profiles (a stale round-trip bug), so this pass self-heals
    the config by dropping them.

    Returns the number of keys removed (for callers that want to report it).
    """
    removed = 0
    for k in list(config_map.keys()):
        ku = k.upper()
        if "_PROFILES_" not in ku:
            continue
        modality = ku.split("_PROFILES_", 1)[0]
        if modality == "LLM":
            continue
        # Strip the `<MODALITY>_PROFILES_<ALIAS>_` prefix to get the leaf key.
        remainder = ku.split("_PROFILES_", 1)[1]
        # Alias may itself contain underscores; the leaf key is the trailing
        # segment after the last separator that matches a known LLM-only key.
        matched_leaf = None
        for llm_key in _LLM_ONLY_PROFILE_KEYS:
            if remainder.endswith("_" + llm_key):
                matched_leaf = llm_key
                break
        if matched_leaf:
            del config_map[k]
            removed += 1
    return removed

def _load_existing_env_to_map(cli_env_path: Optional[Union[str, Path]] = None) -> Dict[str, str]:
    config_map = {}
    config_sources: List[Path] = []

    # Walk the SAME precedence chain as `get_client_from_env`, so the wizard's
    # in-memory view always mirrors what the runtime will mount.
    #
    # Precedence:
    #   1. $LOLLMS_CONFIG_FILE
    #   2. ~/.lollms/config.yaml (shared global)
    #   3. ./.lollms_code/config.yaml (project-local) — opt-in
    #   4. explicit cli_env_path
    #
    # Load order is *lowest priority first* so `dict.update()` naturally layers
    # higher-priority sources on top (same semantic as get_client_from_env).

    # Walk the SAME precedence chain as `get_client_from_env`, so the wizard's
    # in-memory view always mirrors what the runtime will mount.
    #
    # Precedence:
    #   1. $LOLLMS_CONFIG_FILE
    #   2. ~/.lollms/config.yaml (shared global)
    #   3. ./.lollms_code/config.yaml (project-local) — authoritative when present
    #   4. explicit cli_env_path
    #
    # Load order is *lowest priority first* so `dict.update()` naturally layers
    # higher-priority sources on top (same semantic as get_client_from_env).

    global_yaml = _get_default_config_file()
    if global_yaml.exists():
        try:
            config_map.update(_flatten_dict_to_env(load_yaml_file(global_yaml)))
            config_sources.append(global_yaml)
        except Exception as e:
            ASCIIColors.warning(f"Failed to load global config from {global_yaml}: {e}")

    local_yaml = _get_project_config_file()
    if local_yaml.exists():
        if _is_project_config_enabled():
            try:
                config_map.update(_flatten_dict_to_env(load_yaml_file(local_yaml)))
                config_sources.append(local_yaml)
            except Exception as e:
                ASCIIColors.warning(f"Failed to load project-local config from {local_yaml}: {e}")
        else:
            ASCIIColors.warning(
                f"[config-resolver] Project-local config detected at "
                f"'{local_yaml}' but LOLLMS_PROJECT_CONFIG=0 explicitly disables "
                f"it. The shared global config will be used instead. Remove the "
                f"opt-out (or set LOLLMS_PROJECT_CONFIG=1) to use the project file."
            )

    if cli_env_path:
        p = Path(cli_env_path).expanduser()
        if p.exists() and p.suffix in (".yaml", ".yml"):
            try:
                config_map.update(_flatten_dict_to_env(load_yaml_file(p)))
                config_sources.append(p)
            except Exception as e:
                ASCIIColors.warning(f"Failed to load configuration from {p}: {e}")

    if config_sources:
        effective = _get_effective_config_file()
        ASCIIColors.info(
            f"[config-resolver] Loaded configuration from: "
            f"{[str(p) for p in config_sources]}"
        )
        ASCIIColors.info(
            f"[config-resolver] Effective config file (what the runtime uses): "
            f"{effective}"
        )

    _normalize_config_map_keys(config_map)
    # Self-heal on read: a profile of a non-LLM modality (TTS/STT/TTI/TTV/TTM)
    # must never carry LLM-only capability keys. Older configs may still hold
    # them (from a historic round-trip), so drop them here — the wizard view is
    # then immediately clean, and the next Save persists the fix.
    _purge_llm_keys_from_non_llm_profiles(config_map)
    return config_map

def _save_and_validate(
    config_map: Dict[str, str],
    test_connection: bool = False,
    cli_env_path: Optional[Union[str, Path]] = None,
) -> bool:
    _normalize_config_map_keys(config_map)
    # Self-heal: drop LLM-only capability keys that leaked into non-LLM
    # profiles (TTS/STT/TTI/TTV/TTM) — those profiles must carry only their
    # own binding-declared keys plus the common identity keys.
    _purge_llm_keys_from_non_llm_profiles(config_map)

    # 🎯 Pin the save target to the caller-supplied path when provided.
    #
    # Rationale: `lollms-code` (and any workspace host) opens the wizard with
    # an explicit `cli_env_path` pointing at its *per-project* config. Saving
    # to `_get_effective_config_file()` **as well** — which the previous
    # implementation did when the two paths differed — is exactly what caused
    # the "wizard saved one file, app reads another" divergence. We now write
    # to ONE file. The pinned path wins; otherwise the effective file is used.
    explicit_target = Path(cli_env_path).expanduser().resolve() if cli_env_path else None
    target_yaml_file = explicit_target if explicit_target else _get_effective_config_file()
    target_yaml_file.parent.mkdir(parents=True, exist_ok=True)

    yaml_data = _serialize_config_map_to_yaml(config_map)

    try:
        if yaml:
            with open(target_yaml_file, "w", encoding="utf-8") as f:
                yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)

        source_note = "pinned target file" if explicit_target else "effective config file"
        ASCIIColors.panel(
            f"Configuration saved to ({source_note}):\n"
            f"  [bold green]{target_yaml_file}[/bold green]",
            title="[bold]✅ Success[/bold]",
            border_style="green"
        )
    except Exception as e:
        ASCIIColors.red(f"\n  ❌ Failed to save configuration: {e}")
        return False

    if test_connection:
        ASCIIColors.info("\nTesting connection with saved configuration...")
        try:
            client = get_client_from_env(cli_env_path=str(explicit_target) if explicit_target else None, run_wizard_if_fail=False)
            ASCIIColors.green(f"✅ Connection verified successfully! Active model: {getattr(client.llm, 'model_name', 'default')}")
        except Exception as conn_err:
            ASCIIColors.warning(f"⚠️ Warning: Connection test failed: {conn_err}")

    return True

def build_wizard_menu(
    config_map: Optional[Dict[str, str]] = None,
    title: str = "Lollms Client Configuration",
    exit_text: str = "↩ Back",
    exit_behavior: str = "discard",
    include_save_exit: bool = False,
    include_save: Optional[bool] = None,
    cli_env_path: Optional[Union[str, Path]] = None,
    standalone: bool = False,
    state: Optional[Dict[str, Any]] = None,
) -> tuple:
    """Builds a configuration wizard menu that can run standalone or be
    embedded as a submenu inside a calling application menu.

    In Standalone Mode (standalone=True):
      - Directly offers '💾 Save', '💾 Save & Exit', and '🔍 Save & Validate Connection'.
      - Owns the complete persistence and exit lifecycle.

    In Embedded / Non-Standalone Mode (standalone=False):
      - Designed for host applications (e.g. lollms_code CLI, WebUI, GUI).
      - The calling application owns the saving lifecycle.
      - Edits directly mutate `config_map` in memory without premature disk writes.
      - Save options are omitted from the submenu by default; selecting `exit_text`
        returns control to the host app with `state["config_map"]` ready for
        the host app to persist when appropriate.

    Args:
        config_map: Mutable configuration map to edit. If None, a fresh map is
            created and pre-loaded from existing config files when available.
        title: Title displayed at the top of the menu.
        exit_text: Label of the menu's exit entry.
        exit_behavior: Governs what happens when the user selects the exit entry:
            "save"     -> persist config_map before returning.
            "ask"      -> prompt Yes/No, then persist if confirmed.
            "discard"  -> return without persisting (calling app owns saving).
        include_save_exit: When True, append 'Save & Exit' action. Defaults to True in standalone mode.
        include_save: When True, append 'Save' action. Defaults to True in standalone mode.
        cli_env_path: Target path for explicit .env/.yaml saving.
        standalone: When True, enables standalone saving choices. When False, lets calling app save.

    Returns:
        tuple: (menu, state) where menu is a configured Menu instance and
        state is {"config_map": dict, "saved": bool, "exited": bool}.
    """
    if exit_behavior not in ("save", "ask", "discard"):
        raise ValueError(
            f"Invalid exit_behavior '{exit_behavior}'. Must be 'save', 'ask', or 'discard'."
        )

    if config_map is None:
        config_map = _load_existing_env_to_map(cli_env_path)
        if config_map:
            source = Path(cli_env_path).expanduser() if cli_env_path else _get_default_config_file()
            ASCIIColors.green(f"✅ Loaded existing configuration from: {source}")

    menu = Menu(title, mode=Menu.MODE_RETURN, exit_text=exit_text)
    intro_desc = (
        "Select a modality to configure, or save your changes."
        if standalone
        else "Select a modality to configure in-memory. Return to the application to save."
    )
    menu.set_intro(intro_desc)

    # 🎯 Surface the config landscape up-front so a user can never again be
    # surprised by "lollms-code uses model Y but the wizard shows model X".
    # Every on-disk candidate is listed with an explicit marker showing which
    # one is effective for the current process. The `cli_env_path` argument is
    # authoritative — when pinned by the calling app (lollms-code's per-project
    # config), that file is what the wizard will save and the runtime will read.
    try:
        info = describe_active_config(cli_env_path)
        if info["pinned_cli_env_path"]:
            ASCIIColors.info(f"\n📁 Pinned target file (this session): {info['pinned_cli_env_path']}")
        ASCIIColors.info(f"📁 Effective config file: {info['effective_file']}")
        for cand in info["candidates"]:
            marker = "🟢 ACTIVE" if cand["active"] else "  present"
            if not cand["exists"] and cand["active"]:
                marker = "🟢 ACTIVE (to be created)"
            elif not cand["exists"]:
                marker = "  missing"
            ASCIIColors.info(f"   {marker}  {cand['path']}")
        if info["project_config_exists"] and not info["project_overlay_enabled"]:
            ASCIIColors.warning(
                "   ⚠️  A project-local config exists but LOLLMS_PROJECT_CONFIG=0 "
                "is forcing the shared global config. Remove the opt-out (or set "
                "LOLLMS_PROJECT_CONFIG=1) to use the project-local file."
            )
    except Exception:
        # Never let diagnostic printing kill the menu — the wizard must remain
        # usable even if the extra info can't be rendered.
        pass

    # 📁 First-class, ALWAYS-VISIBLE diagnostic menu entry — the file name is
    # embedded in the row itself so the user sees it *at the point of decision*
    # (not buried in earlier scrollback). Selecting it re-prints the full
    # inventory without mutating state. Handled by callers via the
    # `__SHOW_EFFECTIVE_CONFIG__` sentinel.
    try:
        _effective_compact = _compact_path(describe_active_config(cli_env_path)["effective_file"])
    except Exception:
        _effective_compact = "<unknown>"
    menu.add_choice(
        f"📁 Active config file: {_effective_compact}  (click for full details)",
        value="__SHOW_EFFECTIVE_CONFIG__",
    )

    # Sentinel-string entries (like __RENAME_ENTRY__/__DELETE_ENTRY__ elsewhere
    # in this module) are handled *after* menu.run() by the caller. This keeps
    # the top-level menu navigable even when the entries themselves are new,
    # and lets the caller rebuild the menu in place after the action mutates
    # config_map or the active config path.
    menu.add_choice("📥 Import Configuration From File", value="__IMPORT_CONFIG_FILE__")
    menu.add_choice("📤 Export Configuration To File", value="__EXPORT_CONFIG_FILE__")
    menu.add_choice("⚙️ Change Config File Path", value="__CHANGE_CONFIG_FILE__")
    menu.add_choice("📂 Set Data Folder", value=lambda: _edit_data_folder(config_map))
    menu.add_choice("🧠 Configure LLM", value=lambda: _modality_menu("llm", config_map))
    menu.add_choice("🎨 Configure TTI", value=lambda: _modality_menu("tti", config_map))
    menu.add_choice("🗣️ Configure TTS", value=lambda: _modality_menu("tts", config_map))
    menu.add_choice("👂 Configure STT", value=lambda: _modality_menu("stt", config_map))
    menu.add_choice(
        "🎙️ Define Voice Summon Word (voice enrollment)",
        value=lambda: _voice_summon_menu(config_map),
    )
    menu.add_choice("🎵 Configure TTM", value=lambda: _modality_menu("ttm", config_map))
    menu.add_choice("🎬 Configure TTV", value=lambda: _modality_menu("ttv", config_map))
    menu.add_choice("🔗 Configure CONNECTION", value=lambda: _modality_menu("connection", config_map))
    menu.add_choice("📚 Configure RAG", value=lambda: _modality_menu("rag", config_map))
    menu.add_choice("🔑 Configure SECRETS", value=lambda: _modality_menu("secrets", config_map))

    # In standalone mode, include direct saving options. In non-standalone mode, the calling app owns saving.
    should_include_save = include_save if include_save is not None else standalone
    should_include_save_exit = include_save_exit if include_save_exit else standalone

    if should_include_save:
        menu.add_choice("💾 Save", value=lambda: _save_and_validate(config_map, cli_env_path=cli_env_path))

    # `state` is CALLER-OWNED when provided. This is critical: the wizard loop
    # rebuilds the Menu on every iteration; any flag set by callbacks
    # (Save & Exit, Exit without saving) must survive across rebuilds so the
    # loop can act on it. When no state is supplied we create one for
    # backward compatibility (embedded single-shot callers).
    if state is None:
        state = {"config_map": config_map, "saved": False, "exited": False}
    else:
        # Ensure the passed state always carries the correct config_map object.
        state["config_map"] = config_map
        state.setdefault("saved", False)
        state.setdefault("exited", False)

    if should_include_save_exit:
        def _save_and_exit_action():
            _save_and_validate(state["config_map"], test_connection=False, cli_env_path=cli_env_path)
            state["saved"] = True
            state["exited"] = True
            return _BACK_VALUE

        menu.add_choice("💾 Save & Exit", value=_save_and_exit_action)
        menu.add_choice(
            "🔍 Save & Validate Connection",
            value=lambda: _save_and_validate(state["config_map"], test_connection=True, cli_env_path=cli_env_path),
        )

    def _exit_choice_action():
        if exit_behavior == "save":
            _save_and_validate(state["config_map"], test_connection=False, cli_env_path=cli_env_path)
            state["saved"] = True
        elif exit_behavior == "ask":
            if _safe_confirm("Save configuration before exiting?", default=True):
                _save_and_validate(state["config_map"], test_connection=False, cli_env_path=cli_env_path)
                state["saved"] = True
        state["exited"] = True
        return _BACK_VALUE

    menu.add_choice(exit_text, value=_exit_choice_action)

    return menu, state


def run_wizard_and_save(cli_env_path: Optional[Union[str, Path]] = None):
    """Standalone wizard entry point (backward-compatible wrapper).

    Runs the wizard as its own top-level menu. On exit, the configuration is
    saved to `cli_env_path` when provided, otherwise to ~/.lollms_client/config.yaml.
    """
    # 🚀 Startup banner — always tells the user EXACTLY which file the wizard
    # will load from and save to. A pinned `cli_env_path` (as `lollms-code`
    # supplies) overrides the derived effective file everywhere, so the banner
    # reflects the app's real config even when the global default is different.
    _startup = describe_active_config(cli_env_path)
    _banner_lines = [
        "[bold]Lollms Client Configuration Wizard[/bold]",
        "[dim]Configure your bindings and profiles.[/dim]",
    ]
    if _startup["pinned_cli_env_path"]:
        _banner_lines.append(
            f"[bold green]Pinned target file (this session): {_startup['pinned_cli_env_path']}[/bold green]"
        )
    _banner_lines.append(
        f"[dim]Effective file: {_startup['effective_file']}"
        f"{'' if _startup['effective_exists'] else '  (does not exist yet — created on save)'}[/dim]"
    )
    _banner_lines.append(
        "[dim](the same file get_client_from_env will read from — no divergence)[/dim]"
    )
    ASCIIColors.panel(
        "\n".join(_banner_lines),
        title="[bold magenta]🧙 Wizard[/bold magenta]",
        border_style="magenta",
    )

    config_map = _load_existing_env_to_map(cli_env_path)

    # 🚪 Caller-owned state shared across menu rebuilds. The Menu is torn down
    # and rebuilt every loop iteration; only a persistent state object lets
    # callbacks that MUST terminate the wizard (Save & Exit, Exit without
    # Saving) leave a durable signal that the loop can act on.
    state: Dict[str, Any] = {"config_map": config_map, "saved": False, "exited": False}

    while True:
        menu, _ = build_wizard_menu(
            config_map=config_map,
            title="Lollms Client Main Menu (Standalone Wizard)",
            exit_text="🚪 Exit without Saving",
            exit_behavior="discard",
            cli_env_path=cli_env_path,
            standalone=True,
            state=state,
        )

        # Menu entries with string sentinel values (__IMPORT_CONFIG_FILE__,
        # __CHANGE_CONFIG_FILE__) are dispatched here, after menu.run() has
        # returned control. Callable entries (Save & Exit, Exit without Saving,
        # Save, Validate) MUST be invoked here too, whether the Menu ran them
        # inline or returned them — the outcome is recorded on the shared
        # `state` object and inspected immediately afterwards.
        selection = menu.run()

        # Invoke callable selections if the Menu has not already. This is
        # idempotent for behaviour (each action mutates state/config_map) and
        # ensures `state["saved"]` / `state["exited"]` are always observed.
        if callable(selection):
            try:
                selection()
            except Exception as exc:
                ASCIIColors.error(f"\n  ❌ Action failed: {exc}")

        # Save & Exit / Exit without Saving set these flags from inside their
        # callbacks. Now that `state` is caller-owned, the flags survive the
        # rebuild and are reliably readable here.
        if state.get("saved") or state.get("exited"):
            break

        if selection == "__IMPORT_CONFIG_FILE__":
            _import_config_from_file(config_map)
            continue

        if selection == "__EXPORT_CONFIG_FILE__":
            _export_config_to_file(config_map)
            continue

        if selection == "__SHOW_EFFECTIVE_CONFIG__":
            # Read-only: prints the full inventory (pinned/effective path,
            # candidate files, project-overlay state) then re-renders the
            # top-level menu, inheriting the same loop-managed state.
            _print_active_config_report(cli_env_path)
            continue

        if selection == "__CHANGE_CONFIG_FILE__":
            _change_config_file_path()
            continue

        if _is_back_choice(selection):
            break


if __name__ == "__main__":
    import argparse

    _parser = argparse.ArgumentParser(
        description="Lollms Client configuration.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m lollms_client.lollms_config_cli_env --simple\n"
            "      Guided local-LLM setup (recommended for most users).\n"
            "  python -m lollms_client.lollms_config_cli_env --expert\n"
            "      Full wizard: every binding, every profile, every modality.\n"
            "  python -m lollms_client.lollms_config_cli_env\n"
            "      Interactive prompt asking which experience you want.\n"
        ),
    )
    _mode_group = _parser.add_mutually_exclusive_group()
    _mode_group.add_argument(
        "--simple", "-s", action="store_true",
        help="Run the guided simple wizard (local LLM + optional video).",
    )
    _mode_group.add_argument(
        "--expert", "-e", action="store_true",
        help="Run the full expert wizard (all bindings and profiles).",
    )
    _parser.add_argument(
        "--config-path", type=str, default=None,
        help="Explicit path for the configuration file (overrides the default resolution chain).",
    )
    _args = _parser.parse_args()

    if getattr(_args, "simple", False):
        from lollms_client.lollms_config_simple import run_simple_wizard
        run_simple_wizard()
    elif getattr(_args, "expert", False):
        run_wizard_and_save(cli_env_path=getattr(_args, "config_path", None))
    else:
        from lollms_client.lollms_config_simple import ensure_configured
        ensure_configured()