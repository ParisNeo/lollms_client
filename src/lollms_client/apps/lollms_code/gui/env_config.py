"""
env_config.py — GUI-side wrapper around lollms_client's real configuration
wizard (lollms_config_cli_env.py).

Deliberately reuses that module's functions instead of reimplementing them,
so the GUI and CLI wizard can never drift out of sync on the .env format,
binding/profile alias scheme, or parameter schemas:

    {TYPE}_BINDINGS_{ALIAS}_{KEY}   e.g. LLM_BINDINGS_MASTER_HOST_ADDRESS
    {TYPE}_PROFILES_{ALIAS}_{KEY}   e.g. LLM_PROFILES_MASTER_MODEL_NAME

If lollms_client isn't importable yet, everything degrades to safe no-ops
so the GUI still boots and shows a clear "not connected" state instead of
crashing on launch.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MODALITIES = ["llm", "tti", "tts", "stt", "ttm", "ttv", "connection", "rag", "secrets"]
MODALITY_LABELS = {
    "llm": "LLM (text)", "tti": "TTI (image)", "tts": "TTS (speech)",
    "stt": "STT (transcription)", "ttm": "TTM (music)", "ttv": "TTV (video)",
    "connection": "CONNECTION (channels)", "rag": "RAG (knowledge)",
    "secrets": "SECRETS (vault)",
}
MODALITY_ICONS = {
    "llm": "psychology", "tti": "palette", "tts": "record_voice_over",
    "stt": "hearing", "ttm": "music_note", "ttv": "videocam",
    "connection": "hub", "rag": "auto_stories", "secrets": "key",
}

_IMPORT_ERROR: Optional[str] = None
try:
    from lollms_client.lollms_config_cli_env import (
        resolve_env_file,
        load_env_file,
        _list_bindings_by_type as list_bindings_by_type,
        _get_binding_description as get_binding_description,
        _fetch_available_models as fetch_available_models,
        _format_env_value as format_env_value,
        _convert_value as convert_value,
        _get_configured_aliases as get_configured_aliases,
        _get_binding_keys as get_binding_keys_raw,
        _get_profile_keys as get_profile_keys_raw,
        get_client_from_env,
        _extract_bindings_from_env,
        _extract_profiles_from_env,
    )
except ImportError as e:
    _IMPORT_ERROR = str(e)

    def _extract_bindings_from_env(prefix, env_data):
        return {}

    def _extract_profiles_from_env(prefix, bindings, env_data):
        return {}

    def resolve_env_file(cli_env_path=None):
        if cli_env_path:
            p = Path(cli_env_path).expanduser()
            if p.exists():
                return p, False
        home_dir = Path.home() / ".lollms_client"
        home_env = home_dir / ".env"
        home_yaml = home_dir / "config.yaml"
        if home_env.exists():
            return home_env, False
        if home_yaml.exists():
            return home_yaml, False
        return None, True

    def load_env_file(env_path):
        data = {}
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        data[k.strip()] = v.strip().strip("'\"")
        except Exception:
            pass
        return data

    def list_bindings_by_type(binding_type: str) -> List[str]:
        return []

    def get_binding_description(binding_name, binding_type):
        return None

    def fetch_available_models(binding_type, binding_name, config_map):
        return []

    def format_env_value(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    def convert_value(raw: str, ptype: str) -> Any:
        return raw

    def get_configured_aliases(binding_type, config_map, category="BINDINGS") -> List[str]:
        prefix = f"{binding_type.upper()}_{category.upper()}_"
        aliases = set()
        for k in config_map:
            k_upper = k.upper()
            if not k_upper.startswith(prefix):
                continue
            remainder = k_upper[len(prefix):]
            if category.upper() == "BINDINGS" and remainder.endswith("_BINDING_NAME"):
                alias = remainder[:-len("_BINDING_NAME")]
                if alias:
                    aliases.add(alias)
            elif category.upper() == "PROFILES" and remainder.endswith("_BINDING_ALIAS"):
                alias = remainder[:-len("_BINDING_ALIAS")]
                if alias:
                    aliases.add(alias)
            else:
                idx = remainder.rfind("_")
                if idx > 0:
                    aliases.add(remainder[:idx])
        return sorted(aliases)

    def get_binding_keys_raw(binding_type, alias, config_map) -> Dict[str, str]:
        prefix = f"{binding_type.upper()}_BINDINGS_{alias}_"
        return {k[len(prefix):]: v for k, v in config_map.items() if k.startswith(prefix)}

    def get_profile_keys_raw(binding_type, alias, config_map) -> Dict[str, str]:
        prefix = f"{binding_type.upper()}_PROFILES_{alias}_"
        return {k[len(prefix):]: v for k, v in config_map.items() if k.startswith(prefix)}

    def get_client_from_env(**kwargs):
        raise RuntimeError("lollms_client is not importable in this environment.")


def build_quick_setup_ui(store: "EnvStore", *, on_complete=None) -> Optional[Any]:
    """Returns a NiceGUI card offering the hardware-aware Simple Setup.

    This is the GUI counterpart to the CLI's ``lollms_config_simple`` entry
    point, exposed as a self-contained widget factory so *any* page (settings,
    onboarding, first-run wizard) can drop it in with one call:

        from lollms_client.apps.lollms_code.gui.env_config import EnvStore, build_quick_setup_ui
        store = EnvStore()
        build_quick_setup_ui(store, on_complete=lambda report: ui.notify(report["ok"]))

    Behaviour:
      * Detects hardware via ``EnvStore.get_simple_setup_plan()`` (the same
        scan the CLI uses) and displays the detected tier up-front.
      * Lists only trusted, curated coding GGUFs from
        ``lollms_config_simple._LLM_ZOO``; the hardware-recommended one is
        preselected.
      * Picking a model and pressing "Install & configure" runs the full
        runtime install + GGUF download + two-tier registration synchronously
        inside ``nicegui.run.io_bound`` so the UI stays responsive.
      * On success, ``on_complete(report)`` is invoked (the settings page
        typically reloads the surrounding panels here).

    Returns ``None`` when NiceGUI is not importable from this process (e.g.
    when called from a non-GUI context) so callers can guard with
    ``if build_quick_setup_ui(...) is None: ...``. Importing this factory
    never touches the network or the disk; the heavy work only runs on
    button click.
    """
    try:
        from nicegui import run, ui  # type: ignore
    except ImportError:
        return None

    plan = store.get_simple_setup_plan()
    if not plan.get("ok"):
        card = ui.card().classes("w-full")
        with card:
            ui.label("⚡ Quick local setup").classes("text-lg font-medium")
            ui.label(plan.get("error", "Simple setup is unavailable in this environment.")) \
                .classes("text-sm text-orange-600")
            ui.label("Use the Expert wizard below to configure a model manually.") \
                .classes("text-xs text-gray-500")
        return card

    hardware = plan["hardware"]
    models = plan["models"]
    recommended_id = plan.get("recommended_id")

    card = ui.card().classes("w-full")
    with card:
        ui.label("⚡ Quick local setup (recommended for new users)").classes("text-lg font-medium")
        ui.label(
            "Scans your hardware and installs a trusted coding model from Hugging Face. "
            "No API keys, no server setup."
        ).classes("text-sm text-gray-600")

        with ui.row().classes("items-center gap-3 mt-2"):
            ui.badge(
                f"Detected: {hardware['summary']}",
                color="green" if hardware["has_cuda"] or hardware["unified_memory"] else "orange",
            )
            ui.badge(f"Tier: {hardware['tier']}", color="blue")

        options = {}
        for m in models:
            fit_marker = "✓" if m["fits"] else "⚠ offload"
            vision_tag = " · vision" if m["vision"] else ""
            options[m["id"]] = (
                f"{fit_marker}  {m['title']}  "
                f"(~{m['file_gb']:.1f} GB{vision_tag})"
            )
        default_id = recommended_id if recommended_id in options else next(iter(options), None)

        with ui.row().classes("items-center gap-3 w-full mt-2"):
            selector = ui.select(
                options,
                value=default_id,
                label="Model",
            ).classes("grow")
            enable_ttv = ui.checkbox("Also enable video generation (large download)") \
                .classes("text-xs")

        status_label = ui.label("").classes("text-sm")

        async def _do_install() -> None:
            chosen = selector.value
            if not chosen:
                ui.notify("Pick a model first.", type="warning")
                return
            install_button.disable()
            status_label.text = "Installing runtime and downloading weights… (this can take a while)"
            try:
                report = await run.io_bound(
                    store.apply_simple_setup,
                    chosen,
                    enable_ttv=bool(enable_ttv.value),
                    install_runtime=True,
                    download=True,
                )
            except Exception as exc:  # never let a worker error kill the UI
                report = {"ok": False, "error": str(exc)}
            finally:
                install_button.enable()

            if report.get("ok"):
                status_label.text = "✅ Configured. Reloading…"
                ui.notify("Local model installed and configured.", type="positive")
                store.reload_from_disk()
                if on_complete is not None:
                    try:
                        on_complete(report)
                    except Exception:
                        pass
            else:
                status_label.text = ""
                ui.notify(report.get("error", "Setup failed."), type="negative")

        install_button = ui.button(
            "Install & configure",
            on_click=_do_install,
        ).props("color=primary").classes("mt-2")

        if not recommended_id:
            ui.label(
                "⚠ No curated model matches your hardware; the guidelines may "
                "not be optimal for your machine."
            ).classes("text-xs text-orange-600")

    return card


class EnvStore:
    """In-memory config_map + .env persistence, mirroring run_wizard_and_save()."""

    def __init__(self):
        self.config_map: Dict[str, str] = {}
        self.env_path: Optional[Path] = None
        self.import_error = _IMPORT_ERROR
        self.load()

    # ---------- load / persist ----------

    def clean_orphaned_binding_keys(self) -> None:
        """Purges orphaned binding parameter keys that have no corresponding BINDING_NAME declaration."""
        for modality in ("llm", "tti", "tts", "stt", "ttm", "ttv", "connection"):
            prefix = f"{modality.upper()}_BINDINGS_"
            valid_aliases = set(get_configured_aliases(modality, self.config_map, "BINDINGS"))
            keys_to_delete = []
            for k in self.config_map:
                k_upper = k.upper()
                if k_upper.startswith(prefix):
                    remainder = k_upper[len(prefix):]
                    is_valid = any(remainder.startswith(f"{v.upper()}_") for v in valid_aliases)
                    if not is_valid:
                        keys_to_delete.append(k)
            for k in keys_to_delete:
                del self.config_map[k]

    def load(self) -> None:
        try:
            from lollms_client.lollms_config_cli_env import _load_existing_env_to_map, resolve_env_file as _res_file
            self.config_map = _load_existing_env_to_map(self.env_path)
            path, _ = _res_file(self.env_path)
            self.env_path = path
            self.clean_orphaned_binding_keys()
        except Exception:
            path, _ = resolve_env_file(self.env_path)
            self.env_path = path
            self.config_map = {}
            if path and path.exists():
                self.config_map = load_env_file(path)
            self.clean_orphaned_binding_keys()

    def clear_settings(self) -> None:
        """Wipes all in-memory configuration and deletes every persisted config file.

        Clears the CANONICAL paths (`~/.lollms/config.yaml`, `./.lollms_code/config.yaml`
        — the files the wizard and runtime actually use) as well as legacy
        `~/.lollms_client/` locations, so an upgrade never leaves a stale file
        behind that silently reconfigures the app.
        """
        self.config_map.clear()

        targets: list[Path] = []
        try:
            from lollms_client.lollms_config_cli_env import (
                _get_default_config_file,
                _get_project_config_file,
            )
            targets.append(_get_default_config_file())
            targets.append(_get_project_config_file())
        except Exception:
            pass

        # Legacy pre-canonical locations, kept for backwards compatibility.
        targets.extend([
            Path.home() / ".lollms_client" / "config.yaml",
            Path.home() / ".lollms_client" / ".env",
            Path.home() / ".lollms-client" / ".env",
            Path.cwd() / ".lollms/lollms_code" / "config.yaml",
            Path.cwd() / ".lollms/lollms_code" / ".env",
        ])

        seen: set[str] = set()
        for f in targets:
            try:
                key = str(f.resolve())
            except Exception:
                key = str(f)
            if key in seen:
                continue
            seen.add(key)
            if f.exists():
                try:
                    f.unlink()
                except Exception:
                    pass

        self.load()

    def reload_from_disk(self) -> None:
        """Reloads ``config_map`` from the canonical config file.

        Used by the GUI's "Quick Local Setup" flow: after ``apply_simple_setup``
        saves a curated profile, the settings page calls this so all other
        panels (bindings, profiles) immediately reflect the new state.
        """
        self.config_map.clear()
        self.config_map.update(_load_existing_env_to_map())
        self.clean_orphaned_binding_keys()

    def is_configured(self, require_llm: bool = True, require_tti: bool = False, require_tts: bool = False, require_stt: bool = False, require_ttm: bool = False, require_ttv: bool = False) -> bool:
        """Validates configuration based on required modalities using the Two-Tier Profile System."""
        required_modalities = {
            "llm": require_llm,
            "tti": require_tti,
            "tts": require_tts,
            "stt": require_stt,
            "ttm": require_ttm,
            "ttv": require_ttv
        }

        for modality, required in required_modalities.items():
            if required:
                has_binding = bool(get_configured_aliases(modality, self.config_map, "BINDINGS"))
                has_profile = bool(get_configured_aliases(modality, self.config_map, "PROFILES"))
                if not (has_binding and has_profile):
                    return False
        return True

    def get_binding_profiles(self, binding_type: str) -> Dict[str, Any]:
        """Extracts the full two-tier binding profiles for a modality (e.g. 'llm')
        using the same extractor the CLI uses, so GUI and CLI never drift.
        Returns {} when lollms_client isn't importable or nothing is configured."""
        prefix = binding_type.upper()
        return _extract_bindings_from_env(prefix, self.config_map) or {}

    def set_default_profile(self, binding_type: str, alias: str) -> bool:
        """Promotes a profile to be the exclusive default for its modality and saves to disk."""
        from lollms_client.lollms_config_cli_env import _set_default_profile_action
        _set_default_profile_action(binding_type, alias, self.config_map)
        self.save()
        return True

    def get_model_profiles(self, binding_type: str) -> Dict[str, Any]:
        """Extracts the full two-tier model profiles for a modality (e.g. 'llm')
        using the same extractor the CLI uses, so GUI and CLI never drift.
        Returns {} when lollms_client isn't importable or nothing is configured."""
        prefix = binding_type.upper()
        bindings = _extract_bindings_from_env(prefix, self.config_map) or {}
        return _extract_profiles_from_env(prefix, bindings, self.config_map) or {}

    def save(self) -> Path:
        target_dir = Path.home() / ".lollms_client"
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            from lollms_client.lollms_config_cli_env import _save_and_validate, resolve_env_file as _res_file
            _save_and_validate(self.config_map, test_connection=False, cli_env_path=self.env_path)
            path, _ = _res_file(self.env_path)
            self.env_path = path or (target_dir / "config.yaml")
        except Exception:
            target_file = target_dir / "config.yaml"
            target_env = target_dir / ".env"
            with open(target_env, "w", encoding="utf-8") as f:
                f.write("# Lollms Client Configuration\n# Written by lollms_code GUI settings\n\n")
                for k, v in sorted(self.config_map.items()):
                    if v is not None and str(v).strip() != "":
                        f.write(f"{k}={v}\n")
            try:
                from lollms_client.lollms_config_cli_env import _serialize_config_map_to_yaml
                import yaml as _yaml
                yaml_data = _serialize_config_map_to_yaml(self.config_map)
                with open(target_file, "w", encoding="utf-8") as f:
                    _yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
            except Exception:
                with open(target_file, "w", encoding="utf-8") as f:
                    for k, v in sorted(self.config_map.items()):
                        if v is not None and str(v).strip() != "":
                            f.write(f"{k}: {v}\n")
            self.env_path = target_file
        return self.env_path

    def validate(self) -> Tuple[bool, str]:
        """Try to actually build a LollmsClient from the current MASTER-ish
        config, same approach as the wizard's _save_and_validate()."""
        try:
            from lollms_client import LollmsClient

            def to_bool(v):
                return v.lower().strip() in ("true", "1", "yes", "y") if isinstance(v, str) else bool(v)

            kwargs: Dict[str, Any] = {}
            found_any = False
            for b_type in MODALITIES:
                aliases = get_configured_aliases(b_type, self.config_map, "BINDINGS")
                if not aliases:
                    continue
                alias = "MASTER" if "MASTER" in aliases else aliases[0]
                prefix = f"{b_type.upper()}_BINDINGS_{alias}_"
                b_name = self.config_map.get(prefix + "BINDING_NAME")
                if not b_name:
                    continue
                b_config = {}
                for k, v in self.config_map.items():
                    if k.startswith(prefix) and k != prefix + "BINDING_NAME":
                        key_lower = k[len(prefix):].lower()
                        b_config[key_lower] = to_bool(v) if key_lower == "verify_ssl_certificate" else v
                # ``secrets`` maps to the singular ``secret_*`` kwarg prefix on
                # LollmsClient (secret_binding_name / secret_binding_config).
                kwarg_prefix = "secret" if b_type == "secrets" else b_type
                kwargs[f"{kwarg_prefix}_binding_name"] = b_name
                kwargs[f"{kwarg_prefix}_binding_config"] = b_config
                found_any = True

            if not found_any:
                return False, "No bindings configured yet."

            LollmsClient(**kwargs)
            return True, "Connection validated successfully."
        except Exception as e:
            return False, str(e)

    # ---------- bindings ----------

    def available_bindings(self, binding_type: str) -> List[str]:
        return list_bindings_by_type(binding_type)

    def binding_param_schema(self, binding_type: str, binding_name: str) -> List[Dict[str, Any]]:
        desc = get_binding_description(binding_name, binding_type)
        if not desc:
            return []
        params = (desc.get("global_input_parameters") or desc.get("input_parameters") or []) + \
                 (desc.get("model_input_parameters") or [])
        
        seen_names = set()
        deduped_params = []
        for p in params:
            name = p.get("name")
            if not name or name == "model_name":
                continue
            name_key = name.lower()
            if name_key not in seen_names:
                seen_names.add(name_key)
                deduped_params.append(p)
        return deduped_params

    def configured_binding_aliases(self, binding_type: str) -> List[str]:
        return get_configured_aliases(binding_type, self.config_map, "BINDINGS")

    def binding_keys(self, binding_type: str, alias: str) -> Dict[str, str]:
        return get_binding_keys_raw(binding_type, alias, self.config_map)

    def save_binding(self, binding_type: str, binding_name: str, alias: str, params: Dict[str, Any]) -> None:
        alias = alias.strip().upper()
        prefix = f"{binding_type.upper()}_BINDINGS_{alias}_"
        self.config_map[prefix + "BINDING_NAME"] = binding_name
        for pname, value in params.items():
            target_key = prefix + pname.upper()
            # Clean up any duplicate keys with differing case in config_map
            for k in list(self.config_map.keys()):
                if k.upper() == target_key.upper():
                    del self.config_map[k]
            self.config_map[target_key] = format_env_value(value)

    def delete_binding(self, binding_type: str, alias: str) -> None:
        prefix = f"{binding_type.upper()}_BINDINGS_{alias}_"
        for k in list(self.config_map.keys()):
            if k.startswith(prefix):
                del self.config_map[k]

    def set_binding_key(self, binding_type: str, alias: str, key: str, value: str) -> None:
        self.config_map[f"{binding_type.upper()}_BINDINGS_{alias}_{key}"] = value

    # ---------- profiles ----------

    def configured_profile_aliases(self, binding_type: str) -> List[str]:
        return get_configured_aliases(binding_type, self.config_map, "PROFILES")

    def profile_keys(self, binding_type: str, alias: str) -> Dict[str, str]:
        return get_profile_keys_raw(binding_type, alias, self.config_map)

    # Framework-managed profile keys that are NOT per-model binding knobs.
    # Everything else stored under ``{MODALITY}_PROFILES_{ALIAS}_*`` is a
    # binding-declared per-model parameter (forwarded into the profile's
    # merged ``binding_config`` by ``_extract_profiles_from_env``).
    _FRAMEWORK_PROFILE_KEYS = {
        "BINDING_ALIAS", "BINDING_NAME", "MODEL_NAME", "INSTANCE_NAME",
        "IS_DEFAULT", "VISION_ENABLED", "VIDEO_ENABLED", "IMAGE_TOKEN_COST",
        "THINKING_ENABLED", "TOOL_CALLING_ENABLED", "NATIVE_TOOLS_ENABLED",
        "SUPPORTED_REASONING_EFFORTS", "DEFAULT_REASONING_EFFORT",
        "FORCED_CONTEXT_SIZE", "GLM_IMAGE_EMBEDDING", "VERIFY_SSL_CERTIFICATE",
    }

    def model_profile_schema(self, binding_type: str, binding_name: str) -> List[Dict[str, Any]]:
        """Returns the per-model parameter schema a binding declares for its
        profiles (its ``model_input_parameters`` block, excluding framework
        keys). These are the launch knobs (e.g. ``n_gpu_layers``, ``ctx_size``,
        ``flash_attn``) that belong on each *model profile*, not on the shared
        binding instance.

        Delegates to ``lollms_config_api.get_model_profile_schema`` so the GUI
        renders exactly what the CLI wizard and runtime extractor expect.
        Returns an empty list when the binding declares no per-model params.
        """
        if not binding_name:
            return []
        try:
            from lollms_client.lollms_config_api import get_model_profile_schema
        except ImportError:
            return []
        try:
            return get_model_profile_schema(binding_type, binding_name) or []
        except Exception:
            return []

    def profile_extra_params(self, binding_type: str, alias: str) -> Dict[str, str]:
        """Returns the per-model binding knobs already persisted on a profile.

        These are the ``{MODALITY}_PROFILES_{ALIAS}_{PARAMKEY}`` entries that
        are *not* framework-managed keys — i.e. exactly the values a binding's
        ``model_input_parameters`` schema populates. Used by the edit dialog to
        re-populate the dynamic per-model form.
        """
        raw = self.profile_keys(binding_type, alias)
        return {
            k: v for k, v in raw.items()
            if k.upper() not in self._FRAMEWORK_PROFILE_KEYS
            and not k.upper().startswith("ROUTING_")
        }

    def binding_name_for_alias(self, binding_type: str, binding_alias: str) -> str:
        """Resolves the binding implementation name (e.g. ``llama_cpp_server``)
        for a configured binding alias, or ``""`` when unresolved."""
        if not binding_alias:
            return ""
        return self.binding_keys(binding_type, binding_alias).get("BINDING_NAME", "")

    def fetch_models(self, binding_type: str, binding_alias: str) -> List[str]:
        keys = self.binding_keys(binding_type, binding_alias)
        binding_name = keys.get("BINDING_NAME")
        if not binding_name:
            return []
        prefix = f"{binding_type.upper()}_"
        sub_map = {f"{prefix}{k}": v for k, v in keys.items()}
        return fetch_available_models(binding_type, binding_name, sub_map)

    def save_profile(
        self, binding_type: str, alias: str, binding_alias: str, model_name: str,
        is_default: bool = False, vision_enabled: bool = False,
        video_enabled: bool = False, glm_image_embedding: bool = False,
        supported_reasoning_efforts: str = "",
        forced_context_size: str = "", routing: Optional[Dict[str, str]] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        alias = alias.strip().upper()
        prefix = f"{binding_type.upper()}_PROFILES_{alias}_"

        # Per-model binding knobs (n_gpu_layers, ctx_size, flash_attn, …).
        # Persisted as ``{MODALITY}_PROFILES_{ALIAS}_{PARAMKEY}`` so the runtime
        # extractor forwards them into this profile's merged binding_config.
        if extra_params:
            for pname, pvalue in extra_params.items():
                if pname.upper() in self._FRAMEWORK_PROFILE_KEYS:
                    continue
                key = prefix + pname.upper()
                if pvalue is None or (isinstance(pvalue, str) and not pvalue.strip()):
                    self.config_map.pop(key, None)
                else:
                    self.config_map[key] = format_env_value(pvalue)

        if is_default:
            # Clear is_default across all aliases for this modality
            prefix_prof = f"{binding_type.upper()}_PROFILES_"
            for k in list(self.config_map.keys()):
                if k.upper().startswith(prefix_prof) and k.upper().endswith("_IS_DEFAULT"):
                    self.config_map[k] = "false"

        self.config_map[prefix + "BINDING_ALIAS"] = binding_alias.strip().upper()
        if model_name:
            self.config_map[prefix + "MODEL_NAME"] = model_name
        if is_default:
            self.config_map[prefix + "IS_DEFAULT"] = "true"
        else:
            self.config_map[prefix + "IS_DEFAULT"] = "false"

        if binding_type == "llm":
            if vision_enabled:
                self.config_map[prefix + "VISION_ENABLED"] = "true"
            else:
                self.config_map.pop(prefix + "VISION_ENABLED", None)

            if video_enabled:
                self.config_map[prefix + "VIDEO_ENABLED"] = "true"
            else:
                self.config_map.pop(prefix + "VIDEO_ENABLED", None)

            if glm_image_embedding:
                self.config_map[prefix + "GLM_IMAGE_EMBEDDING"] = "true"
            else:
                self.config_map.pop(prefix + "GLM_IMAGE_EMBEDDING", None)

            if supported_reasoning_efforts and supported_reasoning_efforts.strip():
                self.config_map[prefix + "SUPPORTED_REASONING_EFFORTS"] = supported_reasoning_efforts.strip()
            else:
                self.config_map.pop(prefix + "SUPPORTED_REASONING_EFFORTS", None)

            if forced_context_size.strip():
                self.config_map[prefix + "FORCED_CONTEXT_SIZE"] = forced_context_size.strip()
            else:
                self.config_map.pop(prefix + "FORCED_CONTEXT_SIZE", None)
            if routing:
                for k, v in routing.items():
                    if v:
                        self.config_map[prefix + f"ROUTING_{k.upper()}"] = str(v)

    def delete_profile(self, binding_type: str, alias: str) -> None:
        prefix = f"{binding_type.upper()}_PROFILES_{alias}_"
        for k in list(self.config_map.keys()):
            if k.startswith(prefix):
                del self.config_map[k]

    def set_profile_key(self, binding_type: str, alias: str, key: str, value: str) -> None:
        self.config_map[f"{binding_type.upper()}_PROFILES_{alias}_{key}"] = value

    # ---------- resolution for actual client construction ----------

    # ---------- simple (hardware-aware) setup ----------

    def get_simple_setup_plan(self) -> Dict[str, Any]:
        """Returns the hardware scan + curated catalog plan for the GUI.

        Delegates to ``lollms_config_simple.get_simple_setup_plan`` so the
        GUI shows the *same* trusted model list and the *same* hardware
        detection as the CLI's Simple wizard. Returns an ``{ok: False, error}``
        dict when the simple module is unavailable in this environment so the
        GUI can fall back to the expert flow.
        """
        try:
            from lollms_client.lollms_config_simple import get_simple_setup_plan
        except ImportError as exc:
            return {"ok": False, "error": f"Simple setup module unavailable: {exc}", "models": []}
        try:
            plan = get_simple_setup_plan()
        except Exception as exc:  # hardware detection must never crash the GUI
            return {"ok": False, "error": f"Hardware detection failed: {exc}", "models": []}
        return {"ok": True, **plan}

    def apply_simple_setup(
        self,
        model_id: str,
        *,
        enable_ttv: bool = False,
        install_runtime: bool = True,
        download: bool = True,
    ) -> Dict[str, Any]:
        """Applies a curated model choice to the live ``config_map`` and saves.

        Reuses ``lollms_config_simple.apply_simple_llm`` for the two-tier
        registration — so the file written here is byte-for-byte compatible
        with what the CLI wizard writes. All heavy I/O (runtime install,
        weight download) runs synchronously: the GUI must call this from a
        worker task (``nicegui.run.io_bound`` / thread) to avoid blocking.

        Returns a structured report the GUI can render as a success/error
        card; on save failure the previous on-disk state is restored.
        """
        try:
            from lollms_client.lollms_config_simple import (
                apply_simple_llm,
                _register_ttv,
            )
        except ImportError as exc:
            return {"ok": False, "error": f"Simple setup module unavailable: {exc}"}

        # Snapshot for revert.
        original = dict(self.config_map)
        try:
            report = apply_simple_llm(
                self.config_map,
                model_id,
                install_runtime=install_runtime,
                download=download,
            )
        except Exception as exc:
            self.config_map.clear()
            self.config_map.update(original)
            return {"ok": False, "error": f"Failed to apply model: {exc}"}

        if not report.get("ok"):
            # apply_simple_llm mutates in place only on success; restore anyway
            # as a safety net for future changes.
            self.config_map.clear()
            self.config_map.update(original)
            return {"ok": False, "error": "; ".join(report.get("errors") or ["Unknown failure"]),
                    "apply": report}

        if enable_ttv:
            try:
                import pathlib as _p
                ttv_models = _p.Path.home() / ".lollms" / "data" / "models" / "ttv_models" / "sd_cpp"
                ttv_models.mkdir(parents=True, exist_ok=True)
                _register_ttv(self.config_map, "master", "master", str(ttv_models))
            except Exception as exc:
                # TTV is optional; do not fail the whole setup over it.
                report.setdefault("errors", []).append(f"TTV registration skipped: {exc}")

        try:
            self.save()
        except Exception as exc:
            self.config_map.clear()
            self.config_map.update(original)
            try:
                self.save()
            except Exception:
                pass
            return {"ok": False, "error": f"Failed to save configuration: {exc}"}

        # Signal to callers (GUI) that a live client refresh is needed.
        self.config_map.clear()
        self.config_map.update(original)
        self.config_map.update(_load_existing_env_to_map()) if "_load_existing_env_to_map" in globals() else None
        return {"ok": True, "model_id": model_id, "apply": report, "ttv_enabled": bool(enable_ttv)}

    def resolve_default_connection(self, binding_type: str = "llm") -> Dict[str, Any]:
        """Mirrors CodeAgentConfig.load()'s default-profile resolution from the
        original CLI: find the profile flagged IS_DEFAULT, fall back to the
        first configured binding if no profile is marked default."""
        prefix = binding_type.upper()
        default_alias = None
        for k, v in self.config_map.items():
            if k.upper().startswith(f"{prefix}_PROFILES_") and k.upper().endswith("_IS_DEFAULT") and str(v).lower() in ("true", "1", "yes"):
                default_alias = k.upper()[len(f"{prefix}_PROFILES_"):-len("_IS_DEFAULT")].rstrip("_")
                break

        if default_alias:
            target_b_key = f"{prefix}_PROFILES_{default_alias}_BINDING_ALIAS"
            binding_alias = None
            for k, v in self.config_map.items():
                if k.upper() == target_b_key:
                    binding_alias = v
                    break
            if not binding_alias:
                binding_alias = default_alias

            model_name = None
            target_m_key = f"{prefix}_PROFILES_{default_alias}_MODEL_NAME"
            for k, v in self.config_map.items():
                if k.upper() == target_m_key:
                    model_name = v
                    break
        else:
            aliases = self.configured_binding_aliases(binding_type)
            if not aliases:
                return {}
            binding_alias = aliases[0]
            model_name = None
            for p_alias in self.configured_profile_aliases(binding_type):
                b_match = False
                for k, v in self.config_map.items():
                    if k.upper() == f"{prefix}_PROFILES_{p_alias.upper()}_BINDING_ALIAS" and v.upper() == binding_alias.upper():
                        b_match = True
                        break
                if b_match:
                    for k, v in self.config_map.items():
                        if k.upper() == f"{prefix}_PROFILES_{p_alias.upper()}_MODEL_NAME":
                            model_name = v
                            break
                    break

        b_name = None
        host_addr = ""
        service_key = ""
        verify_ssl_raw = "false"
        certificate_file_path = ""

        b_prefix = f"{prefix}_BINDINGS_{binding_alias.upper()}_"
        for k, v in self.config_map.items():
            if k.upper() == f"{b_prefix}BINDING_NAME":
                b_name = v
            elif k.upper() == f"{b_prefix}HOST_ADDRESS":
                host_addr = v
            elif k.upper() in (f"{b_prefix}SERVICE_KEY", f"{b_prefix}API_KEY"):
                service_key = v
            elif k.upper() == f"{b_prefix}VERIFY_SSL_CERTIFICATE":
                verify_ssl_raw = v
            elif k.upper() == f"{b_prefix}CERTIFICATE_FILE_PATH":
                certificate_file_path = v

        verify_ssl_bool = str(verify_ssl_raw).lower().strip() in ("true", "1", "yes", "y", "on")

        return dict(
            binding_name=b_name or "",
            model_name=model_name or "",
            host_address=host_addr,
            api_key=service_key,
            verify_ssl=verify_ssl_bool,
            certificate_file_path=certificate_file_path,
        )
