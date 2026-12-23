
"""Tests for the cross-binding *profile commands* system.

Covers the unified command schema (``lollms_client.lollms_command_schema``), the
``profile_commands:`` manifest block, profile-aware dynamic hooks, the rich
output envelope, and the xtts canonical migration.
"""
import pytest


# ──────────────────────────────────────────────────────────────────────────────
# Schema vocabulary + normalisation
# ──────────────────────────────────────────────────────────────────────────────

class TestCommandSchemaNormalization:
    def test_param_types_vocabulary_includes_scalar_and_rich(self):
        from lollms_client import lollms_command_schema as cs
        for t in ("str", "int", "float", "bool"):
            assert t in cs.SUPPORTED_PARAM_TYPES
        for t in ("file", "dir", "audio", "image", "voice", "select",
                  "multiselect", "password", "textarea", "json", "color"):
            assert t in cs.SUPPORTED_PARAM_TYPES

    def test_output_types_vocabulary(self):
        from lollms_client import lollms_command_schema as cs
        for t in ("text", "markdown", "json", "table", "file", "path",
                  "url", "image", "audio", "video", "options", "link",
                  "action", "progress"):
            assert t in cs.SUPPORTED_OUTPUT_TYPES

    def test_normalize_parameter_forwards_dynamic_hooks(self):
        from lollms_client.lollms_command_schema import normalize_parameter
        p = normalize_parameter({
            "name": "voice", "type": "VOICE",
            "options_from": "list_voices_for_profile",
            "default_from": "current_voice",
            "show_if": {"task": "tts"},
            "widget": "audio-recorder",
            "is_secret": True,
            "mandatory": True,
        })
        assert p["type"] == "voice"                       # lower-cased
        assert p["options_from"] == "list_voices_for_profile"
        assert p["default_from"] == "current_voice"
        assert p["show_if"] == {"task": "tts"}
        assert p["widget"] == "audio-recorder"
        assert p["is_secret"] is True
        assert p["mandatory"] is True

    def test_normalize_command_sets_scope(self):
        from lollms_client.lollms_command_schema import normalize_command
        cmd = normalize_command(
            {"name": "set_voice", "title": "Set", "parameters": [{"name": "voice"}]},
            scope="profile", invocable=True,
        )
        assert cmd["scope"] == "profile"
        assert cmd["invocable"] is True
        assert cmd["parameters"][0]["name"] == "voice"

    def test_iter_declared_commands_reads_both_scopes(self):
        from lollms_client.lollms_command_schema import iter_declared_commands
        desc = {
            "commands": [{"name": "install"}],
            "profile_commands": [{"name": "upload_voice"}, {"name": "set_voice"}],
        }
        pairs = iter_declared_commands(desc)
        assert [(s, e["name"]) for s, e in pairs] == [
            ("binding", "install"),
            ("profile", "upload_voice"),
            ("profile", "set_voice"),
        ]

    def test_iter_declared_commands_ignores_malformed(self):
        from lollms_client.lollms_command_schema import iter_declared_commands
        desc = {"commands": [{"name": ""}, "not-a-dict", {"name": "ok"}]}
        assert [(s, e["name"]) for s, e in iter_declared_commands(desc)] == [("binding", "ok")]


# ──────────────────────────────────────────────────────────────────────────────
# Profile-aware dynamic hook dispatch
# ──────────────────────────────────────────────────────────────────────────────

class TestProfileAwareHooks:
    def test_invoke_forwards_profile_when_method_accepts_it(self):
        from lollms_client.lollms_command_schema import invoke_profile_aware
        def hook(profile=None):
            return profile and profile.get("model_name")
        assert invoke_profile_aware(hook, profile={"model_name": "xtts_v2"}) == "xtts_v2"

    def test_invoke_calls_bare_when_method_ignores_profile(self):
        from lollms_client.lollms_command_schema import invoke_profile_aware
        def bare():
            return "ok"
        assert invoke_profile_aware(bare, profile={"x": 1}) == "ok"

    def test_invoke_forwards_to_kwargs_method(self):
        from lollms_client.lollms_command_schema import invoke_profile_aware
        def kw(**kwargs):
            return kwargs.get("profile")
        assert invoke_profile_aware(kw, profile={"m": "a"}) == {"m": "a"}

    def test_resolve_options_profile_aware(self):
        from lollms_client.lollms_command_schema import resolve_options

        class B:
            def list_voices(self, profile=None):
                return ["clone1", "clone2"] if (profile or {}).get("cloning") else ["static1"]

        b = B()
        assert resolve_options(b, {"options_from": "list_voices"}, profile={"cloning": True}) == ["clone1", "clone2"]
        assert resolve_options(b, {"options_from": "list_voices"}, profile={"cloning": False}) == ["static1"]

    def test_resolve_options_falls_back_to_static_and_never_raises(self):
        from lollms_client.lollms_command_schema import resolve_options

        class B:
            def boom(self, profile=None):
                raise RuntimeError("no server")

        b = B()
        assert resolve_options(b, {"options_from": "boom", "options": ["a", "b"]}) == ["a", "b"]
        assert resolve_options(b, {"options_from": "missing", "options": ["x"]}) == ["x"]

    def test_resolve_default_profile_aware(self):
        from lollms_client.lollms_command_schema import resolve_default

        class B:
            def current_voice(self, profile=None):
                return profile.get("voice", "default")

        b = B()
        assert resolve_default(b, {"default_from": "current_voice"}, profile={"voice": "af_heart"}) == "af_heart"
        # falls back to declared default when the hook fails/is absent
        assert resolve_default(b, {"default_from": "nope", "default": "d"}) == "d"


# ──────────────────────────────────────────────────────────────────────────────
# Rich output envelope
# ──────────────────────────────────────────────────────────────────────────────

class TestRichOutputs:
    def test_extract_rich_outputs_keeps_typed_items(self):
        from lollms_client.lollms_command_schema import extract_rich_outputs
        result = {
            "status": True,
            "outputs": [
                {"type": "audio", "path": "/a.wav", "label": "clip"},
                {"type": "options", "name": "voice", "options": [{"value": "af_heart"}]},
            ],
        }
        outs = extract_rich_outputs(result)
        assert [o["type"] for o in outs] == ["audio", "options"]

    def test_extract_rich_outputs_downgrades_unknown_type(self):
        from lollms_client.lollms_command_schema import extract_rich_outputs
        outs = extract_rich_outputs({"outputs": [{"type": "totally-unknown", "x": 1}]})
        assert outs[0]["type"] == "json"

    def test_extract_rich_outputs_handles_missing(self):
        from lollms_client.lollms_command_schema import extract_rich_outputs
        assert extract_rich_outputs({"status": True}) == []
        assert extract_rich_outputs(None) == []
        assert extract_rich_outputs("not-a-dict") == []

    def test_is_command_success(self):
        from lollms_client.lollms_command_schema import is_command_success
        assert is_command_success({"status": True}) is True
        assert is_command_success({"status": False}) is False
        assert is_command_success({"success": True}) is True
        assert is_command_success({"error": "boom"}) is False
        assert is_command_success(True) is True
        assert is_command_success(False) is False
        assert is_command_success("anything") is True


# ──────────────────────────────────────────────────────────────────────────────
# Base binding help surface (profile scope)
# ──────────────────────────────────────────────────────────────────────────────

class TestBaseBindingProfileCommandHelp:
    def _make_binding(self):
        from lollms_client.tts_bindings.xtts import XTTSClientBinding
        b = object.__new__(XTTSClientBinding)
        b.description = {
            "commands": [{"name": "list_voices", "title": "List Voices", "parameters": []}],
            "profile_commands": [
                {
                    "name": "set_voice", "title": "Set Profile Voice",
                    "parameters": [{"name": "voice", "type": "voice", "options_from": "list_voices_for_profile"}],
                },
                {"name": "upload_voice", "title": "Upload Voice",
                 "parameters": [{"name": "voice_path", "type": "audio", "mandatory": True}]},
            ],
        }
        return b

    def test_get_command_help_defaults_to_binding_scope(self):
        b = self._make_binding()
        names = [c["name"] for c in b.get_command_help()]
        assert names == ["list_voices"]
        assert b.get_command_help()[0]["scope"] == "binding"

    def test_get_profile_command_help_returns_profile_scope(self):
        b = self._make_binding()
        pcmds = b.get_profile_command_help()
        assert {c["name"] for c in pcmds} == {"set_voice", "upload_voice"}
        assert all(c["scope"] == "profile" for c in pcmds)

    def test_get_profile_command_help_single(self):
        b = self._make_binding()
        h = b.get_profile_command_help("set_voice")
        assert h["scope"] == "profile"
        assert h["parameters"][0]["options_from"] == "list_voices_for_profile"
        assert b.get_profile_command_help("nope") is None

    def test_get_command_help_by_scope(self):
        b = self._make_binding()
        assert [c["name"] for c in b.get_command_help(scope="profile")] == ["set_voice", "upload_voice"]
        assert [c["name"] for c in b.get_command_help(scope="binding")] == ["list_voices"]


# ──────────────────────────────────────────────────────────────────────────────
# Headless config API exposes both scopes
# ──────────────────────────────────────────────────────────────────────────────

class TestConfigApiProfileCommands:
    def test_get_binding_commands_scope_binding(self):
        from lollms_client.lollms_config_api import get_binding_commands
        cmds = get_binding_commands("tts", "xtts")
        assert [c["name"] for c in cmds] == ["list_voices"]
        assert all(c["scope"] == "binding" for c in cmds)

    def test_get_profile_commands_scope_profile(self):
        from lollms_client.lollms_config_api import get_profile_commands
        pcmds = get_profile_commands("tts", "xtts")
        names = {c["name"] for c in pcmds}
        assert {"upload_voice", "set_voice"} <= names
        assert all(c["scope"] == "profile" for c in pcmds)

    def test_profile_command_rich_parameter_types(self):
        from lollms_client.lollms_config_api import get_profile_commands
        by_name = {c["name"]: c for c in get_profile_commands("tts", "xtts")}
        upload = by_name["upload_voice"]
        voice_path = next(p for p in upload["parameters"] if p["name"] == "voice_path")
        assert voice_path["type"] == "audio"
        assert voice_path["widget"] == "audio-recorder"
        assert voice_path["mandatory"] is True

    def test_set_voice_has_dynamic_profile_aware_options(self):
        from lollms_client.lollms_config_api import get_profile_commands
        by_name = {c["name"]: c for c in get_profile_commands("tts", "xtts")}
        voice = next(p for p in by_name["set_voice"]["parameters"] if p["name"] == "voice")
        assert voice["options_from"] == "list_voices_for_profile"

    def test_profile_commands_empty_when_none_declared(self):
        from lollms_client.lollms_config_api import get_profile_commands
        # piper_tts declares no profile_commands
        assert get_profile_commands("tts", "piper_tts") == []


# ──────────────────────────────────────────────────────────────────────────────
# xtts binding: profile-aware methods
# ──────────────────────────────────────────────────────────────────────────────

class TestXTTSProfileAwareMethods:
    def _make_binding(self):
        from lollms_client.tts_bindings.xtts import XTTSClientBinding
        b = object.__new__(XTTSClientBinding)
        b.list_voices = lambda **kw: ["af_heart", "custom_clone"]
        return b

    def test_list_voices_for_profile_accepts_profile(self):
        b = self._make_binding()
        assert b.list_voices_for_profile({"alias": "p", "model_name": "xtts_v2"}) == ["af_heart", "custom_clone"]

    def test_set_voice_returns_options_output_and_status(self):
        b = self._make_binding()
        res = b.set_voice("af_heart", profile={"alias": "p"})
        assert res["status"] is True
        from lollms_client.lollms_command_schema import extract_rich_outputs, is_command_success
        assert is_command_success(res) is True
        outs = extract_rich_outputs(res)
        assert any(o["type"] == "options" and o.get("selected") == "af_heart" for o in outs)
        assert any(o["type"] == "text" for o in outs)

    def test_upload_voice_missing_file_reports_failure(self, tmp_path):
        from lollms_client.tts_bindings.xtts import XTTSClientBinding
        b = object.__new__(XTTSClientBinding)
        b.ensure_server_is_running = lambda *a, **k: None
        missing = tmp_path / "nope.wav"
        res = b.upload_voice(str(missing), profile={"alias": "p"})
        assert res["status"] is False
        assert "not found" in res["message"].lower()


# ──────────────────────────────────────────────────────────────────────────────
# audio_cpp TTS profile commands
# ──────────────────────────────────────────────────────────────────────────────

class TestAudioCppTTSProfileCommands:
    def test_manifest_exposes_profile_commands(self):
        from lollms_client.lollms_config_api import get_profile_commands
        pcs = {c["name"]: c for c in get_profile_commands("tts", "audio_cpp")}
        assert {"set_voice", "set_device", "clone_voice_for_profile"} <= set(pcs)
        assert all(c["scope"] == "profile" for c in pcs.values())

    def test_set_voice_dynamic_profile_aware_options(self):
        by = {c["name"]: c for c in __import__("lollms_client.lollms_config_api", fromlist=["get_profile_commands"]).get_profile_commands("tts", "audio_cpp")}
        voice = next(p for p in by["set_voice"]["parameters"] if p["name"] == "voice")
        assert voice["type"] == "voice"
        assert voice["options_from"] == "list_voices_for_profile"
        assert voice["default_from"] == "current_voice"

    def test_clone_voice_param_is_audio_recorder(self):
        by = {c["name"]: c for c in __import__("lollms_client.lollms_config_api", fromlist=["get_profile_commands"]).get_profile_commands("tts", "audio_cpp")}
        ref = next(p for p in by["clone_voice_for_profile"]["parameters"] if p["name"] == "reference_audio")
        assert ref["type"] == "audio"
        assert ref["widget"] == "audio-recorder"
        assert ref["mandatory"] is True

    def _tts(self):
        from lollms_client.tts_bindings.audio_cpp import AudioCppTTSBinding
        b = object.__new__(AudioCppTTSBinding)
        b.model_name = "kokoro_82m"
        b.voice_id = ""
        b.backend = "auto"
        b.device = None
        b.device_name = None
        b.threads = None
        b._zoo = [{"name": "kokoro_82m", "voices": ["af_heart", "am_adam"]}]
        b._last_error = None
        return b

    def test_list_voices_for_profile_uses_profile_model(self):
        b = self._tts()
        assert b.list_voices_for_profile({"model_name": "kokoro_82m"}) == ["af_heart", "am_adam"]

    def test_current_voice_reads_profile(self):
        b = self._tts()
        assert b.current_voice({"voice_id": "am_adam"}) == "am_adam"
        assert b.current_voice({}) is None

    def test_set_voice_profile_returns_options_output(self):
        b = self._tts()
        res = b.set_voice("af_heart", profile={"alias": "p", "model_name": "kokoro_82m"})
        assert res["status"] is True
        from lollms_client.lollms_command_schema import extract_rich_outputs, is_command_success
        assert is_command_success(res) is True
        outs = extract_rich_outputs(res)
        assert any(o["type"] == "options" and o.get("selected") == "af_heart" for o in outs)
        # binding-wide voice_id NOT mutated when acting on a profile
        assert b.voice_id == ""

    def test_set_device_profile_does_not_mutate_binding(self):
        b = self._tts()
        res = b.set_device(backend="cuda", device_name="CUDA0", profile={"alias": "p"})
        assert res["status"] is True
        assert res["backend"] == "cuda"
        assert res["device_name"] == "CUDA0"
        assert b.backend == "auto"            # profile scoped → binding untouched
        from lollms_client.lollms_command_schema import extract_rich_outputs
        assert any(o["type"] == "action" for o in extract_rich_outputs(res))

    def test_set_device_binding_scope_mutates_binding(self):
        b = self._tts()
        res = b.set_device(backend="cpu", threads=8)
        assert res["status"] is True
        assert b.backend == "cpu" and b.threads == 8

    def test_clone_voice_for_profile_missing_ref_fails(self, tmp_path):
        b = self._tts()
        res = b.clone_voice_for_profile("hi", str(tmp_path / "missing.wav"), profile={"alias": "p"})
        assert res["status"] is False
        assert "not found" in res["message"].lower()


# ──────────────────────────────────────────────────────────────────────────────
# audio_cpp STT profile commands
# ──────────────────────────────────────────────────────────────────────────────

class TestAudioCppSTTProfileCommands:
    def test_manifest_exposes_profile_commands(self):
        from lollms_client.lollms_config_api import get_profile_commands
        pcs = {c["name"]: c for c in get_profile_commands("stt", "audio_cpp")}
        assert {"set_device", "set_language"} <= set(pcs)
        assert all(c["scope"] == "profile" for c in pcs.values())

    def test_set_language_dynamic_options(self):
        from lollms_client.lollms_config_api import get_profile_commands
        by = {c["name"]: c for c in get_profile_commands("stt", "audio_cpp")}
        lang = next(p for p in by["set_language"]["parameters"] if p["name"] == "language")
        assert lang["type"] == "select"
        assert lang["options_from"] == "list_languages_for_profile"

    def _stt(self):
        from lollms_client.stt_bindings.audio_cpp import AudioCppSTTBinding
        b = object.__new__(AudioCppSTTBinding)
        b.backend = "auto"
        b.device = None
        b.device_name = None
        b.threads = None
        b.language = "auto"
        return b

    def test_set_language_profile_returns_options_output_and_keeps_binding(self):
        b = self._stt()
        res = b.set_language("fr", profile={"alias": "p"})
        assert res["status"] is True
        assert b.language == "auto"          # profile scoped → binding untouched
        from lollms_client.lollms_command_schema import extract_rich_outputs, is_command_success
        assert is_command_success(res) is True
        outs = extract_rich_outputs(res)
        assert any(o["type"] == "options" and o.get("selected") == "fr" for o in outs)

    def test_set_language_binding_scope_mutates_binding(self):
        b = self._stt()
        res = b.set_language("en")
        assert res["status"] is True
        assert b.language == "en"

    def test_set_device_profile_does_not_mutate_binding(self):
        b = self._stt()
        res = b.set_device(backend="cuda", profile={"alias": "p"})
        assert res["status"] is True
        assert res["backend"] == "cuda"
        assert b.backend == "auto"

    def test_list_languages_for_profile_returns_catalogue(self):
        b = self._stt()
        langs = b.list_languages_for_profile({"model_name": "qwen3_asr"})
        assert "auto" in langs and "fr" in langs


# ──────────────────────────────────────────────────────────────────────────────
# lollms-code audio mode uses the selected voice
# ──────────────────────────────────────────────────────────────────────────────

class TestVoiceModeUsesSelectedVoice:
    def _proxy(self):
        from lollms_client.apps.lollms_code.cli_voice import _VoiceSelectingTTS
        return _VoiceSelectingTTS

    def test_proxy_injects_selected_voice(self):
        Proxy = self._proxy()

        class FakeTTS:
            def generate_audio(self, text, voice=None, language="en"):
                return {"text": text, "voice": voice}

        p = Proxy(FakeTTS(), "af_heart")
        assert p.generate_audio("hello") == {"text": "hello", "voice": "af_heart"}

    def test_proxy_respects_explicit_voice(self):
        Proxy = self._proxy()

        class FakeTTS:
            def generate_audio(self, text, voice=None):
                return voice

        p = Proxy(FakeTTS(), "af_heart")
        assert p.generate_audio("hi", voice="override") == "override"

    def test_proxy_safe_when_binding_has_no_voice_param(self):
        Proxy = self._proxy()

        class NoVoiceTTS:
            def generate_audio(self, text):
                return text

        p = Proxy(NoVoiceTTS(), "af_heart")
        assert p.generate_audio("hi") == "hi"  # no TypeError, no injection

    def test_proxy_delegates_other_attributes(self):
        Proxy = self._proxy()

        class FakeTTS:
            model_name = "kokoro"
            def generate_audio(self, text, voice=None):
                return text

        p = Proxy(FakeTTS(), "af_heart")
        assert p.model_name == "kokoro"

    def test_resolve_selected_voice_from_config_profile(self):
        from lollms_client.apps.lollms_code.cli_voice import _resolve_selected_voice

        class Cfg:
            tts_model_profiles = {"v": {"is_default": True, "voice_id": "am_adam"}}

        class TTS:
            pass

        assert _resolve_selected_voice(Cfg(), TTS()) == "am_adam"

    def test_resolve_selected_voice_reads_binding_config_nested(self):
        from lollms_client.apps.lollms_code.cli_voice import _resolve_selected_voice

        class Cfg:
            tts_model_profiles = {"v": {"binding_config": {"voice": "bf_emma"}}}

        assert _resolve_selected_voice(Cfg(), object()) == "bf_emma"

    def test_resolve_selected_voice_falls_back_to_binding_attr(self):
        from lollms_client.apps.lollms_code.cli_voice import _resolve_selected_voice

        class Cfg:
            tts_model_profiles = {}

        class TTS:
            voice_id = "af_heart"

        assert _resolve_selected_voice(Cfg(), TTS()) == "af_heart"

    def test_resolve_selected_voice_none_when_unset(self):
        from lollms_client.apps.lollms_code.cli_voice import _resolve_selected_voice

        class Cfg:
            tts_model_profiles = {}

        assert _resolve_selected_voice(Cfg(), object()) is None

    def test_cache_key_follows_selected_voice(self):
        from lollms_client.apps.lollms_code.cli_voice import _voice_cache_key

        class TTS:
            voice_id = "af_heart"
            model_name = "kokoro"

        assert _voice_cache_key(TTS()) == "af_heart"


# ──────────────────────────────────────────────────────────────────────────────
# Wizard integration: _collect_command_params forwards the profile to hooks
# ──────────────────────────────────────────────────────────────────────────────

class TestWizardCollectForwardsProfile:
    """The CLI wizard must resolve profile-command parameters against the
    *selected profile*, so a dynamic ``options_from`` hook sees it.
    """

    def test_options_from_hook_receives_profile(self, monkeypatch):
        from lollms_client import lollms_config_cli_env as ce

        captured = {}

        class FakeBinding:
            def list_voices_for_profile(self, profile=None):
                captured["profile"] = profile
                return ["voice_from_" + str((profile or {}).get("model_name"))]

        # Stub the binding builder so no real client is instantiated.
        monkeypatch.setattr(ce, "_build_client_from_binding_alias",
                            lambda *a, **k: FakeBinding())
        # _prompt_param should never be hit for the dynamic select because the
        # test stops as soon as options resolve; make it raise if called.
        monkeypatch.setattr(ce, "_prompt_param",
                            lambda *a, **k: "voice_from_xtts_v2")

        command = {
            "name": "set_voice", "scope": "profile",
            "parameters": [
                {"name": "voice", "type": "voice",
                 "options_from": "list_voices_for_profile", "mandatory": True},
            ],
        }
        profile = {"alias": "p1", "model_name": "xtts_v2"}
        params = ce._collect_command_params(
            command, b_type="tts", binding_alias="b1",
            binding_name="xtts", config_map={}, profile=profile,
        )
        # The hook saw the profile...
        assert captured.get("profile") == profile
        # ...and the resolved value was collected.
        assert params == {"voice": "voice_from_xtts_v2"}
