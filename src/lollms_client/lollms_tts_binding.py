from abc import abstractmethod
import importlib
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Callable
import yaml
from ascii_colors import trace_exception
from lollms_client.lollms_base_binding import LollmsBaseBinding

class LollmsTTSBinding(LollmsBaseBinding):
    def __init__(self,
                 binding_name: str = "unknown",
                 debug:Optional[bool] = False,
                 **kwargs):
        super().__init__(binding_name=binding_name, debug=debug, **kwargs)
        self.settings = kwargs

    @abstractmethod
    def generate_audio(self,
                       text: str,
                       voice: Optional[str] = None,
                       **kwargs) -> bytes:
        pass

    def generate_speech(self,
                        text: str,
                        voice: Optional[str] = None,
                        **kwargs) -> bytes:
        """Alias of :meth:`generate_audio` — the historical LoLLMS speech name.

        The canonical abstract method is ``generate_audio``; several long-lived
        bindings (audio_cpp, piper, …) expose ONLY that name, while the chat
        speech tag / doctrine calls ``generate_speech``. This bridge makes every
        TTS binding answer to both, so a healthy binding is never reported as
        "no TTS engine available".
        """
        return self.generate_audio(text, voice=voice, **kwargs)

    @abstractmethod
    def list_voices(self, **kwargs) -> List[str]:
        """Return the list of voice identifiers this binding can synthesize with.

        Every concrete TTS binding MUST implement this. The list may be a static
        catalogue (cloud APIs, browser synthesis) or a live catalogue queried
        from a local daemon (XTTS, Piper, Bark, ...).
        """
        pass

    def list_voices_for_profile(self, profile: Optional[Dict[str, Any]] = None) -> List[str]:
        """Profile-aware ``options_from`` / ``co_commands`` hook.

        Dispatched by ``lollms_command_schema.invoke_profile_aware`` when a
        profile command declares ``options_from: list_voices_for_profile`` or a
        ``co_commands`` entry to render the live voice catalogue.

        The default implementation simply delegates to :meth:`list_voices`;
        bindings that can narrow the catalogue per profile (e.g. per model)
        override it.
        """
        voices = self.list_voices()
        return [v for v in voices if isinstance(v, str) and v.strip()]

    @abstractmethod
    def list_models(self, **kwargs) -> List[str]:
        pass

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

    def get_settings(self, **kwargs) -> Dict[str, Any]:
        return self.settings

    def set_settings(self, settings: Dict[str, Any], **kwargs) -> bool:
        self.settings.update(settings)
        return True

class LollmsTTSBindingManager:
    def __init__(self, tts_bindings_dir: Union[str, Path] = Path(__file__).parent / "tts_bindings"):
        self.tts_bindings_dir = Path(tts_bindings_dir)
        self.available_bindings = {}

    def _load_binding(self, binding_name: str):
        binding_dir = self.tts_bindings_dir / binding_name
        if binding_dir.is_dir() and (binding_dir / "__init__.py").exists():
            try:
                module = importlib.import_module(f"lollms_client.tts_bindings.{binding_name}")
                binding_class = getattr(module, module.BindingName)
                self.available_bindings[binding_name] = binding_class
            except Exception as e:
                trace_exception(e)
                print(f"Failed to load TTS binding {binding_name}: {str(e)}")
    def create_binding(self, 
                      binding_name: str,
                      **kwargs) -> Optional[LollmsTTSBinding]:
        """
        Create an instance of a specific binding.
        """
        if binding_name not in self.available_bindings:
            self._load_binding(binding_name)
        
        binding_class = self.available_bindings.get(binding_name)
        if binding_class:
            return binding_class(**kwargs)
        return None


    @staticmethod
    def _get_fallback_description(binding_name: str) -> Dict:
        return {
            "binding_name": binding_name,
            "title": binding_name.replace("_", " ").title(),
            "author": "Unknown",
            "version": "N/A",
            "description": f"A binding for {binding_name}. No description.yaml file was found.",
            "input_parameters": [
                 {
                    "name": "model_name",
                    "type": "str",
                    "description": "The model name or ID to be used.",
                    "mandatory": False,
                    "default": ""
                }
            ],
            "generate_audio_parameters": []
        }

    @staticmethod
    def get_bindings_list(tts_bindings_dir: Union[str, Path]) -> List[Dict]:
        bindings_dir = Path(tts_bindings_dir)
        if not bindings_dir.is_dir():
            return []

        bindings_list = []
        for binding_folder in bindings_dir.iterdir():
            if binding_folder.is_dir() and (binding_folder / "__init__.py").exists():
                binding_name = binding_folder.name
                description_file = binding_folder / "description.yaml"
                
                binding_info = {}
                if description_file.exists():
                    try:
                        with open(description_file, 'r', encoding='utf-8') as f:
                            binding_info = yaml.safe_load(f)
                        binding_info['binding_name'] = binding_name
                    except Exception as e:
                        print(f"Error loading description.yaml for {binding_name}: {e}")
                        binding_info = LollmsTTSBindingManager._get_fallback_description(binding_name)
                else:
                    binding_info = LollmsTTSBindingManager._get_fallback_description(binding_name)
                
                bindings_list.append(binding_info)

        return sorted(bindings_list, key=lambda b: b.get('title', b['binding_name']))

    def get_available_bindings(self) -> list[str]:
        return [binding_dir.name for binding_dir in self.tts_bindings_dir.iterdir()
                if binding_dir.is_dir() and (binding_dir / "__init__.py").exists()]

def get_available_bindings(tts_bindings_dir: Union[str, Path] = None) -> List[Dict]:
    if tts_bindings_dir is None:
        tts_bindings_dir = Path(__file__).resolve().parent / "tts_bindings"
    return LollmsTTSBindingManager.get_bindings_list(tts_bindings_dir)

def list_binding_models(tts_binding_name: str, tts_binding_config: Optional[Dict[str, any]]|None = None, tts_bindings_dir: str|Path = Path(__file__).parent / "tts_bindings") -> List[Dict]:
    """
    Lists all available models for a specific binding.
    """
    binding = LollmsTTSBindingManager(tts_bindings_dir).create_binding(
        binding_name=tts_binding_name,
        **{
            k: v
            for k, v in (tts_binding_config or {}).items()
            if k != "binding_name"
        }
    )

    return binding.list_models() if binding else []
