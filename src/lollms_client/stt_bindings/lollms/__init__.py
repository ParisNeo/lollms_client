# lollms_client/stt_bindings/lollms/__init__.py
import requests
import base64
from pathlib import Path
from lollms_client.lollms_stt_binding import LollmsSTTBinding
from typing import Optional, List, Union
from ascii_colors import trace_exception, ASCIIColors
import json 

# Defines the binding name for the manager
BindingName = "LollmsSTTBinding_Impl"

class LollmsSTTBinding_Impl(LollmsSTTBinding):
    """Concrete implementation of the LollmsSTTBinding for the standard LOLLMS server."""

    def __init__(self,
                 **kwargs
                 ):
        """
        Initialize the LOLLMS STT binding.

        Args:
            host_address (Optional[str]): Host address for the LOLLMS service.
            model_name (Optional[str]): Default STT model identifier.
            service_key (Optional[str]): Authentication key (currently unused by default LOLLMS STT).
            verify_ssl_certificate (bool): Whether to verify SSL certificates.
        """
        super().__init__("lollms")

        global requests
        import pipmaster as pm
        pm.ensure_packages(["requests"])
        import requests as _requests
        requests = _requests

        self.host_address=kwargs.get("host_address")
        self.model_name=kwargs.get("model_name")
        self.service_key=kwargs.get("service_key")
        self.verify_ssl_certificate=kwargs.get("verify_ssl_certificate")

    def transcribe_audio(
        self,
        audio_source,
        model=None,
        progress_callback=None,
        timestamp: bool = False,
        time_granularity: str = "seconds",
        **kwargs,
    ) -> str:
        """
        Transcribe audio through the LOLLMS server STT endpoint.

        Accepts a filesystem path, ``Path``, or raw ``bytes``. The audio is
        base64-encoded and POSTed to ``{host}/transcribe_audio``. When
        ``timestamp`` is requested, the server's structured ``segments`` (if
        returned) are rendered via :func:`compose_transcript`; otherwise the
        plain ``text`` field is returned.

        Args:
            audio_source: Path to the audio file or raw audio bytes.
            model: STT model identifier (overrides the binding default).
            progress_callback: Optional ``fn(fraction, info)`` progress reporter.
            timestamp: Prefix each line with its ``[HH:MM:SS]`` offset.
            time_granularity: ``"seconds"`` or ``"milliseconds"``.
            **kwargs: Forwarded extras (e.g. ``language``).

        Returns:
            The transcribed text, formatted per the requested toggles.
        """
        from lollms_client.lollms_stt_binding import compose_transcript

        if not self.host_address:
            raise ValueError(
                "The lollms STT binding requires a 'host_address' (server URL)."
            )

        if progress_callback:
            try:
                progress_callback(0.0, "Preparing audio...")
            except Exception:
                pass

        if isinstance(audio_source, (str, Path)):
            audio_path = Path(audio_source)
            if not audio_path.exists():
                raise FileNotFoundError(f"Audio file not found at: {audio_source}")
            audio_bytes = audio_path.read_bytes()
            filename_hint = audio_path.name
        elif isinstance(audio_source, bytes):
            audio_bytes = audio_source
            filename_hint = kwargs.get("filename") or "audio.wav"
        else:
            raise ValueError("audio_source must be str, Path, or bytes")

        payload = {
            "audio_b64": base64.b64encode(audio_bytes).decode("utf-8"),
            "model_name": model or self.model_name,
            "language": kwargs.get("language"),
            "filename": filename_hint,
        }
        headers = {"Content-Type": "application/json"}
        if self.service_key:
            headers["Authorization"] = f"Bearer {self.service_key}"

        endpoint = f"{self.host_address.rstrip('/')}/transcribe_audio"
        if progress_callback:
            try:
                progress_callback(0.5, "Transcribing on server...")
            except Exception:
                pass

        try:
            response = requests.post(
                endpoint, json=payload, headers=headers,
                verify=self.verify_ssl_certificate if self.verify_ssl_certificate is not None else True,
                timeout=3600,
            )
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as exc:
            trace_exception(exc)
            raise RuntimeError(f"LOLLMS STT request failed: {exc}") from exc

        if progress_callback:
            try:
                progress_callback(1.0, "Done.")
            except Exception:
                pass

        if isinstance(data, dict):
            segments = data.get("segments")
            if segments:
                return compose_transcript(
                    segments,
                    timestamp=timestamp,
                    granularity=time_granularity,
                )
            text = data.get("text", "")
            return compose_transcript(
                [{"start": 0.0, "end": 0.0, "text": text}],
                timestamp=timestamp,
                granularity=time_granularity,
            )
        return compose_transcript(
            [{"start": 0.0, "end": 0.0, "text": str(data)}],
            timestamp=timestamp,
            granularity=time_granularity,
        )

    def is_local(self) -> bool:
        return False

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        return True

    def has_active_resources(self) -> bool:
        return False

    def get_loaded_models(self) -> List[str]:
        return [self.model_name] if self.model_name else []

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        return True

    def install_model(self, model_name: str, **kwargs) -> dict:
        return {"status": False, "message": "Remote STT binding; models are managed server-side."}

    def list_models(self, **kwargs) -> List[str]:
        """
        Lists available STT models using an assumed LOLLMS /list_stt_models endpoint.

        Args:
            **kwargs: Additional parameters (currently unused).

        Returns:
            List[str]: List of STT model identifiers. Returns empty list on failure.
        """
        endpoint = f"{self.host_address}/list_stt_models" # Assumed endpoint
        headers = {'Content-Type': 'application/json'}
        if self.service_key:
            headers['Authorization'] = f'Bearer {self.service_key}'

        try:
            response = requests.get(endpoint, headers=headers, verify=self.verify_ssl_certificate)
            response.raise_for_status()
            models_data = response.json()
            if "error" in models_data:
                 ASCIIColors.error(f"Error listing STT models from server: {models_data['error']}")
                 return [] # Fallback
            return models_data.get("models", []) # Default if key missing
        except requests.exceptions.RequestException as e:
            ASCIIColors.error(f"Couldn't list STT models due to connection error: {e}")
            trace_exception(e)
            return [] # Fallback
        except json.JSONDecodeError as e:
            ASCIIColors.error(f"Couldn't parse STT models response from server: {e}")
            trace_exception(e)
            return [] # Fallback
        except Exception as e:
            ASCIIColors.error(f"An unexpected error occurred while listing STT models: {e}")
            trace_exception(e)
            return [] # Fallback
