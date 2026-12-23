# lollms_client/lollms_stt_binding.py
from abc import abstractmethod
import importlib
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Callable
from ascii_colors import trace_exception
import yaml
from lollms_client.lollms_base_binding import LollmsBaseBinding

#: Signature of an optional progress callback:
#:     fn(fraction: float [0..1], info: Optional[str])
ProgressCallback = Callable[[float, Optional[str]], None]

#: Supported time-granularity tokens for timestamped output.
TIME_GRANULARITY_SECONDS = "seconds"
TIME_GRANULARITY_MILLISECONDS = "milliseconds"
_DEFAULT_TIME_GRANULARITY = TIME_GRANULARITY_SECONDS


def format_time(t: float, granularity: str = _DEFAULT_TIME_GRANULARITY) -> str:
    """
    Format a relative time offset (in seconds) as a timestamp string.

    Args:
        t: Offset in seconds (negatives are clamped to 0).
        granularity: ``"seconds"`` -> ``HH:MM:SS``;
            ``"milliseconds"`` -> ``HH:MM:SS.mmm``.

    Returns:
        The formatted timestamp.
    """
    t = max(0.0, float(t))
    total_ms = int(round(t * 1000.0))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    seconds, millis = divmod(rem_ms, 1000)
    if granularity == TIME_GRANULARITY_MILLISECONDS:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _bulk_join(segments: List[Dict[str, Any]], silence_gap_s: float = 0.8) -> str:
    """
    Join segments into a single flowing paragraph.

    A pause longer than ``silence_gap_s`` between two consecutive segments is
    rendered as a sentence period; shorter gaps become a single space. The
    paragraph always ends with terminal punctuation, so pauses remain readable
    without any inline timing markers.

    Args:
        segments: Segments with ``start``, ``end`` and ``text`` keys.
        silence_gap_s: Minimum inter-segment gap (seconds) treated as a pause.

    Returns:
        The joined paragraph.
    """
    parts: List[str] = []
    prev_end: Optional[float] = None
    for seg in segments:
        seg_text = str(seg.get("text", "")).strip()
        if not seg_text:
            continue
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        if prev_end is not None:
            gap = start - prev_end
            parts.append(". " if gap >= silence_gap_s else " ")
        parts.append(seg_text)
        prev_end = end
    joined = "".join(parts).strip()
    if joined and joined[-1] not in ".!?\u2026":
        joined += "."
    return joined


def compose_transcript(
    segments: List[Dict[str, Any]],
    *,
    timestamp: bool = False,
    granularity: str = _DEFAULT_TIME_GRANULARITY,
    diarize: bool = False,
) -> str:
    """
    Render transcription segments into the requested output format.

    The two toggles compose orthogonally:

    timestamp    diarize      Output
    ``False``    ``False``    One flowing paragraph (a sentence period per
                              silence gap). See :func:`_bulk_join`.
    ``True``     ``False``    One ``[HH:MM:SS] text`` line per segment.
    ``False``    ``True``     ``<speaker>`` blocks, plain text lines; consecutive
                              turns by the same speaker merge under one header.
    ``True``     ``True``     ``<speaker>`` blocks, each line prefixed with its
                              ``[HH:MM:SS]`` offset.

    Args:
        segments: List of ``{"start", "end", "text", "speaker"?}`` dicts.
        timestamp: Enable per-segment time prefixes.
        granularity: ``"seconds"`` or ``"milliseconds"`` (ignored without
            ``timestamp``).
        diarize: Wrap output in ``<speaker>`` blocks using the ``speaker`` key.

    Returns:
        The rendered transcript (empty string when no textual segments exist).
    """
    if not segments:
        return ""

    clean = [
        {
            "start": float(s.get("start", 0.0)),
            "end": float(s.get("end", 0.0)),
            "text": str(s.get("text", "")).strip(),
            "speaker": s.get("speaker"),
        }
        for s in segments
        if str(s.get("text", "")).strip()
    ]
    if not clean:
        return ""

    if not diarize:
        if not timestamp:
            return _bulk_join(clean)
        return "\n".join(
            f"[{format_time(s['start'], granularity)}] {s['text']}" for s in clean
        )

    # Diarized (optionally + timestamped). Merge consecutive same-speaker turns.
    blocks: List[Dict[str, Any]] = []
    for seg in clean:
        speaker = seg["speaker"] or "Speaker 1"
        if blocks and blocks[-1]["speaker"] == speaker:
            blocks[-1]["lines"].append(seg)
            blocks[-1]["end"] = seg["end"]
        else:
            blocks.append(
                {"speaker": speaker, "lines": [seg], "start": seg["start"], "end": seg["end"]}
            )

    rendered: List[str] = []
    for block in blocks:
        rendered.append(f"<{block['speaker']}>")
        for seg in block["lines"]:
            if timestamp:
                rendered.append(f"[{format_time(seg['start'], granularity)}] {seg['text']}")
            else:
                rendered.append(seg["text"])
        rendered.append(f"</{block['speaker']}>")
    return "\n".join(rendered).strip()


class LollmsSTTBinding(LollmsBaseBinding):
    """Abstract base class for all LOLLMS Speech-to-Text bindings."""

    def __init__(self,
                 binding_name:str="unknown",
                 debug:Optional[bool] = False,
                 **kwargs):
        """
        Initialize the LollmsSTTBinding base class.
        """
        super().__init__(binding_name=binding_name, debug=debug, **kwargs)

    @abstractmethod
    def transcribe_audio(
        self,
        audio_source: Union[str, Path, bytes],
        model: Optional[str] = None,
        progress_callback: Optional[ProgressCallback] = None,
        timestamp: bool = False,
        time_granularity: str = "seconds",
        **kwargs,
    ) -> str:
        """
        Transcribes the audio source into text.

        Implementations may accept these optional generation attributes:
          - progress_callback: ``fn(fraction, info)`` for progress reporting,
            especially relevant for large files split into chunks.
          - timestamp: when True, prefix each output line with its offset from
            the file start as ``[HH:MM:SS] text``. When False, collapse the
            transcript into a single flowing paragraph.
          - time_granularity: "seconds" (HH:MM:SS) or "milliseconds"
            (HH:MM:SS.mmm). Ignored when timestamp is False.

        Args:
            audio_source (Union[str, Path, bytes]): Path to the audio file or raw audio bytes.
            model (Optional[str]): The model to use for transcription.
            progress_callback (Optional[ProgressCallback]): Progress reporter.
            timestamp (bool): Enable per-line time prefixes.
            time_granularity (str): "seconds" or "milliseconds".
            **kwargs: Additional parameters.

        Returns:
            str: The transcribed text, formatted per the requested toggles.
        """
        pass

    def transcribe_audio_with_diarization(
        self,
        audio_source: Union[str, Path, bytes],
        participants: Optional[List[str]] = None,
        voice_samples: Optional[Dict[str, Union[str, Path, bytes]]] = None,
        model: Optional[str] = None,
        progress_callback: Optional[ProgressCallback] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Transcribes the audio source with speaker diarization, identifying distinct
        speakers and mapping them to participant names or known voice samples.

        Args:
            audio_source (Union[str, Path, bytes]): Audio path or raw bytes.
            participants (Optional[List[str]]): List of speaker names in order of appearance.
                If fewer names are provided than detected voices (or if omitted),
                remaining voices are named "Speaker 1", "Speaker 2", etc.
            voice_samples (Optional[Dict[str, Union[str, Path, bytes]]]): Reference voice
                samples mapping speaker names to audio clips for biometric matching.
            model (Optional[str]): The model to use.
            **kwargs: Additional arguments.

        Returns:
            List[Dict[str, Any]]: List of dialogue turns, e.g.:
                [
                    {
                        "speaker": "Alice",
                        "start": 0.0,
                        "end": 4.5,
                        "text": "Hello everyone."
                    },
                    ...
                ]
        """
        # Default fallback for bindings without native diarization
        text = self.transcribe_audio(
            audio_source,
            model=model,
            progress_callback=progress_callback,
            **kwargs,
        )
        default_speaker = participants[0] if (participants and len(participants) > 0) else "Speaker 1"
        if not text:
            return []
        return [{
            "speaker": default_speaker,
            "start": 0.0,
            "end": 0.0,
            "text": text.strip()
        }]

    def transcribe_diarized_text(
        self,
        audio_source: Union[str, Path, bytes],
        participants: Optional[List[str]] = None,
        voice_samples: Optional[Dict[str, Union[str, Path, bytes]]] = None,
        model: Optional[str] = None,
        progress_callback: Optional[ProgressCallback] = None,
        timestamp: bool = False,
        time_granularity: str = _DEFAULT_TIME_GRANULARITY,
        **kwargs,
    ) -> str:
        """
        Diarize audio and render the result as a formatted string.

        This is a concrete convenience wrapper (available to every binding) that
        calls :meth:`transcribe_audio_with_diarization` and then
        :func:`compose_transcript`. The output-format toggles compose exactly as
        documented there:

          - ``timestamp=False`` → ``<speaker>`` blocks, plain text lines.
          - ``timestamp=True``  → ``<speaker>`` blocks, each line prefixed with
                                  its ``[HH:MM:SS]`` offset.

        Args:
            audio_source: Audio path or raw bytes.
            participants: Speaker names in order of appearance.
            voice_samples: Reference voice samples for biometric matching.
            model: The model to use.
            progress_callback: Optional ``fn(fraction, info)`` progress reporter.
            timestamp: Enable per-line time prefixes.
            time_granularity: ``"seconds"`` or ``"milliseconds"``.
            **kwargs: Forwarded to :meth:`transcribe_audio_with_diarization`.

        Returns:
            The diarized transcript formatted per the requested toggles.
        """
        turns = self.transcribe_audio_with_diarization(
            audio_source,
            participants=participants,
            voice_samples=voice_samples,
            model=model,
            progress_callback=progress_callback,
            **kwargs,
        )
        return compose_transcript(
            turns,
            timestamp=timestamp,
            granularity=time_granularity,
            diarize=True,
        )

    @abstractmethod
    def list_models(self, **kwargs) -> List[str]:
        """
        Lists the available STT models supported by the binding.
        """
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

    # ── Voice summon-word enrollment (wizard command `define_voice_summon`) ──

    def voice_summon_template_path(self):
        """Canonical path of the persisted voice summon-word template."""
        from lollms_client.lollms_voice_detection import summon_template_path
        return summon_template_path(getattr(self, "lollms_data_folder", None) or None)

    def define_voice_summon(
        self,
        summon_word: str = "",
        samples: int = 3,
        sample_seconds: float = 2.0,
        similarity_threshold: float = 0.55,
        sample_files: Optional[List[str]] = None,
        request_input: Optional[Callable] = None,
        callback: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """Enrolls the USER's voice for the summon word (wizard command).

        Records a few samples of the user saying the summon word, embeds them
        into a speaker template and persists it (see
        :func:`lollms_voice_detection.summon_template_path`). The resulting
        :class:`~lollms_client.lollms_voice_detection.WakeWordDetector` matches
        the template by speaker-embedding similarity, so it triggers on *this*
        user's voice and not on other voices or ambient noise.

        Args:
            summon_word: The word/phrase the user will say (asked if empty).
            samples: How many recordings to take (>= 1).
            sample_seconds: Duration of each recording.
            similarity_threshold: Detector trigger threshold (0..1).
            sample_files: Optional list of pre-recorded WAV paths (skips the
                microphone — handy for scripting/tests).
            request_input: Optional wizard hook ``spec -> str`` used mid-run.
            callback: Optional progress hook ``fn(fraction, info)``.
        """
        from lollms_client.lollms_voice_detection import (
            WakeWordDetector,
            record_audio_clip,
        )

        def _progress(fraction: float, info: str) -> None:
            if callable(callback):
                try:
                    callback(fraction, info)
                except Exception:
                    pass

        # 1. Ask for the summon word when it wasn't supplied.
        word = (summon_word or "").strip()
        if not word and callable(request_input):
            try:
                word = str(
                    request_input({
                        "type": "text",
                        "title": "Voice summon word",
                        "prompt": "Type the word/phrase you will say to summon the assistant (e.g. 'Hey Lollms'):",
                    }) or ""
                ).strip()
            except Exception:
                word = ""
        if not word:
            return {"status": False, "message": "No summon word provided — enrollment cancelled."}

        count = max(1, int(samples))
        clips: List[bytes] = []

        # 2. Collect samples — from WAV files when supplied, else from the mic.
        if sample_files:
            for path in sample_files:
                try:
                    data = Path(str(path)).expanduser().read_bytes()
                except Exception as exc:
                    return {"status": False, "message": f"Could not read sample '{path}': {exc}"}
                clips.append(data)
        else:
            for i in range(count):
                _progress(i / (count + 1), f"Recording sample {i + 1}/{count} — say “{word}” now…")
                try:
                    clips.append(record_audio_clip(sample_seconds))
                except Exception as exc:
                    return {"status": False, "message": f"Recording failed: {exc}"}

        # 3. Build the speaker template from the samples.
        _progress(count / (count + 1), "Building the speaker template…")
        detector = WakeWordDetector(
            similarity_threshold=similarity_threshold,
            summon_word=word,
        )
        good = 0
        for clip in clips:
            if detector.add_template_sample(clip):
                good += 1
        if good == 0 or not detector.has_template:
            return {
                "status": False,
                "message": (
                    "The recordings were too short/silent to build a speaker template "
                    f"(need at least ~0.25 s of voiced audio per sample; got {len(clips)} clip(s))."
                ),
            }

        # 4. Persist the template.
        path = self.voice_summon_template_path()
        try:
            detector.save(path)
        except Exception as exc:
            return {"status": False, "message": f"Could not save the template to '{path}': {exc}"}
        _progress(1.0, "Voice summon word enrolled.")
        return {
            "status": True,
            "message": (
                f"Voice summon word '{word}' enrolled from {good}/{len(clips)} sample(s). "
                f"Template saved to: {path}"
            ),
            "summon_word": word,
            "template_path": str(path),
            "samples": good,
        }

    def load_voice_summon_detector(self):
        """Loads the persisted summon-word detector, or ``None`` if not enrolled."""
        from lollms_client.lollms_voice_detection import WakeWordDetector
        path = self.voice_summon_template_path()
        if not path.is_file():
            return None
        try:
            return WakeWordDetector.load(path)
        except Exception:
            return None

    def clear_voice_summon(self) -> Dict[str, Any]:
        """Deletes the persisted summon-word template (un-enrolls the user)."""
        path = self.voice_summon_template_path()
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            return {"status": False, "message": f"Could not delete '{path}': {exc}"}
        return {"status": True, "message": f"Voice summon template removed ({path})."}

class LollmsSTTBindingManager:
    """Manages STT binding discovery and instantiation."""

    def __init__(self, stt_bindings_dir: Union[str, Path] = Path(__file__).parent / "stt_bindings"):
        self.stt_bindings_dir = Path(stt_bindings_dir)
        self.available_bindings = {}

    def _load_binding(self, binding_name: str):
        """Dynamically load a specific STT binding implementation."""
        binding_dir = self.stt_bindings_dir / binding_name
        if binding_dir.is_dir() and (binding_dir / "__init__.py").exists():
            try:
                module = importlib.import_module(f"lollms_client.stt_bindings.{binding_name}")
                binding_class = getattr(module, module.BindingName) # Assumes BindingName is defined
                self.available_bindings[binding_name] = binding_class
            except Exception as e:
                trace_exception(e)
                print(f"Failed to load STT binding {binding_name}: {str(e)}")

    def create_binding(self,
                      binding_name: str,
                      host_address: Optional[str] = None,
                      model_name: Optional[str] = None,
                      service_key: Optional[str] = None,
                      verify_ssl_certificate: bool = True,
                      **kwargs) -> Optional[LollmsSTTBinding]:
        """
        Create an instance of a specific STT binding.
        """
        if binding_name not in self.available_bindings:
            self._load_binding(binding_name)

        binding_class = self.available_bindings.get(binding_name)
        if binding_class:
            try:
                # Merge specific args into kwargs to match unified init
                kwargs.update({
                    "host_address": host_address,
                    "model_name": model_name,
                    "service_key": service_key,
                    "verify_ssl_certificate": verify_ssl_certificate
                })
                return binding_class(**kwargs)
            except Exception as e:
                # Surface the FULL exception to stderr (not just str(e)) so the
                # real cause (missing deps, wrong venv, must-inherit mismatch)
                # is never hidden behind a generic "Unknown initialization
                # error". The caller still receives ``None`` for backwards
                # compatibility, but operators can now see WHY.
                trace_exception(e)
                import traceback as _tb
                sys.stderr.write(
                    f"[LollmsSTTBindingManager] Failed to instantiate STT "
                    f"binding '{binding_name}': {type(e).__name__}: {e}\n"
                    f"{_tb.format_exc()}\n"
                )
                sys.stderr.flush()
                return None
        # No class found — either the subpackage is missing or its
        # BindingName symbol could not be resolved. Say so explicitly.
        import sys as _sys
        _sys.stderr.write(
            f"[LollmsSTTBindingManager] STT binding '{binding_name}' was not "
            f"loaded (no class registered). Check that "
            f"{self.stt_bindings_dir / binding_name}/__init__.py exists and "
            f"defines BindingName.\n"
        )
        _sys.stderr.flush()
        return None

    def get_available_bindings(self) -> list[str]:
        """
        Return list of available STT binding names based on subdirectories.
        """
        return [binding_dir.name for binding_dir in self.stt_bindings_dir.iterdir()
                if binding_dir.is_dir() and (binding_dir / "__init__.py").exists()]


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
    def get_bindings_list(stt_bindings_dir: Union[str, Path]) -> List[Dict]:
        bindings_dir = Path(stt_bindings_dir)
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
                        binding_info = LollmsSTTBindingManager._get_fallback_description(binding_name)
                else:
                    binding_info = LollmsSTTBindingManager._get_fallback_description(binding_name)
                
                bindings_list.append(binding_info)

        return sorted(bindings_list, key=lambda b: b.get('title', b['binding_name']))
    

def get_available_bindings(stt_bindings_dir: Union[str, Path] = None) -> List[Dict]:
    if stt_bindings_dir is None:
        stt_bindings_dir = Path(__file__).resolve().parent / "stt_bindings"
    return LollmsSTTBindingManager.get_bindings_list(stt_bindings_dir)

def list_binding_models(stt_binding_name: str, stt_binding_config: Optional[Dict[str, any]]|None = None, stt_bindings_dir: str|Path = Path(__file__).parent / "stt_bindings") -> List[Dict]:
    """
    Lists all available models for a specific binding.
    """
    binding = LollmsSTTBindingManager(stt_bindings_dir).create_binding(
        binding_name=stt_binding_name,
        **{
            k: v
            for k, v in (stt_binding_config or {}).items()
            if k != "binding_name"
        }
    )

    return binding.list_models() if binding else []
