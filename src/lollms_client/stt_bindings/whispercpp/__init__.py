# lollms_client/stt_bindings/whispercpp/__init__.py
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, List, Union, Dict, Any

from ascii_colors import trace_exception, ASCIIColors
# No pipmaster needed here as whisper.cpp is a C++ executable.
# Python dependencies are assumed to be handled by the environment or a higher level.

from lollms_client.lollms_stt_binding import LollmsSTTBinding

BindingName = "WhisperCppSTTBinding"

DEFAULT_WHISPERCPP_EXE_NAMES = ["main", "whisper-cli", "whisper"] # Common names for the executable

class WhisperCppSTTBinding(LollmsSTTBinding):
    def __init__(self,
                 **kwargs): # Catch-all for future compatibility or specific whisper.cpp params

        # Forward kwargs so the base binding can adopt the client-wide
        # ``lollms_data_folder`` resolution policy (default ~/.lollms/data).
        super().__init__(binding_name="whispercpp", **kwargs)

        # --- Extract values from kwargs with defaults ---
        model_path = kwargs.get("model_path")
        whispercpp_exe_path = kwargs.get("whispercpp_exe_path")
        ffmpeg_path = kwargs.get("ffmpeg_path")
        models_search_path = kwargs.get("models_search_path")
        default_language = kwargs.get("default_language", "auto")
        n_threads = kwargs.get("n_threads", 4)
        extra_whisper_args = kwargs.get("extra_whisper_args", [])  # e.g. ["--no-timestamps"]

        self.default_model_name = "base"

        # --- Validate FFMPEG ---
        self.ffmpeg_exe = None
        if ffmpeg_path:
            resolved_ffmpeg_path = Path(ffmpeg_path)
            if resolved_ffmpeg_path.is_file() and os.access(resolved_ffmpeg_path, os.X_OK):
                self.ffmpeg_exe = str(resolved_ffmpeg_path)
            else:
                raise FileNotFoundError(f"Provided ffmpeg_path '{ffmpeg_path}' not found or not executable.")
        else:
            self.ffmpeg_exe = shutil.which("ffmpeg")

        if not self.ffmpeg_exe:
            ASCIIColors.warning("ffmpeg not found in PATH or explicitly provided. Audio conversion will not be possible for non-WAV files or incompatible WAV files.")
            ASCIIColors.warning("Please install ffmpeg and ensure it's in your system's PATH, or provide ffmpeg_path argument.")
            # Not raising an error here, as user might provide perfectly formatted WAV files.

        # --- Validate Whisper.cpp Executable ---
        self.whispercpp_exe = None
        if whispercpp_exe_path:
            resolved_wcpp_path = Path(whispercpp_exe_path)
            if resolved_wcpp_path.is_file() and os.access(resolved_wcpp_path, os.X_OK):
                self.whispercpp_exe = str(resolved_wcpp_path)
            else:
                raise FileNotFoundError(f"Provided whispercpp_exe_path '{whispercpp_exe_path}' not found or not executable.")
        else:
            for name in DEFAULT_WHISPERCPP_EXE_NAMES:
                found_path = shutil.which(name)
                if found_path:
                    self.whispercpp_exe = found_path
                    ASCIIColors.info(f"Found whisper.cpp executable via PATH: {self.whispercpp_exe}")
                    break

        if not self.whispercpp_exe:
            raise FileNotFoundError(
                f"Whisper.cpp executable (tried: {', '.join(DEFAULT_WHISPERCPP_EXE_NAMES)}) not found in PATH or explicitly provided. "
                "Please build/install whisper.cpp (from https://github.com/ggerganov/whisper.cpp) "
                "and ensure its main executable is in your system's PATH or provide its path via whispercpp_exe_path argument."
            )

        # --- Validate Model Path ---
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            # Try to resolve relative to models_search_path if provided and model_path is not absolute
            if models_search_path and not self.model_path.is_absolute() and Path(models_search_path, self.model_path).is_file():
                self.model_path = Path(models_search_path, self.model_path).resolve()
            else:
                raise FileNotFoundError(f"Whisper GGUF model file not found at '{self.model_path}'. Also checked in models_search_path if applicable.")

        self.models_search_path = Path(models_search_path).resolve() if models_search_path else None
        self.default_language = default_language
        self.n_threads = n_threads
        self.extra_whisper_args = extra_whisper_args

        ASCIIColors.green(f"WhisperCppSTTBinding initialized with model: {self.model_path}")

    def _convert_to_wav(self, input_audio_path: Path, output_wav_path: Path) -> bool:
        if not self.ffmpeg_exe:
            ASCIIColors.error("ffmpeg is required for audio conversion but was not found or configured.")
            return False
        try:
            command = [
                self.ffmpeg_exe,
                "-i", str(input_audio_path),
                "-ar", "16000",          # 16kHz sample rate
                "-ac", "1",              # Mono channel
                "-c:a", "pcm_s16le",     # Signed 16-bit PCM little-endian
                "-y",                    # Overwrite output file if it exists
                str(output_wav_path)
            ]
            ASCIIColors.info(f"Converting audio with ffmpeg: {' '.join(command)}")
            # Using Popen to better handle stderr/stdout if needed for detailed logging
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            stdout, stderr = process.communicate()
            
            if process.returncode != 0:
                ASCIIColors.error(f"ffmpeg conversion failed (exit code {process.returncode}).")
                ASCIIColors.error(f"ffmpeg stdout:\n{stdout}")
                ASCIIColors.error(f"ffmpeg stderr:\n{stderr}")
                return False
            ASCIIColors.info(f"ffmpeg conversion successful: {output_wav_path}")
            return True
        except FileNotFoundError: # Handle case where ffmpeg command itself is not found
            ASCIIColors.error(f"ffmpeg command '{self.ffmpeg_exe}' not found. Ensure ffmpeg is installed and in PATH or ffmpeg_path is correct.")
            return False
        except Exception as e:
            ASCIIColors.error(f"An error occurred during ffmpeg conversion: {e}")
            trace_exception(e)
            return False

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
        Transcribe audio using the local whisper.cpp executable.

        Pipeline:
          1. Resolve the input audio (path / ``Path`` / raw ``bytes``).
          2. Convert to 16 kHz mono 16-bit PCM WAV via FFmpeg (skipped when the
             caller asserts ``assume_compatible_wav=True``).
          3. Invoke the whisper.cpp binary with the configured model.
          4. Read the transcript and render it per the output toggles.

        Args:
            audio_source: Path to the audio file or raw audio bytes.
            model: Optional model path/name override.
            progress_callback: Optional ``fn(fraction, info)`` progress reporter.
            timestamp: Prefix each line with its ``[HH:MM:SS]`` offset.
            time_granularity: ``"seconds"`` or ``"milliseconds"``.
            **kwargs: ``language``, ``assume_compatible_wav`` (bool),
                ``word_timestamps`` (bool).

        Returns:
            The transcribed text, formatted per the requested toggles.
        """
        from lollms_client.lollms_stt_binding import compose_transcript

        def _report(frac: float, info: str) -> None:
            if progress_callback:
                try:
                    progress_callback(frac, info)
                except Exception:
                    pass

        _report(0.0, "Preparing audio...")

        # Resolve the model executable target path.
        if model and model != self.model_path.name:
            candidate = Path(model)
            if not candidate.is_absolute() and self.models_search_path:
                candidate = self.models_search_path / model
            if candidate.is_file():
                resolved_model = candidate
            else:
                resolved_model = self.model_path
        else:
            resolved_model = self.model_path

        # Materialise the input to a temp path if it was passed as bytes.
        input_tmp: Optional[Path] = None
        input_path: Optional[Path] = None
        if isinstance(audio_source, (str, Path)):
            input_path = Path(audio_source)
            if not input_path.exists():
                raise FileNotFoundError(f"Audio file not found at: {audio_source}")
        elif isinstance(audio_source, bytes):
            suffix = Path(kwargs.get("filename") or "audio.wav").suffix or ".wav"
            fd, name = tempfile.mkstemp(suffix=suffix)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(audio_source)
            except Exception:
                os.close(fd)
                raise
            input_tmp = Path(name)
            input_path = input_tmp
        else:
            raise ValueError("audio_source must be str, Path, or bytes")

        wav_tmp: Optional[Path] = None
        try:
            assume_compatible = bool(kwargs.get("assume_compatible_wav", False))
            if assume_compatible:
                wav_path = input_path
            else:
                if not self.ffmpeg_exe:
                    raise RuntimeError(
                        "FFmpeg is required to convert audio to the format "
                        "whisper.cpp expects, but it was not found. Provide "
                        "'ffmpeg_path' or install FFmpeg on PATH."
                    )
                fd, wav_name = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                wav_tmp = Path(wav_name)
                _report(0.15, "Converting to WAV (16 kHz mono)...")
                if not self._convert_to_wav(input_path, wav_tmp):
                    raise RuntimeError("FFmpeg audio conversion failed.")
                wav_path = wav_tmp

            language = kwargs.get("language") or self.default_language
            # whisper.cpp writes transcript files with an output prefix; we use
            # a temp prefix and read back the '-nt' (no-timestamps) plain text.
            out_prefix = (wav_tmp or input_path).with_suffix("")
            command = [
                self.whispercpp_exe,
                "-m", str(resolved_model),
                "-f", str(wav_path),
                "-l", str(language),
                "-t", str(self.n_threads),
                "-nt",
                "-otxt",
                "-of", str(out_prefix),
            ]
            if kwargs.get("word_timestamps"):
                command = [c for c in command if c != "-nt"]
            command.extend(self.extra_whisper_args or [])

            _report(0.35, "Running whisper.cpp...")
            ASCIIColors.info(f"Running whisper.cpp: {' '.join(command)}")
            proc = subprocess.run(
                command, capture_output=True, text=True, timeout=kwargs.get("timeout", 3600)
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    "whisper.cpp transcription failed "
                    f"(exit {proc.returncode}): {proc.stderr.strip()[-800:]}"
                )

            transcript_txt = out_prefix.with_suffix(".txt")
            if transcript_txt.exists():
                raw_text = transcript_txt.read_text(encoding="utf-8", errors="ignore").strip()
                try:
                    transcript_txt.unlink(missing_ok=True)
                except Exception:
                    pass
            else:
                # Fall back to stdout when the CLI printed the transcript.
                raw_text = (proc.stdout or "").strip()

            _report(1.0, "Done.")

            if not raw_text:
                return ""
            return compose_transcript(
                [{"start": 0.0, "end": 0.0, "text": raw_text}],
                timestamp=timestamp,
                granularity=time_granularity,
            )
        finally:
            for tmp in (input_tmp, wav_tmp):
                if tmp is not None:
                    try:
                        tmp.unlink(missing_ok=True)
                    except Exception:
                        pass

    def is_local(self) -> bool:
        return True

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        return self.model_path is not None and self.model_path.exists()

    def has_active_resources(self) -> bool:
        return self.model_path is not None and self.model_path.exists()

    def get_loaded_models(self) -> List[str]:
        return [self.model_path.name] if self.model_path and self.model_path.exists() else []

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        return True

    def install_model(self, model_name: str, **kwargs) -> dict:
        return {"status": False, "message": "Whisper.cpp models must be downloaded manually as GGUF files."}

    def list_models(self, **kwargs) -> List[str]:
        models = []
        # 1. Add the default configured model's name
        if self.model_path and self.model_path.exists():
            # For consistency, list by name. The 'model' arg in transcribe_audio can take this name.
            models.append(self.model_path.name)

        # 2. Scan models_search_path if provided
        if self.models_search_path and self.models_search_path.is_dir():
            for item in self.models_search_path.iterdir():
                if item.is_file() and item.suffix.lower() == ".gguf":
                    # Add name if not already listed (default model might be in search path)
                    if item.name not in models:
                        models.append(item.name)
        
        return sorted(list(set(models))) # Ensure uniqueness and sort


# --- Main Test Block ---
if __name__ == '__main__':
    ASCIIColors.yellow("--- WhisperCppSTTBinding Test ---")

    # --- USER CONFIGURATION REQUIRED FOR TEST ---
    # Find your whisper.cpp build directory and the 'main' or 'whisper-cli' executable.
    # Example: If you built whisper.cpp in /home/user/whisper.cpp, the exe might be /home/user/whisper.cpp/main
    TEST_WHISPERCPP_EXE = None # SET THIS: e.g., "/path/to/whisper.cpp/main" or "whisper-cli" if in PATH
    
    # Download a GGUF model from Hugging Face: https://huggingface.co/ggerganov/whisper.cpp/tree/main
    # Place it somewhere accessible.
    TEST_MODEL_GGUF = "ggml-tiny.en.bin" # SET THIS: e.g., "/path/to/models/ggml-tiny.en.bin"
                                        # If just a name, expects it in CWD or models_search_path.

    # Optional: Path to ffmpeg if not in system PATH
    TEST_FFMPEG_EXE = None # e.g., "/usr/local/bin/ffmpeg"

    # Optional: A directory to put other .gguf models for testing list_models
    TEST_MODELS_SEARCH_DIR = Path("./test_whisper_models_cpp") 
    # --- END USER CONFIGURATION ---


    # Create a dummy audio file for testing (requires scipy and numpy)
    dummy_audio_file = Path("dummy_whispercpp_test.wav")
    if not dummy_audio_file.exists():
        try:
            import numpy as np
            from scipy.io.wavfile import write as write_wav
            samplerate = 44100; duration = 1.5; frequency = 330 # A bit longer, different freq
            t = np.linspace(0., duration, int(samplerate * duration), endpoint=False)
            amplitude = np.iinfo(np.int16).max * 0.3
            data = amplitude * np.sin(2. * np.pi * frequency * t)
            # Add some noise
            data += (amplitude * 0.05 * np.random.normal(size=data.shape[0])).astype(data.dtype)
            write_wav(dummy_audio_file, samplerate, data.astype(np.int16))
            ASCIIColors.green(f"Created dummy audio file for testing: {dummy_audio_file}")
        except ImportError:
            ASCIIColors.warning("SciPy/NumPy not installed. Cannot create dummy audio file for testing.")
            ASCIIColors.warning(f"Please manually place a test audio file named '{dummy_audio_file.name}' in the current directory.")
        except Exception as e_dummy:
            ASCIIColors.error(f"Could not create dummy audio file: {e_dummy}")
    
    # Prepare model search directory for list_models test
    if TEST_MODELS_SEARCH_DIR:
        TEST_MODELS_SEARCH_DIR.mkdir(exist_ok=True)
        # Create another dummy GGUF (just an empty file for listing purposes)
        (TEST_MODELS_SEARCH_DIR / "ggml-base.en.bin").touch(exist_ok=True) 


    # Basic check for prerequisites before attempting to initialize
    if TEST_WHISPERCPP_EXE is None and not any(shutil.which(name) for name in DEFAULT_WHISPERCPP_EXE_NAMES):
        ASCIIColors.error(f"Whisper.cpp executable not found in PATH and TEST_WHISPERCPP_EXE not set. Aborting test.")
        exit(1)
    
    if not Path(TEST_MODEL_GGUF).exists() and not (TEST_MODELS_SEARCH_DIR and (TEST_MODELS_SEARCH_DIR / TEST_MODEL_GGUF).exists()):
         # Check if model is just a name and exists in current dir if TEST_MODELS_SEARCH_DIR is not set or model not in it
        if not (Path().cwd()/TEST_MODEL_GGUF).exists():
            ASCIIColors.error(f"Test model GGUF '{TEST_MODEL_GGUF}' not found. Please download/place it or update TEST_MODEL_GGUF path. Aborting test.")
            exit(1)
        else: # Found in CWD
            TEST_MODEL_GGUF = str((Path().cwd()/TEST_MODEL_GGUF).resolve())


    stt_binding = None
    try:
        ASCIIColors.cyan("\n--- Initializing WhisperCppSTTBinding ---")
        stt_binding = WhisperCppSTTBinding(
            model_path=TEST_MODEL_GGUF,
            whispercpp_exe_path=TEST_WHISPERCPP_EXE,
            ffmpeg_path=TEST_FFMPEG_EXE,
            models_search_path=TEST_MODELS_SEARCH_DIR,
            default_language="en",
            n_threads=os.cpu_count() // 2 or 1, # Use half CPU cores or at least 1
        )
        ASCIIColors.green("Binding initialized successfully.")

        ASCIIColors.cyan("\n--- Listing available models ---")
        models = stt_binding.list_models()
        if models:
            print(f"Available models: {models}")
        else:
            ASCIIColors.warning("No models listed. Check paths and models_search_path.")

        if dummy_audio_file.exists():
            ASCIIColors.cyan(f"\n--- Transcribing '{dummy_audio_file.name}' (expected 16kHz mono after conversion) ---")
            transcription = stt_binding.transcribe_audio(str(dummy_audio_file))
            print(f"Transcription: '{transcription}'")

            # Test with a different model if listed and available
            if "ggml-base.en.bin" in models and "ggml-base.en.bin" != Path(TEST_MODEL_GGUF).name :
                if (TEST_MODELS_SEARCH_DIR / "ggml-base.en.bin").exists(): # Ensure it's actually there
                    ASCIIColors.cyan(f"\n--- Transcribing with model 'ggml-base.en.bin' from search path ---")
                    transcription_base = stt_binding.transcribe_audio(str(dummy_audio_file), model="ggml-base.en.bin")
                    print(f"Transcription (ggml-base.en.bin): '{transcription_base}'")
                else:
                    ASCIIColors.warning("Model 'ggml-base.en.bin' listed but not found in search path for test.")
            
            # Test assume_compatible_wav (if user has a 16kHz mono WAV already)
            # Create a specific 16kHz mono wav file for this
            compatible_wav_file = Path("compatible_test.wav")
            try:
                import numpy as np
                from scipy.io.wavfile import write as write_wav
                samplerate = 16000; duration = 1.0; frequency = 550
                t_compat = np.linspace(0., duration, int(samplerate * duration), endpoint=False)
                data_compat = (np.iinfo(np.int16).max * 0.2 * np.sin(2. * np.pi * frequency * t_compat)).astype(np.int16)
                write_wav(compatible_wav_file, samplerate, data_compat)
                ASCIIColors.green(f"Created compatible 16kHz mono WAV: {compatible_wav_file}")

                ASCIIColors.cyan(f"\n--- Transcribing '{compatible_wav_file.name}' with assume_compatible_wav=True ---")
                transcription_compat = stt_binding.transcribe_audio(str(compatible_wav_file), assume_compatible_wav=True)
                print(f"Transcription (compatible WAV): '{transcription_compat}'")

            except ImportError: ASCIIColors.warning("SciPy/NumPy not available, skipping compatible WAV test.")
            except Exception as e_compat: ASCIIColors.error(f"Error in compatible WAV test: {e_compat}")
            finally:
                if compatible_wav_file.exists(): compatible_wav_file.unlink(missing_ok=True)


        else:
            ASCIIColors.warning(f"Dummy audio file '{dummy_audio_file}' not found. Skipping main transcription test.")

    except FileNotFoundError as e:
        ASCIIColors.error(f"Initialization or transcription failed due to FileNotFoundError: {e}")
        ASCIIColors.info("Please ensure whisper.cpp/ffmpeg executables are in PATH or paths are correctly set in the test script, and the GGUF model file exists.")
    except RuntimeError as e:
        ASCIIColors.error(f"Runtime error: {e}")
    except Exception as e:
        ASCIIColors.error(f"An unexpected error occurred: {e}")
        trace_exception(e)
    finally:
        # Clean up dummy files created by this test script
        if "samplerate" in locals() and dummy_audio_file.exists(): # Heuristic: if we created it
             dummy_audio_file.unlink(missing_ok=True)
        if TEST_MODELS_SEARCH_DIR:
            if (TEST_MODELS_SEARCH_DIR / "ggml-base.en.bin").exists():
                 (TEST_MODELS_SEARCH_DIR / "ggml-base.en.bin").unlink(missing_ok=True)
            # Remove dir only if it's empty (or was created by this script and now empty)
            try:
                if not any(TEST_MODELS_SEARCH_DIR.iterdir()):
                    TEST_MODELS_SEARCH_DIR.rmdir()
            except OSError: pass # Ignore if not empty or other issues

    ASCIIColors.yellow("\n--- WhisperCppSTTBinding Test Finished ---")

    def list_models(self) -> List[Dict[str, Any]]:
        return ["base" , "small", "medium", "large"]
