
"""Local text-to-music binding for acestep.cpp (ACE-Step 1.5 GGML).

Runs the portable C++ binaries from `ServeurpersoCom/acestep.cpp` as local
subprocesses — no API key, no network, no Python ML stack. This mirrors the
contract ATK uses (E:\\ai\\ATK\\atk\\core\\music.py):

    ace-lm    --models <folder> --request <in.json> [--device DEV]
    ace-synth --models <folder> --request <stem>N.json [--device DEV] [--src-audio FILE]

Output naming (taken from acestep.cpp's own source):
    <stem>.json   →  <stem>0.json .. <stem>N.json        (LM, per take)
                  →  <stem>00.wav .. <stem>MK.wav        (DiT, per variant)

Everything is data-driven from the same REQUEST_DEFAULTS dict ATK reads from
`src/request.h`, so any new field the engine gains can be forwarded through
`request_overrides=` without touching this file.
"""

from __future__ import annotations

import io
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests
from ascii_colors import ASCIIColors, trace_exception
from lollms_client.lollms_paths import get_data_folder
from lollms_client.lollms_ttm_binding import LollmsTTMBinding

BindingName = "AcestepCppTTMBinding"

#: Audio containers acestep.cpp accepts. Suffix the engine writes on disk.
_ALLOWED_FORMATS = ("wav24", "wav16", "mp3", "flac")
_FORMAT_SUFFIX = {"wav24": ".wav", "wav16": ".wav", "mp3": ".mp3", "flac": ".flac"}

#: Every request field acestep.cpp reads; defaults taken from
#: `src/request.cpp request_init` (ATK mirrors this set verbatim). Unknown
#: keys are forwarded on trust, so newer engine releases keep working.
_REQUEST_DEFAULTS: Dict[str, Any] = {
    "caption": "", "lyrics": "", "bpm": 0, "duration": 0,
    "keyscale": "", "timesignature": "", "vocal_language": "",
    "seed": -1, "lm_seed": -1, "lm_batch_size": 1, "synth_batch_size": 1,
    "lm_temperature": 0.85, "lm_cfg_scale": 2.0, "lm_top_p": 0.9, "lm_top_k": 0,
    "use_cot_caption": False, "inference_steps": 0, "guidance_scale": 0.0,
    "shift": 0.0, "task_type": "text2music", "output_format": "wav24",
    "mp3_bitrate": 128,
}

#: Task families the CLI understands (src/task-types.h). "lm" says whether
#: ace-lm runs first; "source" whether --src-audio is required.
_TASKS: Dict[str, Dict[str, bool]] = {
    "text2music": {"lm": True,  "source": False},
    "cover":      {"lm": False, "source": True},
    "repaint":    {"lm": False, "source": True},
    "lego":       {"lm": True,  "source": True},
    "extract":    {"lm": False, "source": True},
    "complete":   {"lm": True,  "source": True},
}

#: The exact literal the DiT was trained on for "no vocals". THE CAPITAL I
#: IS LOAD-BEARING (matches ATK and the engine's own comparison).
_INSTRUMENTAL_LITERAL = "[Instrumental]"

#: The public GGUF repository that hosts the ACE-Step 1.5 weights acestep.cpp
#: consumes. ``download_weights`` queries this repo via huggingface_hub, so
#: the exact filenames need not be hardcoded — new quantisations are picked
#: up automatically the next time the binding runs.
_HF_REPO = "Serveurperso/ACE-Step-1.5-GGUF"

#: acestep.cpp resolves FOUR roles from a single ``--models <folder>``: a
#: language model, a text encoder, a diffusion transformer (DiT), and a
#: vocoder (VAE). Each is matched by substring, never by literal filename,
#: so that a quantisation swap on the HF repo requires no code change (this
#: mirrors ATK's `MUSIC_ROLES` in `atk/services/fetch_models.py`).
#:
#: The (must_contain, must_not_contain) tuple pair is applied to the lowercase
#: filename. ``text_encoder`` matches Qwen3-Embedding; ``dit`` would otherwise
#: also match the LM's `-lm-` token, hence the explicit exclusion.
_MODEL_ROLES: Dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "dit":            (("acestep-v15",), ("-lm-",)),
    "lm":             (("-lm-",),       ()),
    "text_encoder":   (("qwen3-embedding",), ()),
    "vae":            (("vae",),         ()),
}

#: DiT variants recognised by substring on the filename. The order in which
#: these are tested matters — ``xl-sft`` must be tried before ``sft`` else a
#: ``acestep-v15-xl-sft`` filename would be classified as plain ``sft``.
_DIT_VARIANTS: tuple[str, ...] = (
    "xl-sftturbo50", "xl-turbo", "xl-sft", "xl-base",
    "turbo-continuous", "turbo-shift1", "turbo-shift3",
    "sftturbo50", "turbo", "sft", "base",
)

#: DiT preference used by ``_pick_synth_model`` when several are installed:
#: turbo (8 steps) first for interactive use, then the 50-step quality models.
_DIT_PREFERENCE: tuple[str, ...] = ("turbo", "sft", "base")

#: Human-readable notes shown by ``get_zoo`` and the CLI. Only the standard
#: (non-XL) variants ship as a stable set; the XL ones are included because
#: acestep.cpp's README references them and the download method will simply
#: report "no file matched" for any variant the repository drops.
_VARIANT_NOTES: Dict[str, str] = {
    "turbo": "8 DiT steps — fastest, use for previews (default).",
    "sft": "50 DiT steps — higher quality, ~4x slower.",
    "base": "50 DiT steps — needed for stems / lego / extract tasks.",
    "xl-turbo": "XL turbo — 8 steps, best quality-per-second.",
    "xl-sft": "XL SFT — 50 steps, reference quality.",
    "xl-base": "XL base — needed for XL stems / lego / extract.",
    "turbo-continuous": "Turbo variant tuned for continuous-time sampling.",
    "turbo-shift1": "Turbo variant with sampling shift = 1.",
    "turbo-shift3": "Turbo variant with sampling shift = 3.",
    "sftturbo50": "SFT-turbo (50 steps).",
    "xl-sftturbo50": "XL SFT-turbo (50 steps).",
}

#: Where the project's Windows prebuilt binaries are published. NAMED RISK:
#: this is the author's temporary build directory — the project's own README
#: states it will move once CI exists. Failure is loud, the source named, and
#: a fallback recipe printed (see ``_BUILD_HINT``).
_ENGINE_BASE_URL = "https://www.serveurperso.com/temp/acestep.cpp-win64/build/Release/"

#: The two binaries ``ace-lm`` + ``ace-synth`` must both be present for the
#: preset to work; if either is missing after extraction, the install is
#: considered failed regardless of how many DLLs arrived.
_ENGINE_REQUIRED = ("ace-lm.exe", "ace-synth.exe")

#: Every DLL the two stages load. Used as a fallback when the directory
#: listing cannot be read (offline install, moved URL, HTML change). Verified
#: against the published listing — safe to trim, but any missing ggml-* DLL
#: means the binaries will fail to launch on that machine.
_ENGINE_FALLBACK = _ENGINE_REQUIRED + (
    "ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "ggml-vulkan.dll",
    "ggml-cpu-x64.dll", "ggml-cpu-sse42.dll", "ggml-cpu-sandybridge.dll",
    "ggml-cpu-haswell.dll", "ggml-cpu-skylakex.dll", "ggml-cpu-icelake.dll",
    "ggml-cpu-alderlake.dll", "ggml-cpu-cascadelake.dll",
    "ggml-cpu-cannonlake.dll",
)

#: The build recipe surfaced when the prebuilt URL has moved. Copy-paste
#: runnable on Windows (PowerShell) with CMake + Visual Studio, and on Linux.
_BUILD_HINT = (
    "git clone https://github.com/ServeurpersoCom/acestep.cpp\n"
    "cd acestep.cpp\n"
    "cmake -B build -DCMAKE_BUILD_TYPE=Release\n"
    "cmake --build build --config Release\n"
    "# Copy the produced `ace-lm` and `ace-synth` binaries into engine_dir."
)


class AcestepCppTTMBinding(LollmsTTMBinding):
    """Local text-to-music binding that drives acestep.cpp's CLI binaries."""

    def __init__(
        self,
        binding_name: str = "acestep_cpp",
        debug: bool = False,
        engine_dir: Optional[str] = None,
        models_dir: Optional[str] = None,
        device: str = "",
        synth_model: str = "",
        lm_model: str = "",
        timeout_s: float = 1800.0,
        output_dir: Optional[str] = None,
        default_format: str = "wav24",
        extra_args: str = "",
        **kwargs: Any,
    ):
        super().__init__(binding_name=binding_name, debug=debug, **kwargs)
        self.debug_enabled = bool(debug)
        self.engine_dir = self._resolve_engine_dir(engine_dir)
        self.models_dir = self._resolve_models_dir(models_dir)
        self.device = str(device or "").strip()
        self.synth_model = str(synth_model or "").strip()
        self.lm_model = str(lm_model or "").strip()
        self.timeout_s = self._coerce_timeout(timeout_s, "timeout_s")
        self.output_dir = self._resolve_output_dir(output_dir)
        self.default_format = self._validate_format(default_format)
        self.extra_args = str(extra_args or "").strip()
        self._trace(
            "init",
            f"engine_dir={self.engine_dir} models_dir={self.models_dir} "
            f"device={self.device or 'auto'} timeout_s={self.timeout_s}",
        )

    # ── Progress helper ──────────────────────────────────────────────────────

    @staticmethod
    def _emit_progress(
        callback: Optional[Callable[[dict], None]],
    ):
        """Adapt an optional user callback into a safe emit closure.

        Called by every installation/download method so callers can drive a
        progress bar without threading a mutable object through the code.
        The closure is a no-op when ``callback`` is not callable, so every
        call site can fire-and-forget regardless of whether a UI is attached.
        """
        def _emit(stage: str, message: str, **extra: Any) -> None:
            if not callable(callback):
                return
            payload: Dict[str, Any] = {"stage": stage, "message": message}
            payload.update(extra)
            try:
                callback(payload)
            except Exception:  # pragma: no cover - user code must not block us
                pass
        return _emit

    @staticmethod
    def _pick_callback(
        progress_callback: Optional[Callable[[dict], None]],
        callback: Optional[Callable[[dict], None]],
    ) -> Optional[Callable[[dict], None]]:
        """Resolve the progress sink from the two accepted spellings.

        ``progress_callback`` is the direct-API name (documented in the
        binding's description.yaml). ``callback`` is what the lollms wizard's
        ``_run_command_capture_output`` injects, because it only greps the
        signature for that literal. Accepting both means a UI and a script
        can drive the same method without a shim.
        """
        return progress_callback if callable(progress_callback) else callback

    # ── Configuration resolution ────────────────────────────────────────────

    @staticmethod
    def _coerce_timeout(value: Any, name: str) -> float:
        """Normalize a numeric timeout to a plain float.

        The engine runs as a long-lived subprocess whose ``timeout=`` is
        passed straight to ``subprocess.run``, which only accepts ``int`` or
        ``float``. Coercing here keeps any int-like value from a config loader
        (numpy scalars are the classic offender) from breaking the call.
        """
        try:
            timeout = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{name} must be an int or float (got {value!r})."
            ) from None
        if timeout <= 0:
            raise ValueError(f"{name} must be strictly positive (got {timeout}).")
        return timeout

    @staticmethod
    def _validate_format(fmt: str) -> str:
        normalized = (fmt or "wav24").lower().strip()
        if normalized not in _ALLOWED_FORMATS:
            raise ValueError(
                f"Unsupported audio format '{fmt}'. "
                f"Choose one of {', '.join(_ALLOWED_FORMATS)}."
            )
        return normalized

    @staticmethod
    def _resolve_engine_dir(explicit: Optional[str]) -> Path:
        if explicit:
            return Path(explicit).expanduser()
        data = get_data_folder()
        candidates = [
            data / "models" / "music" / "acestep_cpp" / "bin",
            data / "bin" / "acestep",
            data / "models" / "music" / "acestep_cpp",
        ]
        for folder in candidates:
            for suffix in ("", ".exe"):
                if (folder / f"ace-lm{suffix}").is_file():
                    return folder
        return candidates[0]

    @staticmethod
    def _resolve_models_dir(explicit: Optional[str]) -> Path:
        if explicit:
            return Path(explicit).expanduser()
        return get_data_folder() / "models" / "music" / "acestep_cpp"

    @staticmethod
    def _resolve_output_dir(output_dir: Optional[str]) -> Path:
        target = (
            Path(output_dir).expanduser()
            if output_dir
            else get_data_folder() / "outputs" / "ttm" / "acestep_cpp"
        )
        target.mkdir(parents=True, exist_ok=True)
        return target

    # ── Diagnostics ─────────────────────────────────────────────────────────

    def _trace(self, stage: str, detail: str = "") -> None:
        """Opt-in stderr trace, gated on ``debug=True``.

        Writes and flushes to ``sys.stderr`` so lines survive even if the
        parent process is killed by a signal. A no-op in production runs.
        """
        if not self.debug_enabled:
            return
        suffix = f" :: {detail}" if detail else ""
        print(f"[AcestepC++.{stage}]{suffix}", file=sys.stderr, flush=True)

    # ── Binary and model discovery ──────────────────────────────────────────

    def _binary(self, name: str) -> Optional[Path]:
        if not self.engine_dir.is_dir():
            return None
        for suffix in ("", ".exe"):
            candidate = self.engine_dir / f"{name}{suffix}"
            if candidate.is_file():
                return candidate
        return None

    def _available_models(self) -> Dict[str, List[str]]:
        """Classify every ``*.gguf`` in ``models_dir`` by acestep.cpp's roles.

        Returns ``{"dit": [...], "lm": [...], "text_encoder": [...],
        "vae": [...]}`` — each list may be empty. Matches by filename
        substring (see ``_MODEL_ROLES``), never by literal filename, so a
        quantisation change upstream needs no code change.
        """
        buckets: Dict[str, List[str]] = {role: [] for role in _MODEL_ROLES}
        if not self.models_dir.is_dir():
            return buckets
        for path in self.models_dir.glob("*.gguf"):
            low = path.name.lower()
            for role, (want, avoid) in _MODEL_ROLES.items():
                if all(token in low for token in want) and not any(
                    token in low for token in avoid
                ):
                    buckets[role].append(path.name)
                    break  # first matching role wins
        for names in buckets.values():
            names.sort()
        return buckets

    @staticmethod
    def _dit_variant(filename: str) -> str:
        """Return the recognised variant name of a DiT filename, or ``""``.

        Variants are matched by longest-prefix substring so that ``xl-sft``
        is not misclassified as plain ``sft``.
        """
        low = Path(filename).name.lower()
        if "acestep-v15-" not in low or "-lm-" in low:
            return ""
        rest = low.split("acestep-v15-", 1)[1]
        for candidate in _DIT_VARIANTS:
            if rest.startswith(candidate + "-") or rest == candidate + ".gguf":
                return candidate
        return ""

    def _pick_synth_model(self, preferred_variant: str = "") -> str:
        """Pick the DiT filename to advertise in the request.

        Order of preference:
          1. The explicit ``synth_model=`` override.
          2. A file matching ``preferred_variant`` (e.g. an XL caller).
          3. The globally-preferred variant (``turbo > sft > base``).
          4. The first DiT found, whatever it is.
        """
        if self.synth_model:
            return self.synth_model
        dits = self._available_models()["dit"]
        if not dits:
            return ""
        if preferred_variant:
            matched = [n for n in dits if self._dit_variant(n) == preferred_variant]
            if matched:
                return matched[0]
        for variant in _DIT_PREFERENCE:
            matched = [n for n in dits if self._dit_variant(n) == variant]
            if matched:
                return matched[0]
        return dits[0]

    def _pick_lm_model(self) -> str:
        """Pick the language-model GGUF.

        ``lm_model=`` wins. Otherwise the largest ``-lm-`` file is chosen:
        the LM's quality dominates lyrical coherence, and a repo that keeps
        several quantisations only ever publishes one well-matched one per
        size — the largest is the operator's best default.
        """
        if self.lm_model:
            return self.lm_model
        lms = self._available_models()["lm"]
        if not lms:
            return ""
        try:
            return max(lms, key=lambda n: (self.models_dir / n).stat().st_size)
        except OSError:
            return lms[0]

    @staticmethod
    def _required_roles(task_spec: Dict[str, Any]) -> List[str]:
        """Return the acestep.cpp model roles a task family needs from disk.

        ``acestep.cpp`` resolves *four* roles out of the single ``--models``
        folder it is pointed at — DiT, LM, text encoder and VAE — and aborts
        mid-run when one is missing (``[Ace-LM] FATAL: no LM models found``).
        The DiT is always required; the LM only for LM-driven tasks
        (text2music / lego / complete); the text encoder and VAE back both
        stages and are required for every task.
        """
        roles = ["dit", "text_encoder", "vae"]
        if task_spec.get("lm"):
            roles.append("lm")
        return roles

    def _assert_ready_for(self, task_spec: Dict[str, Any]) -> None:
        """Fail fast with an actionable message when weights are incomplete.

        Checks the exact roles :meth:`_required_roles` names *before* spawning
        any subprocess, so the user gets one clear error naming the missing
        role(s) and the one command that fixes it — instead of a raw
        ``ace-lm failed (exit 1)`` dump from the engine's stderr.
        """
        if not self.models_dir.is_dir():
            raise RuntimeError(
                f"models_dir does not exist: {self.models_dir}. Point "
                f"models_dir=... at your acestep weights folder, or run "
                f"download_weights() to create it."
            )
        available = self._available_models()
        missing = [r for r in self._required_roles(task_spec) if not available.get(r)]
        if not missing:
            return
        found = {r: available[r] for r in available if available[r]}
        raise RuntimeError(
            f"acestep.cpp needs the following GGUF roles under "
            f"{self.models_dir}: {', '.join(missing)}.\n"
            f"  found on disk: {found or 'nothing'}\n"
            f"  fix: run  binding.download_weights(variant='turbo')  or  "
            f"python -m lollms_client.ttm_bindings.acestep_cpp download-weights "
            f"--models-dir \"{self.models_dir}\"\n"
            f"  (download_weights fetches all four roles — DiT, LM, text "
            f"encoder, VAE — and skips files already present.)"
        )

    # ── Request building ────────────────────────────────────────────────────

    @staticmethod
    def _lyrics_field(lyrics: str, instrumental: bool) -> str:
        """Pick the correct ``lyrics`` value from its three documented states."""
        if instrumental:
            return _INSTRUMENTAL_LITERAL
        text = lyrics or ""
        return (
            _INSTRUMENTAL_LITERAL
            if text.strip() == _INSTRUMENTAL_LITERAL
            else text
        )

    def _build_request(
        self,
        prompt: str,
        *,
        lyrics: str,
        instrumental: bool,
        seconds: int,
        seed: int,
        task: str,
        refine_caption: bool,
        takes: int,
        language: str,
        audio_format: Optional[str],
        request_overrides: Optional[Dict[str, Any]],
        repaint_start: float,
        repaint_end: float,
        cover_strength: float,
        track: str,
    ) -> Dict[str, Any]:
        request = dict(_REQUEST_DEFAULTS)
        request["caption"] = prompt or ""
        request["lyrics"] = self._lyrics_field(lyrics, instrumental)
        if seconds:
            request["duration"] = max(10, min(600, int(seconds)))
        if seed:
            # A pinned seed pins BOTH the LM and the DiT for reproducibility.
            request["seed"] = int(seed)
            request["lm_seed"] = int(seed)
        else:
            request["seed"] = -1
            request["lm_seed"] = -1
        request["use_cot_caption"] = bool(refine_caption)
        request["lm_batch_size"] = max(1, min(9, int(takes or 1)))
        request["task_type"] = task if task in _TASKS else "text2music"
        request["output_format"] = self._validate_format(
            audio_format or self.default_format
        )
        if language:
            request["vocal_language"] = str(language).strip()
        if task == "repaint":
            request["repainting_start"] = float(repaint_start)
            request["repainting_end"] = float(repaint_end)
        if task in ("cover", "cover-nofsq"):
            request["audio_cover_strength"] = max(
                0.0, min(1.0, float(cover_strength))
            )
        if task in ("lego", "extract", "complete") and track:
            request["track"] = str(track).strip()
        synth = self._pick_synth_model()
        if synth:
            request["synth_model"] = synth
        lm = self._pick_lm_model()
        if lm:
            request["lm_model"] = lm
        if request_overrides:
            for key, value in request_overrides.items():
                request[str(key)] = value
        return request

    # ── Subprocess runner ────────────────────────────────────────────────────

    def _run(self, argv: List[str], log_path: Path) -> int:
        """Run one stage; write combined stdout+stderr to *log_path*."""
        self._trace("run", " ".join(argv))
        creationflags = 0
        if sys.platform == "win32":
            # Suppress the console window when the parent has no console.
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        with open(log_path, "w", encoding="utf-8") as log_fh:
            log_fh.write("### " + " ".join(argv) + "\n")
            log_fh.flush()
            try:
                completed = subprocess.run(
                    argv,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    creationflags=creationflags,
                )
            except subprocess.TimeoutExpired:
                log_fh.write(f"[timeout] exceeded {self.timeout_s:.0f}s\n")
                self._trace("run", f"timeout after {self.timeout_s:.0f}s")
                return -1
            except (OSError, ValueError) as exc:
                log_fh.write(f"[error] {exc}\n")
                self._trace("run", f"failed to start: {exc}")
                return -2
            log_fh.write(completed.stdout or "")
            log_fh.write(completed.stderr or "")
            self._trace("run", f"exit={completed.returncode}")
            return completed.returncode

    @staticmethod
    def _read_tail(log_path: Path, lines: int = 20) -> str:
        try:
            data = log_path.read_text(encoding="utf-8", errors="replace")
            return "\n".join(data.splitlines()[-lines:])
        except OSError:
            return "(log unavailable)"

    # ── Pipeline orchestration ───────────────────────────────────────────────

    def _run_lm_stage(
        self,
        request_file: Path,
        takes: int,
        log_path: Path,
    ) -> List[Path]:
        """Run ace-lm; return the per-take request files it produced.

        Naming (from acestep.cpp's source):
            <stem>.json  →  <stem>0.json, <stem>1.json, ..., <stem>(N-1).json
        """
        lm_bin = self._binary("ace-lm")
        if lm_bin is None:
            raise RuntimeError(
                f"ace-lm binary not found under {self.engine_dir}. "
                "Set engine_dir=... or install acestep.cpp there."
            )
        argv = [str(lm_bin), "--models", str(self.models_dir),
                "--request", str(request_file)]
        if self.device:
            argv.extend(["--device", self.device])
        if self.extra_args:
            argv.extend(shlex.split(self.extra_args))

        rc = self._run(argv, log_path)
        if rc != 0:
            tail = self._read_tail(log_path)
            raise RuntimeError(
                f"ace-lm failed (exit {rc}). Last log lines:\n{tail}"
            )

        base_stem = request_file.stem  # strips only the trailing .json
        produced = [request_file.parent / f"{base_stem}{i}.json"
                    for i in range(takes)]
        missing = [p.name for p in produced if not p.is_file()]
        if missing:
            raise RuntimeError(
                f"ace-lm produced no output for {missing}. "
                f"See {log_path} for details."
            )
        return produced

    def _run_synth_stage(
        self,
        request_file: Path,
        audio_format: str,
        src_audio: Optional[str],
        log_path: Path,
    ) -> List[Path]:
        """Run ace-synth on *one* request file; return every produced variant.

        Naming (from acestep.cpp's source):
            <stem>N.json  →  <stem>N0.wav (variant 0), <stem>N1.wav (variant 1)...
        """
        synth_bin = self._binary("ace-synth")
        if synth_bin is None:
            raise RuntimeError(
                f"ace-synth binary not found under {self.engine_dir}."
            )
        argv = [str(synth_bin), "--models", str(self.models_dir),
                "--request", str(request_file)]
        if self.device:
            argv.extend(["--device", self.device])
        if src_audio:
            argv.extend(["--src-audio", str(src_audio)])
        if self.extra_args:
            argv.extend(shlex.split(self.extra_args))

        rc = self._run(argv, log_path)
        if rc != 0:
            tail = self._read_tail(log_path)
            raise RuntimeError(
                f"ace-synth failed on {request_file.name} (exit {rc}). "
                f"Last log lines:\n{tail}"
            )

        suffix = _FORMAT_SUFFIX[audio_format]
        base_stem = request_file.stem  # e.g. "gen.request0"
        produced = sorted(request_file.parent.glob(f"{base_stem}*{suffix}"))
        return produced

    # ── Public API ───────────────────────────────────────────────────────────

    def generate_music(self, prompt: str, **kwargs: Any) -> bytes:
        """Generate a song locally via acestep.cpp; return the raw audio bytes.

        Keyword options (all optional):
            lyrics, instrumental, seconds, seed, takes, task, format,
            src_audio, refine_caption, language, repaint_start, repaint_end,
            cover_strength, track, request_overrides,
            save_path (str|Path), save_all (bool), progress (callable).
        """
        task = str(kwargs.get("task") or "text2music").lower()
        task_spec = _TASKS.get(task, _TASKS["text2music"])
        if not prompt.strip() and task != "extract":
            raise ValueError("prompt is required (and must not be blank).")
        if task_spec["source"] and not kwargs.get("src_audio"):
            raise ValueError(f"task '{task}' requires src_audio=<path>.")
        self._assert_ready_for(task_spec)

        audio_format = self._validate_format(
            kwargs.get("format") or self.default_format
        )
        request = self._build_request(
            prompt,
            lyrics=str(kwargs.get("lyrics") or ""),
            instrumental=bool(kwargs.get("instrumental", False)),
            seconds=int(kwargs.get("seconds") or 0),
            seed=int(kwargs.get("seed") or 0),
            task=task,
            refine_caption=bool(kwargs.get("refine_caption", False)),
            takes=int(kwargs.get("takes") or 1),
            language=str(kwargs.get("language") or ""),
            audio_format=audio_format,
            request_overrides=kwargs.get("request_overrides"),
            repaint_start=float(kwargs.get("repaint_start") or 0.0),
            repaint_end=float(kwargs.get("repaint_end", -1.0)),
            cover_strength=float(kwargs.get("cover_strength") or 1.0),
            track=str(kwargs.get("track") or ""),
        )
        takes = int(request["lm_batch_size"])
        synth_batch = int(request.get("synth_batch_size", 1) or 1)

        self._trace(
            "generate_music",
            f"task={task} format={audio_format} takes={takes} "
            f"synth_batch={synth_batch}",
        )
        progress = kwargs.get("progress")

        def _emit(stage: str, message: str = "") -> None:
            if callable(progress):
                try:
                    progress({"stage": stage, "message": message})
                except Exception:  # pragma: no cover - defensive
                    pass

        tmp_root = Path(tempfile.mkdtemp(
            prefix="acestep_", dir=str(self.output_dir)
        ))
        success = False
        try:
            stem = time.strftime("%Y%m%d_%H%M%S")
            request_file = tmp_root / f"{stem}.json"
            request_file.write_text(
                json.dumps(request, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._trace("generate_music", f"request_file={request_file.name}")

            # ── Stage 1: ace-lm (composes melody codes) ─────────────
            if task_spec["lm"]:
                _emit("ace-lm", "composing melody codes")
                take_files = self._run_lm_stage(
                    request_file, takes, tmp_root / f"{stem}.lm.log"
                )
            else:
                # LM-less tasks (cover / repaint / extract) go straight to
                # ace-synth with the request ATK wrote.
                take_files = [request_file]

            # ── Stage 2: ace-synth (renders audio) ──────────────────
            _emit("ace-synth", "rendering audio")
            wavs: List[Path] = []
            for index, take_file in enumerate(take_files):
                log_path = tmp_root / f"{stem}.synth{index}.log"
                wavs.extend(self._run_synth_stage(
                    take_file, audio_format,
                    kwargs.get("src_audio"), log_path,
                ))

            if not wavs:
                # Defensive fallback: any audio artefact in the temp dir.
                for ext in (".wav", ".mp3", ".flac", ".ogg"):
                    wavs.extend(sorted(tmp_root.glob(f"*{ext}")))
            if not wavs:
                raise RuntimeError(
                    "ace-synth exited successfully but produced no audio. "
                    f"See {tmp_root} for logs."
                )

            # ── Persist on request ──────────────────────────────────
            save_path = kwargs.get("save_path")
            save_all = bool(kwargs.get("save_all", False))
            if save_path or save_all:
                self._persist(wavs, stem, save_path=save_path, save_all=save_all)

            data = wavs[0].read_bytes()
            self._trace("generate_music", f"bytes={len(data):,}")
            success = True
            return data
        finally:
            # Preserve the temp dir on failure so logs stay inspectable;
            # wipe it on success unless the caller asked to keep every take.
            if not success:
                self._trace(
                    "generate_music",
                    f"failure — logs kept at {tmp_root}",
                )
            elif not bool(kwargs.get("save_all", False)):
                shutil.rmtree(tmp_root, ignore_errors=True)

    def _persist(
        self,
        wavs: List[Path],
        stem: str,
        *,
        save_path: Optional[str] = None,
        save_all: bool = False,
    ) -> None:
        if save_path:
            target = Path(save_path).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(wavs[0], target)
            self._trace("persist", f"primary -> {target}")
        if save_all:
            dest = self.output_dir / stem
            dest.mkdir(parents=True, exist_ok=True)
            for index, source in enumerate(wavs):
                shutil.copyfile(source, dest / f"take_{index:02d}{source.suffix}")
            self._trace("persist", f"all takes -> {dest}")

    def generate_song(self, prompt: str, **kwargs: Any) -> bytes:
        return self.generate_music(prompt, **kwargs)

    def generate_song_from_lyrics(self, prompt: str, lyrics: str, **kwargs: Any) -> bytes:
        kwargs["lyrics"] = lyrics
        return self.generate_music(prompt, **kwargs)

    def edit_music(
        self, prompt: str, src_audio: str, *,
        start: float = 0.0, end: float = -1.0, **kwargs: Any,
    ) -> bytes:
        """Repaint a time range inside an existing song."""
        return self.generate_music(
            prompt, task="repaint", src_audio=src_audio,
            repaint_start=start, repaint_end=end, **kwargs,
        )

    def create_stem(self, src_audio: str, track: str, **kwargs: Any) -> bytes:
        """Extract one instrument stem from a mixed song."""
        return self.generate_music(
            prompt=str(kwargs.pop("prompt", "")),
            task="extract", src_audio=src_audio, track=track, **kwargs,
        )

    def list_models(self, **kwargs: Any) -> List[str]:
        models = self._available_models()
        return models["dit"] + models["lm"]

    # ── Installation & download commands ────────────────────────────────────
    #
    # Everything in this section is meant to be driven from a UI or a shell.
    # Each method is idempotent, reports a structured dict, and NEVER raises
    # (it returns ``{"status": False, "message": "..."}`` on error). Use
    # ``binding.commands()`` to enumerate them for an auto-generated menu.

    def commands(self) -> List[Dict[str, Any]]:
        """Return a descriptor for every install/download command.

        An auto-generated UI can render one button per entry without needing
        to import or introspect this class first.
        """
        return [
            {"name": "check_installation", "label": "Check what is installed",
             "args": []},
            {"name": "install_python_dependencies",
             "label": "Install Python dependencies (huggingface_hub)",
             "args": []},
            {"name": "download_weights", "label": "Download model weights",
             "args": ["variant"]},
            {"name": "install_engine",
             "label": "Install acestep.cpp binaries",
             "args": ["binary_url"]},
            {"name": "setup",
             "label": "One-shot: dependencies + engine + weights",
             "args": ["variant"]},
            {"name": "list_models", "label": "List locally available weights",
             "args": []},
            {"name": "get_zoo", "label": "List downloadable weights",
             "args": []},
        ]

    def check_installation(self) -> Dict[str, Any]:
        """Report what is installed, what is missing, and whether we can run.

        Returns a dict shaped like::

            {
              "ready": bool,
              "engine": {"ok","dir","ace_lm","ace_synth"},
              "models": {"ok","dir","dit_files","lm_files",
                         "text_encoder_files","vae_files"},
              "python_deps": {"requests","huggingface_hub"},
              "missing": [str, ...],
            }
        """
        ace_lm = self._binary("ace-lm") is not None
        ace_synth = self._binary("ace-synth") is not None
        engine = {
            "ok": ace_lm and ace_synth,
            "dir": str(self.engine_dir),
            "ace_lm": ace_lm,
            "ace_synth": ace_synth,
        }

        buckets = self._available_models()
        models = {
            "ok": all(buckets[role] for role in _MODEL_ROLES),
            "dir": str(self.models_dir),
            "dit_files": list(buckets["dit"]),
            "lm_files": list(buckets["lm"]),
            "text_encoder_files": list(buckets["text_encoder"]),
            "vae_files": list(buckets["vae"]),
        }

        python_deps = {
            "requests": self._module_present("requests"),
            "huggingface_hub": self._module_present("huggingface_hub"),
        }

        missing: List[str] = []
        if not engine["ok"]:
            missing.append("engine binaries (ace-lm + ace-synth)")
        _role_labels = {
            "dit": "DiT weights (acestep-v15-*.gguf)",
            "lm": "language model (…-lm-….gguf)",
            "text_encoder": "text encoder (…qwen3-embedding….gguf)",
            "vae": "vocoder / VAE (…vae….gguf)",
        }
        for role, label in _role_labels.items():
            if not buckets[role]:
                missing.append(label)
        if not python_deps["huggingface_hub"]:
            missing.append("huggingface_hub (for automated downloads)")

        return {
            "ready": not missing,
            "engine": engine,
            "models": models,
            "python_deps": python_deps,
            "missing": missing,
        }

    @staticmethod
    def _module_present(name: str) -> bool:
        try:
            __import__(name)
            return True
        except ImportError:
            return False

    def install_python_dependencies(
        self,
        *,
        progress_callback: Optional[Callable[[dict], None]] = None,
        callback: Optional[Callable[[dict], None]] = None,
    ) -> Dict[str, Any]:
        """Ensure ``requests`` and ``huggingface_hub`` are importable.

        Prefers ``pipmaster`` (already a lollms_client dependency) and falls
        back to ``pip`` via ``subprocess`` if it is unavailable. Accepts the
        progress sink under either ``progress_callback`` (direct API) or
        ``callback`` (what the lollms wizard injects).
        """
        emit = self._emit_progress(
            self._pick_callback(progress_callback, callback)
        )
        required = [("requests", "requests"), ("huggingface_hub", "huggingface_hub")]
        missing = [pip for mod, pip in required if not self._module_present(mod)]

        if not missing:
            emit("install-deps", "all Python dependencies are already present")
            return {
                "status": True,
                "message": "All Python dependencies are present.",
                "installed": [],
            }

        emit("install-deps", f"installing: {', '.join(missing)}")
        try:
            import pipmaster as pm  # type: ignore[import-untyped]
            pm.ensure_packages(missing)
            emit("install-deps", "installed via pipmaster")
            return {
                "status": True,
                "message": f"Installed via pipmaster: {', '.join(missing)}",
                "installed": missing,
            }
        except ImportError:
            pass
        except Exception as exc:  # pipmaster raised — fall back to pip
            self._trace("install-deps", f"pipmaster failed: {exc}")

        # Fallback: plain pip in a subprocess.
        for pkg in missing:
            emit("install-deps", f"pip install {pkg}")
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", pkg],
                    stdout=subprocess.DEVNULL,
                )
            except subprocess.CalledProcessError as exc:
                return {
                    "status": False,
                    "message": f"pip install {pkg} failed: {exc}",
                    "installed": [],
                }
        emit("install-deps", "installed via pip")
        return {
            "status": True,
            "message": f"Installed via pip: {', '.join(missing)}",
            "installed": missing,
        }

    def download_weights(
        self,
        variant: str = "turbo",
        *,
        force: bool = False,
        progress_callback: Optional[Callable[[dict], None]] = None,
        callback: Optional[Callable[[dict], None]] = None,
    ) -> Dict[str, Any]:
        """Download every weight ``acestep.cpp`` needs into ``models_dir``.

        Resolves the four roles acestep.cpp reads from a single ``--models``
        folder (DiT for ``variant``, language model, text encoder, VAE) by
        matching filenames against ``_MODEL_ROLES``, then fetches the best
        quantisation of each from ``_HF_REPO``. Files already on disk are
        reused unless ``force=True``. Downloads resume across runs.

        Accepts the progress sink under either ``progress_callback`` (direct
        API) or ``callback`` (lollms wizard injection).
        """
        sink = self._pick_callback(progress_callback, callback)
        emit = self._emit_progress(sink)

        variant = (variant or "turbo").lower().strip()
        if variant not in _VARIANT_NOTES:
            return {
                "status": False,
                "message": (
                    f"Unknown variant '{variant}'. Choose one of: "
                    f"{', '.join(sorted(_VARIANT_NOTES))}."
                ),
            }

        deps = self.install_python_dependencies(progress_callback=sink)
        if not deps["status"]:
            return deps

        try:
            from huggingface_hub import hf_hub_download, list_repo_files
        except ImportError as exc:
            return {"status": False, "message": f"huggingface_hub unavailable: {exc}"}

        self.models_dir.mkdir(parents=True, exist_ok=True)
        try:
            emit("download-weights", f"listing files in {_HF_REPO}")
            remote_files = [n for n in list_repo_files(_HF_REPO)
                            if n.lower().endswith(".gguf")]
        except Exception as exc:
            return {
                "status": False,
                "message": f"Could not list {_HF_REPO}: {exc}",
            }

        chosen = self._resolve_role_files(remote_files, variant)
        missing_roles = [r for r, f in chosen.items() if f is None]
        if "dit" in missing_roles:
            return {
                "status": False,
                "message": (
                    f"No DiT file matched variant '{variant}' in "
                    f"{_HF_REPO}. {len(remote_files)} GGUFs present."
                ),
            }

        downloaded: List[str] = []
        for role in _MODEL_ROLES:
            filename = chosen.get(role)
            if not filename:
                emit(
                    "download-weights",
                    f"WARNING: {_HF_REPO} has no file for role '{role}'.",
                )
                continue
            target = self.models_dir / Path(filename).name
            if target.is_file() and not force:
                emit("download-weights", f"{role} already present: {filename}")
                continue
            emit("download-weights", f"downloading {role}: {filename}")
            try:
                path = hf_hub_download(
                    repo_id=_HF_REPO,
                    filename=filename,
                    local_dir=str(self.models_dir),
                )
                downloaded.append(str(path))
                emit("download-weights", f"{role} downloaded: {filename}")
            except Exception as exc:
                return {
                    "status": False,
                    "message": f"{role} download failed for {filename}: {exc}",
                    "downloaded": downloaded,
                }

        status = not missing_roles
        message = (
            f"Weights ready for variant '{variant}'."
            if status
            else f"Weights downloaded, but the repo now lacks: {missing_roles}."
        )
        return {
            "status": status,
            "message": message,
            "models_dir": str(self.models_dir),
            "variant": variant,
            "chosen": {k: v for k, v in chosen.items() if v},
            "downloaded": downloaded,
            "missing_roles": missing_roles,
        }

    def _resolve_role_files(
        self,
        remote_files: List[str],
        variant: str,
    ) -> Dict[str, Optional[str]]:
        """Map each acestep.cpp role to the best-matching HF filename.

        ``dit`` is filtered by *variant* first, then by quantisation. The
        other three roles (LM, text encoder, VAE) are role-exclusive and are
        resolved by quantisation alone. Returns ``None`` for a role the repo
        has dropped.
        """
        result: Dict[str, Optional[str]] = {r: None for r in _MODEL_ROLES}

        # ── DiT: filter by variant, then pick the best quant ──────────
        dit_candidates = [
            n for n in remote_files if self._dit_variant(n) == variant
        ]
        if not dit_candidates:
            # Fall back: a repo publishing the variant under a different
            # casing or a fresh name we do not yet recognise — match by
            # substring so at least one DiT is usable.
            dit_candidates = [
                n for n in remote_files
                if variant in n.lower() and self._dit_variant(n) != ""
            ]
        if dit_candidates:
            result["dit"] = sorted(
                dit_candidates, key=lambda n: (-_quant_rank(n), len(n))
            )[0]

        # ── Other roles: role match + best quant ─────────────────────
        for role in ("lm", "text_encoder", "vae"):
            want, avoid = _MODEL_ROLES[role]
            cands = [
                n for n in remote_files
                if all(tok in n.lower() for tok in want)
                and not any(tok in n.lower() for tok in avoid)
            ]
            if cands:
                result[role] = sorted(
                    cands, key=lambda n: (-_quant_rank(n), len(n))
                )[0]
        return result

    def install_engine(
        self,
        *,
        binary_url: Optional[str] = None,
        force: bool = False,
        progress_callback: Optional[Callable[[dict], None]] = None,
        callback: Optional[Callable[[dict], None]] = None,
    ) -> Dict[str, Any]:
        """Ensure ``ace-lm`` and ``ace-synth`` are present under ``engine_dir``.

        Sources, in order:

          1. ``binary_url`` (a zip archive): extracted into ``engine_dir``.
          2. ``_ENGINE_BASE_URL`` — an HTML directory listing of the author's
             Windows prebuilt binaries. Parsed at run time so a build that
             adds a new DLL needs no code change.
          3. ``_ENGINE_FALLBACK`` — a known-good file list, used when (2)
             cannot be read (offline installer, moved URL, HTML change).

        Returns a structured dict shaped like ``{"status", "message",
        "engine_dir", ...}``. Never raises. Accepts the progress sink under
        either ``progress_callback`` (direct API) or ``callback`` (wizard).
        """
        emit = self._emit_progress(
            self._pick_callback(progress_callback, callback)
        )

        if not force and self._binary("ace-lm") and self._binary("ace-synth"):
            return {
                "status": True,
                "message": "Engine is already installed.",
                "engine_dir": str(self.engine_dir),
            }

        self.engine_dir.mkdir(parents=True, exist_ok=True)

        # ── Path 1: caller-supplied zip ───────────────────────────────
        if binary_url:
            return self._install_engine_from_zip(
                binary_url, force=force, emit=emit,
            )

        # ── Path 2 / 3: directory listing, with fallback ─────────────
        if sys.platform != "win32":
            # The published prebuilts are Windows-only. Linux/macOS users
            # build from source; give them the recipe straight away rather
            # than pretending a Windows exe will run.
            return {
                "status": False,
                "message": (
                    "Prebuilt acestep.cpp binaries are published for Windows "
                    "only. Build from source and set engine_dir=… to the "
                    "folder holding ace-lm / ace-synth."
                ),
                "engine_dir": str(self.engine_dir),
                "build_hint": _BUILD_HINT,
            }

        emit("install-engine", f"reading listing at {_ENGINE_BASE_URL}")
        listed = self._fetch_engine_listing(_ENGINE_BASE_URL)
        if listed:
            wanted = [n for n in listed if not n.lower().startswith("test-")]
            emit("install-engine", f"listing gave {len(wanted)} files")
        else:
            emit(
                "install-engine",
                "listing unreadable — using the known-good fallback set",
            )
            wanted = list(_ENGINE_FALLBACK)

        failures: List[str] = []
        for name in wanted:
            target = self.engine_dir / name
            if target.is_file() and not force:
                continue
            url = _ENGINE_BASE_URL + name
            tmp = target.with_suffix(target.suffix + ".part")
            emit("install-engine", f"downloading {name}")
            try:
                with requests.get(url, stream=True, timeout=600) as resp:
                    resp.raise_for_status()
                    with open(tmp, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            if chunk:
                                fh.write(chunk)
                # A partial .part is not a binary — atomically promote only
                # when the transfer completed without an exception.
                tmp.replace(target)
            except Exception as exc:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                failures.append(f"{name} ({type(exc).__name__})")

        ready = self._binary("ace-lm") and self._binary("ace-synth")
        if not ready:
            return {
                "status": False,
                "message": (
                    "acestep.cpp engine install FAILED. "
                    + ("No files arrived. " if not failures
                       else f"Failures: {', '.join(failures)}. ")
                    + f"Source: {_ENGINE_BASE_URL} — if it has moved, build "
                    "from source and point engine_dir=… at the folder."
                ),
                "engine_dir": str(self.engine_dir),
                "failures": failures,
                "build_hint": _BUILD_HINT,
            }

        message = "Engine installed."
        if failures:
            message += (
                f" Note: these files did not arrive — {', '.join(failures)}. "
                "The engine may still work; if a stage refuses to launch, "
                "re-run install_engine(force=True)."
            )
        return {
            "status": True,
            "message": message,
            "engine_dir": str(self.engine_dir),
            "failures": failures,
        }

    @staticmethod
    def _fetch_engine_listing(url: str, timeout: float = 30.0) -> List[str]:
        """Filenames from an HTML directory index, or ``[]`` on failure.

        Matches ``href="….(exe|dll)"`` and strips any directory prefix.
        Duplicates are removed case-insensitively (the same file may be
        linked more than once under different names on the listing page).
        """
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            html = resp.text
        except Exception:
            return []
        names = re.findall(
            r'href="([^"?/][^"]*\.(?:exe|dll))"', html, re.IGNORECASE
        )
        seen: set = set()
        out: List[str] = []
        for raw in names:
            name = raw.split("/")[-1]
            low = name.lower()
            if low not in seen:
                seen.add(low)
                out.append(name)
        return out

    def _install_engine_from_zip(
        self,
        url: str,
        *,
        force: bool,
        emit: Callable[..., None],
    ) -> Dict[str, Any]:
        """Download a caller-supplied zip and extract it into ``engine_dir``."""
        emit("install-engine", f"downloading {url}")
        try:
            resp = requests.get(url, stream=True, timeout=120)
            resp.raise_for_status()
        except Exception as exc:
            return {"status": False, "message": f"Download failed: {exc}"}

        total = int(resp.headers.get("Content-Length", "0") or 0)
        buf = io.BytesIO()
        downloaded = 0
        for chunk in resp.iter_content(chunk_size=1 << 16):
            if not chunk:
                continue
            buf.write(chunk)
            downloaded += len(chunk)
            emit(
                "install-engine",
                f"downloaded {downloaded} bytes",
                downloaded=downloaded,
                total=total or None,
            )
        buf.seek(0)

        emit("install-engine", "extracting archive")
        try:
            with zipfile.ZipFile(buf) as zf:
                zf.extractall(self.engine_dir)
        except zipfile.BadZipFile as exc:
            return {"status": False, "message": f"Not a valid zip archive: {exc}"}

        if self._binary("ace-lm") and self._binary("ace-synth"):
            emit("install-engine", "engine installed")
            return {
                "status": True,
                "message": "Engine installed from zip.",
                "engine_dir": str(self.engine_dir),
            }
        return {
            "status": False,
            "message": (
                "Archive extracted but ace-lm / ace-synth were not found in "
                f"{self.engine_dir}. Move the binaries there, or pass a "
                "binary_url pointing at an archive that contains them at the "
                "top level."
            ),
            "engine_dir": str(self.engine_dir),
        }

    def setup(
        self,
        variant: str = "turbo",
        *,
        binary_url: Optional[str] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
        callback: Optional[Callable[[dict], None]] = None,
    ) -> Dict[str, Any]:
        """One-shot: install Python deps, engine binaries, then weights.

        Accepts the progress sink under either ``progress_callback`` (direct
        API) or ``callback`` (lollms wizard injection).
        """
        sink = self._pick_callback(progress_callback, callback)
        emit = self._emit_progress(sink)
        results: Dict[str, Any] = {}

        emit("setup", "step 1/3: Python dependencies")
        results["dependencies"] = self.install_python_dependencies(
            progress_callback=sink
        )
        if not results["dependencies"].get("status"):
            return {"status": False, "steps": results,
                    "message": "Dependency install failed."}

        emit("setup", "step 2/3: acestep.cpp engine")
        results["engine"] = self.install_engine(
            binary_url=binary_url, progress_callback=sink
        )
        # The engine may already be present; only a hard failure should stop us.
        if (
            results["engine"].get("status") is False
            and "already installed" not in results["engine"].get("message", "")
        ):
            return {
                "status": False,
                "steps": results,
                "message": (
                    "Engine install needs manual attention. See "
                    "steps.engine.build_hint."
                ),
            }

        emit("setup", "step 3/3: model weights")
        results["weights"] = self.download_weights(
            variant, progress_callback=sink
        )
        if not results["weights"].get("status"):
            return {
                "status": False,
                "steps": results,
                "message": "Weight download failed.",
            }

        ready = self.check_installation()
        emit("setup", f"ready = {ready['ready']}")
        return {
            "status": ready["ready"],
            "steps": results,
            "ready": ready,
            "message": (
                "Setup complete." if ready["ready"]
                else "Setup finished, but some components are still missing."
            ),
        }

    # ── Base-class install/download contracts ────────────────────────────────

    def get_zoo(self) -> List[Dict[str, Any]]:
        """Every downloadable variant as ``{name, description, size, type, link}``.

        Sizes are estimates (exact sizes appear during the download).
        ``download_from_zoo(index)`` and ``install_model(name)`` both resolve
        to ``download_weights(variant=...)`` — which fetches all four roles.
        """
        return [
            {
                "name": variant,
                "description": _VARIANT_NOTES.get(variant, ""),
                "size": "~5-15 GB",
                "type": "gguf",
                "link": f"https://huggingface.co/{_HF_REPO}/tree/main",
            }
            for variant in sorted(_VARIANT_NOTES)
        ]

    def install_model(self, model_name: str = "turbo", **kwargs: Any) -> Dict[str, Any]:
        """Base-class contract: install a model variant into ``models_dir``."""
        return self.download_weights(
            model_name or "turbo", **kwargs
        )

    def pull_model(self, model_name: str = "turbo", **kwargs: Any) -> Dict[str, Any]:
        """Alias for :py:meth:`install_model`."""
        return self.install_model(model_name, **kwargs)

    def download_from_zoo(
        self,
        index: int,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> Dict[str, Any]:
        """Download the ``index``-th zoo entry (see :py:meth:`get_zoo`)."""
        zoo = self.get_zoo()
        if index < 0 or index >= len(zoo):
            return {
                "status": False,
                "message": f"Index {index} is out of bounds (0..{len(zoo) - 1}).",
            }
        return self.download_weights(
            zoo[index]["name"], progress_callback=progress_callback
        )

    # ── Resource-management contract ─────────────────────────────────────────

    def is_local(self) -> bool:
        return True

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        return True

    def has_active_resources(self) -> bool:
        return False

    def get_loaded_models(self) -> List[str]:
        return []

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        return True

    def close(self) -> None:
        pass


# ── Module-level helpers ─────────────────────────────────────────────────────

#: Higher = preferred when several quantisations of one variant are published.
#: Order mirrors acestep.cpp's own README recommendation (Q8_0 first: a music
#: model that is quietly worse than the documented one is hard to notice by
#: ear). ``_MODEL_ROLES`` picks the *highest* rank.
_QUANT_RANK: Dict[str, int] = {
    "q8_0": 6, "q6_k": 5, "q5_k_m": 4, "q4_k_m": 3, "bf16": 2, "f16": 1,
}


def _quant_rank(filename: str) -> int:
    """Score a GGUF filename by quantisation quality (higher = better).

    Used to pick between e.g. ``acestep-v15-turbo-Q8_0.gguf`` and
    ``acestep-v15-turbo-Q4_K_M.gguf`` when both are available. Unknown
    quantisations rank 0 so they are still usable as fallbacks.
    """
    low = Path(filename).name.lower()
    for key, rank in _QUANT_RANK.items():
        if key in low:
            return rank
    return 0
