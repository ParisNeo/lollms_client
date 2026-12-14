
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests
from ascii_colors import trace_exception
from lollms_client.lollms_ttm_binding import LollmsTTMBinding
from lollms_client.lollms_paths import get_data_folder

BindingName = "MozartAITTMBinding"

_ALLOWED_FORMATS = ("mp3", "wav", "flac", "m4a")
_ALLOWED_INPAINT_SPAN = (3, 60)
_ALLOWED_STEM_BARS = (8, 16, 32, 64)


class MozartAITTMBinding(LollmsTTMBinding):
    """LOLLMS TTM binding for the Mozart AI cloud text-to-music API.

    Workflow for a plain song request:
        POST /songs               -> job id (idempotency-key protected)
        POST /jobs/wait           -> long-poll until `all_settled`
        POST /songs/{id}/download -> signed URL -> audio bytes

    Advanced capabilities are exposed through dedicated methods:
        inpaint_song()  -> rewrite a 3-60s passage of an existing song
        create_stem()   -> generate a bar-aligned solo loop (8/16/32/64 bars)
    """

    def __init__(
        self,
        binding_name: str = "mozart_ai",
        debug: Optional[bool] = False,
        api_key: Optional[str] = None,
        api_key_env_var: str = "MOZART_API_KEY",
        base_url: str = "https://api.mozartai.com/v1",
        output_dir: Optional[str] = None,
        request_timeout: int = 60,
        wait_seconds: int = 25,
        max_poll_retries: int = 20,
        default_format: str = "mp3",
        **kwargs,
    ):
        super().__init__(binding_name=binding_name, debug=debug, **kwargs)
        self.api_key = api_key or os.environ.get(api_key_env_var, "")
        self.api_key_env_var = api_key_env_var
        self.api_base_url = base_url.rstrip("/")
        self.output_dir = self._resolve_output_dir(output_dir)
        self.request_timeout = self._coerce_timeout(request_timeout, "request_timeout")
        self.wait_seconds = min(int(wait_seconds), 25)
        self.max_poll_retries = int(max_poll_retries)
        self.default_format = self._validate_format(default_format)
        self.session = requests.Session()
        self._trace_enabled = os.environ.get("MOZART_TRACE", "").lower() in (
            "1", "true", "yes", "on"
        )
        self._trace(
            "init",
            f"base_url={self.api_base_url} timeout={self.request_timeout} "
            f"wait_seconds={self.wait_seconds} max_poll_retries={self.max_poll_retries}",
        )

    # ── Configuration coercion ──────────────────────────────────────────────
    @staticmethod
    def _coerce_timeout(value: Any, name: str) -> float:
        """Normalize a numeric timeout to a plain ``float``.

        ``urllib3`` (used by ``requests``) only accepts ``int``, ``float`` or
        ``None`` for the ``timeout=`` argument. Config loaders and NumPy
        scalars can inject int-like values (e.g. ``numpy.int64``) that are
        *not* ``int`` instances, which yields the misleading runtime error
        ``Timeout value connect was 60, but it must be an int, float or None.``
        Coercing here keeps every session call safe.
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

    # ── Output directory resolution ─────────────────────────────────────────
    @staticmethod
    def _resolve_output_dir(output_dir: Optional[str]) -> Path:
        """Resolve and create the output directory.

        Defaults to ``<lollms data folder>/outputs/ttm/mozart_ai`` (i.e.
        ``~/.lollms/data/outputs/ttm/mozart_ai``) unless an explicit path is
        supplied. Both the default and any custom path are materialized on
        disk so callers can write into them immediately.
        """
        if output_dir:
            target = Path(output_dir).expanduser()
        else:
            target = get_data_folder() / "outputs" / "ttm" / "mozart_ai"
        target.mkdir(parents=True, exist_ok=True)
        return target

    # ── Internal helpers ────────────────────────────────────────────────────
    def _debug(self, message: str) -> None:
        if getattr(self, "debug", False):
            print(f"[MozartAITTMBinding] {message}")

    def _trace(self, stage: str, detail: str = "") -> None:
        """Conditional stderr trace for diagnosing silent failures.

        Activated only when ``MOZART_TRACE`` is set to 1/true/yes/on. Writes to
        ``sys.stderr`` with an explicit flush so the line survives even when
        the interpreter is killed by a signal or a detached debugger. When
        the flag is OFF (default) this is a guaranteed no-op — zero overhead
        in production runs.
        """
        if not getattr(self, "_trace_enabled", False):
            return
        suffix = f" :: {detail}" if detail else ""
        print(f"[LOLLMS_DEBUG] mozart_ai.{stage}{suffix}", file=sys.stderr, flush=True)

    @staticmethod
    def _validate_format(fmt: str) -> str:
        normalized = (fmt or "mp3").lower().strip()
        if normalized not in _ALLOWED_FORMATS:
            raise ValueError(
                f"Unsupported audio format '{fmt}'. "
                f"Choose one of {', '.join(_ALLOWED_FORMATS)}."
            )
        return normalized

    def _auth_headers(self, idempotency_key: Optional[str] = None) -> Dict[str, str]:
        if not self.api_key:
            raise ValueError(
                "Missing Mozart AI API key. Pass api_key=... or set "
                f"the {self.api_key_env_var} environment variable."
            )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if idempotency_key:
            headers["idempotency-key"] = idempotency_key
        return headers

    def _extract_job_id(self, response: requests.Response, action: str) -> str:
        response.raise_for_status()
        payload = response.json()
        job_id = (payload.get("job") or {}).get("id")
        if not job_id:
            raise RuntimeError(
                f"Mozart AI {action} response did not contain a job id: {payload}"
            )
        return job_id

    def _wait_for_job(self, job_id: str, until: str = "playable") -> Dict[str, Any]:
        """Long-poll /jobs/wait until `all_settled` is true, then return the job."""
        for attempt in range(self.max_poll_retries):
            self._trace(
                "wait_for_job",
                f"job_id={job_id} attempt={attempt + 1}/{self.max_poll_retries}",
            )
            response = self.session.post(
                f"{self.api_base_url}/jobs/wait",
                headers=self._auth_headers(),
                json={
                    "job_ids": [job_id],
                    "until": until,
                    "wait_seconds": self.wait_seconds,
                },
                timeout=self.request_timeout + self.wait_seconds + 5,
            )
            response.raise_for_status()
            payload = response.json()
            jobs = payload.get("jobs") or []
            self._trace(
                "wait_for_job",
                f"all_settled={payload.get('all_settled')} jobs={len(jobs)}",
            )

            if payload.get("all_settled") and jobs:
                return jobs[0]

            if jobs:
                status = (jobs[0].get("status") or "").lower()
                if status in {"failed", "error", "cancelled", "canceled"}:
                    detail = jobs[0].get("error") or jobs[0].get("message") or "unknown error"
                    raise RuntimeError(
                        f"Mozart AI job {job_id} ended with status '{status}': {detail}"
                    )

            self._debug(
                f"wait {attempt + 1}/{self.max_poll_retries} "
                f"(all_settled={payload.get('all_settled')})"
            )

        raise TimeoutError(
            f"Mozart AI job {job_id} did not settle after "
            f"{self.max_poll_retries} polls ({self.max_poll_retries * self.wait_seconds}s)."
        )

    def _create_song(self, prompt: str, **kwargs) -> str:
        """Submit a song generation job and return its job id."""
        payload: Dict[str, Any] = {"prompt": prompt}
        for optional_key in ("lyrics", "title", "style", "tags", "instrumental"):
            value = kwargs.get(optional_key)
            if value is not None:
                payload[optional_key] = value

        self._trace(
            "create_song.post",
            f"url={self.api_base_url}/songs timeout={self.request_timeout} "
            f"payload_keys={list(payload.keys())}",
        )
        response = self.session.post(
            f"{self.api_base_url}/songs",
            headers=self._auth_headers(idempotency_key=str(uuid.uuid4())),
            json=payload,
            timeout=self.request_timeout,
        )
        self._trace("create_song.post", f"http_status={response.status_code}")
        job_id = self._extract_job_id(response, "create-song")
        self._debug(f"song job created: {job_id}")
        return job_id

    def _generate_song_ids(self, prompt: str, **kwargs) -> List[str]:
        job_id = self._create_song(prompt, **kwargs)
        job = self._wait_for_job(job_id, until=kwargs.get("until", "playable"))
        song_ids = list(job.get("song_ids") or [])
        if not song_ids:
            raise RuntimeError(
                f"Mozart AI job {job_id} settled without any song_ids: {job}"
            )
        return song_ids

    def _download_song(self, song_id: str, audio_format: str = "mp3") -> bytes:
        """Resolve a signed URL for `song_id` and fetch the audio bytes."""
        audio_format = self._validate_format(audio_format)
        self._trace("download_song.resolve", f"song_id={song_id} format={audio_format}")
        response = self.session.post(
            f"{self.api_base_url}/songs/{song_id}/download",
            headers=self._auth_headers(),
            json={"format": audio_format},
            timeout=self.request_timeout,
        )
        response.raise_for_status()
        payload = response.json()
        url = payload.get("url")
        if not url:
            raise RuntimeError(
                f"Mozart AI download response did not contain a url: {payload}"
            )

        self._trace("download_song.get", "fetching signed url")
        audio_response = self.session.get(url, timeout=self.request_timeout)
        audio_response.raise_for_status()
        data = audio_response.content
        self._trace("download_song.get", f"bytes={len(data)}")
        return data

    def _save_variants(
        self,
        song_ids: List[str],
        audio_format: str,
        file_prefix: str,
    ) -> List[Path]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        saved: List[Path] = []
        for index, song_id in enumerate(song_ids):
            data = self._download_song(song_id, audio_format=audio_format)
            path = self.output_dir / f"{file_prefix}_{index}.{audio_format}"
            path.write_bytes(data)
            saved.append(path)
        return saved

    def _maybe_save(
        self,
        song_ids: List[str],
        audio_bytes: bytes,
        audio_format: str,
        **kwargs,
    ) -> None:
        if kwargs.get("save_all", False):
            self._save_variants(
                song_ids,
                audio_format=audio_format,
                file_prefix=kwargs.get("file_prefix", "mozart_song"),
            )
        save_path = kwargs.get("save_path")
        if save_path:
            target = Path(save_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(audio_bytes)
            self._debug(f"saved primary song to {target}")

    # ── Public API ──────────────────────────────────────────────────────────
    def get_me(self) -> Dict[str, Any]:
        """Validate the API key by fetching the current account profile."""
        response = self.session.get(
            f"{self.api_base_url}/me",
            headers=self._auth_headers(),
            timeout=self.request_timeout,
        )
        response.raise_for_status()
        return response.json()

    def generate_music(self, prompt: str, **kwargs) -> bytes:
        """Generate a full song (Mozart AI always produces vocals) from a prompt.

        Keyword options:
            format      : target audio container (mp3/wav/flac/m4a)
            until       : job settle criterion ('playable' or 'complete')
            save_path   : optional path for the primary song
            save_all    : also persist every variant in output_dir
            file_prefix : filename prefix when save_all=True
        """
        self._trace("generate_music", f"prompt={prompt!r} kwargs={kwargs}")
        song_ids = self._generate_song_ids(prompt, **kwargs)
        self._trace("generate_music", f"song_ids={song_ids}")
        audio_format = self._validate_format(kwargs.get("format", self.default_format))
        audio_bytes = self._download_song(song_ids[0], audio_format=audio_format)
        self._trace("generate_music", f"audio_bytes={len(audio_bytes)}")
        self._maybe_save(song_ids, audio_bytes, audio_format, **kwargs)
        return audio_bytes

    def generate_song(self, prompt: str, **kwargs) -> bytes:
        """Alias for generate_music — Mozart AI only produces complete songs."""
        return self.generate_music(prompt, **kwargs)

    def generate_song_from_lyrics(self, prompt: str, lyrics: str, **kwargs) -> bytes:
        """Generate a song conditioned on both a musical prompt and explicit lyrics."""
        fused = f"{prompt}\n\n[Lyrics]\n{lyrics}" if lyrics else prompt
        return self.generate_music(fused, **kwargs)

    def inpaint_song(
        self,
        source_song_id: str,
        start_seconds: float,
        end_seconds: float,
        prompt: Optional[str] = None,
        lyrics: Optional[str] = None,
        audio_format: str = "mp3",
        **kwargs,
    ) -> bytes:
        """Rewrite a passage of an existing song, preserving the surrounding music.

        The passage must span between 3 and 60 seconds. The source song is left
        untouched; Mozart AI produces two new songs per inpaint request.
        """
        span = float(end_seconds) - float(start_seconds)
        if not _ALLOWED_INPAINT_SPAN[0] <= span <= _ALLOWED_INPAINT_SPAN[1]:
            raise ValueError(
                f"Inpaint passage must span between {_ALLOWED_INPAINT_SPAN[0]} "
                f"and {_ALLOWED_INPAINT_SPAN[1]} seconds (got {span:.2f}s)."
            )
        if not prompt and not lyrics:
            raise ValueError("Inpaint requires at least one of prompt or lyrics.")

        payload: Dict[str, Any] = {
            "source_song_id": source_song_id,
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
        }
        if prompt:
            payload["prompt"] = prompt
        if lyrics:
            payload["lyrics"] = lyrics

        response = self.session.post(
            f"{self.api_base_url}/inpaints",
            headers=self._auth_headers(idempotency_key=str(uuid.uuid4())),
            json=payload,
            timeout=self.request_timeout,
        )
        job_id = self._extract_job_id(response, "inpaint")
        job = self._wait_for_job(job_id, until=kwargs.get("until", "playable"))
        song_ids = list(job.get("song_ids") or [])
        if not song_ids:
            raise RuntimeError(
                f"Mozart AI inpaint job {job_id} settled without song_ids: {job}"
            )
        audio_format = self._validate_format(audio_format)
        return self._download_song(song_ids[0], audio_format=audio_format)

    def create_stem(
        self,
        instrument: str,
        bars: int,
        bpm: int,
        key: str,
        key_mode: str,
        prompt: Optional[str] = None,
        audio_format: str = "wav",
        **kwargs,
    ) -> bytes:
        """Generate a bar-aligned solo loop for the given instrument and tempo."""
        if int(bars) not in _ALLOWED_STEM_BARS:
            raise ValueError(
                f"Stem length must be one of {_ALLOWED_STEM_BARS} bars (got {bars})."
            )

        payload: Dict[str, Any] = {
            "instrument": instrument,
            "bars": int(bars),
            "bpm": int(bpm),
            "key": key,
            "key_mode": key_mode,
        }
        if prompt:
            payload["prompt"] = prompt

        response = self.session.post(
            f"{self.api_base_url}/stems",
            headers=self._auth_headers(idempotency_key=str(uuid.uuid4())),
            json=payload,
            timeout=self.request_timeout,
        )
        job_id = self._extract_job_id(response, "stem")
        job = self._wait_for_job(job_id, until=kwargs.get("until", "playable"))
        song_ids = list(job.get("song_ids") or [])
        if not song_ids:
            raise RuntimeError(
                f"Mozart AI stem job {job_id} settled without song_ids: {job}"
            )
        audio_format = self._validate_format(audio_format)
        return self._download_song(song_ids[0], audio_format=audio_format)

    def list_models(self, **kwargs) -> List[str]:
        """Mozart AI exposes a single managed generation model."""
        return ["mozart-ai"]

    def get_zoo(self) -> List[Dict[str, Any]]:
        return []

    def close(self) -> None:
        try:
            self.session.close()
        except Exception as exc:  # pragma: no cover - defensive
            trace_exception(exc)

    # ── Resource management contract ────────────────────────────────────────
    def is_local(self) -> bool:
        return False

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        return True

    def has_active_resources(self) -> bool:
        return False

    def get_loaded_models(self) -> List[str]:
        return ["mozart-ai"]

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        return True

    def install_model(self, model_name: str, **kwargs) -> dict:
        return {"status": False, "message": "Remote API; models are managed by Mozart AI."}

    def download_from_zoo(
        self,
        index: int,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        return {"status": False, "message": "Remote API; models are managed by Mozart AI."}
