
"""Simple Text-to-Video (TTV) generation example.

Prerequisites
-------------
Configure the Text-to-Video *and* Text-to-Image profiles once with the wizard::

    lollms-config

The client below is hydrated directly from that saved configuration, so this
script never hard-codes a binding, host, port or model: whatever profile you
marked as default in ``lollms-config`` is what runs.

Usage
-----
Check that the configuration is usable (no generation)::

    python examples/simple/simple_ttv_generation.py --check

Generate with explicit settings::

    python examples/simple/simple_ttv_generation.py \\
        --prompt "waves crashing on a rocky shore at sunset, cinematic" \\
        --fps 24 --seconds 4

Generate interactively (prompts for the text, the fps and the duration)::

    python examples/simple/simple_ttv_generation.py
"""
from __future__ import annotations

import argparse
import base64
import struct
import time
from pathlib import Path
from typing import Any, Dict, Optional

from ascii_colors import ASCIIColors

from lollms_client import LollmsClient
from lollms_client.lollms_config_cli_env import get_client_from_env

# Most modern video diffusion models only accept frame counts on a ``n * k + 1``
# grid. ``8 * k + 1`` satisfies every one of them we ship a binding for:
#   * CogVideoX / LTX-Video expect ``8 * k + 1``
#   * Wan 2.x expects ``4 * k + 1`` (which ``8 * k + 1`` also satisfies)
MODEL_FRAME_GRID = 8

DEFAULT_FPS = 24
DEFAULT_SECONDS = 4.0
MIN_PAYLOAD_BYTES = 1024


def binding_label(binding: Any) -> str:
    """Best-effort human readable name for an active binding instance."""
    return getattr(binding, "binding_name", None) or type(binding).__name__


def capabilities_of(binding: Any) -> Dict[str, bool]:
    """Capability map of a binding, or an empty map when it cannot report one."""
    try:
        return binding.get_capabilities() or {}
    except Exception:  # noqa: BLE001 - a probe must never break the example
        return {}


def frames_for_duration(fps: int, seconds: float) -> int:
    """Translate a human duration into a frame count the models accept.

    Combines the two settings the user cares about (``fps`` and ``seconds``)
    into the frame count that frame-driven bindings consume, snapped onto the
    model frame grid so the backend does not reject the request.
    """
    requested_frames = max(1, round(fps * seconds))
    steps = max(1, round((requested_frames - 1) / MODEL_FRAME_GRID))
    aligned_frames = MODEL_FRAME_GRID * steps + 1
    if aligned_frames != requested_frames:
        ASCIIColors.info(
            f"{requested_frames} frames ({fps} fps x {seconds:g}s) snapped to "
            f"{aligned_frames} frames to match the {MODEL_FRAME_GRID}k+1 model grid."
        )
    return aligned_frames


def sniff_video_container(payload: bytes) -> Optional[str]:
    """Detect the container from its magic bytes (``mp4`` or ``webm``)."""
    if len(payload) > 12 and payload[4:8] == b"ftyp":
        return "mp4"
    if payload[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    return None


def mp4_duration_seconds(payload: bytes) -> Optional[float]:
    """Read a clip's duration from its ``mvhd`` atom, when it can be found.

    Video servers stream the response, so ``moov`` usually lands *after* the
    (large) ``mdat`` payload: the atom is searched for globally rather than with
    a head-only box walk. Returns ``None`` when the atom is absent or malformed.
    """
    mvhd_at = payload.find(b"mvhd")
    if mvhd_at == -1 or mvhd_at + 36 > len(payload):
        return None
    try:
        if payload[mvhd_at + 4] == 0:
            timescale, duration = struct.unpack(">II", payload[mvhd_at + 16:mvhd_at + 24])
        else:
            timescale = struct.unpack(">I", payload[mvhd_at + 24:mvhd_at + 28])[0]
            duration = struct.unpack(">Q", payload[mvhd_at + 28:mvhd_at + 36])[0]
    except struct.error:
        return None
    return duration / timescale if timescale else None


def sniff_image_extension(payload: bytes) -> Optional[str]:
    """Detect the image container from its magic bytes."""
    if payload[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if payload[:2] == b"\xff\xd8":
        return "jpg"
    if payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
        return "webp"
    return None


def ensure_video_binding(client: Any) -> Any:
    """Return a live TTV binding or explain how to configure one.

    ``generate_video`` lazy-mounts on its own, but doing it here lets the example
    report an actionable configuration message (and print the binding
    capabilities) instead of a bare error from deep inside the client.
    """
    if client.ttv is not None:
        return client.ttv
    if client.ensure_ttv():
        return client.ttv
    raise RuntimeError(
        "No TTV (text-to-video) binding is configured.\n"
        "Run the configuration wizard and add a TTV binding + default model profile:\n"
        "    lollms-config\n"
        "then re-run this example."
    )


def generate_poster(
    client: Any,
    prompt: str,
    output_dir: Path,
    stem: str,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Optional[Path]:
    """Render a poster/storyboard image for the clip with the TTI binding.

    This is what the ``create_tti=True`` half of the client is for: the same
    configuration drives a still frame previewing the video.
    """
    if client.tti is None and not client.ensure_tti():
        ASCIIColors.warning(
            "No TTI (text-to-image) binding is configured; skipping the poster image.\n"
            "Add one with: lollms-config"
        )
        return None

    tti_kwargs: Dict[str, Any] = {}
    if width:
        tti_kwargs["width"] = width
    if height:
        tti_kwargs["height"] = height

    ASCIIColors.info(f"Rendering a poster image with TTI binding '{binding_label(client.tti)}'...")
    payload = client.generate_image(prompt=prompt, **tti_kwargs)

    if hasattr(payload, "first_image_bytes"):
        payload = payload.first_image_bytes()
    if isinstance(payload, str):
        # Some backends hand back a base64 string instead of raw bytes.
        payload = base64.b64decode(payload)

    data = bytes(payload)
    extension = sniff_image_extension(data)
    if extension is None:
        ASCIIColors.warning("The TTI backend returned no recognisable image; skipping the poster.")
        return None

    poster_path = output_dir / f"{stem}_poster.{extension}"
    poster_path.write_bytes(data)
    ASCIIColors.success(f"Poster image saved to {poster_path}")
    return poster_path


def generate_video(
    client: Any,
    prompt: str,
    fps: int,
    seconds: float,
    output_dir: Path,
    negative_prompt: str = "",
    seed: int = -1,
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
) -> Path:
    """Generate the clip and write it to ``output_dir``. Returns the video path."""
    ttv_binding = ensure_video_binding(client)
    num_frames = frames_for_duration(fps, seconds)

    # Bindings disagree on how duration is expressed, and unknown kwargs are
    # ignored rather than rejected (see docs/TTV_VIDEO_GENERATION.md §2), so we
    # send every representation and let each backend pick the one it reads:
    #   * frame-driven     (diffusers, sd.cpp) -> num_frames + fps
    #   * server/frame API (lollms)            -> num_frames + fps (+ duration)
    #   * duration-driven  (vLLM-Omni/MiniMax) -> duration, derived from frames
    request_kwargs: Dict[str, Any] = {
        "fps": fps,
        "num_frames": num_frames,
        "duration": round(num_frames / fps, 3),
        "negative_prompt": negative_prompt,
        "seed": seed,
    }
    if width:
        request_kwargs["width"] = width
    if height:
        request_kwargs["height"] = height
    if steps:
        request_kwargs["num_inference_steps"] = steps
        request_kwargs["steps"] = steps
    if guidance_scale is not None:
        request_kwargs["guidance_scale"] = guidance_scale

    caps = capabilities_of(ttv_binding)
    ASCIIColors.info(f"Active TTV binding: '{binding_label(ttv_binding)}' {caps or ''}")
    ASCIIColors.info(
        f"Generating {seconds:g}s of video ({num_frames} frames @ {fps} fps) — "
        f"this can take several minutes..."
    )

    started_at = time.time()
    payload = client.generate_video(prompt, **request_kwargs)
    elapsed = time.time() - started_at

    data = bytes(payload or b"")
    if len(data) < MIN_PAYLOAD_BYTES:
        raise RuntimeError(
            f"The TTV backend returned only {len(data)} bytes, which is not a video. "
            f"Payload preview: {data[:300]!r}"
        )

    container = sniff_video_container(data)
    if container is None:
        raise RuntimeError(
            "The TTV backend returned data without an mp4/webm signature, so it is "
            f"not a playable video. Payload preview: {data[:300]!r}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / f"video_{time.strftime('%Y%m%d_%H%M%S')}.{container}"
    video_path.write_bytes(data)

    ASCIIColors.success(
        f"Video saved to {video_path} "
        f"({len(data) / 1024 / 1024:.1f} MB, generated in {elapsed:.1f}s)"
    )

    actual_seconds = mp4_duration_seconds(data) if container == "mp4" else None
    if actual_seconds is not None:
        ASCIIColors.info(f"Clip duration: {actual_seconds:.2f}s")
        if abs(actual_seconds - seconds) > max(1.0, seconds * 0.5):
            if actual_seconds > seconds:
                # Overshoot on a *shorter* request is the unmistakable signature of a
                # hard clamp: the backend ignored the request entirely and rendered
                # its fixed length (MiniMax-H3 always emits 107 frames @ 24fps).
                ASCIIColors.warning(
                    f"The backend ignored the requested {seconds:g}s and produced "
                    f"{actual_seconds:.2f}s. That is a hard clamp inside the model/"
                    f"server, not a client-side setting: this deployment always emits "
                    f"~{actual_seconds:.2f}s clips. To get a different length you need "
                    f"a model profile whose supported duration covers it."
                )
            else:
                ASCIIColors.warning(
                    f"The backend produced {actual_seconds:.2f}s instead of the "
                    f"requested {seconds:g}s: this model/binding clamps duration to "
                    f"its own supported range."
                )
    return video_path


def check_configuration(client: Any) -> bool:
    """Report whether the saved configuration can actually generate media."""
    ok = True
    for modality, ensure in (("TTV", client.ensure_ttv), ("TTI", client.ensure_tti)):
        binding = getattr(client, modality.lower(), None)
        if binding is None and not ensure():
            ASCIIColors.error(f"{modality}: NOT configured — add it with `lollms-config`.")
            ok = False
            continue
        caps = capabilities_of(binding)
        suffix = f" {caps}" if caps else ""
        ASCIIColors.success(f"{modality}: ready via '{binding_label(binding)}'{suffix}")

    if not ok:
        print("\nRun `lollms-config`, add the missing modality, mark a model profile as")
        print("default, save, then re-run this example.")
    return ok


def ask(label: str, default: Any, caster: Any) -> Any:
    """Ask for a value on stdin, falling back to ``default`` when unusable."""
    try:
        raw = input(f"{label} [{default}]: ").strip()
    except EOFError:
        return default
    if not raw:
        return default
    try:
        return caster(raw)
    except (TypeError, ValueError):
        ASCIIColors.warning(f"Invalid value {raw!r}; keeping {default}.")
        return default


def ask_prompt() -> str:
    """Ask for the generation prompt until something non-empty is typed."""
    while True:
        try:
            prompt = input("Video prompt: ").strip()
        except EOFError as exc:
            raise RuntimeError(
                "No prompt provided. Pass one with --prompt \"...\" or run interactively."
            ) from exc
        if prompt:
            return prompt
        ASCIIColors.warning("The prompt cannot be empty.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Text-to-video generation driven by the lollms-config profiles."
    )
    parser.add_argument("--prompt", help="Text description of the video to generate.")
    parser.add_argument("--fps", type=int, help=f"Frames per second (default: {DEFAULT_FPS}).")
    parser.add_argument(
        "--seconds",
        type=float,
        help=f"How many seconds to generate (default: {DEFAULT_SECONDS:g}).",
    )
    parser.add_argument("--negative-prompt", default="", help="What to steer away from.")
    parser.add_argument("--seed", type=int, default=-1, help="RNG seed; -1 means random.")
    parser.add_argument("--width", type=int, help="Video width; omit to use the profile default.")
    parser.add_argument("--height", type=int, help="Video height; omit to use the profile default.")
    parser.add_argument("--steps", type=int, help="Denoising steps; omit to use the profile default.")
    parser.add_argument(
        "--guidance-scale", type=float, help="CFG scale; omit to use the profile default."
    )
    parser.add_argument(
        "--output-dir", default="output", help="Directory receiving the generated files."
    )
    parser.add_argument(
        "--no-poster", action="store_true", help="Skip the TTI poster image."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify that the saved TTV/TTI configuration is usable, then exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Validate the request *before* touching the configuration: building the
    # client resolves profiles and may probe a remote backend, which is wasted
    # work when the arguments were never usable.
    if not args.check:
        prompt = args.prompt or ask_prompt()
        fps = args.fps if args.fps is not None else ask("Frames per second", DEFAULT_FPS, int)
        seconds = (
            args.seconds
            if args.seconds is not None
            else ask("Seconds to generate", DEFAULT_SECONDS, float)
        )
        if fps <= 0:
            raise SystemExit("--fps must be greater than 0.")
        if seconds <= 0:
            raise SystemExit("--seconds must be greater than 0.")

    # TTI and TTV are opt-in: get_client_from_env() only instantiates the
    # modalities explicitly requested here.
    lc: LollmsClient = get_client_from_env(create_tti=True, create_ttv=True)

    if args.check:
        raise SystemExit(0 if check_configuration(lc) else 1)

    output_dir = Path(args.output_dir)

    try:
        video_path = generate_video(
            client=lc,
            prompt=prompt,
            fps=fps,
            seconds=seconds,
            output_dir=output_dir,
            negative_prompt=args.negative_prompt,
            seed=args.seed,
            width=args.width,
            height=args.height,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
        )
    except Exception as exc:  # noqa: BLE001 - surface backend errors readably
        ASCIIColors.error(f"Video generation failed: {exc}")
        print(
            "\nTroubleshooting:\n"
            "  * Verify the configured backend is reachable:  --check\n"
            "  * Heavy video models need minutes per clip; a server-side read\n"
            "    timeout (e.g. 'Read timed out') means the backend was too slow,\n"
            "    not that the request was wrong. Retry, or raise the TTV\n"
            "    'timeout' value in `lollms-config`.\n"
            "  * Lower --seconds / --steps, or use a smaller model profile."
        )
        raise SystemExit(1) from exc

    if not args.no_poster:
        generate_poster(
            client=lc,
            prompt=prompt,
            output_dir=video_path.parent,
            stem=video_path.stem,
            width=args.width,
            height=args.height,
        )


if __name__ == "__main__":
    main()
