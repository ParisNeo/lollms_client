
"""Demo: make a plot → look at it → enhance it.

This example shows the full visual-inspection loop:

  1. The agent generates a first plot (matplotlib) and saves it to the workspace.
  2. The agent calls ``tool_look_at_image`` to attach the plot's pixels to its
     own context — the chat's generic image collector turns the tool result's
     base64 field into an actual image block on the next round.
  3. The agent looks at the plot, critiques it (e.g. "the y-axis label is
     clipped"), regenerates it with the improvement, and looks again.

The critical piece — tool results can return a base64 image in *any* field —
is handled by ``lollms_client.lollms_chat_core.inject_tool_images_for_vlm``.
That helper walks the whole tool result dict (nested dicts/lists included),
finds every base64 image (a data URI or bare blob with a valid image magic
header), and turns it into an ``image_url`` content block for the vision model.

Requires: matplotlib (pip install matplotlib) and a vision-capable LLM profile
in your lollms_client config (``VISION_ENABLED=true``).
"""

from __future__ import annotations

import os
import sys

# Ensure the in-repo package is importable when running the example directly.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.abspath(os.path.join(_HERE, "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lollms_client import EventMode, LollmsClient, LollmsPersonality  # noqa: E402


def _build_client() -> LollmsClient:
    """Builds a LollmsClient from the user's saved lollms_client config.

    The GUI and CLI both write a ``~/.lollms_client/config.yaml``. We use the
    same extractor so the example is a drop-in for a real session.
    """
    import yaml
    from lollms_client.lollms_config_cli_env import (
        _extract_bindings_from_env,
        _extract_profiles_from_env,
    )

    cfg_path = os.path.join(os.path.expanduser("~"), ".lollms_client", "config.yaml")
    if not os.path.exists(cfg_path):
        raise SystemExit(
            f"No lollms_client config found at {cfg_path}. "
            "Run `lollms_client` (CLI wizard) once to create one."
        )

    with open(cfg_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    def _flatten(d, prefix=""):
        out = {}
        for k, v in d.items():
            key = f"{prefix}_{k}" if prefix else k
            if isinstance(v, dict):
                out.update(_flatten(v, key))
            else:
                out[key] = v
        return out

    env = {k.upper(): str(v) for k, v in _flatten(raw).items()}
    bindings = _extract_bindings_from_env("LLM", env)
    profiles = _extract_profiles_from_env("LLM", bindings, env)

    # Keep only vision-capable profiles for this demo — the loop only makes
    # sense when the active model can actually see the plot.
    vision_profiles = {k: v for k, v in profiles.items() if v.get("vision_enabled")}
    if not vision_profiles:
        raise SystemExit(
            "No vision-capable LLM profile is configured. Edit ~/.lollms_client/config.yaml "
            "and set VISION_ENABLED=true on your active profile."
        )
    for alias in vision_profiles:
        vision_profiles[alias]["is_default"] = alias == next(iter(vision_profiles))

    return LollmsClient(
        llm_binding_profiles=bindings,
        llm_model_profiles=vision_profiles,
        lazy_modalities={"tts", "tti", "stt", "ttv", "ttm", "connection", "rag", "tools"},
    )


def main() -> int:
    client = _build_client()

    if not client.has_vision_capability():
        raise SystemExit(
            "Active model reports no vision capability. Run this example with "
            "a vision-capable profile (VISION_ENABLED=true)."
        )

    # 1. Build a personality — this is the object that owns the visual-inspection
    #    loop, tool admission and the generic image collector.
    workspace = os.path.abspath(os.path.join(_HERE, "..", "..", "workspace_plot_demo"))
    os.makedirs(workspace, exist_ok=True)

    personality = LollmsPersonality(
        name="Plot Enhancer",
        system_prompt=(
            "You are a data visualization expert. When asked to plot something:\n"
            "1. Use `tool_execute_python_code` to build a matplotlib plot and save it as a PNG file.\n"
            "2. Call `tool_look_at_image` on the file to see it — the image will be attached to your context as a real image.\n"
            "3. Critique the plot honestly (is the title readable? labels clipped? legend present? colors distinct?).\n"
            "4. Rewrite the plotting script with your improvements and re-plot the SAME filename.\n"
            "5. Call `tool_look_at_image` again to confirm the improvement.\n"
            "6. Only finish (emit `<done/>`) once the plot looks presentation-ready."
        ),
        lollms_client=client,
        workspace_path=workspace,
    )

    # 2. Kick off the loop. The model drives the whole cycle through tool calls;
    #    every tool result carrying a base64 image is picked up by the generic
    #    collector and attached to the user's message for the next round.
    result = personality.chat(
        prompt=(
            "Create a line plot of `y = sin(x) + 0.2 * cos(3x)` for x in [0, 2π]. "
            "Save it as `sine_plot.png` in the workspace. Then look at it with `tool_look_at_image`, "
            "critique what you see, and enhance the plot (better title, axis labels, a legend, "
            "and a subtle grid). Save the improved version to the same filename and look again to confirm."
        ),
        streaming_callback=lambda chunk, msg_type, meta: print(chunk, end="", flush=True),
        max_reasoning_steps=12,
        enable_artefacts=True,
        enable_shell=False,
        enable_python_exec=True,
        enable_workspace_tools=True,
        event_mode=EventMode.PROCESSING_TAG_MODE,
    )

    print("\n\n=== Loop result ===")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
