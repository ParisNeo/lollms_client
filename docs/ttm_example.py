
"""
Runnable Text-To-Music (TTM) example for lollms_client.

Steps:
  1. List available TTM bindings.
  2. Create one (default: local `diffusers` daemon).
  3. Generate a short musical clip and report the saved file path.

Run:
    python docs/ttm_example.py
    python docs/ttm_example.py replicate_ttm
"""
import sys
import os

from lollms_client.lollms_ttm_binding import LollmsTTMBindingManager


def list_bindings(manager: "LollmsTTMBindingManager") -> list:
    """Return the names of the TTM bindings the manager can create."""
    # The manager exposes its registry; fall back to a direct scan if needed.
    try:
        return list(manager.get_available_bindings())
    except AttributeError:
        from pathlib import Path
        root = Path(__file__).resolve().parent.parent / "src" / "lollms_client" / "ttm_bindings"
        return sorted(
            p.name for p in root.iterdir()
            if p.is_dir() and (p / "__init__.py").exists()
        )


def build_binding(manager: "LollmsTTMBindingManager", name: str):
    """Instantiate a binding with sensible defaults for the demo."""
    if name == "diffusers":
        return manager.create_binding(
            "diffusers",
            host="127.0.0.1",
            port=9637,
            auto_start_server=True,
            model_name="MiniMaxAI/MiniMax-Music3",
            num_inference_steps=30,
            duration=30.0,
        )
    if name == "replicate_ttm":
        return manager.create_binding(
            "replicate_ttm",
            api_key=os.environ.get("REPLICATE_API_TOKEN", ""),
        )
    # Cloud bindings: map the real binding name -> its API-key environment var.
    cloud_env_vars = {
        "suno": "SUNO_API_KEY",
        "mozart_ai": "MOZART_API_KEY",
        "stability_ai_ttm": "STABILITY_AI_API_KEY",
        "topmediai_ttm": "TOPMEDIAI_API_KEY",
        "beatoven_ai_ttm": "BEATOVEN_API_KEY",
    }
    if name in cloud_env_vars:
        return manager.create_binding(name, api_key=os.environ.get(cloud_env_vars[name], ""))
    # acestep_cpp / anything else: try zero-arg construction.
    return manager.create_binding(name)


def main() -> int:
    manager = LollmsTTMBindingManager()
    bindings = list_bindings(manager)
    print("Available TTM bindings:")
    for b in bindings:
        print("  -", b)

    name = sys.argv[1] if len(sys.argv) > 1 else "diffusers"
    if name not in bindings:
        print(f"\n[!] Unknown binding '{name}'. Pick one from the list above.")
        return 2

    print(f"\nCreating binding: {name}")
    ttm = build_binding(manager, name)

    prompt = "warm lo-fi jazz, vinyl crackle, rainy window, mellow saxophone"
    print(f"Generating music: {prompt!r}")
    output = ttm.generate_music(prompt, duration=30)
    print("Saved to:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
