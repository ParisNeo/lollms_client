
"""
Simple image generation agent — new modality system.

Image generation/editing are TAG capabilities, not chat() kwargs.
Activation levers:
  1. A live TTI binding on the client (create_tti=True in get_client_from_env).
  2. enable_artefacts=True so the generated image persists as an artefact.
Just ask for an image; the model emits <generate_image> / <edit_image>.
"""
from pathlib import Path
from ascii_colors import ASCIIColors
from lollms_client import LollmsClient, MSG_TYPE
from lollms_client.lollms_config_cli_env import get_client_from_env
from lollms_client.lollms_discussion import LollmsDiscussion

images_path = Path(__file__).parent / "workspaces"
images_path.mkdir(parents=True, exist_ok=True)

lc: LollmsClient = get_client_from_env(create_tti=True)
ld = LollmsDiscussion(lc, workspace_path=images_path)

if not getattr(lc, "tti", None):
    ASCIIColors.warning(
        "No TTI binding is active: <generate_image> tags will be ignored. "
        "Configure a TTI backend so create_tti=True yields a live client.tti."
    )
else:
    ASCIIColors.success("TTI binding active: image generation tags are enabled.")

def _on_chunk(chunk, msg_type, metadata):
    if msg_type == MSG_TYPE.MSG_TYPE_CHUNK:
        print(chunk, end="", flush=True)
        return True
    return True

print("\n--- Image Generation Chat Started (type 'exit' to quit) ---")
print("Ask e.g.: 'Generate an image of a rabbit at a gala'\n")
while True:
    user_input = input("you> ")
    if user_input.lower() in {"exit", "quit"}:
        break

    try:
        ld.chat(
            user_input,
            streaming_callback=_on_chunk,
            enable_artefacts=True,
            enforce_end_tag=True,
        )
        print()
    except Exception as e:
        ASCIIColors.error(f"Error during chat: {e}")

print(f"\nGenerated images are stored under: {images_path}")
