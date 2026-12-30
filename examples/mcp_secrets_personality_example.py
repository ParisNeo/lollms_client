
"""Example: a per-personality security profile authenticating an MCP server.

Demonstrates the whole chain end-to-end:

    secret backend (env_file / vault_file / os_keyring)
        → security profile ("prod-mcp") with an MCP matrix
        → LollmsPersonality instance bound to that profile
        → MCPBinding resolves the credential at tool-call time
        → Authorization header goes out; the model sees a normal tool result

The handbag's mcp/*.yaml declares a REFERENCE (`auth.secret_ref`), never a
credential. Two personalities from the same handbag can hold different
profiles / credentials and their MCP sessions stay isolated.

Run with::

    LOLLMS_SECRET_MCP_FILESYSTEM_TOKEN=your-token python examples/mcp_secrets_personality_example.py

Requires that the MCP server declared in the handbag be reachable.
"""

from __future__ import annotations

import os
from pathlib import Path

from lollms_client import LollmsClient
from lollms_client.lollms_personality import LollmsPersonality


def build_client() -> LollmsClient:
    """Client with an env-file secret backend + one named security profile."""
    return LollmsClient(
        # The secret backend is registered via the two-tier profile system,
        # exactly like llm/tts/… — here we use the read-through env_file one.
        secret_binding_profiles={
            "secrets-master": {
                "binding_name": "env_file",
                "binding_config": {
                    "profiles": {
                        "prod-mcp": {
                            # Matrix: MCP server_id → SecretRef.key
                            "mcp_matrix": {
                                "filesystem": "mcp:filesystem:token",
                            }
                        }
                    },
                },
            }
        },
        secret_model_profiles={
            "prod-mcp-secrets": {
                "binding_profile_name": "secrets-master",
                "is_default": True,
            }
        },
    )


def main() -> None:
    if not os.environ.get("LOLLMS_SECRET_MCP_FILESYSTEM_TOKEN"):
        print(
            "Set LOLLMS_SECRET_MCP_FILESYSTEM_TOKEN first — it is what the "
            "env_file secret backend will resolve for the 'filesystem' MCP server."
        )
        return

    client = build_client()

    handbag_path = Path(__file__).resolve().parent.parent / "my_research_handbag"
    personality = LollmsPersonality.from_handbag(
        handbag_path,
        lollms_client=client,
        security_profile="prod-mcp",  # <- activation of the profile
    )
    print(f"Personality '{personality.name}' uses security profile: {personality.security_profile}")

    # ── Optional: switch the profile on the fly ───────────────────────────
    # personality.set_security_profile("dev-github")   # takes effect on the next tool call
    # personality.rotate_credentials()                  # re-resolve after a secret change

    # ── Ask the agent to use an MCP tool ──────────────────────────────────
    # (Requires a working LLM binding; this example only drives the MCP layer.)
    # result = personality.chat("List the files in the workspace via the filesystem MCP tool.")
    # print(result)

    # Show the mounted MCP specs (secret references only; values never appear):
    for spec in getattr(personality, "_mcp_denied_tool_names", []) or []:
        print(f"Denied by handbag security posture: {spec}")


if __name__ == "__main__":
    main()
