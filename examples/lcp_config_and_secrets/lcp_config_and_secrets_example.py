
"""End-to-end example: LCP declarative configuration + secrets + required bindings.

Shows four things working together:

1. **Required bindings**: ``get_client_from_env(require_bindings=["llm","secrets"])``
   builds the client from the environment, and — if the LLM or the secrets
   binding is not configured — launches the interactive wizard automatically.
2. **Default toolset with custom config**: the bundled ``hue`` toolset is
   configured with a bridge IP and a Hue API key (the key resolved from the
   secrets subsystem).
3. **Handbag tools with credentials/config**: a handbag-provided toolset is
   bound to a secret profile so its credentials never live in the handbag.
4. **Custom extra tool with config+secret**: a user-authored toolset declaring
   its own ``CONFIG_SCHEMA`` (pydantic) is configured via ``ToolConfigBuilder``.

Credentials are ALWAYS resolved from the secrets subsystem (``SecretRef``), never
passed as literals in config files.

Run (after configuring LLM + secrets, e.g. via `lollms-client-config`):

    python examples/lcp_config_and_secrets/lcp_config_and_secrets_example.py
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from lollms_client.lollms_config_cli_env import get_client_from_env
from lollms_client.secret_bindings import SecretRef, SecretProfile
from lollms_client.tools_bindings.lcp import LCPBinding
from lollms_client.tools_bindings.lcp.tool_config import ToolConfigBuilder, schema_from_pydantic

HERE = Path(__file__).resolve().parent
CUSTOM_TOOLS_DIR = HERE / "custom_weather_tools"
DEFAULT_TOOLS_DIR = (
    Path(__file__).resolve().parents[1]
    / "src" / "lollms_client" / "tools_bindings" / "lcp" / "default_tools"
)


# ── 1. Build the client from env, REQUIRING llm + secrets ─────────────────────
# If either is missing, the wizard runs (and the call raises if still missing).
print("Building client from environment (require_bindings=['llm','secrets'])...")
client = get_client_from_env(require_bindings=["llm", "secrets"])

# Fetch the secrets binding (lazy-mounted by ensure_secrets under `client.secrets`).
secret_binding = client.get_modality_binding("secrets")
if secret_binding is None:
    raise RuntimeError("A secrets binding is required for this example.")


# ── 2. Declare + register a secret profile for the toolsets ────────────────────
# `mcp_matrix` maps a secret id (library[:field]) to a SecretRef key. The actual
# credential values live in the secret backend (vault/env/keyring), registered
# here with set_secret for the demo.
PROFILE = "home-suite"

# Store the demo credentials in the active secret backend (in real life you'd
# have set these once via the secret binding UI/CLI).
def _ensure_secret(key: str, value: str) -> None:
    ref = SecretRef(key=key, scope="global")
    if secret_binding.get_secret(ref) is None:
        secret_binding.set_secret(ref, value)


_ensure_secret("hue:api_key", "HUE-DEMO-KEY")
_ensure_secret("custom_weather:api_key", "WEATHER-DEMO-KEY")

secret_binding.register_profile(
    SecretProfile(
        name=PROFILE,
        mcp_matrix={
            "hue:api_key": "hue:api_key",                 # bundled hue toolset key
            "custom_weather:api_key": "custom_weather:api_key",  # custom tool key
        },
    )
)


# ── 3. Configure the BUNDLED default (hue) toolset with custom parameters ─────
class HueConfig(BaseModel):
    bridge_ip: str = Field(..., description="Hue bridge IP address.")
    api_key: str = Field("", json_schema_extra={"secret": True})


hue_schema = schema_from_pydantic("hue", HueConfig)
hue_config = (
    ToolConfigBuilder("hue", hue_schema)
    .set("bridge_ip", "192.168.1.42")           # plain parameter
    .set_secret("api_key", "hue:api_key")       # credential via SecretRef
    .resolve_secrets(secret_binding)
    .build()
)


# ── 4. Configure the CUSTOM extra tool (declares its own CONFIG_SCHEMA) ────────
from custom_weather_tools.TOOLS import WeatherConfig  # noqa: E402  (path-relative import for the demo)

weather_schema = schema_from_pydantic("custom_weather", WeatherConfig)
weather_config = (
    ToolConfigBuilder("custom_weather", weather_schema)
    .set("units", "imperial")
    .set_secret("api_key", "custom_weather:api_key")
    .resolve_secrets(secret_binding)
    .build()
)


# ── 5. Configure a HANDBAG tool with credentials/config ────────────────────────
# A handbag toolset is loaded like any other library; we bind its credentials to
# the same secret profile. (Here we reuse the weather schema as a stand-in for a
# handbag tool's declared config.)
handbag_schema = schema_from_pydantic("handbag_demo", WeatherConfig)
handbag_config = (
    ToolConfigBuilder("handbag_demo", handbag_schema)
    .set_secret("api_key", "custom_weather:api_key")  # resolved from profile/backend
    .resolve_secrets(secret_binding)
    .build()
)


# ── 6. Hand the configs to the LCP binding via host_tool_configs ───────────────
tools_folders = [CUSTOM_TOOLS_DIR]
if DEFAULT_TOOLS_DIR.exists():
    tools_folders.append(DEFAULT_TOOLS_DIR)

lcp = LCPBinding(
    tools_folders=[str(p) for p in tools_folders],
    host_tool_configs={
        "hue": hue_config,                 # built dict (from ToolConfigBuilder)
        "custom_weather_tools": weather_config,
        # "handbag_demo": handbag_config,  # add when the handbag tool is present
    },
)

client.tools = lcp  # make the configured LCP binding the client's tool binding

print("\nConfigured toolsets:")
print(" - hue               :", {k: ('***' if k == 'api_key' else v) for k, v in hue_config.items()})
print(" - custom_weather    :", {k: ('***' if k == 'api_key' else v) for k, v in weather_config.items()})
print(" - handbag_demo      :", {k: ('***' if k == 'api_key' else v) for k, v in handbag_config.items()})

# Execute the custom tool to prove the config + secret flowed through init.
custom_mod = lcp._get_or_load_tool_module(CUSTOM_TOOLS_DIR / "TOOLS.py")
if custom_mod is not None:
    result = custom_mod.tool_weather_now("Paris")
    print("\ncustom_weather tool result:", result)
else:
    print("\n(custom tool module not loaded — check the tools_folders path.)")

print("\nDone. The config values (incl. resolved secrets) reached init_tools_library().")
