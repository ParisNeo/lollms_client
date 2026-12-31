
"""A custom LCP tool that requires configuration + a secret API key.

Demonstrates the declarative-config contract:

* ``CONFIG_SCHEMA`` (a pydantic model) declares the parameters the toolset
  accepts at ``init_tools_library(config)`` time.
* ``api_key`` is marked ``secret=True`` (a credential, supplied via the secrets
  subsystem, never written into the handbag/config files).
* The tool reads the module-level ``CONFIG`` populated by ``init_tools_library``.
"""

from typing import Any, Dict

from pydantic import BaseModel, Field

__lcp_tool_binding__ = True

#: Declarative configuration for this toolset (discovered by LCP).
class WeatherConfig(BaseModel):
    provider_base_url: str = Field(
        default="https://api.example-weather.test/v1",
        description="Base URL of the weather provider.",
    )
    units: str = Field(default="metric", description="'metric' or 'imperial'.")
    api_key: str = Field(
        default="",
        json_schema_extra={"secret": True},
        description="Provider API key (resolved from the secrets subsystem).",
    )


CONFIG_SCHEMA = WeatherConfig

#: Populated by init_tools_library(); empty defaults until then.
CONFIG: Dict[str, Any] = {
    "provider_base_url": "https://api.example-weather.test/v1",
    "units": "metric",
    "api_key": "",
}


def init_tools_library(config: Dict[str, Any] = None) -> None:
    """Apply the validated host config (never raises)."""
    global CONFIG
    if isinstance(config, dict):
        CONFIG.update(config)


def tool_weather_now(city: str) -> Dict[str, Any]:
    """Return the current weather for *city* (configured provider + API key)."""
    if not CONFIG.get("api_key"):
        return {
            "success": False,
            "error": "Weather tool not configured: missing api_key secret.",
        }
    # A real implementation would call CONFIG['provider_base_url'] with the
    # api_key; here we echo the resolved configuration to prove it flowed in.
    return {
        "success": True,
        "city": city,
        "units": CONFIG.get("units"),
        "provider": CONFIG.get("provider_base_url"),
        "authenticated": bool(CONFIG.get("api_key")),
        "temp": 21 if CONFIG.get("units") == "metric" else 70,
    }
