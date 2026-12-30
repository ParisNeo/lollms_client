
"""lollms_forge — build LoLLMs connectors for any app (the LoLLMs-native CLI-Anything).

A drone app that analyses a local application or API, generates a portable LCP
toolset from it, keeps secrets referenced (never embedded), and self-tests the
result — so any software can be driven by an agent without shipping a whole MCP
server.
"""

APP_NAME = "lollms_forge"
APP_VERSION = "1.0.0"
__all__ = ["APP_NAME", "APP_VERSION"]
