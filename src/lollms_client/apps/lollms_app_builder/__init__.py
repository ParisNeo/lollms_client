
"""lollms_app_builder — generate lollms_client applications from a skill library.

The builder reads a natural-language request, pulls the *right* reference files
out of a `SKILL.md` skill library on demand, asks an LLM to write a runnable
`lollms_client` application, and writes the generated files to a folder.

Public surface:
    AppBuilder          — orchestrates skill selection, generation and export
    GeneratedFile       — one file produced by the builder
    AppBuildResult      — the outcome of one build
"""

from lollms_client.apps.lollms_app_builder.builder import (
    AppBuildResult,
    AppBuilder,
    GeneratedFile,
)

__all__ = ["AppBuilder", "AppBuildResult", "GeneratedFile"]
