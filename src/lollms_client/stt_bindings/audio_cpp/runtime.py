
"""Runtime glue for the audio.cpp STT binding.

Reuses the audio.cpp CLI locator/installer from the TTS binding so both
modalities share one audiocpp_cli install (``~/.lollms_client/audio_cpp``),
device probing and eSpeak provisioning.
"""

from __future__ import annotations

from lollms_client.tts_bindings.audio_cpp.runtime import (  # noqa: F401
    EXE_NAME,
    REPO,
    cli_parent_dir,
    ensure_cli,
    find_espeak,
    install_runtime,
    list_devices_json,
    probe_devices,
    probe_version,
    run_env,
)
