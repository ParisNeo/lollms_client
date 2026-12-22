
"""Example: synthesize speech locally with the audio.cpp TTS binding.

Setup (run once):

    python -m lollms_client.tts_bindings.audio_cpp setup --model kokoro_82m

Then run this script:

    python -m lollms_client.tts_bindings.audio_cpp.example_tts

It will speak a short sentence to ``example_output.wav`` in the current folder.
"""
from __future__ import annotations

from pathlib import Path

from lollms_client.tts_bindings.audio_cpp import AudioCppTTSBinding


def main() -> None:
    # 'auto' backend picks cuda/vulkan/metal/cpu for this host.
    tts = AudioCppTTSBinding(model_name="kokoro_82m", backend="auto", auto_download=True)

    print("Zoo:", [m["name"] for m in tts.get_zoo()[:5]])
    print("Devices:\n", tts.list_devices().get("message", ""))

    text = "Hello! This speech was generated locally with audio.cpp in pure C++."
    audio = tts.generate_audio(text, voice="af_heart")

    out = Path("example_output.wav")
    out.write_bytes(audio)
    print(f"Wrote {len(audio)} bytes to {out.resolve()}")


if __name__ == "__main__":
    main()
