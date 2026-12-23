
"""Voice (hands-free) mode for ``lollms-shell`` — the blind-accessible REPL.

Mirrors ``lollms-code --audio`` (see ``lollms_code/cli_voice.py``): the user
speaks instead of typing, the shell agent answers out loud while it works, and
every permission prompt (destructive command, privilege elevation) is spoken.

The heavy lifting (microphone capture, VAD speech gate, streaming TTS speaker,
wake word, hold/resume, prompt cache, barge-in polling) lives in
``lollms_code.cli_voice`` and is imported here so the two apps stay in sync.
Only the shell-specific parts live in this module:

* the chat loop calls ``personality.chat()`` with shell arguments
  (``enable_artefacts=False``, ``enable_workspace_tools=False``,
  ``shell_autonomy_level=...``),
* the persistent shell session's environment block is refreshed before every
  voice turn (a ``cd`` the agent performed is reflected in the next prompt),
* the confirmation handler speaks the shell command about to run, warns when
  it is destructive, and asks yes/no **by voice** via ``_listen_for_answer``,
* privilege elevation still asks for the password on the keyboard — a password
  must never be spoken aloud and never transits the microphone.
"""

from __future__ import annotations

import atexit
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from ascii_colors import ASCIIColors

# ── Generic voice machinery shared with lollms-code (single source of truth) ──
from lollms_client.apps.lollms_code.cli_voice import (  # noqa: F401
    _BLOCK_FRAMES,
    _LiveSpinner,
    _StreamingSpeaker,
    _VoiceSelectingTTS,
    _extract_audio,
    _extract_text,
    _get_or_synth_prompt_audio,
    _is_hold,
    _is_stop,
    _listen_for_answer,
    _make_voice_bridge_renderer,
    _mark_welcome_played,
    _matches_word_set,
    _mute_mic,
    _open_mic_queue,
    _poll_typed_line,
    _resolve_selected_voice,
    _resolve_wake_word,
    _resume_listening,
    _waiting,
    _warm_voice_processes,
    _welcome_already_played,
    _write_wav,
    make_voice_user_interaction_handler,
    play_wav_bytes,
    record_utterance,
    strip_markdown_for_speech,
    _enter_hold,
)

# ── lollms-code has internal yes/no word sets in cli_voice; mirror the shell ──
_YES_WORDS = {"yes", "yeah", "yep", "y", "allow", "ok", "okay", "sure", "confirm", "do it", "run it", "proceed", "go ahead", "affirmative"}
_NO_WORDS = {"no", "nope", "n", "reject", "deny", "cancel", "stop", "don't", "do not", "negative"}
_ALWAYS_WORDS = {"always", "always allow", "approve always", "yes always", "session"}

_WAKE_HINT_ENV = "LOLLMS_SHELL_WAKE_WORD"

_LISTENING_CUE_TEXT = "Listening."


def _welcome_message() -> str:
    """The spoken welcome shown the first time voice mode starts."""
    return (
        "Welcome to lollms-shell voice mode. "
        "I'm your shell companion, and you can talk to me instead of typing. "
        "When you hear the listening prompt, just say what you'd like to do — "
        "for example, list the files here, or why is my disk full. "
        "Then pause, and I'll take it from there: I run commands in your shell, "
        "and state like the current folder and environment variables persists "
        "between turns. "
        "I'll answer out loud as I go, and you'll see the full transcript and any "
        "command activity on screen. "
        "If I need your permission to run something, I'll ask you out loud — "
        "just say yes, no, or always. "
        "Say stop, or press Control C, whenever you want to leave voice mode."
    )


def make_shell_voice_confirm_handler(
    config: Any,
    *,
    stt: Any,
    tts: Any,
    play: bool = True,
    shared_queue: "Optional[queue.Queue[bytes]]" = None,
    out_dir: Optional[Path] = None,
    mic_gate: Optional[threading.Event] = None,
    from_cli: Any = None,
):
    """Voice confirmation handler for shell commands (mirrors ``_make_confirm_handler``).

    Contract: ``(request) -> (verdict, reason)`` with verdict in
    ``allow`` / ``reject`` / ``always``. Behaviour:

    * destructive commands ALWAYS ask (even in ``full_access``),
    * non-destructive commands are auto-approved in ``full_access`` (same
      doctrine as the text handler — see ``lollms_shell/cli.py``),
    * elevated requests speak a warning, then fall back to the textual
      elevation flow (the password must be typed, never spoken).
    """
    _out = out_dir or Path(config.workspace_path if hasattr(config, "workspace_path") else ".") / "output"
    _out.mkdir(parents=True, exist_ok=True)

    cli = from_cli
    if cli is None:  # late import to avoid a cycle (cli imports this module lazily)
        from lollms_client.apps.lollms_shell import cli as cli  # type: ignore

    _destructive = getattr(cli, "_looks_destructive", lambda _c: False)
    _authorize_elevated = getattr(cli, "_authorize_elevated", None)
    _print_panel = getattr(cli, "_print_panel", None)

    def _speak_prompt(text: str) -> None:
        if not text:
            return
        _mute_mic(mic_gate, shared_queue)
        try:
            audio = _extract_audio(tts.generate_audio(strip_markdown_for_speech(text)))
        except Exception:
            audio = b""
        if audio and play:
            play_wav_bytes(audio)

    def _handler(*args, **kwargs) -> tuple[str, str]:
        request: dict = {}
        if len(args) >= 1 and isinstance(args[0], dict):
            request = args[0]
        elif kwargs:
            request = kwargs
        command = request.get("command", "") or request.get("code", "")
        if not command and len(args) >= 1 and not isinstance(args[0], dict):
            command = str(args[0])

        # ── Elevated command: speak a warning, then require the typed flow ──
        if request.get("elevated"):
            if _authorize_elevated is None:
                return "reject", "Privilege elevation is not available in this voice session."
            _speak_prompt(
                "This command needs administrator rights. "
                "Please authorize it and type the password on the keyboard."
            )
            return _authorize_elevated(request, config)

        destructive = bool(_destructive(command))
        # In full_access, non-destructive commands flow through silently.
        if config.shell_autonomy_level == "full_access" and not destructive:
            return "allow", ""

        if _print_panel is not None:
            _print_panel(
                f"[bold cyan]Command:[/bold cyan] [yellow]{command or '(see request)'}[/yellow]\n"
                f"[dim]The agent wants to run this in your shell.[/dim]",
                title=(
                    "[bold red]⚠️ DESTRUCTIVE COMMAND — confirm[/bold red]"
                    if destructive
                    else "[bold yellow]🛡️ Execution Authorization[/bold yellow]"
                ),
                border_style="red" if destructive else "yellow",
            )

        spoken_command = command.replace("\n", " ").replace("\t", " ")
        if len(spoken_command) > 400:
            spoken_command = spoken_command[:400] + "… and more"
        prefix = (
            "Warning, this command looks destructive. " if destructive else ""
        )
        prompt = (
            f"{prefix}The agent wants to run this command in your shell: {spoken_command}. "
            "Say yes to allow, no to reject, or always to approve for the rest of the session."
        )
        _speak_prompt(prompt)

        answer = _listen_for_answer(
            stt=stt, tts=tts, play=play,
            shared_queue=shared_queue, out_dir=_out, mic_gate=mic_gate,
        )
        if _matches_word_set(answer, _ALWAYS_WORDS):
            # "always" cannot bypass the destructive doctrine — promote only
            # non-destructive commands to auto-approval for this session.
            if not destructive:
                config.auto_approve_python = True
                return "always", ""
            return "allow", ""
        if _matches_word_set(answer, _NO_WORDS):
            return "reject", "Voice: user declined execution."
        if _matches_word_set(answer, _YES_WORDS):
            return "allow", ""
        return (
            "reject",
            f"Voice: could not understand the answer {answer!r} — assuming refusal.",
        )

    return _handler


def run_voice_interactive(
    personality,
    client,
    config,
    session=None,
    *,
    audio_file: Optional[str] = None,
    play: bool = True,
) -> int:
    """Voice-mode REPL for lollms-shell: record → STT → chat → TTS."""
    from lollms_client.apps.lollms_shell.cli import (
        EventMode,
        ShellStreamRenderer,
        _refresh_environment_block,
    )

    stt = getattr(client, "stt", None)
    tts = getattr(client, "tts", None)
    if stt is None or tts is None:
        ASCIIColors.red(
            "❌ Voice mode needs BOTH an STT and a TTS binding configured.\n"
            "   Run  lollms-config  to add an STT binding and a TTS binding, then retry."
        )
        return 1

    _selected_voice = _resolve_selected_voice(config, tts)
    if _selected_voice:
        tts = _VoiceSelectingTTS(tts, _selected_voice)
        try:
            ASCIIColors.info(f"🔊 Using selected voice: {_selected_voice}")
        except Exception:
            pass

    _warm_voice_processes(client, tts, stt)
    renderer = ShellStreamRenderer(config)
    try:
        out_dir = Path(config.workspace_path if hasattr(config, "workspace_path") else ".") / "output"
    except Exception:
        out_dir = Path("output")
    out_dir.mkdir(parents=True, exist_ok=True)

    wake_word = _resolve_wake_word(config)
    ASCIIColors.panel(
        "Voice mode is active — talk to your shell companion.\n"
        "1) Wait for the 🎤 Listening prompt, then speak your request.\n"
        "2) Pause when you finish — I'll transcribe, work, and answer out loud.\n"
        "3) Say 'stop' (or press Ctrl+C) to leave voice mode.\n"
        f"4) Say 'hold' to pause (resume with '{wake_word}' or 'continue'); "
        "I answer out loud as I generate, not after the whole reply.",
        title="[bold green]🎧 lollms-shell — Voice Mode (streaming STT → chat → TTS)[/bold green]",
        border_style="green",
    )

    _voice_instruction = (
        "\n\n=== VOICE MODE OUTPUT RULES (SPOKEN AUDIO) ===\n"
        "Your reply is synthesized to SPEECH and read aloud to the user, not "
        "displayed as text. Write for the ear, not the eye:\n"
        "- Spell numbers and times out as words. Never write digits or '11:26'.\n"
        "- Spell symbols: '%' = 'percent', '$' = 'dollars', '&' = 'and', "
        "'+' = 'plus'. No digits or abbreviations.\n"
        "- Speak in complete, short sentences. No markdown, no bullet lists, "
        "no code blocks, no file paths read aloud verbatim (describe them).\n"
        "- Do NOT call any text-to-speech / speech / audio / transcribe tool. "
        "The system already speaks your written reply aloud automatically — "
        "just write the words to be spoken.\n"
        "=== END VOICE MODE OUTPUT RULES ==="
    )
    _prev_system_prompt = getattr(personality, "system_prompt", None)
    try:
        personality.system_prompt = (_prev_system_prompt or "") + _voice_instruction
    except Exception:
        _prev_system_prompt = None

    # Pre-open the microphone before any audio plays so nothing the user says
    # while the greeting is speaking is lost.
    mic_gate = threading.Event()
    _mic_stream = None
    _mic_queue = None
    if audio_file is None:
        try:
            import sounddevice as _sd  # type: ignore

            _mic_stream, _mic_queue = _open_mic_queue(_sd, block=_BLOCK_FRAMES, gate=mic_gate)
            if _mic_stream is not None:
                def _close_mic() -> None:
                    try:
                        _mic_stream.stop()
                    except Exception:
                        pass
                    try:
                        _mic_stream.close()
                    except Exception:
                        pass

                atexit.register(_close_mic)
        except Exception as exc:  # noqa: BLE001 - fall back to per-turn mic open
            ASCIIColors.warning(f"  ⚠  could not pre-open the microphone: {exc}")

    _startup_cue_played = False
    if play and audio_file is None:
        _mute_mic(mic_gate, _mic_queue)
        try:
            if not _welcome_already_played():
                with _waiting("Preparing welcome message."):
                    welcome_audio = _extract_audio(tts.generate_audio(_welcome_message()))
                if welcome_audio:
                    play_wav_bytes(welcome_audio)
                    _mark_welcome_played()
            else:
                cue = _get_or_synth_prompt_audio(tts, _LISTENING_CUE_TEXT, "listening_prompt")
                if cue:
                    play_wav_bytes(cue)
                    _startup_cue_played = True
        except Exception as exc:  # noqa: BLE001 - speech must not be fatal
            ASCIIColors.warning(f"  ⚠  could not play the voice prompt: {exc}")
        finally:
            _resume_listening(mic_gate, _mic_queue)
    else:
        _resume_listening(mic_gate, _mic_queue, settle_seconds=0.0)

    voice_confirm_handler = make_shell_voice_confirm_handler(
        config,
        stt=stt,
        tts=tts,
        play=play,
        shared_queue=_mic_queue,
        out_dir=out_dir,
        mic_gate=mic_gate,
    )
    voice_user_interaction_handler = make_voice_user_interaction_handler(
        stt=stt,
        tts=tts,
        play=play,
        shared_queue=_mic_queue,
        out_dir=out_dir,
        mic_gate=mic_gate,
    )
    tools_binding = getattr(client, "tools", None)
    if tools_binding is not None:
        if hasattr(tools_binding, "set_confirm_handler"):
            try:
                tools_binding.set_confirm_handler(voice_confirm_handler)
            except Exception:
                pass
        if hasattr(tools_binding, "set_user_interaction_handler"):
            try:
                tools_binding.set_user_interaction_handler(voice_user_interaction_handler)
            except Exception:
                pass

    def _speak_once(text: str) -> None:
        if not text:
            return
        try:
            audio = _extract_audio(tts.generate_audio(strip_markdown_for_speech(text)))
        except Exception as exc:  # noqa: BLE001
            ASCIIColors.warning(f"  ⚠  TTS failed: {exc}")
            return
        if audio and play:
            play_wav_bytes(audio)

    def _one_turn(prompt: str) -> None:
        ASCIIColors.rule("[bold green]🤖 Shell Agent[/bold green]")
        # Refresh the CWD / env awareness block so a kick-off in the worker
        # (e.g. `cd` from a previous turn) is in the model's view.
        try:
            _refresh_environment_block(personality, session)
        except Exception:
            pass
        renderer._first_token_printed = False
        try:
            from lollms_client.lollms_types import MSG_TYPE as _MSG_TYPE

            renderer(prompt, _MSG_TYPE.MSG_TYPE_INFO, {"voice_user_transcript": True})
        except Exception:
            ASCIIColors.info(f"🎤  You: {prompt}")
        _mute_mic(mic_gate, _mic_queue)

        stop_event = threading.Event()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        speaker = _StreamingSpeaker(
            tts,
            play=play,
            out_dir=out_dir,
            stamp=stamp,
            stop_event=stop_event,
        )
        render_gate = threading.Event()
        first_token_ready = threading.Event()
        bridge_renderer = _make_voice_bridge_renderer(
            renderer,
            speaker,
            render_gate=render_gate,
            first_token_ready=first_token_ready,
        )

        outcome: dict[str, Any] = {}
        first_token = threading.Event()

        def _run_chat() -> None:
            try:
                outcome["result"] = personality.chat(
                    prompt=prompt,
                    lollms_client=client,
                    streaming_callback=bridge_renderer,
                    max_reasoning_steps=config.max_reasoning_steps,
                    temperature=config.temperature,
                    n_predict=config.max_tokens_per_turn,
                    enable_artefacts=False,
                    use_internal_history=True,
                    enable_shell=config.enable_shell_execution,
                    enable_python_exec=False,
                    enable_workspace_tools=False,
                    allow_computer_use=False,
                    event_mode=EventMode.FULL_CALLBACK_MODE,
                    enforce_end_tag=True,
                    shell_autonomy_level=config.shell_autonomy_level,
                    confirm_handler=voice_confirm_handler,
                    debug=config.debug,
                    debug_export=False,
                    reasoning_effort=config.reasoning_effort,
                    dynamic_effort=config.dynamic_effort,
                )
            except KeyboardInterrupt:
                outcome["cancelled"] = True
            except Exception as exc:  # noqa: BLE001 - never kill the voice loop
                outcome["error"] = exc
            finally:
                first_token.set()

        worker = threading.Thread(target=_run_chat, name="voice-shell-chat", daemon=True)
        worker.start()

        with _waiting("🤔 Thinking…"):
            while worker.is_alive() and not first_token_ready.is_set():
                time.sleep(0.05)
        render_gate.set()

        barge_in = False

        def _poll_barge_in() -> bool:
            try:
                typed_line = _poll_typed_line()
            except KeyboardInterrupt:
                try:
                    from lollms_client.apps.lollms_code import cli_voice as _lcv

                    _lcv._typed_line_buffer.clear()
                except Exception:
                    pass
                return True
            except Exception:
                return False
            return typed_line == ""

        while worker.is_alive():
            if _poll_barge_in():
                barge_in = True
                break
            time.sleep(0.05)
        worker.join()
        _flush = getattr(renderer, "flush", None)
        if callable(_flush):
            _flush()

        if not barge_in:
            finisher = threading.Thread(
                target=speaker.finish, name="voice-shell-tts-finish", daemon=True
            )
            finisher.start()
            while finisher.is_alive():
                if _poll_barge_in():
                    barge_in = True
                    speaker.abort()
                    break
                time.sleep(0.05)
        speaker.finish()
        if barge_in:
            ASCIIColors.info("  ⚡ Interrupted — listening.")
            _resume_listening(mic_gate, _mic_queue)
            return

        if outcome.get("cancelled"):
            ASCIIColors.yellow("\n⚠️  Cancelled.")
            _resume_listening(mic_gate, _mic_queue)
            return
        if outcome.get("error") is not None:
            ASCIIColors.red(f"\n💥 Error: {outcome['error']}")
            _resume_listening(mic_gate, _mic_queue)
            return

        if hasattr(personality, "_project_history_file"):
            try:
                personality.save_history_to_disk(personality._project_history_file)
            except Exception:
                pass

        if not speaker._chunk_counter:
            reply = _extract_text(outcome.get("result"))
            if reply:
                _speak_once(reply)

        _resume_listening(mic_gate, _mic_queue)

    # ── File mode: transcribe one clip, answer it, then done.
    if audio_file:
        src = Path(audio_file).expanduser()
        if not src.is_file():
            ASCIIColors.red(f"❌ Audio file not found: {src}")
            return 1
        try:
            with _waiting("✍️ Transcribing…"):
                transcript = _extract_text(stt.transcribe_audio(str(src)))
        except KeyboardInterrupt:
            ASCIIColors.cyan("\n👋 Goodbye!")
            return 0
        except Exception as exc:  # noqa: BLE001
            ASCIIColors.red(f"❌ Transcription failed: {exc}")
            return 1
        ASCIIColors.info(f"🗣  You (from file): {transcript}")
        if transcript and not _is_stop(transcript):
            try:
                _one_turn(transcript)
            except KeyboardInterrupt:
                ASCIIColors.cyan("\n👋 Goodbye!")
                return 0
        return 0

    # ── Mic mode: the conversational loop.
    _listening_cue_audio: Optional[bytes] = None
    if play:
        try:
            _listening_cue_audio = _get_or_synth_prompt_audio(
                tts, _LISTENING_CUE_TEXT, "listening_prompt"
            )
        except Exception:
            _listening_cue_audio = None

    try:
        while True:
            if play and _listening_cue_audio and not _startup_cue_played:
                _mute_mic(mic_gate, _mic_queue)
                try:
                    play_wav_bytes(_listening_cue_audio)
                except Exception:
                    pass
                _resume_listening(mic_gate, _mic_queue)
            _startup_cue_played = False
            try:
                while _poll_typed_line() is not None:
                    pass
            except KeyboardInterrupt:
                try:
                    from lollms_client.apps.lollms_code import cli_voice as _lcv

                    _lcv._typed_line_buffer.clear()
                except Exception:
                    pass
            except Exception:
                pass
            spinner = _LiveSpinner("🎤 Listening… (speak now; pause to finish)")
            try:
                with spinner:
                    pcm = record_utterance(
                        shared_queue=_mic_queue,
                        status_writer=spinner.update,
                    )
            except KeyboardInterrupt:
                ASCIIColors.cyan("\n👋 Goodbye!")
                return 0
            except Exception as exc:  # noqa: BLE001
                ASCIIColors.red(f"❌ Microphone capture failed: {exc}")
                return 1

            if not pcm:
                ASCIIColors.warning("  (no speech detected — listening again)")
                continue

            tmp_wav = out_dir / "_voice_turn.wav"
            _write_wav(tmp_wav, pcm)
            try:
                with _waiting("✍️ Transcribing…"):
                    transcript = _extract_text(stt.transcribe_audio(str(tmp_wav)))
            except KeyboardInterrupt:
                ASCIIColors.cyan("\n👋 Goodbye!")
                return 0
            except Exception as exc:  # noqa: BLE001
                ASCIIColors.warning(f"  ⚠  Transcription failed: {exc}")
                continue
            finally:
                try:
                    tmp_wav.unlink(missing_ok=True)
                except OSError:
                    pass

            if not transcript:
                ASCIIColors.info("  (nothing transcribed — try again)")
                continue
            if _is_stop(transcript):
                ASCIIColors.cyan("\n👋 Goodbye!")
                return 0
            if _is_hold(transcript):
                _enter_hold(
                    config=config,
                    tts=tts,
                    stt=stt,
                    play=play,
                    mic_queue=_mic_queue,
                    mic_gate=mic_gate,
                    out_dir=out_dir,
                    wake_word=_resolve_wake_word(config),
                )
                continue

            _one_turn(transcript)
    except KeyboardInterrupt:
        ASCIIColors.cyan("\n👋 Goodbye!")
        return 0
