# lollms_discussion/_mixin_chat.py
# ─────────────────────────────────────────────────────────────────────────────
# ChatMixin — High-performance single-agent conversational turn loop with 
#             dynamic in-process Spinoff Sub-Agent Tools.
#
# Resolves RAG pre-hydration, tiered memory, and direct inline tool calls,
# exposing specialized sub-agents as executable tools to preserve KV-cache.
from __future__ import annotations
import re
import json
import html
import uuid
import random
import base64
import sqlite3
import hashlib
import inspect
import os
import time
import traceback
import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Callable, TYPE_CHECKING
from types import SimpleNamespace

if TYPE_CHECKING:
    from .lollms_discussion import LollmsDiscussion
from datetime import datetime
from ascii_colors import ASCIIColors, trace_exception
from lollms_client.lollms_types import (
    MSG_TYPE,
    EventMode,
    ToolContext,
    WARMUP_STAGES,
    normalize_event_mode,
)
from ._message import LollmsMessage
from lollms_client.lollms_artefact import ArtefactType, make_image_id, ArtefactVisibility
from lollms_client.lollms_memory import FailureMemory
from lollms_client.lollms_chat_core import _is_tool_binding
from lollms_client.llm_bindings._tool_loop import _MAX_TOOL_ROUNDS_CEILING
from lollms_client.lollms_tool_call_format import (
    build_param_types_map,
    build_tool_call_xml,
    parse_tool_call,
    parse_tool_call_text,
    split_tool_tag,
)
from ._context_sanitizer import scrub_processing_and_status_blocks

_MAX_BRACKET_BUF = 256

# ── Data-scout admission set ──
# Names admitted through the auto-SQLite path (and legacy enable_data_tools
# workflow). Module-level so it is always bound regardless of which turn-time
# branches execute — previously a conditional local caused a NameError on the
# post-loop "if has_sqlite_files:" logger.
_DATA_SCOUT_TOOL_NAMES = frozenset({
    "tool_execute_sql_query",
    "tool_execute_python_data_query",
    "tool_get_table_schema",
    "tool_query_database_sql",
})


# ── Per-software office toolset admission sets ──
# Exact-name admission for the three split toolsets. NOTE: the
# tool_build/edit/read_powerpoint|word|excel 
# the winner (the later mount wins when both flags are on, and the LCP
# registry deduplicates identical tool names).
_OFFICE_PPTX_TOOL_NAMES = {
    "tool_build_powerpoint",
    "tool_edit_powerpoint",
    "tool_read_powerpoint",
    "tool_pptx_info",
    "tool_view_slides",
}
_OFFICE_WORD_TOOL_NAMES = {
    "tool_build_word",
    "tool_edit_word",
    "tool_read_word",
}
_OFFICE_XLSX_TOOL_NAMES = {
    "tool_build_excel",
    "tool_edit_excel",
    "tool_read_excel",
    "tool_excel_from_markdown",
}
# Power BI semantic models (.bim / .tmdl / .pbip) — exact-name admission.
_OFFICE_POWERBI_TOOL_NAMES = {
    "tool_powerbi_build_model",
    "tool_powerbi_edit_model",
    "tool_powerbi_read_model",
}
# Outlook items (.eml / .ics / .vcf) — exact-name admission.
_OFFICE_OUTLOOK_TOOL_NAMES = {
    "tool_outlook_compose_email",
    "tool_outlook_create_meeting",
    "tool_outlook_create_contact",
    "tool_outlook_read_email",
}
# ?? Image-editing (image_editing_tools) admission ??
# Exact-name set for the `image_editing_tools` library (auto-mounted when the
# chat-level enable_image_editing / enable_image_generation flags are on). A
# tool is admitted into the chat registry only if its name is in this set.
_IMAGE_EDITING_TOOL_NAMES = {
    "tool_edit_image",
    "tool_inspect_image",
}

# ── Binding-modality LCP toolset admission (per modality) ──
# Exact-name sets for the LCP libraries backing each multimodal binding type.
# A modality tool is admitted into the chat registry only if its binding is
# configured, a default model profile exists, its toggle is on, AND its name
# appears in the matching set (per-family isolation, like the office mounts).
_MEDIA_TTS_TOOL_NAMES = {"tool_text_to_speech"}
_MEDIA_STT_TOOL_NAMES = {"tool_speech_to_text"}
_MEDIA_TTM_TOOL_NAMES = {"tool_generate_music"}
_MEDIA_SONG_TOOL_NAMES = {"tool_generate_song"}
_MEDIA_TTV_TOOL_NAMES = {"tool_generate_video"}
_MEDIA_CONNECTION_TOOL_NAMES = {"tool_send_connection"}

# ── Skill-editing (skill_editor) admission ──
# Exact-name set for the `skill_editor` library. A tool is admitted into
# this turn ONLY when its name is in this set — matching the per-family
# isolation the office and staging mounts already enforce.
_SKILL_EDITOR_TOOL_NAMES = {
    "tool_edit_skill_list",
    "tool_edit_skill_activate",
    "tool_edit_skill_read",
    "tool_edit_skill_load_status",
    "tool_edit_skill_patch",
    "tool_edit_skill_rewrite",
    "tool_edit_skill_reload",
    "tool_edit_skill_test",
    "tool_edit_skill_status",
    "tool_edit_skill_close",
}

# ── Toolset-editing (staging) admission ──
# Exact-name set for the `toolset_staging` library. A tool is admitted into
# this turn ONLY when its name is in this set — anything else the staging
# library might later add stays invisible to the LLM unless we say so here.
_TOOLSET_STAGING_TOOL_NAMES = {
    "tool_stage_list_stageable",
    "tool_stage",
    "tool_stage_unstage",
    "tool_stage_patch",
    "tool_stage_rewrite",
    "tool_stage_test",
    "tool_stage_status",
}

# ── 🤫 VERBOSE TELEMETRY GATE ──
# Per-turn verbose logging flag. chat() sets this from its `debug` parameter;
# telemetry helpers below log ONLY when it is True. Actionable warnings
# (failures, loop breaks, cancellations) remain unconditional.
_DEBUG_VERBOSE = False


def _dbg(msg: str):
    """Gated diagnostic logger. Emits only when LOLLMS_DEBUG_LOGS is truthy."""
    if os.environ.get("LOLLMS_DEBUG_LOGS", "").strip().lower() not in ("1", "true", "yes", "on"):
        return
    try:
        logger.debug(f"[LOLLMS_DEBUG] {msg}")
    except Exception:
        pass
from lollms_client.lollms_chat_core import (
    sanitize_host_paths as _sanitize_host_paths,
    is_large_base64 as _is_large_base64,
    repair_llm_json as _repair_llm_json,
    calculate_dynamic_tool_char_limit as _calculate_dynamic_tool_char_limit,
    sanitize_tool_result as _sanitize_tool_result,
    build_windowed_output_preview as _build_windowed_output_preview,
    detect_structural_symbols as _detect_structural_symbols,
    extract_artefact_meta as _extract_artefact_meta,
    dump_error as _core_dump_error,
    is_connection_or_server_error as _core_is_connection_or_server_error,
    run_fast_context_compaction as _core_run_fast_context_compaction,
    inject_tool_images_for_vlm as _inject_tool_images_for_vlm,
)

_HEARTBEAT_MESSAGES = [
    "✍️ Writing content...",
    "🧠 Structuring code...",
    "⏳ Building components...",
    "🏗️ Assembling sections...",
    "✨ Crafting artifact...",
    "🔧 Refining logic...",
]

# Type-specific initial messages for artifact processing blocks
_ARTEFACT_TYPE_MESSAGES = {
    "code": "💻 Writing code...",
    "python": "🐍 Writing Python script...",
    "javascript": "🟨 Writing JavaScript...",
    "html": "🌐 Building HTML structure...",
    "css": "🎨 Styling with CSS...",
    "data": "📊 Analyzing data structure...",
    "document": "📄 Drafting document...",
    "markdown": "📝 Writing Markdown...",
    "image": "🖼️ Preparing image generation...",
    "presentation": "📽️ Building presentation slide...",
    "note": "🗒️ Saving note...",
    "skill": "🧠 Compiling skill...",
    "tool": "🛠️ Forging tool...",
    "generate_image": "🖼️ Generating image...",
    "edit_image": "🖼️ Editing image...",
    "generate_video": "🎬 Generating video...",
    "edit_video": "🎬 Editing video...",
    "generate_music": "🎵 Generating music...",
    "edit_music": "🎵 Editing music...",
    "synthesize_speech": "🗣️ Synthesizing speech...",
}


#: A malformed artefact close (`</artifact` with a missing `>`, or `</artefact`)
#: left dangling by the model — often followed by whitespace or an appended
#: `</processing>`. Used to sanitise the persisted assistant message so history
#: never carries the broken fragment.
_DANGLING_ARTEFACT_CLOSE = re.compile(
    r"</\s*art(?:i|e)fact\b[^>]*>?",
    re.IGNORECASE,
)

#: Transient status line the streamer inserts at the top of an artefact body.
_TRANSIENT_ARTEFACT_STATUS = re.compile(
    r"^\s*✨\s*Starting artifact\.\.\..*?$",
    re.IGNORECASE | re.MULTILINE,
)


def _strip_dangling_artefact_close(content: str) -> str:
    """Removes a leaked artefact envelope from ``content``.

    The model frequently writes ``</artifact`` (missing ``>``) or ``</artefact``
    where the ``</processing>`` close belongs, and may leave an orphan
    ``<processing type="artefact" ...>`` opener plus the transient
    "✨ Starting artifact..." status line in the streamed body. If persisted
    verbatim, history shows the malformed fragment and the well-formed processing
    close is appended right after it. This helper strips:

    * any malformed artefact-close fragment (``</artifact`` / ``</artefact``),
      wherever it lands (not only at the very end);
    * a dangling ``<processing ...>`` opener that has no matching close, together
      with the transient status line;

    It leaves well-formed tags and any real prose intact. A trailing real
    ``</processing>`` (if already present) is preserved.
    """
    if not content:
        return content
    cleaned = _DANGLING_ARTEFACT_CLOSE.sub("", content)
    cleaned = _TRANSIENT_ARTEFACT_STATUS.sub("", cleaned)
    return cleaned.rstrip()

# ── Fast Artefact Replicas (Defaults) ────────────────────────────────────────
_DEFAULT_FAST_REPLICAS = [
    "* Artifact created instantly (empty body intercepted).\n",
    "* That was fast! Artifact created with an empty body.\n",
    "* Instant artifact creation detected. No content was intercepted.\n",
    "* Done in a flash! The artifact was created too quickly to capture content.\n",
]

_SHAKE_MESSAGES = [
    "🎲 Let's break the loop: take a completely different path than your last two attempts.",
    "🧭 Detour time: the road you keep choosing is closed. Pick another action entirely.",
    "🔧 New tactic required: if a patch or call keeps failing, try a different tool, a different file section, or a different decomposition of the task.",
    "🌀 Pattern interrupt: pause, re-read the user's original request, and respond to what they actually asked for.",
    "🎨 Creative pivot: your previous approach is exhausted. Improvise a fresh solution.",
    "🧩 Puzzle shuffle: swap the order of your steps or split the task into smaller pieces you can verify one by one.",
    "⚖️ Reality check: maybe the task is already done, or genuinely impossible as stated — verify, then either finish with `<done/>` or ask the user one precise clarifying question.",
    "🚦 Route change: the system has flagged your repetition. Demonstrate a NEW plan in this very response, not the old one reworded.",
]

# ── MEDIA TAG NAME ALIASES ──
# The speech doctrine teaches `<generate_speech>` / `<edit_speech>` while the
# streaming dispatcher's canonical names are `synthesize_speech`. Without this
# normalization the tag is streamed VERBATIM as prose (no dispatch, no audio
# file) — the model then hallucinates that the file exists. `_canonical_media_tag`
# maps every alias to the single canonical name so there is one handler.
_MEDIA_TAG_ALIASES = {
    # The doctrine teaches `<generate_speech>`; the dispatcher's canonical name
    # is `synthesize_speech`. (No TTS binding exposes an edit callable, so
    # `<edit_speech>` is deliberately NOT aliased — it must not silently
    # synthesize a fresh clip when the model asked to EDIT one.)
    "generate_speech": "synthesize_speech",
}


def _canonical_media_tag(tag_name: str) -> str:
    """Map a media tag alias to its canonical dispatcher name (identity otherwise)."""
    key = (tag_name or "").lower()
    return _MEDIA_TAG_ALIASES.get(key, key)


def _ensure_media_binding(client: Any, modality: str) -> Any:
    """Return the live binding for `modality`, lazy-mounting it if needed.

    An ACTIVE binding whose profile has no `is_default` flag leaves
    ``client.<modality>`` at ``None`` until something asks for it — reading the
    attribute directly therefore reports "no engine available" even though the
    user configured one. ``LollmsClient.ensure_<modality>()`` exists exactly for
    this (it lazily mounts the default profile, or the first one when no default
    is flagged), so we funnel every media handler through this helper.
    """
    if client is None:
        return None
    ensure = getattr(client, f"ensure_{modality}", None)
    if callable(ensure):
        try:
            ensure()
        except Exception as ensure_ex:  # a broken binding must not kill the stream
            trace_exception(ensure_ex)
    return getattr(client, modality, None)


_TAG_STARTS = [
    "<tool>",
    "</arg_key>", "<think ",
    "<artifact", "<artefact",
    "<generate_image", "<edit_image", "<generate_video", "<edit_video",
    "<generate_music", "<edit_music", "<synthesize_speech",
    "<generate_speech",
    "<note", "<skill", "<toolset", "<scratchpad",
    "<lollms_inline",
    "&lt;lollms_form",
    "<effort",
    "<mem_new", "<mem_update", "<mem_tag", "<mem_load", "<mem_delete", "<mem_search", "<mem_rel",
]

# CRITICAL: Memory tags that should NEVER be treated as tool calls
# These are infrastructure tags processed silently by the memory system.
# The LLM must NEVER wrap them in <tool>...</tool> blocks.
_MEMORY_TAGS = {
    "<mem_new", "<mem_update", "<mem_tag", "<mem_load", "<mem_delete", "<mem_search", "<mem_rel"
}

# Tool names that should NEVER be called (they're memory tags, not tools)
_FORBIDDEN_TOOL_NAMES = {
    "memory_search", "mem_search", "mem_new", "mem_update", "mem_tag", 
    "mem_load", "mem_delete", "mem_rel", "memory_new", "memory_update",
    "memory_tag", "memory_load", "memory_delete", "memory_rel"
}

# Artefact-form tool-call detection.
#
# Artefacts are XML TAGS, not tools: the model must emit
#   <artifact name="x" type="code" language="py">BODY</artifact>
# Yet many models instead route them through their native tool-calling channel,
# yielding a `<tool>{"name": "artifact", "parameters": {...}}</tool>` payload —
# or even a malformed name that swallows the whole opening tag head
# (`artifact name="x" type="code" visibility="full`). With no `artifact` tool
# registered, that call hit the phantom-tool guard and surfaced as
# "Tool call blocked: 'artifact name=...' is not registered in this session.",
# wasting a full round instead of persisting the artefact.
#
# `_coerce_artifact_tool_call` recognizes both shapes and rebuilds a canonical
# `<artifact ...>...</artifact>` so the normal StreamState dispatch (which owns
# disk materialization, versioning, and the artifact UI card) can handle it.
_ARTIFACT_TOOL_ALIASES = frozenset({"artifact", "artefact"})
_ARTIFACT_BODY_KEYS = ("content", "code", "body", "text", "markdown", "data")


def _coerce_artifact_tool_call(
    tool_name: str,
    tool_params: Optional[Dict[str, Any]],
) -> Optional[Dict[str, str]]:
    """Rebuild a canonical artifact tag from an artifact-form tool call.

    Returns a dict ``{"opening_tag", "body", "full_text"}`` when ``tool_name``
    denotes an artifact (either the bare alias ``artifact``/``artefact`` or a
    malformed whole-tag head), else ``None``. Pure function — no side effects.
    """
    raw_name = str(tool_name or "").strip()
    if not raw_name:
        return None
    lowered = raw_name.lower()
    head = lowered.split()[0] if lowered.split() else ""
    head = head.rstrip("=>/")
    is_artifact_form = head in _ARTIFACT_TOOL_ALIASES or lowered.startswith(("artifact", "artefact"))
    if not is_artifact_form:
        return None

    params = tool_params if isinstance(tool_params, dict) else {}
    # Some bindings nest the body/attributes under a `parameters` sub-dict when
    # the artifact call is itself wrapped; flatten it for a single lookup pass.
    nested = params.get("parameters")
    if isinstance(nested, dict):
        params = {**nested, **{k: v for k, v in params.items() if k != "parameters"}}

    # Attributes may be embedded DIRECTLY in the malformed tool_name
    # (e.g. the whole tag head `artifact name="x" type="code" visibility="full`).
    attrs: Dict[str, str] = {}
    for m in re.finditer(r'(\w+)\s*=\s*["\']([^"\']*)["\']', raw_name):
        attrs.setdefault(m.group(1).lower(), m.group(2))

    # Structured params win over values embedded in the raw name.
    for key in ("name", "title", "type", "language", "visibility", "ephemeral"):
        if key in params and params[key] not in (None, ""):
            attrs[key] = str(params[key])

    title = attrs.get("name") or attrs.get("title") or f"artifact_{uuid.uuid4().hex[:8]}"
    atype = attrs.get("type") or "code"
    language = attrs.get("language") or ""
    visibility = attrs.get("visibility")
    ephemeral = attrs.get("ephemeral")

    body = ""
    for key in _ARTIFACT_BODY_KEYS:
        value = params.get(key)
        if isinstance(value, str) and value.strip():
            body = value
            break

    open_attrs = [f'name="{title}"', f'type="{atype}"']
    if language:
        open_attrs.append(f'language="{language}"')
    if visibility:
        open_attrs.append(f'visibility="{visibility}"')
    if ephemeral is not None:
        open_attrs.append(f'ephemeral="{ephemeral}"')
    opening_tag = f"<artifact {' '.join(open_attrs)}>"
    full_text = f"{opening_tag}{body}</artifact>"
    return {"opening_tag": opening_tag, "body": body, "full_text": full_text}

_SECONDARY_TAG_MAP = {
    "<delegate":      ("delegation_start",    MSG_TYPE.MSG_TYPE_INFO,           MSG_TYPE.MSG_TYPE_INFO,              "</delegate>"),
    "<agent":         ("agent_spawn",         MSG_TYPE.MSG_TYPE_INFO,           MSG_TYPE.MSG_TYPE_INFO,              "</agent>"),
    "<artifact":      ("artifact_update",     MSG_TYPE.MSG_TYPE_ARTEFACT_CHUNK, MSG_TYPE.MSG_TYPE_ARTEFACT_DONE,    "</artifact>"),
    "<artefact":      ("artifact_update",     MSG_TYPE.MSG_TYPE_ARTEFACT_CHUNK, MSG_TYPE.MSG_TYPE_ARTEFACT_DONE,    "</artefact>"),
    "<note":          ("note_start",          MSG_TYPE.MSG_TYPE_NOTE_CHUNK,     MSG_TYPE.MSG_TYPE_NOTE_DONE,         "</note>"),
    "<skill":         ("skill_start",         MSG_TYPE.MSG_TYPE_SKILL_CHUNK,    MSG_TYPE.MSG_TYPE_SKILL_DONE,        "</skill>"),
    "<toolset":       ("toolset_start",       MSG_TYPE.MSG_TYPE_INFO,           MSG_TYPE.MSG_TYPE_INFO,              "</toolset>"),
    "<lollms_inline": ("inline_widget_start", MSG_TYPE.MSG_TYPE_WIDGET_CHUNK,   MSG_TYPE.MSG_TYPE_WIDGET_DONE,       "</lollms_inline>"),
    "<lollms_form":   ("form_start",          MSG_TYPE.MSG_TYPE_FORM_READY,     MSG_TYPE.MSG_TYPE_FORM_READY,        "</lollms_form>"),
    "<mem_new":       ("memory_new",          MSG_TYPE.MSG_TYPE_INFO,           MSG_TYPE.MSG_TYPE_INFO,              "</mem_new>"),
    "<mem_update":    ("memory_update",       MSG_TYPE.MSG_TYPE_INFO,           MSG_TYPE.MSG_TYPE_INFO,              "</mem_update>"),
    "<think>":        ("thought_start",       MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK,  MSG_TYPE.MSG_TYPE_INFO,              "</think>"),
    "<think":         ("thought_start",       MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK,  MSG_TYPE.MSG_TYPE_INFO,              "</think>"),
    "<unlock_file":   ("context_unlock",      MSG_TYPE.MSG_TYPE_INFO,           MSG_TYPE.MSG_TYPE_INFO,              "</unlock_file>"),
    "<lock_file":     ("context_lock",        MSG_TYPE.MSG_TYPE_INFO,           MSG_TYPE.MSG_TYPE_INFO,              "</lock_file>"),
    "<hide_file":     ("context_hide",        MSG_TYPE.MSG_TYPE_INFO,           MSG_TYPE.MSG_TYPE_INFO,              "</hide_file>"),
}

#: Tags that must NOT open a `<processing>` block. Structural / visibility
#: directives only — media generation tags (image/video/music/speech) are work
#: cards and MUST open the block, exactly like `<generate_image>` does.
#: (Speech/video/music used to be listed here, which is why they rendered as
#: bare bullet prose while image generation rendered as a RUNNING card.)
_NO_PROCESSING_BLOCK_TAGS = {
    "unlock_file",
    "lock_file",
    "hide_file",
    "agent",
    "lollms_form",
    "lollms_inline",
}


def _cb(callback: Optional[Callable], text: str, msg_type: MSG_TYPE, meta: Optional[dict] = None) -> bool:
    if callback is None:
        return True
    try:
        result = callback(text, msg_type, meta or {})
        return result is not False
    except Exception as e:
        trace_exception(e)
    return True


def _format_warmup_tag(message: str, meta: Dict[str, Any]) -> str:
    """Renders a WARM-UP narration line as a standalone ``<warmup>`` tag.

    Tag-mode renderers receive the whole text stream as a string, so the warm-up
    narration must be *machine-identifiable* without out-of-band metadata. The
    line is emitted as a self-contained tag on its own line:

        <warmup stage="rag" status="done" round_id="1" elapsed_s="1.204"
                progress="0.25" detail="(3 source(s))">Searching your documents…</warmup>

    Attributes carry the structured fields (so a tag parser does not need to
    parse the label), the body carries the human-readable label. Both are
    attribute/text escaped; ``detail`` is already appended to the label by the
    caller and is mirrored as an attribute only when non-empty.
    """
    attrs = [f'stage="{html.escape(str(meta.get("stage", "")), quote=True)}"']
    for key in ("status", "round_id", "progress", "elapsed_s", "detail"):
        value = meta.get(key)
        if value is None or value == "":
            continue
        attrs.append(f'{key}="{html.escape(str(value), quote=True)}"')
    return f"<warmup {' '.join(attrs)}>{html.escape(message)}</warmup>\n"


def _emit_warmup(
    callback: Optional[Callable],
    event_mode: Any,
    stage: str,
    status: str = "start",
    detail: str = "",
    round_id: Optional[int] = None,
    progress: Optional[float] = None,
    elapsed_s: float = 0.0,
    default_message: Optional[str] = None,
) -> bool:
    """Narrates a pre-first-token preparation stage through the active event mode.

    This is the single gateway for the WARM-UP channel so every stage honours the
    same renderer contract (see ``MSG_TYPE.MSG_TYPE_WARMUP`` in
    ``lollms_types.py`` and ``docs/STREAMING_MODES.md``):

    - CALLBACK MODES (FULL_CALLBACK_MODE / MIXED_MODE): a structured
      ``MSG_TYPE_WARMUP`` event with the full stage meta.
    - TAG MODES (PROCESSING_TAG_MODE / MIXED_MODE): the narration wrapped in a
      dedicated ``<warmup …>label</warmup>`` tag, streamed as a processed
      ``MSG_TYPE_CHUNK`` (``was_processed=True``, ``event_type="warmup"``).
      The tag makes the line identifiable inside the plain text stream so a
      tag-mode renderer can style/preview it without parsing the label.
    - SILENT_MODE: nothing at all.

    Returns the callback's keep-going decision (``False`` requests cancellation).
    Never raises.
    """
    try:
        mode = normalize_event_mode(event_mode)
    except Exception:
        mode = event_mode
    if getattr(mode, "is_silent", False):
        return True

    message = default_message or WARMUP_STAGES.get(stage) or f"Preparing: {stage}…"
    if detail:
        message = f"{message} {detail}"

    meta: Dict[str, Any] = {
        "stage": stage,
        "status": status,
        "was_processed": True,
    }
    if detail:
        meta["detail"] = detail
    if round_id is not None:
        meta["round_id"] = round_id
    if progress is not None:
        meta["progress"] = progress
    if elapsed_s:
        meta["elapsed_s"] = round(float(elapsed_s), 3)

    keep_going = True
    if getattr(mode, "has_callbacks", False):
        keep_going = _cb(callback, message, MSG_TYPE.MSG_TYPE_WARMUP, dict(meta))
    if keep_going and getattr(mode, "has_tags", False):
        chunk_meta = dict(meta)
        chunk_meta["event_type"] = "warmup"
        chunk_meta["warmup"] = True
        keep_going = _cb(
            callback,
            _format_warmup_tag(message, meta),
            MSG_TYPE.MSG_TYPE_CHUNK,
            chunk_meta,
        )
    return keep_going


_BASE64_RE = re.compile(r'^[A-Za-z0-9+/=\s]{500,}$')


def _resolve_artefact_for_visibility(discussion, target: str) -> Optional[Dict[str, Any]]:
    """Resolves a context-visibility tag target to a registered artefact.

    ``artefacts.get()`` is an EXACT title match, so a model that writes
    ``<unlock_file>./image.png</unlock_file>`` (or omits/adds the extension, or
    uses different casing) against a record titled ``image.png`` used to fail
    with "Not found". This resolver walks a tolerant chain:

    1. exact title            → ``artefacts.get(target)``
    2. normalized title       → same, slash-normalized + case-insensitive scan
    3. physical_path match    → ``artefacts.get(physical_path=...)`` variants
    4. extension variant      → add / strip an allowed image extension
    5. workspace disk twin    → import the file on demand
    """
    if not target:
        return None
    artefacts = getattr(discussion, "artefacts", None)
    if artefacts is None:
        return None

    clean = target.replace("\\", "/").strip()
    # Only strip a LEADING "./" — ``lstrip("./")`` would also eat the dot of a
    # hidden file (".env" → "env") and break legitimate lookups.
    while clean.startswith("./"):
        clean = clean[2:]
    if clean.lower() == ".":
        clean = ""
    for prefix in ("workspace/", "data_workspace/"):
        if clean.lower().startswith(prefix):
            clean = clean[len(prefix):]

    def _key(value: Any) -> str:
        normalized = str(value or "").replace("\\", "/").strip()
        while normalized.startswith("./"):
            normalized = normalized[2:]
        return normalized.lower()

    if not clean:
        return None

    try:
        art = artefacts.get(clean)
        if art:
            return art
    except Exception:
        pass

    raw: List[Dict[str, Any]] = []
    try:
        raw = list(artefacts._get_all_raw())
    except Exception:
        # Minimal artefact managers / test stubs may expose only ``get``.
        records = getattr(artefacts, "records", None)
        if isinstance(records, list):
            raw = list(records)
        elif hasattr(artefacts, "__iter__"):
            try:
                raw = [a for a in artefacts if isinstance(a, dict)]
            except Exception:
                raw = []

    wanted = _key(clean)
    candidates = [wanted]
    if Path(clean).suffix.lower() not in _IMAGE_ALLOWED_EXTS:
        candidates.extend(f"{wanted}{ext}" for ext in sorted(_IMAGE_ALLOWED_EXTS))
    elif Path(clean).suffix:
        candidates.append(wanted[: -len(Path(clean).suffix)])

    for art_item in raw:
        if _key(art_item.get("title")) in candidates:
            return art_item
    for art_item in raw:
        if _key(art_item.get("physical_path")) in candidates:
            return art_item

    for name in candidates:
        try:
            art = artefacts.get(physical_path=name)
            if art:
                return art
        except Exception:
            pass

    try:
        ws_root = _resolve_tool_workspace_root(discussion)
    except Exception:
        return None
    for name in candidates:
        try:
            disk_path = ws_root / name
            if disk_path.is_file():
                imported = artefacts.import_file(file_path=disk_path, title=name, active=False)
                if imported:
                    # ``import_file`` may return the artefact dict, a truthy
                    # status or a record with a different title; always prefer
                    # the canonical dict when one is available.
                    if isinstance(imported, dict):
                        return imported
                    resolved = artefacts.get(name)
                    if resolved:
                        return resolved
        except Exception:
            continue
    return None


def _resolve_tool_workspace_root(discussion) -> Path:
    if getattr(discussion, "workspace_data_path", None):
        return Path(discussion.workspace_data_path).resolve()
    base_ws = Path(discussion.workspace_path) if getattr(discussion, "workspace_path", None) else Path("./data_workspace")
    return (base_ws / discussion.id / "workspace_data").resolve()

def _vision_capability_diagnostics(client: Any, context_label: str) -> None:
    """Dumps the full vision-capability resolution state of the active client binding."""
    if client is None:
        ASCIIColors.warning(f"[VisionDiag:{context_label}] No lollmsClient attached.")
        return
    active_binding = getattr(client, "llm", None)
    alias = getattr(client, "_active_llm_alias", "<missing>")
    if active_binding is None:
        ASCIIColors.warning(f"[VisionDiag:{context_label}] client.llm is None (alias={alias}).")
        return
    binding_type = type(active_binding).__name__
    model_name = getattr(active_binding, "model_name", "<missing>")
    children = getattr(active_binding, "child_bindings", None)
    if isinstance(children, dict) and children:
        children_desc = ", ".join(
            f"{name}({type(child).__name__}:"
            f"ve={bool(getattr(child, 'vision_enabled', False))},"
            f"sv={bool(getattr(child, 'supports_vision', False))})"
            for name, child in children.items()
        )
    else:
        children_desc = "<absent>"
    profile_registry = getattr(client, "llm_model_profiles_registry", None)
    active_profile = profile_registry.get(alias) if isinstance(profile_registry, dict) else None
    if active_profile is not None:
        profile_vision = str(bool(getattr(active_profile, "vision_enabled", False)))
    else:
        profile_vision = "<no profile for alias>"
    method_exists = hasattr(client, "has_vision_capability")
    raw_result = "<method missing>"
    method_error = None
    if method_exists:
        try:
            raw_result = str(bool(client.has_vision_capability()))
        except Exception as diag_ex:
            method_error = _sanitize_host_paths(str(diag_ex))
    diag_line = (
        f"[VisionDiag:{context_label}] alias={alias} binding={binding_type} model={model_name} | "
        f"binding.vision_enabled={getattr(active_binding, 'vision_enabled', '<missing>')} "
        f"supports_vision={getattr(active_binding, 'supports_vision', '<missing>')} "
        f"video_enabled={getattr(active_binding, 'video_enabled', '<missing>')} "
        f"glm_image_embedding={getattr(active_binding, 'glm_image_embedding', '<missing>')} | "
        f"child_bindings=[{children_desc}] | "
        f"active_profile.vision_enabled={profile_vision} | "
        f"has_vision_capability()={raw_result}"
    )
    if method_error is not None:
        diag_line += f" (raised: {method_error})"
        ASCIIColors.error(diag_line)
    elif raw_result == "False":
        ASCIIColors.warning(diag_line)
    else:
        ASCIIColors.info(diag_line)


def _hash_workspace_file_refs(discussion, params: dict[str, Any]) -> dict[str, str]:
    """
    Builds a context fingerprint from tool parameters that reference existing
    workspace files. A tool call is only a repetition when the workspace state
    it depends on is unchanged.
    """
    ws_root = _resolve_tool_workspace_root(discussion)

    def _sanitize_candidate(value: str) -> str:
        cleaned = value.replace("\\", "/").strip()
        for prefix in ("./workspace/", "./data_workspace/", "workspace/", "data_workspace/"):
            if cleaned.lower().startswith(prefix):
                cleaned = cleaned[len(prefix):]
                break
        disc_id = getattr(discussion, "id", "")
        if disc_id and cleaned.lower().startswith(disc_id.lower() + "/"):
            cleaned = cleaned[len(disc_id) + 1:]
        return cleaned

    def _resolve_candidate(value: str) -> Path | None:
        sanitized = _sanitize_candidate(value)
        candidates = []
        raw_path = Path(value)
        if raw_path.is_absolute():
            candidates.append(raw_path)
        else:
            candidates.append(ws_root / sanitized)
            candidates.append(Path.cwd() / sanitized)
        for cand in candidates:
            try:
                resolved = cand.resolve()
                if not str(resolved).startswith(str(ws_root)) and not raw_path.is_absolute():
                    continue
                if resolved.is_file():
                    return resolved
            except Exception:
                continue
        return None

    hashes: dict[str, str] = {}
    for key, value in params.items():
        items = value if isinstance(value, list) else [value]
        found = []
        for item in items:
            if not isinstance(item, str) or not item.strip():
                continue
            resolved = _resolve_candidate(item)
            if resolved is None:
                continue
            try:
                found.append(hashlib.md5(resolved.read_bytes()).hexdigest())
            except Exception:
                continue
        if found:
            hashes[key] = ",".join(found)
    return hashes

# Matches a non-self-closing <processing ...> opener. Self-closing
# (<processing .../>) tags have no body and therefore need no close.
_PROCESSING_OPEN_RE = re.compile(r"<processing\b(?![^>]*?/>)[^>]*>", re.IGNORECASE)


def _balance_processing_blocks(text: str) -> str:
    """Guarantee every ``<processing ...>`` block has a matching ``</processing>``.

    Models occasionally emit a ``<processing>`` opener (e.g. a tool-execution
    block left at ``<!-- status:running -->``) and then continue writing the
    final answer WITHOUT ever closing it. Clients then render the block as
    perpetually "RUNNING". For each unbalanced opener this appends a canonical
    success-status close so no block is ever left dangling.

    Pure function: returns ``text`` unchanged when already balanced.
    """
    if not text or "<processing" not in text.lower():
        return text
    opens = len(_PROCESSING_OPEN_RE.findall(text))
    closes = text.lower().count("</processing>")
    missing = opens - closes
    if missing <= 0:
        return text
    closer = "\n<!-- status:success -->\n</processing>\n"
    return text.rstrip() + closer * missing


def _vh_sender_type(vh, default: str = "") -> str:
    """Return the sender type of a virtual-history entry.

    virtual_history normally holds LollmsMessage objects with a
    ``sender_type`` attribute, but context compression can splice in plain
    dict markers like ``{"role": "system", "content": "[context-compressed]..."}``.
    This helper resolves either representation without raising AttributeError.
    """
    if isinstance(vh, dict):
        return vh.get("role") or vh.get("sender_type") or default
    return getattr(vh, "sender_type", default)


def _vh_content(vh) -> str:
    """Return the text content of a virtual-history entry.

    Companion to :func:`_vh_sender_type`; handles both ``LollmsMessage``
    objects (``content`` attribute) and plain dict markers spliced in by
    context compression (``content`` key), never raising on either form.
    """
    if isinstance(vh, dict):
        return vh.get("content") or ""
    return getattr(vh, "content", "") or ""


_BINARY_BLOB_KEYS = {
    "plot_b64", "image_b64", "audio_b64", "video_b64", "file_b64",
    "screenshot_b64", "pdf_b64", "thumbnail_b64", "base64",
    "binary", "raw_image", "image_data", "raw_data",
}

_EXPLICIT_BINARY_EXTS = {
    ".db", ".sqlite", ".sqlite3", ".xlsx", ".xls", ".parquet",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg",
    ".zip", ".tar", ".gz", ".7z", ".rar", ".xz", ".bz2", ".zst",
    ".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".onnx",
    ".h5", ".hdf5", ".gguf", ".pkl", ".pickle", ".joblib",
    ".npy", ".npz", ".msgpack", ".pb", ".tflite", ".mlmodel",
}

_IMAGE_EXT_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".bmp": "image/bmp", ".webp": "image/webp",
    ".svg": "image/svg+xml",
}

_IMAGE_ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

# ── 🖼️ IMAGE PAYLOAD VALIDATION (MAGIC-BYTE SNIFF) ────────────────────────────
# Image candidates reach the LLM bindings from three independent sources:
#   • user-supplied `images` (raw base64, or data URLs)
#   • affected-artefact `images` (DB pixels persisted by earlier turns/tools)
#   • tool/VLM injection blocks (already `{"type":"image_url", ...}` dicts)
# Any one of those can carry a non-image payload — a metadata card string, an
# empty string, raw text, a data URL with the wrong prefix, or base64 of a file
# that is not actually raster image data. The OpenAI-compatible server decodes
# these at request time and rejects the ENTIRE call with
#   "Failed to load image: cannot identify image file"
# which wedges the whole turn. We therefore validate magic bytes HERE, before
# the payload is ever wrapped into a `data:` URL or forwarded to a binding.
_IMAGE_MAGIC_PREFIXES: Tuple[Tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
)


def _sniff_image_mime(raw: bytes) -> Optional[str]:
    """Returns the image MIME type from magic bytes, or None if not a raster image.

    Covers PNG, JPEG, GIF, BMP, and WEBP (RIFF....WEBP). Never raises.
    """
    if not raw or len(raw) < 12:
        return None
    for prefix, mime in _IMAGE_MAGIC_PREFIXES:
        if raw.startswith(prefix):
            return mime
    # WEBP: "RIFF" + 4-byte size + "WEBP"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


_DATA_URL_IMAGE_RE = re.compile(r'^data:image/[a-zA-Z0-9.+-]+;base64,(.+)$', re.DOTALL)


def _normalize_image_to_data_url(candidate: Any) -> Optional[str]:
    """Normalizes ONE image candidate into a valid ``data:<mime>;base64,<...>`` URL.

    Accepts:
      • a bare base64 string (optionally whitespace-wrapped)
      • a ``data:image/...;base64,...`` data URL string
      • a dict block ``{"type": "image_url", "image_url": {"url": ...}}``
      • a dict with a plain ``url`` key

    Returns the clean data URL, or ``None`` when the candidate is not decodable
    base64 of a REAL raster image (magic-byte validated). Never raises.
    """
    url: Optional[str] = None

    if isinstance(candidate, dict):
        if isinstance(candidate.get("image_url"), dict):
            inner = candidate["image_url"].get("url")
            if isinstance(inner, str):
                url = inner
        elif isinstance(candidate.get("url"), str):
            url = candidate["url"]
    elif isinstance(candidate, str):
        url = candidate

    if not url or not isinstance(url, str):
        return None

    stripped = url.strip()
    if not stripped:
        return None

    # Extract the base64 body (strip an existing data URL prefix if present).
    data_url_match = _DATA_URL_IMAGE_RE.match(stripped)
    b64_body = data_url_match.group(1) if data_url_match else stripped

    # A bare base64 string may still contain embedded whitespace/newlines.
    b64_body = re.sub(r'\s+', '', b64_body)
    if not b64_body:
        return None

    try:
        raw_bytes = base64.b64decode(b64_body, validate=False)
    except Exception:
        return None

    mime = _sniff_image_mime(raw_bytes)
    if mime is None:
        return None

    # Re-encode from the verified bytes so the emitted data URL is guaranteed
    # to round-trip and carries an accurate MIME type (source prefix may have
    # been wrong or absent).
    clean_b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{clean_b64}"


def _normalize_image_workspace_path(raw_name: str, default_stem: str = "generated_image") -> str:
    """
    Normalizes an LLM-provided image name into a safe relative workspace path.

    Rules:
    - Backslashes are converted to forward slashes (Windows-friendly).
    - Path traversal ('..'), absolute paths, and drive letters are stripped.
    - Subfolders are preserved (e.g. 'images/rabbit.png' stays intact).
    - An allowed image extension is appended when missing (default '.png').
    - Empty/invalid input falls back to '<default_stem>.png'.
    """
    cleaned = (raw_name or "").replace("\\", "/").strip().strip("/").strip()
    # Strip drive letters (e.g. 'C:') and traversal segments
    cleaned = re.sub(r'^[A-Za-z]:', '', cleaned)
    parts = []
    for seg in cleaned.split("/"):
        seg = seg.strip()
        if not seg or seg in (".", ".."):
            continue
        # Remove characters unsafe for filenames on Windows/Unix
        seg = re.sub(r'[<>:"|?*\x00-\x1f]', '', seg).strip()
        if seg:
            parts.append(seg)
    if not parts:
        return f"{default_stem}.png"
    rel_path = "/".join(parts)
    ext = Path(rel_path).suffix.lower()
    if ext not in _IMAGE_ALLOWED_EXTS:
        rel_path = f"{rel_path}.png"
    return rel_path

_MAX_IMAGE_HYDRATION_BYTES = 10 * 1024 * 1024

_ML_WEIGHT_EXTS = {
    ".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".onnx",
    ".h5", ".hdf5", ".gguf", ".pkl", ".pickle", ".joblib",
    ".npy", ".npz", ".msgpack", ".pb", ".tflite", ".mlmodel",
}

_MAX_TOOL_RESULT_CHARS = 24000

_INERT_TOOL_PARAM_KEYS = {
    "force", "raw", "verbose", "vbose", "full", "no_summary", "include_metadata",
    "max_tokens", "window", "offset", "instrumentation", "injected",
}

# ── 🚫 FABRICATED-DOCUMENTATION GUARD ──
# A small model asked to "scout the repo" tends to skip every read and invent a
# `classes.md` / `mapping.md` describing imaginary classes (LCPManager,
# MemorySystem, ToolRouter…). Any documentation artifact that CLAIMS knowledge
# of the codebase is therefore refused until at least one read/list/grep tool
# has actually run in this discussion.
_READ_EVIDENCE_TOOL_RE = re.compile(
    r"(?:^|_)(?:read|cat|open|view|list|ls|tree|grep|search|find|inspect|stat|head|tail)",
    re.IGNORECASE,
)
# Phrases where a small model asks the USER for code it could open itself.
# Treated as a non-answer when file-reading tools are mounted.
_ASK_USER_FOR_CODE_RE = re.compile(
    r"(?:"
    r"provide\s+(?:the\s+|me\s+(?:the\s+)?)?(?:code|file|source|content)"
    r"|share\s+(?:the\s+|me\s+(?:the\s+)?)?(?:code|file|source|content)"
    r"|paste\s+(?:the\s+)?(?:code|file|content)"
    r"|send\s+(?:me\s+)?(?:the\s+)?(?:code|file|files|source)"
    r"|where\s+(?:is|are)\s+(?:the\s+)?(?:code|file|files)\b"
    r"|tell\s+me\s+where\s+.{0,40}\b(?:located|is|are)\b"
    r"|which\s+(?:file|code|project)\b.{0,30}\b(?:do you|should I|you want)"
    r"|let\s+me\s+know\s+where\b"
    r")",
    re.IGNORECASE,
)


_CODEBASE_DOC_CLAIM_RE = re.compile(
    r"\b(?:class(?:es)?|architecture|component(?:s)?|module(?:s)?|router|mapping|"
    r"dependency|dependencies|directory\s+structure|file\s+structure|codebase)\b",
    re.IGNORECASE,
)
_DOC_ARTEFACT_TYPES = {"md", "markdown", "txt", "text", "rst"}


_REPEATABLE_OBSERVATION_TOOLS = {
    "tool_computer_screenshot",
    "tool_computer_desktop_info",
    "tool_computer_cursor_position",
    "tool_computer_wait",
    # Apps Studio observation tools: a builder legitimately takes a screenshot
    # or reads the app console several times per turn while iterating. Letting
    # them feed the periodic-cycle detector made the guard hard-break a
    # healthy edit -> check -> edit loop.
    "capture_app_screenshot",
    "read_app_console",
    "start_app_and_check",
}

# ── 🚀 TOOLS WITHOUT FILE SIDE EFFECTS (SNAPSHOT SKIP LIST) ──
# The chat loop takes a before/after workspace snapshot around every tool
# call to detect newly created or modified files, then registers them as
# artifacts. That snapshot is a full `rglob("*")` walk + per-file stat,
# which is cheap — BUT the diff is guaranteed empty for tools that never
# touch the workspace. For the computer-use family (screenshot, click,
# type, key, scroll, drag, move, mouse down/up, wait, desktop_info,
# cursor_position), the snapshot is pure overhead that doubles the
# per-call latency and makes the OBSERVE→ACT→VERIFY loop feel sluggish.
#
# This set is an OPTIMIZATION allowlist, not a correctness gate: any tool
# NOT listed here still gets the full before/after snapshot. Adding a
# tool here is safe ONLY when the tool is documented to never write to
# the workspace CWD.
_TOOLS_WITHOUT_FILE_SIDE_EFFECTS = frozenset({
    # Computer-use observation + action tools (desktop automation).
    "tool_computer_screenshot",
    "tool_computer_desktop_info",
    "tool_computer_cursor_position",
    "tool_computer_wait",
    "tool_computer_click",
    "tool_computer_move_cursor",
    "tool_computer_mouse_down",
    "tool_computer_mouse_up",
    "tool_computer_drag",
    "tool_computer_type",
    "tool_computer_key",
    "tool_computer_scroll",
    # Pure read-only inspection tools that never write to the workspace.
    "tool_list_files",
    "tool_find_files",
    "tool_grep_files",
    "tool_read_file",
    "tool_read_lines",
    "tool_read_chars",
    "tool_grep_file",
    "tool_inspect_text",
    "tool_inspect_document",
    "tool_read_document_content",
    "tool_pptx_info",
    "tool_view_slides",
    "tool_get_table_schema",
    # Memory / skill introspection tools (no workspace writes).
    "tool_list_skills",
    "tool_search_skills",
    "tool_load_skill",
    "tool_unload_skill",
    "tool_vlm_query",
})


def _tool_may_write_files(tool_name: str) -> bool:
    """True when the tool may create/modify workspace files (so a before/after
    snapshot is meaningful). False for the known read-only / observation
    allowlist, where the snapshot diff is guaranteed empty and would only
    add per-call latency."""
    return tool_name not in _TOOLS_WITHOUT_FILE_SIDE_EFFECTS


def _workspace_top_level_fingerprint(root: Path) -> Optional[Tuple[int, int, int]]:
    """Cheap fingerprint of a workspace's top-level entries.

    Returns a tuple `(entry_count, max_mtime_ns, total_size)` combining the
    immediate children of `root`. This is O(children) — one `os.scandir` pass
    — instead of the O(all_files) full `rglob` walk that `_cached_workspace_scan`
    performs. Used as a Tier-2 cache key: if the fingerprint is unchanged
    since the last full scan, the cached scan result is almost certainly still
    valid (no file was created, deleted, or modified at the workspace root
    or in any immediate subdirectory).

    Deeply-nested file mutations (e.g. `src/pkg/module.py`) will change the
    mtime of the parent directory chain on every mainstream filesystem
    (POSIX, NTFS, APFS all bump directory mtime on child entry mutation), so
    this fingerprint catches nested changes within one round-trip.

    Returns None if the directory does not exist or cannot be scanned. Never
    raises — a filesystem error degrades to a cache miss (full scan).
    """
    if not root.exists():
        return None
    entry_count = 0
    max_mtime_ns = 0
    total_size = 0
    try:
        with os.scandir(root) as it:
            for entry in it:
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                entry_count += 1
                if st.st_mtime_ns > max_mtime_ns:
                    max_mtime_ns = st.st_mtime_ns
                total_size += st.st_size
    except OSError:
        return None
    return (entry_count, max_mtime_ns, total_size)


def _canonicalize_tool_params(params: Any) -> str:
    """
    Stable JSON fingerprint of tool parameters with inert cosmetic options removed.

    The repetitive-call loop guard uses this fingerprint so that calls differing
    only by noise options ('force', 'raw', 'verbose', 'window', 'max_tokens', ...)
    hash identically to the bare call and cannot bypass interception.
    """
    def _clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: _clean(v) for k, v in value.items() if k not in _INERT_TOOL_PARAM_KEYS}
        if isinstance(value, list):
            return [_clean(item) for item in value]
        if isinstance(value, str):
            # ── 🛡️ WHITESPACE CANONICALIZATION (LOOP-GUARD HARDENING) ──
            # Models frequently re-emit the "same" call with cosmetic drift:
            # trailing newlines, indentation changes, doubled spaces inside
            # code/netlist/prose payloads. Treating those as *different* keys
            # resets the identical-call counter on every round and lets a
            # byte-equivalent retry bypass the loop guard indefinitely. We
            # collapse runs of whitespace to a single space so the canonical
            # key of two cosmetically-drifted payloads is IDENTICAL. This does
            # NOT affect semantic differences (character content is preserved)
            # and never strips whitespace inside JSON structure (json.dumps
            # re-serializes the cleaned tree regardless).
            return re.sub(r"\s+", " ", value).strip()
        return value

    try:
        return json.dumps(_clean(params), sort_keys=True, default=str)
    except Exception:
        cleaned = _clean(params)
        return str(sorted(cleaned.items())) if isinstance(cleaned, dict) else str(cleaned)


def _detect_action_cycle(window: List[str]) -> Optional[int]:
    """Detects a repeating PERIOD in a rolling window of canonical action keys.

    Returns the smallest period ``p`` (2 ≤ p ≤ len(window)//2) such that the
    most recent ``p`` keys repeat at least twice consecutively at the tail of
    the window — i.e. the agent is cycling through a fixed set of distinct
    tool calls (A→B→C→A→B→C …) and making no forward progress. Returns
    ``None`` when no such cycle is present.

    This complements the consecutive-identical and exact-repeat guards: those
    catch the SAME call re-issued back-to-back, but a rotation of DISTINCT
    tools resets every per-signature counter, so only a period test over the
    window can see the loop.
    """
    n = len(window)
    for period in range(2, n):
        # (a) FULL repeat: the last `period` keys equal the `period` before it.
        if 2 * period <= n:
            tail = window[-period:]
            prev = window[-2 * period:-period]
            if tail == prev and len(set(tail)) >= 2:
                return period
        # (b) PARTIAL next-cycle: the newest key already equals the key one
        # period earlier, AND that earlier span is itself a distinct multi-tool
        # sequence. This lets us intervene ONE step into the second cycle
        # (e.g. window ABCA → the 2nd "A") instead of waiting for a full
        # ABCABC. Pure single-key repetition is left to the consecutive guard.
        if n >= period + 1:
            if window[-1] == window[-1 - period] and len(set(window[-period:])) >= 2:
                return period
    return None


# ── ⟳ Native tool-calling bridge ─────────────────────────────────────────────
#   �?� The caller passes ``tools=[...]`` (JSON Schema) and ``tool_choice="auto"``.
#   • The binding translates native ``tool_calls`` into ``<tool>{json}</tool>``
#     XML and dispatches each one to ``streaming_callback`` with
#     ``meta={"tool_call_id": ..., "tool_name": ...}``.
#   • If the callback returns ``{"tool_results": [{"tool_call_id": ..., "content": ...}]}``,
#     the binding appends the results and re-invokes the model (bounded by
#     ``MAX_TOOL_ROUNDS``), preserving the KV-cache across rounds.
#   • If the callback returns ``True``, the binding streams the XML and stops
#     (legacy mode — the caller must drive the loop itself).
#
# The helpers below let the chat mixin opt into the native path when the active
# binding supports it, while preserving the XML fallback for bindings that do
# not. Non-tool XML tags (<artifact>, <agent>, <unlock_file>, …) are ALWAYS
# handled by the mixin's outer loop — the native path only accelerates the
# tool-call sub-loop.

#: Python type names accepted by the flat tool-parameter format → JSON Schema.
_PY_TO_JSON_SCHEMA_TYPE = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
    "any": "string",
}


def _missing_required_tool_params(
    tool_spec: Any,
    tool_params: Mapping[str, Any],
) -> List[str]:
    """Return the REQUIRED parameter names absent from ``tool_params``.

    The native tool-calling path can receive an EMPTY or unusable ``arguments``
    payload (small/quantized models frequently emit ``arguments: ""`` or
    malformed JSON). Dispatching such a call hands the tool an empty mapping,
    which surfaces as a dead-end "the 'x' parameter is empty" error the model
    cannot recover from within the tool itself.

    This helper lets the harness detect the condition BEFORE dispatch and feed
    a schema-derived correction back to the model instead. A parameter is
    required when its flat spec entry is neither ``optional`` nor defaulted —
    mirroring the OpenAI ``required`` computation in
    ``_tools_specs_to_openai_schema`` so both stay in lock-step.

    Only *missing or blank* values count: an explicitly supplied value (even
    an empty list/dict) is the caller's choice and is left untouched. Returns
    an empty list when the spec is unusable, so the caller never blocks on a
    registry it cannot understand.
    """
    if not isinstance(tool_spec, Mapping):
        return []
    raw_params = tool_spec.get("parameters")

    required_names: List[str] = []
    if isinstance(raw_params, (list, tuple)):
        for entry in raw_params:
            if not isinstance(entry, Mapping):
                continue
            param_name = entry.get("name")
            if not isinstance(param_name, str) or not param_name:
                continue
            if bool(entry.get("optional", False)) or ("default" in entry):
                continue
            required_names.append(param_name)
    elif isinstance(raw_params, Mapping):
        # JSON Schema object form: the ``required`` array is authoritative.
        declared_required = raw_params.get("required")
        if isinstance(declared_required, (list, tuple)):
            required_names = [
                name for name in declared_required
                if isinstance(name, str) and name
            ]
    else:
        return []

    missing: List[str] = []
    for name in required_names:
        if name not in tool_params:
            missing.append(name)
            continue
        value = tool_params[name]
        if isinstance(value, str) and not value.strip():
            missing.append(name)
    return missing


def _artifact_syntax_warning(content: str, language: Optional[str], title: str) -> str:
    """Lightweight balance check for JS/HTML artifact bodies.

    Returns a non-empty warning string when the body looks syntactically
    broken (unbalanced braces/parens/brackets or an unterminated quote) so the
    model can fix it in the SAME turn instead of discovering the breakage on a
    later render. Heuristic only — never a hard rejection (full parsing is not
    the harness's job); returns "" when the body looks plausible or the
    language is not JS/TS.
    """
    if not content or not isinstance(content, str):
        return ""
    lang = (language or "").lower().strip()
    ext = ""
    if "." in (title or ""):
        ext = title.rsplit(".", 1)[-1].lower()
    is_js = lang in ("javascript", "js", "typescript", "ts", "jsx", "tsx") or ext in (
        "js", "ts", "jsx", "tsx", "mjs", "cjs",
    )
    if not is_js:
        return ""
    # Strip line/block comments and string/regex literals crudely so they do not
    # skew the bracket count. This is a heuristic, not a parser.
    stripped = re.sub(r"//[^\n]*", "", content)
    stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.DOTALL)
    stripped = re.sub(r"'(?:\\.|[^'\\])*'", "''", stripped)
    stripped = re.sub(r'"(?:\\.|[^"\\])*"', '""', stripped)
    stripped = re.sub(r"`(?:\\.|[^`\\])*`", "``", stripped, flags=re.DOTALL)
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {v: k for k, v in pairs.items()}
    stack: List[str] = []
    for ch in stripped:
        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            if stack and stack[-1] == closing[ch]:
                stack.pop()
            else:
                return (
                    f"[SYSTEM WARNING: artifact '{title}' looks syntactically broken — "
                    f"unbalanced '{ch}'. Re-check the JS/TS brackets before continuing.]"
                )
    if stack:
        return (
            f"[SYSTEM WARNING: artifact '{title}' looks syntactically broken — "
            f"{len(stack)} unclosed '{''.join(stack[-3:])}' bracket(s). "
            f"Re-check the JS/TS code; a syntax error here breaks the whole script.]"
        )
    return ""


def _tools_specs_to_openai_schema(active_tools: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert the mixin's flat tool registry into OpenAI Chat Completions
    ``tools=[...]`` JSON Schema format.

    Thin adapter: the canonical, single-source-of-truth conversion lives on
    ``LollmsLLMBinding.tools_specs_to_openai_schema`` (imported lazily to
    avoid a circular import). Delegating here means the discussion mixin and
    ``LollmsPersonality`` share ONE schema renderer — no divergent copies.

    Input shape (per tool)::

        {"name": str, "description": str,
         "parameters": [{"name": str, "type": str, "description": str,
                         "optional": bool, "default": Any}, ...]}

    The binding converter also accepts the JSON-Schema-dict ``parameters``
    form, so this adapter is a strict superset of the legacy behaviour.
    This function NEVER raises.
    """
    if not active_tools:
        return []
    try:
        from lollms_client.lollms_llm_binding import LollmsLLMBinding
        return LollmsLLMBinding.tools_specs_to_openai_schema(active_tools)
    except Exception:
        # Defensive fallback: preserve functionality even if the binding
        # module is unavailable for any reason. Mirrors the binding output.
        schema: List[Dict[str, Any]] = []
        for tool_name, spec in (active_tools or {}).items():
            if not isinstance(tool_name, str) or not tool_name or not isinstance(spec, dict):
                continue
            properties: Dict[str, Dict[str, Any]] = {}
            required: List[str] = []
            for param in spec.get("parameters") or []:
                if not isinstance(param, dict):
                    continue
                p_name = param.get("name")
                if not isinstance(p_name, str) or not p_name:
                    continue
                py_type = str(param.get("type", "string") or "string").strip().lower()
                prop: Dict[str, Any] = {"type": _PY_TO_JSON_SCHEMA_TYPE.get(py_type, "string")}
                if isinstance(param.get("description"), str) and param["description"]:
                    prop["description"] = param["description"]
                if "default" in param:
                    prop["default"] = param["default"]
                properties[p_name] = prop
                if not (bool(param.get("optional", False)) or ("default" in param)):
                    required.append(p_name)
            schema.append({
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": str(spec.get("description", "") or ""),
                    "parameters": {"type": "object", "properties": properties, "required": required},
                },
            })
        return schema


_NATIVE_TOOL_ATTR_PROBES = (
    # Common capability flags used by OpenAI-compatible bindings.
    "supports_native_tools",
    "native_tool_calling",
    "tools_supported",
    "chat_template_supports_tools",
    # vLLM / llama.cpp server-side tool parsers.
    "tool_call_parser",
    "tool_parser",
)


def _binding_supports_native_tools(binding: Any) -> bool:
    """
    Heuristic: True when the active binding can drive native tool calls.

    This is a thin module-level adapter: when the binding exposes the
    canonical ``supports_native_tool_calling()`` seam it is honoured first, so
    the *binding* is the single source of truth. The attribute probes below
    remain only as a defensive fallback for duck-typed bindings that predate
    the seam.

    Two independent signals are checked (either is sufficient):

    1. **Override probe**: the binding overrides
       ``LollmsLLMBinding.generate_from_messages``. The base class provides a
       stub that returns ``{"status": "error"}``; any concrete binding that
       supports native tool calls overrides it. This is the strongest signal
       — it means the binding itself drives the tool sub-loop.

    2. **Attribute probe**: the binding advertises native tool support via
       a capability flag (``supports_native_tools``, ``native_tool_calling``,
       ``tools_supported``, ``chat_template_supports_tools``) or via a
       server-side parser attribute (``tool_call_parser``, ``tool_parser``).
       This covers bindings that pass ``tools=[…]`` straight through to the
       server (vLLM with ``--tool-call-parser``, llama.cpp with a tool-capable
       chat template, Ollama, Groq, …) WITHOUT overriding
       ``generate_from_messages`` — the model runs its own tool loop inside
       the server, so the mixin must forward the schema and must NOT force
       an XML ``<tool>`` emission.

    Both probes are zero-cost, side-effect-free, and never raise.

    PER-MODEL DEGRADATION
    ---------------------
    A binding can support the native protocol while the *selected model*
    cannot emit tool calls (e.g. an ``-instruct`` completion model served
    behind an OpenAI-compatible binding). Historically this helper returned
    ``True`` in that case — so callers forwarded ``tools=`` AND suppressed the
    custom ``<tool>`` XML doctrine, and the model produced neither, stalling the
    agent. We now route the final decision through the shared
    :func:`llm_bindings._tool_capability.resolve_native_tool_support`, which
    folds in the per-model capability tier. When that resolver says "not
    native for this model", we return ``False`` so the caller falls back to the
    custom XML loop (which every model can follow).
    """
    if binding is None:
        return False

    # Shared single-source-of-truth resolver: binding tier + per-model tier.
    # Routed through the central tool system so the chat mixin, the personality
    # loop and every binding share ONE tier decision (``native`` vs ``xml``).
    try:
        from lollms_client.lollms_tool_system import TOOL_TIER_NATIVE, resolve_tool_tier
        return resolve_tool_tier(binding) == TOOL_TIER_NATIVE
    except Exception:
        pass
    try:
        from lollms_client.llm_bindings._tool_capability import (
            resolve_native_tool_support,
        )
        return bool(resolve_native_tool_support(binding))
    except Exception:
        pass

    # Fallback (only reached if the shared module import fails): the original
    # binding-only probe, so behaviour stays safe even without the resolver.
    seam = getattr(binding, "supports_native_tool_calling", None)
    if callable(seam):
        try:
            return bool(seam())
        except Exception:
            pass

    for attr_name in _NATIVE_TOOL_ATTR_PROBES:
        try:
            value = getattr(binding, attr_name, None)
        except Exception:
            value = None
        if value is None or value is False:
            continue
        if isinstance(value, str):
            if value.strip():
                return True
        elif bool(value):
            return True

    return False


_DOC_SOURCE_BANNER_RE = re.compile(
    r"=== SOURCE(?: GROUP)?: (docs/\S+?) \(Document: \"([^\"]*)\" \u2014 ([^)]*?)\) ==="
)


def _extract_sources_from_tool_result(tool_name: str, tool_params: Dict[str, Any], tool_res: Any) -> List[Dict[str, Any]]:
    """
    Extracts web search hits, RAG document sources, and handbag doc-navigator
    provenance banners from tool execution outputs.
    """
    sources: List[Dict[str, Any]] = []
    if not tool_res:
        return sources

    if tool_name.startswith("tool_doc_"):
        output_text = (
            tool_res.get("output", "") if isinstance(tool_res, dict)
            else (tool_res if isinstance(tool_res, str) else "")
        )
        for banner_match in _DOC_SOURCE_BANNER_RE.finditer(str(output_text)):
            rel_path = banner_match.group(1)
            doc_title = banner_match.group(2).strip()
            doc_authors = banner_match.group(3).strip()
            if any(existing.get("url") == rel_path for existing in sources):
                continue
            sources.append({
                "title": doc_title or rel_path,
                "url": rel_path,
                "link": rel_path,
                "snippet": "",
                "source": doc_authors or doc_title,
                "score": None,
                "type": "doc",
            })
        if sources:
            return sources

    candidate_items: List[Any] = []

    if isinstance(tool_res, dict):
        if "sources" in tool_res and isinstance(tool_res["sources"], list):
            candidate_items.extend(tool_res["sources"])
        elif "results" in tool_res and isinstance(tool_res["results"], list):
            candidate_items.extend(tool_res["results"])
        elif "output" in tool_res:
            out = tool_res["output"]
            if isinstance(out, list):
                candidate_items.extend(out)
            elif isinstance(out, dict):
                if "sources" in out and isinstance(out["sources"], list):
                    candidate_items.extend(out["sources"])
                elif "results" in out and isinstance(out["results"], list):
                    candidate_items.extend(out["results"])
            elif isinstance(out, str) and (out.strip().startswith("[") or out.strip().startswith("{")):
                try:
                    parsed = json.loads(out)
                    if isinstance(parsed, list):
                        candidate_items.extend(parsed)
                    elif isinstance(parsed, dict) and "sources" in parsed and isinstance(parsed["sources"], list):
                        candidate_items.extend(parsed["sources"])
                    elif isinstance(parsed, dict) and "results" in parsed and isinstance(parsed["results"], list):
                        candidate_items.extend(parsed["results"])
                except Exception:
                    pass
    elif isinstance(tool_res, list):
        candidate_items.extend(tool_res)

    for item in candidate_items:
        if isinstance(item, dict):
            url = item.get("url") or item.get("link") or item.get("href") or item.get("file_path") or ""
            title = item.get("title") or item.get("source") or item.get("name") or "Source"
            snippet = item.get("snippet") or item.get("content") or item.get("text") or ""
            if url or (title and title != "Source") or snippet:
                sources.append({
                    "title": str(title),
                    "url": str(url),
                    "link": str(url),
                    "snippet": str(snippet)[:500] if snippet else "",
                    "source": str(item.get("source") or title),
                    "score": item.get("score") or item.get("relevance_score"),
                    "type": "web" if ("http://" in str(url) or "https://" in str(url) or "search" in tool_name.lower()) else "rag",
                })

    return sources

def _calculate_dynamic_tool_char_limit(client: Optional[Any] = None) -> int:
    """
    Calculates the maximum allowed characters for a tool result based on the LLM's context size.
    Uses 25% of the context window in characters, clamped between 16,000 and
    90,000 chars. Falls back to 24,000 chars if context size is unavailable.
    """
    if client and hasattr(client, 'get_ctx_size'):
        try:
            ctx_size = client.get_ctx_size() or 0
            if ctx_size > 0:
                dynamic_limit = int((ctx_size * 0.25) * 4)
                return min(max(dynamic_limit, 16000), 90000)
        except Exception:
            pass
    return 24000


import time as _time

from ._context_sanitizer import scrub_processing_and_status_blocks

def _scrub_for_llm_context(text: str) -> str:
    if not text:
        return ""
    cleaned = scrub_processing_and_status_blocks(text)
    cleaned = re.sub(r'<round\s+id=["\'][^"\']*["\']\s*/?>\n?', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'<lollms_artifact[^/]*/>', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'<artefact_image[^/]*/>', '', cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


_INTENT_ANNOUNCEMENT_RE = re.compile(
    r'(?im)(?:'
    r'^\s*(?:'
    r'i\s+will\b'
    r'|i\s+am\s+going\s+to\b'
    r'|i\'?m\s+going\s+to\b'
    r'|i\'?ll\b'
    r'|let\s+me\b'
    r'|let\'?s\b'
    r'|allow\s+me\b'
    r'|first[,.]?\s+(?:i\s+will|let\s+me|allow\s+me|i\'?ll)\b'
    r'|now\s+(?:i\s+will|let\s+me|allow\s+me|i\'?ll)\b'
    r'|next[,.]?\s+(?:i\s+will|let\s+me|allow\s+me|i\'?ll)\b'
    r'|je\s+vais\b'
    r'|permettez[- ]moi\b'
    r'|laissez[- ]moi\b'
    r'|laisse[- ]moi\b'
    r'|je\s+commence\b'
    r')'
    r'|\b(?:i\'?ll|i\s+will|let\s+me|let\'?s)\s+(?:first\s+)?(?:copy|create|check|run|write|build|execute|delete|modify|update|search|read|inspect|list|look|verify|test|fix|find|generate|render|produce|make|draw|animate)\b'
    r')'
)


def _detect_intent_only_round(round_text: str) -> bool:
    """
    Deterministic detector for the announced-intent-without-action pathology.

    Returns True when a TEXT-ONLY round announces an upcoming action (using
    the exact finite intent-verb vocabulary taught by the system prompt
    doctrine) but the round performed no action at all. This is NOT an open
    NLP heuristic: it matches the closed set of first-person intent openers
    the SAME-RESPONSE EXECUTION MANDATE forbids ending a round on.
    """
    if not round_text:
        return False
    return bool(_INTENT_ANNOUNCEMENT_RE.search(round_text))

# Structural symbol and metadata extraction delegated to lollms_chat_core

class _ArtefactStreamTracker:
    """Tracks the state of an artifact being built, emitting events upon discovering new structural symbols."""
    def __init__(self):
        self.is_inside_artefact = False
        self.current_buffer = ""
        self.last_event_detail = None
        self.last_event_time = 0.0
        self.current_title = None
        self.current_language = None
        self.current_art_type = "code"
        self.seen_symbol_keys: set = set()
        self.is_patch = False

        # ── 🎨 MEANINGFUL PROGRESS TRACKING ──
        # Track the last meaningful structural element reported to avoid spam
        self.last_reported_symbol = None
        self.last_progress_update_time = 0.0
        self.min_progress_interval = 2.0  # Minimum 2 seconds between progress updates

    def reset(self):
        self.is_inside_artefact = False
        self.current_buffer = ""
        self.last_event_detail = None
        self.last_event_time = 0.0
        self.current_title = None
        self.current_language = None
        self.current_art_type = "code"
        self.seen_symbol_keys.clear()
        self.is_patch = False
        self.last_reported_symbol = None
        self.last_progress_update_time = 0.0

    def open(self, title: str, language: Optional[str], art_type: str = "code"):
        self.is_inside_artefact = True
        self.current_title = title
        self.current_language = language
        self.current_art_type = art_type
        self.current_buffer = ""
        self.last_event_detail = None
        self.last_event_time = 0.0
        self.seen_symbol_keys.clear()
        self.last_reported_symbol = None
        self.last_progress_update_time = 0.0

    def feed(self, chunk: str) -> Optional[Dict[str, Any]]:
        """
        Feeds a chunk and returns event metadata if a new boundary is crossed,
        including any newly discovered symbols.

        CRITICAL: Only reports meaningful structural changes (functions, classes, sections).
        Does NOT report line numbers or generic progress to avoid UI spam.
        """
        if not self.is_inside_artefact:
            return None

        self.current_buffer += chunk

        now = _time.time()

        # ── 🛡️ THROTTLE: Minimum 2 seconds between updates ──
        # This prevents flooding the UI with useless progress updates
        if now - self.last_progress_update_time < self.min_progress_interval:
            return None

        symbols = _detect_structural_symbols(self.current_buffer, self.current_language, self.current_art_type)
        new_symbols = []
        for sym in symbols:
            key = f"{sym['symbol_type']}::{sym['symbol_name']}::{sym['line']}"
            if key not in self.seen_symbol_keys:
                self.seen_symbol_keys.add(key)
                new_symbols.append(sym)

        meta = _extract_artefact_meta(self.current_buffer, self.current_language, self.current_art_type)

        # ── 🎯 MEANINGFUL PROGRESS ONLY ──
        # Only report if we have a NEW structural symbol (function, class, section, etc.)
        # Do NOT report line numbers or generic progress
        detail = None

        if new_symbols:
            # We have a new structural element - this is meaningful progress
            latest_new_symbol = new_symbols[-1]
            detail = latest_new_symbol["detail"]

            # Update progress tracking
            self.last_reported_symbol = latest_new_symbol
            self.last_progress_update_time = now

            return {
                "title": self.current_title,
                "art_type": self.current_art_type,
                "language": self.current_language,
                "status": f"Writing {self.current_title}: {detail}",
                "detail": detail,
                "new_symbols": new_symbols,
                "latest_symbol": latest_new_symbol,
                **meta
            }

        # No new symbols - check if we should report periodic progress
        # Only report if enough time has passed AND we have a current section
        current_section = meta.get("current_section")
        if current_section and current_section != self.last_event_detail:
            # The current section changed (we moved to a new function/class)
            # This is meaningful progress
            self.last_event_detail = current_section
            self.last_progress_update_time = now

            return {
                "title": self.current_title,
                "art_type": self.current_art_type,
                "language": self.current_language,
                "status": f"Writing {self.current_title}: {current_section}",
                "detail": current_section,
                "new_symbols": [],
                "latest_symbol": symbols[-1] if symbols else None,
                **meta
            }

        # No meaningful progress to report
        return None

    def close(self):
        self.reset()


def _is_large_base64(v: str) -> bool:
    """Heuristic: a long string composed of base64 alphabet + whitespace."""
    sample = v.replace("\n", "").replace("\r", "").replace(" ", "")
    if len(sample) < 500:
        return False
    return bool(_BASE64_RE.match(sample[:1000]))


# Tool sanitization and preview logic delegated to lollms_chat_core

_TOOL_UI_PREVIEW_WINDOW = 6000
_TOOL_UI_PREVIEW_HALF = _TOOL_UI_PREVIEW_WINDOW // 2


def _build_windowed_output_preview(text: str) -> str:
    """
    Builds a head/tail windowed preview of a tool output for UI display.

    Short outputs pass through unchanged. Long outputs show the head half-window,
    a stripping marker, then the tail half-window — so both the beginning and the
    end of the execution log remain visible without flooding the chat bubble.
    """
    if not isinstance(text, str) or len(text) <= _TOOL_UI_PREVIEW_WINDOW:
        return text if isinstance(text, str) else str(text)
    head = text[:_TOOL_UI_PREVIEW_HALF]
    tail = text[-_TOOL_UI_PREVIEW_HALF:]
    stripped_chars = len(text) - _TOOL_UI_PREVIEW_WINDOW
    return (
        f"{head}\n"
        f"... [UI transcript preview only — {stripped_chars} middle characters "
        f"omitted from THIS visible log. The COMPLETE tool result was already "
        f"delivered to your context; do NOT re-run the tool or emit "
        f"<unlock_file> to re-read it. If you truly need a slice, use "
        f"tool_read_lines/tool_read_chars on a persisted output file.] ...\n"
        f"{tail}"
    )


def _resolve_handle(ref: str, branch_messages: List) -> Optional[Dict[str, str]]:
    parts = ref.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        msg_idx   = int(parts[0])
        block_idx = int(parts[1])
    except ValueError:
        return None

    if msg_idx < 0 or msg_idx >= len(branch_messages):
        return None

    msg = branch_messages[msg_idx]
    
    # Extract code blocks
    blocks = []
    pattern = re.compile(r'```(\w*)\n(.*?)```', re.DOTALL)
    for m in pattern.finditer(getattr(msg, "content", "") or ""):
        blocks.append({
            "language": m.group(1).strip(),
            "content":  m.group(2),
            "raw":      m.group(0),
        })

    if block_idx < 0 or block_idx >= len(blocks):
        return None

    return blocks[block_idx]


def _build_handle_instructions(branch_messages: List) -> str:
    entries = []
    for msg_idx, msg in enumerate(branch_messages):
        blocks = []
        pattern = re.compile(r'```(\w*)\n(.*?)```', re.DOTALL)
        for m in pattern.finditer(getattr(msg, "content", "") or ""):
            blocks.append({
                "language": m.group(1).strip(),
                "content":  m.group(2)
            })
            
        for block_idx, blk in enumerate(blocks):
            lang    = blk["language"] or "text"
            preview = blk["content"].strip().splitlines()[0][:60] if blk["content"].strip() else ""
            entries.append(f"  {msg_idx}:{block_idx}  [{lang}]  {preview}")

    if not entries:
        return ""

    lines = [
        "",
        "=== AVAILABLE HANDLES ===",
        "Instead of rewriting a code block that already exists in the conversation,",
        "you can reference it by handle to create or update an artefact directly.",
        "",
        "Syntax (self-closing tag):",
        '  <use_handle ref="<msg_idx>:<block_idx>" name="filename.ext"',
        '              type="code" language="python"/>',
        "",
        "Available handles in this conversation:",
    ] + entries + [
        "",
        "Example — convert the Python block at position 1:0 into an artefact:",
        '  <use_handle ref="1:0" name="main.py" type="code" language="python"/>',
        "=== END HANDLES ===",
        "",
    ]
    return "\n".join(lines)


# ── StreamState Transactional Observer ─────────────────────────────────────

class _StreamState:
    """
    A high-performance, non-blocking transactional stream parser.
    """
    def __init__(
        self,
        discussion: 'LollmsDiscussion',
        forward_artefact_chunks: bool,
        callback: Optional[Callable],
        ai_message: Any,
        enable_notes: bool = True,
        enable_skills: bool = False,
        enable_inline_widgets: bool = True,
        enable_forms: bool = True,
        auto_activate_artefacts: bool = True,
        enable_artefacts: bool = True,
        enable_in_message_status: bool = True,
        enable_tools: bool = True,
        content_offset: int = 0,
        fast_artefact_replicas: Optional[List[str]] = None,
        processed_tags: Optional[set] = None,
        event_mode: EventMode = EventMode.PROCESSING_TAG_MODE,
        remove_thinking_blocks: bool = True,
        param_types_by_tool: Optional[Dict[str, Dict[str, str]]] = None,
    ):
        self.discussion = discussion
        self.callback = callback
        self.ai_message = ai_message
        # ── 🧩 XML TOOL-CALL TYPE REGISTRY ──
        # `{tool_name: {param_name: declared_type}}`. The fully-XML wire format
        # carries every parameter as text, so declared types must be restored
        # at parse time. Built once per round from the live tool registry.
        self._param_types_by_tool: Dict[str, Dict[str, str]] = dict(param_types_by_tool or {})
        self.enable_artefacts = enable_artefacts
        self.enable_in_message_status = enable_in_message_status
        self.auto_activate = auto_activate_artefacts
        self.content_offset = content_offset
        self.event_mode = event_mode
        self.remove_thinking_blocks = remove_thinking_blocks
        self.enable_tools = enable_tools

        self.enable_notes = enable_notes if enable_artefacts else False
        self.enable_skills = enable_skills if enable_artefacts else False
        self.enable_inline_widgets = enable_inline_widgets if enable_artefacts else False
        self.enable_forms = enable_forms if enable_artefacts else False

        self.tool_trigger = False
        self.tool_json_data = ""
        self.affected_artefacts = []
        self.completed_actions: List[Dict[str, Any]] = []

        # Sparse artefact forwarding tracker
        self.forward_artefact_chunks = forward_artefact_chunks
        self.artefact_tracker = _ArtefactStreamTracker()

        # Track context unlock requests to force continuation round
        self.context_unlock_requested = False
        self.context_unlocked_files: List[str] = []
        self.image_unlock_guidance: List[str] = []
        self._blocked_files_guidance: List[str] = []
        self._empty_files_guidance: List[str] = []
        self.noop_context_unlock = False
        # True when a context-visibility tag (unlock_file/lock_file/hide_file)
        # was dispatched this round. Such a tag sets `_action_dispatched` but
        # produces NO affected artefacts (it mutates visibility, not content),
        # so the "true duplicate artifact" gate must NOT hard-break the turn on
        # it. The context-tag block owns the continuation via
        # `context_unlock_requested`.
        self._context_tag_dispatched = False
        self.processed_tags = processed_tags if processed_tags is not None else set()

        # Orchestrator→Worker delegation payload captured this round.
        self.delegation_payload: Optional[Dict[str, Any]] = None

        # ── 🖼️ GENERATED IMAGE PIXELS (AS-IS VISION ATTACHMENT) ──
        # (title, base64) pairs for images generated via <generate_image>/<edit_image>
        # this round. Pixels live on disk (AS-IS doctrine); these are attached to
        # the next round's vision context directly, without DB persistence.
        self.generated_image_pixels: List[Tuple[str, str]] = []

        # ── 🖼️ UNLOCKED IMAGE PIXELS (USER-ROLE ATTACHMENT) ──
        # (filename, base64) pairs for images unlocked via <unlock_file> this
        # round. Per the USER-role-only media invariant, these pixels are
        # attached to the LAST USER MESSAGE in virtual history — never to the
        # system prompt. The system prompt receives only a textual index→
        # filename annotation (see the unlock-continuation block in chat()).
        self.unlocked_image_pixels: List[Tuple[str, str]] = []

        # ── ONE-ACTION-PER-TURN PROTOCOL ──
        # Ensures generation halts immediately after dispatching a single functional tag.
        self._action_dispatched = False

        # ── PATCH FAILURE TRACKING ──
        # Distinguishes a failed SEARCH/REPLACE patch (which should allow a correction round)
        # from a true duplicate artifact (which should hard-break the loop).
        self._last_dispatch_failed = False
        # Canonical error flag read by ``was_last_dispatch_failed()``. Declared
        # alongside ``_last_dispatch_failed`` because both attributes are written
        # by distinct call sites (see the truncation interceptor, which writes
        # ``_last_dispatch_failed``) but must be observed through a single public
        # query. Keeping them in sync at init guarantees ``was_last_dispatch_failed``
        # never depends on an attribute that may not exist yet.
        self._last_dispatch_had_error = False
        self._last_dispatch_user_message = ""
        self._last_failure_kind: Optional[str] = None

        # ── DONE TAG DETECTION ──
        # Set to True when the LLM emits <done/> to signal explicit task termination.
        self._done_detected = False

        # ── DYNAMIC EFFORT DETECTION ──
        self.next_reasoning_effort: Optional[str] = None

        # ── TOOL-LESS PERSONA REFUSAL STATE ──
        # Set when a <tool> dispatch is refused because this agent tier has
        # no execution capability. The chat loop converts it into a
        # delegation-correction envelope instead of executing anything.
        self._tool_refusal_detected = False

        # Orchestrator→SubAgent <agent> tag payload captured this round.
        self.sub_agent_payload: Optional[Dict[str, Any]] = None

        # ── Generic Secondary Tag Interceptor State ──
        # Handles <skill>, <note>, <lollms_inline>, <lollms_form>, <generate_image>, <edit_image>, etc.
        # These tags don't need the specialized dual-stream artifact tracker, but DO need
        # full body buffering + closing-tag detection + dispatch to _dispatch_closed_tag.
        self._is_accumulating_secondary = False
        self._secondary_buffer = ""
        self._secondary_tag_name = ""      # e.g., "skill", "note"
        self._secondary_closing_tag = ""   # e.g., "</skill>"
        self._secondary_open_tag = ""      # e.g., '<skill title="...">'
        self._secondary_attrs = {}

        # ── PROCESSING BLOCK PARITY LATCH ──
        # True while a <processing> block is open in ai_message.content.
        # Guarantees every </processing> close has exactly one matching open:
        # the entry block sets it, and exactly one owner (dispatcher for
        # context tags, accumulator otherwise) clears it.
        self._processing_block_open = False
        # Heartbeat control for empty/slow artifacts
        self._artefact_heartbeat_thread: Optional[threading.Thread] = None
        self._artefact_heartbeat_stop = threading.Event()
        self._artefact_heartbeat_active = False
        self._artefact_received_content = False

        # Fast artefact replicas (user-provided or default)
        self._fast_artefact_replicas = fast_artefact_replicas if fast_artefact_replicas else _DEFAULT_FAST_REPLICAS

        # ── STREAM PARSER CORE STATE ──
        # Every attribute consumed by feed() / flush_remaining_buffer() must be
        # initialized here. A stream parser that reaches its first chunk with
        # missing state crashes the generation thread (AttributeError) and
        # wedges the turn with no ROUND_END ever emitted.
        self._pending_buffer = ""
        self._in_code_fence = False
        self._code_fence_buffer = ""
        self._code_fence_hold_buffer = ""
        self._in_inline_code = False
        self._is_accumulating_tool = False
        self._tool_buffer = ""
        # ── XML-tag-per-tool Accumulation State (`<tool_NAME>…</tool_NAME>`) ──
        # The model sometimes emits the XML-tag-per-tool form instead of the
        # canonical `<tool>{json}</tool>`. Without a dedicated accumulation
        # state, a block split across many stream chunks leaks its inner body
        # to the UI (each partial chunk is default-forwarded before the closing
        # tag arrives, so a whole-block regex at Default Forwarding never sees
        # the complete block). These attributes buffer the entire block —
        # regardless of chunking — and suppress it verbatim.
        self._is_accumulating_tool_name = False
        self._tool_name_buffer = ""
        self._tool_name_closing = ""
        self._artefact_buffer = ""
        self._in_thought_stream = False
        self._in_think_block = False
        self._think_buffer = ""

    @staticmethod
    def _sanitize_unicode(text: str) -> str:
        """
        Removes invisible Unicode characters that can corrupt XML parsing.

        Strips:
        - Zero-width spaces (U+200B, U+200C, U+200D)
        - Byte order marks (U+FEFF)
        - Directional formatting marks (U+200E, U+200F, U+202A-U+202E)
        - Word joiners (U+2060)
        - Other invisible formatting characters

        These characters are sometimes injected by tokenizers or model artifacts
        and can break functional tag detection, causing malformed XML output.
        """
        if not text:
            return text

        # Remove common invisible Unicode characters
        invisible_chars = [
            '\u200b',  # Zero-width space
            '\u200c',  # Zero-width non-joiner
            '\u200d',  # Zero-width joiner
            '\ufeff',  # Byte order mark / zero-width no-break space
            '\u200e',  # Left-to-right mark
            '\u200f',  # Right-to-left mark
            '\u202a',  # Left-to-right embedding
            '\u202b',  # Right-to-left embedding
            '\u202c',  # Pop directional formatting
            '\u202d',  # Left-to-right override
            '\u202e',  # Right-to-left override
            '\u2060',  # Word joiner
            '\u2061',  # Function application
            '\u2062',  # Invisible times
            '\u2063',  # Invisible separator
            '\u2064',  # Invisible plus
        ]

        for char in invisible_chars:
            text = text.replace(char, '')

        return text

    @staticmethod
    def _opening_tag_is_malformed(buffer: str, tag_start_idx: int) -> bool:
        """
        A functional opening tag must be entirely contained on a single line.
        Returns True when a newline appears before the closing '>', meaning
        the tag can never complete (truncated/multi-line tag). Such content
        must be suppressed as prose, never intercepted.
        """
        end_of_tag_idx = buffer.find(">", tag_start_idx)
        newline_idx = buffer.find("\n", tag_start_idx)
        if end_of_tag_idx != -1 and newline_idx != -1 and newline_idx < end_of_tag_idx:
            return True
        if end_of_tag_idx == -1 and newline_idx != -1:
            return True
        return False

    def _suppress_malformed_tag(self, tag_start_idx: int) -> bool:
        """
        Handles an opening tag that violates the single-line protocol.

        The dead tag fragment (from tag_start_idx up to and including the
        first newline) is a known functional tag start that can never
        complete: it is suppressed instead of leaked into the content
        stream. Any prose after the newline is requeued into the pending
        buffer so normal tag detection resumes on the next chunk.
        """
        text_before = self._pending_buffer[:tag_start_idx]
        if text_before:
            self.ai_message.content += text_before
            _cb(self.callback, text_before, MSG_TYPE.MSG_TYPE_CHUNK)

        newline_idx = self._pending_buffer.find("\n", tag_start_idx)
        if newline_idx == -1:
            self._pending_buffer = ""
        else:
            self._pending_buffer = self._pending_buffer[newline_idx + 1:]
        return True

    def _artefact_target_exists(self, title: str) -> bool:
        """
        Return True if an artefact with ``title`` already exists in the
        discussion store OR as a file on the confined workspace disk.

        Used to label the ``<processing type="artefact" ...>`` opener so the
        calling app can tell a from-scratch CREATE apart from a REPLACE of an
        existing file (as opposed to a PATCH, which is detected separately via
        the SEARCH/REPLACE sentinel).
        """
        if not title:
            return False
        try:
            artefacts = getattr(self.discussion, "artefacts", None)
            if artefacts is not None and artefacts.get(title) is not None:
                return True
        except Exception:
            pass
        try:
            artefacts = getattr(self.discussion, "artefacts", None)
            resolver = getattr(artefacts, "_resolve_confined_path", None)
            if callable(resolver):
                disk_path = resolver(title)
                if disk_path is not None and disk_path.exists() and disk_path.is_file():
                    return True
        except Exception:
            pass
        return False

    def _start_artefact_heartbeat(self):
        """Starts a background thread that emits cheering messages every 15s if no content arrives."""
        if self._artefact_heartbeat_thread is not None:
            return

        self._artefact_heartbeat_stop.clear()
        self._artefact_heartbeat_active = True
        self._artefact_received_content = False

        def _heartbeat_loop():
            interval = 15.0
            while not self._artefact_heartbeat_stop.wait(interval):
                if not self._artefact_received_content:
                    msg = random.choice(_HEARTBEAT_MESSAGES)
                    try:
                        # CRITICAL FIX: Do NOT use was_processed=True here.
                        # That flag causes _inline_relay to silently drop the message.
                        # Use a distinct meta key so the UI can style it if desired.
                        _cb(self.callback, f"\n{msg}\n", MSG_TYPE.MSG_TYPE_CHUNK, {"is_heartbeat": True})
                    except Exception:
                        pass

        self._artefact_heartbeat_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
        self._artefact_heartbeat_thread.start()

    def _stop_artefact_heartbeat(self):
        """Stops the heartbeat thread safely."""
        if self._artefact_heartbeat_thread is not None:
            self._artefact_heartbeat_stop.set()
            if threading.current_thread() != self._artefact_heartbeat_thread:
                self._artefact_heartbeat_thread.join(timeout=1.0)
            self._artefact_heartbeat_thread = None
            self._artefact_heartbeat_active = False

    def feed(self, chunk: str) -> bool:
        if not isinstance(chunk, str) or not chunk:
            return True

        # ── 🧹 UNICODE SANITIZATION (CRITICAL FIX) ──
        # Remove zero-width spaces, directional marks, and other invisible Unicode
        # that can break XML tag detection and cause malformed output.
        # These characters (U+200B, U+200C, U+200D, U+FEFF, etc.) are often injected
        # by tokenizers or model artifacts and can corrupt functional tags.
        chunk = self._sanitize_unicode(chunk)

        # ── ONE-ACTION-PER-TURN: If an action was already dispatched, consume and discard ──
        if self._action_dispatched:
            self._pending_buffer += chunk
            return False

        # CRITICAL FIX: Append to shadow buffer instead of directly to ai_message.content
        self._pending_buffer += chunk

        # ── 🧠 THOUGHT STREAM TRANSITION ──
        # If we were streaming thoughts in tag mode and now receive normal content chunks, close the <think> tag
        if self._in_thought_stream:
            # Check if this incoming chunk is closing the thought or beginning normal content
            self._in_thought_stream = False
            if self.event_mode.has_thought_tags:
                _cb(self.callback, "\n</think>\n", MSG_TYPE.MSG_TYPE_CHUNK)

        # If incoming content already begins with <think> and thought stream was open, strip duplicate
        if self.event_mode.has_thought_tags and self._pending_buffer.startswith("<think>") and "<think>" in self.ai_message.content[-20:]:
            self._pending_buffer = self._pending_buffer[7:]

        # ── 🧹 INLINE <think> TAG HANDLING ACCORDING TO EVENT MODE ──
        # Handle models emitting inline <think>...</think> in their text stream
        if "<think>" in self._pending_buffer and not self._in_think_block and not self._is_accumulating_tool and not self.artefact_tracker.is_inside_artefact and not self._is_accumulating_secondary and not self._in_code_fence:
            idx = self._pending_buffer.find("<think>")
            text_before = self._pending_buffer[:idx]
            if text_before:
                self.ai_message.content += text_before
                _cb(self.callback, text_before, MSG_TYPE.MSG_TYPE_CHUNK)

            self._pending_buffer = self._pending_buffer[idx + 7:]
            self._in_think_block = True
            self._think_buffer = ""

            if self.event_mode.has_thought_tags and not self.event_mode.has_thought_events:
                _cb(self.callback, "<think>\n", MSG_TYPE.MSG_TYPE_CHUNK)
            elif self.event_mode == EventMode.MIXED_MODE:
                _cb(self.callback, "<think>\n", MSG_TYPE.MSG_TYPE_CHUNK)

        if self._in_think_block:
            close_idx = self._pending_buffer.find("</think>")
            if close_idx != -1:
                thought_chunk = self._pending_buffer[:close_idx]
                clean_chunk = re.sub(r'</?think>\n?', '', thought_chunk, flags=re.IGNORECASE)
                self._think_buffer += clean_chunk
                if clean_chunk:
                    self.ai_message.thoughts = (self.ai_message.thoughts or "") + clean_chunk
                    if self.event_mode.has_thought_tags and not self.event_mode.has_thought_events:
                        _cb(self.callback, clean_chunk, MSG_TYPE.MSG_TYPE_CHUNK)
                    elif self.event_mode == EventMode.MIXED_MODE:
                        _cb(self.callback, clean_chunk, MSG_TYPE.MSG_TYPE_CHUNK)
                        _cb(self.callback, clean_chunk, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                    elif self.event_mode.has_thought_events:
                        _cb(self.callback, clean_chunk, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                if self.event_mode.has_thought_tags:
                    _cb(self.callback, "\n</think>\n", MSG_TYPE.MSG_TYPE_CHUNK)
                self._pending_buffer = self._pending_buffer[close_idx + 8:]
                self._in_think_block = False
            else:
                thought_chunk = self._pending_buffer
                clean_chunk = re.sub(r'</?think>\n?', '', thought_chunk, flags=re.IGNORECASE)
                self._think_buffer += clean_chunk
                if clean_chunk:
                    self.ai_message.thoughts = (self.ai_message.thoughts or "") + clean_chunk
                    if self.event_mode.has_thought_tags and not self.event_mode.has_thought_events:
                        _cb(self.callback, clean_chunk, MSG_TYPE.MSG_TYPE_CHUNK)
                    elif self.event_mode == EventMode.MIXED_MODE:
                        _cb(self.callback, clean_chunk, MSG_TYPE.MSG_TYPE_CHUNK)
                        _cb(self.callback, clean_chunk, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                    elif self.event_mode.has_thought_events:
                        _cb(self.callback, clean_chunk, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                self._pending_buffer = ""
                return True

        # ── 🛑 DONE TAG DETECTION (SUPPORTS ALL VARIANTS) ──
        # Detect <done/>, <done>, <end/>, <end>, </end> at the start of a line to signal explicit termination.
        # We strip it from the buffer so it never leaks into the UI or database.
        if not self._is_accumulating_tool and not self.artefact_tracker.is_inside_artefact and not self._is_accumulating_secondary and not self._in_code_fence:
            done_match = re.search(r'</*\s*(?:done|end)\s*/?\s*>', self._pending_buffer, re.IGNORECASE)
            if done_match:
                _dbg("[StreamState] Termination tag (<done/> or <end/>) detected. Halting generation.")
                self._done_detected = True
                self._pending_buffer = re.sub(r'</*\s*(?:done|end)\s*/?\s*>', '', self._pending_buffer, flags=re.IGNORECASE)
                return False

        # ── 🛑 ANTI-MIMICRY: Prevent LLM from generating <processing> blocks ──
        # The <processing> tag is strictly system-generated. If the LLM attempts to
        # output it, we halt generation immediately to prevent log hallucination.
        # STRICT: Only trigger if the tag starts at the beginning of a line (ignoring whitespace).
        if not self._is_accumulating_tool and not self.artefact_tracker.is_inside_artefact and not self._is_accumulating_secondary and not self._in_code_fence:
            proc_match = re.search(r'(?m)^\s*<processing', self._pending_buffer, re.IGNORECASE)
            if proc_match:
                ASCIIColors.warning("[StreamState] LLM attempted to generate a <processing> block. Halting generation.")
                self._pending_buffer = re.sub(r'(?m)^\s*<processing[^>]*>', '', self._pending_buffer, flags=re.IGNORECASE)
                return False

        # ── 🛡️ MARKDOWN CODE FENCE & INLINE CODE PROTECTION ──
        # Track ``` and ` to prevent intercepting functional tags inside documentation or tables.
        if not self._is_accumulating_tool and not self.artefact_tracker.is_inside_artefact and not self._is_accumulating_secondary:
            # Handle triple backticks (```...```)
            if "```" in self._pending_buffer:
                self._code_fence_buffer += self._pending_buffer
                self._pending_buffer = ""

                while "```" in self._code_fence_buffer:
                    idx = self._code_fence_buffer.find("```")
                    before = self._code_fence_buffer[:idx]
                    self._code_fence_buffer = self._code_fence_buffer[idx+3:]

                    if not self._in_code_fence:
                        self._in_code_fence = True
                        self.ai_message.content += before + "```"
                        _cb(self.callback, before + "```", MSG_TYPE.MSG_TYPE_CHUNK)
                    else:
                        self._in_code_fence = False
                        # Emit the hold buffer as verbatim text (it was inside a properly closed fence)
                        if self._code_fence_hold_buffer:
                            self.ai_message.content += self._code_fence_hold_buffer
                            _cb(self.callback, self._code_fence_hold_buffer, MSG_TYPE.MSG_TYPE_CHUNK)
                            self._code_fence_hold_buffer = ""
                        # Also emit content before the closing fence (handles single-chunk case)
                        if before:
                            self.ai_message.content += before
                            _cb(self.callback, before, MSG_TYPE.MSG_TYPE_CHUNK)
                        self.ai_message.content += "```"
                        _cb(self.callback, "```", MSG_TYPE.MSG_TYPE_CHUNK)

                if self._in_code_fence:
                    # Still inside fence — buffer remaining content instead of emitting.
                    # This lets us distinguish closed fences (emit as text) from unclosed
                    # fences (re-process through tag detection at flush time).
                    self._code_fence_hold_buffer += self._code_fence_buffer
                    self._code_fence_buffer = ""
                    return True
                else:
                    self._pending_buffer = self._code_fence_buffer
                    self._code_fence_buffer = ""

            elif self._in_code_fence:
                # Buffer content while inside code fence instead of emitting immediately.
                # This allows us to properly handle functional tags:
                # - If the fence is closed (``` found), emit everything as verbatim text.
                # - If the fence is never closed (flush), re-process through tag detection.
                self._code_fence_hold_buffer += self._pending_buffer
                self._pending_buffer = ""
                return True

            # Handle single backticks (`...`) - CRITICAL FIX for streaming tables
            # We must buffer text when a backtick is opened to prevent the tag parser
            # from intercepting functional tags that appear inside inline code spans.
            elif "`" in self._pending_buffer:
                if self._in_inline_code:
                    # We are inside an inline code span from a previous chunk, looking for the closing backtick
                    idx = self._pending_buffer.find("`")
                    if idx != -1:
                        # Closing backtick found
                        self._in_inline_code = False
                        inline_content = self._pending_buffer[:idx]
                        self.ai_message.content += inline_content + "`"
                        _cb(self.callback, inline_content + "`", MSG_TYPE.MSG_TYPE_CHUNK)
                        self._pending_buffer = self._pending_buffer[idx+1:]
                    else:
                        # Check for newline:
                        # If the LLM moves to a new line without closing the inline code, 
                        # it was a stray backtick (e.g., inside HTML body). Break out to avoid lockout.
                        newline_idx = self._pending_buffer.find("\n")
                        if newline_idx != -1 and self._in_inline_code:
                            self._in_inline_code = False
                            # Emit verbatim up to and including the newline to reset state cleanly
                            self.ai_message.content += self._pending_buffer
                            _cb(self.callback, self._pending_buffer, MSG_TYPE.MSG_TYPE_CHUNK)
                            self._pending_buffer = ""
                        else:
                            # Still inside, emit verbatim
                            self.ai_message.content += self._pending_buffer
                            _cb(self.callback, self._pending_buffer, MSG_TYPE.MSG_TYPE_CHUNK)
                            self._pending_buffer = ""
                        return True
                else:
                    # Not currently in inline code, look for an opening backtick
                    idx = self._pending_buffer.find("`")
                    before = self._pending_buffer[:idx]
                    remainder = self._pending_buffer[idx+1:]

                    # Check if the closing backtick is in the remainder of the current chunk
                    closing_idx = remainder.find("`")
                    if closing_idx != -1:
                        # Complete inline code span in a single chunk
                        inline_content = remainder[:closing_idx]
                        self.ai_message.content += before + "`" + inline_content + "`"
                        _cb(self.callback, before + "`" + inline_content + "`", MSG_TYPE.MSG_TYPE_CHUNK)
                        self._pending_buffer = remainder[closing_idx+1:]
                    else:
                        # Opening backtick found, but no closing backtick in this chunk.
                        # IMPORTANT FIX: Only enter state if no newline exists between the backtick and the end of the chunk.
                        # If there's a newline, it means the backtick is a stray character (e.g., raw HTML),
                        # not an inline code span. Emit verbatim and DO NOT enter _in_inline_code state.
                        newline_idx = remainder.find("\n")
                        if newline_idx != -1:
                            # Stray backtick followed by a newline. Emit verbatim, do not enter code state.
                            self.ai_message.content += before + "`" + remainder
                            _cb(self.callback, before + "`" + remainder, MSG_TYPE.MSG_TYPE_CHUNK)
                            self._pending_buffer = ""
                        else:
                            # Genuine inline code span starting. Enter inline code mode.
                            self._in_inline_code = True
                            self.ai_message.content += before + "`"
                            _cb(self.callback, before + "`", MSG_TYPE.MSG_TYPE_CHUNK)
                            self._pending_buffer = remainder
                        return True

            elif self._in_inline_code:
                # We are inside an inline code span from a previous chunk, looking for the closing backtick
                idx = self._pending_buffer.find("`")
                if idx != -1:
                    self._in_inline_code = False
                    inline_content = self._pending_buffer[:idx]
                    self.ai_message.content += inline_content + "`"
                    _cb(self.callback, inline_content + "`", MSG_TYPE.MSG_TYPE_CHUNK)
                    self._pending_buffer = self._pending_buffer[idx+1:]
                else:
                    # Check for newline: if the LLM moves to a new line without
                    # closing the inline code, it was a stray backtick. Break out
                    # to avoid permanent lockout that bypasses functional tags.
                    newline_idx = self._pending_buffer.find("\n")
                    if newline_idx != -1:
                        self._in_inline_code = False
                        # Emit verbatim up to and including the newline, then let
                        # the rest of the buffer flow to tag detection logic.
                        self.ai_message.content += self._pending_buffer
                        _cb(self.callback, self._pending_buffer, MSG_TYPE.MSG_TYPE_CHUNK)
                        self._pending_buffer = ""
                    else:
                        # Still inside, emit verbatim
                        self.ai_message.content += self._pending_buffer
                        _cb(self.callback, self._pending_buffer, MSG_TYPE.MSG_TYPE_CHUNK)
                        self._pending_buffer = ""
                        return True

        # ── Tool Accumulation & Interception ──
        if self._is_accumulating_tool:
            # Use regex to be tolerant of whitespace or slight malformations in the closing tag (e.g., </tool >)
            close_match = re.search(r'</tool>\s*', self._pending_buffer, re.IGNORECASE)
            if close_match:
                end_idx = close_match.start()
                end_len = len(close_match.group(0))

                full_tool_call = self._tool_buffer + self._pending_buffer[:end_idx + end_len]
                # ── 🧩 XML OPENING TAG / BODY SPLIT ──
                # The canonical grammar carries the tool name in the opener's
                # `name` attribute (`<tool name="…">`), so the opener must be
                # preserved and handed to the dispatcher verbatim. Splitting via
                # the shared codec keeps the stream parser and the offline
                # parsers byte-identical.
                opening_tag, json_body = split_tool_tag(full_tool_call)

                self._is_accumulating_tool = False
                self._tool_buffer = ""

                # Keep any text after the tool call in the pending buffer
                self._pending_buffer = self._pending_buffer[end_idx + end_len:]

                # ── ONE-ACTION-PER-TURN: Halt generation immediately after dispatch ──
                self._dispatch_closed_tag("tool", opening_tag, json_body, full_tool_call)
                self._action_dispatched = True
                return False
            else:
                self._tool_buffer += self._pending_buffer
                self._pending_buffer = ""
            return True

        # ── XML-tag-per-tool Accumulation (<tool_NAME>…</tool_NAME>) ──
        # Buffers the ENTIRE XML-tag-per-tool block until its matching closing
        # tag arrives, then discards it wholesale. This is what prevents the
        # inner `<code>` body from leaking when the block is split across
        # chunks — the whole block stays parked in `_tool_name_buffer` and never
        # reaches Default Forwarding. It is NOT the canonical dispatch shape for
        # `_StreamState` (a parallel path may dispatch it), so we suppress and
        # continue WITHOUT setting `_action_dispatched` (surrounding prose must
        # keep streaming to the UI).
        if self._is_accumulating_tool_name:
            self._tool_name_buffer += self._pending_buffer
            self._pending_buffer = ""

            close_match = re.search(
                re.escape(self._tool_name_closing), self._tool_name_buffer, re.IGNORECASE
            )
            if close_match:
                remaining = self._tool_name_buffer[close_match.end():]
                self._is_accumulating_tool_name = False
                self._tool_name_buffer = ""
                self._tool_name_closing = ""
                if remaining.strip():
                    # Re-process any trailing prose that followed the block.
                    self._pending_buffer = remaining
                    return self.feed(self._pending_buffer)
                return True
            return True

        # ── Tag Detection (Buffering) ──
        last_open_think = self._pending_buffer.rfind("<think")
        last_close_think = self._pending_buffer.rfind("```")
        is_inside_thoughts = (last_open_think != -1) and (last_open_think > last_close_think)

        # ── ⚡ DYNAMIC EFFORT INTERCEPTION (<effort level="..."/>) ──
        if not is_inside_thoughts and not self._is_accumulating_tool and not self.artefact_tracker.is_inside_artefact and not self._is_accumulating_secondary and not self._in_code_fence:
            effort_match = re.search(r'(?m)^\s*(?!`)(?!.*\|)<effort\b([^>]*)(?:/>|>.*?</effort>)', self._pending_buffer, re.IGNORECASE | re.DOTALL)
            if effort_match:
                tag_start_idx = effort_match.start()
                tag_full = effort_match.group(0)
                attrs_part = effort_match.group(1)

                lvl_match = re.search(r'(?:level|value)=["\']([^"\']+)["\']', attrs_part, re.IGNORECASE)
                effort_level = lvl_match.group(1).lower().strip() if lvl_match else "medium"
                self.next_reasoning_effort = effort_level
                _dbg(f"[StreamState] Intercepted <effort> tag: level='{effort_level}'. Will apply on next round.")

                text_before = self._pending_buffer[:tag_start_idx]
                if text_before:
                    self.ai_message.content += text_before
                    _cb(self.callback, text_before, MSG_TYPE.MSG_TYPE_CHUNK)

                self._pending_buffer = self._pending_buffer[tag_start_idx + len(tag_full):]

                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    effort_notice = f'\n<!-- effort:{effort_level} -->\n'
                    self.ai_message.content += effort_notice
                    _cb(self.callback, effort_notice, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                if self.event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                    _cb(self.callback, "", MSG_TYPE.MSG_TYPE_INFO, {"type": "effort_change", "level": effort_level})

                return True

        # ── 🛡️ INLINE TAG QUARANTINE (CRITICAL FIX) ──
        # If a functional tag appears in the buffer but is NOT at the absolute start
        # of a line (ignoring whitespace), it is conversational prose and MUST NOT
        # be intercepted. The tag and its surrounding prose MUST pass through
        # VERBATIM to the UI/DB — the parser must NOT consume or strip ANY part of
        # the tag (not even the opening `<artifact` prefix), because doing so
        # corrupts the user-visible text and breaks code-fence/inline demos.
        #
        # Implementation contract:
        #   • When EVERY functional-tag prefix in the buffer is either absent or
        #     occurs strictly inline (not at line start), we simply SKIP all
        #     further interception and fall through to the default forwarding
        #     path, which emits the raw text (including the full tag) unchanged.
        #   • When a functional-tag prefix IS found at line start, we do NOT
        #     intervene here — normal tag interception handles it downstream.
        #
        # This replaces a previous "flush + consume the prefix" strategy that
        # split the tag (leaving ` name="..." >body` without the opener) and
        # destroyed the message text.
        if not is_inside_thoughts and not self._is_accumulating_tool and not self.artefact_tracker.is_inside_artefact and not self._is_accumulating_secondary and not self._in_code_fence:
            inline_tag_found = False
            line_start_tag_found = False
            for tag_prefix in ("<artifact", "<artefact", "<tool", "<note", "<skill", "<toolset", "<scratchpad", "<lollms_form", "<generate_image", "<edit_image", "<generate_video", "<edit_video", "<generate_music", "<edit_music", "<synthesize_speech", "<unlock_file", "<lock_file", "<hide_file"):
                idx = self._pending_buffer.find(tag_prefix)
                if idx == -1:
                    continue
                # Check if it's at the absolute start of a line
                is_at_line_start = True
                i = idx - 1
                while i >= 0 and self._pending_buffer[i] != '\n':
                    if not self._pending_buffer[i].isspace():
                        is_at_line_start = False
                        break
                    i -= 1
                if is_at_line_start:
                    line_start_tag_found = True
                else:
                    inline_tag_found = True

            # If any inline occurrence exists AND no line-start occurrence exists,
            # skip ALL interception: the whole buffer is conversational prose that
            # must be forwarded verbatim (including the full functional tag text).
            # If a line-start occurrence exists, let normal interception handle it.
            #
            # 🛑 TOOL-TAG EXCEPTION (LEAK FIX): `<tool>` is NEVER prose. A `<tool>`
            # embedded mid-line (`Let me try: <tool>{...}</tool>`) is still a real
            # tool call — the model just failed to put it on its own line. If we
            # forwarded the buffer verbatim, the raw `<tool>{...}</tool>` JSON would
            # leak into the visible chat. We therefore EXCLUDE `<tool>` from the
            # inline-quarantine skip: when an inline `<tool` is present, fall
            # through so the tool-accumulation path below buffers it.
            _has_inline_tool = "<tool" in self._pending_buffer.lower()
            if inline_tag_found and not line_start_tag_found and not _has_inline_tool:
                # Forward the ENTIRE pending buffer verbatim and clear it.
                self.ai_message.content += self._pending_buffer
                _cb(self.callback, self._pending_buffer, MSG_TYPE.MSG_TYPE_CHUNK)
                self._pending_buffer = ""
                return True

        # ── Handle <artifact> Streaming (State-Driven Dual-Stream) ──
        # CRITICAL: While inside a markdown code fence, artifact detection MUST
        # NOT run. Otherwise an `<artifact …>` demo shown inside ```xml … ``` is
        # intercepted as a live functional tag (the fence buffer's `elif`
        # catch is what should own this chunk). The guard below makes the
        # blocker structural, not order-dependent.
        if not is_inside_thoughts and not self._in_code_fence:
            # State 1: We are already inside an artifact (tracker is active)
            if self.artefact_tracker.is_inside_artefact:
                # Track if we received actual content (for heartbeat suppression)
                if self._pending_buffer.strip():
                    self._artefact_received_content = True

                self._artefact_buffer += self._pending_buffer
                self._pending_buffer = "" # Consume the buffer into the artifact

                # Check if the closing tag arrived (robust string search).
                # Models sometimes emit a MALFORMED close that omits the trailing
                # `>` (e.g. `</artifact` followed by a newline / `<!-- status...`
                # / `</processing>`). A strict `</artifact>` search then never
                # matches, the latch stays open, and the trailing processing
                # metadata (`<!-- status:finished -->`, `</processing>`) is
                # swallowed as artifact body content — the reported leak.
                # Accept the bare token as a close ONLY when the character after
                # it is NOT a tag-name/`>` continuation (so a still-streaming
                # partial tag whose `>` arrives in the next chunk is not closed
                # prematurely).
                lower_buffer = self._artefact_buffer.lower()
                close_idx = -1
                close_len = 0
                for token in ("</artifact>", "</artefact>"):
                    idx = lower_buffer.find(token)
                    if idx != -1 and (close_idx == -1 or idx < close_idx):
                        close_idx = idx
                        close_len = len(token)
                if close_idx == -1:
                    for token in ("</artifact", "</artefact"):
                        idx = lower_buffer.find(token)
                        while idx != -1:
                            after = idx + len(token)
                            nxt = lower_buffer[after:after + 1]
                            # The bare token is a genuine MALFORMED close only
                            # when followed by a real, non-tag-name character
                            # (newline, whitespace, `<`, `!`, etc.). An empty
                            # `nxt` means the buffer currently ends right at
                            # the token — it may still be streaming (`>` in
                            # the next chunk) so do NOT close yet. A tag-name
                            # char means a longer tag name (e.g.
                            # `</artifacts>`) — also skip.
                            if not nxt:
                                idx = lower_buffer.find(token, idx + 1)
                                continue
                            if nxt.isalnum() or nxt in ("-", "_", ":", "."):
                                idx = lower_buffer.find(token, idx + 1)
                                continue
                            if nxt in (">", "/"):
                                # Well-formed / near-formed close missed above.
                                idx = lower_buffer.find(token, idx + 1)
                                continue
                            close_idx = idx
                            close_len = len(token)
                            break
                        if close_idx != -1:
                            break

                if close_idx != -1:
                    self._stop_artefact_heartbeat()
                    self.artefact_tracker.close()
                    self._in_code_fence = False
                    self._code_fence_buffer = ""
                    self._code_fence_hold_buffer = ""
                    self._in_inline_code = False

                    # Extract the full artifact block cleanly
                    # Find the opening tag first
                    open_idx = lower_buffer.find("<artifact")
                    if open_idx == -1:
                        open_idx = lower_buffer.find("<artefact")

                    end_of_open_tag = self._artefact_buffer.find(">", open_idx)
                    opening_tag = self._artefact_buffer[open_idx:end_of_open_tag+1]
                    body_content = self._artefact_buffer[end_of_open_tag+1:close_idx]
                    closing_tag = self._artefact_buffer[close_idx:close_idx+close_len]
                    full_match_text = opening_tag + body_content + closing_tag

                    # Always dispatch the real body content to create the artifact.
                    if full_match_text not in self.processed_tags:
                        self.processed_tags.add(full_match_text)
                        self._dispatch_closed_tag(
                            "artifact", 
                            opening_tag, 
                            body_content.strip(), 
                            full_match_text
                        )
                    else:
                        ASCIIColors.warning("[StreamState] Duplicate artifact tag detected. Skipping dispatch.")
                        if "<<<<<<< SEARCH" in self._artefact_buffer:
                            self._last_dispatch_failed = True
                        self._action_dispatched = True
                        return False

                    # Close the processing block cleanly with status metadata INSIDE the block.
                    # Guarded by `_processing_block_open`: the artifact dispatcher may
                    # have ALREADY emitted its own close (e.g. the redundant-rewrite
                    # rejection path). Emitting a second `</processing>` produces the
                    # double-close leak observed in the transcript.
                    if self._processing_block_open and self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                        # The model often emits a MALFORMED artefact close (`</artifact`
                        # without `>` — or `</artefact`) instead of the processing
                        # block's real close. That fragment leaked into the streamed
                        # body and got appended to `ai_message.content`, so the
                        # persisted history showed `...</artifact\n</processing>`.
                        # Strip any dangling malformed artefact-close fragment (and the
                        # transient status line) from the tail before emitting the
                        # well-formed processing close, so the stored content is clean.
                        self.ai_message.content = _strip_dangling_artefact_close(self.ai_message.content)
                        proc_close_tag = '\n<!-- status:finished -->\n</processing>\n'
                        self.ai_message.content += proc_close_tag
                        _cb(self.callback, proc_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        self._processing_block_open = False

                    # Keep any text that came after the closing tag
                    self._pending_buffer = self._artefact_buffer[close_idx+len(closing_tag):]
                    self._artefact_buffer = ""

                    # ── ONE-ACTION-PER-TURN: Halt generation immediately ──
                    self._action_dispatched = True
                    return False
                else:
                    # Dynamic detection if patch sentinels arrive in chunk stream
                    if not getattr(self.artefact_tracker, "is_patch", False):
                        if (
                            "<<<<<<< SEARCH" in self._artefact_buffer
                            or bool(re.search(r'^\s*<{5,10}\s*SEARCH\b', self._artefact_buffer, re.MULTILINE | re.IGNORECASE))
                        ):
                            self.artefact_tracker.is_patch = True
                            if self.event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START, {
                                    "title": self.artefact_tracker.current_title,
                                    "art_type": self.artefact_tracker.current_art_type,
                                    "language": self.artefact_tracker.current_language,
                                    "is_patch": True,
                                    "operation": "patch",
                                    "stream_complete": False
                                })
                            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                                # Signal patch mode via metadata only — never inject visible text
                                # into the streamed block (would corrupt the rendered diff).
                                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_CHUNK, {
                                    "was_processed": True,
                                    "event_type": "artifact_mode_switch",
                                    "artifact_title": self.artefact_tracker.current_title,
                                    "is_patch": True,
                                    "operation": "patch"
                                })

                    # Stream whole generated content directly into ai_message.content within processing block
                    self.ai_message.content += chunk

                    event_meta = self.artefact_tracker.feed(chunk)
                    if event_meta:
                        new_symbols = event_meta.get("new_symbols", [])
                        if new_symbols:
                            for sym in new_symbols:
                                if self.event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                                    _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACT_SYMBOL_DETECTED, {
                                        "title": self.artefact_tracker.current_title,
                                        "art_type": self.artefact_tracker.current_art_type,
                                        "language": self.artefact_tracker.current_language,
                                        "symbol": sym,
                                        "symbol_type": sym.get("symbol_type"),
                                        "symbol_name": sym.get("symbol_name"),
                                        "line": sym.get("line"),
                                        "detail": sym.get("detail"),
                                        "signature": sym.get("signature"),
                                    })

                                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                                    # ── 🎨 USER-FRIENDLY SYMBOL REPORTING ──
                                    # Report structural elements in a clean, readable format
                                    sym_type = sym.get("symbol_type", "element")
                                    sym_name = sym.get("symbol_name", "unknown")

                                    # Create user-friendly descriptions
                                    if sym_type == "class":
                                        sym_line = f"  📦 Class: {sym_name}\n"
                                    elif sym_type == "function":
                                        sym_line = f"  ⚙️ Function: {sym_name}()\n"
                                    elif sym_type == "async_function":
                                        sym_line = f"  ⚡ Async Function: {sym_name}()\n"
                                    elif sym_type == "method":
                                        sym_line = f"  🔧 Method: {sym_name}()\n"
                                    elif sym_type == "major_section":
                                        sym_line = f"  📑 Section: {sym_name}\n"
                                    elif sym_type == "section":
                                        sym_line = f"  📄 Subsection: {sym_name}\n"
                                    elif sym_type == "react_component":
                                        sym_line = f"  ⚛️ Component: <{sym_name} />\n"
                                    elif sym_type == "react_hook":
                                        sym_line = f"  🪝 Hook: {sym_name}()\n"
                                    else:
                                        sym_line = f"  • {sym['detail']}\n"

                                    self.ai_message.content += sym_line
                                    _cb(self.callback, sym_line, MSG_TYPE.MSG_TYPE_CHUNK, {
                                        "was_processed": True,
                                        "event_type": "symbol_detected",
                                        "symbol": sym
                                    })
                        else:
                            # No new symbols, but we have a status update (section change)
                            if self.event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START, {
                                    **event_meta,
                                    "stream_complete": False
                                })
                            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                                detail = event_meta.get("detail")
                                if detail and not detail.startswith("Line "):
                                    status_tag = f'{event_meta["status"]}\n'
                                    self.ai_message.content += status_tag
                                    _cb(self.callback, status_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                        if self.forward_artefact_chunks and self.event_mode.has_callbacks:
                            _cb(self.callback, chunk, MSG_TYPE.MSG_TYPE_ARTEFACT_CHUNK, event_meta)
                    else:
                        _cb(self.callback, chunk, MSG_TYPE.MSG_TYPE_CHUNK, {
                            "was_processed": True,
                            "live_artifact_chunk": True,
                            "artifact_title": self.artefact_tracker.current_title,
                            "artifact_lang": self.artefact_tracker.current_language,
                            "is_patch": getattr(self.artefact_tracker, "is_patch", False)
                        })

                return True

            # State 2: We are not inside an artifact, check if we are entering one
            else:
                # Look for the start of an artifact tag (case-insensitive)
                # STRICT WHITELIST: Only match if the tag starts at the absolute beginning of a line (ignoring whitespace).
                # CRITICAL FIX: Exclude lines that start with markdown table/code characters (` or |)
                # to prevent intercepting documentation examples as live functional tags.
                lower_buffer = self._pending_buffer.lower()
                # The negative lookahead (?!`) ensures the tag is not immediately preceded by a backtick.
                # The (?!.*\|) ensures the line is not part of a markdown table (no pipe character after the tag).
                open_match = re.search(r'(?m)^\s*(?!`)(?!.*\|)(?<![\w\[])<(?:artifact|artefact)', lower_buffer)
                open_idx = open_match.start() if open_match else -1

                if open_idx != -1:
                    tag_start_idx = open_idx

                    if self._opening_tag_is_malformed(self._pending_buffer, tag_start_idx):
                        return self._suppress_malformed_tag(tag_start_idx)

                    # Check if we have the full opening tag
                    end_of_tag_idx = self._pending_buffer.find(">", tag_start_idx)
                    if end_of_tag_idx != -1:
                        # We have the full opening tag!
                        attrs_str = self._pending_buffer[tag_start_idx:end_of_tag_idx+1]
                        title = "artifact"
                        lang = None
                        attrs = {}
                        for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                            attrs[m.group(1).lower()] = m.group(2)
                        m_title = re.search(r'(?:name|title)=["\']([^"\']*)["\']', attrs_str, re.IGNORECASE)
                        if m_title: title = m_title.group(1)
                        m_lang = re.search(r'language=["\']([^"\']*)["\']', attrs_str, re.IGNORECASE)
                        if m_lang: lang = m_lang.group(1)

                        atype = attrs.get("type", "code").lower()
                        self.artefact_tracker.open(title, lang, atype)

                        # Forward the text BEFORE the tag to the UI and save it
                        text_before_tag = self._pending_buffer[:tag_start_idx]
                        if text_before_tag:
                            self.ai_message.content += text_before_tag
                            _cb(self.callback, text_before_tag, MSG_TYPE.MSG_TYPE_CHUNK)

                        # Start the artifact buffer with the opening tag
                        self._artefact_buffer = attrs_str

                        # Determine the type-specific opening message
                        opening_status = _ARTEFACT_TYPE_MESSAGES.get(atype, "✨ Starting artifact...")

                        # Check if the remaining content already contains the patch marker
                        remaining_content = self._pending_buffer[end_of_tag_idx+1:]
                        is_patch_start = "<<<<<<< SEARCH" in remaining_content
                        # Does an artefact (or a confined disk file) with this
                        # title already exist? Drives whether a full-body emit
                        # is a from-scratch CREATE or an overwrite of an existing
                        # file — the calling app uses this to distinguish
                        # patch/edit vs write-from-scratch.
                        target_exists = self._artefact_target_exists(title)
                        if is_patch_start:
                            operation_type = "patch"
                        elif target_exists:
                            operation_type = "replace"
                        else:
                            operation_type = "create"
                        _artefact_meta = {
                            "title": title,
                            "artifact_type": atype,
                            "language": lang,
                            "operation": operation_type,
                            "is_patch": is_patch_start,
                            "target_exists": target_exists,
                        }

                        if self.event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START, {
                                "title": title,
                                "art_type": atype,
                                "language": lang,
                                "is_patch": is_patch_start,
                                "operation": operation_type,
                                "target_exists": target_exists,
                                "stream_complete": False,
                                "line_count": 0,
                                "size_chars": 0,
                                "current_section": None,
                                "sections": []
                            })

                        if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            proc_tag = (
                                f'\n<processing type="artefact" title="{title}" '
                                f'artifact_type="{atype}" language="{lang or ""}" '
                                f'operation="{operation_type}" '
                                f'is_patch="{str(is_patch_start).lower()}" '
                                f'target_exists="{str(target_exists).lower()}">\n'
                            )
                            self.ai_message.content += proc_tag
                            self._processing_block_open = True
                            _cb(self.callback, proc_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True, **_artefact_meta})

                        # Start the heartbeat in case the artifact body is slow/empty
                        self._start_artefact_heartbeat()

                        if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            status_line = f'{opening_status} (operation: {operation_type})\n'
                            self.ai_message.content += status_line
                            _cb(self.callback, status_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True, **_artefact_meta})

                        # Check if the closing tag also arrived in this same chunk
                        remaining_content = self._pending_buffer[end_of_tag_idx+1:]
                        close_idx = remaining_content.lower().find("</artifact>")
                        if close_idx == -1:
                            close_idx = remaining_content.lower().find("</artefact>")

                        if close_idx != -1:
                            self._stop_artefact_heartbeat()
                            self.artefact_tracker.close()
                            self._in_code_fence = False
                            self._code_fence_buffer = ""
                            self._code_fence_hold_buffer = ""
                            self._in_inline_code = False

                            # Extract the body cleanly
                            body_content = remaining_content[:close_idx]
                            closing_tag = remaining_content[close_idx:close_idx+len("</artifact>")]
                            full_match_text = attrs_str + body_content + closing_tag

                            # Always dispatch the real body content to create the artifact.
                            if full_match_text not in self.processed_tags:
                                self.processed_tags.add(full_match_text)
                                self._dispatch_closed_tag(
                                    "artifact", 
                                    attrs_str, 
                                    body_content.strip(), 
                                    full_match_text
                                )
                            else:
                                ASCIIColors.warning("[StreamState] Duplicate artifact tag detected (inline). Skipping dispatch.")
                                if "<<<<<<< SEARCH" in body_content:
                                    self._last_dispatch_failed = True
                                self._action_dispatched = True
                                return False

                            # Close the processing block cleanly with status metadata.
                            # Guarded by `_processing_block_open` (see State 1): the
                            # dispatcher may have already closed the block on failure.
                            if self._processing_block_open and self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                                proc_close_tag = f'\n</processing>\n'
                                status_comment = f'<!-- status:finished -->\n'
                                self.ai_message.content += proc_close_tag + status_comment
                                _cb(self.callback, proc_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                _cb(self.callback, status_comment, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                self._processing_block_open = False

                            self._artefact_buffer = ""
                            # Keep any text after the closing tag in the pending buffer
                            self._pending_buffer = remaining_content[close_idx+len(closing_tag):]

                            # ── ONE-ACTION-PER-TURN: Halt generation immediately ──
                            self._action_dispatched = True
                            return False
                        else:
                            # We are inside the artifact, waiting for the rest.
                            self._artefact_buffer += remaining_content
                            self._pending_buffer = ""

                        return True
                    else:
                        # Partial tag detected (e.g., "<art"). 
                        # Forward text before the partial tag to the UI and save it.
                        text_before_partial = self._pending_buffer[:tag_start_idx]
                        if text_before_partial:
                            self.ai_message.content += text_before_partial
                            _cb(self.callback, text_before_partial, MSG_TYPE.MSG_TYPE_CHUNK)

                        # Hold the partial tag in the pending buffer for the next chunk
                        self._pending_buffer = self._pending_buffer[tag_start_idx:]
                        return True

        # ── Handle <tool> Streaming ──
        # CRITICAL: Skip when inside a code fence so tool-tag examples in
        # ```…``` blocks are preserved verbatim, never dispatched.
        if not is_inside_thoughts and not self._in_code_fence:
            # STRICT WHITELIST: Only match if the <tool> tag starts at the absolute beginning of a line (ignoring whitespace).
            # CRITICAL FIX: Exclude lines that start with markdown table/code characters (` or |)
            # Canonical opener is `<tool name="…">`; the legacy bare `<tool>` is
            # still matched so pre-migration transcripts and any model that
            # omits the attribute keep working.
            open_tool_match = re.search(
                r'(?m)^\s*(?!`)(?!.*\|)<tool\b[^>]*>', self._pending_buffer, re.IGNORECASE
            )
            if open_tool_match:
                tag_start_idx = open_tool_match.start()
                matched_opener = open_tool_match.group(0)

                # Forward text before the tool tag to the UI and save it
                text_before_tag = self._pending_buffer[:tag_start_idx]
                if text_before_tag:
                    self.ai_message.content += text_before_tag
                    _cb(self.callback, text_before_tag, MSG_TYPE.MSG_TYPE_CHUNK)

                # ── SELF-CLOSING CALL (`<tool name="…"/>`) ──
                # A parameterless call has no body, so entering accumulation
                # would park the buffer forever waiting for a `</tool>` that
                # never arrives and swallow all subsequent prose. Dispatch it
                # immediately with an empty body instead.
                if matched_opener.rstrip().endswith("/>"):
                    self._pending_buffer = self._pending_buffer[open_tool_match.end():]
                    self._dispatch_closed_tag("tool", matched_opener, "", matched_opener)
                    self._action_dispatched = True
                    return False

                self._is_accumulating_tool = True
                self._tool_buffer = self._pending_buffer[tag_start_idx:]
                self._pending_buffer = ""

                # ── COMPLETE-IN-ONE-CHUNK SHORT CIRCUIT ──
                # The closing tag may already be present in the same chunk
                # (buffered providers, non-streaming bindings, or a model that
                # emits the whole block atomically). Without this check the call
                # stays parked until the NEXT feed() or the end-of-stream flush,
                # which stalls the turn and loses the dispatch entirely when no
                # further chunk arrives.
                close_match = re.search(r'</tool\s*>', self._tool_buffer, re.IGNORECASE)
                if close_match:
                    full_tool_call = self._tool_buffer[:close_match.end()]
                    remaining = self._tool_buffer[close_match.end():]
                    opening_tag, json_body = split_tool_tag(full_tool_call)

                    self._is_accumulating_tool = False
                    self._tool_buffer = ""
                    self._pending_buffer = remaining

                    # CRITICAL FIX: Do NOT emit a <processing> block here.
                    # The ChatMixin will handle the execution UI block once the
                    # tool call is parsed. Emitting it here causes a
                    # duplicate/empty processing block in the UI.
                    self._dispatch_closed_tag("tool", opening_tag, json_body, full_tool_call)
                    self._action_dispatched = True
                    return False

                return True

        # ── 🧠 MEMORY TAG INTERCEPTION (CRITICAL FIX) ──
        # Memory tags (<mem_new>, <mem_search>, etc.) must be intercepted HERE
        # and processed silently WITHOUT triggering tool execution or processing blocks.
        # They are infrastructure tags that operate on the memory system directly.
        if not is_inside_thoughts and not self._is_accumulating_tool and not self.artefact_tracker.is_inside_artefact and not self._is_accumulating_secondary and not self._in_code_fence:
            lower_buffer = self._pending_buffer.lower()
            memory_tag_entered = False
            memory_search_triggered = False
            memory_search_query = None
            memory_search_level = None

            for mem_tag_prefix in ("<mem_new", "<mem_update", "<mem_tag", "<mem_load", "<mem_delete", "<mem_search", "<mem_rel"):
                # Match self-closing or paired tags at line start
                pattern = r'(?m)^\s*(?!`)(?!.*\|)' + re.escape(mem_tag_prefix)
                open_match = re.search(pattern, lower_buffer)
                if open_match:
                    open_idx = open_match.start()
                    if self._opening_tag_is_malformed(self._pending_buffer, open_idx):
                        return self._suppress_malformed_tag(open_idx)
                    end_of_tag_idx = self._pending_buffer.find(">", open_idx)

                    if end_of_tag_idx != -1:
                        tag_start_idx = open_idx
                        opening_tag = self._pending_buffer[tag_start_idx:end_of_tag_idx+1]

                        # Check if this is a self-closing tag (ends with />)
                        is_self_closing = opening_tag.rstrip().endswith("/>")

                        if is_self_closing:
                            # Self-closing tag: process immediately
                            text_before_tag = self._pending_buffer[:tag_start_idx]
                            if text_before_tag:
                                self.ai_message.content += text_before_tag
                                _cb(self.callback, text_before_tag, MSG_TYPE.MSG_TYPE_CHUNK)

                            # Extract search parameters if this is a mem_search tag
                            if mem_tag_prefix == "<mem_search":
                                query_match = re.search(r'query=["\']([^"\']+)["\']', opening_tag)
                                level_match = re.search(r'level=["\'](\d+)["\']', opening_tag)
                                if query_match:
                                    memory_search_query = query_match.group(1)
                                    memory_search_level = int(level_match.group(1)) if level_match else None
                                    memory_search_triggered = True
                                    ASCIIColors.info(f"[StreamState] Memory search triggered: query='{memory_search_query}', level={memory_search_level}")

                            # Process the memory tag silently (no UI feedback)
                            # The tag will be stripped from the final content by _process_memory_tags
                            self._pending_buffer = self._pending_buffer[end_of_tag_idx+1:]
                            memory_tag_entered = True
                            break
                        else:
                            # Paired tag: accumulate until closing tag
                            tag_name_match = re.match(r'<(\w+)', opening_tag)
                            if tag_name_match:
                                tag_name = tag_name_match.group(1).lower()
                                closing_tag = f"</{tag_name}>"

                                # Check if closing tag is already in buffer
                                close_idx = self._pending_buffer.lower().find(closing_tag.lower(), end_of_tag_idx)

                                if close_idx != -1:
                                    # Complete tag in buffer: process immediately
                                    text_before_tag = self._pending_buffer[:tag_start_idx]
                                    if text_before_tag:
                                        self.ai_message.content += text_before_tag
                                        _cb(self.callback, text_before_tag, MSG_TYPE.MSG_TYPE_CHUNK)

                                    # Extract full tag including closing
                                    close_end_idx = close_idx + len(closing_tag)
                                    full_tag = self._pending_buffer[tag_start_idx:close_end_idx]

                                    # Process silently (memory tags are stripped later)
                                    self._pending_buffer = self._pending_buffer[close_end_idx:]
                                    memory_tag_entered = True
                                    break
                                else:
                                    # Incomplete tag: buffer it
                                    text_before_tag = self._pending_buffer[:tag_start_idx]
                                    if text_before_tag:
                                        self.ai_message.content += text_before_tag
                                        _cb(self.callback, text_before_tag, MSG_TYPE.MSG_TYPE_CHUNK)

                                    # Keep the partial tag in pending buffer for next chunk
                                    self._pending_buffer = self._pending_buffer[tag_start_idx:]
                                    return True
                    else:
                        # Partial tag detected: buffer it
                        text_before_partial = self._pending_buffer[:open_idx]
                        if text_before_partial:
                            self.ai_message.content += text_before_partial
                            _cb(self.callback, text_before_partial, MSG_TYPE.MSG_TYPE_CHUNK)
                        self._pending_buffer = self._pending_buffer[open_idx:]
                        return True

            if memory_tag_entered:
                # If a memory search was triggered, we need to execute it NOW and inject results
                if memory_search_triggered and memory_search_query:
                    # Store the search request for the ChatMixin to process
                    if not hasattr(self.discussion, '_pending_memory_searches'):
                        object.__setattr__(self.discussion, '_pending_memory_searches', [])
                    self.discussion._pending_memory_searches.append({
                        "query": memory_search_query,
                        "level": memory_search_level
                    })
                    # Mark that an action was dispatched to trigger a continuation round
                    self._action_dispatched = True
                    return False  # Halt generation to process the search

                return True

        # ── Handle <unlock_file>, <lock_file>, <hide_file> Streaming ──
        # These tags must be intercepted here BEFORE the generic secondary tag interceptor
        # so they can be routed to the specific context visibility handler in _dispatch_closed_tag.
        if not is_inside_thoughts and not self._is_accumulating_secondary:
            lower_buffer = self._pending_buffer.lower()
            context_tag_entered = False
            for tag_prefix in ("<unlock_file", "<lock_file", "<hide_file"):
                pattern = r'(?m)^\s*(?!`)(?!.*\|)' + re.escape(tag_prefix)
                open_match = re.search(pattern, lower_buffer)
                if open_match:
                    open_idx = open_match.start()
                    tag_start_idx = lower_buffer.find(tag_prefix, open_idx)
                    if tag_start_idx == -1:
                        tag_start_idx = open_idx
                    if self._opening_tag_is_malformed(self._pending_buffer, tag_start_idx):
                        return self._suppress_malformed_tag(tag_start_idx)
                    end_of_tag_idx = self._pending_buffer.find(">", tag_start_idx)
                    if end_of_tag_idx != -1:
                        opening_tag = self._pending_buffer[tag_start_idx:end_of_tag_idx+1]
                        tag_name_match = re.match(r'<(\w+)', opening_tag)
                        if tag_name_match:
                            # RAW name: the closing-tag lookahead below must match
                            # EXACTLY what the stream emits (an alias like
                            # </generate_speech> would never match a canonicalised
                            # </synthesize_speech>). Canonicalisation happens at
                            # dispatch time only.
                            self._secondary_tag_name = tag_name_match.group(1).lower()
                            self._secondary_closing_tag = f"</{self._secondary_tag_name}>"
                            self._secondary_open_tag = opening_tag
                            self._is_accumulating_secondary = True

                            text_before_tag = self._pending_buffer[:tag_start_idx]
                            if text_before_tag:
                                self.ai_message.content += text_before_tag
                                _cb(self.callback, text_before_tag, MSG_TYPE.MSG_TYPE_CHUNK)

                            self._secondary_buffer = opening_tag
                            self._pending_buffer = self._pending_buffer[end_of_tag_idx+1:]
                            context_tag_entered = True
                            break
                    else:
                        text_before_partial = self._pending_buffer[:tag_start_idx]
                        if text_before_partial:
                            self.ai_message.content += text_before_partial
                            _cb(self.callback, text_before_partial, MSG_TYPE.MSG_TYPE_CHUNK)
                        self._pending_buffer = self._pending_buffer[tag_start_idx:]
                        return True

            if context_tag_entered:
                return True

        # ── Handle Context Tag Body Accumulation & Closing ──
        # CRITICAL FIX: This block must run if we are accumulating a context tag.
        # It uses the same logic as the generic secondary tag accumulator but is placed
        # here to ensure it catches the closing tag immediately.
        if self._is_accumulating_secondary and self._secondary_tag_name in ("unlock_file", "lock_file", "hide_file"):
            self._secondary_buffer += self._pending_buffer
            self._pending_buffer = ""

            close_match = re.search(re.escape(self._secondary_closing_tag), self._secondary_buffer, re.IGNORECASE)
            # lollms_form: the model may emit an HTML-ESCAPED closer
            # ("&lt;/lollms_form&gt;"). If the literal closer is absent, also
            # accept the escaped spelling so the block still closes cleanly.
            if close_match is None and self._secondary_tag_name == "lollms_form":
                _esc_closer = self._secondary_closing_tag.replace("<", "&lt;").replace(">", "&gt;")
                close_match = re.search(re.escape(_esc_closer), self._secondary_buffer, re.IGNORECASE)
                if close_match is not None:
                    self._secondary_buffer = (
                        self._secondary_buffer[:close_match.start()]
                        + self._secondary_closing_tag
                        + self._secondary_buffer[close_match.end():]
                    )
                    close_match = re.search(re.escape(self._secondary_closing_tag), self._secondary_buffer, re.IGNORECASE)
            if close_match:
                close_idx = close_match.start()
                close_len = close_match.end() - close_match.start()
                
                body_content = self._secondary_buffer[len(self._secondary_open_tag):close_idx]
                closing_tag = self._secondary_buffer[close_idx:close_idx+close_len]
                full_match_text = self._secondary_open_tag + body_content + closing_tag

                self._is_accumulating_secondary = False

                if full_match_text not in self.processed_tags:
                    self.processed_tags.add(full_match_text)
                    self._dispatch_closed_tag(
                        self._secondary_tag_name,
                        self._secondary_open_tag,
                        body_content.strip(),
                        full_match_text
                    )

                if self._secondary_tag_name not in ("unlock_file", "lock_file", "hide_file", "agent", "generate_image", "edit_image", "generate_video", "edit_video", "generate_music", "edit_music", "synthesize_speech", "generate_speech", "edit_speech", "lollms_form", "lollms_inline"):
                        if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            proc_close_tag = f'\n<!-- status:finished -->\n</processing>\n'
                            self.ai_message.content += proc_close_tag
                            _cb(self.callback, proc_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        self._processing_block_open = False

                remaining_text = self._secondary_buffer[close_idx + close_len:]

                self._secondary_tag_name = ""
                self._secondary_closing_tag = ""
                self._secondary_open_tag = ""
                self._secondary_buffer = ""
                self._secondary_attrs = {}

                if remaining_text.strip():
                    self._pending_buffer = remaining_text

                self._action_dispatched = True
                return False
            else:
                pass
            return True

        # ── Generic Secondary Tag Interception (<skill>, <note>, <lollms_inline>, etc.) ──
        if not is_inside_thoughts and not self._is_accumulating_secondary:
            lower_buffer = self._pending_buffer.lower()
            secondary_entered = False
            for tag_prefix in ("<agent", "<delegate", "<skill", "<toolset", "<note", "<scratchpad", "<lollms_form", "<generate_image", "<edit_image", "<generate_video", "<edit_video", "<generate_music", "<edit_music", "<synthesize_speech", "<generate_speech", "<edit_speech"):
                pattern = r'(?m)^\s*(?!`)(?!.*\|)' + re.escape(tag_prefix)
                open_match = re.search(pattern, lower_buffer)
                if open_match:
                    tag_start_idx = lower_buffer.find(tag_prefix, open_match.start())
                    if tag_start_idx == -1:
                        tag_start_idx = open_match.start()
                    if self._opening_tag_is_malformed(self._pending_buffer, tag_start_idx):
                        return self._suppress_malformed_tag(tag_start_idx)
                    end_of_tag_idx = self._pending_buffer.find(">", tag_start_idx)
                    if end_of_tag_idx != -1:
                        opening_tag = self._pending_buffer[tag_start_idx:end_of_tag_idx+1]

                        # The model is prompted to emit the form tag HTML-ESCAPED
                        # ("&lt;lollms_form ...&gt;"). Normalize an escaped opener to
                        # the canonical literal "<lollms_form ...>" BEFORE extracting
                        # the tag name, otherwise re.match(r'<(\w+)') fails on the
                        # leading "&" and the form is never captured (it leaks as
                        # raw escaped text). Only lollms_form uses the escaped
                        # spelling; other tags are matched literally.
                        _tag_name_match = re.match(r'<(\w+)', opening_tag)
                        if _tag_name_match is None and opening_tag.startswith("&lt;"):
                            _norm_open = opening_tag.replace("&lt;", "<").replace("&gt;", ">")
                            _tag_name_match = re.match(r'<(\w+)', _norm_open)
                            if _tag_name_match is not None and _tag_name_match.group(1).lower() == "lollms_form":
                                opening_tag = _norm_open
                        tag_name_match = _tag_name_match
                        if tag_name_match:
                            self._secondary_tag_name = tag_name_match.group(1).lower()
                            self._secondary_closing_tag = f"</{self._secondary_tag_name}>"
                            self._secondary_open_tag = opening_tag
                            self._is_accumulating_secondary = True

                            # Parse attributes for streaming metadata
                            attrs = {}
                            for m_attr in re.finditer(r'(\w+)=["\']([^"\']*)["\']', opening_tag):
                                attrs[m_attr.group(1).lower()] = m_attr.group(2)
                            self._secondary_attrs = attrs

                            text_before_tag = self._pending_buffer[:tag_start_idx]
                            if text_before_tag:
                                self.ai_message.content += text_before_tag
                                _cb(self.callback, text_before_tag, MSG_TYPE.MSG_TYPE_CHUNK)

                            self._secondary_buffer = opening_tag
                            self._pending_buffer = ""

                            tag_name = self._secondary_tag_name
                            if tag_name != "agent" and self._secondary_tag_name not in _NO_PROCESSING_BLOCK_TAGS:
                                proc_type = self._secondary_tag_name
                                title_val = attrs.get("title") or attrs.get("name") or self._secondary_tag_name.capitalize()

                                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                                    proc_open = f'\n<processing type="{proc_type}" title="{title_val}">\n'
                                    self.ai_message.content += proc_open
                                    self._processing_block_open = True
                                    _cb(self.callback, proc_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                                    status_msg = _ARTEFACT_TYPE_MESSAGES.get(self._secondary_tag_name, f"✨ Processing {self._secondary_tag_name}...")
                                    status_line = f'{status_msg}\n'
                                    self.ai_message.content += status_line
                                    _cb(self.callback, status_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                                tag_info = _SECONDARY_TAG_MAP.get(f"<{self._secondary_tag_name}")
                                if tag_info and self.event_mode.has_callbacks:
                                    open_evt = tag_info[0]
                                    _cb(self.callback, "", MSG_TYPE.MSG_TYPE_INFO, {
                                        "type": open_evt,
                                        "title": title_val,
                                        "category": attrs.get("category", ""),
                                        "description": attrs.get("description", "")
                                    })

                            secondary_entered = True
                            break
                    else:
                        text_before_partial = self._pending_buffer[:tag_start_idx]
                        if text_before_partial:
                            self.ai_message.content += text_before_partial
                            _cb(self.callback, text_before_partial, MSG_TYPE.MSG_TYPE_CHUNK)
                        self._pending_buffer = self._pending_buffer[tag_start_idx:]
                        return True

            if secondary_entered:
                return True

        # ── Handle Secondary Tag Body Accumulation & Closing ──
        if self._is_accumulating_secondary:
            chunk_delta = self._pending_buffer
            self._secondary_buffer += self._pending_buffer
            self._pending_buffer = ""

            close_match = re.search(re.escape(self._secondary_closing_tag), self._secondary_buffer, re.IGNORECASE)
            # lollms_form: the model may emit an HTML-ESCAPED closer
            # ("&lt;/lollms_form&gt;"). If the literal closer is absent, also
            # accept the escaped spelling so the block still closes cleanly.
            if close_match is None and self._secondary_tag_name == "lollms_form":
                _esc_closer = self._secondary_closing_tag.replace("<", "&lt;").replace(">", "&gt;")
                close_match = re.search(re.escape(_esc_closer), self._secondary_buffer, re.IGNORECASE)
                if close_match is not None:
                    self._secondary_buffer = (
                        self._secondary_buffer[:close_match.start()]
                        + self._secondary_closing_tag
                        + self._secondary_buffer[close_match.end():]
                    )
                    close_match = re.search(re.escape(self._secondary_closing_tag), self._secondary_buffer, re.IGNORECASE)
            if close_match:
                close_idx = close_match.start()
                close_len = close_match.end() - close_match.start()

                body_content = self._secondary_buffer[len(self._secondary_open_tag):close_idx]
                closing_tag = self._secondary_buffer[close_idx:close_idx+close_len]
                full_match_text = self._secondary_open_tag + body_content + closing_tag

                self._is_accumulating_secondary = False

                # Emit final *_DONE stream event
                sec_attrs = getattr(self, '_secondary_attrs', {}) or {}
                title_val = sec_attrs.get("title") or sec_attrs.get("name") or self._secondary_tag_name
                tag_info = _SECONDARY_TAG_MAP.get(f"<{self._secondary_tag_name}")
                if tag_info and self.event_mode.has_callbacks:
                    done_msg_type = tag_info[2]
                    _cb(self.callback, body_content.strip(), done_msg_type, {
                        "title": title_val,
                        "content": body_content.strip(),
                        "category": sec_attrs.get("category", ""),
                        "description": sec_attrs.get("description", ""),
                        "attrs": sec_attrs
                    })

                # Dispatch to _dispatch_closed_tag for processing
                if full_match_text not in self.processed_tags:
                    self.processed_tags.add(full_match_text)
                    self._dispatch_closed_tag(
                        self._secondary_tag_name,
                        self._secondary_open_tag,
                        body_content.strip(),
                        full_match_text
                    )

                if self._processing_block_open:
                    if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                        proc_close_tag = f'\n<!-- status:finished -->\n</processing>\n'
                        self.ai_message.content += proc_close_tag
                        _cb(self.callback, proc_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False

                remaining_text = self._secondary_buffer[close_idx + close_len:]

                self._secondary_tag_name = ""
                self._secondary_closing_tag = ""
                self._secondary_open_tag = ""
                self._secondary_buffer = ""
                self._secondary_attrs = {}

                if remaining_text.strip():
                    self._pending_buffer = remaining_text

                self._action_dispatched = True
                return False
            else:
                # Emit live *_CHUNK stream events as content arrives
                sec_attrs = getattr(self, '_secondary_attrs', {}) or {}
                title_val = sec_attrs.get("title") or sec_attrs.get("name") or self._secondary_tag_name
                tag_info = _SECONDARY_TAG_MAP.get(f"<{self._secondary_tag_name}")
                if tag_info and chunk_delta and self.event_mode.has_callbacks:
                    chunk_msg_type = tag_info[1]
                    _cb(self.callback, chunk_delta, chunk_msg_type, {
                        "title": title_val,
                        "chunk": chunk_delta,
                        "category": sec_attrs.get("category", ""),
                        "description": sec_attrs.get("description", "")
                    })
            return True


        # ── 🛡️ STRAY CLOSING TAG SUPPRESSION ──
        # If the LLM emits a closing artifact tag when we are not inside an artifact,
        # it is a stray tag and must be suppressed to prevent leaking to the UI.
        if not self.artefact_tracker.is_inside_artefact and not self._is_accumulating_tool and not self._is_accumulating_secondary and not self._in_code_fence:
            stray_close_match = re.search(r'</(?:artifact|artefact)>', self._pending_buffer, re.IGNORECASE)
            if stray_close_match:
                # Remove the stray closing tag from the buffer
                self._pending_buffer = self._pending_buffer[:stray_close_match.start()] + self._pending_buffer[stray_close_match.end():]
                # Continue processing the rest of the buffer
                return self.feed(self._pending_buffer)

        # ── XML-tag-per-tool Detection (`<tool_NAME ...>`) ──
        # When a complete XML-tag-per-tool opening tag is present at line start
        # (and outside a code fence — fenced documentation must pass through
        # verbatim), enter accumulation so the whole block is buffered and
        # suppressed. Guarded exactly like the `<tool>` handler so artifacts,
        # secondary tags, and code fences retain ownership of their content.
        if (
            not self._in_code_fence
            and not self._is_accumulating_tool
            and not self._is_accumulating_secondary
            and not self.artefact_tracker.is_inside_artefact
        ):
            tn_open_match = re.search(
                r'(?m)^[ \t]*<(tool_[a-z0-9_]+)\b[^>]*>',
                self._pending_buffer,
                re.IGNORECASE,
            )
            if tn_open_match:
                tn_tag_name = tn_open_match.group(1)
                tn_opening_tag = tn_open_match.group(0)
                text_before_tn = self._pending_buffer[:tn_open_match.start()]
                if text_before_tn.strip():
                    self.ai_message.content += text_before_tn
                    _cb(self.callback, text_before_tn, MSG_TYPE.MSG_TYPE_CHUNK)

                # ── SELF-CLOSING TAG (<tool_NAME ... />) ──
                # A self-closing tag has no body and no closing tag, so entering
                # accumulation would swallow ALL subsequent prose (it would wait
                # forever for a `</tool_NAME>` that never arrives). Suppress just
                # this tag and re-process the remainder immediately.
                if tn_opening_tag.rstrip().endswith("/>"):
                    remaining = self._pending_buffer[tn_open_match.end():]
                    self._pending_buffer = ""
                    if remaining.strip():
                        return self.feed(remaining)
                    return True

                self._is_accumulating_tool_name = True
                self._tool_name_closing = f"</{tn_tag_name}>"
                self._tool_name_buffer = self._pending_buffer[tn_open_match.start():]
                self._pending_buffer = ""

                # The closing tag may already be present in the same chunk.
                close_match = re.search(
                    re.escape(self._tool_name_closing), self._tool_name_buffer, re.IGNORECASE
                )
                if close_match:
                    remaining = self._tool_name_buffer[close_match.end():]
                    self._is_accumulating_tool_name = False
                    self._tool_name_buffer = ""
                    self._tool_name_closing = ""
                    if remaining.strip():
                        self._pending_buffer = remaining
                        return self.feed(self._pending_buffer)
                return True

        # ── Default Forwarding ──
        # Robust partial tag detection: Check if the buffer ends with a prefix of any known tag.
        # This prevents raw XML from leaking when the LLM streams tokens with trailing spaces or partial attributes.
        def _ends_with_partial_tag(buffer: str) -> int:
            """Returns the start index of the partial tag if found, else -1."""
            # Include memory tags in the check so they don't leak as partial tags.
            # CRITICAL: Closing tags (</artifact>, </artefact>, </tool>, ...) MUST be
            # included — a closing tag that streams as `</artifact` + `>` across two
            # chunks would otherwise leak `</artifact` verbatim into the UI before
            # the complete `>` arrives, producing exactly the trailing artefact-tag
            # leak this parser gate exists to prevent.
            tags_to_check = [
                "<artifact", "<artefact", "<tool", "<think", "<note", "<skill", "<toolset", "<scratchpad", 
                "<generate_image", "<edit_image", "<generate_video", "<edit_video",
                "<generate_image", "<edit_image", "<generate_video", "<edit_video", "<generate_music", "<edit_music", "<synthesize_speech", "<generate_speech", "<edit_speech", "<lollms_form", "<unlock_file", "<lock_file", "<hide_file",
                "<mem_new", "<mem_update", "<mem_tag", "<mem_load", "<mem_delete", "<mem_search",
                "</artifact", "</artefact", "</tool", "</note", "</skill", "</toolset", "</scratchpad",
                "</lollms_form", "</lollms_inline", "</generate_image", "</edit_image", "</generate_video", "</edit_video", "</generate_music", "</edit_music", "</synthesize_speech", "</generate_speech", "</edit_speech",
                "</edit_video", "</generate_music", "</edit_music", "</synthesize_speech",
                "</unlock_file", "</lock_file", "</hide_file",
                "</mem_new", "</mem_update", "</mem_tag", "</mem_load", "</mem_delete", "</mem_search", "</mem_rel",
            ]

            # Helper to check if the start of the line is valid for a tag
            def _is_at_line_start(buf: str, idx: int) -> bool:
                if idx == 0:
                    return True
                # Walk backwards from idx to the previous newline. All chars must be whitespace.
                i = idx - 1
                while i >= 0 and buf[i] != '\n':
                    if not buf[i].isspace():
                        return False
                    i -= 1
                return True

            for tag in tags_to_check:
                # Check if the buffer ends with a STRICT prefix of the tag (e.g., "<art", "<to")
                for i in range(1, len(tag)):
                    if buffer.endswith(tag[:i]):
                        start_idx = len(buffer) - i
                        if _is_at_line_start(buffer, start_idx):
                            return start_idx
                        # If not at start of line, it's not a functional tag. Ignore.

            # Fallback: Check for partial tags with trailing spaces or partial attribute names
            for tag in tags_to_check:
                idx = buffer.rfind(tag)
                if idx != -1 and ">" not in buffer[idx:]:
                    if _is_at_line_start(buffer, idx):
                        return idx
                    # If not at start of line, ignore.

            return -1

        partial_idx = _ends_with_partial_tag(self._pending_buffer)
        if partial_idx != -1:
            # Forward text before the partial tag to the UI and save it
            text_before_partial = self._pending_buffer[:partial_idx]
            if text_before_partial:
                self.ai_message.content += text_before_partial
                _cb(self.callback, text_before_partial, MSG_TYPE.MSG_TYPE_CHUNK)

            # Hold the partial tag in the pending buffer for the next chunk
            self._pending_buffer = self._pending_buffer[partial_idx:]
            return True

        # ── 🛡️ FINAL ARTEFACT-FAMILY TAG SUPPRESSION ──
        # Defense-in-depth: an artifact-family opening/closing tag that reached
        # default forwarding without the artifact tracker being active means it
        # will never be dispatched (it is a stray emission). Strip it from the
        # buffer BEFORE it is flushed into ai_message.content, so raw artifact
        # XML can never leak into the UI stream / persisted message.
        #
        # IMPORTANT: The trailing `(?:/>|>)?$` allows stripping INCOMPLETE
        # fragments (e.g. `</artifact` with no `>`) that reach this far — they
        # can never be dispatched and must not surface in the chat transcript.
        safe_buffer = re.sub(
            r'(?is)<(?:artifact|artefact)\b[^>]*?(?:/>|>)?$',
            '',
            self._pending_buffer,
        )
        safe_buffer = re.sub(
            r'(?is)<(?:artifact|artefact)\b[^>]*?(?:/>|>)',
            '',
            safe_buffer,
        )
        safe_buffer = re.sub(
            r'(?is)</(?:artifact|artefact)\b[^>]*?(?:>)?$',
            '',
            safe_buffer,
        )
        safe_buffer = re.sub(
            r'(?is)</(?:artifact|artefact)>',
            '',
            safe_buffer,
        )
        # ── 🛡️ PARTIAL CLOSING TAG AT LINE START ──
        # The model sometimes truncates the closing artifact tag to `</artifact`
        # (missing the `>`). When that fragment sits on its OWN line (followed by
        # a newline or end-of-buffer), it can never complete and MUST be stripped
        # before default forwarding — otherwise it leaks verbatim into the chat
        # transcript (the `</artifact` leak observed after successful dispatches).
        # The `^` anchor + `$` line-end anchor ensure we ONLY strip fragments that
        # occupy an entire line, never legitimate inline documentation.
        safe_buffer = re.sub(
            r'(?im)^[ \t]*</(?:artifact|artefact)\b[^>]*[ \t]*$',
            '',
            safe_buffer,
        )
        # ── 🛡️ RAW <tool_NAME> XML TAG SUPPRESSION (LEAK FIX) ──
        # The model sometimes emits the XML-tag-per-tool form
        # `<tool_execute_python_code>...</tool_execute_python_code>` (optionally
        # wrapping a `<code>` body). _StreamState.feed() has no dispatch handler
        # for this shape, so without this scrub it reaches Default Forwarding and
        # leaks verbatim into the visible chat while the tool still runs (yielding
        # the "raw XML text + green COMPLETE card" artifact seen in the UI).
        # Strip the full block, then any orphan/self-closing tags left behind.
        # The generic `<tool>` scrub is NOT duplicated here — that shape is owned
        # by the tool-accumulation path above.
        safe_buffer = re.sub(
            r'(?is)<(tool_[a-z0-9_]+)\b[^>]*>.*?</\1\s*>',
            '',
            safe_buffer,
        )
        safe_buffer = re.sub(
            r'(?is)</?tool_[a-z0-9_]+\b[^>]*/?>',
            '',
            safe_buffer,
        )
        if safe_buffer != self._pending_buffer:
            ASCIIColors.warning(
                "[StreamState] Suppressed stray artifact-family tag that reached "
                "default forwarding without an active tracker."
            )
        if safe_buffer:
            self.ai_message.content += safe_buffer
            _cb(self.callback, safe_buffer, MSG_TYPE.MSG_TYPE_CHUNK)
        self._pending_buffer = ""
        return True
    
    
    def _note_informational_step(self) -> None:
        """Records an informational step that legitimizes a subsequent scratchpad write.

        DESIGN NOTE — the streak is a *budget*, not a verdict.
        A streak reset to 0 means "one scratchpad write is now permitted".
        After that write, the streak returns to 1 and the NEXT scratchpad
        write (with no further informational step) is gated. This is the
        intended two-writes-need-a-step doctrine: it prevents a model from
        burning the whole round budget rewriting the same planning file.

        The historical pathology — "agent permanently stuck on scratchpad
        after the first write" — was NOT caused by the streak itself. It was
        caused by the *artifact-tag* entry point (`<artifact type="scratchpad">`)
        bypassing the streak gate that the dedicated `<scratchpad>` tag
        enforced, so the two dispatchers disagreed on what was lawful and the
        model oscillated between them, each attempt being rejected by one
        path or the other. See the unified gate in `_dispatch_closed_tag`
        (`_scratchpad_guard`), which now runs for BOTH tag shapes.
        """
        object.__setattr__(self.discussion, "_scratchpad_write_streak", 0)
        # Clearing the last-write fingerprint alongside the streak is what
        # makes an informational step a full reset: the byte-identical
        # duplicate check (`_is_identical_scratchpad_retry`) must NOT fire
        # against a write that was subsequently legitimised by a tool call /
        # context change, otherwise a legitimate "re-apply the same plan after
        # inspecting a file" round is falsely rejected as a hallucinated
        # duplicate. State is reset as one unit: streak AND fingerprint.
        object.__setattr__(self.discussion, "_last_scratchpad_write", None)

    def _close_processing_block_if_open(self, status: str = "failure") -> str:
        """Return the closing sequence for an OPEN ``<processing>`` block, else ''.

        Failure paths used to append ``<!-- status:failure -->\\n</processing>``
        unconditionally, which emitted an ORPHAN closing tag whenever no opener
        had been written (a tag captured without the feed() pre-open emission,
        e.g. a pre-dispatch failure such as "no TTS engine"). Clients then show
        a stray ``</processing>`` in the transcript. This helper guarantees the
        closer is emitted only when a block is genuinely open.
        """
        if self._processing_block_open:
            return f"<!-- status:{status} -->\n</processing>\n"
        content = getattr(self.ai_message, "content", "") or ""
        opens = len(_PROCESSING_OPEN_RE.findall(content))
        closes = content.lower().count("</processing>")
        if opens > closes:
            return f"<!-- status:{status} -->\n</processing>\n"
        return ""

    def _ensure_processing_block_open(
        self,
        tag_type: str,
        title: str,
        extra_attrs: str = "",
    ) -> bool:
        """Guarantees a `<processing>` block is open AND carries visible content.

        Single-owner contract: the dispatcher is authoritative for the block
        lifecycle. Some code paths reach `_dispatch_closed_tag` WITHOUT the
        normal `feed()` State-2 pre-open emission — specifically:
          • `flush_remaining_buffer()` truncated-artifact recovery
          • `flush_remaining_buffer()` parked-artifact recovery
          • Any future direct dispatch path added by a caller

        Without this guard, those paths create artefacts / execute tools /
        save notes with NO `<processing>` block in the transcript — the action
        happens "under the radar" and the user has no visual indication.

        VISIBILITY GUARANTEE (fixes "processing tags not showing at start of
        discussion"): the block MUST contain at least one status line. An
        empty `<processing></processing>` block is collapsed/hidden by most
        markdown renderers, which is exactly the observed symptom when the
        first artifact of a discussion is short and reaches the flush path.

        STRUCTURED EVENT PARITY: in `FULL_CALLBACK_MODE` / `MIXED_MODE` the
        block is NOT written into `ai_msg.content` (by design — those modes
        render from structured events). The flush path previously emitted
        NEITHER the block NOR the structured events, so FULL_CALLBACK_MODE
        apps saw nothing. We now emit the matching *_START event so those
        apps get the same signal the streaming path already provides.

        Returns True when the block was newly opened (so the caller knows the
        block was NOT already open at entry). Returns False when a block was
        already open (the caller's existing close logic owns it).
        """
        if self._processing_block_open:
            return False

        is_tag_mode = self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE)
        is_callback_mode = self.event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE)

        # ── STRUCTURED EVENT PARITY (FULL_CALLBACK_MODE / MIXED_MODE) ──
        # Emit the matching *_START event so callback-only apps receive the
        # same signal the streaming path already provides. This is the fix
        # for "processing tags not showing" in FULL_CALLBACK_MODE.
        if is_callback_mode and not self.event_mode.is_silent:
            _status_event_map = {
                "artefact": MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START,
                "artifact": MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START,
                "tool": MSG_TYPE.MSG_TYPE_TOOL_START,
            }
            _start_event = _status_event_map.get(tag_type)
            if _start_event is not None:
                _event_meta: Dict[str, Any] = {"title": title}
                if tag_type in ("artefact", "artifact"):
                    _lang_match = re.search(r'language="([^"]*)"', extra_attrs or "")
                    _event_meta["art_type"] = "artefact"
                    _event_meta["language"] = _lang_match.group(1) if _lang_match else None
                    _event_meta["stream_complete"] = False
                _cb(self.callback, "", _start_event, _event_meta)

        if not is_tag_mode:
            # Non-processing-tag modes render status via structured events only;
            # the content latch is irrelevant there.
            return False

        attrs_part = f" {extra_attrs}" if extra_attrs else ""
        proc_open = f'\n<processing type="{tag_type}" title="{title}"{attrs_part}>\n'

        # ── VISIBILITY GUARANTEE: never emit an empty block ──
        # A bare `<processing></processing>` pair is collapsed by markdown
        # renderers and appears as "nothing" in the UI. Emit a type-specific
        # status line so the block is always visibly rendered, even when the
        # downstream dispatcher adds no further content (fast replicas, empty
        # bodies, truncated streams).
        _status_line = _ARTEFACT_TYPE_MESSAGES.get(tag_type, f"✨ Processing {tag_type}...")
        proc_body = f"{_status_line}\n"

        self.ai_message.content += proc_open + proc_body
        _cb(self.callback, proc_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
        _cb(self.callback, proc_body, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
        self._processing_block_open = True
        return True

    def _hydrate_single_image_source(self, ref: str) -> Optional[str]:
        """
        Resolves one image reference to base64 pixels.

        Hydration chain (AS-IS doctrine):
        1. Artefact DB pixels (images list).
        2. Physical twin on disk in the discussion workspace.
        3. None when neither exists (caller decides fallback semantics).
        """
        ref_clean = (ref or "").strip()
        if not ref_clean:
            return None

        art = self.discussion.artefacts.get(ref_clean)
        if art and art.get("images"):
            return art["images"][-1]

        ws_root = _resolve_tool_workspace_root(self.discussion)
        try:
            candidate = (ws_root / ref_clean).resolve()
            if str(candidate).startswith(str(ws_root)) and candidate.is_file():
                if candidate.stat().st_size <= _MAX_IMAGE_HYDRATION_BYTES:
                    return base64.b64encode(candidate.read_bytes()).decode("utf-8")
                ASCIIColors.warning(
                    f"[StreamState] Source image '{ref_clean}' exceeds hydration size limit; skipped."
                )
        except Exception as hydrate_ex:
            ASCIIColors.warning(
                f"[StreamState] Disk hydration failed for '{ref_clean}': "
                f"{_sanitize_host_paths(str(hydrate_ex))}"
            )
        return None

    def _resolve_edit_image_sources(self, title: str, sources_attr: str) -> Tuple[List[str], List[str]]:
        """
        Resolves the source images for an <edit_image> dispatch.

        Returns (resolved_b64_list, missing_refs). When `sources_attr` is empty,
        falls back to the legacy single-source chain (title artefact → disk →
        last active image) so existing behavior is preserved byte-for-byte.
        """
        resolved: List[str] = []
        missing: List[str] = []

        if sources_attr:
            for ref in sources_attr.split(","):
                ref_clean = ref.strip()
                if not ref_clean:
                    continue
                b64 = self._hydrate_single_image_source(ref_clean)
                if b64:
                    resolved.append(b64)
                else:
                    missing.append(ref_clean)
            return resolved, missing

        # ── LEGACY SINGLE-SOURCE CHAIN ──
        b64 = self._hydrate_single_image_source(title)
        if b64:
            resolved.append(b64)
            return resolved, missing

        active_images = self.ai_message.get_active_images() if hasattr(self.ai_message, "get_active_images") else []
        if active_images:
            resolved.append(active_images[-1])
        return resolved, missing

    _ASPECT_RATIO_PROMPT_RE = re.compile(
        r'(?i)\b(?:'
        r'\d{1,2}\s*[:x×]\s*\d{1,2}'          # 16:9, 4x3, 16×9
        r'|aspect\s+ratio'
        r'|widescreen'
        r'|cinematic\s+(?:format|ratio|framing)'
        r'|square\s+(?:format|image|crop|version)'
        r'|portrait\s+(?:format|orientation|version)'
        r'|landscape\s+(?:format|orientation|version)'
        r'|make\s+it\s+(?:bigger|smaller|larger)'
        r'|resize'
        r'|upscale'
        r'|higher\s+resolution'
        r'|full\s+hd'
        r'|4k'
        r')\b'
    )

    @classmethod
    def _prompt_requests_size_change(cls, prompt: str) -> bool:
        """True when an edit prompt semantically requests a size/aspect change."""
        return bool(cls._ASPECT_RATIO_PROMPT_RE.search(prompt or ""))

    def _bump_workspace_revision(self) -> None:
        """Invalidates the cached workspace file scan after a physical file write."""
        try:
            rev = int(getattr(self.discussion, "_workspace_write_revision", 0))
            object.__setattr__(self.discussion, "_workspace_write_revision", rev + 1)
        except Exception:
            pass
    
    def _dispatch_closed_tag(self, tag_name: str, attrs_str: str, body: str, full_match_text: str) -> bool:
        # If attrs_str starts with '<', it's the full opening tag. Extract attrs from it.
        if attrs_str.startswith('<'):
            attrs = {}
            for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                attrs[m.group(1).lower()] = m.group(2)
            _tag_match = re.match(r'<(\w+)', attrs_str)
            if _tag_match:
                tag_name = _tag_match.group(1).lower()
        else:
            attrs = {}
            for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                attrs[m.group(1).lower()] = m.group(2)

        # Normalize media tag aliases ONCE, here: every caller (streaming close,
        # flush, hosted paths) funnels through this method, so `<generate_speech>`
        # (the doctrine's name) reaches the canonical `synthesize_speech` branch.
        tag_name = _canonical_media_tag(tag_name)

        # 1. Artifact Creation & Patching
        if tag_name in ("artifact", "artefact"):
            if not self.enable_artefacts:
                return True
            title = attrs.get("name") or attrs.get("title") or f"artifact_{uuid.uuid4().hex[:8]}"

            # ── 🛡️ ENSURE PROCESSING BLOCK IS OPEN ──
            # The normal feed() State-2 path opens the block BEFORE calling
            # this dispatcher. But flush_remaining_buffer() (truncated/parked
            # artifact recovery) calls this dispatcher DIRECTLY — without the
            # block open. Without this guard, a truncated artifact creates
            # silently (no <processing> in the transcript) and the user never
            # sees the action. This is the "artifact went under the radar" bug.
            atype_for_open = attrs.get("type", "document")
            lang_for_open = attrs.get("language", "") or ""
            self._ensure_processing_block_open(
                tag_type="artefact",
                title=title,
                extra_attrs=f'language="{lang_for_open}"',
            )

            atype = attrs.get("type", "document")
            lang = attrs.get("language")
            is_ephemeral = attrs.get("ephemeral", "false").lower() in ("true", "1", "yes")

            # ── 🎨 SVG SHORT-CIRCUIT (TEXT, NOT TTI) ──
            # SVG is a TEXT-based vector format, not a raster image. It MUST be
            # written to disk as text content — routing it to the TTI engine
            # would either fail or produce a rasterized PNG that destroys the
            # vector source. Detect SVG by file extension, `language` attribute,
            # or body content, and persist directly via artefacts.add BEFORE the
            # image-artifact router fires.
            is_svg = (
                str(title).lower().endswith(".svg")
                or str(lang or "").lower() == "svg"
                or (isinstance(body, str) and body.lstrip().lower().startswith("<svg"))
            )
            if is_svg:
                try:
                    self.discussion.artefacts.add(
                        title=title,
                        artefact_type="image",
                        content=body if isinstance(body, str) else str(body),
                        file_ext=".svg",
                        version=1,
                        read_only=False,
                    )
                    if getattr(self, "forward_artefact_chunks", False) and self.callback:
                        try:
                            self.callback({"type": "artifact", "operation": "add",
                                           "artifact_name": title, "content": body,
                                           "mime_type": "image/svg+xml"}, MSG_TYPE.MSG_TYPE_UI_EVENT)
                        except Exception:
                            pass
                    return True
                except Exception as _svg_err:
                    ASCIIColors.warning(f"[StreamState] Failed to persist SVG artifact '{title}': {_svg_err}")
                    return False

            # ── 🖼️ IMAGE ARTIFACT ROUTER (ACCEPT + FORWARD) ──
            # An <artifact type="image"> tag is accepted and its body is forwarded
            # VERBATIM as the prompt to the SAME image engine that <generate_image>
            # invokes. No wrapping, no prefix. width/height attrs are preserved
            # (default 1280×720). This eliminates the wasted round caused by the
            # former reject-and-redirect guard.
            #
            # 🛑 SVG EXCLUSION (CRITICAL): SVG is a TEXT-based vector format, not a
            # raster image. It MUST be written to disk as text content — routing it
            # to the TTI engine would either fail or produce a rasterized PNG that
            # destroys the vector source. Detect SVG by file extension OR by the
            # `language` attribute and fall through to the normal text-artifact path.
            _IMAGE_ARTIFACT_TYPES = {"image", "png", "jpg", "jpeg", "webp", "gif"}
            _is_svg_artifact = (
                Path(title).suffix.lower() == ".svg"
                or (lang or "").strip().lower() == "svg"
            )
            if atype.lower() in _IMAGE_ARTIFACT_TYPES and not _is_svg_artifact:
                _img_width = attrs.get("width", "1280")
                _img_height = attrs.get("height", "720")
                _img_prompt = (body or "").strip() or title
                _synth_tag = (
                    f'<generate_image name="{title}" '
                    f'width="{_img_width}" height="{_img_height}">'
                )
                ASCIIColors.info(
                    f"[StreamState] <artifact type=\"{atype}\"> → TTI engine "
                    f"(name='{title}', size={_img_width}x{_img_height})."
                )
                _ok = self._handle_generate_image_tag(_synth_tag, _img_prompt)
                if _ok:
                    self._last_dispatch_failed = False
                    self._last_failure_kind = None
                    if self._processing_block_open:
                        proc_close = (
                            f"* ✅ Image '{title}' generated via the image engine.\n"
                            f"<!-- status:success -->\n</processing>\n"
                        )
                        self.ai_message.content += proc_close
                        _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        self._processing_block_open = False
                else:
                    self._last_dispatch_failed = True
                    self._last_failure_kind = "image_artifact_rejected"
                    self._action_dispatched = True
                    ASCIIColors.warning(
                        f"[StreamState] <artifact type=\"{atype}\"> — image engine "
                        f"returned no pixels for '{title}'."
                    )
                    if self._processing_block_open:
                        proc_close = (
                            f"* ⚠️ Image '{title}' could not be rendered: no usable "
                            f"image engine is available in this session.\n"
                            f"<!-- status:failure -->\n</processing>\n"
                        )
                        self.ai_message.content += proc_close
                        _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        self._processing_block_open = False
                return True

            is_new = self.discussion.artefacts.get(title) is None
            is_patch = "<<<<<<< SEARCH" in body
            is_scratchpad_target = atype.lower() == "scratchpad" or "scratchpad" in title.lower()

            # ── 🛑 OFFICE FILE GUARD (REAL BINARY DOCTRINE) ──
            # An <artifact> tag is a text channel: it can never produce a valid
            # OOXML (ZIP) container. Intercept Office extensions here and build
            # the real file via the office_files_builder sandbox instead of
            # materializing markdown bytes with an Office extension.
            _office_ext = Path(title).suffix.lower()
            if _office_ext in (".pptx", ".pptm", ".docx", ".docm", ".xlsx", ".xlsm") and not is_patch:
                return self._dispatch_office_artifact(title, atype, body)

            if is_scratchpad_target:
                # ── UNIFIED ADMISSION GATE (SAME AS <scratchpad> TAG) ──
                # <artifact type="scratchpad"> and <scratchpad> are two spellings
                # of the same operation. Both MUST consult _scratchpad_guard so a
                # model cannot dodge the streak by switching tag shapes.
                _block_reason, _block_kind = self._scratchpad_guard(title, body)
                if _block_reason is not None:
                    self._last_dispatch_failed = True
                    self._last_failure_kind = _block_kind or "scratchpad_duplicate"
                    ASCIIColors.warning(
                        f"[StreamState] Scratchpad artifact write blocked: {_block_reason}"
                    )
                    if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                        proc_close = (
                            f"\n* ⚠️ Scratchpad write blocked: {_block_reason}\n"
                            f"<!-- status:failure -->\n</processing>\n"
                        )
                        self.ai_message.content += proc_close
                        _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        self._processing_block_open = False
                    return True
                self._register_scratchpad_write(title, body)

            if is_new is False and is_patch is False:
                existing_art = self.discussion.artefacts.get(title)
                if existing_art is not None:
                    existing_raw = existing_art.get("content") if isinstance(existing_art, dict) else None
                    if isinstance(existing_raw, (bytes, bytearray)):
                        existing_content = existing_raw.decode("utf-8", errors="ignore")
                    elif isinstance(existing_raw, str):
                        existing_content = existing_raw
                    else:
                        existing_content = ""
                    new_body_hash = hashlib.sha256(body.strip().encode("utf-8", errors="ignore")).hexdigest()
                    existing_hash = hashlib.sha256(
                        existing_content.strip().encode("utf-8", errors="ignore")
                    ).hexdigest()
                    if new_body_hash == existing_hash:
                        self._last_dispatch_failed = True
                        # Tag the failure kind as scratchpad_duplicate when the
                        # target is the scratchpad, so the chat loop's runaway
                        # breaker can count and eventually end the turn. Without
                        # this, a redundant scratchpad rewrite via
                        # <artifact type="scratchpad"> produced an UNKNOWN
                        # failure kind, the breaker never counted it, and the
                        # agent could spin indefinitely on this shape.
                        if is_scratchpad_target:
                            self._last_failure_kind = "scratchpad_duplicate"
                        ASCIIColors.warning(
                            f"[StreamState] Redundant full-rewrite of '{title}' rejected "
                            f"(content identical to active version)."
                        )
                        if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            proc_close = (
                                f"\n* ⚠️ Redundant rewrite rejected: '{title}' already contains exactly this content.\n"
                                f"<!-- status:failure -->\n</processing>\n"
                            )
                            self.ai_message.content += proc_close
                            _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            # Mark the processing block as CLOSED so the caller does
                            # not emit a second `</processing>` (double-close leak).
                            self._processing_block_open = False
                        return True

            if is_patch and not is_new:
                existing = self.discussion.artefacts.get(title)
                try:
                    _patch_result = self.discussion.artefacts.apply_aider_patch_ex(
                        existing["content"], body
                    )
                    if not _patch_result.get("success", False):
                        _user_msg = _patch_result.get("user_message") or (
                            "Patch could not be applied: every SEARCH/REPLACE hunk failed to match "
                            "the current file content."
                        )
                        ASCIIColors.warning(f"[StreamState] Artifact patch failed for '{title}': {_user_msg}")
                        self._last_dispatch_failed = True
                        self._last_failure_kind = "patch_mismatch"
                        # A patch was ATTEMPTED and rejected — this is a dispatched
                        # action, not a text-only round. Marking it dispatched makes
                        # `was_action_dispatched()` True so the chat loop's
                        # failed-dispatch handler injects a retry correction and
                        # `continue`s, instead of the silent-stop guard treating this
                        # as a pure-text round and breaking on the next miss.
                        self._action_dispatched = True
                        if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            proc_close = (
                                f"* ❌ Patch to '{title}' could not be applied.\n"
                                f"{_user_msg}\n"
                                f"<!-- status:failure -->\n</processing>\n"
                            )
                            self.ai_message.content += proc_close
                            _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            self._processing_block_open = False
                        return True
                    patched = _patch_result.get("content", existing["content"])
                    _partial_msg = _patch_result.get("user_message")
                    _applied = _patch_result.get("applied_hunks", 0)
                    _failed = _patch_result.get("failed_hunks", 0)
                    if _failed:
                        # Partial application: the file WAS updated, but some hunks
                        # did not match. Surface this to the user so silent partial
                        # patches don't masquerade as complete successes.
                        self._last_dispatch_failed = True
                        self._last_failure_kind = "patch_partial"
                        self._action_dispatched = True
                        if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            warn_close = (
                                f"* ⚠️ Partial patch on '{title}': {_applied} hunk(s) applied, "
                                f"{_failed} hunk(s) FAILED to match.\n"
                                f"{_partial_msg or ''}\n"
                                f"<!-- status:failure -->\n</processing>\n"
                            )
                            self.ai_message.content += warn_close
                            _cb(self.callback, warn_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            self._processing_block_open = False
                    art = self.discussion.artefacts.update(
                        title=title, new_content=patched, language=lang, bump_version=True, active=self.auto_activate,
                        ephemeral=is_ephemeral
                    )
                except Exception as patch_err:
                    ASCIIColors.error(f"[StreamState] Artifact patch failed: {patch_err}")
                    self._last_dispatch_failed = True
                    self._last_failure_kind = "patch_error"
                    self._action_dispatched = True
                    if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                        _err_op = "patch" if is_patch else ("replace" if not is_new else "create")
                        proc_open = (
                            f'\n<processing type="artefact" title="{title}" '
                            f'artifact_type="{atype}" language="{lang or ""}" '
                            f'operation="{_err_op}" '
                            f'is_patch="{str(bool(is_patch)).lower()}" '
                            f'target_exists="{str(not is_new).lower()}">\n'
                        )
                        proc_body = f'* ❌ Failed to apply patch to artifact: {patch_err}\n'
                        proc_close = f'<!-- status:failure -->\n</processing>\n'
                        proc_block = proc_open + proc_body + proc_close

                        self.ai_message.content = self.ai_message.content.replace(full_match_text, proc_block)
                        _cb(self.callback, proc_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        _cb(self.callback, proc_body, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        # Mark the processing block as CLOSED so the caller does
                        # not emit a second `</processing>` (double-close leak).
                        self._processing_block_open = False
                    else:
                        self.ai_message.content = self.ai_message.content.replace(full_match_text, "")
                    return True

                is_unchanged = bool(isinstance(art, dict) and art.get("_unchanged"))
                if art and not is_unchanged:
                    self.affected_artefacts.append(art)
                if art and is_unchanged:
                    try:
                        _register_completed_action({
                            "kind": "artifact",
                            "op": "unchanged (identical content — DO NOT re-emit this file)",
                            "title": title,
                            "round": round_count,
                        })
                    except Exception:
                        pass
                    try:
                        _log = getattr(self.discussion, '_turn_actions_log', None)
                        if _log is None:
                            _log = getattr(self, '_turn_actions_log', None)
                        if _log is not None:
                            _log.append({
                                "kind": "artifact",
                                "action": "artifact_unchanged",
                                "title": title,
                                "artifact_type": atype,
                                "op": "unchanged (identical content - do not re-emit)",
                                "round": round_count,
                            })
                    except Exception:
                        pass

                try:
                    _versions_root_patched = Path(
                        getattr(self.discussion, "workspace_path", "") or "."
                    ) / ".versions" / str(getattr(self.discussion, "id", ""))
                    if not _versions_root_patched.exists():
                        _versions_root_patched.mkdir(parents=True, exist_ok=True)
                    self.discussion.artefacts._sync_to_disk_workspace(
                        title=art.get("title", title),
                        content=art.get("content", patched),
                        version=art.get("version", 1),
                        atype=atype,
                        language=lang
                    )
                except Exception as sync_ex:
                    ASCIIColors.warning(
                        "[StreamState] Failed to immediately materialize patched artifact "
                        f"'{title}' to disk: {_sanitize_host_paths(str(sync_ex))}"
                    )

                if self.event_mode.has_callbacks:
                    _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                        "type": "artifact_updated",
                        "title": title,
                        "version": art.get("version", 1) if art else 1,
                        "art_type": atype
                    })
                return True
            else:
                # ── EMPTY-BODY GUARD ──────────────────────────────────────
                # A model can emit a well-formed but EMPTY artifact tag
                # (e.g. streaming split / truncation / its own mistake):
                #   <artefact title="x.html"></artefact>
                # Without this guard, update(new_content="") BLANKS the
                # existing on-disk file, yet returns a truthy dict so the
                # round is counted as productive → the model sees a blank
                # file next turn, apologises, emits another empty tag →
                # blank-file cascade (the exact loop reported in the UI).
                #
                # Rule: never apply an empty body as a write. Preserve the
                # existing file, record the dispatch as FAILED (so the
                # correction/retry path is informed), and inject a
                # corrective notice instead of a silent blank.
                _empty_body = not (body and body.strip())
                if _empty_body:
                    _existing = None
                    try:
                        _existing = self.discussion.artefacts.get(title)
                    except Exception:
                        _existing = None
                    _label = "created" if _existing is None else "replaced"
                    _kind = "empty_patch_body" if is_patch else "empty_body"
                    self._record_dispatch_error(
                        f"{_kind}: <artefact title=\"{title}\"> had no content; "
                        f"refusing to {_label} the file with a blank body."
                    )
                    self._last_failure_kind = _kind
                    _notice = (
                        f"[SYSTEM ERROR: artifact '{title}' was emitted with an "
                        f"EMPTY body. The file was NOT written/modified (its "
                        f"previous content is preserved). You MUST re-emit the "
                        f"FULL file content inside the artifact tag — do not send "
                        f"an empty tag.]"
                    )
                    try:
                        if full_match_text:
                            self.ai_message.content = self.ai_message.content.replace(
                                full_match_text, _notice
                            )
                    except Exception:
                        pass
                    if self.event_mode.has_callbacks:
                        try:
                            _cb(self.callback, _notice, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        except Exception:
                            pass
                    return True

                # ── 🚫 FABRICATED-DOCUMENTATION GUARD ──
                # Never persist a documentation artifact that *claims* to describe
                # the codebase when NOTHING has been read yet this discussion: the
                # body would be pure invention (imaginary class names, fake
                # routing tables). Ask the model to read first.
                try:
                    _doc_type = str(atype or lang or "").strip().lower().lstrip(".")
                    _looks_doc = (
                        _doc_type in _DOC_ARTEFACT_TYPES
                        or str(title or "").lower().endswith((".md", ".markdown", ".txt", ".rst"))
                    )
                    _evidence = getattr(self.discussion, "_session_read_evidence", None)
                    _has_evidence = bool(_evidence)
                    if (
                        _looks_doc
                        and not _has_evidence
                        and _CODEBASE_DOC_CLAIM_RE.search(body or "")
                        and _CODEBASE_DOC_CLAIM_RE.search(str(title or "") + "\n" + (body or "")[:4000])
                    ):
                        self._record_dispatch_error(
                            f"fabricated_documentation: artifact '{title}' claims codebase "
                            f"knowledge but no file has been read in this discussion."
                        )
                        self._last_failure_kind = "fabricated_documentation"
                        _fab_notice = (
                            f"[SYSTEM ERROR: artifact '{title}' was NOT created. You have not read "
                            f"a single file in this discussion, so anything you write about the "
                            f"codebase would be invented. Call an inspection tool first — e.g. "
                            f"`tool_list_files`, `tool_read_file`, `tool_grep_files` — and base the "
                            f"artifact on the real content you retrieved.]"
                        )
                        try:
                            if full_match_text:
                                self.ai_message.content = self.ai_message.content.replace(
                                    full_match_text, _fab_notice
                                )
                        except Exception:
                            pass
                        if self.event_mode.has_callbacks:
                            try:
                                _cb(self.callback, _fab_notice, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            except Exception:
                                pass
                        return True
                except Exception:
                    pass

                if is_new:
                    art = self.discussion.artefacts.add(
                        title=title, artefact_type=atype, content=body, language=lang, active=self.auto_activate,
                        ephemeral=is_ephemeral
                    )
                else:
                    art = self.discussion.artefacts.update(
                        title=title, new_content=body, new_type=atype, language=lang, bump_version=True, active=self.auto_activate,
                        ephemeral=is_ephemeral
                    )

                # ── LIGHTWEIGHT SYNTAX NUDGE (JS/TS) ──
                # If the freshly-written JS/TS body has unbalanced brackets, tell the
                # model NOW (same turn) so it can fix it before the next render exposes
                # the breakage — e.g. a stray `=` that breaks the whole script.
                _syn_warn = _artifact_syntax_warning(body, lang, title)
                if _syn_warn:
                    ASCIIColors.warning(
                        f"[StreamState] Syntax heuristic flagged '{title}': {_syn_warn}"
                    )
                    try:
                        self.ai_message.content += f"\n{_syn_warn}\n"
                        _cb(self.callback, f"\n{_syn_warn}\n", MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    except Exception:
                        pass

            is_unchanged = bool(isinstance(art, dict) and art.get("_unchanged"))
            if art and not is_unchanged:
                self.affected_artefacts.append(art)

            if art:
                # ── ✅ NO-OP DETECTION (breaks re-emission loops) ──
                # `ArtefactManager.update()` returns {"_unchanged": True} when the
                # incoming body is identical to the current content. Logging that as
                # a fresh "artifact_created" misleads the model into believing its
                # write did not take effect, so it re-emits the same tag forever.
                # Instead we record a durable "already current" action that the
                # turn progress tracker surfaces every subsequent round.

                # ── 📊 LOG ARTIFACT ACTION (created/updated vs. unchanged) ──
                # NOTE: the durable turn-action log lives on the LollmsDiscussion
                # (initialized in _mixin_core.py). Entries MUST use the canonical
                # keys consumed by the empty-round guard in chat():
                #   {"kind": <action>, "round": <int>, ...}
                # Using "type"/"_current_round" here made every unchanged-artifact
                # re-emit invisible to _round_had_artifact_action, so legitimate
                # artifact rounds were misclassified as empty rounds.
                _log = getattr(self.discussion, '_turn_actions_log', None)
                if _log is None:
                    _log = getattr(self, '_turn_actions_log', None)
                if _log is not None:
                    # Durable 1-based round the consumer compares against. Do NOT
                    # use the streaming-time _current_round (may be stale/absent).
                    _round_for_log = getattr(self, '_current_round', 1)
                    _log.append({
                        "kind": "artifact",
                        "action": "artifact_unchanged" if is_unchanged else "artifact_created",
                        "title": title,
                        "artifact_type": atype,
                        "round": _round_for_log,
                    })

            # ── 🛑 CRITICAL FIX: IMMEDIATE PHYSICAL MATERIALIZATION ──
            # The physical twin MUST exist on disk the instant the artifact is created.
            # Defense-in-depth: ensure the versioned storage directory exists before
            # the write, preventing FileNotFoundError on first-time nested paths.
            if not is_unchanged:
                try:
                    _versions_root = Path(
                        getattr(self.discussion, "workspace_path", "") or "."
                    ) / ".versions" / str(getattr(self.discussion, "id", ""))
                    if not _versions_root.exists():
                        _versions_root.mkdir(parents=True, exist_ok=True)
                    self.discussion.artefacts._sync_to_disk_workspace(
                        title=art.get("title", title),
                        content=art.get("content", body),
                        version=art.get("version", 1),
                        atype=atype,
                        language=lang
                    )
                except Exception as sync_ex:
                    ASCIIColors.warning(
                        "[StreamState] Failed to immediately materialize artifact "
                        f"'{title}' to disk: {_sanitize_host_paths(str(sync_ex))}"
                    )

            # ── 🧹 STRIP LEAKED BODY FROM VISIBLE MESSAGE ──
            # While streaming, State-1 appends the raw artifact body to
            # ai_message.content so the <processing> progress block renders.
            # That body MUST NOT survive in the final visible message — the
            # artifact lives in the artifact store and is rendered by the UI
            # from _ARTEFACT_BUILD_END. Without this strip, the full file body
            # leaks inline into the chat transcript (duplicated content).
            if body and body in self.ai_message.content:
                # Exact match (streamed chunk kept original whitespace == body).
                self.ai_message.content = self.ai_message.content.replace(body, "", 1)
            elif body:
                # Whitespace-tolerant removal WITHOUT a backtracking regex.
                # The former pattern turned every space in `body` into `[ \t]*`,
                # producing runs of ADJACENT quantifiers (`[ \t]*[ \t]*...`) over
                # the whole artefact body. On a real app file that backtracks
                # exponentially inside C `re` while holding the GIL, freezing the
                # whole process (the asyncio event loop starves and every HTTP
                # request - including the UI boot splash - hangs).
                # `\t` -> " " is length-preserving, so a plain substring search on
                # the normalised strings maps back 1:1 to indices in O(n) time.
                _norm_content = self.ai_message.content.replace("\t", " ")
                _norm_body = body.replace("\t", " ")
                _idx = _norm_content.find(_norm_body)
                if _idx != -1:
                    _start = _idx
                    _end = _idx + len(body)
                    # Swallow horizontal whitespace hugging the block so the
                    # result matches the old pattern's `[ \t]*` edges.
                    _content = self.ai_message.content
                    while _start > 0 and _content[_start - 1] in " \t":
                        _start -= 1
                    while _end < len(_content) and _content[_end] in " \t":
                        _end += 1
                    self.ai_message.content = _content[:_start] + _content[_end:]

            # Fire an event update to the UI so it cleanly rebuilds and replaces the code block
            meta_info = _extract_artefact_meta(body, lang, atype)
            if self.event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END, {
                    "title": title,
                    "art_type": atype,
                    "language": lang,
                    "version": art.get("version", 1) if art else 1,
                    "success": bool(art),
                    "error": None,
                    "stream_complete": True,
                    "operation": "patch" if is_patch else ("create" if is_new else "full_rewrite"),
                    "is_patch": is_patch,
                    "line_count": meta_info["line_count"],
                    "size_chars": meta_info["size_chars"],
                    "estimated_tokens": meta_info["estimated_tokens"],
                    "sections": meta_info["sections"],
                    "sections_count": meta_info["sections_count"],
                    "patch_stats": meta_info["patch_stats"],
                    "preview": meta_info["preview"]
                })

            if self.event_mode.has_callbacks:
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                    "type": "artifact_updated" if not is_new else "artifact_created",
                    "title": title,
                    "version": art.get("version", 1) if art else 1,
                    "art_type": atype,
                    "line_count": meta_info["line_count"],
                    "size_chars": meta_info["size_chars"],
                    "estimated_tokens": meta_info["estimated_tokens"],
                    "sections": meta_info["sections"]
                })
            return True

        # 2. Tools Execution Trigger
        elif tag_name in ("tool", "tool"):
            if not self.enable_tools:
                ASCIIColors.warning(
                    "[StreamState] Tool dispatch refused: this agent tier has "
                    "no execution capability. Only workers may execute tools."
                )
                self._tool_refusal_detected = True
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    refused_block = (
                        '\n<processing type="tool" title="Tool Execution Refused">\n'
                        "* 🚫 Tool calls are not available to you. You coordinate; "
                        "workers execute. Delegate the work instead.\n"
                        '<!-- status:failure -->\n</processing>\n'
                    )
                    self.ai_message.content += refused_block
                    _cb(self.callback, refused_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                if self.event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                    _cb(self.callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                        "tool_name": "tool_refused",
                        "success": False,
                        "output": "",
                        "error": "Tool calls are not available to this agent tier. Delegate the work instead.",
                    })
                return True
            self.tool_trigger = True
            self._note_informational_step()

            # ── 🧩 FULLY-XML TOOL-CALL PARSING ──
            # The wire grammar is pure XML (see lollms_tool_call_format): the
            # tool name rides in a `name` attribute and each parameter is a
            # child tag whose body is verbatim text. The legacy JSON-in-XML
            # body is still accepted here so persisted discussions created
            # before the migration keep replaying, but it is no longer emitted.
            #
            # Parse once, then hand a canonical JSON envelope to the round loop
            # (`tool_json_data`) so the rest of the pipeline — guard checks,
            # FailureMemory signatures, native relay, UI table — consumes one
            # stable shape regardless of which grammar the model produced.
            tool_name = ""
            parsed_call: Optional[Dict[str, Any]] = None
            try:
                opener_text = attrs_str if attrs_str.startswith("<") else f"<tool {attrs_str}>"
                opener_name_match = re.search(r'\bname\s*=\s*["\']([^"\']+)["\']', opener_text, re.IGNORECASE)
                opener_tool_name = opener_name_match.group(1).strip() if opener_name_match else ""
                parsed_call = parse_tool_call(
                    opener_text,
                    body,
                    param_types=self._param_types_by_tool.get(opener_tool_name),
                    repair_json=_repair_llm_json,
                )
            except Exception as parse_ex:
                ASCIIColors.warning(f"[StreamState] XML tool parse failed: {parse_ex}")
                parsed_call = None

            if parsed_call is not None:
                tool_name = str(parsed_call.get("name") or "")
                self.tool_json_data = json.dumps(
                    {"name": tool_name, "parameters": parsed_call.get("parameters") or {}},
                    ensure_ascii=False,
                )
            else:
                # Unrecoverable body: keep the raw text so the round loop's
                # malformed-call guard can report exactly what arrived.
                self.tool_json_data = (body or "").strip()
                ASCIIColors.warning(
                    "[StreamState] Unparseable tool call body; forwarding raw text "
                    "to the malformed-call guard."
                )

            # ── 🛑 CRITICAL FIX: IMMEDIATE UI FEEDBACK ──
            # Emit the processing block to the UI INSTANTLY when the </tool> tag closes.
            # This guarantees the user sees "Calling tool..." while the tool executes,
            # rather than waiting for the synchronous execution to finish.
            ui_tool_name = tool_name or "unknown"
            ui_params: Dict[str, Any] = {}
            if isinstance(parsed_call, dict):
                candidate = parsed_call.get("parameters")
                if isinstance(candidate, dict):
                    ui_params = candidate

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                escaped_params = html.escape(json.dumps(ui_params, default=str))
                tool_open_tag = f'\n<processing type="tool" title="Tool Execution: {ui_tool_name}" params="{escaped_params}">\n'
                self.ai_message.content += tool_open_tag
                _cb(self.callback, tool_open_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                # ── 🛡️ SET THE BLOCK LATCH ──
                # The chat loop's close emission is NOT guarded by the latch
                # (it always emits the close after execution), but downstream
                # dispatchers that consult `_processing_block_open` need to see
                # the block as open. Without this, a subsequent artifact dispatch
                # in the same turn could re-open a second block.
                self._processing_block_open = True

                # ── 🏷️ TITLED PARAMETER TABLE (SINGLE RENDER) ──
                # The UI renders the `params` attribute as a table, but without a
                # visible title it is ambiguous which tool the table belongs to.
                # We emit ONE titled header + ONE fenced JSON block inside the
                # processing body. The `params` attribute is retained for
                # structured consumers (FULL_CALLBACK_MODE) but the body no
                # longer duplicates the parameter values, eliminating the
                # double-table rendering seen in the transcript.
                title_line = f"### 🔧 Tool Call: `{ui_tool_name}`\n"
                self.ai_message.content += title_line
                _cb(self.callback, title_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                status_line = f"* Calling local tool system for '{ui_tool_name}'...\n"
                self.ai_message.content += status_line
                _cb(self.callback, status_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

            if self.event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_TOOL_START, {
                    "tool_name": ui_tool_name,
                    "parameters": ui_params,
                })

            # Halt generation instantly so the executor can take over the loop
            return False

        # 3. User Note
        elif tag_name == "note":
            if not self.enable_notes:
                return True
            title = attrs.get("title") or attrs.get("name") or f"note_{uuid.uuid4().hex[:8]}"

            # ── 🛡️ ENSURE PROCESSING BLOCK IS OPEN ──
            # Same rationale as the artifact branch: flush_remaining_buffer()
            # can dispatch a truncated note directly without the feed() State-2
            # pre-open emission. Guarantee the block is open so the user sees
            # the note being captured.
            self._ensure_processing_block_open(
                tag_type="note",
                title=title,
            )

            is_patch = "<<<<<<< SEARCH" in body
            if is_patch:
                existing = self.discussion.artefacts.get(title)
                if existing:
                    try:
                        patched_content = self.discussion.artefacts.apply_aider_patch(existing["content"], body)
                        art = self.discussion.artefacts.update(
                            title=title, new_content=patched_content, bump_version=True, active=self.auto_activate
                        )
                    except Exception as patch_err:
                        ASCIIColors.error(f"[StreamState] Note patch failed: {patch_err}")
                        proc_open = f'\n<processing type="note" title="{title}">\n'
                        proc_body = f'* ❌ Failed to apply patch to note: {patch_err}\n'
                        proc_close = f'<!-- status:failure -->\n</processing>\n'
                        proc_block = proc_open + proc_body + proc_close

                        self.ai_message.content = self.ai_message.content.replace(full_match_text, proc_block)
                        _cb(self.callback, proc_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        _cb(self.callback, proc_body, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        return True
                else:
                    ASCIIColors.warning(f"[StreamState] Note patch ignored (note '{title}' not found). Creating new.")
                    art = self.discussion.artefacts.add(
                        title=title, artefact_type=ArtefactType.NOTE, content=body, active=self.auto_activate
                    )
            else:
                art = self.discussion.artefacts.add(
                    title=title, artefact_type=ArtefactType.NOTE, content=body, active=self.auto_activate
                )

            if art:
                self.affected_artefacts.append(art)

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                proc_open = f'\n<processing type="note" title="{title}">\n'
                proc_body = f'* 🗒️ Note captured and saved to workspace.\n'
                proc_close = f'<!-- status:finished -->\n</processing>\n'
                proc_block = proc_open + proc_body + proc_close

                self.ai_message.content = self.ai_message.content.replace(full_match_text, proc_block)
                _cb(self.callback, proc_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                _cb(self.callback, proc_body, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
            else:
                self.ai_message.content = self.ai_message.content.replace(full_match_text, "")

            if self.event_mode.has_callbacks:
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                    "type": "artifact_created",
                    "title": title,
                    "art_type": "note"
                })
            return True

        # 3b. Scratchpad (Intermediate Hypothesis Workspace)
        elif tag_name == "scratchpad":
            if not self.enable_artefacts:
                return True
            title = attrs.get("title") or attrs.get("name") or "scratchpad"

            # ── 🛡️ ENSURE PROCESSING BLOCK IS OPEN ──
            # Flush-path scratchpad dispatches must also be visible to the user.
            self._ensure_processing_block_open(
                tag_type="scratchpad",
                title=title,
            )

            is_patch = "<<<<<<< SEARCH" in body
            existing_scratchpad = self.discussion.artefacts.get(title)

            # ── UNIFIED ADMISSION GATE ──
            # Both the dedicated <scratchpad> tag and <artifact type="scratchpad">
            # funnel through _scratchpad_guard(), so their verdicts are identical
            # and a model cannot bypass the streak by switching tag shapes.
            _block_reason, _block_kind = self._scratchpad_guard(title, body)
            # Redundant-rewrite check (NOT byte-identical to the last dispatch,
            # but byte-identical to the CURRENT stored content) is folded in
            # here too: re-writing the stored content changes nothing and is a
            # loop error regardless of the streak.
            if _block_reason is None and not is_patch and existing_scratchpad is not None:
                existing_raw = existing_scratchpad.get("content") if isinstance(existing_scratchpad, dict) else None
                if isinstance(existing_raw, (bytes, bytearray)):
                    existing_content = existing_raw.decode("utf-8", errors="ignore")
                elif isinstance(existing_raw, str):
                    existing_content = existing_raw
                else:
                    existing_content = ""
                new_body_hash = hashlib.sha256(body.strip().encode("utf-8", errors="ignore")).hexdigest()
                existing_hash = hashlib.sha256(existing_content.strip().encode("utf-8", errors="ignore")).hexdigest()
                if new_body_hash == existing_hash:
                    _block_reason = f"scratchpad '{title}' already contains exactly this content."
                _block_kind = "scratchpad_duplicate"

            if _block_reason is not None:
                self._last_dispatch_failed = True
                self._last_failure_kind = _block_kind or "scratchpad_duplicate"
                ASCIIColors.warning(
                    f"[StreamState] Scratchpad write blocked: {_block_reason}"
                )
                if self._processing_block_open:
                    proc_close = (
                        f"* ⚠️ Scratchpad write blocked: {_block_reason}\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += proc_close
                    _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                return True

            self._register_scratchpad_write(title, body)

            if is_patch:
                existing = self.discussion.artefacts.get(title)
                if existing:
                    try:
                        patched_content = self.discussion.artefacts.apply_aider_patch(existing["content"], body)
                        art = self.discussion.artefacts.update(
                            title=title, new_content=patched_content, bump_version=True, active=self.auto_activate
                        )
                    except Exception as patch_err:
                        ASCIIColors.error(f"[StreamState] Scratchpad patch failed: {patch_err}")
                        proc_open = f'\n<processing type="scratchpad" title="{title}">\n'
                        proc_body = f'* ❌ Failed to apply patch to scratchpad: {patch_err}\n'
                        proc_close = f'<!-- status:failure -->\n</processing>\n'
                        proc_block = proc_open + proc_body + proc_close

                        self.ai_message.content = self.ai_message.content.replace(full_match_text, proc_block)
                        _cb(self.callback, proc_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        _cb(self.callback, proc_body, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        return True
                else:
                    ASCIIColors.warning(f"[StreamState] Scratchpad patch ignored (scratchpad '{title}' not found). Creating new.")
                    art = self.discussion.artefacts.add(
                        title=title, artefact_type=ArtefactType.SCRATCHPAD, content=body, active=self.auto_activate
                    )
            else:
                art = self.discussion.artefacts.add(
                    title=title, artefact_type=ArtefactType.SCRATCHPAD, content=body, active=self.auto_activate
                )

            if art:
                self.affected_artefacts.append(art)

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                proc_open = f'\n<processing type="scratchpad" title="{title}">\n'
                proc_body = f'* 📝 Scratchpad updated and saved to workspace.\n'
                proc_close = f'<!-- status:finished -->\n</processing>\n'
                proc_block = proc_open + proc_body + proc_close

                self.ai_message.content = self.ai_message.content.replace(full_match_text, proc_block)
                _cb(self.callback, proc_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                _cb(self.callback, proc_body, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
            else:
                self.ai_message.content = self.ai_message.content.replace(full_match_text, "")

            if self.event_mode.has_callbacks:
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                    "type": "artifact_created",
                    "title": title,
                    "art_type": "scratchpad"
                })
            return True

        # 4. Long-term Skill
        elif tag_name == "skill":
            if not self.enable_skills:
                return True
            title = attrs.get("title") or attrs.get("name") or f"skill_{uuid.uuid4().hex[:8]}"

            # ── 🛡️ ENSURE PROCESSING BLOCK IS OPEN ──
            # Flush-path skill dispatches must also be visible to the user.
            self._ensure_processing_block_open(
                tag_type="skill",
                title=title,
            )
            desc = attrs.get("description", "")
            cat = attrs.get("category", "")
            tags_attr = attrs.get("tags", "")
            tags_list = [t.strip() for t in tags_attr.split(",") if t.strip()] if tags_attr else []
            is_patch = "<<<<<<< SEARCH" in body

            personality = getattr(self.discussion, '_active_personality', None)
            is_handbag = bool(
                personality 
                and getattr(personality, 'handbag_path', None) 
                and getattr(personality, 'skills_manager', None)
            )

            if is_handbag and personality is not None:
                # ── HANDBAG MODE: Save directly into handbag's skills/ directory ──
                skills_mgr = personality.skills_manager
                existing_skill = skills_mgr.skills.get(title.lower()) or (skills_mgr.search_skills(title)[0] if skills_mgr.search_skills(title) else None)

                if existing_skill and not existing_skill.modifiable:
                    self._last_dispatch_failed = True
                    proc_open = f'\n<processing type="skill" title="{title}">\n'
                    proc_body = f'* 🚫 BLOCKED: Skill \'{existing_skill.title}\' in handbag is marked as READ-ONLY (unmodifiable).\n'
                    proc_close = f'<!-- status:failure -->\n</processing>\n'
                    proc_block = proc_open + proc_body + proc_close
                    if full_match_text in self.ai_message.content:
                        self.ai_message.content = self.ai_message.content.replace(full_match_text, proc_block)
                    else:
                        self.ai_message.content += proc_block
                    return True

                if is_patch and existing_skill:
                    try:
                        patched_content = self.discussion.artefacts.apply_aider_patch(existing_skill.content, body)
                    except Exception as patch_err:
                        ASCIIColors.error(f"[StreamState] Handbag skill patch failed: {patch_err}")
                        self._last_dispatch_failed = True
                        # A failed patch is still an ATTEMPTED action: mark it
                        # dispatched so chat()'s failed-dispatch handler injects
                        # a retry correction and continues instead of treating
                        # this round as silent pure-text and terminating.
                        self._action_dispatched = True
                        proc_open = f'\n<processing type="skill" title="{title}">\n'
                        proc_body = f'* ❌ Failed to apply patch to handbag skill: {patch_err}\n'
                        proc_close = f'<!-- status:failure -->\n</processing>\n'
                        proc_block = proc_open + proc_body + proc_close
                        if full_match_text in self.ai_message.content:
                            self.ai_message.content = self.ai_message.content.replace(full_match_text, proc_block)
                        else:
                            self.ai_message.content += proc_block
                        return True
                    skills_mgr.update_skill(
                        title=existing_skill.title,
                        content=patched_content,
                        description=desc or None,
                        category=cat or None,
                        tags=tags_list
                    )
                else:
                    if existing_skill:
                        skills_mgr.update_skill(
                            title=existing_skill.title,
                            content=body,
                            description=desc or None,
                            category=cat or None,
                            tags=tags_list
                        )
                    else:
                        skills_mgr.create_skill(
                            title=title,
                            content=body,
                            description=desc,
                            category=cat,
                            tags=tags_list,
                            visibility="loadable"
                        )

                skill_entry = {
                    "title": title,
                    "type": "skill",
                    "content": body,
                    "category": cat,
                    "description": desc,
                    "destination": "handbag"
                }
                self.affected_artefacts.append(skill_entry)

                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    proc_open = f'\n<processing type="skill" title="{title}">\n'
                    _handbag_name = getattr(getattr(personality, "handbag_path", None), "name", "personality")
                    proc_body = f'* 🧠 Skill \'{title}\' created/updated in handbag \'{_handbag_name}\'.\n'
                    proc_close = f'<!-- status:finished -->\n</processing>\n'
                    proc_block = proc_open + proc_body + proc_close

                    if full_match_text in self.ai_message.content:
                        self.ai_message.content = self.ai_message.content.replace(full_match_text, proc_block)
                    else:
                        self.ai_message.content += proc_block

                    _cb(self.callback, proc_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    _cb(self.callback, proc_body, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                else:
                    if full_match_text in self.ai_message.content:
                        self.ai_message.content = self.ai_message.content.replace(full_match_text, "")

                if self.event_mode.has_callbacks:
                    _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                        "type": "artifact_created",
                        "title": title,
                        "art_type": "skill"
                    })
                return True

            else:
                # ── ARTEFACT MODE (Manual / Stateless Personality): Save as Discussion Artefact ──
                art_title = f"{title}.md" if not title.lower().endswith(".md") else title
                if is_patch:
                    existing = self.discussion.artefacts.get(art_title) or self.discussion.artefacts.get(title)
                    if existing:
                        try:
                            patched_content = self.discussion.artefacts.apply_aider_patch(existing["content"], body)
                            art = self.discussion.artefacts.update(
                                title=existing["title"],
                                new_content=patched_content,
                                bump_version=True,
                                active=self.auto_activate,
                                description=desc,
                                category=cat
                            )
                        except Exception as patch_err:
                            ASCIIColors.error(f"[StreamState] Skill artifact patch failed: {patch_err}")
                            art = self.discussion.artefacts.add(
                                title=art_title,
                                artefact_type=ArtefactType.SKILL,
                                content=body,
                                active=self.auto_activate,
                                description=desc,
                                category=cat
                            )
                    else:
                        art = self.discussion.artefacts.add(
                            title=art_title,
                            artefact_type=ArtefactType.SKILL,
                            content=body,
                            active=self.auto_activate,
                            description=desc,
                            category=cat
                        )
                else:
                    art = self.discussion.artefacts.add(
                        title=art_title,
                        artefact_type=ArtefactType.SKILL,
                        content=body,
                        active=self.auto_activate,
                        description=desc,
                        category=cat
                    )

                if art:
                    self.affected_artefacts.append(art)

                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    proc_open = f'\n<processing type="skill" title="{title}">\n'
                    proc_body = f'* 🧠 Skill \'{title}\' captured and saved as discussion artefact.\n'
                    proc_close = f'<!-- status:finished -->\n</processing>\n'
                    proc_block = proc_open + proc_body + proc_close

                    if full_match_text in self.ai_message.content:
                        self.ai_message.content = self.ai_message.content.replace(full_match_text, proc_block)
                    else:
                        self.ai_message.content += proc_block

                    _cb(self.callback, proc_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    _cb(self.callback, proc_body, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                else:
                    if full_match_text in self.ai_message.content:
                        self.ai_message.content = self.ai_message.content.replace(full_match_text, "")

                if self.event_mode.has_callbacks:
                    _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                        "type": "artifact_created",
                        "title": title,
                        "art_type": "skill"
                    })
                return True


        # 5. Multi-tier Context Visibility Management
        elif tag_name in ("unlock_file", "lock_file", "hide_file"):
            self._note_informational_step()
            self._context_tag_dispatched = True

            # ── 🛡️ ENSURE PROCESSING BLOCK IS OPEN ──
            # Context tag dispatches from the flush path must be visible.
            _ctx_action_verb = {
                "unlock_file": "Unlocking",
                "lock_file": "Locking",
                "hide_file": "Hiding",
            }.get(tag_name, "Updating")
            self._ensure_processing_block_open(
                tag_type="context_update",
                title=f"{_ctx_action_verb} context files",
            )

            # ── CONTEXT BUDGET GUARD ──
            # Maximum tokens allowed for a single file to be unlocked into context.
            # Files exceeding this threshold are blocked from FULL visibility to
            # prevent context overflow and empty-response loops.
            _MAX_UNLOCK_TOKENS = 50000

            # Map tag name to target visibility state
            target_visibility = ArtefactVisibility.FULL
            action_verb = "Unlocking"
            if tag_name == "lock_file":
                target_visibility = ArtefactVisibility.TREE_LOCKED
                action_verb = "Locking"
            elif tag_name == "hide_file":
                target_visibility = ArtefactVisibility.HIDDEN
                action_verb = "Hiding"

            targets = [t.strip() for t in body.splitlines() if t.strip()]

            processed_files = []
            already_in_state = []
            not_found = []
            blocked_files = []
            empty_files = []

            for t_file in targets:
                art = _resolve_artefact_for_visibility(self.discussion, t_file)
                if not art:
                    not_found.append(t_file)
                elif tag_name == "unlock_file" and (
                    art.get("type") == "image" or Path(t_file).suffix.lower() in _IMAGE_EXT_MIME
                ):
                    self._hydrate_image_unlock(t_file, art, Path(t_file).suffix.lower(), processed_files)
                elif art.get("visibility") == target_visibility:
                    already_in_state.append(t_file)
                elif target_visibility == ArtefactVisibility.FULL:
                    # ── CONTEXT BUDGET CHECK ──
                    # Check if the file is too large to safely load into context
                    token_count = art.get("token_count", 0)
                    content_len = len(art.get("content", ""))

                    # If token_count is 0 or unreliable, estimate from content length
                    if token_count == 0 and content_len > 0:
                        token_count = content_len // 4

                    if token_count > _MAX_UNLOCK_TOKENS:
                        ASCIIColors.warning(
                            f"[ContextBudgetGuard] Blocked unlock of '{t_file}': "
                            f"~{token_count:,} tokens exceeds limit of {_MAX_UNLOCK_TOKENS:,}."
                        )
                        blocked_files.append((t_file, token_count))
                    else:
                        # Detect empty files so the continuation envelope can
                        # tell the model the file exists but has no content
                        # (otherwise it mistakes the missing body for "not found").
                        _art_content = (art.get("content") or "").strip()
                        if not _art_content:
                            try:
                                _art_content = (
                                    self.discussion.artefacts._read_content_from_disk(art) or ""
                                ).strip()
                            except Exception:
                                _art_content = ""
                        self.discussion.artefacts.set_visibility(t_file, target_visibility)
                        processed_files.append(t_file)
                        if not _art_content:
                            empty_files.append(t_file)
                else:
                    self.discussion.artefacts.set_visibility(t_file, target_visibility)
                    processed_files.append(t_file)

            if processed_files:
                self.discussion.commit()
                # If we unlocked files, mark that we need a continuation round
                if target_visibility == ArtefactVisibility.FULL:
                    self.context_unlock_requested = True
                    self.context_unlocked_files.extend(processed_files)
                    if empty_files:
                        if not hasattr(self, "_empty_files_guidance"):
                            object.__setattr__(self, "_empty_files_guidance", [])
                        self._empty_files_guidance.append(
                            "The following files ARE PRESENT in the workspace but are EMPTY "
                            "(0 bytes / whitespace only) — they were NOT missing: "
                            + ", ".join(f"`{ef}`" for ef in empty_files)
                            + ". Acknowledge that they exist and have no content; do not "
                            "report them as non-existent. Write to them if content is needed."
                        )
            elif already_in_state and target_visibility == ArtefactVisibility.FULL:
                # ── NO-OP UNLOCK MUST STILL CONTINUE THE TURN ──
                # The model emitted <unlock_file> for a file that was ALREADY
                # fully visible (e.g. because the transcript showed only the
                # windowed UI preview of its content and the model assumed the
                # body was not in its context). No visibility change happens —
                # `processed_files` is empty — so the continuation flag would
                # never be set and the turn died on the "true duplicate" break
                # with no `<done/>` and no reply.
                #
                # Mirror the image-unlock path: request a continuation round,
                # flag it as a NO-OP so the loop escalates instead of treating
                # it as forward progress, and tell the model the content is
                # ALREADY in its context so it stops re-unlocking and answers.
                self.context_unlock_requested = True
                self.noop_context_unlock = True
                self.context_unlocked_files.extend(already_in_state)
                if not hasattr(self, "_already_in_state_guidance"):
                    object.__setattr__(self, "_already_in_state_guidance", [])
                self._already_in_state_guidance.append(
                    "The following files are ALREADY fully loaded in your context "
                    "(they were already in the FULL/visible state, so <unlock_file> "
                    "changed nothing): "
                    + ", ".join(f"`{af}`" for af in already_in_state)
                    + ". Their content is ALREADY in your context (in the tool "
                    "result of your previous read, and/or the 'Fully Loaded File "
                    "Contents [C]' region). The windowed '/stripped for brevity/' "
                    "notice you may have seen is ONLY a UI preview of the "
                    "transcript — it does NOT mean the content is missing from "
                    "your context. Do NOT emit <unlock_file> for this file again; "
                    "use the content you already have to continue the task, or "
                    "answer the user and emit <done/>."
                )

            # Build UI feedback inside a processing block
            status_parts = []
            if processed_files:
                status_parts.append(f"✅ {action_verb}: {', '.join(processed_files)}")
            if already_in_state:
                status_parts.append(f"⚠️ Already in target state: {', '.join(already_in_state)}")
            if not_found:
                status_parts.append(f"❌ Not found: {', '.join(not_found)}")
            if blocked_files:
                blocked_desc = "; ".join(
                    f"{bf} (~{tc:,} tokens)" for bf, tc in blocked_files
                )
                status_parts.append(
                    f"🛑 BLOCKED (too large for context): {blocked_desc}. "
                    f"Use a tool (SQL query, grep, or Python script) to extract "
                    f"specific data from this file instead of loading it fully."
                )

            status_line = f"* {action_verb} context files...\n"
            details_block = f"Context Update:\n{'; '.join(status_parts)}\n"
            status_meta = "failure" if (not_found and not processed_files) or blocked_files else "success"

            # The entry interceptor opened the <processing> block; this dispatcher
            # is its single owner for context tags. Close it exactly once.
            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                proc_close = f'{status_line}{details_block}<!-- status:{status_meta} -->\n</processing>\n\n'
                if self._processing_block_open:
                    self.ai_message.content += proc_close
                    _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                else:
                    proc_close_tag = f'\n<processing type="context_update" title="{action_verb} context files">\n'
                    self.ai_message.content += proc_close_tag
                    self.ai_message.content += proc_close
                    _cb(self.callback, proc_close_tag + proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

            if self.event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE, {
                    "action": tag_name.replace("_file", ""),
                    "files": targets,
                    "status": status_meta,
                    "error": None,
                })

            # ── INJECT CONTEXT BUDGET GUIDANCE INTO VIRTUAL HISTORY ──
            # If files were blocked, inject a system message so the LLM knows
            # it must use tools to access that data, not <unlock_file>.
            if blocked_files:
                blocked_names = ", ".join(f"`{bf}`" for bf, _ in blocked_files)
                self.context_unlock_requested = True  # Force continuation so LLM sees the guidance
                self.context_unlocked_files.extend([bf for bf, _ in blocked_files])
                # Store the blocked guidance for the continuation prompt
                if not hasattr(self, '_blocked_files_guidance'):
                    object.__setattr__(self, '_blocked_files_guidance', [])
                self._blocked_files_guidance.append(
                    f"The following files are too large to load into context directly: {blocked_names}. "
                    f"you MUST use a tool (SQL query, grep, or execute_python_code) to extract "
                    f"specific data from these files. Do NOT attempt to <unlock_file> them again."
                )

            return True

        # 5b. Video Generation (Intercepted during streaming)
        elif tag_name == "generate_video":
            if not self.enable_artefacts:
                return True
            return self._handle_generate_video_tag(attrs_str, body)

        elif tag_name == "edit_video":
            if not self.enable_artefacts:
                return True
            return self._handle_edit_video_tag(attrs_str, body)

        elif tag_name == "generate_music":
            if not self.enable_artefacts:
                return True
            return self._handle_generate_music_tag(attrs_str, body)

        elif tag_name == "edit_music":
            if not self.enable_artefacts:
                return True
            return self._handle_edit_music_tag(attrs_str, body)

        elif tag_name == "synthesize_speech":
            if not self.enable_artefacts:
                return True
            return self._handle_synthesize_speech_tag(attrs_str, body)


        # 6. Image Generation / Editing (Intercepted during streaming)
        elif tag_name in ("generate_image", "edit_image"):
            if not self.enable_artefacts:
                return True
            if tag_name == "generate_image":
                return self._handle_generate_image_tag(attrs_str, body)
            raw_title = attrs.get("name") or attrs.get("title") or ""
            title = _normalize_image_workspace_path(
                raw_title, default_stem=f"generated_image_{uuid.uuid4().hex[:6]}"
            )
            # Preserve the LLM-provided name as the canonical artefact title when
            # it is a bare name (no path separators, no image extension): the
            # artefact must be retrievable by the exact name the model used.
            if raw_title and "/" not in raw_title and "\\" not in raw_title \
                    and Path(raw_title).suffix.lower() not in _IMAGE_ALLOWED_EXTS:
                title = raw_title
            prompt = (body or "").strip()
            tti = getattr(self.discussion.lollmsClient, "tti", None)
            if tti is None:
                if bool(getattr(self.discussion.lollmsClient, "tti_model_profiles_registry", None)):
                    ASCIIColors.warning(
                        f"[StreamState] <{tag_name}> tag received but TTI binding failed to initialize. "
                        f"Check TTI profiles in lollms-config."
                    )
                else:
                    ASCIIColors.warning(
                        f"[StreamState] <{tag_name}> tag received but no TTI model profiles are configured."
                    )
                
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    failure_block = (
                        f"\n* ⚠️ Image generation requested ('{title}'), but no image engine is "
                        f"available in this session. Nothing was generated.\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                return True

            # ── 📐 DIMENSION PASS-THROUGH (OPTIONAL CONTRACT) ──
            # width/height are OPTIONAL. When the LLM omits them, they stay None
            # and are forwarded as absent to the TTI engine, which then renders
            # the edit at the SOURCE image's native dimensions. Only an explicit
            # (and valid) attribute value is clamped into the engine's supported
            # range; a malformed value is treated as "unspecified" (None), never
            # silently coerced to a default that would resize the source.
            width: Optional[int] = None
            height: Optional[int] = None
            explicit_size_requested = False
            if "width" in attrs:
                try:
                    width = max(64, min(int(attrs["width"]), 4096))
                    explicit_size_requested = True
                except (TypeError, ValueError):
                    width = None
            if "height" in attrs:
                try:
                    height = max(64, min(int(attrs["height"]), 4096))
                    explicit_size_requested = True
                except (TypeError, ValueError):
                    height = None

            if tag_name == "edit_image" and not prompt:
                failure_block = (
                    f"\n* ⚠️ Image edit requested ('{title}'), but no editing instructions were "
                    f"provided inside the tag. Nothing was modified.\n"
                    f"<!-- status:failure -->\n</processing>\n"
                )
                self.ai_message.content += failure_block
                _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = False
                return True
            if tag_name == "generate_image" and not prompt:
                prompt = title

            # ── 🖼️ MULTI-SOURCE RESOLUTION (<edit_image sources="a.png, b.png">) ──
            # `sources` is a comma-separated list of workspace image references.
            # Each is hydrated independently (DB pixels → disk twin). When absent,
            # the legacy single-source chain applies (title → disk → last active).
            sources_attr = (attrs.get("sources") or attrs.get("source") or "").strip()
            resolved_sources: List[str] = []
            missing_sources: List[str] = []
            if tag_name == "edit_image":
                resolved_sources, missing_sources = self._resolve_edit_image_sources(title, sources_attr)
                if resolved_sources:
                    src_names = sources_attr.split(",") if sources_attr else [title]
                    src_names = [s.strip() for s in src_names if s.strip()]
                    ASCIIColors.info(
                        f"[StreamState] <edit_image> resolved {len(resolved_sources)} source image(s): "
                        f"{', '.join(src_names)}"
                        + (f" (missing: {', '.join(missing_sources)})" if missing_sources else "")
                    )

            # ── 📐 ASPECT-RATIO NOTE (NON-BLOCKING) ──
            # With the dimension pass-through contract, an omitted width/height is
            # forwarded as absent and the engine renders at the source image's
            # native dimensions. A size/aspect-change prompt without explicit
            # dimensions is therefore NOT a silent failure: the engine applies
            # the requested transform at the source size (or keeps it if the
            # provider cannot resize). We log a note for observability but do NOT
            # reject the dispatch — the user's intent (edit the existing image)
            # is honored and the source dimensions are preserved.
            if (
                tag_name == "edit_image"
                and not explicit_size_requested
                and resolved_sources
                and self._prompt_requests_size_change(prompt)
            ):
                ASCIIColors.info(
                    "[StreamState] <edit_image> prompt requests a size/aspect change "
                    "with no explicit width/height — proceeding at the source image's "
                    "native dimensions (pass-through contract)."
                )

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                if tag_name == "generate_image":
                    status_line = (
                        f"* 🎨 Generating image '{title}' ({width}×{height}) via the image engine...\nPrompt:{prompt}\n"
                    )
                elif sources_attr:
                    src_display = ", ".join(s.strip() for s in sources_attr.split(",") if s.strip())
                    status_line = (
                        f"* 🎨 Editing image '{title}' from {len(resolved_sources)} source(s) "
                        f"[{src_display}] with the image engine...\nPrompt:{prompt}\n"
                    )
                else:
                    status_line = (
                        f"* 🎨 Editing image '{title}' with the image engine...\nPrompt:{prompt}\n"
                    )
                self.ai_message.content += status_line
                _cb(self.callback, status_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = True

            img_b64 = None
            generation_error = None
            assert tti is not None  # guarded above; narrows Optional for the analyzer
            try:
                if tag_name == "generate_image":
                    img_bytes = tti.generate_image(prompt=prompt, width=width, height=height)
                else:
                    if not resolved_sources:
                        missing_hint = (
                            f" Missing or unreadable source(s): {', '.join(missing_sources)}."
                            if missing_sources
                            else ""
                        )
                        raise ValueError(
                            f"No source image available to edit for '{title}'.{missing_hint} "
                            f"Use the sources attribute (e.g. sources=\"a.png, b.png\") or ensure "
                            f"the named image exists in the workspace."
                        )
                    if explicit_size_requested:
                        # At least one dimension was explicitly provided. Pass both
                        # (the unspecified one falls back to the source's native
                        # value on the engine side) so the requested size is honored.
                        img_bytes = tti.edit_image(
                            images=resolved_sources, prompt=prompt,
                            width=width, height=height,
                        )
                    else:
                        # No dimensions specified: forward as absent so the engine
                        # edits at the SOURCE image's native dimensions.
                        img_bytes = tti.edit_image(images=resolved_sources, prompt=prompt)
                if img_bytes:
                    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
            except Exception as gen_ex:
                trace_exception(gen_ex)
                generation_error = _sanitize_host_paths(str(gen_ex))

            if img_b64:
                img_bytes = base64.b64decode(img_b64)
                # ── 📁 AS-IS PHYSICAL ARTEFACT PERSISTENCE ──
                # The image lives ONLY as a physical file in the discussion workspace
                # (subfolders included). The DB record is a metadata card with NO
                # pixel data: pixels are hydrated from disk on demand via
                # <unlock_file> (see _hydrate_image_unlock).
                ws_root = _resolve_tool_workspace_root(self.discussion)
                img_rel_path = _normalize_image_workspace_path(title)
                img_disk_path = ws_root / img_rel_path
                disk_write_error = None
                try:
                    img_disk_path.parent.mkdir(parents=True, exist_ok=True)
                    img_disk_path.write_bytes(img_bytes)
                except Exception as write_ex:
                    disk_write_error = _sanitize_host_paths(str(write_ex))
                    ASCIIColors.warning(
                        f"[StreamState] Failed to write image '{img_rel_path}' to disk: {disk_write_error}"
                    )

                if disk_write_error is None:
                    # ── AS-IS REGISTRATION (NO DB PIXELS) ──
                    # Metadata card only: the physical file is the single source of truth.
                    # SINGLE_ROUND: the LLM sees the image on the next round (to verify
                    # the result and decide whether to edit it), then the payload is
                    # auto-demoted to TREE_UNLOCKABLE by build_artefacts_context_zone().
                    meta_card = (
                        f"### Image: `{img_rel_path}`\n\n"
                        f"Generated via the image engine.\n"
                        f"- **Type**: Image (AS-IS physical artefact)\n"
                        f"- **Prompt**: {prompt[:200]}\n"
                        f"- **Dimensions**: {width}×{height}\n"
                        f"- **Location**: `./{img_rel_path}`\n\n"
                        f"> **Action**: The image is saved in the workspace. Reference it directly in your "
                        f"answer with `![](./{img_rel_path})` (markdown) or `./{img_rel_path}` (plain path). "
                        f"To view its pixels in a later turn, emit `<unlock_file>{img_rel_path}</unlock_file>`."
                    )
                    art = self.discussion.artefacts.add(
                        title=img_rel_path,
                        artefact_type="image",
                        content=meta_card,
                        images=[img_b64],
                        image_media_types=["image/png"],
                        active=self.auto_activate,
                        visibility=ArtefactVisibility.SINGLE_ROUND
                    )
                else:
                    # Disk write failed: fall back to DB-pixel persistence so the
                    # image is not lost entirely. SINGLE_ROUND keeps the payload
                    # visible for one round, then frees it.
                    ASCIIColors.warning(
                        "[StreamState] Disk write failed — falling back to DB pixel persistence."
                    )
                    art = self.discussion.artefacts.add(
                        title=img_rel_path,
                        artefact_type="image",
                        content=f"### Image: '{prompt[:200]}'\n\n<artefact_image id=\"{img_rel_path}::0\" />",
                        images=[img_b64],
                        image_media_types=["image/png"],
                        active=self.auto_activate,
                        visibility=ArtefactVisibility.SINGLE_ROUND
                    )
                if art:
                    self.affected_artefacts.append(art)
                    self.discussion._turn_actions_log.append({
                        "action": "artifact_created",
                        "title": img_rel_path,
                        "type": "image",
                        "round": getattr(self.discussion, "_current_round", 0)
                    })
                    if hasattr(self.discussion, "commit"):
                        self.discussion.commit()

                # ── 🖼️ AS-IS VISION ATTACHMENT ──
                # Record the pixels for the next round's vision context. The
                # physical file is the source of truth; the DB keeps only the
                # metadata card. Vision-capable models get the real pixels.
                self.generated_image_pixels.append((img_rel_path, img_b64))

                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    saved_to = f"`./{img_rel_path}`" if disk_write_error is None else "the artefact store (disk write failed)"
                    client = getattr(self.discussion, "lollmsClient", None)
                    has_vision_now = False
                    if client is not None and hasattr(client, "has_vision_capability"):
                        try:
                            has_vision_now = bool(client.has_vision_capability())
                        except Exception:
                            has_vision_now = False
                    vision_note = (
                        f"\n* 👁️ The image's pixels are attached to your context as a real image — look at it to verify the result.\n"
                        if has_vision_now else
                        f"\n* ℹ️ Your active model has no vision capability: you cannot see this image. Do not claim to have verified it visually.\n"
                    )
                    result_block = (
                        f"* ✅ Image '{img_rel_path}' generated and saved to {saved_to}.\n"
                        f"{vision_note}"
                        f"<!-- status:success -->\n</processing>\n"
                    )
                    self.ai_message.content += result_block
                    _cb(self.callback, result_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                    self._bump_workspace_revision()

                anchor = f'![{Path(img_rel_path).stem}](./{img_rel_path})'
                self.ai_message.content += f"\n\n{anchor}\n"
                _cb(self.callback, f"\n\n{anchor}\n", MSG_TYPE.MSG_TYPE_CHUNK)

                if self.event_mode.has_callbacks:
                    _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                        "type": "artifact_created",
                        "title": title,
                        "art_type": "image"
                    })
            else:
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    reason = generation_error or "The image engine returned no data."
                    missing_note = (
                        f" Unresolved source image(s): {', '.join(missing_sources)}. "
                        f"Verify the exact file names in the Workspace Directory Tree."
                        if (tag_name == "edit_image" and missing_sources) else ""
                    )
                    failure_block = (
                        f"\n* ❌ Image '{title}' could not be generated. Reason: {reason}{missing_note}\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False

            self._action_dispatched = True
            return True

        # 7. Sub-Agent Spawning via <agent> tag (functional tag, NOT a tool call)
        elif tag_name == "agent":
            from lollms_client.lollms_agentic.sub_agent_spawner import (
                parse_agent_tag as _parse_agent_tag,
                repair_agent_tag_body as _repair_agent_tag_body,
            )

            full_opening_tag = attrs_str if attrs_str.startswith("<") else f"<{attrs_str}>"
            agent_config = _parse_agent_tag(full_opening_tag, body)
            if agent_config is None:
                repaired_task, repair_notes = _repair_agent_tag_body(full_opening_tag, body)
                if repaired_task:
                    agent_config = _parse_agent_tag(full_opening_tag, repaired_task)
                    if agent_config is not None and repair_notes:
                        ASCIIColors.info(
                            "[StreamState] Agent tag auto-repaired ("
                            + "; ".join(repair_notes)
                            + "); proceeding with delegated spawn."
                        )

            if agent_config is None:
                self._last_dispatch_failed = True
                self._last_failure_kind = "agent_tag"
                self._action_dispatched = True
                failure_block = (
                    '\n<processing type="agent_spawn" title="Invalid agent tag">\n'
                    "* ❌ The `<agent>` block was malformed: no `<task>` XML body found.\n"
                    "* Expected syntax (must contain a `<task>...</task>` XML block):\n"
                    "<agent name=\"worker\" system_prompt=\"...\" max_rounds=\"8\">\n"
                    "<task>\n"
                    "Self-contained instructions for the specialist.\n"
                    "</task>\n"
                    "<context_files>\n"
                    "filename.ext\n"
                    "</context_files>\n"
                    "</agent>\n"
                    "* Plain-text `=== TASK ===` wrappers are NOT valid inside `<agent>`; "
                    "the task MUST be wrapped in `<task>` XML tags.\n"
                    '<!-- status:failure -->\n</processing>\n'
                )
                self.ai_message.content += failure_block
                _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                return True

            self.sub_agent_payload = {
                "config": agent_config,
                "worker_index": int(getattr(self.discussion, "_worker_counter", 0)) + 1,
            }
            return True

        # 7b. Orchestrator→Worker Delegation (legacy <delegate>)
        elif tag_name in ("delegate", "task_block"):
            self.delegation_payload = {
                "opening_tag": attrs_str,
                "body": body,
            }
            return True

        # 8. Lollms Form Parsing and Injection
        elif tag_name == "lollms_form":
            if not self.enable_forms:
                return True

            form_descriptor = _parse_form_xml(attrs_str, body)
            if form_descriptor:
                form_id = form_descriptor.get("id")
                if hasattr(self.discussion, '_get_pending_forms'):
                    self.discussion._get_pending_forms()[form_id] = form_descriptor

                _cb(self.callback, json.dumps(form_descriptor), MSG_TYPE.MSG_TYPE_FORM_READY, form_descriptor)

            # Pass through the raw XML directly to the message content and UI
            # so the frontend application can render the form natively.
            self.ai_message.content += full_match_text
            _cb(self.callback, full_match_text, MSG_TYPE.MSG_TYPE_CHUNK)
            self._action_dispatched = True
            return True

        return True

    def was_action_dispatched(self) -> bool:
        """Returns True if a functional tag was fully dispatched during this generation turn.

        PURE PREDICATE — must never mutate state.

        HISTORY / BUG FIX: this method used to *destructively* clear
        ``_last_dispatch_had_error`` / ``_last_dispatch_failed`` /
        ``_last_failure_kind`` on read. The intent was to keep a stale error
        from making a round that truly dispatched look unproductive. But the
        round body calls this predicate at MULTIPLE points (the silent-stop
        guard at ~12013 and the failed-dispatch handler at ~12423). The first
        call wiped the failure flags, so by the time the failed-dispatch handler
        read ``was_last_dispatch_failed()`` it always saw False → the
        correction block was skipped entirely → a failed SEARCH/REPLACE patch
        silently ended the turn with no ``<done/>`` and no continuation.

        The flags are already fresh every round because ``_StreamState`` is
        reconstructed per round (its ``__init__`` sets them to False/None), so
        no stale-error protection is needed here. Clearing on a *successful*
        dispatch is handled at the dispatch seam, not on predicate reads.
        """
        return self._action_dispatched

    def was_done_detected(self) -> bool:
        """Returns True if the LLM emitted the <done/> termination tag."""
        return self._done_detected

    def was_last_dispatch_failed(self) -> bool:
        """Returns True if the last dispatched artifact tag failed.

        Answers True when EITHER of the two flags is set:
          - ``_last_dispatch_had_error`` (canonical, set by ``_record_dispatch_error``).
          - ``_last_dispatch_failed`` (legacy sibling, set by the truncated-artifact
            interceptor and other non-``<artifact>`` failure paths).

        The two flags exist because the codebase evolved two independent failure
        detectors (patch mismatch vs. truncation/refusal). Unifying the read here
        - rather than rewriting all 16+ writers - keeps every existing detector
        honored by the single public query the LOOP consumes.
        """
        return bool(
            getattr(self, "_last_dispatch_had_error", False)
            or getattr(self, "_last_dispatch_failed", False)
        )

    def _record_dispatch_error(self, message: str) -> None:
        """Mark the last dispatch as failed and stash a user-facing diagnostic message.

        This is called from paths where a functional tag WAS attempted and failed
        (e.g. an empty-body artifact/patch). Such a round is a *dispatched* action,
        not a text-only round, so ``_action_dispatched`` is set True here too. This
        ensures the chat loop's failed-dispatch handler (which gates on
        ``was_action_dispatched()``) injects a retry correction and continues rather
        than the silent-stop guard ending the turn prematurely.

        Sets BOTH failure flags so that callers reading ``was_last_dispatch_failed()``
        and callers reading the individual attributes observe the same state.
        """
        self._last_dispatch_had_error = True
        self._last_dispatch_failed = True
        self._last_dispatch_user_message = message or "Artefact operation failed."
        # A dispatch was ATTEMPTED and failed → this round is a dispatched action,
        # not a text-only round. Registering it here makes `was_action_dispatched()`
        # True so the chat loop's failed-dispatch handler injects a retry correction
        # and continues, rather than the silent-stop guard ending the turn.
        self._action_dispatched = True

    def was_tool_refusal_detected(self) -> bool:
        """Returns True if a <tool> dispatch was refused for a tool-less agent tier."""
        return self._tool_refusal_detected

    def _parse_presentation_markdown(self, body: str) -> List[Dict[str, Any]]:
        """Parses an <artifact type="presentation"> markdown body into slide specs."""
        slides: List[Dict[str, Any]] = []
        current: Optional[Dict[str, Any]] = None
        for raw_line in (body or "").splitlines():
            line = raw_line.rstrip()
            slide_match = re.match(r'^#{2,3}\s*(?:Slide\s*\d+\s*[:.]?\s*)?(.*)$', line, re.IGNORECASE)
            if slide_match:
                if current is not None:
                    slides.append(current)
                current = {"title": slide_match.group(1).strip(), "bullets": []}
                continue
            if current is None:
                continue
            bullet_match = re.match(r'^\s*[-*•]\s+(.*)$', line)
            if bullet_match:
                current["bullets"].append(bullet_match.group(1).strip())
                continue
            text_match = re.match(r'^\*\*[^*]+\*\*\s*:\s*(.*)$', line)
            if text_match and text_match.group(1).strip():
                current["bullets"].append(text_match.group(1).strip())
        if current is not None:
            slides.append(current)
        return slides

    def _dispatch_office_artifact(self, title: str, atype: str, body: str) -> bool:
        """Builds a real Office file from an <artifact> dispatch via the office_files_builder sandbox."""
        lcp_binding = getattr(self.discussion.lollmsClient, "tools", None)
        office_builder = None
        if lcp_binding is not None:
            for tool_def in getattr(lcp_binding, "discovered_tools", []) or []:
                if tool_def.get("name") == "build_office_presentation":
                    office_builder = tool_def.get("callable")
                    break

        build_result: Optional[Dict[str, Any]] = None
        if office_builder is not None and atype in ("presentation", "pptx", "powerpoint"):
            slide_specs = self._parse_presentation_markdown(body)
            if slide_specs:
                try:
                    build_result = office_builder(
                        file=title,
                        slides=slide_specs,
                        discussion_instance=self.discussion,
                        lollms_client_instance=self.discussion.lollmsClient,
                    )
                except Exception as build_ex:
                    trace_exception(build_ex)
                    build_result = {"success": False, "error": _sanitize_host_paths(str(build_ex))}

        if build_result is not None and build_result.get("success"):
            art = self.discussion.artefacts.add(
                title=title,
                artefact_type=atype,
                content=body,
                active=self.auto_activate,
            )
            if art:
                self.affected_artefacts.append(art)
                self.discussion._turn_actions_log.append({
                    "action": "artifact_created",
                    "title": title,
                    "type": atype,
                    "round": getattr(self.discussion, "_current_round", 0),
                })
            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                proc_close = (
                    f"* ✅ Real Office file '{title}' built via the office sandbox "
                    f"({len(build_result.get('file_name', '')) and build_result.get('file_name') or title}).\n"
                    f"<!-- status:success -->\n</processing>\n"
                )
                self.ai_message.content += proc_close
                _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = False
            return True

        # ── FAILURE / TOOLSET UNAVAILABLE: reject with the corrective recipe ──
        self._last_dispatch_failed = True
        # Register the rejected attempt as a dispatched action so the chat
        # loop routes it through the failed-dispatch correction handler
        # (retry + continue) rather than the silent-stop guard.
        self._action_dispatched = True
        self._last_failure_kind = "office_artifact_text_rejected"
        ASCIIColors.warning(
            f"[StreamState] <artifact> dispatch for Office file '{title}' rejected: "
            "artifact tags cannot produce binary Office files."
        )
        if self._processing_block_open:
            proc_close = (
                f"* ⚠️ REJECTED: '{title}' is an Office file. An <artifact> tag writes plain text — "
                f"it can NEVER produce a valid .pptx/.docx/.xlsx. Use the office tools instead:\n"
                f"  - `tool_office_build` (create) / `tool_office_edit` (modify) / `tool_office_read` (inspect)\n"
                f"  - Example: <tool name=\"tool_office_build\">\n<file>{title}</file>\n<recipe>...</recipe>\n</tool>\n"
                f"<!-- status:failure -->\n</processing>\n"
            )
            self.ai_message.content += proc_close
            _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
            self._processing_block_open = False
        return True

    def _handle_generate_image_tag(self, tag_str: str, body: str) -> bool:
        """Handles a closed <generate_image> tag: TTI call → artefact persistence.

        Defensive by contract: never raises. TTI absence/failure degrades to a
        warning + return; the stream must survive any backend shape (raw bytes,
        base64 str, dict payload, or result object).
        """
        try:
            attrs = {m.group(1).lower(): m.group(2) for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', tag_str)}
            name = attrs.get("name") or attrs.get("title")
            if not name:
                sanitized_body = re.sub(r'[^a-zA-Z0-9_-]+', '_', (body or "").strip())[:24].strip('_')
                name = sanitized_body or f"image_{uuid.uuid4().hex[:8]}"
            prompt = (body or "").strip() or name

            # ── 📐 DIMENSION PASS-THROUGH (OPTIONAL CONTRACT) ──
            # Same contract as the sibling <edit_image> branch: width/height are
            # optional; an explicit value is clamped, a malformed one is treated
            # as unspecified (absent) rather than coerced to a default.
            width: Optional[int] = None
            height: Optional[int] = None
            if "width" in attrs:
                try:
                    width = max(64, min(int(attrs["width"]), 4096))
                except (TypeError, ValueError):
                    width = None
            if "height" in attrs:
                try:
                    height = max(64, min(int(attrs["height"]), 4096))
                except (TypeError, ValueError):
                    height = None

            disc = self.discussion
            client = getattr(disc, "lollmsClient", None) or getattr(disc, "lollms_client", None)
            tti = _ensure_media_binding(client, "tti")
            if tti is None or not callable(getattr(tti, "generate_image", None)):
                ASCIIColors.warning(
                    "[generate_image] No usable TTI binding available — image generation skipped."
                )
                return True

            try:
                result = tti.generate_image(prompt, width=width, height=height)
            except TypeError:
                # Some bindings accept only a positional prompt.
                result = tti.generate_image(prompt)
            images_b64: List[str] = []

            def _strip_data_url(s: str) -> str:
                return re.sub(r'^data:image/[^;]+;base64,', '', s)

            if isinstance(result, (bytes, bytearray)):
                images_b64.append(base64.b64encode(bytes(result)).decode("utf-8"))
            elif isinstance(result, str) and result.strip():
                images_b64.append(_strip_data_url(result.strip()))
            elif isinstance(result, dict):
                for key in ("image", "images", "bytes", "data", "b64", "b64_json"):
                    value = result.get(key)
                    if isinstance(value, (bytes, bytearray)):
                        images_b64.append(base64.b64encode(bytes(value)).decode("utf-8"))
                        break
                    if isinstance(value, str) and value.strip():
                        images_b64.append(_strip_data_url(value.strip()))
                        break
                    if isinstance(value, list) and value:
                        first = value[0]
                        if isinstance(first, (bytes, bytearray)):
                            images_b64.append(base64.b64encode(bytes(first)).decode("utf-8"))
                        elif isinstance(first, str) and first.strip():
                            images_b64.append(_strip_data_url(first.strip()))
                        break
            else:
                first_image_bytes = getattr(result, "first_image_bytes", None)
                if callable(first_image_bytes):
                    try:
                        raw = first_image_bytes()
                        if isinstance(raw, (bytes, bytearray)) and raw:
                            images_b64.append(base64.b64encode(bytes(raw)).decode("utf-8"))
                    except Exception:
                        pass
                if not images_b64:
                    images_attr = getattr(result, "images", None)
                    if isinstance(images_attr, list) and images_attr:
                        first = images_attr[0]
                        if isinstance(first, (bytes, bytearray)):
                            images_b64.append(base64.b64encode(bytes(first)).decode("utf-8"))
                        elif isinstance(first, str) and first.strip():
                            images_b64.append(_strip_data_url(first.strip()))

            if not images_b64:
                ASCIIColors.warning("[generate_image] TTI returned no usable image data.")
                return True

            # ── 📁 AS-IS PHYSICAL PERSISTENCE (CRITICAL FIX) ──
            # The image MUST exist as a physical file in the discussion workspace.
            # Without a disk twin, the DB↔disk reconciliation sync purges the
            # record on the next pass (the artifact "disappears after first sync").
            #
            # ⚠️ ONE artefacts.add() ONLY — the single source of truth for both
            # the DB record and the disk twin. (A former "raw-name registration"
            # block created a SECOND artefact with a random `generated_image_<uuid8>`
            # title whenever the tag carried no name/title attribute, producing a
            # phantom chip next to the real image in the UI.)
            img_rel_path = _normalize_image_workspace_path(
                name, default_stem=f"generated_image_{uuid.uuid4().hex[:6]}"
            )
            img_bytes = base64.b64decode(images_b64[0])
            ws_root = _resolve_tool_workspace_root(disc)
            img_disk_path = ws_root / img_rel_path
            disk_write_error = None
            try:
                img_disk_path.parent.mkdir(parents=True, exist_ok=True)
                img_disk_path.write_bytes(img_bytes)
            except Exception as write_ex:
                disk_write_error = _sanitize_host_paths(str(write_ex))
                ASCIIColors.warning(
                    f"[generate_image] Failed to write image '{img_rel_path}' to disk: {disk_write_error}"
                )

            meta_card = (
                f"### Image: `{img_rel_path}`\n\n"
                f"Generated via the image engine.\n"
                f"- **Type**: Image (AS-IS physical artefact)\n"
                f"- **Prompt**: {prompt[:200]}\n"
                f"- **Location**: `./{img_rel_path}`\n\n"
                f"> **Action**: The image is saved in the workspace. Reference it directly in your "
                f"answer with `![](./{img_rel_path})` (markdown) or `./{img_rel_path}` (plain path). "
                f"To view its pixels in a later turn, emit `<unlock_file>{img_rel_path}</unlock_file>`."
            )

            # ── 🗂️ CANONICAL ARTEFACT TITLE (SINGLE REGISTRATION) ──
            # Keep the exact `name` attribute the LLM used when it is a bare
            # name (e.g. "apple") so `artefacts.get("apple")` resolves (test
            # contract + LLM mental model). Nested paths or names that already
            # carry an image extension use the normalized workspace path.
            #
            # NOTE: the meta card advertises `<unlock_file>{img_rel_path}</unlock_file>`,
            # which differs from this bare title by the extension. That is fine:
            # `<unlock_file>` resolution goes through the tolerant
            # `_resolve_artefact_for_visibility` (extension / `./` / case
            # variants), never through the exact-match `artefacts.get()`.
            artefact_title = img_rel_path
            if (
                name
                and "/" not in name
                and "\\" not in name
                and Path(name).suffix.lower() not in _IMAGE_ALLOWED_EXTS
            ):
                artefact_title = name

            # ── 🖼️ SINGLE-ROUND VISIBILITY (DEFAULT FOR GENERATED IMAGES) ──
            # The image is visible to the LLM for exactly ONE round (so it can
            # verify the result and decide whether to edit it), then
            # build_artefacts_context_zone() auto-demotes it to TREE_UNLOCKABLE
            # and the base64 payload is freed from context. The LLM can still
            # request a permanent load via <unlock_file> or visibility="full".
            art = disc.artefacts.add(
                title=artefact_title,
                artefact_type=ArtefactType.IMAGE,
                content=meta_card,
                file_ext=".png",
                images=images_b64,
                image_media_types=["image/png"],
                active=bool(getattr(self, "auto_activate", True)),
                visibility=ArtefactVisibility.SINGLE_ROUND,
                physical_data=img_bytes if disk_write_error is None else None,
                logical_content=meta_card,
            )
            if disk_write_error is None:
                self._bump_workspace_revision()
            if art:
                if not hasattr(self, "affected_artefacts"):
                    self.affected_artefacts = []
                self.affected_artefacts.append(art)
                turn_arts = getattr(disc, "_affected_artefacts_this_turn", None)
                if isinstance(turn_arts, list):
                    turn_arts.append(art)
                # ── 🖼️ AS-IS VISION ATTACHMENT ──
                # Record the pixels for the next round's vision context so
                # vision-capable models can verify the generated result.
                if not hasattr(self, "generated_image_pixels"):
                    self.generated_image_pixels = []
                self.generated_image_pixels.append((img_rel_path, images_b64[0]))
                if getattr(disc, "_turn_actions_log", None) is not None:
                    disc._turn_actions_log.append({
                        "action": "artifact_created",
                        "title": img_rel_path,
                        "type": "image",
                        "round": getattr(disc, "_current_round", 0)
                    })
                if getattr(disc, "_is_db_backed", False):
                    try:
                        disc.commit()
                    except Exception:
                        pass

            if getattr(self, "forward_artefact_chunks", False):
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_INFO, {"type": "artefact_image_generated", "title": name})
            return True
        except Exception as ex:
            trace_exception(ex)
            ASCIIColors.error(f"[generate_image] Failed to create image artefact: {ex}")
            return True

    def _handle_generate_video_tag(self, tag_str: str, body: str) -> bool:
        """Handles a closed <generate_video> tag: TTV call → artefact persistence.

        Defensive by contract: never raises. TTV absence/failure degrades to a
        warning + return; the stream must survive any backend shape (raw bytes,
        base64 str, dict payload, or result object).
        """
        try:
            attrs = {m.group(1): m.group(2) for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', tag_str)}
            raw_name = attrs.get("name") or attrs.get("title")
            if not raw_name:
                sanitized_body = re.sub(r'[^a-zA-Z0-9_-]+', '_', (body or "").strip())[:24].strip('_')
                raw_name = (sanitized_body or f"video_{uuid.uuid4().hex[:8]}") + ".mp4"
            if not raw_name.lower().endswith((".mp4", ".webm", ".mov", ".gif")):
                raw_name = raw_name + ".mp4"
            prompt = (body or "").strip() or raw_name

            disc = self.discussion
            client = getattr(disc, "lollmsClient", None) or getattr(disc, "lollms_client", None)
            ttv = _ensure_media_binding(client, "ttv")
            if ttv is None or not callable(getattr(ttv, "generate_video", None)):
                ASCIIColors.warning(
                    "[generate_video] No usable TTV binding available — video generation skipped."
                )
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    failure_block = (
                        f"\n* ⚠️ Video generation requested ('{raw_name}'), but no video engine is "
                        f"available in this session. Nothing was generated.\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                return True

            # ── 📐 OPTIONAL PARAMETER PASS-THROUGH ──
            # duration/width/height/fps/seed are forwarded only when present and
            # valid; malformed values are dropped (never coerced to a default that
            # would silently change the user's intent).
            gen_kwargs: Dict[str, Any] = {}
            for int_key in ("duration", "width", "height", "fps", "seed", "num_frames", "num_inference_steps"):
                if int_key in attrs:
                    try:
                        gen_kwargs[int_key] = int(attrs[int_key])
                    except (TypeError, ValueError):
                        pass
            if "negative_prompt" in attrs:
                gen_kwargs["negative_prompt"] = attrs["negative_prompt"]

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                status_line = (
                    f"* 🎬 Generating video '{raw_name}' via the video engine...\nPrompt:{prompt}\n"
                )
                self.ai_message.content += status_line
                _cb(self.callback, status_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = True

            video_bytes: Optional[bytes] = None
            generation_error: Optional[str] = None
            try:
                result = ttv.generate_video(prompt, **gen_kwargs)
                if isinstance(result, (bytes, bytearray)):
                    video_bytes = bytes(result)
                elif isinstance(result, str) and result.strip():
                    video_bytes = base64.b64decode(re.sub(r'^data:video/[^;]+;base64,', '', result.strip()))
                elif isinstance(result, dict):
                    for key in ("video", "video_bytes", "bytes", "data", "b64"):
                        value = result.get(key)
                        if isinstance(value, (bytes, bytearray)):
                            video_bytes = bytes(value)
                            break
                        if isinstance(value, str) and value.strip():
                            video_bytes = base64.b64decode(
                                re.sub(r'^data:video/[^;]+;base64,', '', value.strip())
                            )
                            break
            except Exception as gen_ex:
                trace_exception(gen_ex)
                generation_error = _sanitize_host_paths(str(gen_ex))

            if not video_bytes:
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    reason = generation_error or "The video engine returned no data."
                    failure_block = (
                        f"\n* ❌ Video '{raw_name}' could not be generated. Reason: {reason}\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                return True

            # ── 📁 AS-IS PHYSICAL PERSISTENCE ──
            # The video lives as a physical file in the discussion workspace; the
            # DB record is a metadata card. Pixels/frames are not stored in the DB.
            ws_root = _resolve_tool_workspace_root(disc)
            video_rel_path = raw_name.replace("\\", "/").strip().lstrip("/")
            video_disk_path = ws_root / video_rel_path
            disk_write_error = None
            try:
                video_disk_path.parent.mkdir(parents=True, exist_ok=True)
                video_disk_path.write_bytes(video_bytes)
            except Exception as write_ex:
                disk_write_error = _sanitize_host_paths(str(write_ex))
                ASCIIColors.warning(
                    f"[generate_video] Failed to write video '{video_rel_path}' to disk: {disk_write_error}"
                )

            meta_card = (
                f"### Video: `{video_rel_path}`\n\n"
                f"Generated via the video engine.\n"
                f"- **Type**: Video (AS-IS physical artefact)\n"
                f"- **Prompt**: {prompt[:200]}\n"
                f"- **Location**: `./{video_rel_path}`\n\n"
                f"> **Action**: The video is saved in the workspace. Reference it directly in your "
                f"answer with `[video](./{video_rel_path})` or `./{video_rel_path}` (plain path)."
            )

            art = disc.artefacts.add(
                title=video_rel_path,
                artefact_type="video",
                content=meta_card,
                file_ext=Path(video_rel_path).suffix or ".mp4",
                version=1,
                read_only=False,
                physical_data=video_bytes if disk_write_error is None else None,
                logical_content=meta_card,
            )
            if disk_write_error is None:
                self._bump_workspace_revision()
            if art:
                if not hasattr(self, "affected_artefacts"):
                    self.affected_artefacts = []
                self.affected_artefacts.append(art)
                turn_arts = getattr(disc, "_affected_artefacts_this_turn", None)
                if isinstance(turn_arts, list):
                    turn_arts.append(art)
                if getattr(disc, "_turn_actions_log", None) is not None:
                    disc._turn_actions_log.append({
                        "action": "artifact_created",
                        "title": video_rel_path,
                        "type": "video",
                        "round": getattr(disc, "_current_round", 0),
                    })
                if getattr(disc, "_is_db_backed", False):
                    try:
                        disc.commit()
                    except Exception:
                        pass

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                saved_to = f"`./{video_rel_path}`" if disk_write_error is None else "the artefact store (disk write failed)"
                result_block = (
                    f"* ✅ Video '{video_rel_path}' generated and saved to {saved_to}.\n"
                    f"<!-- status:success -->\n</processing>\n"
                )
                self.ai_message.content += result_block
                _cb(self.callback, result_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = False

            anchor = f"[🎬 {Path(video_rel_path).stem}](./{video_rel_path})"
            self.ai_message.content += f"\n\n{anchor}\n"
            _cb(self.callback, f"\n\n{anchor}\n", MSG_TYPE.MSG_TYPE_CHUNK)

            if self.event_mode.has_callbacks:
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                    "type": "artifact_created",
                    "title": video_rel_path,
                    "art_type": "video",
                })
            return True
        except Exception as ex:
            trace_exception(ex)
            ASCIIColors.error(f"[generate_video] Failed to create video artefact: {ex}")
            return True

    def _decode_media_bytes(self, result: Any, media_prefix: str) -> Optional[bytes]:
        """Normalizes a media engine result (bytes / base64 str / dict) to raw bytes.

        Returns None when the payload is absent or undecodable. Never raises.
        """
        try:
            if isinstance(result, (bytes, bytearray)):
                return bytes(result)
            if isinstance(result, str) and result.strip():
                return base64.b64decode(
                    re.sub(rf'^data:{media_prefix}/[^;]+;base64,', '', result.strip())
                )
            if isinstance(result, dict):
                for key in ("video", "video_bytes", "audio", "audio_bytes", "bytes", "data", "b64"):
                    value = result.get(key)
                    if isinstance(value, (bytes, bytearray)):
                        return bytes(value)
                    if isinstance(value, str) and value.strip():
                        return base64.b64decode(
                            re.sub(rf'^data:{media_prefix}/[^;]+;base64,', '', value.strip())
                        )
        except Exception:
            return None
        return None

    def _persist_media_artifact(
        self,
        media_bytes: bytes,
        rel_name: str,
        media_kind: str,
        default_ext: str,
        prompt_summary: str,
        anchor_label: str,
    ) -> bool:
        """Writes media bytes to the workspace, registers a metadata-card artefact,
        and emits the processing/UI events. Returns True on success."""
        safe_name = (rel_name or "").replace("\\", "/").strip().lstrip("/")
        if not safe_name:
            safe_name = f"{media_kind}_{uuid.uuid4().hex[:8]}{default_ext}"
        if not Path(safe_name).suffix:
            safe_name = f"{safe_name}{default_ext}"

        ws_root = _resolve_tool_workspace_root(self.discussion)
        disk_path = ws_root / safe_name
        disk_write_error = None
        try:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            disk_path.write_bytes(media_bytes)
        except Exception as write_ex:
            disk_write_error = _sanitize_host_paths(str(write_ex))
            ASCIIColors.warning(
                f"[StreamState] Failed to write {media_kind} '{safe_name}' to disk: {disk_write_error}"
            )

        meta_card = (
            f"### {media_kind.capitalize()}: `{safe_name}`\n\n"
            f"Generated via the {media_kind} engine.\n"
            f"- **Type**: {media_kind.capitalize()} (AS-IS physical artefact)\n"
            f"- **Prompt**: {(prompt_summary or '')[:200]}\n"
            f"- **Location**: `./{safe_name}`\n\n"
            f"> **Action**: Reference this file in your answer with `./{safe_name}`."
        )
        try:
            art = self.discussion.artefacts.add(
                title=safe_name,
                artefact_type=("video" if media_kind == "video" else "audio"),
                content=meta_card,
                file_ext=Path(safe_name).suffix,
                version=1,
                read_only=False,
                physical_data=(media_bytes if disk_write_error is None else None),
                logical_content=meta_card,
            )
        except Exception as persist_ex:
            ASCIIColors.warning(
                f"[StreamState] {media_kind.capitalize()} file '{safe_name}' was written to disk "
                f"but artefact registration failed: {persist_ex}"
            )
            art = None

        if disk_write_error is None:
            self._bump_workspace_revision()
        if art:
            if not hasattr(self, "affected_artefacts"):
                self.affected_artefacts = []
            self.affected_artefacts.append(art)
            turn_arts = getattr(self.discussion, "_affected_artefacts_this_turn", None)
            if isinstance(turn_arts, list):
                turn_arts.append(art)
            if getattr(self.discussion, "_turn_actions_log", None) is not None:
                self.discussion._turn_actions_log.append({
                    "action": "artifact_created",
                    "title": safe_name,
                    "type": media_kind,
                    "round": getattr(self.discussion, "_current_round", 0),
                })
            if getattr(self.discussion, "_is_db_backed", False):
                try:
                    self.discussion.commit()
                except Exception:
                    pass

        if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
            saved_to = f"`./{safe_name}`" if disk_write_error is None else "the artefact store (disk write failed)"
            result_block = (
                f"* ✅ {media_kind.capitalize()} '{safe_name}' generated and saved to {saved_to}.\n"
                f"<!-- status:success -->\n</processing>\n"
            )
            self.ai_message.content += result_block
            _cb(self.callback, result_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
            self._processing_block_open = False

        anchor = f"[{anchor_label} {Path(safe_name).stem}](./{safe_name})"
        self.ai_message.content += f"\n\n{anchor}\n"
        _cb(self.callback, f"\n\n{anchor}\n", MSG_TYPE.MSG_TYPE_CHUNK)

        if self.event_mode.has_callbacks:
            _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                "type": "artifact_created",
                "title": safe_name,
                "art_type": media_kind,
            })
        return disk_write_error is None

    def _emit_media_failure(self, media_label: str, rel_name: str, reason: str) -> None:
        """Emits a failure processing block for a media dispatch. Never raises."""
        if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
            failure_block = (
                f"\n* ❌ {media_label} '{rel_name}' could not be generated. Reason: {reason}\n"
                f"<!-- status:failure -->\n</processing>\n"
            )
            self.ai_message.content += failure_block
            _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
            self._processing_block_open = False




    def _handle_edit_video_tag(self, tag_str: str, body: str) -> bool:
        """Handles a closed <edit_video> tag: TTV edit_video call → artefact persistence.

        Defensive by contract: never raises. TTV absence/failure degrades to a
        warning + return.
        """
        try:
            attrs = {m.group(1): m.group(2) for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', tag_str)}
            raw_name = attrs.get("name") or attrs.get("title")
            if not raw_name:
                sanitized_body = re.sub(r'[^a-zA-Z0-9_-]+', '_', (body or "").strip())[:24].strip('_')
                raw_name = (sanitized_body or f"edited_video_{uuid.uuid4().hex[:8]}") + ".mp4"
            if not raw_name.lower().endswith((".mp4", ".webm", ".mov", ".gif")):
                raw_name = raw_name + ".mp4"
            prompt = (body or "").strip()

            disc = self.discussion
            client = getattr(disc, "lollmsClient", None) or getattr(disc, "lollms_client", None)
            ttv = _ensure_media_binding(client, "ttv")
            if ttv is None or not callable(getattr(ttv, "edit_video", None)):
                ASCIIColors.warning(
                    "[edit_video] No usable TTV binding with edit_video — video editing skipped."
                )
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    failure_block = (
                        f"\n* ⚠️ Video edit requested ('{raw_name}'), but no video editor is "
                        f"available in this session. Nothing was modified.\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                return True

            if not prompt:
                failure_block = (
                    f"\n* ⚠️ Video edit requested ('{raw_name}'), but no editing instructions were "
                    f"provided inside the tag. Nothing was modified.\n"
                    f"<!-- status:failure -->\n</processing>\n"
                )
                self.ai_message.content += failure_block
                _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = False
                return True

            # Resolve source video reference (path or attribute)
            source_ref = (attrs.get("source") or attrs.get("sources") or attrs.get("video") or "").strip()
            ws_root = _resolve_tool_workspace_root(disc)
            source_path: Optional[str] = None
            if source_ref:
                candidate = (ws_root / source_ref.replace("\\", "/").lstrip("/")).resolve()
                if str(candidate).startswith(str(ws_root)) and candidate.is_file():
                    source_path = str(candidate)
            if source_path is None:
                failure_block = (
                    f"\n* ⚠️ Video edit requested ('{raw_name}'), but the source video "
                    f"'{source_ref or '<not specified>'}' was not found in the workspace.\n"
                    f"<!-- status:failure -->\n</processing>\n"
                )
                self.ai_message.content += failure_block
                _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = False
                return True

            gen_kwargs: Dict[str, Any] = {}
            for int_key in ("duration", "width", "height", "fps", "seed"):
                if int_key in attrs:
                    try:
                        gen_kwargs[int_key] = int(attrs[int_key])
                    except (TypeError, ValueError):
                        pass

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                status_line = (
                    f"* 🎬 Editing video '{raw_name}' from '{source_ref}' via the video engine...\n"
                    f"Prompt:{prompt}\n"
                )
                self.ai_message.content += status_line
                _cb(self.callback, status_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = True

            video_bytes: Optional[bytes] = None
            generation_error: Optional[str] = None
            try:
                result = ttv.edit_video(video=source_path, prompt=prompt, **gen_kwargs)
                if isinstance(result, (bytes, bytearray)):
                    video_bytes = bytes(result)
                elif isinstance(result, str) and result.strip():
                    video_bytes = base64.b64decode(re.sub(r'^data:video/[^;]+;base64,', '', result.strip()))
                elif isinstance(result, dict):
                    for key in ("video", "video_bytes", "bytes", "data", "b64"):
                        value = result.get(key)
                        if isinstance(value, (bytes, bytearray)):
                            video_bytes = bytes(value)
                            break
                        if isinstance(value, str) and value.strip():
                            video_bytes = base64.b64decode(
                                re.sub(r'^data:video/[^;]+;base64,', '', value.strip())
                            )
                            break
            except Exception as gen_ex:
                trace_exception(gen_ex)
                generation_error = _sanitize_host_paths(str(gen_ex))

            if not video_bytes:
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    reason = generation_error or "The video engine returned no data."
                    failure_block = (
                        f"\n* ❌ Edited video '{raw_name}' could not be produced. Reason: {reason}\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                return True

            video_rel_path = raw_name.replace("\\", "/").strip().lstrip("/")
            video_disk_path = ws_root / video_rel_path
            disk_write_error = None
            try:
                video_disk_path.parent.mkdir(parents=True, exist_ok=True)
                video_disk_path.write_bytes(video_bytes)
            except Exception as write_ex:
                disk_write_error = _sanitize_host_paths(str(write_ex))
                ASCIIColors.warning(
                    f"[edit_video] Failed to write video '{video_rel_path}' to disk: {disk_write_error}"
                )

            meta_card = (
                f"### Video: `{video_rel_path}`\n\n"
                f"Edited via the video engine from `{source_ref}`.\n"
                f"- **Type**: Video (AS-IS physical artefact)\n"
                f"- **Prompt**: {prompt[:200]}\n"
                f"- **Location**: `./{video_rel_path}`\n\n"
                f"> **Action**: The video is saved in the workspace. Reference it directly in your "
                f"answer with `[video](./{video_rel_path})` or `./{video_rel_path}` (plain path)."
            )

            art = disc.artefacts.add(
                title=video_rel_path,
                artefact_type="video",
                content=meta_card,
                file_ext=Path(video_rel_path).suffix or ".mp4",
                version=1,
                read_only=False,
                physical_data=video_bytes if disk_write_error is None else None,
                logical_content=meta_card,
            )
            if disk_write_error is None:
                self._bump_workspace_revision()
            if art:
                if not hasattr(self, "affected_artefacts"):
                    self.affected_artefacts = []
                self.affected_artefacts.append(art)
                turn_arts = getattr(disc, "_affected_artefacts_this_turn", None)
                if isinstance(turn_arts, list):
                    turn_arts.append(art)
                if getattr(disc, "_turn_actions_log", None) is not None:
                    disc._turn_actions_log.append({
                        "action": "artifact_created",
                        "title": video_rel_path,
                        "type": "video",
                        "round": getattr(disc, "_current_round", 0),
                    })
                if getattr(disc, "_is_db_backed", False):
                    try:
                        disc.commit()
                    except Exception:
                        pass

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                saved_to = f"`./{video_rel_path}`" if disk_write_error is None else "the artefact store (disk write failed)"
                result_block = (
                    f"* ✅ Edited video '{video_rel_path}' saved to {saved_to}.\n"
                    f"<!-- status:success -->\n</processing>\n"
                )
                self.ai_message.content += result_block
                _cb(self.callback, result_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = False

            anchor = f"[🎬 {Path(video_rel_path).stem}](./{video_rel_path})"
            self.ai_message.content += f"\n\n{anchor}\n"
            _cb(self.callback, f"\n\n{anchor}\n", MSG_TYPE.MSG_TYPE_CHUNK)

            if self.event_mode.has_callbacks:
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                    "type": "artifact_created",
                    "title": video_rel_path,
                    "art_type": "video",
                })
            return True
        except Exception as ex:
            trace_exception(ex)
            ASCIIColors.error(f"[edit_video] Failed to create video artefact: {ex}")
            return True

    def _handle_generate_music_tag(self, tag_str: str, body: str) -> bool:
        """Handles a closed <generate_music> tag: TTM call → artefact persistence."""
        return self._persist_music_tag(
            tag_str, body, kind="generate",
            default_stem="generated_music", verb_present="music", verb_past="generated",
        )

    def _handle_edit_music_tag(self, tag_str: str, body: str) -> bool:
        """Handles a closed <edit_music> tag: TTM edit call → artefact persistence."""
        return self._persist_music_tag(
            tag_str, body, kind="edit",
            default_stem="edited_music", verb_present="music editor", verb_past="edited",
        )

    def _persist_music_tag(
        self,
        tag_str: str,
        body: str,
        kind: str,
        default_stem: str,
        verb_present: str,
        verb_past: str,
    ) -> bool:
        """Shared handler for <generate_music>/<edit_music>.

        `kind` selects the TTM callable: `generate` → generate_music,
        `edit` → edit_music. Both follow the AS-IS doctrine (disk is the
        source of truth; DB record is a metadata card). Defensive: never raises.
        """
        try:
            attrs = {m.group(1): m.group(2) for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', tag_str)}
            raw_name = attrs.get("name") or attrs.get("title")
            if not raw_name:
                sanitized_body = re.sub(r'[^a-zA-Z0-9_-]+', '_', (body or "").strip())[:24].strip('_')
                raw_name = (sanitized_body or f"{default_stem}_{uuid.uuid4().hex[:8]}") + ".wav"
            if not raw_name.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a")):
                raw_name = raw_name + ".wav"
            prompt = (body or "").strip()

            disc = self.discussion
            client = getattr(disc, "lollmsClient", None) or getattr(disc, "lollms_client", None)
            ttm = _ensure_media_binding(client, "ttm")
            method_name = "generate_music" if kind == "generate" else "edit_music"
            callable_method = getattr(ttm, method_name, None) if ttm is not None else None

            if not callable(callable_method):
                ASCIIColors.warning(
                    f"[{kind}_music] No usable TTM binding with {method_name} — {verb_present} "
                    f"operation skipped."
                )
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    failure_block = (
                        f"\n* ⚠️ Music {verb_present} requested ('{raw_name}'), but no music engine "
                        f"is available in this session. Nothing was {verb_past}.\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                return True

            if kind == "edit":
                if not prompt:
                    failure_block = (
                        f"\n* ⚠️ Music edit requested ('{raw_name}'), but no editing instructions "
                        f"were provided inside the tag. Nothing was modified.\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                    return True
                source_ref = (attrs.get("source") or attrs.get("sources") or attrs.get("audio") or "").strip()
                ws_root = _resolve_tool_workspace_root(disc)
                source_path: Optional[str] = None
                if source_ref:
                    candidate = (ws_root / source_ref.replace("\\", "/").lstrip("/")).resolve()
                    if str(candidate).startswith(str(ws_root)) and candidate.is_file():
                        source_path = str(candidate)
                if source_path is None:
                    failure_block = (
                        f"\n* ⚠️ Music edit requested ('{raw_name}'), but the source audio "
                        f"'{source_ref or '<not specified>'}' was not found in the workspace.\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                    return True
            else:
                source_path = None

            gen_kwargs: Dict[str, Any] = {}
            for int_key in ("duration", "seed", "num_inference_steps"):
                if int_key in attrs:
                    try:
                        gen_kwargs[int_key] = int(attrs[int_key])
                    except (TypeError, ValueError):
                        pass
            for str_key in ("genre", "mood", "negative_prompt"):
                if str_key in attrs:
                    gen_kwargs[str_key] = attrs[str_key]

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                if kind == "generate":
                    status_line = (
                        f"* 🎵 Generating music '{raw_name}' via the music engine...\nPrompt:{prompt}\n"
                    )
                else:
                    status_line = (
                        f"* 🎵 Editing music '{raw_name}' from '{source_ref}' via the music engine...\n"
                        f"Prompt:{prompt}\n"
                    )
                self.ai_message.content += status_line
                _cb(self.callback, status_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = True

            audio_bytes: Optional[bytes] = None
            generation_error: Optional[str] = None
            try:
                if kind == "generate":
                    result = callable_method(prompt, **gen_kwargs)
                else:
                    result = callable_method(audio=source_path, prompt=prompt, **gen_kwargs)

                if isinstance(result, (bytes, bytearray)):
                    audio_bytes = bytes(result)
                elif isinstance(result, str) and result.strip():
                    audio_bytes = base64.b64decode(
                        re.sub(r'^data:audio/[^;]+;base64,', '', result.strip())
                    )
                elif isinstance(result, dict):
                    for key in ("audio", "audio_bytes", "bytes", "data", "b64"):
                        value = result.get(key)
                        if isinstance(value, (bytes, bytearray)):
                            audio_bytes = bytes(value)
                            break
                        if isinstance(value, str) and value.strip():
                            audio_bytes = base64.b64decode(
                                re.sub(r'^data:audio/[^;]+;base64,', '', value.strip())
                            )
                            break
            except Exception as gen_ex:
                trace_exception(gen_ex)
                generation_error = _sanitize_host_paths(str(gen_ex))

            if not audio_bytes:
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    reason = generation_error or "The music engine returned no data."
                    failure_block = (
                        f"\n* ❌ Music '{raw_name}' could not be {verb_past}. Reason: {reason}\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                return True

            ws_root = _resolve_tool_workspace_root(disc)
            audio_rel_path = raw_name.replace("\\", "/").strip().lstrip("/")
            audio_disk_path = ws_root / audio_rel_path
            disk_write_error = None
            try:
                audio_disk_path.parent.mkdir(parents=True, exist_ok=True)
                audio_disk_path.write_bytes(audio_bytes)
            except Exception as write_ex:
                disk_write_error = _sanitize_host_paths(str(write_ex))
                ASCIIColors.warning(
                    f"[{kind}_music] Failed to write audio '{audio_rel_path}' to disk: {disk_write_error}"
                )

            meta_card = (
                f"### Music: `{audio_rel_path}`\n\n"
                f"{'Generated' if kind == 'generate' else 'Edited'} via the music engine.\n"
                f"- **Type**: Audio (AS-IS physical artefact)\n"
                f"- **Prompt**: {prompt[:200]}\n"
                f"- **Location**: `./{audio_rel_path}`\n\n"
                f"> **Action**: The audio file is saved in the workspace. Reference it directly in "
                f"your answer with `[audio](./{audio_rel_path})` or `./{audio_rel_path}` (plain path)."
            )

            art = disc.artefacts.add(
                title=audio_rel_path,
                artefact_type="audio",
                content=meta_card,
                file_ext=Path(audio_rel_path).suffix or ".wav",
                version=1,
                read_only=False,
                physical_data=audio_bytes if disk_write_error is None else None,
                logical_content=meta_card,
            )
            if disk_write_error is None:
                self._bump_workspace_revision()
            if art:
                if not hasattr(self, "affected_artefacts"):
                    self.affected_artefacts = []
                self.affected_artefacts.append(art)
                turn_arts = getattr(disc, "_affected_artefacts_this_turn", None)
                if isinstance(turn_arts, list):
                    turn_arts.append(art)
                if getattr(disc, "_turn_actions_log", None) is not None:
                    disc._turn_actions_log.append({
                        "action": "artifact_created",
                        "title": audio_rel_path,
                        "type": "audio",
                        "round": getattr(disc, "_current_round", 0),
                    })
                if getattr(disc, "_is_db_backed", False):
                    try:
                        disc.commit()
                    except Exception:
                        pass

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                saved_to = f"`./{audio_rel_path}`" if disk_write_error is None else "the artefact store (disk write failed)"
                result_block = (
                    f"* ✅ Music '{audio_rel_path}' {verb_past} and saved to {saved_to}.\n"
                    f"<!-- status:success -->\n</processing>\n"
                )
                self.ai_message.content += result_block
                _cb(self.callback, result_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = False

            anchor = f"[🎵 {Path(audio_rel_path).stem}](./{audio_rel_path})"
            self.ai_message.content += f"\n\n{anchor}\n"
            _cb(self.callback, f"\n\n{anchor}\n", MSG_TYPE.MSG_TYPE_CHUNK)

            if self.event_mode.has_callbacks:
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                    "type": "artifact_created",
                    "title": audio_rel_path,
                    "art_type": "audio",
                })
            return True
        except Exception as ex:
            trace_exception(ex)
            ASCIIColors.error(f"[{kind}_music] Failed to create audio artefact: {ex}")
            return True

    def _handle_synthesize_speech_tag(self, tag_str: str, body: str) -> bool:
        """Handles a closed <synthesize_speech> tag: TTS generate_speech → artefact persistence."""
        try:
            attrs = {m.group(1): m.group(2) for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', tag_str)}
            raw_name = attrs.get("name") or attrs.get("title")
            if not raw_name:
                sanitized_body = re.sub(r'[^a-zA-Z0-9_-]+', '_', (body or "").strip())[:24].strip('_')
                raw_name = (sanitized_body or f"speech_{uuid.uuid4().hex[:8]}") + ".wav"
            if not raw_name.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a")):
                raw_name = raw_name + ".wav"
            text = (body or "").strip()

            disc = self.discussion
            client = getattr(disc, "lollmsClient", None) or getattr(disc, "lollms_client", None)
            tts = _ensure_media_binding(client, "tts")
            # Canonical TTS method is `generate_audio`; some bindings (and the
            # base-class bridge) also expose `generate_speech`. Accept either.
            _tts_generate = None
            if tts is not None:
                _tts_generate = (
                    getattr(tts, "generate_speech", None)
                    or getattr(tts, "generate_audio", None)
                )
            if tts is None or not callable(_tts_generate):
                # Name the REAL blocker when the lazy mount was attempted and failed
                # (bad binding config, missing dependency…), so the user is not left
                # with an opaque "no TTS engine" message.
                init_err = None
                errors_map = getattr(client, "_binding_init_errors", None)
                if isinstance(errors_map, dict):
                    init_err = errors_map.get("tts")
                has_profiles = bool(getattr(client, "tts_model_profiles_registry", None))
                if init_err:
                    reason = f"the TTS binding failed to initialize: {init_err}"
                elif has_profiles:
                    reason = (
                        "a TTS profile is registered but its binding could not be mounted "
                        "(check the binding settings for this profile)."
                    )
                else:
                    reason = "no TTS binding or profile is configured in this session."
                ASCIIColors.warning(
                    f"[synthesize_speech] TTS unavailable — {reason} Speech synthesis skipped."
                )
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    failure_block = (
                        f"\n* ⚠️ Speech synthesis requested ('{raw_name}'), but {reason} "
                        f"Nothing was synthesized.\n"
                        f"{self._close_processing_block_if_open('failure')}"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                return True

            if not text:
                failure_block = (
                    f"\n* ⚠️ Speech synthesis requested ('{raw_name}'), but no text was provided "
                    f"inside the tag. Nothing was synthesized.\n"
                    f"{self._close_processing_block_if_open('failure')}"
                )
                self.ai_message.content += failure_block
                _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = False
                return True

            gen_kwargs: Dict[str, Any] = {}
            for str_key in ("voice", "language", "speaker", "voice_id"):
                if str_key in attrs:
                    gen_kwargs[str_key] = attrs[str_key]
            for float_key in ("speed", "rate", "pitch"):
                if float_key in attrs:
                    try:
                        gen_kwargs[float_key] = float(attrs[float_key])
                    except (TypeError, ValueError):
                        pass

            # ── VOICE VALIDATION ──
            # Models hallucinate plain-word voices ("female", "male") while the
            # binding only accepts catalogue ids ("af_heart", "am_adam"…), which
            # makes the engine hard-fail the whole synthesis
            # (`audiocpp_cli: unknown kokoro voice id: female`). Resolve the
            # requested voice against the live catalogue; when it does not match,
            # drop it (default voice) and say so rather than killing the tag.
            voice_note = ""
            requested_voice = gen_kwargs.get("voice") or gen_kwargs.get("voice_id")
            if requested_voice:
                catalogue: List[str] = []
                list_voices = getattr(tts, "list_voices", None)
                if callable(list_voices):
                    try:
                        catalogue = [str(v) for v in (list_voices() or [])]
                    except Exception:
                        catalogue = []
                if catalogue:
                    lowered = {v.lower(): v for v in catalogue}
                    resolved = lowered.get(str(requested_voice).lower())
                    if resolved is None:
                        for v in catalogue:
                            if str(requested_voice).lower() in v.lower():
                                resolved = v
                                break
                    if resolved is None:
                        voice_note = (
                            f"* ⚠️ Voice '{requested_voice}' is not in the TTS catalogue "
                            f"({', '.join(catalogue[:12])}) — using the default voice.\n"
                        )
                        gen_kwargs.pop("voice", None)
                        gen_kwargs.pop("voice_id", None)
                    else:
                        gen_kwargs["voice"] = resolved
                        gen_kwargs.pop("voice_id", None)

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                status_line = (
                    f"* 🗣️ Synthesizing speech '{raw_name}' via the TTS engine...\nText:{text[:120]}\n"
                    f"{voice_note}"
                )
                self.ai_message.content += status_line
                _cb(self.callback, status_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = True

            audio_bytes: Optional[bytes] = None
            generation_error: Optional[str] = None
            try:
                result = _tts_generate(text, **gen_kwargs)
                if isinstance(result, (bytes, bytearray)):
                    audio_bytes = bytes(result)
                elif isinstance(result, str) and result.strip():
                    audio_bytes = base64.b64decode(
                        re.sub(r'^data:audio/[^;]+;base64,', '', result.strip())
                    )
                elif isinstance(result, dict):
                    for key in ("audio", "audio_bytes", "bytes", "data", "b64"):
                        value = result.get(key)
                        if isinstance(value, (bytes, bytearray)):
                            audio_bytes = bytes(value)
                            break
                        if isinstance(value, str) and value.strip():
                            audio_bytes = base64.b64decode(
                                re.sub(r'^data:audio/[^;]+;base64,', '', value.strip())
                            )
                            break
            except Exception as gen_ex:
                trace_exception(gen_ex)
                generation_error = _sanitize_host_paths(str(gen_ex))

            if not audio_bytes:
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    reason = generation_error or "The TTS engine returned no data."
                    failure_block = (
                        f"\n* ❌ Speech '{raw_name}' could not be synthesized. Reason: {reason}\n"
                        f"<!-- status:failure -->\n</processing>\n"
                    )
                    self.ai_message.content += failure_block
                    _cb(self.callback, failure_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                return True

            ws_root = _resolve_tool_workspace_root(disc)
            audio_rel_path = raw_name.replace("\\", "/").strip().lstrip("/")
            audio_disk_path = ws_root / audio_rel_path
            disk_write_error = None
            try:
                audio_disk_path.parent.mkdir(parents=True, exist_ok=True)
                audio_disk_path.write_bytes(audio_bytes)
            except Exception as write_ex:
                disk_write_error = _sanitize_host_paths(str(write_ex))
                ASCIIColors.warning(
                    f"[synthesize_speech] Failed to write audio '{audio_rel_path}' to disk: {disk_write_error}"
                )

            meta_card = (
                f"### Speech: `{audio_rel_path}`\n\n"
                f"Synthesized via the TTS engine.\n"
                f"- **Type**: Audio (AS-IS physical artefact)\n"
                f"- **Text**: {text[:200]}\n"
                f"- **Location**: `./{audio_rel_path}`\n\n"
                f"> **Action**: The audio file is saved in the workspace. Reference it directly in "
                f"your answer with `[audio](./{audio_rel_path})` or `./{audio_rel_path}` (plain path)."
            )

            art = disc.artefacts.add(
                title=audio_rel_path,
                artefact_type="audio",
                content=meta_card,
                file_ext=Path(audio_rel_path).suffix or ".wav",
                version=1,
                read_only=False,
                physical_data=audio_bytes if disk_write_error is None else None,
                logical_content=meta_card,
            )
            if disk_write_error is None:
                self._bump_workspace_revision()
            if art:
                if not hasattr(self, "affected_artefacts"):
                    self.affected_artefacts = []
                self.affected_artefacts.append(art)
                turn_arts = getattr(disc, "_affected_artefacts_this_turn", None)
                if isinstance(turn_arts, list):
                    turn_arts.append(art)
                if getattr(disc, "_turn_actions_log", None) is not None:
                    disc._turn_actions_log.append({
                        "action": "artifact_created",
                        "title": audio_rel_path,
                        "type": "audio",
                        "round": getattr(disc, "_current_round", 0),
                    })
                if getattr(disc, "_is_db_backed", False):
                    try:
                        disc.commit()
                    except Exception:
                        pass

            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                saved_to = f"`./{audio_rel_path}`" if disk_write_error is None else "the artefact store (disk write failed)"
                result_block = (
                    f"* ✅ Speech '{audio_rel_path}' synthesized and saved to {saved_to}.\n"
                    f"<!-- status:success -->\n</processing>\n"
                )
                self.ai_message.content += result_block
                _cb(self.callback, result_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = False

            anchor = f"[🗣️ {Path(audio_rel_path).stem}](./{audio_rel_path})"
            self.ai_message.content += f"\n\n{anchor}\n"
            _cb(self.callback, f"\n\n{anchor}\n", MSG_TYPE.MSG_TYPE_CHUNK)

            if self.event_mode.has_callbacks:
                _cb(self.callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                    "type": "artifact_created",
                    "title": audio_rel_path,
                    "art_type": "audio",
                })
            return True
        except Exception as ex:
            trace_exception(ex)
            ASCIIColors.error(f"[synthesize_speech] Failed to create audio artefact: {ex}")
            return True


    def _hydrate_image_unlock(self, t_file: str, art: Dict[str, Any], file_ext: str, processed_files: List[str]) -> None:
        """Self-heals pixel hydration for an image artifact targeted by <unlock_file>."""
        images = list(art.get("images") or [])
        hydrated = False
        if not images:
            ws_root = _resolve_tool_workspace_root(self.discussion)
            try:
                candidate = (ws_root / t_file).resolve()
                inside_root = str(candidate).startswith(str(ws_root))
                if inside_root and candidate.is_file() and candidate.stat().st_size <= _MAX_IMAGE_HYDRATION_BYTES:
                    img_b64 = base64.b64encode(candidate.read_bytes()).decode("utf-8")
                    mime = _IMAGE_EXT_MIME.get(file_ext, "image/png")
                    self.discussion.artefacts.update(
                        title=t_file,
                        new_images=[img_b64],
                        new_image_media_types=[mime],
                    )
                    self.discussion.commit()
                    images = [img_b64]
                    hydrated = True
                    ASCIIColors.success(
                        f"[StreamState] Hydrated image pixels for '{t_file}' from its workspace physical twin."
                    )
            except Exception as hydrate_ex:
                ASCIIColors.warning(
                    f"[StreamState] Image hydration failed for '{t_file}': "
                    f"{_sanitize_host_paths(str(hydrate_ex))}"
                )

        state_changed = False
        if art.get("visibility") != ArtefactVisibility.FULL:
            self.discussion.artefacts.set_visibility(t_file, ArtefactVisibility.FULL)
            processed_files.append(t_file)
            state_changed = True

        client = getattr(self.discussion, "lollmsClient", None)
        has_vision = True
        if client is not None and hasattr(client, "has_vision_capability"):
            try:
                has_vision = bool(client.has_vision_capability())
            except Exception as vision_ex:
                ASCIIColors.error(
                    f"[StreamState] has_vision_capability() raised while unlocking '{t_file}': "
                    f"{_sanitize_host_paths(str(vision_ex))}"
                )
                has_vision = False
        if _DEBUG_VERBOSE:
            _vision_capability_diagnostics(client, f"unlock:{t_file}")
            _dbg(
                f"[VisionDiag:unlock:{t_file}] pixel_entries={len(images)} has_vision={has_vision} "
                f"state_changed={state_changed} hydrated={hydrated} visibility={art.get('visibility')}"
            )

        if not images:
            guidance = (
                f"The image '{t_file}' has no loadable pixel data (no readable physical twin was found "
                f"in the workspace). <unlock_file> can never make you see it. Do NOT unlock it again. "
                f"Inform the user that the pixel data for this image is unavailable in this session."
            )
        elif not has_vision:
            guidance = (
                f"The image '{t_file}' is marked visible, but your active model has NO vision capability: "
                f"image pixels are never transmitted to you, and <unlock_file> cannot change that. "
                f"Do NOT unlock it again. If the tool_vlm_query tool is available, use it to analyze the image; "
                f"otherwise tell the user you cannot view images with the current model."
            )
        else:
            guidance = (
                f"The image '{t_file}' is attached to the LAST USER MESSAGE of this conversation as an "
                f"ACTUAL image — its pixels are directly visible to you. Do NOT unlock it again and do NOT "
                f"call any tool to read it. Look at the image, answer the user's question about it, and "
                f"finish with `<done/>`."
            )
            # ── USER-ROLE ATTACHMENT (INVARIANT-COMPLIANT) ──
            # Record the pixels for attachment to the last user message in
            # virtual history. The system prompt gets only the textual
            # index→filename annotation (built by the chat loop).
            self.unlocked_image_pixels.append((t_file, images[-1]))

        self.context_unlock_requested = True
        self.image_unlock_guidance.append(guidance)
        self.noop_context_unlock = not (state_changed or hydrated)

    def _is_identical_scratchpad_retry(self, title: str, body: str) -> bool:
        """True when this dispatch is byte-identical to the immediately preceding scratchpad write."""
        last_write = getattr(self.discussion, "_last_scratchpad_write", None)
        if last_write is None:
            return False
        body_hash = hashlib.sha256(body.strip().encode("utf-8", errors="ignore")).hexdigest()
        return last_write == (title, body_hash)

    def _scratchpad_guard(self, title: str, body: str):
        """Unified scratchpad admission gate shared by BOTH dispatch shapes.

        Returns ``None`` when the write is admitted (the caller then calls
        ``_register_scratchpad_write`` exactly once). Otherwise returns a
        ``(reason, kind)`` tuple:

          * ``reason`` — a precise, human-readable failure message injected
            into the correction turn so the model knows exactly what to do.
          * ``kind``   — a stable machine tag (``"scratchpad_duplicate"`` or
            ``"scratchpad_streak"``) the caller stores in
            ``_last_failure_kind`` so the correction dispatcher picks the
            matching branch.

        Rationale: the dedicated ``<scratchpad>`` tag and the
        ``<artifact type="scratchpad">`` tag address the SAME planning
        resource. Before this helper, only the first ran the streak check,
        so a model that flip-flopped between the two shapes could write
        without an intervening informational step by picking the ungated
        path. That asymmetry is what produced the observed
        "scratchpad write accepted, then every further attempt — including
        legitimate ones — blocked, agent stuck" pathology. Both entry points
        now consult this single function so their verdicts are identical.

        The gate enforces two independent rules, in order:
          1. IDENTICAL-RETRY: reject a byte-identical re-emission of the
             immediately preceding write (a hallucinated duplicate).
          2. STREAK: reject a solo write whose only predecessor this round was
             another scratchpad write with NO intervening informational step
             (tool call, context change, memory search). The message names the
             anchoring write so the agent can differentiate it from a genuine
             duplicate and recover by doing real work first.

        A pure patch (``<<<<<<< SEARCH``) is NOT exempt from the streak: a
        patch is still a write, and re-emitting patches round after round
        without reading anything is exactly the loop this protects against.
        """
        if self._is_identical_scratchpad_retry(title, body):
            return (
                (
                    f"'{title}' was already written with EXACTLY this content on the "
                    f"previous round. Re-emitting identical content is a loop error. "
                    f"Change the content (fix the SEARCH block, add new findings, or "
                    f"alter the update), or move on to another action."
                ),
                "scratchpad_duplicate",
            )
        if self._scratchpad_write_streak() >= 1:
            anchor_title = ""
            last_write = getattr(self.discussion, "_last_scratchpad_write", None)
            if isinstance(last_write, (tuple, list)) and last_write:
                anchor_title = str(last_write[0] or "").strip()
            anchor_note = (
                f" (your previous scratchpad write was on '{anchor_title}')"
                if anchor_title
                else ""
            )
            return (
                (
                    "BLOCKED: this is your SECOND scratchpad write in a row with no "
                    "work in between — not a duplicate. The scratchpad gate requires "
                    "an informational step (a real tool call, document/file read, or "
                    "memory search) BETWEEN consecutive scratchpad edits, so that the "
                    "next write is driven by fresh evidence" + anchor_note + ". "
                    "Do that informational step now, THEN re-issue this scratchpad "
                    "write with your updated findings."
                ),
                "scratchpad_streak",
            )
        return None

    def _register_scratchpad_write(self, title: str, body: str) -> None:
        """Records the last scratchpad dispatch and bumps the consecutive-write streak."""
        body_hash = hashlib.sha256(body.strip().encode("utf-8", errors="ignore")).hexdigest()
        object.__setattr__(self.discussion, "_last_scratchpad_write", (title, body_hash))
        object.__setattr__(
            self.discussion, "_scratchpad_write_streak", self._scratchpad_write_streak() + 1
        )

    def _scratchpad_write_streak(self) -> int:
        """Consecutive scratchpad writes with no intervening informational step (tool call, context change)."""
        return int(getattr(self.discussion, "_scratchpad_write_streak", 0) or 0)

    def passthrough(self, chunk, msg_type=None, meta=None) -> bool:
        if msg_type is not None and msg_type != MSG_TYPE.MSG_TYPE_CHUNK:
            if msg_type in (MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK, MSG_TYPE.MSG_TYPE_REASONING):
                clean_thought = chunk or ""
                # Strip duplicate boundary tags if provider sent them inside the chunk
                clean_thought = re.sub(r'</?think>\n?', '', clean_thought, flags=re.IGNORECASE)
                if clean_thought:
                    self.ai_message.thoughts = (self.ai_message.thoughts or "") + clean_thought

                # In SILENT_MODE: thoughts are never sent to callback
                if self.event_mode.is_silent:
                    return True

                # In PROCESSING_TAG_MODE: embed thoughts as <think>...</think> tags inside normal MSG_TYPE_CHUNK
                if self.event_mode == EventMode.PROCESSING_TAG_MODE:
                    if not self._in_thought_stream:
                        self._in_thought_stream = True
                        _cb(self.callback, "<think>\n", MSG_TYPE.MSG_TYPE_CHUNK)
                    if clean_thought:
                        _cb(self.callback, clean_thought, MSG_TYPE.MSG_TYPE_CHUNK)
                    return True

                # In FULL_CALLBACK_MODE: emit dedicated MSG_TYPE_THOUGHT_CHUNK
                if self.event_mode == EventMode.FULL_CALLBACK_MODE:
                    if clean_thought:
                        return _cb(self.callback, clean_thought, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK, meta)
                    return True

                # In MIXED_MODE: both
                if self.event_mode == EventMode.MIXED_MODE:
                    if not self._in_thought_stream:
                        self._in_thought_stream = True
                        _cb(self.callback, "<think>\n", MSG_TYPE.MSG_TYPE_CHUNK)
                    if clean_thought:
                        _cb(self.callback, clean_thought, MSG_TYPE.MSG_TYPE_CHUNK)
                        _cb(self.callback, clean_thought, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK, meta)
                    return True

            # Other out-of-band events: only emit if has_callbacks is True
            if self.event_mode.has_callbacks:
                return _cb(self.callback, chunk, msg_type, meta)
            return True
        return True

    def flush_remaining_buffer(self):
        """Flushes any safe text remaining in the shadow buffer at the end of generation."""
        # Flush the heartbeat if artifact was never closed
        self._stop_artefact_heartbeat()

        if self._in_thought_stream:
            self._in_thought_stream = False
            if self.event_mode.has_thought_tags:
                _cb(self.callback, "\n</think>\n", MSG_TYPE.MSG_TYPE_CHUNK)

        if self._in_think_block:
            self._in_think_block = False
            self._think_buffer = ""
            self._pending_buffer = ""

        # ── Handle unclosed code fence ──
        # If we're still in code fence mode at flush time, the fence was never closed.
        # Re-process the hold buffer through tag detection to intercept any functional tags
        # that were trapped inside the unclosed fence.
        if self._in_code_fence:
            self._in_code_fence = False
            hold = self._code_fence_hold_buffer
            self._code_fence_hold_buffer = ""
            if hold:
                # Re-feed through the full parser to intercept any functional tags
                self.feed(hold)

        # ── CRITICAL FIX: Force-dispatch incomplete tool calls ──
        # If the LLM finishes generation while we are still accumulating a tool call 
        # (e.g., it omitted the closing </tool> tag or hit a stop token), we must 
        # synthesize the closing tag and dispatch it so tool_trigger is set to True.
        if self._is_accumulating_tool:
            # Combine buffers to capture any partial body that arrived in the last chunk
            full_tool_call = self._tool_buffer + self._pending_buffer
            # Preserve the opener: the tool name lives in its `name` attribute.
            opening_tag, json_body = split_tool_tag(full_tool_call)

            self._is_accumulating_tool = False
            self._pending_buffer = ""
            self._tool_buffer = ""

            # Dispatch the tool call silently. The ChatMixin will handle the UI processing block.
            self._dispatch_closed_tag("tool", opening_tag, json_body, full_tool_call)
            return  # Exit early; the tool call has been dispatched

        # ── Discard incomplete XML-tag-per-tool accumulation (unclosed block) ──
        # Generation ended mid-block without a closing `</tool_NAME>`. The XML
        # form is never dispatched from `_StreamState`, so the partial body is
        # suppressed wholesale (never leaked). Any trailing prose after an
        # (impossible) partial close is discarded with it — a truncated block
        # is not a complete action and must not surface in the chat transcript.
        if self._is_accumulating_tool_name:
            self._is_accumulating_tool_name = False
            self._tool_name_buffer = ""
            self._tool_name_closing = ""
            self._pending_buffer = ""
            return

        # ── Force-dispatch incomplete secondary tags (unclosed <skill>, <note>, etc.) ──
        if self._is_accumulating_secondary:
            # Merge any body text still parked in the pending buffer (single-chunk
            # feeds return from the entry block before the close-check runs, so
            # the body lives in _pending_buffer until the next feed or this flush).
            self._secondary_buffer += self._pending_buffer
            self._pending_buffer = ""

            # Extract the body and closing tag precisely if the closing tag
            # already arrived inside the merged buffer.
            close_match = re.search(re.escape(self._secondary_closing_tag), self._secondary_buffer, re.IGNORECASE)
            # lollms_form: the model may emit an HTML-ESCAPED closer
            # ("&lt;/lollms_form&gt;"). If the literal closer is absent, also
            # accept the escaped spelling so the block still closes cleanly.
            if close_match is None and self._secondary_tag_name == "lollms_form":
                _esc_closer = self._secondary_closing_tag.replace("<", "&lt;").replace(">", "&gt;")
                close_match = re.search(re.escape(_esc_closer), self._secondary_buffer, re.IGNORECASE)
                if close_match is not None:
                    self._secondary_buffer = (
                        self._secondary_buffer[:close_match.start()]
                        + self._secondary_closing_tag
                        + self._secondary_buffer[close_match.end():]
                    )
                    close_match = re.search(re.escape(self._secondary_closing_tag), self._secondary_buffer, re.IGNORECASE)
            if close_match:
                close_idx = close_match.start()
                close_len = close_match.end() - close_match.start()
                body_content = self._secondary_buffer[len(self._secondary_open_tag):close_idx]
                full_match_text = self._secondary_buffer[:close_idx + close_len]
                remaining_text = self._secondary_buffer[close_idx + close_len:]
            else:
                body_content = self._secondary_buffer[len(self._secondary_open_tag):]
                full_match_text = self._secondary_buffer + self._secondary_closing_tag
                remaining_text = ""

            self._is_accumulating_secondary = False

            if full_match_text not in self.processed_tags:
                self.processed_tags.add(full_match_text)
                self._dispatch_closed_tag(
                    _canonical_media_tag(self._secondary_tag_name),
                    self._secondary_open_tag,
                    body_content.strip(),
                    full_match_text
                )

            # Context visibility tags and image tags close their own
            # <processing> block with a status meta inside the dispatcher;
            # do not emit a duplicate close.
            if self._secondary_tag_name not in ("unlock_file", "lock_file", "hide_file", "agent", "generate_image", "edit_image", "generate_video", "edit_video", "generate_music", "edit_music", "synthesize_speech", "lollms_form", "lollms_inline"):
                if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    proc_close_tag = f'\n<!-- status:finished -->\n</processing>\n'
                    self.ai_message.content += proc_close_tag
                    _cb(self.callback, proc_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                self._processing_block_open = False

            self._secondary_tag_name = ""
            self._secondary_closing_tag = ""
            self._secondary_open_tag = ""
            self._secondary_buffer = ""
            self._secondary_attrs = {}

            if remaining_text.strip():
                self._pending_buffer = remaining_text

            # ── ONE-ACTION-PER-TURN: Halt generation immediately ──
            self._action_dispatched = True
            return

        # ── 🛑 POST-STREAM <done/> / <end/> SWEEP (DEFENSE-IN-DEPTH) ──
        # The streaming interceptor in feed() can miss <done/> when the parser
        # is inside a code fence, inline code, artifact, or secondary tag state.
        # After all buffers are flushed, scan the ENTIRE accumulated content
        # for any termination tag that was missed, strip it, and set the flag.
        if not self._done_detected:
            done_pattern = re.compile(r'(?i)</*\s*(?:done|end)\s*/?\s*>')
            if done_pattern.search(self.ai_message.content):
                _dbg("[StreamState] Post-stream sweep detected missed <done/> or <end/> tag. Setting termination flag.")
                self._done_detected = True
                self.ai_message.content = done_pattern.sub('', self.ai_message.content).strip()


        if self._action_dispatched:
            self._pending_buffer = ""
            return

        if self._pending_buffer and not self.artefact_tracker.is_inside_artefact \
                and not self._is_accumulating_tool and not self._is_accumulating_secondary:
            if not self._done_detected:
                pending_done_re = re.compile(r'(?i)</*\s*(?:done|end)\s*/?\s*>')
                if pending_done_re.search(self._pending_buffer):
                    _dbg("[StreamState] Post-flush sweep detected <done/> in pending buffer. Setting termination flag.")
                    self._done_detected = True
                    self._pending_buffer = pending_done_re.sub('', self._pending_buffer)

            complete_tag_re = re.compile(
                r'(?ms)^[ \t]*<(artifact|artefact|skill|note)\s([^>]*)>(.*?)</\1>',
                re.IGNORECASE,
            )
            parked_matches = list(complete_tag_re.finditer(self._pending_buffer))
            for parked_match in parked_matches:
                full_match_text = parked_match.group(0)
                if full_match_text in self.processed_tags:
                    continue
                self.processed_tags.add(full_match_text)
                opening_tag_end = full_match_text.index('>') + 1
                _parked_tag_name = parked_match.group(1).lower()
                # ── 🛡️ ENSURE PROCESSING BLOCK IS OPEN (PARKED PATH) ──
                # Parked tags bypass the normal feed() pre-open emission. Open
                # the block here so the user sees the action instead of a
                # silent artifact/note/skill creation.
                _parked_attrs_str = full_match_text[:opening_tag_end]
                _parked_title_match = re.search(r'(?:name|title)=["\']([^"\']+)["\']', _parked_attrs_str, re.IGNORECASE)
                _parked_title = _parked_title_match.group(1) if _parked_title_match else _parked_tag_name
                self._ensure_processing_block_open(
                    tag_type="artefact" if _parked_tag_name in ("artifact", "artefact") else _parked_tag_name,
                    title=_parked_title,
                )
                self._dispatch_closed_tag(
                    _parked_tag_name,
                    _parked_attrs_str,
                    parked_match.group(3).strip(),
                    full_match_text,
                )
                # Close the block (guarded — the dispatcher may have already closed it).
                if self._processing_block_open and self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                    _parked_close = '\n<!-- status:finished -->\n</processing>\n'
                    self.ai_message.content += _parked_close
                    _cb(self.callback, _parked_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    self._processing_block_open = False
                self._action_dispatched = True
            if parked_matches:
                self._pending_buffer = complete_tag_re.sub('', self._pending_buffer)

            self._pending_buffer = re.sub(
                r'(?ms)^[ \t]*<(?:artifact|artefact|skill|note|scratchpad|lollms_inline|lollms_form|generate_image|edit_image|generate_video|edit_video|generate_music|edit_music|synthesize_speech|generate_speech|edit_speech|tool|effort)\b[^>]*$',
                '',
                self._pending_buffer,
                flags=re.IGNORECASE,
            )
            self._pending_buffer = re.sub(
                r'(?ms)^[ \t]*<processing\b[^>]*$',
                '',
                self._pending_buffer,
                flags=re.IGNORECASE,
            )
            # ── 🛑 PARTIAL `<tool` / `</tool` FRAGMENT STRIP (LEAK FIX) ──
            # If generation stopped mid-tag (e.g. `<tool` or `<tool>{partial`
            # with no closing `>`), the fragment can never be dispatched and
            # MUST NOT reach the UI. The `_is_accumulating_tool` branch above
            # handles the case where the opener completed; this strip catches
            # the case where the opener itself was truncated.
            self._pending_buffer = re.sub(
                r'(?is)</?tool\b[^>]*$',
                '',
                self._pending_buffer,
            )

        if self._pending_buffer or self.artefact_tracker.is_inside_artefact:
            # If we are still inside an artifact for some reason (unclosed tag), dump it to the UI
            if self.artefact_tracker.is_inside_artefact:
                # ── 🛑 TRUNCATED ARTIFACT RECOVERY ──
                # The LLM finished generation without closing the <artifact> tag.
                # This often happens with SEARCH/REPLACE blocks that hit max_tokens.
                # We synthesize the closing tag and attempt a best-effort dispatch.
                self._artefact_buffer += self._pending_buffer
                self._pending_buffer = ""

                # Check if we have a valid opening tag to extract attributes from
                lower_buf = self._artefact_buffer.lower()
                open_idx = lower_buf.find("<artifact")
                if open_idx == -1:
                    open_idx = lower_buf.find("<artefact")

                if open_idx != -1:
                    end_of_open_tag = self._artefact_buffer.find(">", open_idx)
                    if end_of_open_tag != -1:
                        opening_tag = self._artefact_buffer[open_idx:end_of_open_tag+1]
                        body_content = self._artefact_buffer[end_of_open_tag+1:]
                        # ── 🛡️ STRIP PARTIAL CLOSING TAG FROM BODY ──
                        # The model sometimes truncates the closing tag to
                        # `</artifact` (no `>`). When flush synthesizes the close,
                        # that fragment would otherwise be baked INTO the body and
                        # then leak into the transcript on the next default-forward
                        # pass. Strip any trailing partial closing artifact tag
                        # (with optional whitespace) before dispatch.
                        body_content = re.sub(
                            r'(?is)\s*</(?:artifact|artefact)\b[^>]*$',
                            '',
                            body_content,
                        )
                        closing_tag = "</artifact>"
                        full_match_text = opening_tag + body_content + closing_tag

                        is_patch = "<<<<<<< SEARCH" in body_content
                        is_truncated_patch = is_patch and not re.search(
                            r'^>{6,8}(?:\s*\w+)?\s*$', body_content, re.MULTILINE
                        )
                        is_truncated_full = not is_patch

                        if is_truncated_patch or is_truncated_full:
                            # ── TRUNCATED ARTIFACT REJECTION ──
                            # Generation stopped before the artifact body was
                            # complete (or before the final >>>>>>> REPLACE
                            # sentinel arrived). Registering this as a success
                            # teaches the model that prose-claims equal
                            # completed files, which is the root cause of
                            # phantom completion hallucinations. We flag the
                            # dispatch as failed and let ChatMixin inject a
                            # corrective round.
                            self._last_dispatch_failed = True
                            self._action_dispatched = True
                            ASCIIColors.warning(
                                "[StreamState] Truncated artifact intercepted "
                                f"(patch={is_patch}). Rejecting dispatch and flagging failure."
                            )

                            if self.event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                                proc_close = (
                                    f"\n* ⚠️ Artifact generation was INTERRUPTED before completion "
                                    f"(received {len(body_content)} chars). The file was NOT saved.\n"
                                    f"<!-- status:failure -->\n</processing>\n"
                                )
                                self.ai_message.content += proc_close
                                _cb(self.callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                            self.artefact_tracker.close()
                            self._artefact_buffer = ""
                            self._pending_buffer = ""
                            return

                        if full_match_text not in self.processed_tags:
                            self.processed_tags.add(full_match_text)
                            ASCIIColors.warning("[StreamState] Detected truncated artifact. Attempting best-effort dispatch.")
                            # ── 🛡️ ENSURE PROCESSING BLOCK IS OPEN (FLUSH PATH) ──
                            # The normal feed() State-2 path opens the block before
                            # dispatching. This flush path bypasses that — without
                            # this guard, the truncated artifact creates silently
                            # (no <processing> in the transcript) and the user
                            # never sees the action ("artifact went under the radar").
                            _trunc_title = "artifact"
                            _trunc_match = re.search(r'(?:name|title)=["\']([^"\']+)["\']', opening_tag, re.IGNORECASE)
                            if _trunc_match:
                                _trunc_title = _trunc_match.group(1)
                            _trunc_lang_match = re.search(r'language=["\']([^"\']*)["\']', opening_tag, re.IGNORECASE)
                            _trunc_lang = _trunc_lang_match.group(1) if _trunc_lang_match else ""
                            self._ensure_processing_block_open(
                                tag_type="artefact",
                                title=_trunc_title,
                                extra_attrs=f'language="{_trunc_lang}"',
                            )
                            # Emit an opening status line so the block is not empty.
                            _trunc_status = f"💻 Writing code... (recovered from truncated stream)\n"
                            self.ai_message.content += _trunc_status
                            _cb(self.callback, _trunc_status, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            self._dispatch_closed_tag(
                                "artifact",
                                opening_tag,
                                body_content.strip(),
                                full_match_text
                            )

                        # Close the processing block (guarded by the latch — the
                        # dispatcher may have already closed it on failure paths).
                        if self._processing_block_open:
                            proc_close_tag = '\n<!-- status:finished -->\n</processing>\n'
                            self.ai_message.content += proc_close_tag
                            _cb(self.callback, proc_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            self._processing_block_open = False

                        # Mark that an action was dispatched so the loop continues correctly
                        self._action_dispatched = True
                        self.artefact_tracker.close()
                        self._artefact_buffer = ""
                        return

                # Fallback: if we couldn't parse the opening tag, just dump to UI
                self.ai_message.content += self._artefact_buffer
                _cb(self.callback, self._artefact_buffer, MSG_TYPE.MSG_TYPE_CHUNK)
                self._artefact_buffer = ""
                self.artefact_tracker.close()
            else:
                clean_leftover = self._pending_buffer.strip()
                # ── 🛡️ STRIP ARTEFACT-FAMILY TAGS FROM LEFTOVER ──
                # A stray, never-dispatched artifact opening/closing tag held in
                # the pending buffer at end-of-stream must not be persisted into
                # ai_message.content. Remove it defensively before flushing.
                if clean_leftover:
                    clean_leftover = re.sub(
                        r'(?is)</?(?:artifact|artefact)\b[^>]*?>',
                        '',
                        clean_leftover,
                    ).strip()
                if clean_leftover:
                    self.ai_message.content += clean_leftover
                    _cb(self.callback, clean_leftover, MSG_TYPE.MSG_TYPE_CHUNK)
            self._pending_buffer = ""

    def get_tool_call_json(self) -> Optional[str]:
        return self.tool_json_data if self.tool_trigger else None

    def get_clean_text_so_far(self) -> str:
        return self.ai_message.content

# ── Context-compression helpers (module-level, shared by chat() hooks) ──────

def _summ_cb_if_available(lollms_client):
    """
    Build a chunk-summarizer callable for ``compress_context()`` that folds a
    chunk of history into a short note using the discussion's LLM binding.

    Signature matches the compressor contract: ``fn(text, index, total) -> str``.
    ``index == -1`` requests the FINAL merge pass over the combined chunk-notes.
    Returns ``None`` when the client cannot generate text, so the compressor
    degrades gracefully to file/image unloading only.
    """
    if lollms_client is None or not callable(getattr(lollms_client, "generate_text", None)):
        return None

    def _summarize(text: str, index: int, total: int) -> str:
        if not text:
            return ""
        if index == -1:
            instruction = (
                "You are a context compressor. Merge these partial notes into ONE "
                "dense technical summary. Preserve decisions, constraints, file "
                "paths, code identifiers, and open tasks. Drop pleasantries and "
                "redundancy. Return only the merged summary."
            )
        else:
            instruction = (
                "You are a context compressor. Summarize this slice of an ongoing "
                "agent conversation into a FEW dense lines. Preserve technical "
                "facts, decisions, code identifiers, file paths, and the current "
                "goal. Do not invent details. Return only the summary."
            )
        try:
            out = lollms_client.generate_text(
                text,
                system_prompt=instruction,
                n_predict=512,
                temperature=0.1,
            )
        except Exception:
            return ""
        return (out or "").strip()

    return _summarize


def _maybe_fold_virtual_history_in_place(
    virtual_history,
    summarize_fn=None,
    *,
    keep_recent: int = 8,
    force: bool = False,
):
    """
    Prune the transient ``virtual_history`` list used inside ``chat()`` in
    place so the next LLM round sends a smaller payload.

    ``compress_context()`` / ``compress_current_context()`` fold the *persisted*
    branch history, but they never touch the live ``virtual_history`` transcript
    that ``chat()`` accumulates and re-sends each round. That gap is what
    produces the "I compressed but it still bloated and crashed" cycle: the
    persisted branch shrank while the request payload kept growing.

    This helper closes the gap by trimming ``virtual_history`` to at most
    ``keep_recent`` trailing messages, replacing the dropped prefix with a
    single synthetic ``system`` marker. It is a NO-OP when the transcript
    already fits (``len <= keep_recent``) unless ``force=True``.

    ``summarize_fn`` (``fn(text, index, total) -> str``) is used when supplied:
    the dropped prefix is folded through it so the marker carries a real
    synopsis instead of a bare count. Any summarizer failure falls back to the
    lightweight count marker. Returns the number of messages removed.
    """
    if virtual_history is None or not isinstance(virtual_history, list):
        return 0
    if len(virtual_history) <= keep_recent and not force:
        return 0
    note = None
    if callable(summarize_fn):
        dropped_text = _collect_virtual_history_text(
            virtual_history, keep_recent=keep_recent,
        )
        if dropped_text:
            try:
                note = summarize_fn(dropped_text, 0, 1) or None
            except Exception:
                note = None
    return _prune_virtual_history_in_place(
        virtual_history, keep_recent=keep_recent, folded_note=note,
    )


def _collect_virtual_history_text(virtual_history, *, keep_recent: int) -> str:
    """Concatenate the ``content`` of the prefix that pruning would drop."""
    total = len(virtual_history)
    keep = max(0, min(keep_recent, total))
    prefix = virtual_history[: total - keep] if keep else virtual_history
    parts = []
    for entry in prefix:
        if isinstance(entry, dict):
            content = entry.get("content", "")
        else:
            content = getattr(entry, "content", "")
        if isinstance(content, str) and content.strip():
            parts.append(content)
    return "\n".join(parts)


def _prune_virtual_history_in_place(
    virtual_history, *, keep_recent: int = 8, folded_note: Optional[str] = None,
) -> int:
    """
    Trim ``virtual_history`` in place to at most ``keep_recent`` trailing
    messages, folding the dropped prefix into one compact ``system`` marker.
    Returns the number of messages removed (0 when nothing was pruned).
    """
    if virtual_history is None or not isinstance(virtual_history, list):
        return 0
    total = len(virtual_history)
    if total <= keep_recent:
        return 0

    dropped = total - keep_recent
    # Preserve a leading system prompt when present, and keep the recent tail.
    head_offset = 0
    tail_guard = 0
    _first = virtual_history[0] if virtual_history else None
    _first_is_system = (
        (isinstance(_first, dict) and _first.get("role") == "system")
        or (getattr(_first, "sender_type", None) == "system")
    )
    if _first_is_system:
        head_offset = 1
        dropped -= 1
        if dropped <= 0:
            return 0
    kept_tail = virtual_history[total - keep_recent:]
    # Build the compaction marker as a SimpleNamespace (not a bare dict) so it is
    # homogeneous with every other virtual_history entry, all of which expose
    # ``sender_type`` / ``content``. A raw dict here crashed downstream
    # consumers such as _split_rounds (vh.sender_type -> AttributeError).
    if folded_note:
        content = (
            f"[context-compressed] {dropped} earlier message(s) folded into "
            f"this synopsis; {keep_recent} most recent turns retained:\n\n"
            f"{folded_note}"
        )
    else:
        content = (
            f"[context-compressed] {dropped} earlier message(s) were pruned "
            f"to fit the model window; {keep_recent} most recent turns retained."
        )
    marker = SimpleNamespace(sender_type="system", content=content)
    if head_offset:
        new_list = virtual_history[:1] + [marker] + kept_tail
    else:
        new_list = [marker] + kept_tail
    virtual_history[:] = new_list
    return dropped


# ── ChatMixin Implementation ────────────────────────────────────────────────

_PROCESSING_OPEN_RE = re.compile(r"<processing\b(?![^>]*?/>)[^>]*>", re.IGNORECASE)


def _balance_processing_blocks(text: str) -> str:
    """Guarantee every ``<processing …>`` block opened in ``text`` is closed.

    A model may emit a ``<processing>`` tool/artifact block (left at
    ``<!-- status:running -->``) and then keep writing its final answer WITHOUT
    ever emitting ``</processing>``. Clients then render a perpetual RUNNING
    spinner because the block never closes. This pure helper appends a
    canonical closing block (``<!-- status:success -->\\n</processing>``) for
    each unbalanced, non-self-closing opener so no message is ever persisted
    with a dangling processing tag.

    Self-closing ``<processing …/>`` openers are exempt (they never need a
    closer). Text with no ``<processing`` substring is returned unchanged.
    """
    if not text or "<processing" not in text.lower():
        return text
    openers = len(_PROCESSING_OPEN_RE.findall(text))
    closers = text.lower().count("</processing>")
    missing = openers - closers
    if missing <= 0:
        return text
    closer = "\n<!-- status:success -->\n</processing>\n"
    return text.rstrip() + closer * missing


class ChatMixin:
    """ChatMixin: orchestrates RAG, tiered memory, delegation, and alternating tool rounds."""

    if TYPE_CHECKING:
        # Attributes/methods supplied by the composed LollmsDiscussion class.
        lollmsClient: Any
        artefacts: Any
        memory_manager: Any
        active_branch_id: Optional[str]
        workspace_data_path: Optional[str]
        _pending_forms_store: Dict[str, Dict]
        _affected_artefacts_this_turn: List[Any]
        def get_message(self, *args: Any, **kwargs: Any) -> Any: ...
        def add_message(self, *args: Any, **kwargs: Any) -> Any: ...
        def commit(self, *args: Any, **kwargs: Any) -> Any: ...

    _WORKSPACE_SCAN_CACHE_KEY = "_workspace_scan_cache"

    # ── 🔎 AUTO-DETECTION: TURN-LEVEL TOOLSET ADMISSION ──
    # Extension → tool-library feed. The chat layer inspects the discussion
    # workspace (physical files) plus artefacts (in-memory titles) and drives
    # the LCP binding's session-flag / file-type gates from what is ACTUALLY
    # present. This is the single source of truth for auto-admitting toolsets
    # when the user activates them implicitly by dropping a file in the
    # workspace. Explicit enable_* flags remain sovereign overrides.
    _OFFICE_EXT_TO_LIBRARY = {
        ".pptx": ("powerpoint_tools", "enable_powerpoint"),
        ".pptm": ("powerpoint_tools", "enable_powerpoint"),
        ".docx": ("word_tools", "enable_word"),
        ".docm": ("word_tools", "enable_word"),
        ".xlsx": ("excel_tools", "enable_excel"),
        ".xlsm": ("excel_tools", "enable_excel"),
        ".pdf": ("pdf_tools", "enable_pdf"),
        # Power BI artifacts. A .pbip project folder is scanned by its pointer
        # file; .bim/.tmdl are the model documents themselves.
        ".pbip": ("powerbi_tools", "enable_powerbi"),
        ".bim": ("powerbi_tools", "enable_powerbi"),
        ".tmdl": ("powerbi_tools", "enable_powerbi"),
        # Outlook items.
        ".eml": ("outlook_tools", "enable_outlook"),
        ".ics": ("outlook_tools", "enable_outlook"),
        ".vcf": ("outlook_tools", "enable_outlook"),
    }

    # Classic text-family extensions that auto-admit the (step-2) unified
    # classic document toolset. Kept narrow on purpose: only text formats
    # that the classic read/write/grep tools can actually handle byte-for-byte.
    _CLASSIC_DOC_EXTENSIONS = frozenset({
        ".txt", ".md", ".markdown", ".rst",
        ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
        ".xml", ".html", ".htm", ".xhtml", ".svg",
        ".py", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs",
        ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".hh",
        ".cs", ".java", ".kt", ".go", ".rs", ".rb", ".php", ".swift",
        ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd",
        ".sql", ".graphql", ".gql",
        ".css", ".scss", ".sass", ".less",
        ".tex", ".bib",
        ".csv", ".tsv",
        ".log", ".env",
    })

    def _collect_turn_file_types(self, workspace_dir: Path) -> set:
        """Collects every file extension this turn will be asked to handle.

        Unions:
          1. Physical files discovered by the cached workspace scan
             (respects `_workspace_write_revision` + top-level mtime
             fingerprint invalidation, so it is O(1) on repeated calls).
          2. Artefact titles registered in the DB (files that may live only in
             the artefact store or in a versioned twin on disk).

        Caching: the derived extension set is memoized on
        `_workspace_turn_file_types_cache` keyed by the scan revision AND the
        current artifact count, so both sources stay in sync without re-walking
        or re-enumerating raw artifacts on every prompt.

        Returns a lowercase, dotted extension set: {".pdf", ".docx", ...}.
        Extensions with no suffix are excluded.
        """
        art_manager = getattr(self, "artefacts", None)
        artefact_count = 0
        try:
            if art_manager is not None and hasattr(art_manager, "_get_all_raw"):
                # _get_all_raw is the authoritative count source; we only
                # read len() here, not the list itself, unless the cache is
                # cold.
                artefact_count = len(art_manager._get_all_raw() or [])
        except Exception:
            artefact_count = -1  # sentinel: cache key not usable

        cache_key = (
            int(getattr(self, "_workspace_write_revision", 0)),
            artefact_count,
        )
        cached = getattr(self, "_workspace_turn_file_types_cache", None)
        if cached is not None and cached.get("key") == cache_key:
            return cached["types"]

        detected: set = set()

        try:
            all_files, _, _ = self._cached_workspace_file_scan(workspace_dir)
            for f in all_files:
                try:
                    if f.is_file() and f.suffix:
                        detected.add(f.suffix.lower())
                except OSError:
                    continue
        except Exception:
            pass

        if art_manager is not None:
            raw_arts: List[Dict[str, Any]] = []
            try:
                if hasattr(art_manager, "_get_all_raw"):
                    raw_arts = list(art_manager._get_all_raw() or [])
                elif hasattr(art_manager, "discover"):
                    raw_arts = list(art_manager.discover() or [])
            except Exception:
                raw_arts = []
            for art in raw_arts:
                title = (art.get("title") or "") if isinstance(art, dict) else ""
                if not title:
                    continue
                try:
                    suffix = Path(title).suffix.lower()
                except Exception:
                    suffix = ""
                if suffix:
                    detected.add(suffix)

        object.__setattr__(
            self, "_workspace_turn_file_types_cache",
            {"key": cache_key, "types": detected},
        )
        return detected

    def _resolve_toolset_admission(
        self,
        workspace_dir: Path,
        enable_powerpoint: bool,
        enable_word: bool,
        enable_excel: bool,
        enable_pdf: bool,
        enable_office_files: bool,
        enable_image_generation: bool = False,
        enable_image_editing: bool = False,
        enable_powerbi: bool = False,
        enable_outlook: bool = False,
    ) -> Dict[str, Any]:
        """Merges explicit flags with file-type auto-detection into one plan.

        Returns a dict the chat layer and the LCP binding both consume:

          • session_flags: full flag dict to deliver via set_session_flags().
          • workspace_file_types: detected extensions for file-type gates.
          • office_requests: ordered, de-duplicated list of
              (library_stem, enable_flag_name, admission_set_name)
            to mount unconditionally this turn. Explicit flags and
            file-type detection both feed this list.
          • classic_doc_needed: True when any classic text extension is
            present (feeds the classic document toolset in step 2).

        Precedence: an explicit flag is always on; auto-detection can only
        ADD libraries — never remove ones activated by a flag.
        """
        detected = self._collect_turn_file_types(workspace_dir)

        explicit_flag_state: Dict[str, bool] = {
            "enable_powerpoint": bool(enable_powerpoint),
            "enable_word": bool(enable_word),
            "enable_excel": bool(enable_excel),
            "enable_pdf": bool(enable_pdf),
            "enable_office_files": bool(enable_office_files),
            "enable_image_generation": bool(enable_image_generation),
            "enable_image_editing": bool(enable_image_editing),
            "enable_powerbi": bool(enable_powerbi),
            "enable_outlook": bool(enable_outlook),
        }

        office_requests: Dict[str, str] = {}
        if enable_powerpoint:
            office_requests["powerpoint_tools"] = "enable_powerpoint"
        if enable_word:
            office_requests["word_tools"] = "enable_word"
        if enable_excel:
            office_requests["excel_tools"] = "enable_excel"
        if enable_pdf:
            office_requests["pdf_tools"] = "enable_pdf"
        if enable_powerbi:
            office_requests["powerbi_tools"] = "enable_powerbi"
        if enable_outlook:
            office_requests["outlook_tools"] = "enable_outlook"
        # Image editing/generation: the only multimodal image library shipped
        # under default_tools is ``image_editing_tools`` (tool_edit_image).
        # There is no separate ``image_generation_tools`` library — generation
        # is a TTI binding concern surfaced elsewhere. Admitting the editing
        # library whenever EITHER image flag is set lets the LLM edit images
        # produced during the same turn.
        if enable_image_generation or enable_image_editing:
            office_requests["image_editing_tools"] = (
                "enable_image_editing" if enable_image_editing else "enable_image_generation"
            )

        auto_admitted: List[str] = []
        for ext, (library_stem, flag_name) in self._OFFICE_EXT_TO_LIBRARY.items():
            if ext in detected and library_stem not in office_requests:
                office_requests[library_stem] = flag_name
                auto_admitted.append(library_stem)

        classic_doc_needed = bool(self._CLASSIC_DOC_EXTENSIONS & detected)

        session_flags = dict(explicit_flag_state)
        for library_stem, flag_name in office_requests.items():
            session_flags[flag_name] = True

        if auto_admitted:
            _dbg(
                f"[ChatMixin] File-type auto-admission: {sorted(auto_admitted)} "
                f"(detected={sorted(detected)})"
            )
        if classic_doc_needed:
            _dbg(
                "[ChatMixin] Classic document extensions present — classic doc "
                "toolset will be requested (step 2 implementation)."
            )

        return {
            "session_flags": session_flags,
            "workspace_file_types": detected,
            "office_requests": list(office_requests.items()),
            "classic_doc_needed": classic_doc_needed,
        }

    def _cached_workspace_file_scan(self, workspace_dir: Path):
        """
        Cached workspace file classification.

        The full `rglob('*')` walk plus suffix classification is expensive and
        was previously recomputed on every chat() call — including for every
        spawned Worker inside a delegation. The cache is invalidated by the
        workspace write revision (`_workspace_write_revision`), which is
        bumped whenever an artifact write, tool file mutation, or context
        visibility change occurs.

        Returns:
            (all_files, has_data_files, has_doc_files) — identical semantics
            to the previous inline scan. The cache additionally carries
            ``has_sqlite_files`` for the SQLite-triggered toolset admission
            (auto-attach of data-scouting tools whenever a SQLite DB is
            present in the workspace — independent of ``enable_data_tools``)
            and ``has_git_dir`` for the git-triggered toolset admission
            (auto-mount of git tools whenever a ``.git`` repository is
            detected in the current folder).
        """
        data_extensions = {".csv", ".tsv", ".db", ".sqlite", ".sqlite3", ".sqlconn",
                           ".xlsx", ".xls", ".parquet", ".ttl", ".rdf"}
        doc_extensions = {".pdf", ".docx", ".pptx", ".odt", ".epub", ".txt", ".md", ".json", ".yaml", ".xml"}
        sqlite_extensions = {".db", ".sqlite", ".sqlite3"}

        # ── 🚀 TWO-TIER CACHE (REVISION + MTIME FINGERPRINT) ──
        # Tier 1 (cheap): the `_workspace_write_revision` counter. Bumped only
        #   when an artifact write or explicit context change occurs. On a
        #   common turn with no writes, this returns the cached result in O(1).
        # Tier 2 (cheap): even when the revision changed (a tool fired and
        #   bumped it via _bump_environment_epoch), the actual workspace may
        #   have hundreds of files that were just re-touched but the file SET
        #   is identical. A quick `os.scandir` stat walk of the root's
        #   immediate children gives us an mtime fingerprint in milliseconds;
        #   if the fingerprint is unchanged, we reuse the (potentially heavy)
        #   cached `all_files` list without doing the full `rglob`.
        #
        # This makes the scan path effectively O(children) on the common
        # case, and only pays the full `rglob` cost when the file set or
        # mtimes genuinely changed.
        revision = int(getattr(self, "_workspace_write_revision", 0))
        cache = getattr(self, "_workspace_scan_cache", None)
        if cache is not None and cache.get("revision") == revision:
            return cache["all_files"], cache["has_data_files"], cache["has_doc_files"]

        # Tier 2: cheap mtime fingerprint of top-level entries.
        if cache is not None and workspace_dir.exists():
            try:
                fingerprint = _workspace_top_level_fingerprint(workspace_dir)
                if cache.get("fingerprint") == fingerprint:
                    # Same top-level mtime/size signature: the file set is
                    # almost certainly unchanged. Refresh only the revision
                    # tag so tier-1 hits next time, and return the cached
                    # results without a full rglob.
                    cache["revision"] = revision
                    return cache["all_files"], cache["has_data_files"], cache["has_doc_files"]
            except Exception:
                pass  # Fall through to full scan on any filesystem hiccup

        if not workspace_dir.exists():
            all_files: List[Path] = []
            has_data_files = False
            has_doc_files = False
            has_sqlite_files = False
        else:
            all_files = list(workspace_dir.rglob("*"))
            file_list = [f for f in all_files if f.is_file()]
            has_data_files = any(f.suffix.lower() in data_extensions for f in file_list)
            has_doc_files = any(f.suffix.lower() in doc_extensions for f in file_list)
            has_sqlite_files = any(f.suffix.lower() in sqlite_extensions for f in file_list)

        # ── 🌿 GIT REPO DETECTION ──
        # A `.git` DIRECTORY marks a real git repository. We probe both the
        # tool workspace (where LCP commands run) and its immediate parent
        # (the "current folder" — the project the user opened). A `.git`
        # FILE is a legitimate git feature (worktrees / submodules use a
        # gitlink file), so we honour both forms when present.
        has_git_dir = False
        for _candidate_root in (workspace_dir, workspace_dir.parent):
            try:
                _git_path = _candidate_root / ".git"
                if _git_path.exists() and (_git_path.is_dir() or _git_path.is_file()):
                    has_git_dir = True
                    break
            except OSError:
                continue

        try:
            fingerprint = (
                _workspace_top_level_fingerprint(workspace_dir)
                if workspace_dir.exists() else None
            )
        except Exception:
            fingerprint = None

        object.__setattr__(
            self, "_workspace_scan_cache",
            {
                "revision": revision,
                "fingerprint": fingerprint,
                "all_files": all_files,
                "has_data_files": has_data_files,
                "has_doc_files": has_doc_files,
                "has_sqlite_files": has_sqlite_files,
                "has_git_dir": has_git_dir,
            },
        )
        # Invalidate the downstream extension-set cache: it derives from this
        # scan and MUST recompute on the next `_collect_turn_file_types` call.
        object.__setattr__(self, "_workspace_turn_file_types_cache", None)
        return all_files, has_data_files, has_doc_files

    def _workspace_has_sqlite_files(self, workspace_dir: Path) -> bool:
        """True when at least one SQLite-family file (*.db / *.sqlite / *.sqlite3)
        lives in the workspace. Reads the scan cache (populated by
        ``_cached_workspace_file_scan``); forces a scan when the cache is cold."""
        self._cached_workspace_file_scan(workspace_dir)
        cache = getattr(self, "_workspace_scan_cache", None) or {}
        return bool(cache.get("has_sqlite_files", False))

    def _workspace_has_git_dir(self, workspace_dir: Path) -> bool:
        """True when the tool workspace (or its immediate parent — the
        'current folder') contains a ``.git`` repository. Reads the scan
        cache (populated by ``_cached_workspace_file_scan``); forces a
        scan when the cache is cold."""
        self._cached_workspace_file_scan(workspace_dir)
        cache = getattr(self, "_workspace_scan_cache", None) or {}
        return bool(cache.get("has_git_dir", False))

    def __init__(self, *args, **kwargs):
        """Initialize ChatMixin with sequential cancellation support."""
        # Simple boolean flag for sequential control
        object.__setattr__(self, '_cancel_flag', False)
        super().__init__(*args, **kwargs)
        object.__setattr__(self, '_delegation_depth', 0)
        object.__setattr__(self, '_worker_counter', 0)
        # Caches used by _cached_workspace_file_scan() / _collect_turn_file_types().
        # Initialized here so the first chat() call never trips an AttributeError.
        object.__setattr__(self, '_workspace_scan_cache', None)
        object.__setattr__(self, '_workspace_turn_file_types_cache', None)
        object.__setattr__(self, '_last_full_artefact_sync_revision', -1)
        from ..lollms_memory.lollms_memory import FailureMemory
        object.__setattr__(self, '_failure_memory', FailureMemory())

    def cancel_generation(self) -> bool:
        """
        Signals the active generation loop to stop gracefully.
        """
        object.__setattr__(self, '_cancel_flag', True)

        # Propagate to client immediately to stop low-level streaming
        if hasattr(self, 'lollmsClient') and self.lollmsClient:
            try:
                if hasattr(self.lollmsClient, 'cancel'):
                    self.lollmsClient.cancel()
                elif hasattr(self.lollmsClient, 'llm') and hasattr(self.lollmsClient.llm, 'cancel'):
                    self.lollmsClient.llm.cancel()
            except Exception:
                pass
        return True

    def is_generation_cancelled(self) -> bool:
        """
        Checks if cancellation has been requested.

        Returns:
            bool: True if cancellation is active, False otherwise.
        """
        return getattr(self, '_cancel_flag', False)

    def reset_cancel_state(self) -> None:
        """Resets the cancellation flag for a new generation turn."""
        object.__setattr__(self, '_cancel_flag', False)

    def _get_pending_forms(self) -> Dict[str, Dict]:
        if not hasattr(self, '_pending_forms_store'):
            object.__setattr__(self, '_pending_forms_store', {})
        return self._pending_forms_store

    def _dump_error(
        self,
        error: Exception,
        context_desc: str,
        round_count: int,
        extra_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Writes a detailed, host-path-sanitized error log to the discussion debug dumps directory."""
        ws_path = getattr(self, "workspace_data_path", None)
        _core_dump_error(
            error=error,
            context_desc=context_desc,
            round_count=round_count,
            workspace_dir=Path(ws_path) if ws_path else None,
            extra_data=extra_data,
            debug_mode=bool(getattr(self, "_debug_mode", False)),
        )

    def has_resumable_turn(self, branch_tip_id: Optional[str] = None) -> bool:
        """Checks if the active branch ends with an incomplete or cancelled turn that can be resumed."""
        target_tip = branch_tip_id or getattr(self, "active_branch_id", None)
        if not target_tip:
            return False
        msg = self.get_message(target_tip)
        if not msg or getattr(msg, "sender_type", "") != "assistant":
            return False
        meta = getattr(msg, "metadata", {}) or {}
        return meta.get("turn_status") in ("in_progress", "cancelled") or bool(meta.get("virtual_history"))

    def resume_turn(
        self,
        ai_message_id: Optional[str] = None,
        streaming_callback: Optional[Callable] = None,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """
        Resumes an incomplete, paused, or cancelled turn from its last round checkpoint.
        Seamlessly restores virtual history and re-engages the agentic loop.
        """
        target_id = ai_message_id or getattr(self, "active_branch_id", None)
        if not target_id:
            raise ValueError("No active message to resume.")

        ai_msg = self.get_message(target_id)
        if not ai_msg or getattr(ai_msg, "sender_type", "") != "assistant":
            raise ValueError(f"Message '{target_id}' is not an assistant message.")

        meta = getattr(ai_msg, "metadata", {}) or {}
        persisted_vh = meta.get("virtual_history", [])
        parent_user_msg = self.get_message(ai_msg.parent_id) if ai_msg.parent_id else None
        original_prompt = parent_user_msg.content if parent_user_msg else ""

        # Migration fallback for older discussions without turn_status
        if not persisted_vh and ai_msg.content:
            persisted_vh = [{"sender_type": "assistant", "content": ai_msg.content}]

        ASCIIColors.info(
            f"[ChatMixin] 🔄 Resuming turn for message '{target_id}' "
            f"({len(persisted_vh)} virtual history steps restored)."
        )

        return self.chat(
            user_message=original_prompt,
            branch_tip_id=ai_msg.parent_id,
            add_user_message=False,
            streaming_callback=streaming_callback,
            resume_virtual_history=persisted_vh,
            **kwargs
        )

    def submit_form_response(self, form_id: str, answers: Dict[str, Any]) -> bool:
        pending = self._get_pending_forms()
        form_descriptor = pending.pop(form_id, None)
        if form_descriptor is None:
            ASCIIColors.warning(f"[Form] submit_form_response: form_id '{form_id}' not found.")
            return False

        answer_text = _format_form_answers_for_llm(form_descriptor, answers)
        self.add_message(
            sender="user",
            sender_type="user",
            content=answer_text,
            metadata={"form_id": form_id, "form_answers": answers},
        )

        cb = getattr(self, '_active_callback', None)
        _cb(cb, json.dumps({"form_id": form_id, "answers": answers}),
            MSG_TYPE.MSG_TYPE_FORM_SUBMITTED,
            {"form_id": form_id, "answers": answers, "form": form_descriptor})

        ASCIIColors.success(f"[Form] '{form_descriptor.get('title')}' answers injected.")
        return True

    def _sync_tool_artifacts(
        self,
        tool_name: str,
        files_before: Dict,
        files_after: Dict,
        callback: Optional[Callable]
    ) -> None:
        """
        Detects new and modified files by diffing before/after workspace snapshots,
        then registers them as artifacts following the Tool-Generated File Visibility Doctrine.
        This logic is shared between the direct-callable and LCP dispatch paths.

        COMMIT COALESCING: each `self.commit()` is a DB transaction plus a
        disk-twin reconciliation pass. A build tool that emits hundreds of
        files would previously fire one commit per detected file (500+ IO
        round trips). We coalesce commits within this method using a
        time-based batch window: commits are skipped unless >20ms have
        elapsed since the last one, and a final flush is always performed
        at method exit so no state is lost.
        """
        # Batch-commit state for this invocation.
        _batch_start_ns = time.monotonic_ns()
        _last_commit_ns = _batch_start_ns
        _pending_commit = False

        def _coalesced_commit() -> None:
            """Fires a commit unless one fired within the last 20ms."""
            nonlocal _last_commit_ns, _pending_commit
            now_ns = time.monotonic_ns()
            if (now_ns - _last_commit_ns) < 20_000_000:
                # Too soon; defer to batch flush.
                _pending_commit = True
                return
            try:
                self.commit()
            except Exception as commit_err:
                ASCIIColors.warning(
                    f"[ChatMixin] Batched commit failed inside _sync_tool_artifacts: {commit_err}"
                )
            _last_commit_ns = time.monotonic_ns()
            _pending_commit = False

        def _flush_batch_commit() -> None:
            """Guarantees any deferred commit is flushed at method exit."""
            nonlocal _pending_commit
            if _pending_commit:
                try:
                    self.commit()
                except Exception as commit_err:
                    ASCIIColors.warning(
                        f"[ChatMixin] Final batched commit failed inside _sync_tool_artifacts: {commit_err}"
                    )
            _pending_commit = False

        # Detect NEW files
        new_files = set(files_after.keys()) - set(files_before.keys())

        for rel_path in new_files:
            file_info = files_after[rel_path]
            rel_str = str(rel_path).replace("\\", "/")
            file_name = rel_str
            file_ext = rel_path.suffix.lower()
            file_path = file_info["path"]
            file_size = file_path.stat().st_size

            # Data files are as-is FILE artefacts (no dedicated DATA type).
            atype = ArtefactType.DOCUMENT
            if file_ext in (".py", ".js", ".ts", ".html", ".css", ".cir", ".net", ".op"):
                atype = ArtefactType.CODE
            elif file_ext in (".csv", ".tsv", ".db", ".sqlite", ".sqlite3", ".sqlconn",
                              ".xlsx", ".xls", ".parquet", ".ttl", ".rdf"):
                atype = ArtefactType.FILE
            elif file_ext in (".md", ".txt", ".log", ".out", ".trace", ".asc", ".raw", ".json",
                              ".yaml", ".yml", ".xml", ".pdf", ".docx", ".pptx", ".odt"):
                atype = ArtefactType.DOCUMENT
            elif file_ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp"):
                atype = ArtefactType.IMAGE

            rich_doc_bytes = None
            rich_doc_content = None
            if file_ext in (".docx", ".pptx", ".odt"):
                rich_doc_content = self._extract_rich_document_content(file_path, file_ext, tool_name, file_size)
                try:
                    rich_doc_bytes = file_path.read_bytes()
                except Exception as read_err:
                    ASCIIColors.warning(f"[ChatMixin] Failed to read physical bytes for '{file_name}': {read_err}")

            should_read_content = True
            content_placeholder = None
            physical_bytes = rich_doc_bytes

            if rich_doc_content is not None:
                should_read_content = False
                content_placeholder = rich_doc_content
            elif file_ext in _EXPLICIT_BINARY_EXTS:
                should_read_content = False
                content_placeholder = (
                    f"### Data File Generated: `{file_name}`\n\n"
                    f"This file was created by the tool `{tool_name}`.\n"
                    f"- **Type**: {file_ext.upper()} (Binary/Structured Data)\n"
                    f"- **Size**: {file_size:,} bytes\n"
                    f"- **Location**: `./{file_name}`\n\n"
                    f"> **Action**: You can download this file from the Workspace Artifacts panel or reference it in SQL/Python tools."
                )
                try:
                    physical_bytes = file_path.read_bytes()
                except Exception as read_err:
                    ASCIIColors.warning(f"[ChatMixin] Failed to read physical bytes for '{file_name}': {read_err}")
            else:
                try:
                    with open(file_path, 'rb') as f:
                        chunk = f.read(1024)
                        if b'\x00' in chunk:
                            should_read_content = False
                            content_placeholder = (
                                f"### Binary File Detected: `{file_name}`\n\n"
                                f"This file appears to be binary (contains null bytes).\n"
                                f"- **Type**: {file_ext.upper()} (Unknown Binary)\n"
                                f"- **Size**: {file_size:,} bytes\n"
                                f"- **Location**: `./{file_name}`\n\n"
                                f"> **Action**: Download from Workspace Artifacts panel."
                            )
                            try:
                                physical_bytes = file_path.read_bytes()
                            except Exception as read_err:
                                ASCIIColors.warning(f"[ChatMixin] Failed to read physical bytes for '{file_name}': {read_err}")
                        else:
                            forced_content = file_path.read_text(encoding='utf-8', errors='ignore')
                            file_info["content"] = forced_content
                            should_read_content = True
                except Exception as e:
                    should_read_content = False
                    content_placeholder = f"### File Error: `{file_name}`\n\nFailed to read or inspect file: {e}"

            if not should_read_content and content_placeholder:
                if file_ext in _ML_WEIGHT_EXTS:
                    # Model weight blobs are as-is FILE artefacts.
                    atype = ArtefactType.FILE
                # Tool-generated images default to SINGLE_ROUND: the LLM sees the
                # pixels on the next round, then the payload is freed. Other
                # binary artefacts stay TREE_UNLOCKABLE (no pixel payload).
                _binary_visibility = (
                    ArtefactVisibility.SINGLE_ROUND
                    if atype == ArtefactType.IMAGE
                    else ArtefactVisibility.TREE_UNLOCKABLE
                )
                existing_art = self.artefacts.get(file_name)
                _agentic_mode = bool(getattr(self, "disable_artefact_versioning", False))
                if existing_art:
                    art = self.artefacts.update(
                        title=file_name,
                        new_content=content_placeholder,
                        new_type=atype,
                        active=False,
                        visibility=_binary_visibility,
                        physical_data=physical_bytes,
                        logical_content=None if _agentic_mode else content_placeholder,
                        commit_message=f"Updated binary file by tool '{tool_name}'"
                    )
                else:
                    art = self.artefacts.add(
                        title=file_name,
                        artefact_type=atype,
                        content=content_placeholder,
                        active=False,
                        visibility=_binary_visibility,
                        physical_data=physical_bytes,
                        logical_content=None if _agentic_mode else content_placeholder,
                        commit_message=f"Created by tool '{tool_name}'"
                    )
                self._affected_artefacts_this_turn.append(art)
                # NOTE: commit() is deferred to the end of _sync_tool_artifacts
                # via `_deferred_commit` — each commit is a DB transaction plus
                # a disk-twin reconciliation pass. Firing one per detected file
                # on a build tool that emits 500 files was ~500x the necessary
                # IO. A single batched commit at the end of the diff pass keeps
                # the store consistent with a fraction of the latency.
                _needs_commit = True

                # Defer the artifact-card anchor: see _pending_artifact_card_tags.
                _tag = (
                    f'<artefact_image id="{file_name}::0" />'
                    if atype == ArtefactType.IMAGE
                    else f'<lollms_artifact id="{file_name}" type="{atype}" version="{art.get("version", 1)}" />'
                )
                self._pending_artifact_card_tags.append(_tag)
                _coalesced_commit()
                continue

            existing_art = self.artefacts.get(file_name)
            if existing_art:
                art = self.artefacts.update(
                    title=file_name,
                    new_content=file_info["content"],
                    new_type=atype,
                    active=True,
                    visibility=ArtefactVisibility.FULL,
                    commit_message=f"Restored by tool '{tool_name}'"
                )
            else:
                art = self.artefacts.add(
                    title=file_name,
                    artefact_type=atype,
                    content=file_info["content"],
                    active=True,
                    visibility=ArtefactVisibility.FULL,
                    commit_message=f"Created by tool '{tool_name}'"
                )

            # Defer the artifact-card anchor: see _pending_artifact_card_tags.
            _tag = (
                f'<artefact_image id="{file_name}::0" />'
                if atype == ArtefactType.IMAGE
                else f'<lollms_artifact id="{file_name}" type="{atype}" version="{art.get("version", 1)}" />'
            )
            self._pending_artifact_card_tags.append(_tag)
            _coalesced_commit()

        # Detect MODIFIED files
        common_files = set(files_after.keys()) & set(files_before.keys())
        for rel_path in common_files:
            before_info = files_before[rel_path]
            after_info = files_after[rel_path]
            rel_str = str(rel_path).replace("\\", "/")
            file_name = rel_str
            file_ext = rel_path.suffix.lower()
            file_path = after_info["path"]

            mtime_changed = before_info["mtime"] != after_info["mtime"]
            content_changed = before_info.get("hash") != after_info.get("hash")

            img_b64 = None
            img_mtypes = None

            if mtime_changed or content_changed:
                # Data files are as-is FILE artefacts (no dedicated DATA type).
                atype = ArtefactType.DOCUMENT
                if file_ext in (".py", ".js", ".ts", ".html", ".css", ".sql", ".cir", ".net", ".op"):
                    atype = ArtefactType.CODE
                elif file_ext in (".csv", ".tsv", ".db", ".sqlite", ".sqlite3", ".sqlconn",
                                  ".xlsx", ".xls", ".parquet", ".ttl", ".rdf"):
                    atype = ArtefactType.FILE
                elif file_ext in (".md", ".txt", ".log", ".out", ".trace", ".asc", ".raw", ".json",
                                  ".yaml", ".yml", ".xml", ".pdf", ".docx", ".pptx", ".odt"):
                    atype = ArtefactType.DOCUMENT
                elif file_ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp"):
                    atype = ArtefactType.IMAGE

                rich_doc_bytes = None
                rich_doc_content = None
                if file_ext in (".docx", ".pptx", ".odt"):
                    rich_doc_content = self._extract_rich_document_content(file_path, file_ext, tool_name, file_path.stat().st_size)
                    try:
                        rich_doc_bytes = file_path.read_bytes()
                    except Exception as read_err:
                        ASCIIColors.warning(f"[ChatMixin] Failed to read physical bytes for '{file_name}': {read_err}")

                should_read_content = True
                content_placeholder = None
                physical_bytes = rich_doc_bytes

                if rich_doc_content is not None:
                    should_read_content = False
                    content_placeholder = rich_doc_content
                elif file_ext in _EXPLICIT_BINARY_EXTS:
                    should_read_content = False
                    content_placeholder = (
                        f"### Data File Modified: `{file_name}`\n\n"
                        f"This file was modified by the tool `{tool_name}`.\n"
                        f"- **Type**: {file_ext.upper()} (Binary/Structured Data)\n"
                        f"- **Size**: {file_path.stat().st_size:,} bytes\n"
                        f"- **Location**: `./{file_name}`\n\n"
                        f"> **Action**: You can download this file from the Workspace Artifacts panel or reference it in SQL/Python tools."
                    )
                    try:
                        physical_bytes = file_path.read_bytes()
                    except Exception as read_err:
                        ASCIIColors.warning(f"[ChatMixin] Failed to read physical bytes for '{file_name}': {read_err}")
                else:
                    try:
                        with open(file_path, 'rb') as f:
                            chunk = f.read(1024)
                            if b'\x00' in chunk:
                                should_read_content = False
                                content_placeholder = (
                                    f"### Binary File Modified: `{file_name}`\n\n"
                                    f"This file was modified by the tool `{tool_name}`.\n"
                                    f"- **Type**: {file_ext.upper()} (Unknown Binary)\n"
                                    f"- **Size**: {file_path.stat().st_size:,} bytes\n"
                                    f"- **Location**: `./{file_name}`\n\n"
                                    f"> **Action**: Download from Workspace Artifacts panel."
                                )
                                try:
                                    physical_bytes = file_path.read_bytes()
                                except Exception as read_err:
                                    ASCIIColors.warning(f"[ChatMixin] Failed to read physical bytes for '{file_name}': {read_err}")
                            else:
                                forced_content = file_path.read_text(encoding='utf-8', errors='ignore')
                                after_info["content"] = forced_content
                                should_read_content = True
                    except Exception as e:
                        should_read_content = False
                        content_placeholder = f"### File Error: `{file_name}`\n\nFailed to read or inspect file: {e}"

                if not should_read_content and content_placeholder:
                    if atype == ArtefactType.IMAGE:
                        try:
                            raw_img = file_path.read_bytes()
                            img_b64 = base64.b64encode(raw_img).decode('utf-8')
                            img_mtypes = [f"image/{file_ext[1:]}"]
                        except Exception as ex:
                            trace_exception(ex)
                    elif file_ext in _ML_WEIGHT_EXTS:
                        # Model weight blobs are as-is FILE artefacts.
                        atype = ArtefactType.FILE

                    # Tool-generated images default to SINGLE_ROUND: the LLM sees
                    # the pixels on the next round, then the payload is freed.
                    _img_visibility = (
                        ArtefactVisibility.SINGLE_ROUND
                        if atype == ArtefactType.IMAGE
                        else ArtefactVisibility.TREE_UNLOCKABLE
                    )
                    existing_art = self.artefacts.get(file_name)
                    _is_image_art = (atype == ArtefactType.IMAGE)
                    if existing_art:
                        art = self.artefacts.update(
                            title=file_name,
                            new_content=content_placeholder,
                            new_type=atype,
                            new_images=img_b64,
                            new_image_media_types=img_mtypes,
                            active=_is_image_art,
                            visibility=_img_visibility,
                            bump_version=True,
                            physical_data=physical_bytes,
                            commit_message=f"Updated binary file reference by tool '{tool_name}'"
                        )
                    else:
                        art = self.artefacts.add(
                            title=file_name,
                            artefact_type=atype,
                            content=content_placeholder,
                            images=img_b64,
                            image_media_types=img_mtypes,
                            active=_is_image_art,
                            visibility=_img_visibility,
                            physical_data=physical_bytes,
                            commit_message=f"Created by tool '{tool_name}'"
                        )

                    if _is_image_art:
                        try:
                            raw_img = file_path.read_bytes()
                            img_b64 = base64.b64encode(raw_img).decode('utf-8')
                            self.artefacts.update(
                                title=file_name,
                                new_images=[img_b64],
                                new_image_media_types=[f"image/{file_ext[1:]}"],
                                bump_version=True
                            )
                            self._affected_artefacts_this_turn.append(self.artefacts.get(file_name))
                        except Exception as ex:
                            trace_exception(ex)

                    # Defer the artifact-card anchor: see _pending_artifact_card_tags.
                    _tag = (
                        f'<artefact_image id="{file_name}::0" />'
                        if atype == ArtefactType.IMAGE
                        else f'<lollms_artifact id="{file_name}" type="{atype}" version="{art.get("version", 1)}" />'
                    )
                    self._pending_artifact_card_tags.append(_tag)
                    _coalesced_commit()
                    continue

                file_size_kb = file_path.stat().st_size / 1024
                is_large_file = file_size_kb > 100

                existing_art = self.artefacts.get(file_name)
                if existing_art:
                    art = self.artefacts.update(
                        title=file_name,
                        new_content=after_info["content"],
                        new_type=atype,
                        active=not is_large_file,
                        visibility=ArtefactVisibility.FULL if not is_large_file else ArtefactVisibility.TREE_UNLOCKABLE,
                        commit_message=f"Modified by tool '{tool_name}'"
                    )
                else:
                    art = self.artefacts.add(
                        title=file_name,
                        artefact_type=atype,
                        content=after_info["content"],
                        active=not is_large_file,
                        visibility=ArtefactVisibility.FULL if not is_large_file else ArtefactVisibility.TREE_UNLOCKABLE,
                        commit_message=f"Created by tool '{tool_name}'"
                    )

                # Defer the artifact-card anchor: see _pending_artifact_card_tags.
                _tag = (
                    f'<artefact_image id="{file_name}::0" />'
                    if atype == ArtefactType.IMAGE
                    else f'<lollms_artifact id="{file_name}" type="{atype}" version="{art.get("version", 1)}" />'
                )
                self._pending_artifact_card_tags.append(_tag)
                _coalesced_commit()

        # Flush any deferred batched commit accumulated during this diff pass.
        _flush_batch_commit()

    def _flush_pending_artifact_card_tags(self, ai_msg) -> None:
        """Emits buffered artifact-card rendering anchors onto the assistant
        message AFTER the surrounding `<processing>` block has closed.

        `_sync_tool_artifacts` detects files created/modified by a tool and
        needs the client to render an artifact card, but it runs WHILE the
        tool-execution `<processing>` block is still open in `ai_msg.content`.
        Appending the `<lollms_artifact .../>` anchor there (the historical
        behaviour) embedded it inside the processing block, so clients
        rendered it as if it were a tool call — the reported bug.

        This flush is called from `chat()` immediately AFTER the tool's
        `<processing>` close tag is written, so the anchors land OUTSIDE any
        processing block and render as proper artifact cards at the message
        tail. Anchors already present in `ai_msg.content` are skipped, making
        the flush idempotent and safe to call on every tool round.
        """
        pending = getattr(self, "_pending_artifact_card_tags", None)
        if not pending or ai_msg is None:
            return
        content = ai_msg.content or ""
        for tag in pending:
            if tag and tag not in content:
                content += f"\n\n{tag}\n"
        ai_msg.content = content
        # Clear the buffer: each anchor is emitted exactly once.
        self._pending_artifact_card_tags = []

    def _extract_rich_document_content(
        self,
        file_path,
        file_ext: str,
        tool_name: str,
        file_size: int,
    ) -> str:
        """
        Builds the logical twin for OOXML rich documents generated by tools.

        DOCX/PPTX/ODT are ZIP containers, so the generic null-byte binary sniffer
        misclassifies them and would overwrite the logical content with a metadata
        card. This helper extracts real text instead, falling back to an
        information card only when extraction is impossible.
        """
        header = (
            f"### Rich Document: `{file_path.name}`\n\n"
            f"- **Type**: {file_ext.upper()} (Extracted Document Text)\n"
            f"- **Size**: {file_size:,} bytes\n"
            f"- **Location**: `./{file_path.name}`\n\n"
        )
        try:
            if file_ext == ".docx":
                from lollms_client.lollms_artefact.file_import import _extract_docx_text
                extracted = _extract_docx_text(file_path).strip()
            elif file_ext == ".pptx":
                from lollms_client.lollms_artefact.file_import import _extract_pptx_text
                extracted = _extract_pptx_text(file_path).strip()
            else:
                extracted = ""

            if not extracted:
                return (
                    header
                    + f"No extractable text found. The physical file `./{file_path.name}` "
                    f"is preserved on disk and can be inspected with the document tools."
                )

            return header + "#### Extracted Content:\n\n" + extracted
        except Exception as extract_err:
            ASCIIColors.warning(
                f"[ChatMixin] Rich document extraction failed for '{file_path.name}': {extract_err}"
            )
            return (
                header
                + f"Text extraction failed ({extract_err}). The physical file "
                f"`./{file_path.name}` is preserved on disk and can be inspected "
                f"with the document tools."
            )

    def wipe_all_memories(self) -> bool:
        """
        Permanently deletes all episodic and associative memories from the database.
        This includes working, deep, and archived memory tiers.
        """
        if not hasattr(self, 'memory_manager') or not self.memory_manager:
            ASCIIColors.warning("[ChatMixin] No memory manager attached. Cannot wipe memories.")
            return False

        try:
            db_path = self.memory_manager.db_path.replace("sqlite:///", "")
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            existing_tables = {row[0] for row in cursor.fetchall()}

            if "memories" in existing_tables:
                cursor.execute("DELETE FROM memories")
            if "memory_embeddings" in existing_tables:
                cursor.execute("DELETE FROM memory_embeddings")
            if "memory_decay_history" in existing_tables:
                cursor.execute("DELETE FROM memory_decay_history")

            conn.commit()
            conn.close()

            ASCIIColors.success("[ChatMixin] ✅ All memories wiped successfully.")
            return True
        except Exception as e:
            trace_exception(e)
            ASCIIColors.error(f"[ChatMixin] Failed to wipe memories: {e}")
            return False

    def _resolve_mixed_tools_list(self, tools: List[Any], personality=None) -> Dict[str, Dict[str, Any]]:
        """
        Resolves a mixed tools list containing any combination of:
          - Python file paths (str ending in .py that exists on disk)
          - Structured tool definitions (dict with 'name' key)
          - Classic tool names (str matching a registered LCP tool)

        Returns a dict of tool_name -> tool_spec for all resolvable entries.
        """
        resolved: Dict[str, Dict[str, Any]] = {}
        lcp_binding = getattr(self.lollmsClient, "tools", None)
        # ── PER-DISCUSSION AUTO-BINDING CACHE ──
        # The on-demand LCPBinding bootstrap below is expensive (directory walk,
        # module import, description.yaml parse). Persisting it on the client is
        # best-effort (the client may expose ``tools`` as a Mock, or a future
        # code path may replace it). Cache it on the discussion instance so
        # subsequent turns resolve the SAME instance without a rebuild.
        if lcp_binding is None:
            cached_auto = getattr(self, "_auto_lcp_binding", None)
            if cached_auto is not None and hasattr(cached_auto, "mount_tool_library"):
                lcp_binding = cached_auto
        if lcp_binding is None and personality is not None:
            from lollms_client.lollms_chat_core import _is_tool_binding
            if _is_tool_binding(getattr(personality, "tools", None)):
                lcp_binding = personality.tools

        lcp_tools_cache: Optional[Dict[str, Dict[str, Any]]] = None

        for entry in tools:
            # Normalize Path or other objects to string
            if not isinstance(entry, str) and not isinstance(entry, dict):
                try:
                    entry = str(entry)
                except Exception:
                    continue
            
            # ── Case 1: Structured tool definition (dict with 'name') ──
            if isinstance(entry, dict):
                tool_name = entry.get("name")
                if not tool_name:
                    ASCIIColors.warning("[ChatMixin] Structured tool definition missing 'name' key, skipping.")
                    continue

                spec = {
                    "name": tool_name,
                    "description": entry.get("description", ""),
                    "parameters": entry.get("parameters", []),
                }

                if "callable" in entry:
                    spec["callable"] = entry["callable"]

                resolved[tool_name] = spec
                continue

            # ── Case 2: Non-string entry — skip ──
            if not isinstance(entry, str):
                continue

            # ── Case 3: Python file path ──
            if entry.endswith(".py"):
                py_path = Path(entry).resolve()
                # ── FLAG EXTRACTION (PRE-AUTHORIZATION INPUT) ──
                # Passing a tool file by explicit path is an opt-in action, so the
                # file's TOOL_LIBRARY_LOAD_FLAG must be pre-authorized in the
                # containers the mount gate actually reads:
                # tools_binding_config[flag] and host_tool_configs[stem][flag].
                _lib_stem = py_path.stem
                _flag_value = None
                if py_path.exists() and py_path.is_file():
                    try:
                        _flag_match = re.search(
                            r'^TOOL_LIBRARY_LOAD_FLAG\s*=\s*["\'](.+?)["\']',
                            py_path.read_text(encoding="utf-8", errors="ignore"),
                            re.MULTILINE,
                        )
                        _flag_value = _flag_match.group(1) if _flag_match else None
                    except Exception:
                        _flag_value = None
                if py_path.exists() and py_path.is_file() and (
                    lcp_binding is None or not hasattr(lcp_binding, "_load_tool_file")
                ):
                    # User directive: native LCP tool files (websearch, office, etc.)
                    # MUST be loadable even when no tools binding is configured —
                    # bootstrap a default in-process LCPBinding on demand.
                    try:
                        from lollms_client.tools_bindings.lcp import LCPBinding
                        _default_tools_dir = (
                            Path(__file__).resolve().parent.parent
                            / "tools_bindings" / "lcp" / "default_tools"
                        )
                        _boot_binding = LCPBinding(
                            tools_folders=[_default_tools_dir] if _default_tools_dir.exists() else [],
                            host_tool_configs={_lib_stem: {_flag_value: True}} if _flag_value else None,
                        )
                        # NOTE: do NOT call the module-level `_is_tool_binding` here —
                        # this method defines a local variable of the same name further
                        # down, which would shadow it and raise UnboundLocalError.
                        # Duck-typing on `mount_tool_library` is the required contract.
                        if hasattr(_boot_binding, "mount_tool_library"):
                            lcp_binding = _boot_binding
                            # Persist on the discussion instance: this is the
                            # authoritative cache that survives turns even when
                            # the client-attribute write below is a no-op.
                            object.__setattr__(self, "_auto_lcp_binding", _boot_binding)
                            try:
                                if (
                                    hasattr(self.lollmsClient, "tools")
                                    and not hasattr(self.lollmsClient.tools, "_mock_return_value")
                                ):
                                    self.lollmsClient.tools = lcp_binding
                            except Exception:
                                pass  # persisting on the client is best-effort only
                            ASCIIColors.info(
                                "[ChatMixin] Bootstrapped default LCPBinding on demand to load "
                                "native LCP tool file (no tools binding configured)."
                            )
                    except Exception as _boot_ex:
                        ASCIIColors.warning(
                            f"[ChatMixin] On-demand LCPBinding bootstrap failed: {_boot_ex} — "
                            "requested native LCP toolsets will not be mounted."
                        )
                if py_path.exists() and py_path.is_file() and lcp_binding:
                    # ── PRE-AUTHORIZATION (GATE-CONTAINER WRITES) ──
                    # The TOOL_LIBRARY_LOAD_FLAG gate reads tools_binding_config[flag]
                    # and host_tool_configs[stem][flag] — NOT session flags. Enable
                    # the flag in BOTH containers before the mount; also keep the
                    # session-flag write for office-family gates. All writes are
                    # idempotent dict assignments.
                    #
                    # Skip entirely when the library is already live: the flag was
                    # delivered at mount time and these containers do not need to
                    # be rewritten on every prompt.
                    _gate_stems = getattr(self, "_explicit_mounted_library_stems", set())
                    if _flag_value and py_path.parent.name not in _gate_stems:
                        # Skipped entirely when the library was already mounted in this
                        # conversation: the flag was delivered at mount time and the
                        # pre-authorization containers do not need rewriting.
                        _stems_for_gate = getattr(self, "_explicit_mounted_library_stems", set())
                        _library_already_live = py_path.parent.name in _stems_for_gate
                        if _flag_value and not _library_already_live:
                            try:
                                _cfg = getattr(lcp_binding, "tools_binding_config", None)
                                if isinstance(_cfg, dict):
                                    _cfg[_flag_value] = True
                                _htc = getattr(lcp_binding, "host_tool_configs", None)
                                if isinstance(_htc, dict):
                                    _htc.setdefault(py_path.parent.name, {})[_flag_value] = True
                            except Exception:
                                pass  # Best-effort; the load will warn if the gate blocks
                            if hasattr(lcp_binding, "set_session_flags"):
                                lcp_binding.set_session_flags({_flag_value: True})

                    def _specs_from_this_file() -> Dict[str, Dict[str, Any]]:
                        lcp_specs = lcp_binding.to_chat_tool_specs(
                            discussion_instance=self,
                            lollms_client_instance=self.lollmsClient,
                        )
                        # ── RESILIENT OWNERSHIP MATCH ──
                        # The spec must be attributed back to the explicit tool path
                        # the caller passed, even after LCP's discovery cache is
                        # rebuilt between turns (which can change or drop the
                        # `_python_file_path` / `library` metadata fields). We
                        # therefore accept three independent ownership signals:
                        #   1. Exact source-file match (strongest — the tool was
                        #      loaded from THIS .py path).
                        #   2. Library-stem match on the `library` metadata field.
                        #   3. Tool NAME prefixed by the library stem (e.g.
                        #      `tool_websearch_*` for the `websearch` library).
                        # A false positive here is impossible in practice: a tool
                        # from a DIFFERENT library cannot carry this file's path
                        # nor a name derived from this library's stem without
                        # having been explicitly re-homed.
                        _lib_stem_l = py_path.parent.name.lower()
                        _py_path_str = str(py_path)
                        matched: Dict[str, Dict[str, Any]] = {}
                        for t_name, t_spec in lcp_specs.items():
                            tool_def = next(
                                (t for t in lcp_binding.discovered_tools if t.get("name") == t_name),
                                None,
                            )
                            if not tool_def:
                                continue
                            _src = tool_def.get("_python_file_path") or tool_def.get("_source_file") or ""
                            _lib = str(tool_def.get("library") or "")
                            if (
                                _src == _py_path_str
                                or _lib == py_path.parent.name
                                or _lib.lower() == _lib_stem_l
                                or t_name.lower().startswith(f"tool_{_lib_stem_l}_")
                                or t_name.lower().startswith(f"{_lib_stem_l}_")
                            ):
                                matched[t_name] = t_spec
                        return matched

                    _mount_outcome: Optional[Dict[str, Dict[str, Any]]] = None
                    _mount_fail_reason = ""
                    # ── IDEMPOTENT MOUNT GUARD (PER-DISCUSSION) ──
                    # Callers legitimately re-pass tools=[<path>] every turn.
                    # After the first successful mount, re-mounting imports the
                    # module and rebuilds the discovery/spec caches again — the
                    # dominant pre-prompt cost. Track the unique library stems
                    # already live in this discussion and short-circuit to a
                    # spec refresh on subsequent turns.
                    _mounted_stems = getattr(self, "_explicit_mounted_library_stems", None)
                    if _mounted_stems is None:
                        _mounted_stems = set()
                        object.__setattr__(self, "_explicit_mounted_library_stems", _mounted_stems)
                    _lib_name = py_path.parent.name
                    _already_mounted = _lib_name in _mounted_stems
                    try:
                        if hasattr(lcp_binding, "mount_tool_library"):
                            # ── SELF-HEALING "ALREADY MOUNTED" PATH ──
                            # Membership in `_mounted_stems` is a hint, not a
                            # guarantee: the LCP binding may have been rebuilt,
                            # its discovery cache invalidated, or the previous
                            # mount may have failed AFTER the stem was recorded
                            # by an older code path. If the spec refresh comes
                            # back empty, we MUST NOT trust the set — clear the
                            # stem and perform a real mount now. Trusting the
                            # set blindly is exactly the "0 tools visible"
                            # failure mode.
                            if _already_mounted:
                                _mount_outcome = _specs_from_this_file()
                                if not _mount_outcome:
                                    _mounted_stems.discard(_lib_name)
                                    _already_mounted = False
                                    ASCIIColors.warning(
                                        f"[ChatMixin] '{_lib_name}' was recorded as mounted but the "
                                        f"binding has no live specs for it — clearing the marker and "
                                        f"mounting it for real."
                                    )
                            if not _already_mounted:
                                lcp_binding.mount_tool_library(_lib_name)
                                _mount_outcome = _specs_from_this_file()
                                if _mount_outcome:
                                    # Only mark as mounted once we have PROOF the
                                    # binding produced specs for this library.
                                    # Recording the stem on a 0-spec mount would
                                    # permanently short-circuit every later turn
                                    # to the empty "refresh" path.
                                    _mounted_stems.add(_lib_name)
                                    ASCIIColors.success(
                                        f"[ChatMixin] Mounted library '{_lib_name}' from explicit tool path "
                                        f"({len(_mount_outcome)} tool(s))."
                                    )
                                else:
                                    _mount_fail_reason = (
                                        f"mount_tool_library('{_lib_name}') produced 0 matching tool specs"
                                    )
                        else:
                            _mount_fail_reason = "binding lacks mount_tool_library()"
                    except Exception as mount_ex:
                        _mount_fail_reason = f"mount_tool_library failed: {mount_ex}"

                    if not _mount_outcome and hasattr(lcp_binding, "_load_tool_file"):
                        try:
                            loaded_count = lcp_binding._load_tool_file(py_path)
                            if loaded_count > 0:
                                ASCIIColors.success(f"[ChatMixin] Loaded {loaded_count} tool(s) from file: {py_path.name}")
                                _mount_outcome = _specs_from_this_file()
                            elif not _mount_fail_reason:
                                _mount_fail_reason = f"_load_tool_file found 0 tools in {py_path.name}"
                        except Exception as load_ex:
                            if not _mount_fail_reason:
                                _mount_fail_reason = f"_load_tool_file failed: {load_ex}"

                    if _mount_outcome:
                        resolved.update(_mount_outcome)
                    else:
                        ASCIIColors.warning(
                            f"[ChatMixin] Failed to load tools from '{entry}' "
                            f"(flag={_flag_value or '<none>'}): {_mount_fail_reason or 'unknown reason'}."
                        )
                else:
                    if not (py_path.exists() and py_path.is_file()):
                        ASCIIColors.warning(f"[ChatMixin] Tool file '{entry}' does not exist or is not a file.")
                    elif not lcp_binding:
                        ASCIIColors.warning(f"[ChatMixin] No LCP binding available to load tool file '{entry}'.")
                continue

            # ── Case 4: Classic tool name lookup ──
            if lcp_binding and hasattr(lcp_binding, "to_chat_tool_specs"):
                if lcp_tools_cache is None:
                    try:
                        lcp_tools_cache = lcp_binding.to_chat_tool_specs(
                            discussion_instance=self,
                            lollms_client_instance=self.lollmsClient,
                        )
                    except Exception as ex:
                        ASCIIColors.warning(f"[ChatMixin] Failed to fetch LCP tool specs: {ex}")
                        lcp_tools_cache = {}

                if lcp_tools_cache is not None and entry in lcp_tools_cache:
                    resolved[entry] = lcp_tools_cache[entry]
                else:
                    ASCIIColors.warning(f"[ChatMixin] Requested tool '{entry}' not found in LCP registry.")

        return resolved

    def list_builtin_tools(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Enumerates all built-in (LCP native) tools WITHOUT mutating the active
        binding state. Discovery-only: tools are NOT mounted or activated.

        Lazily instantiates a temporary LCPBinding on the packaged default_tools
        folder so callers can inventory native tools (document inspection, data
        query, workspace, shell, etc.) even when the client has no tools binding
        configured. Office families are included (session flags fully enabled on
        the throwaway binding) so the catalogue is complete.

        Args:
            category: Optional case-insensitive filter matched against each
                tool's library/module stem (e.g. "workspace", "inspect_text").

        Returns:
            List of dicts: {"name", "description", "schema", "parameters",
            "library", "requires_lcp" (always False), "callable"}.
            Empty list when the builtin registry cannot be initialized.
        """
        try:
            from lollms_client.tools_bindings.lcp import LCPBinding
        except Exception as ex:
            ASCIIColors.warning(f"[ChatMixin] list_builtin_tools: LCPBinding unavailable: {ex}")
            return []

        try:
            _probe = LCPBinding()
            if hasattr(_probe, "set_session_flags"):
                _probe.set_session_flags({
                    "enable_powerpoint": True,
                    "enable_word": True,
                    "enable_excel": True,
                    "enable_office_files": True,
                })
            discovered = _probe.discover_tools()
        except Exception as ex:
            ASCIIColors.warning(f"[ChatMixin] list_builtin_tools: discovery failed: {ex}")
            return []

        cat_filter = (category or "").strip().lower()
        inventory: List[Dict[str, Any]] = []
        for entry in discovered or []:
            t_name = entry.get("name")
            if not t_name:
                continue
            library = entry.get("library") or getattr(entry.get("call"), "__module__", "") or ""
            if cat_filter and cat_filter not in str(library).lower() and cat_filter not in t_name.lower():
                continue
            input_schema = entry.get("input_schema") or {}
            params_list = []
            for prop_name, prop_info in (input_schema.get("properties") or {}).items():
                params_list.append({
                    "name": prop_name,
                    "type": prop_info.get("type", "string"),
                    "description": prop_info.get("description", ""),
                })
            inventory.append({
                "name": t_name,
                "description": entry.get("description", ""),
                "schema": input_schema,
                "parameters": params_list,
                "library": library,
                "requires_lcp": False,
                "callable": entry.get("call") or entry.get("callable"),
            })
        return inventory

    def _resolve_rag_binding_for_tools(self, datastore: Optional[str] = None):
        """
        Resolves a live LollmsRAGBinding for RAG document tools.

        Resolution order (best-effort, never raises):
          1. An explicit datastore name matched against the personality's
             registered data sources (self.data_sources / _data_sources).
          2. The personality's single primary data source (if exactly one).
          3. The active client's RAG binding (client.rag), when present.

        Returns the binding instance, or None when no RAG store is reachable.
        """
        # ── Collect candidate data sources from the personality / self ──
        candidates: List[Any] = []
        personality = getattr(self, "_active_personality", None)

        for holder in (personality, self):
            if holder is None:
                continue
            for attr_name in ("data_sources", "_data_sources"):
                src_map = getattr(holder, attr_name, None)
                if isinstance(src_map, dict) and src_map:
                    candidates.extend(src_map.values())
                elif isinstance(src_map, (list, tuple)) and src_map:
                    candidates.extend(src_map)
            # A single-resource attribute (RAGDataSource / binding) may exist too.
            single = getattr(holder, "data_source", None)
            if single is not None:
                candidates.append(single)

        def _unwrap(entry: Any) -> Any:
            """Extracts the binding instance from a data-source entry."""
            if entry is None:
                return None
            # RAGDataSource exposes .binding or .store or .rag_binding
            for attr in ("binding", "store", "rag_binding", "rag", "instance"):
                inner = getattr(entry, attr, None)
                if inner is not None and hasattr(inner, "list_documents"):
                    return inner
            # Direct binding passed through
            if hasattr(entry, "list_documents"):
                return entry
            return None

        normalized = [b for b in (_unwrap(c) for c in candidates) if b is not None]

        # ── 1. Match explicit datastore name ──
        if datastore:
            store_key = str(datastore).strip().lower()
            for binding in normalized:
                names = {
                    str(getattr(binding, "binding_name", "") or "").lower(),
                    str(getattr(binding, "store_name", "") or "").lower(),
                }
                for holder in (personality, self):
                    src_map = getattr(holder, "_data_sources", None)
                    if isinstance(src_map, dict) and src_map.get(datastore) is not None:
                        if _unwrap(src_map[datastore]) is binding:
                            return binding
                    src_map2 = getattr(holder, "data_sources", None)
                    if isinstance(src_map2, dict) and src_map2.get(datastore) is not None:
                        if _unwrap(src_map2[datastore]) is binding:
                            return binding
                if store_key in names or any(store_key in n for n in names if n):
                    return binding

        # ── 2. Single primary data source ──
        if len(normalized) == 1:
            return normalized[0]
        if normalized:
            # Multiple stores but no datastore argument: prefer one that
            # exposes list_documents (safe_store) — deterministic first match.
            for binding in normalized:
                if hasattr(binding, "list_documents"):
                    return binding

        # ── 3. Active client RAG binding fallback ──
        client = getattr(self, "lollmsClient", None)
        if client is not None:
            client_rag = getattr(client, "rag", None)
            if client_rag is not None and hasattr(client_rag, "list_documents"):
                return client_rag
        return None

    def _build_rag_document_tools(self) -> Dict[str, Dict[str, Any]]:
        """
        Builds the RAG document-introspection tool family:
          • tool_list_rag_documents        – enumerate indexed documents
          • tool_read_rag_document         – fetch a document's full text
          • tool_recover_rag_document      – dump a document to a workspace .md

        Tools are CLOSURES over `self`, so a single registration point covers
        every turn. Each tool resolves the target store at call time via
        `_resolve_rag_binding_for_tools`, honouring an optional `datastore`
        parameter the LLM can pass to disambiguate multiple stores.
        """
        from lollms_client.lollms_rag_binding import LollmsRAGBinding  # noqa: F401 — type reference

        def _norm_path(text: str) -> str:
            return (text or "").replace("\\", "/").strip()

        def tool_list_rag_documents(datastore: str = "") -> Dict[str, Any]:
            """Lists every document indexed in a RAG data store.

            Parameters
            ----------
            datastore : str
                Optional name of the data source to query. Leave empty when
                only one store is configured.
            """
            binding = self._resolve_rag_binding_for_tools(datastore or None)
            if binding is None:
                return {
                    "success": False,
                    "error": "No RAG data store is available in this session.",
                    "documents": [],
                }
            try:
                docs = binding.list_documents()
            except Exception as ex:
                trace_exception(ex)
                return {
                    "success": False,
                    "error": _sanitize_host_paths(f"list_documents() failed: {ex}"),
                    "documents": [],
                }
            if not isinstance(docs, list):
                docs = []
            # Trim heavy metadata fields for the LLM while preserving essentials.
            compact = []
            for d in docs:
                if not isinstance(d, dict):
                    continue
                compact.append({
                    "doc_id": d.get("doc_id"),
                    "document_title": d.get("document_title", "Untitled"),
                    "file_path": d.get("file_path"),
                    "chunk_count": d.get("chunk_count"),
                })
            return {
                "success": True,
                "datastore": getattr(binding, "store_name", datastore or ""),
                "count": len(compact),
                "documents": compact,
            }

        def _resolve_document_entry(binding, doc_ref: str) -> Optional[Dict[str, Any]]:
            """Finds a document entry by doc_id, title or filename substring."""
            try:
                docs = binding.list_documents()
            except Exception:
                docs = []
            ref = _norm_path(str(doc_ref)).strip()
            if not ref:
                return None
            ref_lower = ref.lower()
            # 1. Exact doc_id
            for d in docs:
                if not isinstance(d, dict):
                    continue
                if str(d.get("doc_id")) == ref:
                    return d
            # 2. Exact title / filename
            for d in docs:
                title = _norm_path(str(d.get("document_title", ""))).lower()
                fpath = _norm_path(str(d.get("file_path", ""))).lower()
                base = Path(fpath).name.lower() if fpath else ""
                if ref_lower in (title, base):
                    return d
            # 3. Substring match on title or file_path
            for d in docs:
                title = _norm_path(str(d.get("document_title", ""))).lower()
                fpath = _norm_path(str(d.get("file_path", ""))).lower()
                if ref_lower in title or ref_lower in fpath:
                    return d
            return None

        def _extract_full_document_text(binding, doc_entry: Dict[str, Any]) -> str:
            """
            Best-effort full-text extraction for one document.

            Primary path: `query_full_documents` (safe_store returns the
            aggregated full_text). Fallback: `query` with the document title
            as the query and reconstruct_overlapping_chunks enabled.
            """
            doc_title = doc_entry.get("document_title") or _norm_path(
                str(doc_entry.get("file_path", ""))
            )
            # Primary: query_full_documents
            full_docs_fn = getattr(binding, "query_full_documents", None)
            if callable(full_docs_fn):
                try:
                    full_docs = full_docs_fn(
                        query_text=str(doc_title),
                        top_k_docs=5,
                        search_mode="hybrid",
                        min_relevance_percent=0.0,
                    )
                    if isinstance(full_docs, list) and full_docs:
                        target_id = doc_entry.get("doc_id")
                        target_title = str(doc_title).lower()
                        for fd in full_docs:
                            if not isinstance(fd, dict):
                                continue
                            if target_id is not None and fd.get("doc_id") == target_id:
                                text = fd.get("full_text") or fd.get("chunk_text")
                                if text:
                                    return text
                        # Match by title
                        for fd in full_docs:
                            if str(fd.get("document_title", "")).lower() == target_title:
                                text = fd.get("full_text") or fd.get("chunk_text")
                                if text:
                                    return text
                except Exception as ex:
                    trace_exception(ex)

            # Fallback: windowed query on the doc title
            q_fn = getattr(binding, "query", None)
            if callable(q_fn):
                try:
                    hits = q_fn(
                        query_text=str(doc_title),
                        top_k=20,
                        reconstruct_overlapping_chunks=True,
                    )
                    if isinstance(hits, list):
                        target_id = doc_entry.get("doc_id")
                        for h in hits:
                            if not isinstance(h, dict):
                                continue
                            if target_id is not None and h.get("doc_id") not in (None, target_id):
                                continue
                            text = h.get("chunk_text") or h.get("combined_text")
                            if text:
                                return text
                except Exception as ex:
                    trace_exception(ex)
            return ""

        def tool_read_rag_document(document: str, datastore: str = "") -> Dict[str, Any]:
            """Returns the full text of one indexed RAG document.

            Parameters
            ----------
            document : str
                Document id, title, or filename substring.
            datastore : str
                Optional data source name.
            """
            if not document or not str(document).strip():
                return {"success": False, "error": "`document` is required (id, title or filename)."}
            binding = self._resolve_rag_binding_for_tools(datastore or None)
            if binding is None:
                return {"success": False, "error": "No RAG data store is available in this session."}
            entry = _resolve_document_entry(binding, document)
            if entry is None:
                return {
                    "success": False,
                    "error": f"Document '{document}' not found in the data store.",
                }
            text = _extract_full_document_text(binding, entry)
            if not text:
                return {
                    "success": False,
                    "error": (
                        f"Could not retrieve the full text of '{entry.get('document_title')}'. "
                        "The store may not expose full-document text for this entry."
                    ),
                    "document": entry,
                }
            return {
                "success": True,
                "document": {
                    "doc_id": entry.get("doc_id"),
                    "document_title": entry.get("document_title"),
                    "file_path": entry.get("file_path"),
                    "chunk_count": entry.get("chunk_count"),
                },
                "full_text": text,
                "length": len(text),
            }

        def tool_recover_rag_document(
            document: str,
            output_name: str = "",
            datastore: str = "",
        ) -> Dict[str, Any]:
            """Writes a RAG document's full text to a Markdown file in the workspace.

            The saved .md becomes an artifact and can then be processed by
            markdown/document tools. Returns the workspace-relative path.

            Parameters
            ----------
            document : str
                Document id, title, or filename substring.
            output_name : str
                Optional output filename (defaults to <title>.md).
            datastore : str
                Optional data source name.
            """
            read_res = tool_read_rag_document(document, datastore=datastore)
            if not read_res.get("success"):
                return read_res

            entry = read_res["document"]
            full_text = read_res["full_text"]
            title = entry.get("document_title") or f"rag_doc_{entry.get('doc_id', 'x')}"
            stem = Path(_norm_path(str(title))).stem or f"rag_doc_{entry.get('doc_id', 'x')}"
            if output_name and str(output_name).strip():
                md_name = _norm_path(str(output_name)).strip()
                if not md_name.lower().endswith(".md"):
                    md_name += ".md"
            else:
                md_name = f"{stem}.md"

            # Workspace resolution (mirror the tool-execution CWD contract).
            if getattr(self, "workspace_data_path", None):
                ws_dir = Path(self.workspace_data_path)
            else:
                base_ws = Path(self.workspace_path) if getattr(self, "workspace_path", None) else Path("./data_workspace")
                ws_dir = base_ws / self.id / "workspace_data"
            ws_dir.mkdir(parents=True, exist_ok=True)

            # Normalize: no traversal, no leading slashes.
            safe_parts = [p for p in md_name.split("/") if p and p not in (".", "..")]
            if not safe_parts:
                safe_parts = [f"{stem}.md"]
            rel_path = "/".join(safe_parts)
            target = ws_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)

            _store_label = datastore or ""
            try:
                _binding_for_label = self._resolve_rag_binding_for_tools(datastore or None)
                if _binding_for_label is not None:
                    _store_label = getattr(_binding_for_label, "store_name", "") or _store_label
            except Exception:
                pass
            if not _store_label:
                _store_label = "rag"

            header = (
                f"# {title}\n\n"
                f"> Recovered from RAG data store `{_store_label}`\n"
                f"> Source: `{entry.get('file_path') or title}`\n"
                f"> Doc ID: {entry.get('doc_id')} · Chunks: {entry.get('chunk_count')}\n\n"
                "---\n\n"
            )
            try:
                target.write_text(header + full_text, encoding="utf-8", errors="ignore")
            except Exception as ex:
                trace_exception(ex)
                return {
                    "success": False,
                    "error": _sanitize_host_paths(f"Failed to write '{rel_path}': {ex}"),
                }

            # Register as a workspace artifact so md/document tools can read it.
            try:
                self.artefacts.add(
                    title=rel_path,
                    artefact_type=ArtefactType.DOCUMENT,
                    content=header + full_text,
                    active=True,
                    visibility=ArtefactVisibility.FULL,
                    commit_message=f"Recovered from RAG document '{title}'",
                )
                if hasattr(self, "commit"):
                    self.commit()
            except Exception as ex:
                ASCIIColors.warning(
                    f"[RAGTools] Could not register recovered document '{rel_path}' as an artifact: {ex}"
                )

            try:
                object.__setattr__(
                    self, "_workspace_write_revision",
                    int(getattr(self, "_workspace_write_revision", 0)) + 1,
                )
            except Exception:
                pass

            return {
                "success": True,
                "workspace_path": rel_path,
                "size_chars": len(header) + len(full_text),
                "document": entry,
                "note": (
                    f"Saved '{rel_path}' in the workspace. Use tool_read_file, "
                    f"tool_grep_file, or <unlock_file>{rel_path}</unlock_file> to "
                    f"read it in a structured way."
                ),
            }

        return {
            "tool_list_rag_documents": {
                "name": "tool_list_rag_documents",
                "description": (
                    "Lists every document indexed in a RAG data store (id, title, "
                    "file path, chunk count). Use this to discover what documents "
                    "the user can ask about before reading them."
                ),
                "parameters": [
                    {
                        "name": "datastore",
                        "type": "string",
                        "description": "Optional data source name (omit when only one store is configured).",
                        "optional": True,
                        "default": "",
                    },
                ],
                "callable": tool_list_rag_documents,
            },
            "tool_read_rag_document": {
                "name": "tool_read_rag_document",
                "description": (
                    "Returns the full text of a single indexed RAG document. Identify "
                    "the document by doc_id, title, or filename substring. Use after "
                    "tool_list_rag_documents to read a document the user referenced."
                ),
                "parameters": [
                    {
                        "name": "document",
                        "type": "string",
                        "description": "Document id, title, or filename substring.",
                    },
                    {
                        "name": "datastore",
                        "type": "string",
                        "description": "Optional data source name.",
                        "optional": True,
                        "default": "",
                    },
                ],
                "callable": tool_read_rag_document,
            },
            "tool_recover_rag_document": {
                "name": "tool_recover_rag_document",
                "description": (
                    "Recovers a RAG document's full text into a Markdown file in the "
                    "workspace, making it available to the markdown/document tool "
                    "family for structured reading (grep, read_lines, unlock)."
                ),
                "parameters": [
                    {
                        "name": "document",
                        "type": "string",
                        "description": "Document id, title, or filename substring.",
                    },
                    {
                        "name": "output_name",
                        "type": "string",
                        "description": "Optional output filename (defaults to <title>.md).",
                        "optional": True,
                        "default": "",
                    },
                    {
                        "name": "datastore",
                        "type": "string",
                        "description": "Optional data source name.",
                        "optional": True,
                        "default": "",
                    },
                ],
                "callable": tool_recover_rag_document,
            },
        }

    def _resolve_active_tools(
        self,
        personality,
        tools,
        enable_data_tools: bool,
        enable_code_execution: bool,
        debug: bool,
        user_message: str,
        suppress_images: bool,
        images: Optional[List[str]] = None,
        orchestrator_mode: bool = False,
        orchestrator_persona: bool = False,
        shell_autonomy_level: Optional[str] = "safe",
        python_autonomy_level: Optional[str] = "safe",
        python_family_permissions: Optional[Dict[str, bool]] = None,
        confirm_handler: Optional[Callable] = None,
        enable_computer_use: bool = False,
        enable_powerpoint: bool = False,
        enable_word: bool = False,
        enable_excel: bool = False,
        enable_pdf: bool = False,
        enable_office_files: bool = False,
        enable_powerbi: bool = False,
        enable_outlook: bool = False,
        enable_image_generation: bool = False,
        enable_image_editing: Optional[bool] = None,
        allow_computer_use: Optional[bool] = None,
        **kwargs: Any,
    ) -> Dict[str, Dict[str, Any]]:
        if confirm_handler is None and "confirm_handler" in kwargs:
            confirm_handler = kwargs.get("confirm_handler")
        # NOTE: modality toggles are NOT declared here (nor on chat()): they are
        # absorbed by **kwargs and resolved by the chat layer, which mounts the
        # matching LCP modality toolsets. This resolver stays modality-agnostic.
        """
        Single source of truth for tool-registry resolution (Sovereign Opt-In
        Doctrine). Used by chat() and by the AgenticRunner so the orchestrator
        inherits the same registry without ever seeing its grammar.

        When the orchestrator persona is active, personality-owned tool
        sources (RAG tools, skill tools) are withheld: they carry live
        callables, and the persona tier must never hold executable grammar.
        The plain-language catalogue for delegation is derived from the
        worker-grade registry (LCP execution tools + spinoffs), which is
        exactly the set the spawned Workers will receive.
        """
        active_tools: Dict[str, Dict[str, Any]] = {}
        _persona_active = orchestrator_mode or orchestrator_persona
        lcp_binding = getattr(self.lollmsClient, "tools", None)

        if personality and hasattr(personality, "build_rag_tools") and not _persona_active:
            active_tools.update(personality.build_rag_tools())

        # ── 📚 RAG DOCUMENT-INTROSPECTION TOOLS (LIST / READ / RECOVER) ──
        # Registered independently of personality.build_rag_tools so the LLM
        # can enumerate and fully read indexed documents in any session that
        # has a reachable RAG store — even without a personality. The tools
        # resolve the store at call time, so registering them is cheap.
        if not _persona_active:
            _rag_doc_tools_seed_binding = self._resolve_rag_binding_for_tools()
            if _rag_doc_tools_seed_binding is not None:
                active_tools.update(self._build_rag_document_tools())
                _dbg(
                    f"[ChatMixin] Registered RAG document tools for store "
                    f"'{getattr(_rag_doc_tools_seed_binding, 'store_name', '?')}'."
                )

        if not _persona_active:
            _client_for_media = getattr(self, "lollmsClient", None)

        if personality and hasattr(personality, "skills_manager") and personality.skills_manager and not _persona_active:
            sm = personality.skills_manager
            # Wire LCP dynamic tool loading for skills
            if lcp_binding:
                _lcp = lcp_binding  # non-None local: closure narrowing survives later reassignment
                def _disc_check_tool(t_name: str) -> bool:
                    clean = t_name.lower().strip()
                    if clean in active_tools:
                        return True
                    return _lcp.is_tool_available(clean) if hasattr(_lcp, "is_tool_available") else False

                def _disc_load_tool(t_name: str) -> Optional[Dict[str, Any]]:
                    clean = t_name.strip()
                    if clean in active_tools:
                        return active_tools[clean]
                    if hasattr(_lcp, "load_tool_by_name"):
                        raw_def = _lcp.load_tool_by_name(clean)
                        if raw_def:
                            specs = _lcp.to_chat_tool_specs(
                                discussion_instance=self,
                                lollms_client_instance=self.lollmsClient
                            )
                            if clean in specs:
                                active_tools[clean] = specs[clean]
                                return specs[clean]
                    return None

                sm.tool_availability_checker = _disc_check_tool
                sm.tool_loader = _disc_load_tool

            active_tools.update(personality.skills_manager.build_skill_tools())

        # ── 🗂️ PROJECT-SKILL CRUD TOOLS (WORKSPACE-LOCAL SKILLS) ──
        # A discussion with a workspace owns a project-skills manager over
        # `<workspace>/skills` (see WorkshopMixin). Its CRUD surface is mounted
        # here so the LLM can create / rewrite / append / delete project skills
        # in a plain conversation with no personality attached. The specs carry
        # live `callable`s, which the direct-call dispatch path executes.
        if not _persona_active and hasattr(self, "get_project_skills_manager"):
            try:
                _project_sm = self.get_project_skills_manager()
            except Exception as _project_sm_ex:  # noqa: BLE001 - registry must not break
                trace_exception(_project_sm_ex)
                _project_sm = None
            if _project_sm is not None:
                try:
                    _project_skill_tools = _project_sm.build_skill_tools()
                    if _project_skill_tools:
                        active_tools.update(_project_skill_tools)
                        _dbg(
                            f"[ChatMixin] Mounted {len(_project_skill_tools)} project-skill "
                            f"tool(s): {sorted(_project_skill_tools)}"
                        )
                except Exception as _project_tools_ex:  # noqa: BLE001
                    trace_exception(_project_tools_ex)
                    ASCIIColors.warning(
                        f"[ChatMixin] Failed to mount project-skill tools: {_project_tools_ex}"
                    )

        if isinstance(tools, dict):
            active_tools.update(tools)
        elif isinstance(tools, list):
            resolved = self._resolve_mixed_tools_list(tools, personality=personality)
            active_tools.update(resolved)

        lcp_binding = getattr(self.lollmsClient, "tools", None)

        workspace_dir = Path(self.workspace_data_path) if getattr(self, "workspace_data_path", None) else Path("./data_workspace")
        all_files, has_data_files, has_doc_files = self._cached_workspace_file_scan(workspace_dir)

        # ── 🗄️ SQLITE AUTO-DISCOVERY ──
        # Whenever at least one SQLite-family file (*.db/.sqlite/.sqlite3) is
        # present in the workspace, the SQL/data-scouting toolset is
        # auto-attached — WITHOUT requiring the caller's `enable_data_tools`
        # flag. This is the "single file → working SQL assistant" behavior:
        # users drop an SQLite db into the workspace (folder import or tool
        # generation) and the LLM immediately has the tools it needs to
        # query it. Extension-agnostic detection honours extensionless
        # databases implicitly (the scan returns every file; SQLite-magic
        # sniffing for those extensionless cases is handled at import time —
        # once an extensionless DB reaches the workspace it is used as a
        # schema source even before querying).
        has_sqlite_files = self._workspace_has_sqlite_files(workspace_dir)
        needs_data_scouts = bool(has_sqlite_files or (enable_data_tools and has_data_files))

        # ── 🌿 GIT AUTO-DISCOVERY ──
        # Whenever a `.git` repository lives in the current folder, the git
        # toolset is auto-attached — WITHOUT requiring any explicit flag.
        # This is the "open a repo, get version-control tools" behaviour:
        # the LLM can `git status`, diff, commit, branch, etc. immediately,
        # mirroring the SQLite-triggered data-scout pattern.
        has_git_dir = self._workspace_has_git_dir(workspace_dir)
        needs_git_tools = bool(has_git_dir)

        needs_lcp_binding = (
            enable_data_tools
            or enable_code_execution
            or has_data_files
            or has_doc_files
            or needs_data_scouts
            or needs_git_tools
        )

        if needs_lcp_binding and lcp_binding is None:
            try:
                from lollms_client.tools_bindings.lcp import LCPBinding
                lcp_binding = LCPBinding(tools_folders=[])
                if not hasattr(self.lollmsClient, "tools") or self.lollmsClient.tools is None:
                    self.lollmsClient.tools = lcp_binding
            except Exception as ex:
                trace_exception(ex)
                lcp_binding = None

        # ── BUILTIN TOOLS FALLBACK (MUTUAL EXCLUSIVITY WITH LCP) ──
        # The caller can force-load native built-in tools by explicit name via
        # chat(builtin_tools_activation_list=[...]).
        # - LCP binding takes precedence: when a valid binding exists, the list
        #   is ignored (debug-logged) because the flag-driven LCP path owns
        #   mounting.
        # - When NO binding resolves, each name is looked up in the builtin
        #   inventory (list_builtin_tools) and registered directly with its
        #   callable, so the existing dispatch seam executes it via the
        #   direct-call path (no LCP infrastructure required).
        _builtin_requested = list(kwargs.get("builtin_tools_activation_list") or [])
        if _builtin_requested:
            if lcp_binding is not None:
                _dbg(
                    f"[ChatMixin] LCP binding active; builtin_tools_activation_list "
                    f"{_builtin_requested} ignored (LCP takes precedence)."
                )
            else:
                _inventory = self.list_builtin_tools()
                _inv_by_name = {t["name"]: t for t in _inventory}
                for _bt_name in _builtin_requested:
                    _bt_spec = _inv_by_name.get(_bt_name)
                    if _bt_spec is None:
                        ASCIIColors.warning(
                            f"[ChatMixin] builtin_tools_activation_list entry '{_bt_name}' "
                            "not found in the builtin registry — skipped."
                        )
                        continue
                    if _bt_spec.get("callable") is None:
                        ASCIIColors.warning(
                            f"[ChatMixin] Builtin tool '{_bt_name}' has no callable — skipped."
                        )
                        continue
                    active_tools[_bt_name] = {
                        "name": _bt_name,
                        "description": _bt_spec["description"],
                        "parameters": _bt_spec["parameters"],
                        "callable": _bt_spec["callable"],
                        "_source": "builtin",
                        "library": _bt_spec["library"],
                    }
                    ASCIIColors.success(f"[ChatMixin] Activated builtin tool '{_bt_name}' (no LCP binding).")

        if lcp_binding and hasattr(lcp_binding, "mount_tool_library"):
            if not hasattr(lcp_binding, "host_tool_configs") or lcp_binding.host_tool_configs is None:
                lcp_binding.host_tool_configs = {}

            if confirm_handler:
                if hasattr(lcp_binding, "set_confirm_handler"):
                    lcp_binding.set_confirm_handler(confirm_handler)
                lcp_binding.host_tool_configs.setdefault("execute_python", {})["confirm_handler"] = confirm_handler
                lcp_binding.host_tool_configs.setdefault("system_shell", {})["confirm_handler"] = confirm_handler

            if shell_autonomy_level:
                lcp_binding.host_tool_configs.setdefault("system_shell", {})["autonomy_level"] = shell_autonomy_level
            if python_autonomy_level or python_family_permissions is not None:
                py_cfg = lcp_binding.host_tool_configs.setdefault("execute_python", {})
                if python_autonomy_level:
                    py_cfg["autonomy_level"] = python_autonomy_level

                # Explicit per-operation permission dict (family -> bool). When
                # present in safe/strict mode it replaces the interactive ask:
                # True allows a family silently, False hard-blocks it. This is
                # the modern replacement for the removed `auto_approve_python`
                # shortcut: to approve every family, pass all operation families
                # ("network", "process", "filesystem", "env", "delete") as True
                # (or set python_autonomy_level="full_access" to bypass the
                # sandbox entirely - the two axes are orthogonal).
                if python_family_permissions is not None:
                    py_cfg["family_permissions"] = dict(python_family_permissions)

            enable_workspace_tools = kwargs.get("enable_workspace_tools", False)
            if enable_workspace_tools:
                lcp_binding.mount_tool_library_if_absent("workspace_tools")
            if enable_code_execution:
                lcp_binding.mount_tool_library_if_absent("execute_python")

            # ── 1b. TOOLSET ADMISSION (EXPLICIT FLAGS + FILE-TYPE AUTO-DETECT) ──
            # Delegates the whole decision to _resolve_toolset_admission(), which
            # unions explicit enable_* flags with detected workspace/artefact
            # extensions. The resulting session_flags dict is delivered to the
            # LCP binding so its fail-closed gate admits every library we plan
            # to mount later this turn.
            # Read the REAL named parameters — not **kwargs alone. `enable_image_generation`
            # and `enable_image_editing` are now declared on this signature (with a
            # **kwargs fallback above for legacy callers), so a caller passing them
            # binds to the parameters instead of silently being dropped as a
            # fail-closed image admission request.
            _enable_image_generation = bool(enable_image_generation)
            _enable_image_editing = bool(
                enable_image_editing if enable_image_editing is not None
                else enable_image_generation
            )
            _admission_plan = self._resolve_toolset_admission(
                workspace_dir=workspace_dir,
                enable_powerpoint=enable_powerpoint,
                enable_word=enable_word,
                enable_excel=enable_excel,
                enable_pdf=enable_pdf,
                enable_office_files=enable_office_files,
                enable_image_generation=_enable_image_generation,
                enable_image_editing=_enable_image_editing,
                enable_powerbi=enable_powerbi,
                enable_outlook=enable_outlook,
            )
            object.__setattr__(self, "_turn_toolset_admission", _admission_plan)

            # Feed the binding the exact file-type set we computed so the
            # document-family gate agrees with our decision (avoids divergent
            # scans between the chat layer and the binding).
            if hasattr(lcp_binding, "_workspace_file_types"):
                try:
                    lcp_binding._workspace_file_types = set(
                        _admission_plan["workspace_file_types"]
                    )
                except Exception:
                    pass

            if hasattr(lcp_binding, "set_session_flags"):
                lcp_binding.set_session_flags(_admission_plan["session_flags"])
            elif any(
                enable_powerpoint, enable_word, enable_excel, enable_pdf,
                enable_powerbi, enable_outlook,
            ):
                ASCIIColors.warning(
                    "[ChatMixin] LCP binding lacks set_session_flags(); "
                    "office/pdf-family mounts will be refused (fail-closed)."
                )

            # ── 2. CONTEXTUAL MOUNTING: ONLY WHEN MATCHING FILES EXIST ──
            # Data-scout toolsets: mounted both for legacy data-file workflow
            # (enable_data_tools AND has_data_files) and for the new
            # SQLite-triggered path (any *.db/.sqlite/.sqlite3 present).
            if needs_data_scouts:
                lcp_binding.mount_tool_library_if_absent("semantic_data_engineer")
                # ── Auto-attach SQL query + pandas data-query toolsets ──
                # These two libraries carry `tool_execute_sql_query` and
                # `tool_execute_python_data_query`/`tool_get_table_schema`,
                # pieces that turn any workspace SQLite file into a working
                # analytics surface for the LLM. Their `.lam` companion (written
                # by the import pipeline) gives the model the schema inline,
                # while these tools do the actual querying.
                lcp_binding.mount_tool_library_if_absent("execute_sql_query")
                lcp_binding.mount_tool_library_if_absent("execute_python_data_query")

            # ── 🌿 GIT TOOLSET AUTO-MOUNT ──
            # A `.git` directory in the current folder is an explicit opt-in
            # signal: the user opened a repository, so version-control tools
            # belong in the session. Mirrors the SQLite auto-scout branch.
            if needs_git_tools:
                lcp_binding.mount_tool_library_if_absent("git_manager")

            if enable_data_tools and has_doc_files:
                lcp_binding.mount_tool_library_if_absent("as_is_document_tools")
                lcp_binding.mount_tool_library_if_absent("document_editor")

            # ── 2b. DATA-SCOUT ADMISSION SET ──
            # Module-level _DATA_SCOUT_TOOL_NAMES is used directly (always bound,
            # regardless of whether this LCP branch executes).
            try:
                lcp_tools = lcp_binding.to_chat_tool_specs(
                    discussion_instance=self,
                    lollms_client_instance=self.lollmsClient,
                )
                for t_name, t_spec in lcp_tools.items():
                    # Core workspace tools only if explicitly enabled
                    if t_name in ("tool_find_files", "tool_grep_files", "tool_list_files", "tool_read_file", "tool_write_file") and enable_workspace_tools:
                        active_tools[t_name] = t_spec
                    # Core execution
                    elif t_name in ("tool_execute_python_code", "tool_execute_python_file", "tool_create_and_execute_python_file") and enable_code_execution:
                        active_tools[t_name] = t_spec
                    # Data scouts: SQLite presence OR legacy data-file workflow
                    elif t_name in _DATA_SCOUT_TOOL_NAMES and needs_data_scouts:
                        active_tools[t_name] = t_spec
                    # Git tools: `.git` repository present in the current folder
                    elif t_name.startswith("tool_git_") and needs_git_tools:
                        active_tools[t_name] = t_spec
                    # Contextual document annotation
                    elif t_name in ("tool_inspect_document", "tool_read_document_content", "tool_annotate_document", "tool_edit_document_text") and enable_data_tools and has_doc_files:
                        active_tools[t_name] = t_spec
            except Exception as ex:
                trace_exception(ex)

            for td in lcp_binding.discovered_tools:
                t_name = td.get("name", "")
                if t_name not in active_tools:
                    if (t_name in _DATA_SCOUT_TOOL_NAMES and needs_data_scouts) or \
                       (t_name.startswith("tool_git_") and needs_git_tools) or \
                       (t_name in ("tool_execute_python_code", "tool_execute_python_file", "tool_create_and_execute_python_file") and enable_code_execution) or \
                       (t_name in ("tool_read_lines", "tool_read_chars", "tool_grep_file") and enable_code_execution) or \
                       (t_name.startswith(("tool_inspect_document", "tool_read_document_content", "tool_grep_document", "tool_modify_docx", "tool_modify_excel", "tool_edit_document_text", "tool_annotate_document", "tool_modify_pdf_annotation", "tool_modify_pptx_slide")) and enable_data_tools and has_doc_files):
                        params_list = []
                        input_schema = td.get("input_schema", {})
                        for prop_name, prop_info in input_schema.get("properties", {}).items():
                            params_list.append({
                                "name": prop_name,
                                "type": prop_info.get("type", "string"),
                                "description": prop_info.get("description", ""),
                            })
                        active_tools[t_name] = {
                            "name": t_name,
                            "description": td.get("description", "Executes tool operation."),
                            "parameters": params_list,
                        }
                        ASCIIColors.success(f"[ChatMixin] Registered {t_name} via direct discovered_tools fallback.")

        if has_sqlite_files:
            _admitted_sql = sorted(n for n in active_tools if n in _DATA_SCOUT_TOOL_NAMES)
            if _admitted_sql:
                ASCIIColors.info(
                    f"[ChatMixin] SQLite auto-scout active ({len(_admitted_sql)} tool(s)): "
                    f"{_admitted_sql}"
                )
            else:
                ASCIIColors.warning(
                    "[ChatMixin] SQLite files present in workspace but NO data-scout tool "
                    "was admitted — check that execute_sql_query and "
                    "execute_python_data_query libraries are discoverable by LCP."
                )

        if has_git_dir:
            _admitted_git = sorted(n for n in active_tools if n.startswith("tool_git_"))
            if _admitted_git:
                ASCIIColors.info(
                    f"[ChatMixin] Git auto-scout active ({len(_admitted_git)} tool(s)): "
                    f"{_admitted_git}"
                )
            else:
                ASCIIColors.warning(
                    "[ChatMixin] .git repository detected in current folder but NO git "
                    "tool was admitted — check that the 'git_manager' LCP library is "
                    "discoverable by the LCP binding."
                )

        # ── 🎛️ BINDING-TYPE TOOLS (TTI / TTS / STT / TTM / TTV / CONNECTION) ──
        # The image generation/edition precedent, generalized: a binding-type
        # tool is admitted ONLY when its binding is CONFIGURED, a DEFAULT model
        # profile exists for it, AND the capability toggle is on (see
        # `is_binding_tool_admitted` — the same gate the personality tier uses,
        # so both surfaces expose the same modalities under the same rules).
        # One or two tools per type depending on the binding's capabilities:
        # TTI → generate + edit, TTM → music + song, TTS/STT/TTV/connection → one.
        if not _persona_active and getattr(self, "lollmsClient", None) is not None:
            try:
                from lollms_client.lollms_personality.lollms_personality import (
                    BindingToolsBuilder,
                    resolve_modality_toggles,
                )
                # Modality toggles are NOT declared parameters here — they ride in
                # **kwargs. resolve_modality_toggles() is the single source that
                # reads them (the flag literals live only in lollms_personality).
                _modality_toggles = resolve_modality_toggles(kwargs)
                _media_caps = SimpleNamespace(
                    enable_image_generation=bool(enable_image_generation),
                    # Editing follows generation when the caller did not decide.
                    enable_image_editing=bool(
                        enable_image_editing
                        if enable_image_editing is not None
                        else enable_image_generation
                    ),
                    enable_tts=bool(_modality_toggles.get("tts")),
                    enable_stt=bool(_modality_toggles.get("stt")),
                    enable_ttm=bool(_modality_toggles.get("ttm")),
                    enable_ttv=bool(_modality_toggles.get("ttv")),
                    enable_connection=bool(_modality_toggles.get("connection")),
                )
                _binding_tools = BindingToolsBuilder.build_tools(
                    self.lollmsClient,
                    _media_caps,
                    workspace_dir if workspace_dir.exists() else None,
                )
                if _binding_tools:
                    active_tools.update(_binding_tools)
                    _dbg(
                        f"[ChatMixin] Admitted {len(_binding_tools)} binding-type tool(s): "
                        f"{sorted(_binding_tools.keys())}"
                    )
            except Exception as _binding_tools_ex:  # noqa: BLE001 - registry must not break a turn
                trace_exception(_binding_tools_ex)
                ASCIIColors.warning(
                    f"[ChatMixin] Binding-type tool admission failed (ignored): {_binding_tools_ex}"
                )

        if debug:
            if active_tools:
                ASCIIColors.info(
                    f"[ChatMixin] Final active tool registry ({len(active_tools)} tool(s)): "
                    f"{sorted(active_tools.keys())}"
                )
            else:
                ASCIIColors.warning("[ChatMixin] Final active tool registry is EMPTY — no tools available to the LLM this turn.")

        if debug and lcp_binding and hasattr(lcp_binding, "mount_tool_library"):
            lcp_binding.mount_tool_library("debug_toolset")
            try:
                lcp_tools = lcp_binding.to_chat_tool_specs(
                    discussion_instance=self,
                    lollms_client_instance=self.lollmsClient,
                )
                for t_name, t_spec in lcp_tools.items():
                    if t_name == "tool_dump_context":
                        active_tools[t_name] = t_spec
            except Exception as ex:
                trace_exception(ex)

        return active_tools

    def _mount_skill_editor(
        self,
        lcp_binding: Any,
        active_tools: Dict[str, Any],
        skill_paths: List[str],
        discussion_instance: Any,
        client: Any,
    ) -> List[str]:
        """Mount the `skill_editor` library and admit its `tool_edit_skill_*` tools.

        Returns the list of admitted tool names (empty on any failure). Never
        raises: every failure path logs an actionable diagnostic and returns
        `[]`, so the surrounding chat() turn proceeds with the tools it has.

        CONTRACT (mirrors the toolset-staging mount in this file):
          1. Pre-authorize the `enable_skill_editing` flag in BOTH gate
             containers (`tools_binding_config` + `host_tool_configs[stem]`)
             and via `set_session_flags` — the LCP gate is fail-closed and
             does NOT read chat() kwargs.
          2. Mount-if-absent, then push `skill_paths` into the freshly imported
             module via `set_skill_paths(...)` if the module defines it (the
             skill_editor reads candidate skill folders from the workspace +
             declared paths + live manager; `set_skill_paths` extends the
             declared set — silently absent is acceptable when the editor does
             not need it).
          3. Enumerate specs and admit ONLY names in
             `_SKILL_EDITOR_TOOL_NAMES` (per-family isolation).
          4. Post-condition: at least one tool landed AND a READ tool exists,
             because every downstream write needs a source inspection.
        """
        if lcp_binding is None or not hasattr(lcp_binding, "mount_tool_library_if_absent"):
            ASCIIColors.info(
                "[ChatMixin] enable_skill_editing=True but no LCP tools "
                "binding is available — skill_editor NOT mounted. Configure a "
                "tools binding (e.g. 'lcp') via create_tools=True to enable it."
            )
            return []

        # ── 1. Flag pre-authorization (fail-closed gate) ──
        try:
            _cfg = getattr(lcp_binding, "tools_binding_config", None)
            if isinstance(_cfg, dict):
                _cfg["enable_skill_editing"] = True
            _htc = getattr(lcp_binding, "host_tool_configs", None)
            if isinstance(_htc, dict):
                _htc.setdefault("skill_editor", {})["enable_skill_editing"] = True
        except Exception:
            pass
        try:
            if hasattr(lcp_binding, "set_session_flags"):
                lcp_binding.set_session_flags({"enable_skill_editing": True})
        except Exception:
            pass

        # ── 2. Mount-if-absent ──
        try:
            lcp_binding.mount_tool_library_if_absent("skill_editor")
        except Exception as _mount_ex:
            trace_exception(_mount_ex)
            ASCIIColors.error(
                f"[ChatMixin] Failed to mount 'skill_editor': {_mount_ex}"
            )
            return []

        # ── 2b. Push declared skill paths into the loaded module ──
        # `skill_editor` may expose a `set_skill_paths` setter — if it does,
        # use it so out-of-workspace declared paths become editable targets.
        # If it does not, the workspace scan + live manager still expose the
        # skills the agent already holds, so editing remains functional.
        if skill_paths:
            _actuated = False
            _loader = getattr(lcp_binding, "_get_or_load_tool_module", None)
            if callable(_loader):
                try:
                    _module = _loader("skill_editor")
                except Exception:
                    _module = None
                _setter = getattr(_module, "set_skill_paths", None) if _module else None
                if callable(_setter):
                    try:
                        _setter(list(skill_paths))
                        _actuated = True
                        ASCIIColors.info(
                            f"[ChatMixin] Declared {len(skill_paths)} skill "
                            f"editing path(s) to 'skill_editor': {skill_paths}"
                        )
                    except Exception as _set_ex:
                        trace_exception(_set_ex)
            if not _actuated:
                ASCIIColors.info(
                    "[ChatMixin] skill_editing_paths declared, but "
                    "'skill_editor' has no set_skill_paths seam — the workspace "
                    "scan and the live skills_manager still expose editable "
                    "skills (including ones the agent already holds)."
                )

        # ── 3. Enumerate specs, admit ONLY the skill-editor family ──
        try:
            _specs = lcp_binding.to_chat_tool_specs(
                discussion_instance=discussion_instance,
                lollms_client_instance=client,
            )
        except Exception as _spec_ex:
            trace_exception(_spec_ex)
            ASCIIColors.error(
                f"[ChatMixin] 'skill_editor' mounted but produced no specs: {_spec_ex}"
            )
            return []

        _admitted: List[str] = []
        for _name, _spec in _specs.items():
            if _name in _SKILL_EDITOR_TOOL_NAMES:
                active_tools[_name] = _spec
                _admitted.append(_name)

        # ── 4. Post-condition: a READ tool must be present ──
        if "tool_edit_skill_read" not in _admitted:
            ASCIIColors.error(
                "[ChatMixin] 'skill_editor' mounted but did not admit "
                "'tool_edit_skill_read'. The LLM will NOT be taught "
                "skill-editing doctrine. Check the mount log above this message."
            )
            return []

        ASCIIColors.success(
            f"[ChatMixin] Mounted 'skill_editor' "
            f"({len(_admitted)} tool(s): {sorted(_admitted)})."
        )
        return _admitted

    def _mount_toolset_staging(
        self,
        lcp_binding: Any,
        active_tools: Dict[str, Any],
        staging_paths: List[str],
        discussion_instance: Any,
        client: Any,
    ) -> List[str]:
        """Mount the `toolset_staging` library and admit its `tool_stage_*` tools.

        Returns the list of admitted tool names (empty on any failure). Never
        raises: every failure path logs an actionable diagnostic and returns
        `[]`, so the surrounding chat() turn proceeds with the tools it has.

        CONTRACT (mirrors the office-mount doctrine in this file):
          1. Pre-authorize the library flag in BOTH gate containers
             (`tools_binding_config` + `host_tool_configs[stem]`) and via
             `set_session_flags`, because the LCP gate is fail-closed and
             does NOT read chat() kwargs.
          2. Mount-if-absent, then push `staging_paths` into the freshly
             imported module via `set_staging_paths(...)`.
          3. Enumerate specs and admit ONLY names in
             `_TOOLSET_STAGING_TOOL_NAMES` (per-family isolation, matching
             the office-mount pattern).
          4. Verify the mount actually honours the paths by checking that
             `tool_stage_list_stageable` is callable — the runtime gate is
             a live tool, not a config assertion.
        """
        if lcp_binding is None or not hasattr(lcp_binding, "mount_tool_library_if_absent"):
            ASCIIColors.info(
                "[ChatMixin] enable_toolset_editing=True but no LCP tools "
                "binding is available — toolset_staging NOT mounted. Configure a "
                "tools binding (e.g. 'lcp') via create_tools=True to enable it."
            )
            return []

        # ── 1. Flag pre-authorization (fail-closed gate) ──
        try:
            _cfg = getattr(lcp_binding, "tools_binding_config", None)
            if isinstance(_cfg, dict):
                _cfg["enable_toolset_editing"] = True
            _htc = getattr(lcp_binding, "host_tool_configs", None)
            if isinstance(_htc, dict):
                _htc.setdefault("toolset_staging", {})["enable_toolset_editing"] = True
        except Exception:
            # Best-effort; the mount below will surface a clear refusal log
            # if the gate blocked, which is the actionable signal we want.
            pass
        try:
            if hasattr(lcp_binding, "set_session_flags"):
                lcp_binding.set_session_flags({"enable_toolset_editing": True})
        except Exception:
            pass

        # ── 2. Mount-if-absent ──
        try:
            lcp_binding.mount_tool_library_if_absent("toolset_staging")
        except Exception as _mount_ex:
            trace_exception(_mount_ex)
            ASCIIColors.error(
                f"[ChatMixin] Failed to mount 'toolset_staging': {_mount_ex}"
            )
            return []

        # ── 2b. Push declared staging paths into the loaded module ──
        # `set_staging_paths` lives at module scope in the staging TOOLS.py.
        # Reaching it requires the LOADED module, not the binding surface.
        # `_get_or_load_tool_module` is the documented seam for exactly this.
        if staging_paths:
            _actuated = False
            _loader = getattr(lcp_binding, "_get_or_load_tool_module", None)
            if callable(_loader):
                try:
                    _module = _loader("toolset_staging")
                except Exception:
                    _module = None
                _setter = getattr(_module, "set_staging_paths", None) if _module else None
                if callable(_setter):
                    try:
                        _setter(list(staging_paths))
                        _actuated = True
                        ASCIIColors.info(
                            f"[ChatMixin] Declared {len(staging_paths)} staging "
                            f"path(s) to 'toolset_staging': {staging_paths}"
                        )
                    except Exception as _set_ex:
                        trace_exception(_set_ex)
            if not _actuated:
                # Non-fatal: workspace-resident toolsets remain visible; only
                # out-of-workspace declared targets depend on this push.
                ASCIIColors.warning(
                    "[ChatMixin] toolset_editing_paths requested but "
                    "'set_staging_paths' could not be reached on the loaded "
                    "toolset_staging module — out-of-workspace targets may not be "
                    "stageable. Workspace-resident toolsets still work."
                )

        # ── 3. Enumerate specs, admit ONLY the staging family ──
        try:
            _specs = lcp_binding.to_chat_tool_specs(
                discussion_instance=discussion_instance,
                lollms_client_instance=client,
            )
        except Exception as _spec_ex:
            trace_exception(_spec_ex)
            ASCIIColors.error(
                f"[ChatMixin] 'toolset_staging' mounted but produced no specs: {_spec_ex}"
            )
            return []

        _admitted: List[str] = []
        for _name, _spec in _specs.items():
            if _name in _TOOLSET_STAGING_TOOL_NAMES:
                active_tools[_name] = _spec
                _admitted.append(_name)

        # ── 4. Post-condition: the runtime gate must be callable ──
        if "tool_stage_list_stageable" not in _admitted:
            ASCIIColors.error(
                "[ChatMixin] 'toolset_staging' mounted but did not admit "
                "'tool_stage_list_stageable' (admitted: "
                f"{sorted(_admitted)}). The LLM will NOT be taught staging "
                "doctrine. This usually means the LCP 'toolset_editing' flag "
                "was refused by the fail-closed gate — inspect the mount log "
                "immediately above this message."
            )
            return []

        ASCIIColors.success(
            f"[ChatMixin] Mounted 'toolset_staging' "
            f"({len(_admitted)} tool(s): {sorted(_admitted)})."
        )
        return _admitted

    # ── 🔧 EXTRACTED HELPERS (from monolithic chat() — behavior-identical) ──

    def _digest_params(self, params: Dict[str, Any]) -> str:
        """Compact, stringified rendering of tool params for digest lines."""
        try:
            rendered = json.dumps(params, ensure_ascii=False, default=str)
        except Exception:
            rendered = str(params)
        if len(rendered) > 160:
            rendered = rendered[:157] + "..."
        return rendered

    def _current_workspace_revision(self) -> int:
        """Current workspace write revision counter (used for loop-guard epochs)."""
        return int(getattr(self, "_workspace_write_revision", 0))

    def _active_llm_has_vision(self) -> bool:
        """True when the active LLM binding has vision capability.

        Delegates to ``lollmsClient.has_vision_capability()`` — the single
        source of truth that also honours the active model profile's declared
        ``vision_enabled`` flag (a binding-level probe must never shadow an
        explicit user declaration).
        """
        client = getattr(self, "lollmsClient", None)
        if client is None:
            return False
        if hasattr(client, "has_vision_capability"):
            try:
                return bool(client.has_vision_capability())
            except Exception:
                pass
        active_llm = getattr(client, "llm", None)
        if not active_llm:
            return False
        if getattr(active_llm, "vision_enabled", False):
            return True
        child_bindings = getattr(active_llm, "child_bindings", None)
        if isinstance(child_bindings, dict):
            return any(getattr(child, "vision_enabled", False) for child in child_bindings.values())
        return False

    @staticmethod
    def _split_rounds(virtual_history: List[Any]) -> List[List[Any]]:
        """Splits virtual_history into 'rounds' delimited by user messages."""
        rounds: List[List[Any]] = []
        current: List[Any] = []
        for vh in virtual_history:
            current.append(vh)
            if _vh_sender_type(vh) == "user":
                rounds.append(current)
                current = []
        if current:
            rounds.append(current)
        return rounds

    def _drop_round_from_virtual_history(self, virtual_history: List[Any], round_id: int) -> None:
        """Removes one action round (identified by its 1-based index) from
        `virtual_history` in-place. The list object identity is preserved
        (slice assignment), matching the original closure's mutation contract.
        """
        rounds = self._split_rounds(virtual_history)
        kept: List[Any] = []
        for i, msgs in enumerate(rounds, start=1):
            if i == round_id:
                continue
            kept.extend(msgs)
        virtual_history[:] = kept

    @staticmethod
    def _snapshot_workspace(root: Path) -> Dict[str, Any]:
        """Fast workspace snapshot for artifact diffing.

        Uses `os.scandir`-based recursion with `stat()` only — it
        NEVER reads file contents. The change-detection key is
        `(size, mtime_ns)`, the same O(1)-per-file technique used by
        rsync / git-status / watchman. This makes the snapshot cost
        proportional to the NUMBER of files, not their total byte
        size — the previous `read_text()` approach loaded every
        multi-MB screenshot or artifact into memory on every tool
        call, which is the dominant latency source in computer-use
        loops.

        Internal directories (`.versions`, `_debug_dumps`) are
        skipped: they are artifact-version mirrors and debug dumps,
        never tool-produced workspace files.

        The returned dict preserves the previous shape
        (`{rel_path: {"hash", "mtime", "path", "content"}}`) so all
        downstream consumers keep working unchanged. `content` is
        always `None` (never read); `hash` is the `(size, mtime_ns)`
        tuple, which is exactly what the diff needs.
        """
        snap: Dict[str, Any] = {}
        if not root.exists():
            return snap

        _SKIP_DIR_NAMES = frozenset({".versions", "_debug_dumps"})
        _stack: List[Path] = [root]
        while _stack:
            current = _stack.pop()
            try:
                with os.scandir(current) as it:
                    for entry in it:
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if entry.name in _SKIP_DIR_NAMES:
                                    continue
                                _stack.append(Path(entry.path))
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            st = entry.stat(follow_symlinks=False)
                            rel = Path(entry.path).relative_to(root)
                            snap[rel] = {
                                "hash": (st.st_size, st.st_mtime_ns),
                                "mtime": st.st_mtime,
                                "path": Path(entry.path),
                                "content": None,
                            }
                        except OSError:
                            continue
            except OSError:
                continue
        return snap

    @staticmethod
    def _extract_leading_preamble(text: str) -> str:
        """Returns the leading preamble sentence/word-block used for repetition matching.

        The repetition is a *preamble* phenomenon: the model opens each round
        with the same intent sentence ('I have all the information I need. Let
        me now...') and only then (if ever) diverges. We therefore compare a
        fixed-length prefix of the assistant's text, whitespace-normalised, so
        minor trailing differences do not defeat detection.
        """
        normalised = re.sub(r'\s+', ' ', (text or '').strip())
        return normalised[:200]

    def _maybe_sync_active_artifacts_to_disk(self) -> None:
        """Syncs active artifacts to disk UNLESS they are already synced
        at the current workspace revision. Safe to call before every
        tool execution — the debounce makes it O(1) on repeat calls.
        """
        current_rev = self._current_workspace_revision()
        if getattr(self, "_last_full_artefact_sync_revision", -1) == current_rev:
            return
        try:
            self.artefacts.sync_all_active_to_disk()
            object.__setattr__(self, "_last_full_artefact_sync_revision", current_rev)
        except Exception as sync_ex:
            trace_exception(sync_ex)

    def _count_msg_tokens_cached(self, text_val: str) -> int:
        """Memoised token count for a single message text.

        The cache is stored on `self._chat_token_cache` keyed by
        `f"{len(text)}:{hash(text)}"` — a stable, content-aware key that
        avoids expensive re-tokenisation across rounds (the same system
        prompt and unchanged history blocks are counted ONCE per turn).
        Falls back to `len(text) // 4` when `lollmsClient.count_tokens` is
        unavailable.
        """
        if not text_val:
            return 0
        if not hasattr(self, "_chat_token_cache"):
            object.__setattr__(self, "_chat_token_cache", {})
        ckey = f"{len(text_val)}:{hash(text_val)}"
        hit = self._chat_token_cache.get(ckey)
        if hit is not None:
            return hit
        c_val = self.lollmsClient.count_tokens(text_val) or (len(text_val) // 4)
        self._chat_token_cache[ckey] = c_val
        return c_val

    @staticmethod
    def _wrap_telemetry_callback(user_cb: Callable, telemetry: Any) -> Callable:
        """Wraps a user streaming callback to feed chunks into a GenerationTelemetry.

        The wrapped callback forwards the ORIGINAL (chunk, msg_type, meta)
        triple to `user_cb` and returns its return value — the telemetry tap
        is a pure side observer that never alters the callback contract.
        Returns `user_cb` unchanged when `user_cb` is None.
        """
        if user_cb is None:
            return user_cb

        def _telemetry_stream_callback(chunk, msg_type=None, meta=None):
            try:
                if isinstance(chunk, str) and telemetry is not None:
                    telemetry.on_chunk(chunk)
            except Exception:
                pass
            return user_cb(chunk, msg_type, meta)

        return _telemetry_stream_callback

    @staticmethod
    def _previous_round_was_artifact_only_or_empty(virtual_history: List[Any]) -> bool:
        """True when the last assistant round in virtual history carried no
        prose — only functional tags (artifact/image) or nothing at all.

        This is the mimicry-risk condition: a model that just saw an
        artifact-only assistant turn tends to imitate that empty-prose shape
        on the follow-up request instead of emitting the required action tag.
        """
        last_assistant = None
        for vh in reversed(virtual_history):
            if getattr(vh, "sender_type", "") == "assistant":
                last_assistant = vh
                break
        if last_assistant is None:
            return False
        content = (getattr(last_assistant, "content", "") or "").strip()
        if not content:
            return True
        stripped = re.sub(
            r'<(?:artifact|artefact|generate_image|edit_image)\b[^>]*>.*?</(?:artifact|artefact|generate_image|edit_image)>',
            '', content, flags=re.DOTALL | re.IGNORECASE,
        )
        stripped = re.sub(
            r'<(?:artifact|artefact|generate_image|edit_image)\b[^>]*/?>',
            '', stripped, flags=re.IGNORECASE,
        )
        stripped = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', stripped)
        return not stripped.strip()

    def _build_digest_line(self, action: Dict[str, Any]) -> str:
        """Narrative digest line for one expired action (dropped from virtual_history)."""
        kind = action.get("kind", "tool")
        if kind == "tool":
            name = action.get("name", "unknown")
            params = self._digest_params(action.get("params", {}))
            verdict = "succeeded" if action.get("success") else "failed"
            return (
                f"- (round {action.get('round', '?')}) Executed tool '{name}' "
                f"with parameters {params} — the call {verdict}."
            )
        if kind == "artifact":
            title = action.get("title", "untitled")
            op = action.get("op", "updated")
            version = action.get("version")
            version_str = f" (now v{version})" if version else ""
            return (
                f"- (round {action.get('round', '?')}) {op} artifact '{title}'{version_str} "
                f"in the workspace; its current content is loaded in the Active Artifacts zone."
            )
        return f"- (round {action.get('round', '?')}) Performed action: {action.get('detail', 'unknown action')}."

    def chat(
        self,
        user_message: str,
        personality=None,
        branch_tip_id=None,
        tools=None,
        add_user_message: bool = True,
        images=None,
        streaming_callback:           Optional[Callable[[Any,MSG_TYPE,dict],bool]] = None,
        max_nb_rounds:                Optional[int] = None,
        max_reasoning_steps:          Optional[int] = None,
        fast_artefact_replicas:       Optional[List[str]] = None,
        tolerance_level:              Optional[str] = "strict",
        memory_manager:               Optional =None,
        context_compaction_threshold: float = 0.85,
        context_compression_threshold: float = 0.95,
        event_mode:                   EventMode = EventMode.PROCESSING_TAG_MODE,        
        think:                        Optional[bool] = None,
        reasoning_effort:             Optional[str] = None,
        reasoning_summary:            Optional[str] = None,
        
        shell_autonomy_level:         Optional[str] = "safe",
        python_autonomy_level:        Optional[str] = "safe",
        python_family_permissions:    Optional[Dict[str, bool]] = None,
        confirm_handler:              Optional[Callable] = None,

        enable_inline_widgets:        bool = False,
        enable_forms:                 bool = False,
        remove_thinking_blocks:       bool = True,
        auto_activate_artefacts:      bool = True,
        enable_notes:                 bool = True,
        enable_skills:                bool = True,
        enable_books:                 bool = False,
        enable_powerpoint:            bool = False,
        enable_word:                  bool = False,
        enable_excel:                 bool = False,
        enable_pdf:                   bool = False,
        enable_powerbi:               bool = False,
        enable_outlook:               bool = False,
        enable_office_files:          bool = False,
        enable_artefacts:             bool = True,
        enable_memory:                bool = False,
        enable_episodic_memory:       bool = False,  # 🆕 NEW: Control episodic memory saving
        enable_auto_dream:            bool = False,
        enable_deep_memory_pulling:   bool = False,
        web_search:                   bool = False,
        internet_search:              bool = False,
        enable_in_message_status:     bool = False,
        forward_artefact_chunks:      bool = False,
        prehydrate_rag:               bool = True,
        allow_dynamic_tools:          bool = False,
        enable_data_tools:            bool = True,
        suppress_images:              bool = False,
        orchestrator_mode:            bool = False,
        orchestrator_persona:         bool = False,
        debug_export:                 bool = False,
        debug:                        bool = False,
        verbose:                      bool = False,
        enable_vlm_query:             bool = False,
        enable_computer_use:          bool = False,
        allow_computer_use:           bool = False,
        
        enable_code_execution:        bool = False,
        dynamic_effort:               bool = False,
        enforce_end_tag:              bool = False,
        builtin_tools_activation_list: Optional[List[str]] = None,
        compact_workspace_tree:       bool = False,

        enable_toolset_editing:       bool = False,
        toolset_editing_paths:        Optional[List[str]] = None,

        enable_skill_editing:         bool = False,
        skill_editing_paths:          Optional[List[str]] = None,

        enable_image_generation:      bool = True,
        enable_image_editing:         Optional[bool] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Runs the conversational loop, resolving RAG, tiered memories, and tool calls.

        Args:
            user_message (str): The user's input message.
            personality: Optional personality object with system prompt and tools.
            branch_tip_id: Optional branch tip ID to continue from.
            tools: Optional dict of additional tools or list of tool names to enable.
            add_user_message (bool): If True, adds the user message to the discussion. Default True.
            images: Optional list of image paths/base64 for multimodal input.
            streaming_callback: Optional callable to receive events like streamed chunks.
            remove_thinking_blocks (bool): If True, strips <think>...</think> blocks from output. Default True.

            auto_activate_artefacts (bool): Automatically activate created artifacts. Default True.
            enable_inline_widgets (bool): Enable inline widget support. Default False.
            enable_notes (bool): Enable note-taking functionality. Default True.
            enable_skills (bool): Enable skill capture functionality. Default True.
            enable_forms (bool): Enable form generation functionality. Default True.
            enable_books (bool): Enable book/document generation. Default False.
            memory_manager: Optional memory manager instance for persistent memory.
            enable_artefacts (bool): Enable artifact creation and management. Default True.
            enable_memory (bool): Enable memory system (working/deep/archived). Default True.
            enable_episodic_memory (bool): Enable episodic memory saving (conversation history). Default True.
                Set to False to prevent automatic saving of conversation turns as episodic memories.
                Useful for privacy-sensitive applications or when you want manual control over memory persistence.
            enable_auto_dream (bool): Enable automatic memory dream/consolidation cycles. Default True.
            enable_deep_memory_pulling (bool): Enable automatic pulling of relevant deep memories. Default True.
            prehydrate_rag (bool): Pre-hydrate RAG context before generation. Default True.
            max_nb_rounds (Optional[int]): Maximum number of agentic reasoning rounds. Primary parameter. Defaults to 20 if None.
            max_reasoning_steps (Optional[int]): Deprecated. Backward-compatible alias for max_nb_rounds.
            enable_in_message_status (bool): Show in-message status updates. Default False.
            forward_artefact_chunks (bool): Forward artifact chunks to callback. Default False.
            fast_artefact_replicas (Optional[List[str]]): Custom fast replica messages for artifacts.
            tolerance_level (Optional[str]): Tolerance level for data tools ('strict', 'lenient'). Default 'strict'.
            allow_dynamic_tools (bool): Allow dynamic tool registration from artifacts. Default False.
            enable_data_tools (bool): Enable data manipulation tools (SQL, pandas). Default True.
            suppress_images (bool): Suppress image hydration in context. Default False.
            orchestrator_persona (bool): Run this turn as the delegation-only
                Orchestrator persona: the prompt shows a plain-language worker
                capability catalogue (no tool-call grammar), and artifact writes
                plus tool execution are structurally refused at the dispatcher.
            debug_export (bool): Enable debug export of context dumps for this turn. Default False.
            debug (bool): Enable debug mode: mounts the debug toolset with additional logging. Default False.
                Persistent per-discussion debug dumps can also be enabled by setting
                discussion._debug_mode = True externally (mirrors personality.debug_mode).
            verbose (bool): Enable verbose per-round telemetry (trace timings, token fill,
                TTFT, round bookkeeping, vision diagnostics). Independent of `debug`.
                Default False.
            enable_vlm_query (bool): Enable VLM query tool for vision fallback. Default False.
            enable_computer_use (bool): Mount the computer use desktop automation toolset
                (screenshots, click, type, key, scroll). Requires the active model to
                support vision; silently skipped when no vision capability is detected.
                Default False.
            enable_pptx_builder (bool): Mount the PPTX Builder toolset — create, edit and
                read PowerPoint (.pptx) decks via sandboxed python-pptx recipe code (no
                imports allowed in recipes). Mounted unconditionally when True; no vision
                capability required. Default False.
            enable_powerpoint (bool): Mount the PowerPoint toolset — build, edit, read
                and visually inspect .pptx/.pptm decks via sandboxed python-pptx recipe
                code. New decks are 16:9; tool_pptx_info gives template/layout
                awareness; tool_view_slides attaches up to 4 transient slide images per
                call. Default False.
            enable_word (bool): Mount the Word toolset — build, edit and read
                .docx/.docm documents via sandboxed python-docx recipe code, with
                comment/highlight/section/field helpers. Default False.
            enable_excel (bool): Mount the Excel toolset — build, edit and read
                .xlsx/.xlsm workbooks via sandboxed openpyxl recipe code. Computed
                values MUST be formulas (SUM/AVERAGE/IF/VLOOKUP...), never manual
                results. Default False.
            enable_pdf (bool): Mount the PDF toolset — read, inspect and annotate
                PDF documents. When False the toolset still auto-admits if a
                .pdf file is present in the workspace or in the discussion's
                artefacts (file-type auto-detection). Default False.
            enable_powerbi (bool): Mount the Power BI toolset — build, edit and
                read semantic models as TEXT artifacts (.bim TMSL, .tmdl, .pbip
                project). Computed values MUST be DAX measures (SUM/DIVIDE/
                CALCULATE...), never hardcoded result columns. Dependency-free
                (no COM); every write is transactional and structurally
                validated with automatic rollback. Auto-admits when a
                .pbip/.bim/.tmdl file is present. Default False.
            enable_outlook (bool): Mount the Outlook toolset — compose real
                .eml messages (plain/HTML, Cc/Bcc, workspace attachments),
                create .ics invitations and .vcf contact cards, and read .eml
                mail. Dependency-free (stdlib email + iCalendar), transactional
                and re-parsed for validation. Auto-admits when an
                .eml/.ics/.vcf file is present. Default False.
            enable_office_files (bool): Legacy umbrella flag for the office
                document family (as_is_document_tools / document_editor). Kept
                for backward compatibility; individual per-software flags
                (enable_powerpoint / enable_word / enable_excel / enable_pdf)
                are preferred and are auto-admitted by file presence. Default
                False.
            event_mode (EventMode): Event reporting mode. Default PROCESSING_TAG_MODE.
            think (Optional[bool]): Legacy flag to toggle reasoning/thinking output. If True, maps to reasoning_effort='high'. If False, disables reasoning. Default None.
            reasoning_effort (Optional[str]): Level of reasoning effort for reasoning/thinking models ('low', 'medium', 'high', 'max'). Overrides `think`. Default None.
            reasoning_summary (Optional[str]): Format of reasoning summary for thinking models ('auto', 'concise', 'detailed'). Default None.
            enable_code_execution (bool): Enable arbitrary Python code execution tool. Default False.
            python_autonomy_level (Optional[str]): Coarse sandbox autonomy for the Python
                execution toolset — the PROMPT axis. One of:
                  * "strict": the operator is asked before EVERY risky operation; a
                    supplied `python_family_permissions` may only hard-deny families, it
                    cannot silence prompts for risky/deletion/env work.
                  * "safe" (default): risky operation families are prompted, unless a
                    `python_family_permissions` entry explicitly authorizes/denies them.
                  * "full_access": the sandbox is deactivated entirely — no AST validation,
                    no restrictions, execution runs silently. Reserve for fully-trusted
                    hosts. This is the ONLY value that bypasses the device's sandbox; it
                    does not, by itself, silence per-family prompts (see below).
                Default "safe".
            python_family_permissions (Optional[Dict[str, bool]]): Fine-grained per-family
                AUTHORIZATION for the Python execution toolset — the PROMPT axis, orthogonal
                to `python_autonomy_level`. Supported keys (the canonical operation families):
                  * "network"    — sockets / requests / urllib / outbound HTTP.
                  * "process"    — subprocess / os.system / Popen and child processes.
                  * "filesystem" — reading/writing files inside the workspace.
                  * "env"        — reading or mutating environment variables.
                  * "delete"     — deleting files / directories / destructive FS ops.
                Values are booleans:
                  * True  → that family is pre-approved: matching ops run silently
                            (no prompt), even under "safe" autonomy.
                  * False → that family is hard-blocked: matching ops are refused
                            immediately with no prompt.
                Any family you OMIT falls back to the `python_autonomy_level` default
                (prompt under "strict"/"safe"). Passing an empty/None dict reverts to
                default prompting. Default None.

                Activate / deactivate example:
                    client.chat(
                        ...,
                        enable_code_execution=True,
                        python_autonomy_level="safe",
                        python_family_permissions={
                            "filesystem": True,   # allow reading/writing silently
                            "network": True,      # allow outbound HTTP silently
                            "process": False,     # BLOCK subprocess spawning outright
                            "delete": False,      # BLOCK deletions outright
                            # "env" omitted -> falls back to "safe" (prompt)
                        },
                    )
                To pre-approve everything (no prompts at all), set every family True:
                    python_family_permissions={
                        "network": True, "process": True, "filesystem": True,
                        "env": True, "delete": True,
                    }
                To disable the sandbox itself (trusted host, run anything):
                    python_autonomy_level="full_access"

                NOTE: the former `auto_approve_python` boolean has been REMOVED — it was
                only shorthand for "set every family to True". Use the all-True dict above
                or python_autonomy_level="full_access" instead.
            enable_toolset_editing (bool): Mount the `toolset_staging` toolset and admit its
                `tool_stage_*` tools (list/read/patch/rewrite/test/stage/unstage/status).
                This is the CALLABLE editing surface: the agent can inspect and modify
                LCP toolsets inside the turn. Staging only targets folder-layout toolsets
                (`<name>/TOOLS.py`); single-file toolsets are not editable. The mount is
                refused (with a diagnostic log) when no LCP tools binding is available.
                Default False.
            toolset_editing_paths (Optional[List[str]]): Additional folders explicitly
                declared as editing surfaces. Each entry is a toolset folder OR a parent
                whose immediate children are toolset folders. These paths are pushed into
                the staging toolset via `set_staging_paths(...)` AFTER the library mounts,
                so a target living OUTSIDE `workspace_path` is still a valid edit target.
                Only consulted when `enable_toolset_editing=True`. Default None.
            enable_skill_editing (bool): Mount the `skill_editor` toolset and admit its
                `tool_edit_skill_*` tools (list/activate/read/load_status/patch/rewrite/
                reload/test/status/close). This is the CALLABLE SKILL-editing surface:
                the agent can inspect, patch, and validate `SKILL.md` files inside the
                turn. The `skill_editor` toolset's auto-activation means that when the
                agent has exactly ONE editable skill candidate, its write tools operate
                on that skill WITHOUT an explicit activate call — allowing an agent to
                update a skill it already holds. A skill may protect itself against
                agent edits by declaring `SKILL_LIBRARY_READONLY: true` in its
                frontmatter or `SKILL_LIBRARY_READONLY = True` in its body; the editors
                re-check the flag at write time. Default False.
            skill_editing_paths (Optional[List[str]]): Additional folders declared as
                skill editing surfaces. Each entry is a skill folder (contains
                `SKILL.md`) or a parent whose immediate children are skill folders.
                Only consulted when `enable_skill_editing=True`. Default None.
            **kwargs: Additional generation parameters passed to the LLM binding.

        Returns:
            Dict[str, Any]: Dictionary containing:
                - user_message: The user message object
                - ai_message: The AI response message object
                - sources: List of RAG sources used
                - artefacts: List of artifacts created/modified
                - memory_report: Report of memory operations
                - dream_report: Report of dream cycle (if enabled)
                - was_cancelled: Boolean indicating if generation was cancelled
        """
        resolved_max_rounds = max_nb_rounds if max_nb_rounds is not None else max_reasoning_steps
        if resolved_max_rounds is None:
            resolved_max_rounds = 20

        # ── WORKSHOP BINDING (DISCUSSION ABOUT A TOOL OR A SKILL) ──
        # A discussion bound to a toolset or skill persists its binding in
        # `discussion_metadata["workshop_binding"]`. The binding decides WHICH
        # editor surface is mounted and WHICH folder is a valid target, so the
        # caller does not repeat `enable_*_editing` flags on every turn.
        #
        # Precedence: an EXPLICIT caller flag wins. We only fill in what the
        # caller left unset, and we always union the declared paths so a caller
        # may edit several subjects in one session.
        try:
            _workshop_kwargs = (
                self.workshop_turn_kwargs()
                if hasattr(self, "workshop_turn_kwargs")
                else {}
            )
        except Exception as _workshop_ex:  # noqa: BLE001 - binding must never break a turn
            ASCIIColors.warning(
                f"[ChatMixin] Workshop binding resolution failed (ignored): {_workshop_ex}"
            )
            _workshop_kwargs = {}

        if _workshop_kwargs:
            if _workshop_kwargs.get("enable_toolset_editing"):
                enable_toolset_editing = True
                _shop_staging = _workshop_kwargs.get("toolset_editing_paths") or []
                if _shop_staging:
                    toolset_editing_paths = list(
                        dict.fromkeys(list(toolset_editing_paths or []) + list(_shop_staging))
                    )
            if _workshop_kwargs.get("enable_skill_editing"):
                enable_skill_editing = True
                _shop_skills = _workshop_kwargs.get("skill_editing_paths") or []
                if _shop_skills:
                    skill_editing_paths = list(
                        dict.fromkeys(list(skill_editing_paths or []) + list(_shop_skills))
                    )

        # ── TOOLSET-EDITING (STAGING) PATH VALIDATION ──
        # Mirrors the `builtin_tools_activation_list` seam: strings only,
        # deduplicated, order-preserved, resolved to absolute paths so the
        # caller's relative paths resolve against the process CWD ONCE —
        # not per-round inside the staging toolset (whose CWD is the
        # workspace). Entries are stored on `self` so the mount helper (and
        # the staging module via `set_staging_paths`) can read them without
        # threading another parameter.
        _validated_staging_paths: List[str] = []
        if toolset_editing_paths:
            if not isinstance(toolset_editing_paths, (list, tuple)):
                ASCIIColors.warning(
                    "[ChatMixin] toolset_editing_paths must be a list of strings — ignored."
                )
            else:
                for _entry in toolset_editing_paths:
                    if not isinstance(_entry, str) or not _entry.strip():
                        ASCIIColors.warning(
                            f"[ChatMixin] toolset_editing_paths entry {_entry!r} is not a "
                            "non-empty string — skipped."
                        )
                        continue
                    try:
                        _resolved = str(Path(_entry.strip()).expanduser().resolve())
                    except (OSError, ValueError) as _path_ex:
                        ASCIIColors.warning(
                            f"[ChatMixin] toolset_editing_paths entry {_entry!r} could not "
                            f"be resolved ({_path_ex}) — skipped."
                        )
                        continue
                    if not Path(_resolved).is_dir():
                        ASCIIColors.warning(
                            f"[ChatMixin] toolset_editing_paths entry {_entry!r} is not a "
                            "directory — skipped."
                        )
                        continue
                    _validated_staging_paths.append(_resolved)
        object.__setattr__(
            self, "_turn_staging_paths", list(dict.fromkeys(_validated_staging_paths))
        )

        # ── SKILL-EDITING PATH VALIDATION ──
        # Mirrors `toolset_editing_paths`: strings only, deduplicated,
        # resolved once at turn start (never per-round), directory-checked,
        # stored on `self` so the skill-editor mount helper reads the same
        # list without another parameter.
        _validated_skill_paths: List[str] = []
        if skill_editing_paths:
            if not isinstance(skill_editing_paths, (list, tuple)):
                ASCIIColors.warning(
                    "[ChatMixin] skill_editing_paths must be a list of strings — ignored."
                )
            else:
                for _entry in skill_editing_paths:
                    if not isinstance(_entry, str) or not _entry.strip():
                        ASCIIColors.warning(
                            f"[ChatMixin] skill_editing_paths entry {_entry!r} is not a "
                            "non-empty string — skipped."
                        )
                        continue
                    try:
                        _resolved_skill = str(Path(_entry.strip()).expanduser().resolve())
                    except (OSError, ValueError) as _skill_path_ex:
                        ASCIIColors.warning(
                            f"[ChatMixin] skill_editing_paths entry {_entry!r} could not "
                            f"be resolved ({_skill_path_ex}) — skipped."
                        )
                        continue
                    if not Path(_resolved_skill).is_dir():
                        ASCIIColors.warning(
                            f"[ChatMixin] skill_editing_paths entry {_entry!r} is not a "
                            "directory — skipped."
                        )
                        continue
                    _validated_skill_paths.append(_resolved_skill)
        object.__setattr__(
            self, "_turn_skill_editing_paths", list(dict.fromkeys(_validated_skill_paths))
        )

        # ── BUILTIN TOOLS ACTIVATION LIST (PER-TURN, DEDUPLICATED) ──
        # Caller-supplied list of built-in native tool names to force-load when
        # no LCP binding is configured. Validated (strings only), deduplicated
        # (order-preserved), and forwarded through kwargs so both the standard
        # and orchestrator tool-resolution paths consume it.
        _validated_builtin_tools: List[str] = []
        if builtin_tools_activation_list:
            if not isinstance(builtin_tools_activation_list, (list, tuple)):
                ASCIIColors.warning(
                    "[ChatMixin] builtin_tools_activation_list must be a list of strings — ignored."
                )
            else:
                for _entry in builtin_tools_activation_list:
                    if isinstance(_entry, str) and _entry.strip():
                        _validated_builtin_tools.append(_entry.strip())
                    else:
                        ASCIIColors.warning(
                            f"[ChatMixin] builtin_tools_activation_list entry {_entry!r} "
                            "is not a non-empty string — skipped."
                        )
        kwargs["builtin_tools_activation_list"] = list(dict.fromkeys(_validated_builtin_tools))

        is_infinite_rounds = resolved_max_rounds <= 0 or resolved_max_rounds == float("inf")
        if is_infinite_rounds:
            ASCIIColors.warning(
                "[ChatMixin] ⚠️ WARNING: Infinite reasoning rounds enabled (max_rounds <= 0). "
                "The loop will continue running until <done/> is emitted or cancelled by user."
            )

        callback = streaming_callback
        debug_enabled = bool(debug_export) or bool(getattr(self, "_debug_mode", False))

        # ── 🤫 VERBOSE TELEMETRY GATE ──
        # Telemetry (trace timings, token fill, TTFT, round bookkeeping, vision
        # diagnostics) is controlled by the dedicated `verbose` flag — NOT by
        # `debug`. `debug` mounts the debug toolset and logs the tool registry;
        # `verbose` controls per-round telemetry noise. The CLI stays clean
        # unless verbose=True.
        global _DEBUG_VERBOSE
        _DEBUG_VERBOSE = bool(verbose)
        object.__setattr__(self, "_debug_verbose", bool(verbose))

        # Store tolerance level on active discussion for downstream execution tools (like execute_python_data_query)
        if not hasattr(self, "tolerance_level") or tolerance_level:
            object.__setattr__(self, "tolerance_level", tolerance_level or "strict")

        # 🛡️ SECURITY: Store the dynamic tool execution flag.
        # If False, the ArtefactManager will NOT register type="tool" artefacts as executable LCP tools.
        object.__setattr__(self, "allow_dynamic_tools", allow_dynamic_tools)
        object.__setattr__(self, "remove_thinking_blocks", remove_thinking_blocks)
        object.__setattr__(self, "_orchestrator_mode", orchestrator_mode)
        object.__setattr__(self, "compact_workspace_tree", bool(compact_workspace_tree))

        # 🛡️ SECURITY: Store the arbitrary code execution flag.
        object.__setattr__(self, "enable_code_execution", enable_code_execution)

        # Initialize list to collect all created/modified artifacts during this turn safely
        object.__setattr__(self, "_affected_artefacts_this_turn", [])
        # Deferred artifact-card rendering anchors. `_sync_tool_artifacts`
        # detects files created/modified by tools and must show an artifact
        # card in the transcript — but it runs SYNCHRONOUSLY while the tool's
        # <processing type="tool"> block is still being written into
        # ai_msg.content. Appending the `<lollms_artifact .../>` anchor there
        # (the historical behaviour) embedded it INSIDE the processing block,
        # so the client rendered it as if it were a tool call. Instead we
        # buffer the anchor here and flush it AFTER the processing block is
        # closed (see `_flush_pending_artifact_card_tags`), so it renders as a
        # proper artifact card at the message tail.
        object.__setattr__(self, "_pending_artifact_card_tags", [])


        # 🛡️ CRITICAL FIX: Preserve pre-turn cancellation signal.
        # If cancel_generation() was called BEFORE chat(), we must observe it.
        # We capture the state, then reset the flag. The loop will check the captured state.
        _was_pre_cancelled = self.is_generation_cancelled()
        self.reset_cancel_state()
        if _was_pre_cancelled:
            object.__setattr__(self, '_cancel_flag', True)

        self.scratchpad = ""
        temperature = kwargs.get("temperature")

        # ── 🔥 WARM-UP NARRATION (pre-first-token progress) ──
        # Every stage below narrates itself through the active event mode so a
        # host app can replace a static "waiting for server" spinner with real
        # stage labels while the turn is being prepared.
        _warmup_t0 = time.perf_counter()
        _warmup_round_id: Optional[int] = None

        def _warmup(stage: str, status: str = "start", detail: str = "", progress: Optional[float] = None) -> None:
            """Emits a warm-up stage through the active event mode (no-op in SILENT)."""
            _emit_warmup(
                callback,
                event_mode,
                stage=stage,
                status=status,
                detail=detail,
                round_id=_warmup_round_id,
                progress=progress,
                elapsed_s=time.perf_counter() - _warmup_t0,
            )

        _warmup("memory", "start")

        # ── 1. Safe SQLite Memory Ingestion (CONDITIONAL) ──
        # Memory Scoping: If personality has its own memory_manager (Independent Life), use it.
        # Otherwise, fallback to the Discussion's memory_manager (System-Managed Life).
        # CRITICAL: Only initialize memory manager if enable_memory is True
        _mm = None
        if enable_memory:
            if personality and hasattr(personality, "memory_manager") and personality.memory_manager:
                _mm = personality.memory_manager
            elif hasattr(self, "_get_memory_manager"):
                _mm = self._get_memory_manager(memory_manager)
            elif memory_manager is not None:
                _mm = memory_manager
            elif hasattr(self, "memory_manager"):
                _mm = self.memory_manager

        _client = getattr(self, "lollmsClient", None)
        _counter = _client.count_tokens if _client and hasattr(_client, "count_tokens") else None

        # Track the current user query (used by tiered memory helpers).
        try:
            object.__setattr__(self, '_current_user_query', user_message or '')
        except Exception:
            pass

        # HYDRATE-ONCE: memory is hydrated from the FIRST user prompt of the
        # discussion and then frozen. Later turns do NOT auto-search memory —
        # the LLM decides what to recall via <mem_search> / memory tools.
        if enable_memory and user_message and not getattr(self, '_memory_hydrated', False):
            try:
                if hasattr(self, 'hydrate_memory_once'):
                    self.hydrate_memory_once(user_message, _mm)
                elif _mm is not None and enable_deep_memory_pulling:
                    _mm.auto_pull_deep_memories(user_message)
            except Exception as ex:
                trace_exception(ex)

        # ── 🧠 DELTA MEMORY HYDRATION (per-turn, relevance-gated) ──────────
        # Anything that becomes relevant ONLY on this turn (a later mention of
        # a topic) is fetched here and attached to the LAST USER MESSAGE (the
        # message sent to the LLM — see below), never to the system prompt.
        # Already-hydrated ids are tracked so a fact is never repeated.
        if enable_memory and user_message and hasattr(self, 'hydrate_memory_delta'):
            try:
                _delta_block = self.hydrate_memory_delta(user_message)
                if _delta_block:
                    user_message = (
                        f"{user_message}\n\n"
                        f"[MEMORY — memories relevant to THIS message, loaded now]\n"
                        f"{_delta_block}\n"
                    )
            except Exception as _dh_ex:
                trace_exception(_dh_ex)

        # Only perform memory operations if memory is enabled AND manager exists
        if enable_memory and _mm:
            try:
                _mm.apply_decay()
            except Exception:
                pass

            try:
                _mm.enforce_budget(token_counter=_counter)
            except Exception as ex:
                trace_exception(ex)

        _warmup("memory", "done")

        # ── 2. Add or Retrieve User Message ──
        user_msg = None
        if add_user_message:
            if hasattr(self, "add_message"):
                user_msg = self.add_message(
                    sender=kwargs.get("user_name", "user"),
                    sender_type="user",
                    content=user_message,
                    images=images,
                    **kwargs,
                )
            else:
                user_msg = SimpleNamespace(
                    id=str(uuid.uuid4()),
                    sender=kwargs.get("user_name", "user"),
                    sender_type="user",
                    content=user_message,
                    images=images or [],
                    get_active_images=lambda: images or [],
                    metadata={}
                )
        else:
            if hasattr(self, "_message_index") and self.active_branch_id in self._message_index:
                user_msg = LollmsMessage(self, self._message_index[self.active_branch_id])
                images = user_msg.get_active_images()
                user_message = user_msg.content
            elif hasattr(self, "active_branch_id") and self.active_branch_id:
                user_msg = SimpleNamespace(
                    id=self.active_branch_id,
                    sender="user",
                    sender_type="user",
                    content=user_message,
                    images=images or [],
                    get_active_images=lambda: images or [],
                    metadata={}
                )
            else:
                user_msg = SimpleNamespace(
                    id=str(uuid.uuid4()),
                    sender="user",
                    sender_type="user",
                    content=user_message,
                    images=images or [],
                    get_active_images=lambda: images or [],
                    metadata={}
                )

        # ── 3. Build Dynamic System Prompt ──
        sys_prompt = (personality.system_prompt if personality else None) or self.system_prompt or ""

        # Inject Skills Context (Progressive Enhancement)
        if personality and hasattr(personality, "skills_manager") and personality.skills_manager:
            if not getattr(personality, "_skills_context_injected", False):
                skills_ctx = personality.skills_manager.build_context()
                if skills_ctx:
                    sys_prompt += "\n" + skills_ctx
                    object.__setattr__(personality, "_skills_context_injected", True)
            else:
                skills_ctx = personality.skills_manager.build_context()
                if skills_ctx and skills_ctx not in sys_prompt:
                    sys_prompt += "\n" + skills_ctx

        # ── 🧹 CORE RULES (ALWAYS ACTIVE) ──
        # These are fundamental behavioral rules that apply regardless of feature flags
        core_rules = (
            "\n=== SANDBOX OPACITY REQUIREMENT (CRITICAL) ===\n"
            "1. NEVER reference, print, or embed absolute host paths (C:\\..., /home/..., /Users/...) in code, "
            "tool parameters, artifacts, or answers. The workspace root is '.' — always use relative paths.\n"
            "2. NEVER call sys.path.insert with a physical disk location. Import workspace siblings directly "
            "(e.g. 'from ontology import server').\n"
            "3. When executing scripts, assume the CWD IS the workspace. Reference files as './filename.ext'.\n"
            "4. If an error trace reveals a host path, treat it as redacted ('<host-path>') — do not attempt to "
            "reconstruct or print it.\n\n"
            "\n=== VERACITY & ATTRIBUTION REQUIREMENTS ===\n"
            "Cite retrieved sources as [1],[2]... "
            "Never fabricate facts. Say 'I don't know' when uncertain.\n"
            "\n=== CODE & STRUCTURED FORMATTING RULES (MANDATORY) ===\n"
            "ALWAYS wrap any code, scripts, configurations, or structured formats "
            "(such as HTML, CSS, Python, SQL, XML, JSON, YAML, etc.) inside standard "
            "markdown code blocks specifying the correct language identifier, e.g.:\n"
            "```python\n"
            "# python code here\n"
            "```\n"
            "Never output raw code or markup directly in conversational text without these code blocks.\n"
            "\n=== UNICODE & CHARACTER HYGIENE ===\n"
            "1. **NO INVISIBLE CHARACTERS**: NEVER output zero-width spaces (U+200B), directional marks, or other invisible Unicode characters in your response.\n"
            "2. **CLEAN XML TAGS**: When emitting functional tags, use only standard ASCII characters. Do NOT use special Unicode characters as delimiters or separators.\n"
            "3. **STANDARD PIPE CHARACTER**: If you need to use a pipe character, use the standard ASCII pipe `|` (U+007C), not any Unicode variant.\n"
        )

        # ── 🎨 FEATURE-SPECIFIC INSTRUCTIONS ──
        extra_instructions = ""
        user_msg_lower = user_message.lower()

        # Artifact Instructions (only if artifacts are enabled)
        if enable_artefacts and not orchestrator_persona:
            extra_instructions += self._build_artefact_instructions()

            # Sub-feature instructions (only if their parent feature is enabled)
            if enable_inline_widgets:
                extra_instructions += self._build_inline_widget_instructions()
            if enable_notes:
                extra_instructions += self._build_note_instructions()
            if enable_skills:
                extra_instructions += self._build_skill_instructions()
            if enable_forms and any(kw in user_msg_lower for kw in ("form", "formulaire", "survey", "questionnaire")):
                extra_instructions += self._build_form_instructions()
            if enable_books and any(kw in user_msg_lower for kw in ("book", "tome", "novel", "chapitre")):
                extra_instructions += self._build_book_instructions()

            # Handle instructions (only if artifacts are enabled)
            branch_msgs_now = self.get_branch(user_msg.id)
            handle_instructions = _build_handle_instructions(branch_msgs_now)
            if handle_instructions:
                extra_instructions += handle_instructions

        # Memory Instructions (only if memory is enabled AND memory manager exists)
        if enable_memory and _mm:
            extra_instructions += _mm.build_system_instructions()

        # Dynamic Reasoning Effort Instructions
        if dynamic_effort:
            extra_instructions += self._build_dynamic_effort_instructions()

        # Vision Capability Instructions (only when the active model profile is vision-capable)
        _turn_has_vision = False
        if not suppress_images and self.lollmsClient and hasattr(self.lollmsClient, "has_vision_capability"):
            try:
                _turn_has_vision = bool(self.lollmsClient.has_vision_capability())
            except Exception:
                _turn_has_vision = False

        if _turn_has_vision and enable_artefacts and not orchestrator_persona:
            extra_instructions += (
                "\n=== VISION CAPABILITY PROTOCOL ===\n"
                "Your active model has NATIVE VISION: image pixels are transmitted to you as actual images "
                "attached to this conversation — never as text.\n"
                "1. Image files marked [C] in the Workspace Directory Tree already have their REAL pixels "
                "attached to your context. Look at them directly. Do NOT call tool_read_file, grep, or any "
                "text tool on an image you can already see.\n"
                "2. To view any other image file in the workspace tree ([U] or locked), emit "
                "`<unlock_file>filename.ext</unlock_file>`: the system will attach its real pixels to your "
                "next round. Then answer the user's question about it.\n"
                "3. Never re-unlock an image that is already visible, never output base64 data, and never "
                "attempt to read image binaries as text.\n"
                "=== END VISION CAPABILITY PROTOCOL ===\n"
            )

        # ── 🖼️ MEDIA GENERATION DOCTRINE (IMAGE / MUSIC / SPEECH / VIDEO) ──
        # `<generate_image>` / `<edit_image>` are TAG capabilities, NOT tools.
        # This block is the ONLY place the model learns that grammar. Without it
        # the prompt advertises no image capability at all, so the model invents
        # a phantom tool call (`generate_image`, `tool_generate_image`, ...) which
        # the dispatcher rejects — the exact "I activated image generation but the
        # model sees no tool for it" symptom.
        #
        # `_build_media_generation_instructions()` is the single media-doctrine
        # seam: it appends the image block plus the music/speech/video tails, and
        # EVERY block self-gates on its own capability probe (`tti`/`ttm`/`tts`/
        # `ttv`), so a host with no media binding receives nothing at all.
        # `enable_image_editing` defaults to None and means "follow generation".
        _image_capability_active = bool(enable_image_generation) or bool(
            enable_image_editing if enable_image_editing is not None
            else enable_image_generation
        )
        if not orchestrator_persona:
            if _image_capability_active:
                extra_instructions += self._build_media_generation_instructions()
            else:
                # Image flags are off, but music/speech/video are INDEPENDENT
                # capabilities: keep advertising them when their bindings exist.
                extra_instructions += (
                    self._build_music_generation_instructions()
                    + self._build_speech_generation_instructions()
                    + self._build_video_generation_instructions()
                )

        # Combine core sections (feature rules will be added later after active_tools is built)
        full_system_prompt = sys_prompt + "\n" + core_rules + "\n" + extra_instructions
        # Everything appended to `extra_instructions` AFTER this point (office /
        # toolset-editing / skill-editing doctrine, which needs the mount
        # outcomes) is spliced in again just before the prompt is finalised —
        # see the delta merge below. Without it those blocks were written to a
        # string that had already been consumed by `full_system_prompt`.
        _extra_instructions_spliced_len = len(extra_instructions)

        # ── 4. RAG & Web Search Pre-Hydration ──
        collected_sources: List[Dict[str, Any]] = []
        rag_context = ""

        if prehydrate_rag:
            _warmup("rag", "start")
            rag_sources_raw: List[Dict[str, Any]] = []
            if personality and hasattr(personality, "has_data") and personality.has_data:
                try:
                    rag_res = personality.query_data(user_message)
                    if rag_res and rag_res.get("success") and rag_res.get("sources"):
                        rag_sources_raw = rag_res.get("sources", [])
                except Exception as e:
                    trace_exception(e)
            elif self.lollmsClient and (getattr(self.lollmsClient, "rag", None) is not None or bool(getattr(self.lollmsClient, "rag_model_profiles_registry", None))):
                try:
                    client_rag_res = self.lollmsClient.query_rag(user_message)
                    if client_rag_res:
                        rag_sources_raw = client_rag_res if isinstance(client_rag_res, list) else client_rag_res.get("sources", [])
                except Exception as e:
                    trace_exception(e)

            if rag_sources_raw:
                sources_text = []
                _MAX_RAG_CHARS = 50000
                current_rag_chars = 0
                for src in rag_sources_raw:
                    title = src.get("title") or src.get("source") or "Document"
                    ds_label = f" [{src.get('datasource_name')}]" if src.get('datasource_name') else ""
                    score_val = src.get("score")
                    score_str = f" (Score: {score_val:.2f})" if isinstance(score_val, (int, float)) and score_val <= 1.0 else (f" (Score: {score_val})" if score_val is not None else "")

                    src_idx = len(collected_sources) + 1
                    raw_snippet = src.get("snippet") or (src.get("content", "")[:300] if src.get("content") else "")
                    src_entry = {
                        "id": src_idx,
                        "index": src_idx,
                        "title": title,
                        "source": src.get("source") or title,
                        "url": src.get("url") or src.get("link") or src.get("file_path") or "",
                        "snippet": str(raw_snippet)[:500],
                        "score": score_val,
                        "type": "rag",
                        "datasource_name": src.get("datasource_name", "")
                    }
                    collected_sources.append(src_entry)

                    chunk_text = f"--- Source [{src_idx}] {title}{ds_label}{score_str} ---\n{src.get('content')}"
                    if current_rag_chars + len(chunk_text) > _MAX_RAG_CHARS:
                        sources_text.append(f"... [Remaining RAG context truncated at {_MAX_RAG_CHARS} chars to prevent context bloat]")
                        break
                    sources_text.append(chunk_text)
                    current_rag_chars += len(chunk_text)
                if sources_text:
                    rag_context = "\n=== RETRIEVED RAG CONTEXT ===\n" + "\n\n".join(sources_text) + "\n=== END RAG CONTEXT ===\n"

            _warmup("rag", "done", detail=(f"({len(rag_sources_raw)} source(s))" if rag_sources_raw else ""))

        if rag_context:
            full_system_prompt += "\n" + rag_context

        # ── Web Search Pre-Hydration ──
        enable_web_search = bool(
            web_search
            or internet_search
            or kwargs.get("web_search")
            or kwargs.get("internet_search")
            or kwargs.get("enable_web_search")
            or kwargs.get("enable_internet_search")
        )
        if enable_web_search and hasattr(self, "internet_search"):
            _warmup("web_search", "start")
            try:
                web_hits = self.internet_search(user_message, nb_results=5)
                if web_hits:
                    web_lines = [f"=== RETRIEVED WEB SEARCH CONTEXT ==="]
                    for h in web_hits:
                        w_idx = len(collected_sources) + 1
                        w_url = h.get("url") or h.get("link") or ""
                        w_snippet = h.get("snippet") or (h.get("content", "")[:300] if h.get("content") else "")
                        w_entry = {
                            "id": w_idx,
                            "index": w_idx,
                            "title": h.get("title", "Web Page"),
                            "source": h.get("source") or w_url,
                            "url": w_url,
                            "link": w_url,
                            "snippet": str(w_snippet)[:500],
                            "type": "web"
                        }
                        collected_sources.append(w_entry)
                        web_lines.append(f"--- Source [{w_idx}] {w_entry['title']} ({w_url}) ---")
                        web_lines.append(f"{w_entry['snippet']}\n")
                    web_lines.append("=== END WEB SEARCH CONTEXT ===\n")
                    full_system_prompt += "\n" + "\n".join(web_lines)
            except Exception as web_ex:
                ASCIIColors.warning(f"[ChatMixin] Web search pre-hydration failed: {web_ex}")
            _warmup("web_search", "done")

        if personality and hasattr(personality, "build_rag_system_block"):
            rag_sys_block = personality.build_rag_system_block()
            if rag_sys_block:
                full_system_prompt += "\n" + rag_sys_block

        # ── 5. Active Artifacts & Memories Injection (CONDITIONAL) ──
        _warmup("context", "start")
        # Only inject artifact context if artifacts are enabled
        if enable_artefacts:
            # ── 🌳 COMPACT WORKSPACE TREE GATE ──
            # When `compact_workspace_tree` is active, the artifact manager is
            # asked to suppress the inline tree (it may also do so itself if it
            # reads the attribute from the discussion). We complement the
            # suppression with a hard post-strip on the produced zone, so the
            # flag is honoured even on artifact managers that predate the
            # feature. The tree stays reachable via tool_show_workspace_tree().
            _compact_tree = bool(getattr(self, "compact_workspace_tree", False))
            try:
                object.__setattr__(self.artefacts, "compact_workspace_tree", _compact_tree)
            except Exception:
                pass
            artefacts_zone = self.artefacts.build_artefacts_context_zone()
            if _compact_tree and artefacts_zone:
                # Defense-in-depth: strip any residual inlined workspace tree
                # marker blocks produced by managers that ignored the flag.
                artefacts_zone = re.sub(
                    r'=== WORKSPACE TREE ===.*?=== END WORKSPACE TREE ===',
                    '',
                    artefacts_zone,
                    flags=re.DOTALL,
                )
                # Strip a common alternate marker form (short tree header used
                # inside artifact zones by some managers).
                artefacts_zone = re.sub(
                    r'=== (?:WORKSPACE|DIRECTORY) TREE[\s\S]*?=== END (?:WORKSPACE|DIRECTORY) TREE ===',
                    '',
                    artefacts_zone,
                    flags=re.DOTALL,
                ).strip()

                _ws_root = Path(self.workspace_data_path) if getattr(self, "workspace_data_path", None) else None
                _top_count = 0
                if _ws_root is not None and _ws_root.exists():
                    try:
                        _top_count = sum(1 for _ in _ws_root.iterdir())
                    except Exception:
                        _top_count = 0
                compact_stub = (
                    "\n=== WORKSPACE (COMPACT TREE) ===\n"
                    f"Root: ./ ({_top_count} top-level items). The recursive tree is NOT inlined in this session "
                    "to preserve context budget (large project / git presence).\n"
                    "Use the `tool_show_workspace_tree(folder='', depth=2, max_items=40)` tool to inspect any folder on demand. "
                    "The tool accepts a relative folder path, a depth (1-6), and per-directory item cap (5-200).\n"
                    "=== END WORKSPACE (COMPACT TREE) ===\n"
                )
                if artefacts_zone:
                    full_system_prompt += "\n=== ACTIVE ARTIFACTS ===\n" + artefacts_zone + "\n" + compact_stub
                else:
                    full_system_prompt += compact_stub
            elif artefacts_zone:
                full_system_prompt += "\n=== ACTIVE ARTIFACTS ===\n" + artefacts_zone + "\n"

        # ── 🧪 BOUND WORKSHOP SUBJECT (TOOL / SKILL) ──
        # A discussion bound to a toolset or skill injects that subject's CURRENT
        # on-disk source here, re-read every round. Unlike the staged-toolset
        # region (which lives in the personality prompt builder), this path works
        # for a plain LollmsDiscussion with no personality attached — which is
        # exactly the "create a discussion about a tool/skill" case.
        #
        # Rendered AFTER the artefacts zone so the subject's source is the last
        # thing the model reads before the tool doctrine, and OUTSIDE the
        # `enable_artefacts` gate so a read-only workshop still sees its subject.
        #
        # Renders BOTH workshop regions: the bound subject (toolset or skill) and
        # the workspace-local project skills. `apply_workshop_prompt_regions`
        # strips any previously rendered copy first, so re-rendering is
        # idempotent — the same call is reused at the round head to pick up
        # mid-turn edits.
        if hasattr(self, "apply_workshop_prompt_regions"):
            try:
                full_system_prompt = self.apply_workshop_prompt_regions(full_system_prompt)
            except Exception as _workshop_prompt_ex:  # noqa: BLE001 - never break a turn
                ASCIIColors.warning(
                    f"[ChatMixin] Workshop prompt region failed (ignored): {_workshop_prompt_ex}"
                )

        # Only inject memory context if memory is enabled AND memory manager exists
        if enable_memory and _mm:
            mem_block = self._build_memory_context_block(_mm, token_counter=_counter)
            if mem_block:
                full_system_prompt += "\n=== ACTIVE MEMORIES ===\n" + mem_block + "\n"

        # ── 6. Data Zones Ingestion ──
        data_zones = []
        udz = (self.user_data_zone or "").strip()
        if udz:
            data_zones.append(f"=== USER DATA ===\n{udz}\n=== END USER DATA ===")
        ddz = (self.discussion_data_zone or "").strip()
        if ddz:
            data_zones.append(f"=== DISCUSSION DATA ===\n{ddz}\n=== END DISCUSSION DATA ===")
        pdz = (self.personality_data_zone or "").strip()
        if pdz:
            data_zones.append(f"=== PERSONALITY DATA ===\n{pdz}\n=== END PERSONALITY DATA ===")

        if data_zones:
            full_system_prompt += "\n" + "\n\n".join(data_zones)

        _warmup("context", "done")
        _warmup("tools", "start")
        active_tools = self._resolve_active_tools(
            personality=personality,
            tools=tools,
            enable_data_tools=enable_data_tools,
            enable_code_execution=enable_code_execution,
            debug=debug,
            user_message=user_message,
            suppress_images=suppress_images,
            images=images,
            orchestrator_mode=orchestrator_mode,
            orchestrator_persona=orchestrator_persona,
            shell_autonomy_level=shell_autonomy_level,
            python_autonomy_level=python_autonomy_level,
            python_family_permissions=python_family_permissions,
            confirm_handler=confirm_handler,
            enable_computer_use=enable_computer_use,
            enable_powerpoint=enable_powerpoint,
            enable_word=enable_word,
            enable_excel=enable_excel,
            enable_pdf=enable_pdf,
            enable_office_files=enable_office_files,
            enable_powerbi=enable_powerbi,
            enable_outlook=enable_outlook,
            enable_image_generation=enable_image_generation,
            enable_image_editing=enable_image_editing,
            **kwargs,
        )

        if personality and hasattr(personality, "tools") and _is_tool_binding(personality.tools) and not orchestrator_persona:
            try:
                pers_tools = personality.tools.to_chat_tool_specs(discussion_instance=self, lollms_client_instance=self.lollmsClient)
                active_tools.update(pers_tools)
                if pers_tools:
                    ASCIIColors.success(
                        f"[ChatMixin] Personality binding '{getattr(personality.tools, 'binding_name', '?')}' "
                        f"registered {len(pers_tools)} tool(s): {list(pers_tools.keys())}"
                    )
                else:
                    raw_disc = personality.tools.discover_tools() if hasattr(personality.tools, "discover_tools") else []
                    _binding_name = getattr(personality.tools, 'binding_name', '?')
                    if _binding_name and str(_binding_name).lower() == "null":
                        ASCIIColors.debug(
                            "[ChatMixin] Personality is the null binding — no personality-derived tools expected."
                        )
                    else:
                        ASCIIColors.warning(
                            f"[ChatMixin] Personality binding '{_binding_name}' "
                            f"yielded 0 chat tool specs (discovered_tools count: {len(raw_disc)})."
                        )
            except Exception as ex:
                ASCIIColors.error(f"[ChatMixin] Personality tool binding failed to produce specs: {ex}")
                trace_exception(ex)
        elif personality and hasattr(personality, "tools") and isinstance(personality.tools, dict) and not orchestrator_persona:
            active_tools.update(personality.tools)

        # Explicit user-supplied tools are ALREADY resolved inside
        # `_resolve_active_tools()` (single source of truth). A former duplicate
        # `_resolve_mixed_tools_list(tools)` call lived here and re-mounted every
        # explicit `.py` tool path on every prompt — the root cause of the double
        # "Mounted library '<x>' from explicit tool path" log line and the bulk
        # of the pre-prompt latency. Do NOT reintroduce a second resolver call
        # here: if the resolver ever migrates, update `_resolve_active_tools`.
        lcp_binding = getattr(self.lollmsClient, "tools", None)

        if debug and lcp_binding and hasattr(lcp_binding, "mount_tool_library"):
            lcp_binding.mount_tool_library("debug_toolset")
            try:
                lcp_tools = lcp_binding.to_chat_tool_specs(discussion_instance=self, lollms_client_instance=self.lollmsClient)
                for t_name, t_spec in lcp_tools.items():
                    if t_name == "tool_dump_context":
                        active_tools[t_name] = t_spec
            except Exception as ex:
                trace_exception(ex)

        # ── 5b. Mount Workspace Tools When Compact Tree Is Active ──
        # `compact_workspace_tree=True` implies the LLM must reach the tree on
        # demand. That requires `tool_show_workspace_tree` to be callable, so
        # the `workspace_tools` library MUST be mounted for this turn — even
        # when `enable_workspace_tools` (the read/write/grep family) is off.
        # We mount the full library because the LLM may also need to inspect
        # files once it sees the tree.
        if getattr(self, "compact_workspace_tree", False) and lcp_binding and hasattr(lcp_binding, "mount_tool_library"):
            try:
                lcp_binding.mount_tool_library_if_absent("workspace_tools")
                lcp_tools = lcp_binding.to_chat_tool_specs(
                    discussion_instance=self,
                    lollms_client_instance=self.lollmsClient,
                )
                _workspace_admitted = 0
                for t_name, t_spec in lcp_tools.items():
                    if t_name in (
                        "tool_show_workspace_tree",
                        "tool_list_files",
                        "tool_find_files",
                        "tool_grep_files",
                        "tool_read_file",
                        "tool_read_lines",
                        "tool_read_chars",
                        "tool_grep_file",
                    ) and t_name not in active_tools:
                        active_tools[t_name] = t_spec
                        _workspace_admitted += 1
                if _workspace_admitted:
                    ASCIIColors.info(
                        f"[ChatMixin] compact_workspace_tree=True — mounted "
                        f"'workspace_tools' and admitted {_workspace_admitted} on-demand "
                        f"workspace inspection tool(s)."
                    )
                else:
                    _all_ws_specs = lcp_binding.to_chat_tool_specs(
                        discussion_instance=self,
                        lollms_client_instance=self.lollmsClient,
                    )
                    if "tool_show_workspace_tree" not in _all_ws_specs:
                        ASCIIColors.error(
                            "[ChatMixin] compact_workspace_tree=True but 'tool_show_workspace_tree' "
                            "is not available — check that the 'workspace_tools' LCP library is "
                            "discoverable. The model will be told to call a tool that does not exist."
                        )
            except Exception as _ws_mount_ex:
                trace_exception(_ws_mount_ex)
                ASCIIColors.warning(
                    f"[ChatMixin] Failed to mount workspace tools for compact tree mode: {_ws_mount_ex}"
                )
        elif getattr(self, "compact_workspace_tree", False):
            ASCIIColors.warning(
                "[ChatMixin] compact_workspace_tree=True but no LCP binding is available — "
                "the model will be told to call tool_show_workspace_tree, which cannot be mounted."
            )

        # ── 6. Mount VLM Query Tool (Conditional Fallback) ──
        # `_active_llm_has_vision` is now a class-level method.
        if enable_vlm_query and lcp_binding and hasattr(lcp_binding, "mount_tool_library"):
            if not self._active_llm_has_vision():
                has_vlm_fallback = any(
                    getattr(b, "vision_enabled", False)
                    for b in getattr(self.lollmsClient, "llms", {}).values()
                )
                if has_vlm_fallback:
                    lcp_binding.mount_tool_library("vlm_query")
                    try:
                        lcp_tools = lcp_binding.to_chat_tool_specs(discussion_instance=self, lollms_client_instance=self.lollmsClient)
                        for t_name, t_spec in lcp_tools.items():
                            if t_name == "tool_vlm_query":
                                active_tools[t_name] = t_spec
                    except Exception as ex:
                        trace_exception(ex)

        # ── 6. Mount Computer Use Toolset (Vision-Gated) ──
        # Desktop automation (screenshot → act → verify) is only coherent when
        # the ACTIVE model can see the screenshots it takes: the visual
        # grounding loop depends on a vision-capable binding. The user flag is
        # an explicit opt-in; the vision check is a hard structural gate.
        _computer_use_tool_names = (
            "tool_computer_desktop_info",
            "tool_computer_screenshot",
            "tool_computer_click",
            "tool_computer_move_cursor",
            "tool_computer_mouse_down",
            "tool_computer_mouse_up",
            "tool_computer_drag",
            "tool_computer_type",
            "tool_computer_key",
            "tool_computer_scroll",
            "tool_computer_wait",
            "tool_computer_cursor_position",
        )

        # ── 7. Mount Office Toolsets (Unconditional, Per-Software) ──
        # Office file building (.pptx/.docx/.xlsx) is a text-only workflow
        # (recipe code in → markdown inventory out): no vision capability is
        # required, so mounts are unconditional when their flag is set.
        # Each flag mounts exactly one library and admits ONLY its own tool
        # family (per-flag isolation). The legacy flag mounts the monolithic
        # office_files_builder unchanged (backward-compat path). When both a
        # per-software flag and the legacy flag are set, per-library mounting
        # selects the winner and the later mount wins (identical tool names
        # are deduplicated by the LCP registry).
        # ── OFFICE MOUNT DIAGNOSTICS (UNCONDITIONAL INIT) ──
        # Always defined before any loop consumer reads it: the empty-response
        # terminator references this list unconditionally, and a skip-path
        # (no office flags set) must never produce a NameError that silently
        # kills the turn with zero diagnostics.
        _refused_office_libs: List[str] = []

        _office_mount_requests = []
        if enable_powerpoint:
            _office_mount_requests.append(("powerpoint_tools", _OFFICE_PPTX_TOOL_NAMES))
        if enable_word:
            _office_mount_requests.append(("word_tools", _OFFICE_WORD_TOOL_NAMES))
        if enable_excel:
            _office_mount_requests.append(("excel_tools", _OFFICE_XLSX_TOOL_NAMES))
        if enable_powerbi:
            _office_mount_requests.append(("powerbi_tools", _OFFICE_POWERBI_TOOL_NAMES))
        if enable_outlook:
            _office_mount_requests.append(("outlook_tools", _OFFICE_OUTLOOK_TOOL_NAMES))
        # Image editing toolset: opt-in via enable_image_editing (falls back to
        # enable_image_generation when the caller left it as None). The library
        # declares no load-flag so once mounted its tool_edit_image is exposed.
        _image_editing_active = enable_image_editing
        if _image_editing_active is None:
            _image_editing_active = bool(enable_image_generation)
        if _image_editing_active:
            _office_mount_requests.append(("image_editing_tools", _IMAGE_EDITING_TOOL_NAMES))
        if not _office_mount_requests and (lcp_binding and hasattr(lcp_binding, "set_session_flags")):
            # No office flags set: clear any stale office-family session flags
            # so the fail-closed gate stays closed for this turn.
            lcp_binding.set_session_flags({})

        _office_mount_outcomes: Dict[str, List[str]] = {}
        # ── ON-DEMAND LCP BOOTSTRAP (FLAG-HONORING CONTRACT) ──
        # When the calling app activated office flags, the office toolsets MUST
        # be loaded. If the client has no tools binding, bootstrap a default
        # in-process LCPBinding (mirrors the LollmsPersonality precedent).
        if _office_mount_requests and (
            lcp_binding is None or not hasattr(lcp_binding, "mount_tool_library")
        ):
            try:
                from lollms_client.tools_bindings.lcp import LCPBinding
                # LCPBinding defaults tools_folder_path to the packaged
                # default_tools folder — no path arithmetic needed.
                _boot_binding = LCPBinding()
                if _is_tool_binding(_boot_binding):
                    lcp_binding = _boot_binding
                    try:
                        if (
                            hasattr(self.lollmsClient, "tools")
                            and not hasattr(self.lollmsClient.tools, "_mock_return_value")
                        ):
                            self.lollmsClient.tools = lcp_binding
                    except Exception:
                        pass  # persisting on the client is best-effort only
                    # ── FAIL-CLOSED GATE UNLOCK ──
                    # The fresh binding has empty session_flags: the office-family
                    # gate would refuse every mount ("produced 0 tool specs").
                    # Deliver the active office flags NOW so the mount loop below
                    # actually succeeds.
                    if hasattr(lcp_binding, "set_session_flags"):
                        lcp_binding.set_session_flags({
                            "enable_powerpoint": enable_powerpoint,
                            "enable_word": enable_word,
                            "enable_excel": enable_excel,
                            "enable_pdf": enable_pdf,
                            "enable_powerbi": enable_powerbi,
                            "enable_outlook": enable_outlook,
                            "enable_image_editing": bool(_image_editing_active),
                        })
                    ASCIIColors.info(
                        "[ChatMixin] Bootstrapped default LCPBinding on demand because "
                        "office tool flags are active (session flags delivered)."
                    )
            except Exception as _e:
                ASCIIColors.warning(
                    f"[ChatMixin] On-demand LCPBinding bootstrap failed: {_e} — "
                    "office toolsets will not be mounted."
                )
        _lcp_available = lcp_binding is not None and hasattr(lcp_binding, "mount_tool_library")
        # ── SESSION-FLAG DELIVERY (IDEMPOTENT) ──
        # The office-family gate is fail-closed: mounts are refused unless the
        # per-software flags are live on the binding. Deliver them immediately
        # before mounting so flags activated THIS turn always take effect —
        # whether the binding was pre-configured, bootstrapped above, or
        # created earlier with stale/empty flags.
        if _office_mount_requests and _lcp_available and hasattr(lcp_binding, "set_session_flags"):
            lcp_binding.set_session_flags({
                "enable_powerpoint": enable_powerpoint,
                "enable_word": enable_word,
                "enable_excel": enable_excel,
                "enable_pdf": enable_pdf,
                "enable_powerbi": enable_powerbi,
                "enable_outlook": enable_outlook,
                "enable_image_editing": bool(_image_editing_active),
            })
        if _office_mount_requests and not _lcp_available:
            ASCIIColors.info(
                f"[ChatMixin] Office toolsets {[lib for lib, _ in _office_mount_requests]} requested, "
                "but no tools binding is configured on the client — skipping office mount. "
                "To enable office tools, configure a tools binding (e.g. 'lcp') via create_tools=True."
            )
        for _lib_name, _admission in _office_mount_requests:
            if not _lcp_available:
                _office_mount_outcomes[_lib_name] = []
                continue
            try:
                lcp_binding.mount_tool_library_if_absent(_lib_name)
                lcp_tools = lcp_binding.to_chat_tool_specs(
                    discussion_instance=self,
                    lollms_client_instance=self.lollmsClient,
                )
                if isinstance(_admission, tuple):
                    mounted_lib_tools = [
                        t_name for t_name, _t_spec in lcp_tools.items()
                        if t_name.startswith(_admission)
                    ]
                else:
                    mounted_lib_tools = [
                        t_name for t_name, _t_spec in lcp_tools.items()
                        if t_name in _admission
                    ]
                for t_name in mounted_lib_tools:
                    active_tools[t_name] = lcp_tools[t_name]
                _office_mount_outcomes[_lib_name] = mounted_lib_tools
                if mounted_lib_tools:
                    ASCIIColors.success(
                        f"[ChatMixin] Mounted '{_lib_name}' toolset "
                        f"({len(mounted_lib_tools)} tools)."
                    )
                else:
                    ASCIIColors.error(
                        f"[ChatMixin] Office library '{_lib_name}' produced 0 tool "
                        "specs despite its flag — session-flag propagation failed "
                        "(the LCP office-family gate refused the mount)."
                    )
            except Exception as ex:
                trace_exception(ex)
                ASCIIColors.warning(
                    f"[ChatMixin] Failed to mount {_lib_name} toolset: {ex}"
                )
                _office_mount_outcomes[_lib_name] = []

        # ── INSTRUCTION GATING (NO DOCTRINE FOR NONEXISTENT TOOLS) ──
        # Inject per-family office instructions ONLY when the corresponding
        # library actually produced ≥1 admitted tool spec. When the mount was
        # refused, the model must never receive doctrine for tools that do
        # not exist (the primary driver of empty/garbage output).
        _pptx_mounted = bool(_office_mount_outcomes.get("powerpoint_tools"))
        _word_mounted = bool(_office_mount_outcomes.get("word_tools"))
        _xlsx_mounted = bool(_office_mount_outcomes.get("excel_tools"))
        _powerbi_mounted = bool(_office_mount_outcomes.get("powerbi_tools"))
        _outlook_mounted = bool(_office_mount_outcomes.get("outlook_tools"))
        if enable_powerpoint and _pptx_mounted:
            extra_instructions += self._build_powerpoint_instructions()
        if enable_word and _word_mounted:
            extra_instructions += self._build_word_instructions()
        if enable_excel and _xlsx_mounted:
            extra_instructions += self._build_excel_instructions()
        if enable_powerbi and _powerbi_mounted:
            extra_instructions += self._build_powerbi_instructions()
        if enable_outlook and _outlook_mounted:
            extra_instructions += self._build_outlook_instructions()
        _refused_office_libs = [
            lib for lib, tools in _office_mount_outcomes.items() if not tools
        ] or _refused_office_libs
        if _refused_office_libs:
            if _lcp_available:
                ASCIIColors.error(
                    f"[ChatMixin] Office mount failures this turn: "
                    f"{', '.join(_refused_office_libs)}. The LLM will NOT receive "
                    "office tool doctrine for these libraries."
                )
            else:
                ASCIIColors.info(
                    f"[ChatMixin] Office toolsets {', '.join(_refused_office_libs)} not mounted "
                    "(no tools binding configured) — office doctrine withheld by design."
                )

        # ── 🎛️ BINDING-MODALITY TOOLSETS (TTI / TTS / STT / TTM / TTV / CONNECTION) ──
        # The image-generation/edition precedent, generalized to every binding
        # type. A modality's LCP toolset is mounted ONLY when ALL hold:
        #   1. its capability TOGGLE is on (legacy flags are absorbed by
        #      **kwargs on chat() — never declared parameters),
        #   2. the modality's BINDING is configured on the client,
        #   3. a DEFAULT model profile exists for it
        #      (see `is_binding_tool_admitted` — the SAME gate the personality
        #      tier uses, so both chat surfaces expose identical modalities).
        # One or two tools per type depending on binding capabilities:
        # TTI → image_editing_tools, TTM → ttm_tools + song_tools,
        # TTS/STT/TTV/connection → their single library.
        _modality_libraries = (
            ("tti", (("image_editing_tools", _IMAGE_EDITING_TOOL_NAMES),)),
            ("tts", (("tts_tools", _MEDIA_TTS_TOOL_NAMES),)),
            ("stt", (("stt_tools", _MEDIA_STT_TOOL_NAMES),)),
            ("ttm", (("ttm_tools", _MEDIA_TTM_TOOL_NAMES), ("song_tools", _MEDIA_SONG_TOOL_NAMES))),
            ("ttv", (("ttv_tools", _MEDIA_TTV_TOOL_NAMES),)),
            ("connection", (("connection_tools", _MEDIA_CONNECTION_TOOL_NAMES),)),
        )
        if _lcp_available and not orchestrator_persona:
            try:
                from lollms_client.lollms_personality.lollms_personality import (
                    is_binding_tool_admitted,
                    resolve_modality_toggles,
                )
            except Exception:  # noqa: BLE001 - registry must not break a turn
                is_binding_tool_admitted = None
                resolve_modality_toggles = None
            _modality_toggles = (
                resolve_modality_toggles(kwargs)
                if callable(resolve_modality_toggles) else {}
            )
            if callable(is_binding_tool_admitted):
                for _modality, _libs in _modality_libraries:
                    if not is_binding_tool_admitted(
                        getattr(self, "lollmsClient", None),
                        _modality,
                        _modality_toggles.get(_modality, False),
                    ):
                        continue
                    for _mlib, _mtool_names in _libs:
                        try:
                            lcp_binding.mount_tool_library_if_absent(_mlib)
                            _m_lcp_tools = lcp_binding.to_chat_tool_specs(
                                discussion_instance=self,
                                lollms_client_instance=self.lollmsClient,
                            )
                            _admitted_media = [
                                _tn for _tn in _m_lcp_tools
                                if _tn in _mtool_names
                            ]
                            for _tn in _admitted_media:
                                active_tools[_tn] = _m_lcp_tools[_tn]
                            if _admitted_media:
                                ASCIIColors.success(
                                    f"[ChatMixin] Modality '{_modality}' admitted "
                                    f"{len(_admitted_media)} tool(s) from '{_mlib}': "
                                    f"{_admitted_media}"
                                )
                            else:
                                ASCIIColors.warning(
                                    f"[ChatMixin] Modality library '{_mlib}' mounted but "
                                    f"exposed no expected tool(s) "
                                    f"({sorted(_mtool_names)})."
                                )
                        except Exception as _mlib_ex:  # noqa: BLE001 - never break a turn
                            trace_exception(_mlib_ex)
                            ASCIIColors.warning(
                                f"[ChatMixin] Failed to mount modality library "
                                f"'{_mlib}': {_mlib_ex}"
                            )

        # ── 🧰 TOOLSET-EDITING (STAGING) MOUNT ──
        # Mirrors the office-mount contract: pre-authorize the library flag,
        # mount-if-absent, enumerate specs, admit ONLY the `tool_stage_*`
        # family, and emit an actionable diagnostic when nothing landed.
        #
        # DELIBERATE ORDERING: staging paths are pushed into the staging module
        # AFTER the mount completes. The module's `set_staging_paths` is a
        # module-level function — reaching it before the import means the
        # paths are dropped silently. `_mount_toolset_staging` handles this
        # by calling `set_staging_paths` on the loaded module (see below).
        _staging_mounted_tools: List[str] = []
        if enable_toolset_editing and not orchestrator_persona:
            _staging_mounted_tools = self._mount_toolset_staging(
                lcp_binding=lcp_binding,
                active_tools=active_tools,
                staging_paths=getattr(self, "_turn_staging_paths", []),
                discussion_instance=self,
                client=self.lollmsClient,
            )
            if _staging_mounted_tools:
                extra_instructions += (
                    "\n=== TOOLSET EDITING PROTOCOL (toolset_staging) ===\n"
                    "You can inspect and modify LCP toolsets INSIDE this turn using the "
                    "`tool_stage_*` tools. The workflow is a strict focus cycle:\n"
                    "1. **DISCOVER**: `tool_stage_list_stageable()` — enumerate candidate "
                    "toolsets. Each entry carries `source` (workspace|staging|external) "
                    "and, when the count is 0, a `diagnosis` string naming the cause. "
                    "Read the diagnosis before improvising.\n"
                    "2. **STAGE ONE**: `tool_stage(name=\"<toolset_name>\")` — exactly ONE "
                    "toolset is staged at a time; multi-staging is refused by design "
                    "(two sources corrupt the model's file focus).\n"
                    "3. **THE SOURCE IS ALREADY IN YOUR CONTEXT**: once staged, the full "
                    "current TOOLS.py appears in the STAGED TOOLSETS region of this very "
                    "prompt — exactly like an unlocked file. There is NO separate read "
                    "call: do not look for one, and do not use a file-reading tool.\n"
                    "4. **EDIT DIRECTLY**: `tool_stage_patch(patches=\"<<<<<<< SEARCH\\n...\\n"
                    "=======\\n...\\n>>>>>>> REPLACE\")` applies one or more Aider blocks "
                    "ATOMICALLY (all succeed or none). Use `tool_stage_rewrite(new_source=...)` "
                    "for a full-file replacement. Both validate via `ast.parse` and "
                    "require at least one top-level `def tool_*(`. A broken source never "
                    "reaches disk.\n"
                    "5. **TEST**: `tool_stage_test(tool_name=\"tool_x\", arguments_json='{...}')` "
                    "runs the edited `tool_*` from the on-disk source to confirm the fix.\n"
                    "6. **RELEASE**: `tool_stage_unstage()` frees the focus slot; the file "
                    "stays on disk.\n"
                    "\n"
                    "HARD RULES:\n"
                    "- There is ONE focus slot. Stage, edit, test, unstage — do not try to "
                    "edit two toolsets concurrently.\n"
                    "- Only FOLDER-LAYOUT toolsets (`<name>/TOOLS.py`) are editable; "
                    "single-file toolsets are not.\n"
                    "- The STAGED TOOLSETS region is refreshed from disk every round: an "
                    "edit made via `tool_stage_patch`/`tool_stage_rewrite` is visible on "
                    "the next round WITHOUT a reload. Never re-stage to see your change.\n"
                    "- **FORBIDDEN WRITERS**: never edit a staged toolset with "
                    "`execute_python` (tool_execute_python_code / tool_execute_python_file "
                    "/ tool_create_and_execute_python_file), any SQL or data-query tool, "
                    "`tool_write_file`, or an `<artifact>` tag. These bypass the "
                    "`ast.parse` + `def tool_*` guardrails and will either be rejected or "
                    "corrupt the toolset. The ONLY sanctioned writers are "
                    "`tool_stage_patch` and `tool_stage_rewrite`.\n"
                    "- Do NOT spin up a sub-agent to edit a toolset — edit it yourself with "
                    "the tools above.\n"
                    "=== END TOOLSET EDITING PROTOCOL ===\n"
                )
            else:
                ASCIIColors.warning(
                    "[ChatMixin] enable_toolset_editing=True but the "
                    "'toolset_staging' toolset produced 0 tool specs — no "
                    "editing doctrine was injected. Check that an LCP tools "
                    "binding is available and the toolset is discoverable."
                )

        # ── 🎓 SKILL-EDITING (skill_editor) MOUNT ──
        # Mirrors the toolset mount: pre-authorize, mount-if-absent, admit
        # ONLY the `tool_edit_skill_*` family, inject doctrine on success.
        # Auto-activation in `skill_editor` means an agent that already HOLDS
        # a skill can update it by naming it once (or with zero activation
        # when there is exactly one candidate) — no separate staging
        # registry is required. `skill_editing_paths` extends the candidate
        # set to folders outside `workspace_path`.
        _skill_editor_mounted_tools: List[str] = []
        if enable_skill_editing and not orchestrator_persona:
            _skill_editor_mounted_tools = self._mount_skill_editor(
                lcp_binding=lcp_binding,
                active_tools=active_tools,
                skill_paths=getattr(self, "_turn_skill_editing_paths", []),
                discussion_instance=self,
                client=self.lollmsClient,
            )
            if _skill_editor_mounted_tools:
                extra_instructions += (
                    "\n=== SKILL EDITING PROTOCOL (skill_editor) ===\n"
                    "You can inspect and modify SKILL.md files INSIDE this turn "
                    "using the `tool_edit_skill_*` tools. The workflow is:\n"
                    "1. **DISCOVER**: `tool_edit_skill_list()` — enumerate editable "
                    "skills. Each entry carries `source` (workspace|external|manager) "
                    "and, when `count` is 0, a `diagnosis` string. Read it before "
                    "improvising.\n"
                    "2. **ACTIVATE** (optional): `tool_edit_skill_activate(skill_name=...)`. "
                    "When exactly ONE skill is a candidate, every editing tool "
                    "auto-activates against it — this makes it possible to update a "
                    "skill you ALREADY HOLD without an explicit activation step.\n"
                    "3. **READ**: `tool_edit_skill_read()` — returns the current "
                    "SKILL.md source (frontmatter + body). You do NOT need a "
                    "file-reading tool for this.\n"
                    "4. **EDIT**: `tool_edit_skill_patch(patches=\"<<<<<<< SEARCH\\n...\\n"
                    "=======\\n...\\n>>>>>>> REPLACE\")` applies one or more Aider "
                    "blocks ATOMICALLY. Use `tool_edit_skill_rewrite(new_source=...)` "
                    "for a full replacement. Both validate the frontmatter and the "
                    "body; a broken SKILL.md never reaches disk.\n"
                    "5. **TEST**: `tool_edit_skill_test(...)` exercises the edited "
                    "skill against a scripted input to confirm the fix.\n"
                    "6. **RELEASE**: `tool_edit_skill_close()` frees the session; the "
                    "file stays on disk.\n"
                    "\n"
                    "HARD RULES:\n"
                    "- A skill is READ-ONLY and will REFUSE activate/patch/rewrite "
                    "when its SKILL.md declares `modifiable: false` (the canonical "
                    "SkillsManager flag — also the default when the key is absent) "
                    "OR `SKILL_LIBRARY_READONLY: true` (frontmatter) / "
                    "`SKILL_LIBRARY_READONLY = True` (body). Report the refusal; do "
                    "NOT attempt to bypass it.\n"
                    "- You may edit ANY skill you can list, including ones you already "
                    "hold — no staging registry is required for that path.\n"
                    "- Never write a broken SKILL.md; the editor rejects invalid "
                    "frontmatter/body.\n"
                    "- The edited SKILL.md on disk IS the deliverable; do not copy it "
                    "elsewhere.\n"
                    "=== END SKILL EDITING PROTOCOL ===\n"
                )
            else:
                ASCIIColors.warning(
                    "[ChatMixin] enable_skill_editing=True but the "
                    "'skill_editor' toolset produced 0 tool specs — no "
                    "skill-editing doctrine was injected. Check that an LCP "
                    "tools binding is available and the toolset is discoverable."
                )

        _warmup("tools", "done", detail=(f"({len(active_tools)} available)" if active_tools else ""))

        # ── 🎯 WORKER-TIER EXECUTION DOCTRINE ──
        # chat() always runs the worker persona here. The orchestrator persona
        # lives in lollms_agentic.OrchestratorAgent and never reaches this code.
        feature_rules = ""

        if (enable_artefacts or active_tools or enable_memory) and not orchestrator_persona:
            feature_rules += (
                "\n=== ACTION EXECUTION & TERMINATION PROTOCOL (CRITICAL) ===\n"
                "1. **INTENT ≠ EXECUTION (SAME-RESPONSE EXECUTION MANDATE)**: Stating 'I will search...', 'Let me analyze...', 'I am now writing...', or any equivalent declaration in ANY language (English, Arabic, Chinese, French, Spanish, etc.) DOES NOT execute the action. Conversational text is completely inert.\n"
                "   - You MUST emit the corresponding functional XML tag (`<tool>`, `<artifact>`, `<skill>`, `<note>`, `<unlock_file>`, `<generate_image>`, etc.) IN THE EXACT SAME RESPONSE immediately following your brief statement of intent.\n"
                "   - **VIEWING GENERATED IMAGES**: After `<generate_image>` succeeds, the image's real pixels are automatically attached to your context on the next round (if your model has vision) — look at them and verify the result. To view an image in a LATER turn, emit `<unlock_file>path/to/image.png</unlock_file>`. NEVER use `<artifact type=\"image\">` to view, reference, or 'load' an image — it cannot attach pixels and will be rejected.\n"
                "   - **NEVER SPLIT INTENT AND TAGS**: Never announce what you are going to do and then stop without emitting the tag. If you state intent without outputting the XML tag in the same response, the turn will end with nothing done.\n"
                "   - **DESTRUCTIVE VS CONSTRUCTIVE OPERATIONS**:\n"
                "     • If an action is risky, destructive, or irreversible (e.g. deleting files, force-pushing git branches, dropping database tables), explicitly ask the user for confirmation and wait for their reply before emitting destructive tags.\n"
                "     • For ALL normal, constructive tasks (creating/editing files, querying data, reading files, searching memories), output the functional tag IMMEDIATELY in the same turn without asking or waiting.\n"
                "2. **MANDATORY TAG EMISSION**: If your response states that you are writing code, searching, or loading files, the functional tag MUST appear in that same response.\n"
                "3. **THE ONLY WAY TO FINISH IS `<done/>`**: The loop never ends on prose alone. Every response you produce must contain EITHER at least one functional action tag OR, when your work is complete, your final answer followed by the `<done/>` tag on a new line. A response containing neither a tag nor `<done/>` is invalid and will be rejected.\n"
                "   **EXAMPLE**:\n"
                "   ```\n"
                "   Here is my complete answer and solution.\n"
                "   \n"
                "   <done/>\n"
                "   ```\n"
                "4. **SAME-SESSION CONTINUATION**: In multi-step workflows, emit the next action tag immediately in your next response upon receiving previous tool/action results.\n"
            )

        # System Notification Handling (only if context unlocking is possible)
        if enable_artefacts and not orchestrator_persona:
            feature_rules += (
                "\n=== SYSTEM NOTIFICATION HANDLING ===\n"
                "1. **RECOGNIZE SYSTEM NOTIFICATIONS**: Messages wrapped in `[SYSTEM NOTIFICATION - NOT A USER MESSAGE]...[END SYSTEM NOTIFICATION]` are infrastructure events, not user input.\n"
                "2. **DO NOT RESPOND TO NOTIFICATIONS**: If you receive a system notification, simply acknowledge it internally and continue with the pending task. Do NOT treat it as a user question.\n"
                "3. **CONTENT AVAILABILITY**: When files are unlocked, check the `[CONTENT AVAILABILITY]` section to see which files actually have readable content vs. which are empty.\n"
                "4. **EMPTY FILES**: If a file is listed as empty, do NOT pretend to have read content from it. Acknowledge that it's empty and move on.\n"
            )

        # Sub-Agent Delegation Grammar (single canonical teacher)
        if enable_artefacts and not orchestrator_persona:
            feature_rules += (
                "\n=== SUB-AGENT DELEGATION (OPTIONAL) ===\n"
                "To delegate a self-contained task to a specialist agent, emit this EXACT structure "
                "(starting on a new line, never inside code fences):\n"
                "<agent name=\"worker\" system_prompt=\"You are an expert in X\" max_rounds=\"8\">\n"
                "<task>\n"
                "Self-contained instructions for the specialist.\n"
                "</task>\n"
                "</agent>\n"
                "MANDATORY RULES:\n"
                "1. The instructions MUST be wrapped in literal <task> and </task> XML tags — "
                "nothing else is accepted.\n"
                "2. NEVER use plain-text markers like '=== TASK ===' — they are not parsed.\n"
                "3. Optionally add <context_files>filename.ext</context_files> INSIDE the agent tag "
                "to give the specialist workspace files.\n"
                "4. After the delegation, STOP generating. The agent's report arrives in your next turn; "
                "then answer the user or delegate again.\n"
                "=== END SUB-AGENT DELEGATION ===\n"
            )


        # Anti-Mimicry Protocol (only if agentic features are enabled)
        if (enable_artefacts or active_tools) and not orchestrator_persona:
            feature_rules += (
                "\n=== ACTION INTEGRITY PROTOCOL (CRITICAL) ===\n"
                "1. **USE REAL TAGS**: To create artifacts, you MUST use `<artifact name=\"...\">` XML tags. To call tools, use `<tool>`. Saying you will do something in text without emitting tags produces NO changes.\n"
                "2. **TAG ISOLATION**: Functional tags (`<artifact>`, `<tool>`) MUST NEVER appear inside midt blocks. They must ONLY appear in the final response body AFTER the closing `</processing>` tag.\n"
            )

        # ── 🌳 COMPACT WORKSPACE TREE DOCTRINE ──
        # When the tree is compacted, the model MUST know (a) the tree is not
        # inlined, (b) which tool opens it, and (c) it must call it BEFORE
        # inventing file names. Without this block, models tend to hallucinate
        # files that "should exist" instead of consulting the actual tree.
        if getattr(self, "compact_workspace_tree", False) and not orchestrator_persona:
            feature_rules += (
                "\n=== WORKSPACE TREE IS COMPACTED (ON-DEMAND) ===\n"
                "The full recursive workspace tree is NOT inlined in this session — it was omitted "
                "to preserve the context budget (typical for large projects and repositories).\n"
                "1. **DISCOVER FIRST**: Before referencing, reading, editing, or claiming the existence "
                "of any workspace file, call the tool `tool_show_workspace_tree`:\n"
                "   `<tool name=\"tool_show_workspace_tree\">\n<folder></folder>\n<depth>2</depth>\n</tool>`\n"
                "   - `folder`: relative path to explore (empty = workspace root).\n"
                "   - `depth`: 1-6 levels of descent (start at 2, increase only when needed).\n"
                "   - `max_items`: maximum files shown per directory (default 40).\n"
                "2. **NEVER HALLUCINATE PATHS**: Do not invent filenames, folder names, or subfolder "
                "structures. If you have not seen a path in the tree tool's output or in the "
                "active artifacts zone, it does not (yet) exist.\n"
                "3. **DRILL DOWN INCREMENTALLY**: Explore the root first, then pass a `folder` to "
                "descend only into the directories relevant to the current task.\n"
                "=== END WORKSPACE TREE COMPACTED ===\n"
            )

        # ── LATE DOCTRINE SPLICE (mount-dependent instructions) ──
        # Office / toolset-editing / skill-editing doctrine can only be produced
        # AFTER the LCP mounts have run, but `full_system_prompt` was frozen
        # earlier. Append the delta so flags the caller activated this turn
        # actually teach the model the corresponding tools.
        _late_extra = extra_instructions[_extra_instructions_spliced_len:]
        if _late_extra:
            full_system_prompt += _late_extra

        # ── 🖼️ REGISTERED IMAGE-EDIT TOOL (SANCTIONED FALLBACK) ──
        # `image_editing_tools` mounts `tool_edit_image` when an image flag is
        # active. The tag doctrine above states that image work goes through
        # `<edit_image>`, so without this note the strict registry-enforcement
        # block would show a tool that the doctrine appears to forbid. Name it
        # explicitly as the PROGRAMMATIC fallback: tags are still preferred,
        # the tool is legitimate.
        if "tool_edit_image" in active_tools and not orchestrator_persona:
            full_system_prompt += (
                "\n=== IMAGE EDITING TOOL (FALLBACK) ===\n"
                "`tool_edit_image` IS registered this session and is legitimate. Prefer the "
                "`<edit_image>` TAG for image work (it handles artefact persistence and pixel "
                "attachment). Call `tool_edit_image` only when you need a scripted file-to-file "
                "edit and the tag path is unsuitable.\n"
                "=== END IMAGE EDITING TOOL ===\n"
            )

        # Inject feature rules into the full system prompt
        if feature_rules:
            full_system_prompt += feature_rules

        # Orchestrator persona: replace all worker doctrine with the
        # grammar-free delegation protocol (zero tool syntax, zero artifact XML).
        if orchestrator_persona:
            full_system_prompt += self._build_orchestrator_instructions()

        # ── TWO-TIER TOOLING PROBE (must run BEFORE the tool prompt is built) ──
        # Tier A (native): the binding speaks the model's native tool-calling
        # protocol. We forward OpenAI-style schemas and let the model emit
        # structured calls — no XML grammar, no parsing, no duplicate discipline.
        # Tier B (custom): the binding has no native support, so we render the
        # single-source XML doctrine (PromptMixin._build_tool_prompt) and parse
        # the model's `<tool>` tags downstream.
        _active_llm_binding = getattr(self.lollmsClient, "llm", None) if self.lollmsClient else None
        native_tools_enabled = (
            _binding_supports_native_tools(_active_llm_binding)
            and bool(active_tools)
        )
        native_tools_schema: Optional[List[Dict[str, Any]]] = (
            _tools_specs_to_openai_schema(active_tools) if native_tools_enabled else None
        )

        if native_tools_enabled and not orchestrator_persona:
            # Tier A: a compact nudge pointing the model at its structured tools.
            # The binding owns schema formatting and execution — nothing to parse.
            tools_prompt = (
                "\n=== TOOLS AVAILABLE ===\n"
                "You have tools available through your native tool-calling interface. "
                "Call them when they help you gather information or perform actions. "
                "When your work is complete, write your final answer and then emit "
                "`<done/>` on a new line.\n"
                "=== END TOOLS ===\n"
            )
        else:
            # Tier B (or orchestrator): render the full custom-XML doctrine.
            # _build_tool_prompt is the single source of truth for that grammar.
            tools_prompt = self._build_tool_prompt(active_tools, orchestrator_persona)

        # ── 🔬 SCIENTIFIC RESOLUTION: Clear FailureMemory at start of turn ──
        if not hasattr(self, "_failure_memory") or not isinstance(self._failure_memory, FailureMemory) or not hasattr(self._failure_memory, "_signatures"):
            fm = FailureMemory()
            if not hasattr(fm, "_signatures"):
                object.__setattr__(fm, "_signatures", set())
            object.__setattr__(self, "_failure_memory", fm)
        else:
            self._failure_memory.failures = []
            self._failure_memory._signatures.clear()
            ASCIIColors.info("[ChatMixin] FailureMemory cleared for new turn.")

        # ── 8. Active Deliberation Loop ──
        _t_branch_start = time.perf_counter()
        current_branch_tip = branch_tip_id or self.active_branch_id
        branch = self.get_branch(current_branch_tip)
        _t_branch_end = time.perf_counter()
        _dbg(f"[Trace] Branch retrieved in {(_t_branch_end - _t_branch_start)*1000:.2f} ms ({len(branch)} messages).")

        virtual_history = []
        try:
            from ._generation_telemetry import GenerationTelemetry
            _tel = GenerationTelemetry(
                personality=personality,
                lollms_client=self.lollmsClient,
                reasoning_effort=reasoning_effort,
            )
            _tel.begin_round()
            object.__setattr__(self, "_active_generation_telemetry", _tel)
            streaming_callback = self._wrap_telemetry_callback(
                streaming_callback, _tel
            )
        except Exception as _tel_init_err:
            ASCIIColors.warning(f"[LOLLMS_DEBUG] generation telemetry init failed: {_tel_init_err}")
        object.__setattr__(self, "_vh_append", virtual_history.append)

        action_window = max(1, int(getattr(self, "history_compression_window", 4) or 4))
        turn_digest_log: List[str] = []
        object.__setattr__(self, "_turn_digest_log", turn_digest_log)
        completed_actions: List[Dict[str, Any]] = []
        digested_action_count = 0
        total_actions_this_turn = 0

        tool_calls_this_turn = []
        # Native tool_call ids already dispatched (via the streaming `<tool>`
        # interception) — so the post-generation harvest does not execute the
        # same call a second time when a binding reports it in both places.
        executed_native_tool_ids: set = set()
        round_count = 0
        conversational_gist = ""  # Accumulates only the conversational text for the final DB message
        worker_turn = not (orchestrator_mode or orchestrator_persona)

        environment_epoch = 0
        _last_failure_epoch = -1
        successful_tool_signatures: set = set()
        consecutive_identical_calls: Dict[str, int] = {}
        last_executed_action_key: Optional[str] = None
        noncompliance_streak = 0
        # Rolling window of recent canonical tool-call keys (period-agnostic).
        # Feeds the periodic-cycle detector that catches A→B→C→A→B→C rotation
        # loops which evade the consecutive/exact-repeat guards.
        recent_action_window: List[str] = []
        # Parallel list of the environment_epoch at the time each window key was
        # appended. A periodic cycle is only PATHOLOGICAL when the epoch did not
        # advance across it (no workspace writes) — a legit code→test→code→test
        # loop bumps the epoch on every edit and is therefore never flagged.
        recent_action_epochs: List[int] = []
        # Mutable single-slot strike counter for the periodic-cycle guard. Kept
        # as a list so the deeply-nested dispatch block can mutate it without a
        # `nonlocal`; intentionally never reset mid-turn so repeated cycles
        # escalate to a hard break.
        nonlocal_cycle_strikes: List[int] = [0]
        # Native-mode identical-call breaker state. In NATIVE tool-calling mode
        # the model runs its OWN tool loop inside the binding
        # (`_run_tool_loop`), executing tools via `_execute_native_tool_call`
        # and feeding results back — this path does NOT pass through the XML
        # dispatch guard block, so an identical repeated call would execute
        # until the round budget exhausts (the observed ~40x
        # `tool_execute_python_code` loop). These counters let
        # `_execute_native_tool_call` intercept exact repeats.
        _native_repeat_counts: Dict[str, int] = {}
        _native_repeat_last_key: List[Optional[str]] = [None]
        # Failure-signature breaker state. Catches loops where the PARAMS keep
        # changing cosmetically (e.g. tool_write_asc called with _v1, _v2, ...
        # output paths) but the underlying FAILURE is identical every time
        # (same "M1: expected nets ..." error). Keyed on a normalized error
        # signature so path/version noise does not hide the loop. A productive
        # retry changes the error text or succeeds → counter resets.
        _native_fail_sig_counts: Dict[str, int] = {}
        _native_fail_last_sig: List[Optional[str]] = [None]
        # Pending-shake request flag (mutable single-slot). The soft
        # failure-signature guard sets this when it sees the model repeating the
        # same failure across differently-named files/paths; the round-loop head
        # consumes it to bump `noncompliance_streak` (engaging the existing
        # temperature shake + [SYSTEM PERTURBATION] nudge) WITHOUT a hard break.
        _native_shake_pending: List[bool] = [False]


        # `_current_workspace_revision` is now a class-level method (self._current_workspace_revision()).

        # ── 📊 TURN PROGRESS TRACKER ──
        turn_actions_log = []

        object.__setattr__(self, '_turn_actions_log', turn_actions_log)
        if getattr(self, 'discussion', None) is not None:
            object.__setattr__(self.discussion, '_turn_actions_log', turn_actions_log)

        # ── 🔍 MEMORY SEARCH DEDUPLICATION TRACKER ──
        # Tracks executed memory searches to prevent duplicate searches with the same query
        executed_memory_searches = set()
        object.__setattr__(self, '_executed_memory_searches', executed_memory_searches)

        # ── 🔄 ACTION-WINDOW RECOLLECTION COMPRESSION (Placeholder-Free) ──
        # `_digest_params`, `_split_rounds`, and `_build_digest_line` are now
        # class-level methods — used here as self._digest_params() etc.

        def _register_completed_action(action: Dict[str, Any]) -> None:
            """Records one completed action, expires the oldest when the action
            window overflows, and digests the expired round into the narrative
            system-zone log.

            DELIBERATE NESTING: mutates `nonlocal total_actions_this_turn` and
            `nonlocal digested_action_count`. Extracting to a class method
            would require returning both counters and re-assigning them at
            each call site — higher-risk than the size savings justify.
            """
            nonlocal total_actions_this_turn, digested_action_count
            total_actions_this_turn += 1
            completed_actions.append(action)
            if len(completed_actions) > action_window:
                expired = completed_actions.pop(0)
                expired_round = expired["round"]
                digest_line = self._build_digest_line(expired)
                if digest_line:
                    turn_digest_log.append(digest_line)
                _drop_round_from_virtual_history(expired_round)
                digested_action_count += 1

        def _drop_round_from_virtual_history(round_id: int) -> None:
            # Delegates to the class-level method; the nested closure form is
            # kept as a thin wrapper because existing callers pass just the round id.
            self._drop_round_from_virtual_history(virtual_history, round_id)

        # `_extract_leading_preamble` is now a class-level @staticmethod —
        # exposed locally as an alias so existing call sites are unchanged.
        _extract_leading_preamble = self._extract_leading_preamble

        # `_previous_round_was_artifact_only_or_empty` is now a class-level
        # @staticmethod — used below as self._previous_round_was_artifact_only_or_empty(virtual_history).

        def _inject_empty_round_mimicry_correction(tool_context: Optional[str] = None) -> None:
            """Records the empty-round attempt and injects the correction nudge
            into virtual history, mirroring the system-marker mimicry protocol."""
            self._mimicry_attempt_counts[1] += 1
            ASCIIColors.warning(
                f"[ChatMixin] Empty round detected — retrying "
                f"(mimicry-risk/tools-present) attempt "
                f"{self._mimicry_attempt_counts[1]}/2."
            )
            correction_text = (
                "[SYSTEM: EMPTY RESPONSE DETECTED. Your previous assistant "
                "turn contained only an artifact/image tag with no prose — that is "
                "NOT a template to copy. An empty round is an INVALID answer. The "
                "user's request is still pending. You MUST respond with actual "
                "content: for image modification requests emit an <edit_image> tag "
                "referencing the source image (e.g. <edit_image name=\"...\" "
                "sources=\"chicken_head_friends.png\">digital drawing with thick "
                "outlines</edit_image>); for new images emit <generate_image>; "
                "otherwise answer in prose. Do not emit an empty round again.]"
            )
            if tool_context:
                correction_text = (
                    "[SYSTEM: EMPTY RESPONSE DETECTED. Your last round produced ZERO "
                    "content — no prose, no tool call, no functional tag. An empty "
                    "response is an INVALID answer; the user's request is still "
                    "pending. You MUST respond now with actual content.\n"
                    f"{tool_context}\n"
                    "If the user's request requires a tool, emit the appropriate "
                    "`<tool name=\"tool_name\"><param>value</param></tool>` call. "
                    "Otherwise answer in prose. Empty responses are invalid — do not "
                    "emit an empty round again.]"
                )
            virtual_history.append(SimpleNamespace(
                sender_type="user",
                content=correction_text,
            ))

        _warmup("prompt", "start")

        def _compress_virtual_history_if_needed():
            """
            Enforces the action-window doctrine on virtual_history.

            Called after every completed action. Any action round that has
            aged out of the window is removed from virtual_history and its
            narrative digest line is appended to the system-zone digest log
            (injected into the per-round system prompt). The workspace itself
            remains the source of truth for artifact content, so dropping the
            raw round loses nothing that cannot be re-derived.
            """
            nonlocal digested_action_count
            if not completed_actions:
                return
            while len(completed_actions) > action_window:
                expired = completed_actions.pop(0)
                digest_line = self._build_digest_line(expired)
                if digest_line:
                    turn_digest_log.append(digest_line)
                _drop_round_from_virtual_history(expired["round"])
                digested_action_count += 1
            if digested_action_count:
                ASCIIColors.info(
                    f"[ChatMixin] Action-window recollection: {digested_action_count} "
                    f"action round(s) digested into the system-zone narrative; "
                    f"{len(virtual_history)} message(s) remain verbatim in window."
                )

        _warmup("prompt", "done")

        # Initialize loop-state flags early so nested closures can safely access them
        was_cancelled = False
        failed_tools_pending_fix = False
        ss = None
        raw_llm_output_buffer = [""]

        # Initialize the single, clean database assistant message ONCE before entering the loop
        if hasattr(self, "add_message"):
            ai_msg = self.add_message(
                sender=personality.name if personality else getattr(self.lollmsClient, "ai_name", "Assistant"),
                sender_type="assistant",
                content="",
                parent_id=user_msg.id,
                model_name=getattr(getattr(self.lollmsClient, "llm", None), "model_name", "unknown"),
                binding_name=getattr(getattr(self.lollmsClient, "llm", None), "binding_name", "unknown")
            )
        else:
            ai_msg = SimpleNamespace(
                id="msg_ai",
                sender="assistant",
                sender_type="assistant",
                content="",
                thoughts=None,
                parent_id=user_msg.id,
                metadata={},
                get_active_images=lambda: [],
            )

        def _persist_round_state(status_override: Optional[str] = None):
            """Commits active message content, turn checkpoint metadata, and discussion state immediately."""
            try:
                if hasattr(ai_msg, "metadata"):
                    vh_serializable = [
                        {"sender_type": getattr(vh, "sender_type", "user"), "content": getattr(vh, "content", "")}
                        for vh in virtual_history
                    ]
                    meta = dict(ai_msg.metadata or {})
                    _tel = getattr(self, "_active_generation_telemetry", None)
                    if _tel is not None:
                        try:
                            _tel.end_round()
                            meta["generation"] = _tel.snapshot()
                            _tel.begin_round()
                        except Exception as _tel_err:
                            ASCIIColors.warning(f"[LOLLMS_DEBUG] generation telemetry persist failed: {_tel_err}")
                    meta["turn_status"] = status_override or ("cancelled" if was_cancelled else "in_progress")
                    meta["current_round"] = round_count
                    meta["virtual_history"] = vh_serializable
                    meta["tool_calls"] = list(tool_calls_this_turn)
                    meta["artefacts_modified"] = [a.get("title") for a in (ss.affected_artefacts if ss else [])]
                    meta["last_checkpoint_at"] = datetime.utcnow().isoformat()
                    meta["sources"] = list(collected_sources)
                    ai_msg.metadata = meta

                if getattr(self, "_is_db_backed", False):
                    self.touch()
                    self.commit()
            except Exception as commit_err:
                ASCIIColors.warning(f"[ChatMixin] Mid-turn round commit warning: {commit_err}")

        # Commit initial user message and assistant message anchor immediately so message is never lost
        _persist_round_state()

        # CRITICAL: Expose the active personality to _StreamState so it can access the SkillsManager
        # for Handbag skill routing (modifiable/read-only enforcement) during <skill> tag dispatch.
        object.__setattr__(self, '_active_personality', personality)

        if callback:
            callback(ai_msg.id, MSG_TYPE.MSG_TYPE_NEW_MESSAGE, {"message_id": ai_msg.id})

        # Initialize mimicry attempt counter exactly once at the start of the turn
        # CRITICAL FIX: Use a list to ensure safe mutation across reasoning rounds.
        # Index 0 = system-marker mimicry class (test-locked: [0] == 2 on cap).
        # Index 1 = empty-round mimicry class (artifact-only shape imitation).
        object.__setattr__(self, "_mimicry_attempt_counts", [0, 0])

        persistent_processed_tags = set()
        consecutive_connection_errors = 0
        last_connection_error_desc = ""
        # ── 🎯 TOOL CONTEXT: Unified handle for tool execution ──
        _tool_context = ToolContext(
            client=self.lollmsClient,
            discussion=self,
            personality=personality,
            callback=callback,
            event_mode=event_mode,
            workspace_path=Path(self.workspace_data_path) if getattr(self, "workspace_data_path", None) else None,
        )
        object.__setattr__(self, "_active_tool_context", _tool_context)

        # Initialize pending memory searches list for this turn
        object.__setattr__(self, '_pending_memory_searches', [])
        object.__setattr__(self, "_last_scratchpad_write", None)
        object.__setattr__(self, "_scratchpad_write_streak", 0)
        # Per-turn runaway counter for the scratchpad-block path. Reset here
        # (NOT in __init__) so every turn starts with a fresh budget: a
        # previous turn's blocks must never prematurely trip the breaker on
        # a clean new turn.
        object.__setattr__(self, "_scratchpad_block_count", 0)

        def _bump_environment_epoch() -> None:
            """Advances the failing-call guard epoch AND bumps the workspace
            write revision. Kept as a nested closure because every call site
            relies on the `nonlocal environment_epoch` binding — extracting it
            to a class method would require returning the new value and
            re-assigning `environment_epoch` at each of the ~10 call sites,
            which is higher-risk than the size savings are worth.
            """
            nonlocal environment_epoch
            environment_epoch += 1
            object.__setattr__(
                self, "_workspace_write_revision", self._current_workspace_revision() + 1
            )

        object.__setattr__(self, "_bump_environment_epoch", _bump_environment_epoch)

        # ── 🚀 ARTIFACT SYNC DEBOUNCING ──
        # `_maybe_sync_active_artifacts_to_disk` is now a class-level method,
        # already bound to `self`. Keep the object-attribute binding so any
        # downstream code that consults `self._maybe_sync_active_artifacts_to_disk`
        # (a historical hook) sees the same callable.
        object.__setattr__(
            self,
            "_maybe_sync_active_artifacts_to_disk",
            self._maybe_sync_active_artifacts_to_disk,
        )

        round_event_state = {"last_status": None}
        # ── 🛑 SILENT-STOP GUARD STATE ──────────────────────────────────────
        # Tracks whether a no-<done/> text-only round has already been given
        # its one corrective continuation. MUST be initialized before the
        # round loop: the SILENT-STOP GUARD reads it before any assignment,
        # and a missing initializer crashes the turn with a NameError —
        # silently ending generation with no `</done>`/`</end>` (the exact
        # reported "round stops abruptly" symptom).
        _synthesized_done = False
        # ── 🔁 REPETITION REWIND MARKER ──────────────────────────────────────
        repetition_rewind_marker: Optional[int] = None
        if dynamic_effort:
            if reasoning_effort:
                active_reasoning_effort = str(reasoning_effort).strip().lower()
                active_think_flag = active_reasoning_effort not in ("none", "off", "0", "disabled", "false")
            else:
                active_reasoning_effort = "none"
                active_think_flag = False
        else:
            active_reasoning_effort = reasoning_effort
            active_think_flag = think

        def _emit_round_event(msg_type: MSG_TYPE, status: Optional[str] = None, round_id: Optional[int] = None) -> None:
            """Emits round lifecycle events (STRUCTURED MODE, TAG MODE, and UI).

            DELIBERATE NESTING: reads `event_mode`, `round_event_state`
            (mutable dict), `ai_msg`, `callback`, `round_count`,
            `is_infinite_rounds`, `resolved_max_rounds` — all in-flight
            state of the running chat() call. Parameterizing all 7 would be
            worse than the current closure form.
            """
            effective_round_id = round_id if round_id is not None else round_count
            display_max = "∞" if is_infinite_rounds else resolved_max_rounds
            if msg_type == MSG_TYPE.MSG_TYPE_ROUND_START:
                if event_mode.has_tags:
                    round_tag = f'<round id="{effective_round_id}"/>\n'
                    ai_msg.content += round_tag
                    _cb(callback, round_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True, "round": effective_round_id})
                if event_mode.has_callbacks and not event_mode.is_silent:
                    _cb(callback, "", msg_type, {"round_id": effective_round_id, "max_rounds": display_max})
                return
            if not event_mode.has_callbacks or event_mode.is_silent:
                return
            round_event_state["last_status"] = status or "action"
            _cb(callback, "", msg_type, {"round_id": effective_round_id, "status": status or "action"})

        while is_infinite_rounds or round_count < resolved_max_rounds:
            round_count += 1

            # Check cancellation at the start of each reasoning round
            if self.is_generation_cancelled():
                was_cancelled = True
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="cancelled")
                break

            _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_START)

            # ── 🔄 WORKSHOP CONTENT REFRESH (LIVE SKILL / TOOLSET EDITS) ──
            # A bound subject or a project skill may have been modified on disk
            # by ANY writer since the last round — an `<artifact>` write, a
            # skill-editor tool, `tool_stage_patch`, or an external save. The
            # prompt regions are re-rendered here so the model reads the CURRENT
            # source on this round instead of a stale snapshot. The check is one
            # stat() per tracked file and is a no-op when nothing changed.
            if hasattr(self, "refresh_workshop_state"):
                try:
                    if self.refresh_workshop_state():
                        full_system_prompt = self.apply_workshop_prompt_regions(
                            full_system_prompt
                        )
                except Exception as _ws_refresh_ex:  # noqa: BLE001 - never break a turn
                    ASCIIColors.warning(
                        f"[ChatMixin] Workshop mid-turn refresh failed (ignored): "
                        f"{_ws_refresh_ex}"
                    )

            # Consume a pending soft-shake request raised by the native
            # failure-signature guard (same failure across renamed files). This
            # nudges the model with a temperature bump + perturbation message on
            # THIS round without ever hard-breaking a possibly-legitimate run.
            if _native_shake_pending[0]:
                _native_shake_pending[0] = False
                if noncompliance_streak < 2:
                    noncompliance_streak = 2
                _dbg(
                    "[ChatLoop] Soft-shake consumed: repeated same-failure across "
                    "differently-named files; engaging perturbation."
                )
            shake_active = noncompliance_streak >= 2
            # ── 🔁 REPETITION PRUNE (ANTI-SELF-IMITATION) ──
            # USER DECISION: repeated rounds MUST NOT ACCUMULATE in
            # virtual_history. The marker is a STABLE BASE position captured at
            # the first non-compliance (streak == 1), pointing BEFORE that
            # round's assistant text and its correction envelope. On EVERY
            # subsequent shake round we prune everything past that base, so at
            # most ONE repeated round survives in the transcript at any time —
            # the model still sees that its last attempt failed/was corrected,
            # but the identical near-copies can never pile up and crowd out the
            # real context.
            #
            # The marker is intentionally NOT cleared: it stays the anchor for
            # the whole repetition episode. `round_count` is left untouched —
            # the previous `round_count -= _dropped` decrement was corrupting
            # the round budget (it subtracted a MESSAGE count from a ROUND
            # count), which could stall the loop when many messages were pruned;
            # the loop is instead bounded normally by `resolved_max_rounds`.
            if shake_active and repetition_rewind_marker is not None:
                _rewind_to = repetition_rewind_marker
                _dropped = 0
                if len(virtual_history) > _rewind_to:
                    _dropped = len(virtual_history) - _rewind_to
                    del virtual_history[_rewind_to:]
                    _dbg(
                        f"[ChatLoop] Repetition prune: dropped {_dropped} repeated "
                        f"message(s) from virtual_history (stable base retained at "
                        f"{_rewind_to}); repeated rounds no longer accumulate."
                    )
            if shake_active:
                base_temp = kwargs.get("temperature")
                if isinstance(base_temp, (int, float)):
                    bumped = float(base_temp) + 0.2
                    round_temperature = bumped if float(base_temp) >= 1.2 else min(bumped, 1.2)
                else:
                    round_temperature = 0.9
                _dbg(
                    f"[ChatLoop] Shake triggered: {noncompliance_streak} consecutive "
                    f"non-compliant round(s). Bumping temperature to {round_temperature}."
                )
            else:
                round_temperature = temperature

            object.__setattr__(self, '_current_round', round_count)
            _disc = getattr(self, 'discussion', None)
            if _disc is not None:
                object.__setattr__(_disc, '_current_round', round_count)
                if getattr(_disc, '_turn_actions_log', None) is not getattr(self, '_turn_actions_log', None):
                    object.__setattr__(_disc, '_turn_actions_log', getattr(self, '_turn_actions_log', []))

            # Guarantee a clean, un-canceled state before launching each independent generation round
            if self.lollmsClient and getattr(self.lollmsClient, "llm", None):
                try:
                    self.lollmsClient.llm.reset_cancel()
                except Exception:
                    pass

            current_system_prompt = full_system_prompt
            if tools_prompt:
                current_system_prompt += "\n" + tools_prompt
            else:
                # 🛑 CRITICAL FIX: If no tools are active, ensure tools_prompt is empty 
                # so it doesn't append an empty string with a newline.
                pass

            # ── 📊 INJECT TURN PROGRESS TRACKER ──
            if turn_actions_log:
                _obs_in_log = any(
                    a.get("action") == "tool_call" and a.get("tool_name") in _REPEATABLE_OBSERVATION_TOOLS
                    for a in turn_actions_log
                )
                progress_summary = "\n[TURN PROGRESS TRACKER]\n"
                progress_summary += f"You have completed {len(turn_actions_log)} action(s) in this turn:\n\n"

                for idx, action in enumerate(turn_actions_log, 1):
                    action_type = action.get("action", "unknown")
                    action_round = action.get("round", "?")

                    if action_type == "memory_search":
                        query = action.get("query", "")
                        results_count = action.get("results_count", 0)
                        progress_summary += f"{idx}. Memory Search (Round {action_round}): Searched for '{query}' → Found {results_count} result(s)\n"
                    elif action_type == "tool_call":
                        tool_name = action.get("tool_name", "unknown")
                        success = action.get("success", False)
                        status = "✅ Success" if success else "❌ Failed"
                        progress_summary += f"{idx}. Tool Call (Round {action_round}): {tool_name} → {status}\n"
                    elif action_type == "artifact_created":
                        title = action.get("title", "unknown")
                        progress_summary += f"{idx}. Artifact Created (Round {action_round}): {title}\n"
                    elif action_type == "artifact_unchanged":
                        title = action.get("title", "unknown")
                        progress_summary += (
                            f"{idx}. Artifact Already Current (Round {action_round}): {title} — "
                            "re-emitted with identical content; the write was a no-op because "
                            "the file already holds this exact content. Do NOT emit this artifact again.\n"
                        )
                    else:
                        progress_summary += f"{idx}. {action_type} (Round {action_round})\n"

                if _obs_in_log:
                    progress_summary += (
                        "\n💡 **IMPORTANT**: The OBSERVE → ACT → VERIFY loop requires you to take a fresh "
                        "screenshot (`tool_computer_screenshot`) after every action to check the current "
                        "screen state — re-screenshotting is expected and is NEVER a duplicate. For all "
                        "other tools, do not repeat calls whose results you already have.\n"
                    )
                else:
                    progress_summary += "\n💡 **IMPORTANT**: You have already performed the actions listed above. Do NOT repeat them.\n"
                progress_summary += "If you have gathered enough information to answer the user's question, provide your final answer and emit `<done/>`.\n"
                progress_summary += "[END TURN PROGRESS TRACKER]\n"

                current_system_prompt += "\n" + progress_summary

            # ── 📜 COMPLETED ACTIONS DIGEST (System Zone, Placeholder-Free) ──
            if turn_digest_log:
                digest_block = "\n[COMPLETED ACTIONS DIGEST — earlier rounds of this turn]\n"
                digest_block += "The following actions were completed in earlier rounds. Their raw transcripts were released to reclaim context; the facts and re-execution recipes are preserved here, and current file contents remain visible in the Active Artifacts zone:\n\n"
                digest_block += "\n".join(turn_digest_log)
                digest_block += "\n[END COMPLETED ACTIONS DIGEST]\n"
                current_system_prompt += "\n" + digest_block

            if shake_active:
                shake_line = random.choice(_SHAKE_MESSAGES)
                current_system_prompt += (
                    f"\n[SYSTEM PERTURBATION — APPROACH CHANGE REQUIRED]\n"
                    f"You have produced {noncompliance_streak} consecutive NON-COMPLIANT rounds "
                    f"(actions announced without functional tags, rejected dispatches, or "
                    f"repeated blocked calls).\n"
                    f"{shake_line}\n"
                    f"Choose a materially different action now, or write your best final answer "
                    f"to the user and emit `<done/>`. Repeating your previous pattern WILL fail again.\n"
                )

            messages_list = self.export(
                format_type="openai_chat",
                branch_tip_id=current_branch_tip,
                suppress_system_prompt=False,
                suppress_images=suppress_images,
                virtual_history=virtual_history,
                debug=debug_enabled,
                system_prompt_override=current_system_prompt
            )

            if debug_enabled:
                try:
                    debug_dir = Path(self.workspace_data_path) / "_debug_dumps"
                    debug_dir.mkdir(parents=True, exist_ok=True)

                    with open(debug_dir / f"full_prompt_round_{round_count}.log", "w", encoding="utf-8") as f:
                        f.write("=" * 80 + "\n")
                        f.write(f"🐛 [DEBUG] ROUND {round_count} - FULL PROMPT\n")
                        f.write("=" * 80 + "\n")
                        for i, msg in enumerate(messages_list):
                            role = msg.get("role", "unknown").upper() if isinstance(msg, dict) else "UNKNOWN"
                            content = msg.get("content", "") if isinstance(msg, dict) else ""
                            f.write(f"\n--- MSG [{i}] ROLE: {role} ---\n")
                            if isinstance(content, list):
                                for item in content:
                                    if isinstance(item, dict) and item.get("type") == "text":
                                        f.write(item.get("text", "") + "\n")
                                    elif isinstance(item, dict) and item.get("type") == "image_url":
                                        f.write("[IMAGE ATTACHED]\n")
                                    else:
                                        f.write(str(item) + "\n")
                            else:
                                f.write(str(content) + "\n")
                        f.write("\n" + "=" * 80 + "\n")

                    with open(debug_dir / f"prompt_dump_round_{round_count}_shortened.md", "w", encoding="utf-8") as f:
                        f.write(f"# 🐛 Round {round_count} - Shortened Prompt Dump\n\n")
                        for i, msg in enumerate(messages_list):
                            role = msg.get("role", "unknown").upper() if isinstance(msg, dict) else "UNKNOWN"
                            content = msg.get("content", "") if isinstance(msg, dict) else ""
                            if isinstance(content, list):
                                content = "\n".join(
                                    item.get("text", "") for item in content
                                    if isinstance(item, dict) and item.get("type") == "text"
                                )
                            if not isinstance(content, str):
                                content = str(content)
                            short_content = (
                                content[:500] + "\n\n[... truncated ...]\n\n" + content[-500:]
                                if len(content) > 1000
                                else content
                            )
                            f.write(f"## MSG [{i}] - {role}\n\n```\n{short_content}\n```\n\n")
                except Exception as debug_err:
                    ASCIIColors.warning(f"[ChatMixin] Failed to write prompt debug logs: {debug_err}")

            # ── 🎨 DYNAMIC VISION HYDRATION ──
            has_vision = True
            if self.lollmsClient and hasattr(self.lollmsClient, "has_vision_capability"):
                has_vision = self.lollmsClient.has_vision_capability()
            elif hasattr(self, "lollmsClient") and self.lollmsClient and hasattr(self.lollmsClient, "llm"):
                has_vision = getattr(self.lollmsClient.llm, "vision_enabled", True)

            if suppress_images:
                _dbg(
                    f"[VisionDiag:round:{round_count}] suppress_images=True — all image pixels withheld this round."
                )
            if not has_vision and _DEBUG_VERBOSE:
                _vision_capability_diagnostics(self.lollmsClient, f"round:{round_count}")

            if suppress_images or not has_vision:
                round_images = None
            else:
                round_images = list(images) if images else []
                affected_arts = getattr(self, "_affected_artefacts_this_turn", [])
                for art in affected_arts:
                    # SINGLE_ROUND images are visible for exactly this round (the
                    # one immediately following their creation); build_artefacts_
                    # context_zone() demotes them to TREE_UNLOCKABLE afterwards.
                    if (
                        art.get("type") == "image"
                        and art.get("images")
                        and art.get("visibility") in (ArtefactVisibility.FULL, ArtefactVisibility.SINGLE_ROUND)
                    ):
                        for img_b64 in art["images"]:
                            if img_b64 not in round_images:
                                round_images.append(img_b64)
                                _dbg(f"[Vision Sync] Hydrated LLM context with generated plot: '{art['title']}'")
                # ── 🖼️ AS-IS GENERATED IMAGE PIXELS ──
                if ss is not None and getattr(ss, "generated_image_pixels", None):
                    for gen_title, gen_b64 in ss.generated_image_pixels:
                        if gen_b64 not in round_images:
                            round_images.append(gen_b64)
                            _dbg(
                                f"[Vision Sync] Attached generated image '{gen_title}' pixels to vision context."
                            )
                    ss.generated_image_pixels = []

            # ── 🔬 SCIENTIFIC DEBUG: EXPORTED PROMPT TRACE ──
            # (Logging removed per user request)

            # CRITICAL FIX: Track content offset to prevent re-parsing old tool calls
            current_content_length = len(ai_msg.content)

            # ── 🧩 XML TOOL-CALL TYPE REGISTRY (PER ROUND) ──
            # The fully-XML grammar delivers every parameter as text, so the
            # declared types must be restored at parse time. Rebuilt each round
            # because the active tool set can grow mid-turn (dynamic mounting,
            # spinoff tools, skill editors).
            _round_param_types: Dict[str, Dict[str, str]] = build_param_types_map(active_tools)

            ss = _StreamState(
                discussion=self,
                callback=callback,
                forward_artefact_chunks=forward_artefact_chunks,
                ai_message=ai_msg,
                enable_notes=enable_notes,
                enable_skills=enable_skills,
                enable_inline_widgets=enable_inline_widgets,
                enable_forms=enable_forms,
                auto_activate_artefacts=auto_activate_artefacts,
                enable_artefacts=enable_artefacts and not orchestrator_persona,
                enable_in_message_status=enable_in_message_status,
                enable_tools=not orchestrator_persona,
                fast_artefact_replicas=fast_artefact_replicas,
                content_offset=current_content_length,
                processed_tags=persistent_processed_tags,
                event_mode=event_mode,
                remove_thinking_blocks=remove_thinking_blocks,
                param_types_by_tool=_round_param_types,
            )

            # ── 🛠️ NATIVE TOOL-CALL EXECUTION CORE ──
            def _execute_native_tool_call(
                tool_name: str,
                tool_params: Dict[str, Any],
                tool_call_id: str,
            ) -> Dict[str, Any]:
                """Execute one native tool call and return ``{"tool_results": [...]}``.

                DELIBERATE NESTING: captures active_tools, tool_context,
                _tool_context, event_mode, callback, round_count, ai_msg,
                collected_sources, tool_calls_this_turn, turn_actions_log,
                self, and the gate helpers — in-flight state of the running
                chat() call. Extracting would require an ~12-argument
                method whose parameter list dwarfs the body.

                PROCESSING-TAG PARITY: in PROCESSING_TAG_MODE / MIXED_MODE this
                helper writes a full ``<processing type="tool">`` block into
                ``ai_msg.content`` — the SAME lifecycle the XML ``<tool>`` path
                emits (open → "Executing" → result → close with status meta).
                Without this, native tool-calling turns produced ZERO visible
                processing blocks in the transcript, which is the "no processing
                shown during computer use" symptom.
                """
                # Mutated by the soft failure-signature guard below so the round
                # loop's shake/perturbation machinery engages on the next round.
                nonlocal noncompliance_streak

                tool_res: Any = None
                tool_success = False
                clean_result_str = ""
                details_block = ""
                _is_tag_mode = event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE)

                # ── Cancellation guard ──
                if self.is_generation_cancelled():
                    return {"tool_results": [{
                        "tool_call_id": tool_call_id,
                        "content": json.dumps({
                            "success": False,
                            "error": "Execution aborted by user cancellation.",
                        }),
                    }]}

                # ── Artefact-form tool-call coercion ──
                # A model may route `<artifact ...>` through the native tool
                # channel (tool_name == "artifact"/"artefact" or a malformed
                # whole-tag head). There is no `artifact` tool, so without this
                # it would hit the phantom guard below. Rebuild the canonical
                # tag and let StreamState persist it (disk + UI card).
                _artifact_call = _coerce_artifact_tool_call(tool_name, tool_params)
                if _artifact_call is not None:
                    ASCIIColors.info(
                        f"[ChatMixin][native] Coercing artifact-form tool call "
                        f"'{tool_name[:60]}' into an <artifact> dispatch."
                    )
                    try:
                        ss._dispatch_closed_tag(
                            "artifact",
                            _artifact_call["opening_tag"],
                            _artifact_call["body"],
                            _artifact_call["full_text"],
                        )
                    except Exception as _art_ex:
                        trace_exception(_art_ex)
                        err = _sanitize_host_paths(
                            f"Artifact dispatch failed for '{tool_name[:60]}': {_art_ex}"
                        )
                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": tool_name,
                                "success": False,
                                "output": "",
                                "error": err,
                            })
                        return {"tool_results": [{
                            "tool_call_id": tool_call_id,
                            "content": json.dumps({"success": False, "error": err}),
                        }]}
                    if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                        _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                            "tool_name": "artifact",
                            "success": True,
                            "output": _artifact_call["opening_tag"],
                            "error": None,
                        })
                    return {"tool_results": [{
                        "tool_call_id": tool_call_id,
                        "content": json.dumps({
                            "success": True,
                            "note": (
                                "Artefact accepted and written. Artefacts are XML tags, "
                                "not tools — emit <artifact name=\"...\" type=\"...\">...</artifact> "
                                "directly instead of calling an `artifact` tool."
                            ),
                        }),
                    }]}

                # ── Phantom tool guard ──
                if not active_tools or tool_name not in active_tools:
                    available_str = ", ".join(f"`{t}`" for t in active_tools.keys()) if active_tools else "none"
                    err = (
                        f"Tool '{tool_name}' is not registered in this session. "
                        f"Available tools: {available_str}."
                    )
                    ASCIIColors.warning(f"[ChatMixin][native] Phantom tool call: {tool_name}")
                    if _is_tag_mode:
                        _phantom_block = (
                            f'\n<processing type="tool" title="Tool Execution: {tool_name}">\n'
                            f"* ❌ Tool call blocked: '{tool_name}' is not registered in this session.\n"
                            f"<!-- status:failure -->\n</processing>\n\n"
                        )
                        ai_msg.content += _phantom_block
                        _cb(callback, _phantom_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                        _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                            "tool_name": tool_name,
                            "success": False,
                            "output": "",
                            "error": err,
                        })
                    return {"tool_results": [{
                        "tool_call_id": tool_call_id,
                        "content": json.dumps({"success": False, "error": err}),
                    }]}

                # ── MEMORY TAG AS TOOL INTERCEPTION (NATIVE PATH) ──
                # Mirrors the XML <tool> guard: memory tags (memory_search,
                # mem_new, …) are infrastructure tags, NEVER tools. The native
                # tool-calling channel must not execute them via a registered
                # callable (which may not exist / crash); intercept, emit a
                # failure TOOL_END, and feed the correct inline-tag usage back
                # so the model recovers on the next round.
                if tool_name.lower() in _FORBIDDEN_TOOL_NAMES:
                    ASCIIColors.error(
                        f"[ChatMixin][native] LLM attempted to call memory tag "
                        f"'{tool_name}' as a tool. Blocking and correcting."
                    )
                    _is_search_tag = "search" in tool_name.lower()
                    if _is_search_tag:
                        _q_hint = tool_params.get("query") if isinstance(tool_params, dict) else ""
                        _search_query = str(_q_hint or "").strip()
                        _usage = (
                            f'<mem_search query="{_search_query}" />'
                            if _search_query
                            else '<mem_search query="your search terms" />'
                        )
                    else:
                        _usage = f'<{tool_name if tool_name.startswith("mem_") else "mem_" + tool_name.split("memory_", 1)[-1]} ... />'
                    _err = (
                        f"'{tool_name}' is a MEMORY SYSTEM TAG, not a tool. "
                        f"Use the XML tag directly instead: {_usage}"
                    )
                    if _is_tag_mode:
                        _block = (
                            f'\n<processing type="tool" title="Tool Execution: {tool_name}">\n'
                            f"* Tool call blocked: {_err}\n"
                            f"<!-- status:failure -->\n</processing>\n\n"
                        )
                        ai_msg.content += _block
                        _cb(callback, _block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                        _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                            "tool_name": tool_name,
                            "success": False,
                            "output": "",
                            "error": _err,
                        })
                    return {"tool_results": [{
                        "tool_call_id": tool_call_id,
                        "content": json.dumps({
                            "success": False,
                            "error": _err,
                            "hint": (
                                "Memory tags are emitted directly as XML tags, "
                                "not through the tool channel. Re-emit the correct "
                                f"tag: {_usage}"
                            ),
                        }),
                    }]}

                # ── NATIVE-MODE IDENTICAL-CALL BREAKER ──
                # The binding runs its own tool loop (`_run_tool_loop`) and calls
                # back here per tool call. This path never reaches the XML
                # dispatch guard block, so a model that re-emits the SAME call
                # would execute it on every round until the budget runs out.
                # Count exact repeats keyed on the canonical (name, params):
                #   • 2nd identical call   → skip execution, feed a hard STOP
                #                            correction so the model changes tack;
                #   • 3rd+ identical call  → return empty tool_results, which
                #                            makes the binding's loop `break`
                #                            (see `if not tool_results: break`).
                # Observation tools (screenshots etc.) are legitimately
                # repeatable and exempt.
                _native_key = None
                try:
                    _native_key = f"{tool_name}::{_canonicalize_tool_params(tool_params)}"
                except Exception:
                    _native_key = f"{tool_name}::{json.dumps(tool_params, sort_keys=True, default=str)}"
                if tool_name not in _REPEATABLE_OBSERVATION_TOOLS:
                    # An intervening DIFFERENT call means the agent made progress,
                    # so the new call starts a fresh run — clear the stale counts
                    # (mirrors the XML path's consecutive_identical_calls.clear()).
                    if (
                        _native_repeat_last_key[0] is not None
                        and _native_repeat_last_key[0] != _native_key
                    ):
                        _native_repeat_counts.clear()
                    _native_repeat_last_key[0] = _native_key
                    _native_repeat_counts[_native_key] = (
                        _native_repeat_counts.get(_native_key, 0) + 1
                    )
                    _native_attempt = _native_repeat_counts[_native_key]
                    if _native_attempt >= 3:
                        ASCIIColors.error(
                            f"[ChatMixin][native] Identical tool call '{tool_name}' "
                            f"repeated {_native_attempt} times unchanged. Terminating the "
                            f"native tool loop to prevent an infinite repetition."
                        )
                        if _is_tag_mode:
                            _term_block = (
                                f'\n<processing type="tool" title="Tool Execution: {tool_name}">\n'
                                f"* ⛔ Repeated identical call terminated: '{tool_name}' was "
                                f"requested {_native_attempt} times with identical parameters "
                                f"and unchanged results. The turn is ending to prevent an "
                                f"infinite loop.\n"
                                f"<!-- status:failure -->\n</processing>\n\n"
                            )
                            ai_msg.content += _term_block
                            _cb(callback, _term_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": tool_name,
                                "success": False,
                                "output": "",
                                "error": "Repeated identical tool call; loop terminated.",
                            })
                        # Empty tool_results → binding loop breaks.
                        return {"tool_results": []}
                    if _native_attempt == 2:
                        ASCIIColors.warning(
                            f"[ChatMixin][native] Identical tool call '{tool_name}' "
                            f"re-issued unchanged; skipping execution and injecting a "
                            f"STOP correction."
                        )
                        if _is_tag_mode:
                            _corr_block = (
                                f'\n<processing type="tool" title="Tool Execution: {tool_name}">\n'
                                f"* ⚠️ Duplicate call intercepted: '{tool_name}' was already "
                                f"executed with these exact parameters; its result is already "
                                f"in your context. Re-execution skipped.\n"
                                f"<!-- status:failure -->\n</processing>\n\n"
                            )
                            ai_msg.content += _corr_block
                            _cb(callback, _corr_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": tool_name,
                                "success": False,
                                "output": "",
                                "error": "Duplicate identical tool call intercepted.",
                            })
                        return {"tool_results": [{
                            "tool_call_id": tool_call_id,
                            "content": json.dumps({
                                "success": False,
                                "error": (
                                    f"DUPLICATE CALL BLOCKED: you already executed "
                                    f"'{tool_name}' with these EXACT parameters and its "
                                    f"result is already in your context. Do NOT call it "
                                    f"again. Analyze the data you already have and produce "
                                    f"your final answer, take a materially different "
                                    f"action, or tell the user the task cannot proceed."
                                ),
                            }),
                        }]}

                # ── ⊘ EMPTY-ARGUMENTS SELF-HEAL GUARD ──
                # The native wire can deliver an EMPTY or unusable `arguments`
                # payload (small/quantized models routinely emit `arguments: ""`
                # or malformed JSON, and `_generate_one_round` folds that into
                # `{}` or `{"raw": "<junk>"}`). Dispatching such a call hands the
                # tool an empty mapping and dead-ends on its own "the 'x'
                # parameter is empty" error — a failure the tool cannot recover
                # from, so the whole turn stalls.
                #
                # When the tool's schema declares REQUIRED parameters that are
                # missing/blank, do NOT dispatch: return a structured correction
                # naming every required parameter so the model retries with real
                # values. This is schema-driven, so it heals EVERY tool — not
                # just the Python executors. It is placed AFTER the repeat
                # breakers (an empty call is never "repeatable progress") and
                # BEFORE any UI emission, so no misleading start event fires.
                _missing_required = _missing_required_tool_params(
                    active_tools.get(tool_name), tool_params
                )
                if _missing_required:
                    _schema_params = (active_tools.get(tool_name) or {}).get("parameters") or []
                    _param_hints: List[str] = []
                    for _entry in _schema_params:
                        if not isinstance(_entry, Mapping):
                            continue
                        _pname = _entry.get("name")
                        if _pname in _missing_required:
                            _ptype = str(_entry.get("type", "string") or "string")
                            _pdesc = str(_entry.get("description", "") or "").strip()
                            _hint = f"`{_pname}` ({_ptype})"
                            if _pdesc:
                                _hint += f": {_pdesc}"
                            _param_hints.append(_hint)
                    _hint_text = (
                        "; ".join(_param_hints)
                        if _param_hints
                        else ", ".join(f"`{n}`" for n in _missing_required)
                    )
                    _err = (
                        f"EMPTY ARGUMENTS BLOCKED: a call to '{tool_name}' arrived "
                        f"without its required parameter(s): "
                        f"{', '.join('`' + n + '`' for n in _missing_required)}. "
                        f"The tool was NOT executed. Re-issue the call supplying "
                        f"all required parameters — {_hint_text}. "
                        f"IMPORTANT: pass each parameter as its OWN XML child tag "
                        f"(e.g. `<{_missing_required[0]}>value</{_missing_required[0]}>`) — "
                        f"do NOT use a JSON `params=` attribute or a JSON body, both are ignored."
                    )
                    ASCIIColors.warning(
                        f"[ChatMixin][native] Empty-arguments call to '{tool_name}' "
                        f"blocked; missing required: {_missing_required}."
                    )
                    # ── 🔁 RESET THE IDENTICAL-CALL BREAKER ──
                    # The identical-call breaker above keys on the params the
                    # model ACTUALLY emitted (not the tool's real schema). A
                    # model that keeps re-emitting the same malformed payload
                    # (e.g. `{"parameter": ...}` instead of the required
                    # `file_path`) produces the SAME canonical key on every
                    # retry, so the breaker's counter would climb 1→2→3 and
                    # hard-terminate the turn with `return {"tool_results": []}`
                    # — silently, with NO `</done>` — even though THIS guard is
                    # actively healing the call. Clearing the breaker on every
                    # empty-args interception lets the model's corrected retry
                    # start from a clean slate instead of being killed by the
                    # very self-heal path that is trying to save it.
                    _native_repeat_counts.clear()
                    _native_repeat_last_key[0] = None
                    if _is_tag_mode:
                        _empty_block = (
                            f'\n<processing type="tool" title="Tool Execution: {tool_name}">\n'
                            f"### 🔧 Tool Call: `{tool_name}`\n"
                            f"* ⛔ Not executed: required parameter(s) missing — "
                            f"{', '.join(_missing_required)}.\n"
                            f"<!-- status:failure -->\n</processing>\n\n"
                        )
                        ai_msg.content += _empty_block
                        _cb(callback, _empty_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        self._flush_pending_artifact_card_tags(ai_msg)
                    if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                        _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_START, {
                            "tool_name": tool_name,
                            "parameters": tool_params,
                        })
                        _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                            "tool_name": tool_name,
                            "success": False,
                            "output": "",
                            "error": _err,
                        })
                    return {"tool_results": [{
                        "tool_call_id": tool_call_id,
                        "content": json.dumps({"success": False, "error": _err}),
                    }]}

                # ── Emit UI start events (tag mode writes the block, callback mode emits structured) ──
                if _is_tag_mode:
                    _escaped_params = html.escape(json.dumps(tool_params, default=str))
                    _tool_open = (
                        f'\n<processing type="tool" title="Tool Execution: {tool_name}" '
                        f'params="{_escaped_params}">\n'
                        f"### 🔧 Tool Call: `{tool_name}`\n"
                        f"* ⏳ Executing '{tool_name}'...\n"
                    )
                    ai_msg.content += _tool_open
                    _cb(callback, _tool_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                    _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_START, {
                        "tool_name": tool_name,
                        "parameters": tool_params,
                    })

                # ── Execute: LCP path or direct-callable path ──
                _lcp = getattr(self.lollmsClient, "tools", None) if self.lollmsClient else None
                try:
                    if "callable" not in active_tools[tool_name]:
                        # LCP binding execution
                        if _lcp and hasattr(_lcp, "execute_tool"):
                            _old_cwd = os.getcwd()
                            if getattr(self, "workspace_data_path", None):
                                _ws = Path(self.workspace_data_path)
                            else:
                                _base_ws = Path(self.workspace_path) if getattr(self, "workspace_path", None) else Path("./data_workspace")
                                _ws = _base_ws / self.id / "workspace_data"
                            _ws.mkdir(parents=True, exist_ok=True)
                            try:
                                os.chdir(str(_ws.resolve()))
                                # Debounced: no-op if artifacts were already
                                # materialized at the current workspace revision.
                                self._maybe_sync_active_artifacts_to_disk()
                                _files_before = (
                                    _snapshot_workspace(Path(_ws.resolve()))
                                    if _tool_may_write_files(tool_name) else {}
                                )
                                exec_kwargs: Dict[str, Any] = {}
                                try:
                                    sig = inspect.signature(_lcp.execute_tool)
                                    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                                    if "tool_context" in sig.parameters or has_var_kw:
                                        exec_kwargs["tool_context"] = _tool_context
                                    if "lollms_client_instance" in sig.parameters or has_var_kw:
                                        exec_kwargs["lollms_client_instance"] = self.lollmsClient
                                    if "discussion_instance" in sig.parameters or has_var_kw:
                                        exec_kwargs["discussion_instance"] = self
                                except (ValueError, TypeError):
                                    pass
                                # Record read evidence so the fabricated-doc guard
                                # knows a real inspection happened.
                                if _READ_EVIDENCE_TOOL_RE.search(str(tool_name or "")):
                                    _ev = getattr(self, "_session_read_evidence", None)
                                    if _ev is None:
                                        _ev = set()
                                        object.__setattr__(self, "_session_read_evidence", _ev)
                                    _ev.add(str(tool_name))
                                tool_res = _lcp.execute_tool(tool_name, tool_params, **exec_kwargs)
                                if _tool_may_write_files(tool_name):
                                    _files_after = _snapshot_workspace(Path(_ws.resolve()))
                                    try:
                                        self._sync_tool_artifacts(tool_name, _files_before, _files_after, callback)
                                    except Exception as sync_ex:
                                        trace_exception(sync_ex)
                            finally:
                                os.chdir(_old_cwd)
                        else:
                            tool_res = {
                                "success": False,
                                "error": f"Tool '{tool_name}' has no callable and no LCP binding is available.",
                            }
                    else:
                        # Direct-callable execution
                        self._maybe_sync_active_artifacts_to_disk()
                        _old_cwd = os.getcwd()
                        if getattr(self, "workspace_data_path", None):
                            _ws = Path(self.workspace_data_path)
                        else:
                            _base_ws = Path(self.workspace_path) if getattr(self, "workspace_path", None) else Path("./data_workspace")
                            _ws = _base_ws / self.id / "workspace_data"
                        _ws.mkdir(parents=True, exist_ok=True)
                        try:
                            os.chdir(str(_ws.resolve()))
                            _files_before = (
                                _snapshot_workspace(Path(_ws.resolve()))
                                if _tool_may_write_files(tool_name) else {}
                            )
                            call_kwargs = dict(tool_params)
                            try:
                                _sig = inspect.signature(active_tools[tool_name]["callable"])
                                _has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig.parameters.values())
                                if "discussion_instance" in _sig.parameters or _has_var_kw:
                                    call_kwargs["discussion_instance"] = self
                                if "lollms_client_instance" in _sig.parameters or _has_var_kw:
                                    call_kwargs["lollms_client_instance"] = self.lollmsClient
                                if "tool_context" in _sig.parameters or _has_var_kw:
                                    call_kwargs["tool_context"] = _tool_context
                                if not _has_var_kw:
                                    accepted = set(_sig.parameters.keys())
                                    call_kwargs = {k: v for k, v in call_kwargs.items() if k in accepted}
                            except (ValueError, TypeError):
                                pass
                            tool_res = active_tools[tool_name]["callable"](**call_kwargs)
                            if _tool_may_write_files(tool_name):
                                _files_after = _snapshot_workspace(Path(_ws.resolve()))
                                try:
                                    self._sync_tool_artifacts(tool_name, _files_before, _files_after, callback)
                                except Exception as sync_ex:
                                    trace_exception(sync_ex)
                        finally:
                            os.chdir(_old_cwd)
                except Exception as exec_ex:
                    trace_exception(exec_ex)
                    _tb = _sanitize_host_paths(traceback.format_exc())
                    ASCIIColors.error(
                        f"[LOLLMS_DEBUG][native-tool-crash] tool='{tool_name}' "
                        f"params={json.dumps(tool_params, default=str)[:500]} "
                        f"error={exec_ex!r}"
                    )
                    ASCIIColors.error(f"[LOLLMS_DEBUG][native-tool-crash] traceback:\n{_tb}")
                    tool_res = {
                        "success": False,
                        "error": _sanitize_host_paths(str(exec_ex)),
                        "traceback": _tb,
                    }

                # ── Normalize result ──
                if tool_res is None:
                    tool_res = {"success": False, "error": f"Tool '{tool_name}' produced no result."}

                is_failure = False
                if isinstance(tool_res, dict):
                    is_failure = (
                        tool_res.get("success") is False
                        or bool(tool_res.get("error"))
                        or tool_res.get("status_code", 200) not in (200, 201)
                    )
                tool_success = not is_failure

                try:
                    clean_result_str = _sanitize_tool_result(tool_res, client=self.lollmsClient)
                except Exception:
                    clean_result_str = str(tool_res)

                # ── Extract sources ──
                try:
                    for t_src in _extract_sources_from_tool_result(tool_name, tool_params, tool_res):
                        if not any(
                            (t_src.get("url") and t_src["url"] == cs.get("url"))
                            or (t_src.get("title") == cs.get("title") and t_src.get("snippet") == cs.get("snippet"))
                            for cs in collected_sources
                        ):
                            t_src["id"] = len(collected_sources) + 1
                            t_src["index"] = t_src["id"]
                            collected_sources.append(t_src)
                except Exception:
                    pass

                # ── Bookkeeping ──
                try:
                    tool_calls_this_turn.append({
                        "name": tool_name,
                        "params": tool_params,
                        "result": {"output": _sanitize_host_paths(clean_result_str), "success": tool_success},
                    })
                    turn_actions_log.append({
                        "action": "tool_call",
                        "tool_name": tool_name,
                        "success": tool_success,
                        "round": round_count,
                    })
                except Exception:
                    pass

                # ── Emit UI end events (tag mode closes the block, callback mode emits structured) ──
                if _is_tag_mode:
                    _status_meta = "success" if tool_success else "failure"
                    _status_line = (
                        f"* ✅ Completed execution of '{tool_name}' successfully.\n"
                        if tool_success else
                        f"* ❌ Tool '{tool_name}' failed.\n"
                    )
                    _preview = _build_windowed_output_preview(clean_result_str or "")
                    if _preview:
                        _details = f"Output Logs:\n{_preview}\n"
                    else:
                        _details = ""
                    _tool_close = (
                        f"{_status_line}{_details}"
                        f"<!-- status:{_status_meta} -->\n</processing>\n\n"
                    )
                    ai_msg.content += _tool_close
                    _cb(callback, _tool_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    # Flush artifact-card anchors OUTSIDE the (now closed)
                    # processing block so they render as cards, never as tools.
                    self._flush_pending_artifact_card_tags(ai_msg)
                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                    _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                        "tool_name": tool_name,
                        "parameters": tool_params,
                        "success": tool_success,
                        "output": clean_result_str,
                        "error": tool_res.get("error") if isinstance(tool_res, dict) else None,
                    })

                # ── Return tool_results for the binding's internal loop ──
                return {"tool_results": [{
                    "tool_call_id": tool_call_id,
                    "content": clean_result_str,
                }]}

            # `_snapshot_workspace` is now a class-level @staticmethod —
            # exposed locally as an alias so existing call sites are unchanged.
            _snapshot_workspace = self._snapshot_workspace

            def _inline_relay(chunk, msg_type=None, meta=None):
                """Streaming relay — the LIVE tap between the LLM binding and
                the StreamState parser.

                DELIBERATE NESTING: captures ss (StreamState), native_tools_enabled,
                debug_enabled, raw_llm_output_buffer, _t_gen_start, _execute_native_tool_call,
                and self. These are per-round, per-turn mutable render targets that
                cannot be passed through a static method without duplicating the
                work the binding's streaming protocol already does at every chunk.
                """
                # Check cancellation on EVERY token chunk
                if self.is_generation_cancelled():
                    return False  # Signal to stop generation

                if msg_type is not None and msg_type != MSG_TYPE.MSG_TYPE_CHUNK:
                    return ss.passthrough(chunk, msg_type, meta)
                if isinstance(chunk, str):
                    if debug_enabled:
                        raw_llm_output_buffer[0] += chunk
                    # ── ⏱️ TIME TO FIRST TOKEN (TTFT) ──
                    if not getattr(self, "_ttft_logged", True) and chunk:
                        ttft = time.perf_counter() - _t_gen_start
                        _dbg(f"[TTFT] First token received in {ttft:.3f} s.")
                        object.__setattr__(self, "_ttft_logged", True)
                        if getattr(self, "_warmup_model_pending", False):
                            object.__setattr__(self, "_warmup_model_pending", False)
                            _emit_warmup(
                                callback,
                                event_mode,
                                stage="first_token",
                                status="ready",
                                detail=f"({ttft:.1f}s)",
                                round_id=round_count,
                                elapsed_s=time.perf_counter() - _warmup_t0,
                            )

                    # ── 🧩 NATIVE TOOL-CALL INTERCEPTION ──
                    # Bindings hand us the SAME fully-XML grammar the custom
                    # tier uses, so one codec parses both paths.
                    tool_call_id = (meta or {}).get("tool_call_id") if isinstance(meta, dict) else None
                    if native_tools_enabled and tool_call_id:
                        stripped = chunk.strip()
                        if stripped.startswith("<tool") and stripped.endswith("</tool>"):
                            try:
                                parsed_native = parse_tool_call_text(stripped)
                            except Exception:
                                parsed_native = None
                            if not parsed_native or not str(parsed_native.get("name") or "").strip():
                                ASCIIColors.warning(
                                    f"[ChatMixin][native] Malformed tool payload from binding: {stripped[:200]!r}"
                                )
                                return {"tool_results": [{
                                    "tool_call_id": tool_call_id,
                                    "content": json.dumps({"success": False, "error": "Malformed tool payload"}),
                                }]}
                            tool_name = str(parsed_native.get("name") or "").strip()
                            tool_params = parsed_native.get("parameters") or {}
                            if not isinstance(tool_params, dict):
                                tool_params = {}
                            try:
                                executed_native_tool_ids.add(str(tool_call_id))
                            except Exception:
                                pass
                            return _execute_native_tool_call(tool_name, tool_params, tool_call_id)
                        # Binding sent a tool_call_id but not a <tool> payload —
                        # treat as opaque text (should not happen with conformant
                        # bindings; log and pass through).
                        ASCIIColors.warning(
                            f"[ChatMixin][native] tool_call_id={tool_call_id} received without <tool> payload. "
                            "Falling back to stream feed."
                        )

                    if meta and meta.get("was_processed"):
                        return True
                    return ss.feed(chunk)
                return True

            # Sanitize kwargs to prevent duplicate argument passing
            gen_kwargs = {k: v for k, v in kwargs.items() if k not in ("streaming_callback", "temperature", "stream", "think", "reasoning_effort", "reasoning_summary", "web_search", "internet_search", "enable_web_search", "enable_internet_search")}
            is_thinking_off = (think is False and reasoning_effort is None) or reasoning_effort in ("none", "off", "disabled", "false", "0")
            if is_thinking_off:
                gen_kwargs["think"] = False
                gen_kwargs["reasoning_effort"] = None
                m_name = getattr(getattr(self.lollmsClient, "llm", None), "model_name", "") or ""
                extra_b = gen_kwargs.setdefault("extra_body", {})
                if isinstance(extra_b, dict):
                    extra_b.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
                    extra_b.setdefault("chat_template_kwargs", {})["thinking"] = False
                    if "glm" in m_name.lower():
                        extra_b["thinking"] = {"type": "disabled"}
                    else:
                        extra_b["thinking"] = False
            else:
                if think is not None:
                    gen_kwargs["think"] = think
                if reasoning_effort is not None:
                    gen_kwargs["reasoning_effort"] = reasoning_effort
                if reasoning_summary is not None:
                    gen_kwargs["reasoning_summary"] = reasoning_summary

            _dbg(
                f"[ChatMixin.chat] Round {round_count}: think={gen_kwargs.get('think')}, "
                f"reasoning_effort={gen_kwargs.get('reasoning_effort')}"
            )

            if dynamic_effort:
                if round_count == 1:
                    if reasoning_effort:
                        current_effort_val = str(reasoning_effort).strip().lower()
                        gen_kwargs["reasoning_effort"] = current_effort_val
                        gen_kwargs["think"] = current_effort_val not in ("none", "off", "0", "disabled", "false")
                    else:
                        gen_kwargs["reasoning_effort"] = "none"
                        gen_kwargs["think"] = False
                else:
                    gen_kwargs["reasoning_effort"] = active_reasoning_effort
                    gen_kwargs["think"] = active_think_flag

            # ── 📊 CONTEXT FILL TELEMETRY & AUTO-COMPACTION GATE (CACHED O(1) LOOKUP) ──
            try:
                total_tokens = 0
                if self.lollmsClient:
                    for msg in messages_list:
                        content = msg.get("content", "") if isinstance(msg, dict) else ""
                        if isinstance(content, str):
                            total_tokens += self._count_msg_tokens_cached(content)
                        elif isinstance(content, list):
                            for part in content:
                                if isinstance(part, dict) and part.get("type") == "text":
                                    total_tokens += self._count_msg_tokens_cached(part.get("text", ""))

                max_ctx = 4096
                if self.lollmsClient and hasattr(self.lollmsClient, "get_ctx_size"):
                    max_ctx = self.lollmsClient.get_ctx_size() or max_ctx

                if max_ctx > 1:
                    fill_pct = (total_tokens / max_ctx) * 100.0
                    _dbg(f"[Context] Round {round_count} fill: {total_tokens}/{max_ctx} tokens ({fill_pct:.1f}%)")

                    norm_thresh = context_compaction_threshold if context_compaction_threshold <= 1.0 else context_compaction_threshold / 100.0
                    thresh_pct = norm_thresh * 100.0

                    # ── 🧠 HEURISTIC CONTEXT COMPRESSION (per-round, default 95%) ──
                    # Independent of the LLM-based Fast Compactor above: when the
                    # fill crosses the compression threshold, run the deterministic
                    # CompressionMixin pass (image cap → file unload → chunked
                    # history fold). It only needs a summarizer when history folding
                    # is required; the summary callback routes through the same
                    # _summ_cb_if_available helper used elsewhere in this loop.
                    _cc_thresh = (
                        context_compression_threshold
                        if context_compression_threshold <= 1.0
                        else context_compression_threshold / 100.0
                    )
                    if (fill_pct >= _cc_thresh * 100.0
                            and not was_cancelled
                            and len(virtual_history) > 4):
                        try:
                            _cc_res = self.compress_context(
                                threshold=_cc_thresh,
                                force=False,
                                strategy="auto",
                                branch_tip_id=current_branch_tip,
                                summarize_fn=_summ_cb_if_available(self.lollmsClient),
                                callback=callback,
                                event_mode=event_mode,
                            )
                            if _cc_res.get("status") == "applied":
                                _dbg(
                                    f"[Context] Heuristic compression applied round {round_count}: "
                                    f"freed={_cc_res.get('freed_chars')} chars, "
                                    f"folded={_cc_res.get('message_count')} msgs, "
                                    f"chunks={_cc_res.get('chunk_count')}"
                                )
                                # The folded history must be reflected in the live
                                # virtual_history so the NEXT round's prompt (and the
                                # pre-generation check below) uses it. Pass the
                                # summarizer through so the fold carries a real
                                # synopsis, and drive it via the accepted kwargs.
                                _maybe_fold_virtual_history_in_place(
                                    virtual_history,
                                    _summ_cb_if_available(self.lollmsClient),
                                    force=True,
                                )
                        except Exception as _cc_exc:
                            _dbg(f"[Context] Heuristic compression failed (non-fatal): {_cc_exc}")


                    # ── 🛡️ MIMICRY-RETRY COMPACTION GATE ──
                    _last_vh_is_mimicry_correction = False
                    try:
                        for _vh_entry in virtual_history[-3:]:
                            _vh_entry_content = (
                                _vh_entry.get("content")
                                if isinstance(_vh_entry, dict)
                                else getattr(_vh_entry, "content", None)
                            )
                            if _vh_entry_content and "SYSTEM MARKER MIMICRY DETECTED" in str(_vh_entry_content):
                                _last_vh_is_mimicry_correction = True
                                break
                    except Exception:
                        _last_vh_is_mimicry_correction = False

                    if fill_pct >= thresh_pct and not was_cancelled and len(virtual_history) > 4 and not _last_vh_is_mimicry_correction:
                        ASCIIColors.warning(
                            f"[ChatMixin] 🚨 Context fill at {fill_pct:.1f}% >= {thresh_pct:.0f}%. "
                            "Triggering Fast Compactor Agent to lock files and compact history..."
                        )

                        all_raw_arts = self.artefacts._get_all_raw() if getattr(self, "artefacts", None) else []
                        loaded_arts = [
                            a for a in all_raw_arts
                            if a.get("visibility") == ArtefactVisibility.FULL and not a.get("title", "").endswith("::images")
                        ]
                        pinned_titles = {
                            a.get("title", "") for a in all_raw_arts
                            if a.get("visibility") == ArtefactVisibility.PINNED
                        }

                        history_dicts = [
                            {
                                "role": _vh_sender_type(vh),
                                "content": vh.get("content", "") if isinstance(vh, dict) else getattr(vh, "content", ""),
                            }
                            for vh in virtual_history
                        ]

                        compaction_res = _core_run_fast_context_compaction(
                            client=self.lollmsClient,
                            task=user_message,
                            loaded_files=loaded_arts,
                            pinned_files=pinned_titles,
                            history_items=history_dicts,
                            fill_pct=fill_pct,
                            threshold_pct=thresh_pct,
                        )

                        files_to_lock = compaction_res.get("files_to_lock", [])
                        history_summary = compaction_res.get("history_summary", "").strip()

                        for f_title in files_to_lock:
                            self.artefacts.set_visibility(f_title, ArtefactVisibility.TREE_LOCKED)

                        if history_summary and len(virtual_history) > 1:
                            virtual_history.clear()
                            virtual_history.append(SimpleNamespace(
                                sender_type="user",
                                content=(
                                    f"[SYSTEM: CONTEXT AUTO-COMPACTED ({fill_pct:.1f}% >= {thresh_pct:.0f}%)]\n"
                                    f"Previous tool execution transcripts were summarized to prevent server disconnect:\n\n"
                                    f"{history_summary}\n\n"
                                    f"Continue your task based on this summary. If finished, output <done/>."
                                )
                            ))

                        if callback:
                            _cb(
                                callback,
                                f"\n\n🧹 [Context Health Guard: {fill_pct:.1f}% >= {thresh_pct:.0f}%] "
                                f"Locked {len(files_to_lock)} file(s) and compacted history to prevent backend disconnect.\n\n",
                                MSG_TYPE.MSG_TYPE_INFO,
                                {"type": "context_compression", "locked_files": files_to_lock, "fill_pct": fill_pct},
                            )

                        messages_list = self.export(
                            format_type="openai_chat",
                            branch_tip_id=current_branch_tip,
                            suppress_system_prompt=False,
                            suppress_images=suppress_images,
                            virtual_history=virtual_history,
                            debug=debug_enabled,
                            system_prompt_override=current_system_prompt,
                        )

            except Exception as ctx_err:
                ASCIIColors.warning(f"[Context] Failed to calculate context fill: {ctx_err}")

            # Execute generation turn (streams and appends to the existing ai_msg.content directly)
            _dbg(f"[Trace] Starting generation for round {round_count}...")
            _t_gen_start = time.perf_counter()
            object.__setattr__(self, "_ttft_logged", False)
            round_connection_error = None

            # All client-side preparation is done — the wait from here on is the
            # model's (load / prefill). Narrate it so the app can show a real
            # "waiting for the model" stage instead of a bare spinner.
            _warmup_round_id = round_count
            _warmup("model", "start", detail=f"round {round_count}")
            object.__setattr__(self, "_warmup_model_pending", True)

            # ── PRE-GENERATION CONTEXT CHECK (R35 requirement #2) ──────────
            # The per-round gate above runs on the round-loop head (before the
            # prompt is assembled). We ALSO check right before text generation,
            # NOW that `messages_list` is fully built, so the decision is made
            # against the actual full context — including the native tool schema
            # the binding will send. When the estimate crosses the threshold we
            # fold the in-memory `virtual_history` (the real wire context), which
            # is the most accurate possible point to compress. We never mutate
            # the round's live `messages_list` beyond the fold the helper does.
            try:
                if messages_list and len(messages_list) > 2:
                    # Reflect the CONTEXT STRUCTURE, not a raw list length:
                    # messages_list carries the system prompt + artefact/tool
                    # scaffolding, while virtual_history is the live transcript.
                    # Compare the transcript against itself so a no-op fold is
                    # never mistaken for a real compression (that stale
                    # comparison rebuilt the wire context every round and
                    # re-narrated compression with nothing to compress).
                    _pre_vh_before = len(virtual_history)
                    _will_fold = _pre_vh_before > 8
                    if _will_fold:
                        _warmup("compression", "start")
                    _folded = _maybe_fold_virtual_history_in_place(
                        virtual_history,
                        _summ_cb_if_available(self.lollmsClient),
                    )
                    if _folded:
                        # Rebuild the wire context from the now-folded virtual
                        # history so the generation call actually SEES the
                        # compressed messages (the stale list was the crash cause).
                        messages_list = self.export(
                            format_type="openai_chat",
                            branch_tip_id=current_branch_tip,
                            suppress_system_prompt=False,
                            suppress_images=suppress_images,
                            virtual_history=virtual_history,
                            debug=debug_enabled,
                            system_prompt_override=current_system_prompt,
                        )
                        _warmup(
                            "compression", "done",
                            detail=f"({_folded} msg folded)",
                        )
                        _dbg(
                            f"[Context] Pre-generation fold: "
                            f"{_pre_vh_before} -> {len(virtual_history)} "
                            f"transcript message(s) (wire context rebuilt)."
                        )
            except Exception as _pre_ctx_err:
                _dbg(f"[Context] Pre-generation compression check failed: {_pre_ctx_err}")

            try:
                _native_call_kwargs: Dict[str, Any] = {}
                if native_tools_enabled and native_tools_schema:
                    _native_call_kwargs["tools"] = native_tools_schema
                    _native_call_kwargs["tool_choice"] = "auto"
                    # ── 🔁 FORWARD THE CHAT-LEVEL ROUND BUDGET TO THE NATIVE LOOP ──
                    if is_infinite_rounds:
                        _native_call_kwargs["max_tool_rounds"] = _MAX_TOOL_ROUNDS_CEILING
                    else:
                        _native_call_kwargs["max_tool_rounds"] = int(resolved_max_rounds)
                gen_res = self.lollmsClient.generate_from_messages(
                    messages=messages_list,
                    images=round_images if round_images else None,
                    stream=True,
                    temperature=round_temperature,
                    streaming_callback=_inline_relay,
                    **_native_call_kwargs,
                    **gen_kwargs
                )

                # ── TTI ARTEFACT PERSISTENCE & STREAMING GATE (REVISED) ──
                detected_artefact_id = None

                # Normalize response (handle both dict and string wrappers)
                res_dict: Dict[str, Any] = {}
                if isinstance(gen_res, dict):
                    res_dict = gen_res
                elif isinstance(gen_res, str):
                    try:
                        parsed = json.loads(gen_res)
                        if isinstance(parsed, dict):
                            res_dict = parsed
                    except json.JSONDecodeError:
                        pass

                # 1. Extract Binary Payload
                # Prioritize bytes; fall back to base64 list if bytes empty.
                binary_payload: bytes = res_dict.get("image_bytes") or res_dict.get("image_b64")
                if not binary_payload:
                    # Fallback: check for 'images' list containing base64 strings
                    list_imgs = res_dict.get("images", [])
                    if list_imgs and isinstance(list_imgs, list):
                        binary_payload = base64.b64decode(str(list_imgs[0]))

                # 2. Persist and Inject Stream Tag (if payload exists)
                if binary_payload:
                    try:
                        img_bytes = (
                            base64.b64decode(binary_payload) 
                            if isinstance(binary_payload, str) else binary_payload
                        )

                        if img_bytes:
                            art_id = make_image_id()
                            ext = ".png" # Default, could be inferred
                            title = f"Generated Image {art_id[:8]}{ext}"

                            # Persist via ArtefactManager (creates file + DB record)
                            # This returns the record dict containing the ID.
                            art_record = self.artefacts.add(
                                title=title,
                                artefact_type=ArtefactType.IMAGE,
                                content=f"### Image: Generated by AI\n\nPrompt was passed via vision capability.",
                                binary_data=img_bytes,
                                language="python",
                                active=True,
                                visibility=ArtefactVisibility.FULL,
                                commit_message=f"TTI generation via {self.lollmsClient.binding.name}"
                            )
                            detected_artefact_id = art_record.get("id")

                            # ── STREAM INJECTION ──
                            # We must feed the artefact tag into the StreamState tracking system.
                            # This ensures the UI receives a MSG_TYPE_ARTEFACT_BUILD_START event.
                            ss.feed('<artefact name="Generated Image" language="python" type="image">')
                            ss.feed(f"data:image/{ext[1:]};base64,{base64.b64encode(img_bytes).decode('utf-8')}")
                            ss.feed('</artefact>')

                            ASCIIColors.success(f"[TTI] Persisted image artefact: {title} (ID: {detected_artefact_id})")

                            # 3. Update Metadata Safely
                            # Get current metadata (handles ORM object conversion internally)
                            meta = dict(ai_msg.metadata or {})
                            if "image_artefact_ids" not in meta or not isinstance(meta["image_artefact_ids"], list):
                                meta["image_artefact_ids"] = []
                            meta["image_artefact_ids"].append(detected_artefact_id)
                            # Re-assignment triggers SQLAlchemy flag_modified
                            ai_msg.metadata = meta

                            # Ensure touch before commit to flag ORM changes
                            if hasattr(ai_msg, "touch"):
                                ai_msg.touch()
                            if hasattr(self, "touch"):
                                self.touch()
                            self.commit() # Persist immediately to DB/disk

                    except Exception as ex:
                        ASCIIColors.error(f"[TTI] Image persistence failed: {ex}")
                        trace_exception(ex)

                # Existing connection check logic follows...
                if isinstance(gen_res, dict):
                    is_conn_dict, conn_reason_dict = _core_is_connection_or_server_error(gen_res)
                    if is_conn_dict:
                        round_connection_error = conn_reason_dict

                # ── 🛠️ HARVEST NATIVE TOOL CALLS FROM THE BINDING RESPONSE ──
                if native_tools_enabled and isinstance(gen_res, dict):
                    _native_tcs: List[Dict[str, Any]] = []
                    _direct_tcs = gen_res.get("tool_calls")
                    if isinstance(_direct_tcs, list):
                        _native_tcs.extend(_direct_tcs)
                    try:
                        _choices = gen_res.get("choices")
                        if isinstance(_choices, list) and _choices:
                            _msg = _choices[0].get("message") if isinstance(_choices[0], dict) else None
                            if isinstance(_msg, dict):
                                _msg_tcs = _msg.get("tool_calls")
                                if isinstance(_msg_tcs, list):
                                    _native_tcs.extend(_msg_tcs)
                    except Exception:
                        pass

                    for _tc in _native_tcs:
                        if not isinstance(_tc, dict):
                            continue
                        _fn = _tc.get("function") if isinstance(_tc.get("function"), dict) else {}
                        _tc_name = str(_fn.get("name") or _tc.get("name") or "").strip()
                        if not _tc_name:
                            continue
                        _tc_args_raw = _fn.get("arguments") or _tc.get("arguments") or {}
                        if isinstance(_tc_args_raw, str):
                            try:
                                _tc_args = json.loads(_tc_args_raw) if _tc_args_raw.strip() else {}
                            except Exception:
                                _tc_args = {"_raw_arguments": _tc_args_raw}
                        elif isinstance(_tc_args_raw, dict):
                            _tc_args = _tc_args_raw
                        else:
                            _tc_args = {}

                        # ── Recover a call-expression name written into `function.name` ──
                        # Small models sometimes emit the whole Python call as the
                        # native function name (`tool_show_workspace_tree(folder='')`)
                        # with empty `arguments`. Left verbatim, the name matches no
                        # tool, nothing runs, and the model loops forever re-emitting
                        # the same dead call.
                        try:
                            from lollms_client.lollms_tool_call_format import (
                                _normalize_call_expression_head,
                            )
                            _tc_name, _head_params = _normalize_call_expression_head(_tc_name)
                            if _head_params:
                                _merged = dict(_head_params)
                                _merged.update(_tc_args)
                                _tc_args = _merged
                        except Exception:
                            pass

                        # ── ACTUALLY EXECUTE the harvested native call ──
                        # A binding (e.g. llama_cpp_server) may return a native
                        # `tool_calls` array in the response dict instead of
                        # streaming a `<tool>` chunk. The harvest used to record
                        # a fabricated `{success: True, output: ""}` entry WITHOUT
                        # running the tool — so the PROGRESS TRACKER then told the
                        # model "you already did it", no output existed, and the
                        # model re-emitted the identical call forever. Execute it
                        # for real via the native dispatcher and record its actual
                        # result. (`_execute_native_tool_call` emits its own
                        # TOOL_START/TOOL_END, so we do NOT fabricate them here.)
                        _tc_id = str(_tc.get("id") or f"native_{round_count}_{len(tool_calls_this_turn)}")
                        # Skip a call the streaming interception already ran.
                        if _tc_id in executed_native_tool_ids:
                            continue
                        executed_native_tool_ids.add(_tc_id)
                        _exec_out = {"success": True, "output": ""}
                        try:
                            _exec_res = _execute_native_tool_call(_tc_name, _tc_args, _tc_id)
                            _tr_list = (_exec_res or {}).get("tool_results") or []
                            if _tr_list:
                                _raw_content = _tr_list[0].get("content") or ""
                                try:
                                    _parsed_content = json.loads(_raw_content) if _raw_content else {}
                                except Exception:
                                    _parsed_content = {"output": _raw_content}
                                if isinstance(_parsed_content, dict):
                                    _exec_out = {
                                        "success": _parsed_content.get("success", True) is not False
                                        and not _parsed_content.get("error"),
                                        "output": _parsed_content.get("output")
                                        or _parsed_content.get("error")
                                        or _raw_content,
                                    }
                                else:
                                    _exec_out = {"success": True, "output": str(_parsed_content)}
                        except Exception as _tc_ex:
                            _exec_out = {"success": False, "output": str(_tc_ex)}

                        tool_calls_this_turn.append({
                            "name": _tc_name,
                            "params": _tc_args,
                            "result": {
                                "output": _exec_out.get("output", ""),
                                "success": bool(_exec_out.get("success")),
                                "source": "native",
                            },
                        })
                        turn_actions_log.append({
                            "action": "tool_call",
                            "tool_name": _tc_name,
                            "success": bool(_exec_out.get("success")),
                            "round": round_count,
                        })
                    if _native_tcs:
                        _dbg(
                            f"[ChatMixin] Harvested {len(_native_tcs)} native tool call(s) "
                            f"from binding response (round {round_count})."
                        )

                _t_gen_end = time.perf_counter()
                _dbg(f"[Trace] Generation round {round_count} stream completed in {(_t_gen_end - _t_gen_start):.2f} s.")
                if getattr(self, "_warmup_model_pending", False):
                    # Generation ended without ever streaming a token (empty
                    # answer / tool-only response): close the stage so a
                    # progress UI never stays stuck on "waiting for the model".
                    object.__setattr__(self, "_warmup_model_pending", False)
                    _warmup("model", "done")
            except Exception as gen_err:
                _t_gen_end = time.perf_counter()
                ASCIIColors.warning(f"[Trace] Generation round {round_count} failed after {(_t_gen_end - _t_gen_start):.2f} s.")
                if getattr(self, "_warmup_model_pending", False):
                    object.__setattr__(self, "_warmup_model_pending", False)
                    _warmup("model", "done", detail="(generation error)")
                if self.is_generation_cancelled():
                    was_cancelled = True
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="cancelled")
                    break

                is_conn, conn_reason = _core_is_connection_or_server_error(gen_err)
                if is_conn:
                    round_connection_error = conn_reason
                else:
                    if debug_enabled:
                        self._dump_error(
                            error=gen_err,
                            context_desc="LLM Generation Error",
                            round_count=round_count,
                            extra_data={"raw_llm_output": _sanitize_host_paths(raw_llm_output_buffer[0][-4000:])}
                        )
                    raise

            # ── 🛑 BROKEN SERVER & CONSECUTIVE CONNECTION ERROR CIRCUIT BREAKER ──
            if round_connection_error:
                consecutive_connection_errors += 1
                last_connection_error_desc = round_connection_error
                ASCIIColors.warning(
                    f"[ChatMixin] ⚠️ LLM Server connection failure on round {round_count} "
                    f"(consecutive failures: {consecutive_connection_errors}/3): {round_connection_error}"
                )

                if consecutive_connection_errors >= 3:
                    ASCIIColors.error(
                        f"[ChatMixin] 🛑 Server unreachable for 3 consecutive rounds ({last_connection_error_desc}). "
                        f"Aborting agentic loop to preserve round budget."
                    )
                    ai_msg.content = (
                        f"❌ **Server Connection Failure**: Unable to communicate with the LLM backend after 3 consecutive failed attempts.\n\n"
                        f"**Details**: {last_connection_error_desc}\n\n"
                        f"**Action Required**: The LLM server is unresponsive or disconnected. "
                        f"Please check that your server (Ollama, vLLM, OpenAI, LoLLMs, etc.) is running, reachable at the configured address, "
                        f"and has sufficient resources."
                    )
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="connection_error")
                    _persist_round_state()
                    break

                time.sleep(2.0)
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=f"[SYSTEM: Server connection error on round {round_count} ({last_connection_error_desc}). Retrying attempt {consecutive_connection_errors + 1}/3...]"
                ))
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="connection_error")
                _persist_round_state()
                continue
            else:
                consecutive_connection_errors = 0

            # Check cancellation after generation completes
            if self.is_generation_cancelled():
                was_cancelled = True
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="cancelled")
                break

            if debug_enabled and raw_llm_output_buffer[0]:
                try:
                    debug_dir = Path(self.workspace_data_path) / "_debug_dumps"
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    raw_output_log_path = debug_dir / f"raw_llm_output_round_{round_count}.log"
                    with open(raw_output_log_path, "w", encoding="utf-8") as f:
                        f.write("=" * 80 + "\n")
                        f.write(f"🐛 [DEBUG] ROUND {round_count} - RAW LLM STREAM OUTPUT\n")
                        f.write("=" * 80 + "\n\n")
                        f.write(raw_llm_output_buffer[0])
                        f.write("\n\n" + "=" * 80 + "\n")
                except Exception as debug_err:
                    ASCIIColors.warning(f"[ChatMixin] Failed to write raw LLM output log: {debug_err}")

            ss.flush_remaining_buffer()

            # ── 🛑 EMPTY RESPONSE GUARD (0 TOKENS) ──
            # A bare <done/> round is a VALID clean termination, not an error:
            # the model's final answer was already streamed into ai_msg.content
            # on the previous round. Honor the termination signal first.
            raw_round_delta = ss.get_clean_text_so_far()[current_content_length:]
            raw_text_now = re.sub(r'<round\s+id=["\'][^"\']*["\']\s*/?>\n?', '', raw_round_delta, flags=re.IGNORECASE).strip()
            if not raw_text_now and not getattr(ss, "completed_actions", []) and not ss.was_action_dispatched() and not ss.tool_trigger and not getattr(ss, "affected_artefacts", []):
                if ss.was_done_detected():
                    _dbg(
                        "[ChatMixin] Bare <done/> round received after a complete answer. "
                        "Terminating cleanly."
                    )
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="done")
                    break
                # ── 🛡️ EMPTY-ROUND RECOVERY (MIMICRY OR TOOLS-PRESENT) ──
                # A single mimicry-risk class uses this retry path (2-attempt cap):
                # the previous assistant round was artifact-only or empty — the
                # model imitates that empty-prose shape, so a corrective nudge
                # usually fixes it. A lone empty round on a FRESH turn (no prior
                # assistant round) is NOT a mimicry risk and breaks immediately,
                # even when tools are mounted (legacy warn+break behavior).
                _mimicry_risk = self._previous_round_was_artifact_only_or_empty(virtual_history)
                _tools_present = bool(active_tools)
                if _mimicry_risk and self._mimicry_attempt_counts[1] < 2:
                    _tool_context = None
                    if _tools_present:
                        _sample_names = ", ".join(list(active_tools.keys())[:3])
                        _tool_context = (
                            f"You have {len(active_tools)} tools available "
                            f"(e.g., {_sample_names})."
                        )
                    _inject_empty_round_mimicry_correction(tool_context=_tool_context)
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                    try:
                        _persist_round_state()
                    except Exception as persist_err:
                        ASCIIColors.warning(
                            f"[ChatMixin] Round-state persist failed during empty-round "
                            f"recovery: {persist_err}"
                        )
                    continue

                if self._mimicry_attempt_counts[1] >= 2:
                    ASCIIColors.error(
                        "[ChatMixin] Empty-response recovery exhausted — "
                        "terminating after 2 attempts."
                    )
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="empty_response_mimicry")
                    try:
                        _persist_round_state()
                    except Exception as persist_err:
                        ASCIIColors.warning(
                            f"[ChatMixin] Round-state persist failed at empty-response "
                            f"cap: {persist_err}"
                        )
                    break

                _empty_diag = ""
                if _refused_office_libs:
                    _empty_diag = (
                        f" Office libraries {', '.join(_refused_office_libs)} were "
                        "requested but REFUSED by the fail-closed session-flag gate "
                        "(0 tool specs produced). Fix: ensure the chat layer calls "
                        "lcp_binding.set_session_flags({'enable_powerpoint': True, "
                        "'enable_word': True, 'enable_excel': True, ...}) BEFORE the "
                        "mount loop."
                    )
                if active_tools:
                    ASCIIColors.error(
                        f"[ChatMixin] LLM returned 0 tokens with {len(active_tools)} "
                        f"tools mounted — check binding/tool-schema compatibility."
                    )
                else:
                    ASCIIColors.info(
                        "[ChatMixin] Empty round — no mimicry-risk and no tools — "
                        "terminating (legacy path)."
                    )
                ASCIIColors.warning(
                    f"[{getattr(self, 'name', 'Discussion')}] Empty response generated "
                    f"by LLM (0 tokens). Terminating loop.{_empty_diag}"
                )
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="empty_response")
                break

            full_round_text_for_mimicry = ss.get_clean_text_so_far()
            raw_round_text_for_mimicry = full_round_text_for_mimicry[current_content_length:]

            # ── 🛡️ MIMICRY INTERCEPTION & CORRECTION PROTOCOL ──
            _mimic_match = re.search(r'\[🔒SYSTEM_[^\]]+\]', raw_round_text_for_mimicry) or re.search(r'\[🔒SYSTEM_[^\]]+\]', raw_llm_output_buffer[0])
            if _mimic_match:
                self._mimicry_attempt_counts[0] += 1
                ASCIIColors.warning(f"[ChatMixin] System marker mimicry detected (attempt {self._mimicry_attempt_counts[0]}/2).")
                ai_msg.content = re.sub(r'\[🔒SYSTEM_[^\]]+\]', '', ai_msg.content).strip()
                clean_mimic_text = re.sub(r'\[🔒SYSTEM_[^\]]+\]', '', raw_round_text_for_mimicry).strip()

                if self._mimicry_attempt_counts[0] >= 2:
                    ASCIIColors.error(f"[ChatMixin] Repeated mimicry detected ({self._mimicry_attempt_counts[0]} attempts). Breaking loop.")
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="loop_break")
                    _persist_round_state()
                    break

                virtual_history.append(SimpleNamespace(
                    sender_type="assistant",
                    content=clean_mimic_text or "[Attempted to output system marker]"
                ))
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=(
                        "[SYSTEM: SYSTEM MARKER MIMICRY DETECTED. You generated a system placeholder marker like '[🔒SYSTEM_ARTIFACT_ANCHOR:...]' instead of an actual functional tag. "
                        "System markers are read-only anchors and CANNOT create or update files. You MUST use the actual XML tag: `<artifact name=\"...\" type=\"...\">...</artifact>`. "
                        "Do not output placeholders. Output the real tag now.]"
                    )
                ))
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                _persist_round_state()
                continue

            # ── 🚫 ASK-FOR-CODE GUARD (small-model refusal to scout) ──
            # A 4B model often replies "Please provide the code…" and closes
            # with <done/> even though it sits INSIDE the workspace with the
            # read tools mounted. That answer is a non-answer: nudge it, up to
            # 2 times, to actually call tool_list_files / tool_read_file.
            try:
                _at_text = scrub_processing_and_status_blocks(
                    (ss.get_clean_text_so_far() or "")[current_content_length:]
                ).strip()
                _dbg(
                    "[ask-for-code guard] reached: "
                    f"text_len={len(_at_text)} "
                    f"regex={bool(_at_text and _ASK_USER_FOR_CODE_RE.search(_at_text))} "
                    f"dispatched={bool(ss.was_action_dispatched())} "
                    f"trigger={bool(getattr(ss, 'tool_trigger', None))} "
                    f"active_tools={len(active_tools or {})}"
                )
                if (
                    _at_text
                    and _ASK_USER_FOR_CODE_RE.search(_at_text)
                    and not ss.was_action_dispatched()
                    and not getattr(ss, "tool_trigger", None)
                    and active_tools
                ):
                    _read_tools = [
                        n for n in active_tools
                        if _READ_EVIDENCE_TOOL_RE.search(str(n))
                    ]
                    if _read_tools:
                        _ask_n = int(getattr(self, "_ask_code_nudges", 0))
                        if _ask_n < 2:
                            object.__setattr__(self, "_ask_code_nudges", _ask_n + 1)
                            ASCIIColors.warning(
                                f"[ChatMixin] Model asked the user for code while "
                                f"{len(_read_tools)} read tool(s) are mounted — "
                                f"injecting scout correction ({_ask_n + 1}/2)."
                            )
                            virtual_history.append(SimpleNamespace(
                                sender_type="assistant",
                                content=_at_text[:1500] or "[asked the user for code]",
                            ))
                            virtual_history.append(SimpleNamespace(
                                sender_type="user",
                                content=(
                                    "[SYSTEM: INVALID ANSWER — YOU ASKED THE USER FOR CODE YOU "
                                    "CAN READ YOURSELF. You are INSIDE the workspace. Do NOT "
                                    "ask the user to paste a file or say where the code is. "
                                    f"You have these read tools mounted: {', '.join(_read_tools[:6])}. "
                                    "Call them NOW (e.g. `<tool name=\"tool_list_files\"><path>.</path></tool>` "
                                    "or `<tool name=\"tool_show_workspace_tree\"><path>.</path></tool>`) "
                                    "and answer from what you actually read.]"
                                ),
                            ))
                            _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                            try:
                                _persist_round_state()
                            except Exception:
                                pass
                            continue
                        else:
                            ASCIIColors.error(
                                "[ChatMixin] Ask-for-code guard exhausted (2 nudges) — "
                                "allowing the turn to end."
                            )
            except Exception as _ask_guard_exc:
                _dbg(f"[ask-for-code guard] EXCEPTION: {type(_ask_guard_exc).__name__}: {_ask_guard_exc}")

            # ── 🏁 TERMINATION TAG PROTOCOL ──
            # The <done/> tag is sovereign: any round ending in <done/> terminates
            # the loop immediately. The former analysis-gate and phantom-done
            # rejection guards are removed by the Orchestrator/Worker split:
            # the Orchestrator never executes tools, and the Worker's own
            # self-verification is enforced by its task prompt, not by
            # rejecting its termination signal.
            if ss.was_done_detected():
                _dbg("[ChatMixin] Termination tag detected. Terminating agentic loop.")
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="done")
                _synthesized_done = True
                break

            # ── 🛑 SILENT-STOP GUARD (NO-END-TAG TERMINATION) ──
            # A round that produced TEXT and/or dispatched an action but emitted
            # NO `<done/>` tag is NOT a legal round end. The stream may have
            # died mid-flight (provider truncation, network hiccup, empty final
            # chunk) or the model simply forgot the termination tag. Historically
            # this path fell through to the end of the round-loop and silently
            # stopped the turn with no `</end>`/`</done>` — leaving the
            # conversation in a broken state (the exact symptom reported).
            #
            # Guard contract:
            #   • If the round dispatched a tool or a functional tag, the
            #     dispatch-handling branches below own the continuation — do
            #     nothing here.
            #   • Otherwise (pure text round with no dispatch), force ONE
            #     explicit termination: inject a hard corrective envelope that
            #     demands `<done/>` (or a functional tag) and `continue` the loop
            #     so the model gets a chance to close cleanly. The corrective
            #     round is bounded — if the very NEXT round also fails to emit
            #     `<done/>`, we synthesize the marker and end the turn.
            #
            # `_synthesized_done` is initialized to False before the round loop.
            if not ss.tool_trigger and not ss.was_action_dispatched() and not ss.context_unlock_requested:
                if _synthesized_done:
                    # Second consecutive no-end-tag round: do not spin forever.
                    _dbg(
                        "[ChatMixin] No <done/> tag after corrective round — "
                        "synthesizing termination and ending the turn."
                    )
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="done")
                    _synthesized_done = True
                    break
                # First no-end-tag text round: force an explicit close.
                ASCIIColors.warning(
                    "[ChatMixin] Round produced no <done/> tag and no dispatch. "
                    "Injecting termination correction and forcing one more round."
                )
                _silent_stop_full_text = ss.get_clean_text_so_far()
                raw_round_text = (
                    _silent_stop_full_text[current_content_length:]
                    if current_content_length < len(_silent_stop_full_text)
                    else _silent_stop_full_text
                )
                _text_only = scrub_processing_and_status_blocks(raw_round_text).strip()
                if _text_only:
                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content=_text_only,
                    ))
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=(
                        "[SYSTEM: TERMINATION TAG MISSING — ROUND DID NOT CLOSE]\n"
                        "Your previous message ended WITHOUT the mandatory `<done/>` tag. "
                        "A round that contains no action tag MUST still end with `<done/>` "
                        "so the turn closes cleanly. This is not optional.\n\n"
                        "You have exactly two valid moves:\n"
                        "1. EMIT a functional tag now (`<tool name=\"tool_name\"><param>value</param></tool>`, "
                        "`<artifact name=\"...\">...</artifact>`, etc.) to continue the work.\n"
                        "2. EMIT ONLY the `<done/>` tag on its own line — do NOT repeat or "
                        "rephrase your previous answer.\n\n"
                        "Emit `<done/>` now (or a functional tag) to close this turn."
                    ),
                ))
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                _persist_round_state()
                continue

            # ── ⚡ UPDATE DYNAMIC EFFORT FOR NEXT ROUND ──
            if dynamic_effort and getattr(ss, "next_reasoning_effort", None) is not None:
                new_effort_level = ss.next_reasoning_effort.lower().strip()
                if new_effort_level in ("none", "off", "disabled", "false", "0"):
                    active_reasoning_effort = "none"
                    active_think_flag = False
                else:
                    active_reasoning_effort = new_effort_level
                    active_think_flag = True
                ASCIIColors.info(f"[ChatMixin] Dynamic reasoning effort updated to '{active_reasoning_effort}' for upcoming round.")
                ss.next_reasoning_effort = None

            # ── 🛑 TOOL-LESS PERSONA REFUSAL HANDLING ──
            # A tool-less tier (orchestrator persona) attempted a <tool> call.
            # The dispatcher already refused execution; convert the refusal into
            # a delegation-correction envelope. The loop keeps running: the
            # sovereign <done/> tag is the only termination signal.
            if ss.was_tool_refusal_detected():
                refusal_text = _scrub_for_llm_context(
                    ss.get_clean_text_so_far()[current_content_length:]
                ).strip()
                if refusal_text:
                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content=refusal_text
                    ))
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=(
                        "[SYSTEM: TOOL CALL REFUSED — You are the orchestrator. "
                        "You have no tools and cannot execute anything yourself. "
                        "Delegate the work with a <delegate> block containing "
                        "<task>...</task>, or, if the user's request needs no "
                        "workspace action, answer them directly and emit <done/>.]"
                    )
                ))
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                _persist_round_state()
                continue

            # ── 🔍 PROCESS PENDING MEMORY SEARCHES (HIGHEST PRIORITY) ──
            # If the LLM emitted a <mem_search> tag, execute it NOW and inject results.
            # This MUST happen BEFORE the duplicate artifact check because memory searches
            # are NOT artifacts - they're infrastructure operations that need immediate processing.
            if hasattr(self, '_pending_memory_searches') and self._pending_memory_searches:
                # ── 🧠 CRITICAL FIX: CAPTURE THE LLM'S RESPONSE BEFORE PROCESSING SEARCH ──
                # The LLM has already generated a response in this round (the one that contained
                # the <mem_search> tag). We MUST capture this response and add it to virtual_history
                # BEFORE processing the search, so the LLM can see its own answer in the next round.
                full_round_text = ss.get_clean_text_so_far()
                raw_round_text_delta = full_round_text[current_content_length:]

                # Sanitize the response to remove processing blocks and functional tags
                clean_history_text = re.sub(r'<processing[^>]*>.*?(?:</processing>|$)', '', raw_round_text_delta, flags=re.DOTALL | re.IGNORECASE)
                clean_history_text = re.sub(r'<!-- status:[^>]*-->', '', clean_history_text, flags=re.IGNORECASE)
                clean_history_text = re.sub(r'</processing>', '', clean_history_text, flags=re.IGNORECASE)
                clean_history_text = re.sub(r'<lollms_artifact[^/]*/>', '', clean_history_text, flags=re.IGNORECASE)
                clean_history_text = re.sub(r'<artefact_image[^/]*/>', '', clean_history_text, flags=re.IGNORECASE)
                clean_history_text = re.sub(r'<tool\b[^>]*>.*?</tool\s*>', '', clean_history_text, flags=re.DOTALL | re.IGNORECASE)
                clean_history_text = re.sub(r'<mem_[^>]*?/?>', '', clean_history_text, flags=re.IGNORECASE)
                clean_history_text = clean_history_text.strip()

                # Add the LLM's response to virtual history (this is the response that contained the mem_search tag)
                if clean_history_text:
                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content=clean_history_text
                    ))
                    ASCIIColors.debug(f"[ChatMixin] Captured assistant response before memory search: {clean_history_text[:100]}...")

                for search_req in self._pending_memory_searches:
                    query = search_req["query"]
                    level = search_req["level"]

                    # ── 🛡️ DUPLICATE SEARCH PREVENTION ──
                    # Check if we've already executed this exact search in this turn
                    search_signature = f"{query}::{level}"
                    if search_signature in executed_memory_searches:
                        ASCIIColors.warning(f"[ChatMixin] Duplicate memory search detected: '{query}' (level={level}). Skipping.")

                        # Inject a warning into virtual history
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=(
                                f"[SYSTEM: DUPLICATE SEARCH BLOCKED]\n"
                                f"You have already searched for '{query}' in this turn.\n"
                                f"The results are already in your context above.\n"
                                f"Do NOT repeat this search. Analyze the existing results and provide your final answer.\n"
                                f"If the task is complete, emit `<done/>` now.\n"
                                f"[END DUPLICATE SEARCH BLOCKED]"
                            )
                        ))
                        continue

                    # Mark this search as executed
                    executed_memory_searches.add(search_signature)

                    ASCIIColors.info(f"[ChatMixin] Processing memory search: query='{query}', level={level}")

                    # ── 🎨 EMIT UI FEEDBACK EVENT ──
                    # Emit a processing block to show the user that a memory search is happening
                    if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                        proc_open = f'\n<processing type="memory_search" title="Memory Search: {query}">\n'
                        status_line = f'* Searching memory archives for "{query}"...\n'
                        ai_msg.content += proc_open + status_line
                        _cb(callback, proc_open, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        _cb(callback, status_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                    # Emit structured event for FULL_CALLBACK_MODE
                    if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                        _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_START, {
                            "tool_name": "memory_search",
                            "parameters": {"query": query, "level": level}
                        })

                    # Execute the search (manager levels + tiered global/personality/project)
                    _tiered_hits: List[Dict[str, Any]] = []
                    try:
                        _tm_recall = getattr(self, '_tiered_memory', None)
                        if _tm_recall is not None:
                            _tiered_hits = _tm_recall.search(query, scope="all", top_k=5) or []
                    except Exception:
                        _tiered_hits = []
                    # Tiered-mode prefixes: 'sparql: …' runs the SPARQL subset,
                    # 'graph: …' runs semantic + graph-crossing search.
                    _q_mode = "semantic"
                    _q_text = query
                    _low_q = str(query or "").strip().lower()
                    if _low_q.startswith("sparql:"):
                        _q_mode, _q_text = "sparql", query[len("sparql:"):].strip()
                    elif _low_q.startswith("graph:"):
                        _q_mode, _q_text = "graph", query[len("graph:"):].strip()
                    results = []
                    if _q_mode != "semantic":
                        try:
                            _tm_m = getattr(self, '_tiered_memory', None)
                            if _tm_m is not None:
                                if _q_mode == "sparql":
                                    _tiered_hits = _tm_m.sparql(_q_text, scope="all", limit=20) or []
                                else:
                                    _tiered_hits = _tm_m.search_graph(_q_text, scope="all", top_k=5, hops=1) or []
                        except Exception:
                            _tiered_hits = []
                    elif _mm:
                        if level is not None:
                            results = _mm.query(text=query, top_k=5, level=level)
                        else:
                            results = _mm.query(text=query, top_k=10)

                    # Build the search results context
                    if results or _tiered_hits:
                        search_context = f"\n[MEMORY SEARCH RESULTS for query: '{query}']\n"
                        if level is not None:
                            level_names = {1: "Working", 2: "Deep", 3: "Archived"}
                            search_context += f"Searched in: {level_names.get(level, f'Level {level}')} Memory\n"
                        search_context += f"Found {len(results) + len(_tiered_hits)} matching memories:\n\n"

                        for idx, mem in enumerate(results, 1):
                            mem_id = (mem.get("id") or "")[:8]
                            content = (mem.get("content") or "")[:200]  # Truncate long content
                            importance = mem.get("importance", 0) or 0
                            tags = mem.get("tags", "")
                            mem_level = mem.get("level", 3)

                            level_name = {1: "Working", 2: "Deep", 3: "Archived"}.get(mem_level, f"L{mem_level}")
                            search_context += f"{idx}. [{mem_id}] ({level_name}, importance: {importance:.0%}) {content}"
                            if tags:
                                search_context += f"  #{tags.replace(',', ' #')}"
                            search_context += "\n"

                        if _tiered_hits:
                            search_context += "\nTiered memory (global / personality / project):\n"
                            for idx, mem in enumerate(_tiered_hits, 1):
                                scope = mem.get("scope", "")
                                content = (mem.get("content") or "")[:200]
                                imp = mem.get("importance", 0) or 0
                                search_context += f"T{idx}. [{scope}] (importance: {imp:.0%}) {content}\n"

                        search_context += "\n💡 You can load any of these memories into Working Memory using <mem_load id=\"ID\" />\n"
                        search_context += "[END MEMORY SEARCH RESULTS]\n"

                        # ── 🎨 EMIT SUCCESS FEEDBACK ──
                        if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            result_line = f'* ✅ Found {len(results)} matching memories.\n'
                            proc_close = f'<!-- status:success -->\n</processing>\n\n'
                            ai_msg.content += result_line + proc_close
                            _cb(callback, result_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            _cb(callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": "memory_search",
                                "success": True,
                                "output": f"Found {len(results)} matching memories",
                                "error": None
                            })

                        # ── 🎯 CONTEXT-AWARE TASK GUIDANCE ──
                        # Provide flexible guidance that allows the LLM to decide whether to continue or terminate
                        search_context += (
                            f"\n[MEMORY SEARCH COMPLETE - DECISION POINT]\n"
                            f"You have successfully searched your memory and found {len(results)} relevant result(s).\n"
                            f"The search results are now visible above.\n\n"
                            f"**ANALYZE THE USER'S ORIGINAL REQUEST**:\n"
                            f"- Was the memory search the ONLY thing they asked for?\n"
                            f"  → If YES: Provide your final answer and emit `<done/>`\n"
                            f"- Or is this search just ONE STEP in a larger task (e.g., create a plan, build an artifact, call a tool)?\n"
                            f"  → If YES: Use the retrieved information to continue with the next action (e.g., `<artifact>`, `<tool>`, etc.)\n\n"
                            f"**EXAMPLES**:\n\n"
                            f"Scenario 1: User asked 'Do you remember my daughter?'\n"
                            f"```\n"
                            f"Yes! I found information about your daughter. She was preparing for the Cambridge A2 Key exam...\n"
                            f"\n"
                            f"<done/>\n"
                            f"```\n\n"
                            f"Scenario 2: User asked 'Find my daughter's exam info and create a study plan'\n"
                            f"```\n"
                            f"I found your daughter's exam information. Now let me create a personalized study plan based on the Cambridge A2 Key format...\n"
                            f"\n"
                            f"<artifact name=\"study_plan.md\" type=\"document\">\n"
                            f"# Cambridge A2 Key Study Plan\n"
                            f"...\n"
                            f"</artifact>\n"
                            f"```\n\n"
                            f"**CRITICAL RULES**:\n"
                            f"1. Do NOT emit another `<mem_search>` tag - you have already retrieved the information.\n"
                            f"2. If you need to load a specific memory into Working Memory for detailed access, use `<mem_load id=\"ID\" />`.\n"
                            f"3. If the task is complete after the search, emit `<done/>`.\n"
                            f"4. If the task requires more actions (create artifacts, call tools, etc.), continue with those actions.\n"
                            f"[END DECISION POINT]\n"
                        )
                    else:
                        search_context = f"\n[MEMORY SEARCH RESULTS for query: '{query}']\n"
                        search_context += "No matching memories found in any tier.\n"
                        search_context += "[END MEMORY SEARCH RESULTS]\n"

                        # ── 🎨 EMIT NO-RESULTS FEEDBACK ──
                        if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            result_line = f'* ❌ No matching memories found.\n'
                            proc_close = f'<!-- status:success -->\n</processing>\n\n'
                            ai_msg.content += result_line + proc_close
                            _cb(callback, result_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            _cb(callback, proc_close, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": "memory_search",
                                "success": True,
                                "output": "No matching memories found",
                                "error": None
                            })

                        # ── 🎯 CONTEXT-AWARE GUIDANCE (No results) ──
                        search_context += (
                            f"\n[MEMORY SEARCH COMPLETE - DECISION POINT]\n"
                            f"You have searched your memory but found no matching results.\n\n"
                            f"**ANALYZE THE USER'S ORIGINAL REQUEST**:\n"
                            f"- Was the memory search the ONLY thing they asked for?\n"
                            f"  → If YES: Acknowledge you don't have the information and emit `<done/>`\n"
                            f"- Or is this search just ONE STEP in a larger task?\n"
                            f"  → If YES: Continue with the task using alternative approaches (ask user, use tools, etc.)\n\n"
                            f"**EXAMPLES**:\n\n"
                            f"Scenario 1: User asked 'Do you remember my daughter?'\n"
                            f"```\n"
                            f"I don't have any information about your daughter in my memory. Could you tell me about her?\n"
                            f"\n"
                            f"<done/>\n"
                            f"```\n\n"
                            f"Scenario 2: User asked 'Find my daughter's exam info and create a study plan'\n"
                            f"```\n"
                            f"I don't have information about your daughter's exam in my memory. Could you share the details so I can create a personalized study plan?\n"
                            f"\n"
                            f"<done/>\n"
                            f"```\n\n"
                            f"**CRITICAL RULES**:\n"
                            f"1. Do NOT emit another `<mem_search>` tag with the same query - the search is complete.\n"
                            f"2. If the task is complete, emit `<done/>`.\n"
                            f"3. If you need more information from the user, ask them directly and emit `<done/>`.\n"
                            f"4. If you can proceed with alternative approaches, do so.\n"
                            f"[END DECISION POINT]\n"
                        )

                        # Inject the search results into virtual history
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=search_context
                        ))

                        ASCIIColors.success(f"[ChatMixin] Injected {len(results)} memory search results into virtual history")

                last_executed_action_key = f"memory_search:{round_count}"
                noncompliance_streak = 0

                # Clear the pending searches
                self._pending_memory_searches = []

                # ── 📊 LOG MEMORY SEARCH ACTION ──
                # Record this action in the turn progress tracker so the LLM can see it
                turn_actions_log.append({
                    "action": "memory_search",
                    "query": search_req["query"],
                    "results_count": len(results) if results else 0,
                    "round": round_count
                })

                # ── 🔄 COMPRESS VIRTUAL HISTORY IF NEEDED ──
                # After adding the search results, check if we need to compress older rounds
                _compress_virtual_history_if_needed()

                _persist_round_state()

                # Force a continuation round so the LLM can see the search results
                continue

            # ── 🤖 SUB-AGENT TAG ROUTING (MUST PRECEDE ALL ARTIFACT/LOOP GATES) ──
            # The <agent> tag is a delegation, not an artifact dispatch: routing it
            # through the duplicate-artifact gate below would misread the empty
            # affected_artefacts list as a true duplicate and break the loop with
            # the worker never spawned. Execution happens HERE, after the stream
            # has closed — never inside the provider's streaming callback.
            if getattr(ss, "sub_agent_payload", None) is not None:
                payload = ss.sub_agent_payload
                ss.sub_agent_payload = None

                from lollms_client.lollms_agentic.sub_agent_spawner import (
                    run_sub_agent as _run_sub_agent,
                )

                sealed_run = None
                spawn_error = None
                try:
                    sealed_run = _run_sub_agent(
                        discussion=self,
                        config=payload["config"],
                        callback=callback,
                        worker_index=payload["worker_index"],
                        event_mode=event_mode,
                        parent_personality=getattr(self, "_active_personality", None),
                    )
                except Exception as spawn_ex:
                    trace_exception(spawn_ex)
                    spawn_error = _sanitize_host_paths(str(spawn_ex))

                object.__setattr__(self, "_worker_counter", payload["worker_index"])
                _bump_environment_epoch()
                noncompliance_streak = 0

                if sealed_run is not None:
                    runs = getattr(ai_msg, "metadata", None)
                    if runs is None or not isinstance(runs, dict):
                        try:
                            runs = dict(ai_msg.metadata or {})
                        except Exception:
                            runs = {}
                    run_list = runs.get("sub_agent_runs")
                    if not isinstance(run_list, list):
                        run_list = []
                    run_list.append(sealed_run)
                    runs["sub_agent_runs"] = run_list
                    ai_msg.metadata = runs
                    report_envelope = sealed_run["report_envelope"]
                else:
                    report_envelope = (
                        f"[AGENT {payload['worker_index']} — FAILURE]\n"
                        f"The specialist agent crashed before producing a report."
                        f"{(' Error: ' + spawn_error) if spawn_error else ''}\n"
                    )

                gist = _scrub_for_llm_context(
                    ss.get_clean_text_so_far()[current_content_length:]
                ).strip()
                if gist:
                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content=gist,
                    ))
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=report_envelope + (
                        "Choose your next move: ANSWER the user (then `<done/>`), "
                        "or spawn another agent with `<agent>` if this report is insufficient."
                    ),
                ))

                _register_completed_action({
                    "kind": "tool",
                    "name": f"agent_{payload['worker_index']}",
                    "params": {},
                    "success": sealed_run is not None,
                    "round": round_count,
                })
                _compress_virtual_history_if_needed()
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                _persist_round_state()
                continue

            # (Artifact loop enforcement removed per the single-signal termination
            # contract: <done/> is the only way the model ends the turn.)

            # ── 🛑 CRITICAL FIX: DISTINGUISH FAILED PATCH FROM TRUE DUPLICATE ──
            # If the LLM emits an artifact tag that was ALREADY processed in a previous round,
            # _StreamState skips dispatching it (affected_artefacts remains empty).
            # HOWEVER, a failed SEARCH/REPLACE patch ALSO results in empty affected_artefacts.
            # We must only force-final-answer for TRUE duplicates, not failed patches.
            # ── 🛑 EXCLUDE CONTEXT-VISIBILITY TAGS FROM THE "TRUE DUPLICATE" GATE ──
            # A context tag (unlock_file/lock_file/hide_file) sets `_action_dispatched`
            # but produces NO `affected_artefacts` (it mutates visibility, not content).
            # When such a tag is a legitimate no-op — the file was ALREADY in the
            # requested visibility state — the continuation branch has ALREADY handled
            # it (`context_unlock_requested=True`, `noop_context_unlock=True`) and set
            # the guidance needed for the model to proceed. Reaching this gate with a
            # context tag is therefore NOT a duplicate artifact: hard-breaking here
            # (`TRUE DUPLICATE PATH` → `break`, no `<done/>`, no reply) is what made a
            # no-op `<unlock_file>` silently kill the turn. Skip the duplicate gate for
            # any context tag and let the continuation path own it.
            _is_context_tag_dispatch = bool(
                getattr(ss, "_context_tag_dispatched", False)
            )
            if ss.was_action_dispatched() and not ss.tool_trigger and not ss.affected_artefacts and not ss.context_unlock_requested and not _is_context_tag_dispatch:
                if ss.was_last_dispatch_failed():
                    noncompliance_streak += 1
                    # ── 🛑 SCRATCHPAD RUNAWAY BREAK ──
                    # When a scratchpad write is blocked, we inject a correction
                    # and let the model retry. But if the model has NO informational
                    # step available to reset the streak (its only tool is broken,
                    # or no tools are mounted), it will re-emit the same scratchpad
                    # write every round and the streak can never clear — a
                    # deterministic reproduction of the same block. After a bounded
                    # number of blocked scratchpad attempts, END THE TURN instead
                    # of burning the round budget on a loop that cannot resolve.
                    if getattr(ss, "_last_failure_kind", None) in ("scratchpad_duplicate", "scratchpad_streak"):
                        object.__setattr__(
                            self, "_scratchpad_block_count",
                            int(getattr(self, "_scratchpad_block_count", 0)) + 1,
                        )
                        _SCRATCHPAD_RUNAWAY_LIMIT = 3
                        if self._scratchpad_block_count >= _SCRATCHPAD_RUNAWAY_LIMIT:
                            ASCIIColors.error(
                                f"[ChatMixin] Scratchpad blocked {self._scratchpad_block_count} "
                                f"times with no intervening informational step available. "
                                f"Breaking loop to conserve the round budget."
                            )
                            _hard_break_block = (
                                '\n<processing type="scratchpad" title="Scratchpad write permanently blocked">\n'
                                f"* ❌ Scratchpad write blocked {self._scratchpad_block_count} times. "
                                f"No intervening informational step (tool call, document read, memory "
                                f"search) is available to reset the write budget, so the turn is being "
                                f"ended to prevent an infinite loop. Change your approach or tell the "
                                f"user the task cannot proceed this way.\n"
                                f"<!-- status:failure -->\n</processing>\n\n"
                            )
                            if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                                ai_msg.content += _hard_break_block
                                _cb(callback, _hard_break_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="loop_break")
                            _persist_round_state(status_override="loop_break")
                            break
                    else:
                        # A new, non-scratchpad failure kind: the previous
                        # scratchpad block count no longer predicts the future.
                        object.__setattr__(self, "_scratchpad_block_count", 0)
                    correction_body = ""
                    if getattr(ss, "_last_failure_kind", None) == "agent_tag":
                        ASCIIColors.warning("[ChatMixin] <agent> tag malformed. Injecting agent-syntax correction.")
                        correction_body = (
                            "[SYSTEM: Your last <agent> block was REJECTED — no <task> body was found.\n"
                            "Re-emit the delegation using this EXACT structure:\n"
                            "<agent name=\"worker\" system_prompt=\"You are an expert ...\" max_rounds=\"8\">\n"
                            "<task>\n"
                            "Self-contained instructions for the specialist.\n"
                            "</task>\n"
                            "</agent>\n"
                            "MANDATORY: the instructions MUST be wrapped in literal <task> and </task> tags. "
                            "Plain-text markers like '=== TASK ===' are NOT parsed. "
                            "Do not wrap the delegation in code fences or any other tags.]"
                        )
                    elif getattr(ss, "_last_failure_kind", None) in ("image_artifact_duplicate", "image_artifact_rejected"):
                        ASCIIColors.warning("[ChatMixin] Image artifact dispatch rejected. Injecting image-specific correction.")
                        correction_body = (
                            "[SYSTEM: Your <artifact type=\"image\"> dispatch was REJECTED.\n"
                            "An <artifact> tag is a TEXT channel — it writes a markdown file with a .png "
                            "extension, NEVER real image pixels. This is why your previous attempts produced "
                            "fake .png text files instead of images.\n\n"
                            "Images are created ONLY with <generate_image>...</generate_image> and modified "
                            "ONLY with <edit_image>...</edit_image>. Do ONE of the following:\n"
                            "1. NEW image → emit `<generate_image name=\"descriptive_name.png\" width=\"1280\" height=\"720\">your prompt</generate_image>`\n"
                            "2. EDIT existing → emit `<edit_image name=\"output.png\" sources=\"source.png\" width=\"1280\" height=\"720\">instructions</edit_image>`\n"
                            "3. VIEW existing → emit `<unlock_file>path/to/image.png</unlock_file>`\n"
                            "4. REFERENCE in answer → use `![](./path/to/image.png)` markdown\n\n"
                            "Do NOT re-emit an <artifact> tag for an image. Do NOT wrap <generate_image> or "
                            "<edit_image> inside <tool> JSON — they are direct XML tags.]"
                        )
                    elif getattr(ss, "_last_failure_kind", None) == "edit_image_missing_size":
                        ASCIIColors.warning("[ChatMixin] <edit_image> missing size attributes for a resize request. Injecting size correction.")
                        correction_body = (
                            "[SYSTEM: Your <edit_image> dispatch was REJECTED because the prompt requests a "
                            "size or aspect-ratio change but the tag carries no `width`/`height` attributes. "
                            "The image engine renders at the tag's dimensions: without them, the edit runs at "
                            "the source size and the aspect ratio does NOT change.\n"
                            "Re-emit the tag with explicit dimensions. Examples:\n"
                            '  16:9 → <edit_image name="TITLE" width="1920" height="1080">...\n'
                            '  1:1  → <edit_image name="TITLE" width="1024" height="1024">...\n'
                            '  9:16 → <edit_image name="TITLE" width="1080" height="1920">...\n'
                            '  4:3  → <edit_image name="TITLE" width="1024" height="768">...\n'
                            "Keep the prompt focused on the CONTENT edit; the dimensions belong in the "
                            "attributes, never in the prompt text.]"
                        )
                    elif getattr(ss, "_last_failure_kind", None) in ("empty_patch_body", "empty_body"):
                        _is_patch_empty = getattr(ss, "_last_failure_kind", None) == "empty_patch_body"
                        ASCIIColors.warning(
                            f"[ChatMixin] {'Patch' if _is_patch_empty else 'Artifact'} tag emitted with an EMPTY body. "
                            f"Injecting empty-body correction."
                        )
                        if _is_patch_empty:
                            correction_body = (
                                "[SYSTEM: Your last <artifact> SEARCH/REPLACE patch had an EMPTY body — "
                                "the tag closed without any `<<<<<<< SEARCH … ======= … >>>>>>> REPLACE` block inside it. "
                                "Nothing was applied, so the file is UNCHANGED. "
                                "Re-emit the tag with a complete patch block: the SEARCH text must be copied "
                                "EXACTLY from the file's current content (see 'Fully Loaded File Contents [C]'), "
                                "followed by `=======` and the REPLACE text. Do not emit an empty tag again.]"
                            )
                        else:
                            correction_body = (
                                "[SYSTEM: Your last <artifact> tag was REJECTED because its body was EMPTY "
                                "(or whitespace-only). An empty body would overwrite the file with nothing, so it "
                                "was blocked and the existing file is UNCHANGED. "
                                "Re-emit the tag with the ACTUAL file content between the opening and closing tags. "
                                "If you intended to modify the file, emit a SEARCH/REPLACE patch instead of an empty tag.]"
                            )
                    elif getattr(ss, "_last_failure_kind", None) in ("empty_patch_body", "empty_body"):
                        _is_patch_empty = getattr(ss, "_last_failure_kind", None) == "empty_patch_body"
                        ASCIIColors.warning(
                            f"[ChatMixin] {'Patch' if _is_patch_empty else 'Artifact'} tag emitted with an EMPTY body. "
                            f"Injecting empty-body correction."
                        )
                        if _is_patch_empty:
                            correction_body = (
                                "[SYSTEM: Your last <artifact> SEARCH/REPLACE patch had an EMPTY body — "
                                "the tag closed without any `<<<<<<< SEARCH … ======= … >>>>>>> REPLACE` block inside it. "
                                "Nothing was applied, so the file is UNCHANGED. "
                                "Re-emit the tag with a complete patch block: the SEARCH text must be copied "
                                "EXACTLY from the file's current content (see 'Fully Loaded File Contents [C]'), "
                                "followed by `=======` and the REPLACE text. Do not emit an empty tag again.]"
                            )
                        else:
                            correction_body = (
                                "[SYSTEM: Your last <artifact> tag was REJECTED because its body was EMPTY "
                                "(or whitespace-only). An empty body would overwrite the file with nothing, so it "
                                "was blocked and the existing file is UNCHANGED. "
                                "Re-emit the tag with the ACTUAL file content between the opening and closing tags. "
                                "If you intended to modify the file, emit a SEARCH/REPLACE patch instead of an empty tag.]"
                            )
                    elif getattr(ss, "_last_failure_kind", None) == "scratchpad_duplicate":
                        ASCIIColors.warning("[ChatMixin] Identical consecutive scratchpad write blocked. Injecting variation correction.")
                        correction_body = (
                            "[SYSTEM: Your scratchpad write was BLOCKED — its content is EXACTLY identical to your previous dispatch.\n"
                            "Re-emitting byte-identical content is a loop error: it reproduces the same result (or the same failure).\n"
                            "Choose one:\n"
                            "1. If the previous patch FAILED, fix it: re-copy the SEARCH block EXACTLY from the scratchpad's current "
                            "content (see the Active Artifacts zone), correct the REPLACE block, and re-emit the modified patch.\n"
                            "2. If the previous write SUCCEEDED, do not write again — perform a different action (tool call, document "
                            "read) or finish with `<done/>`.\n"
                            "3. To record NEW findings, write genuinely NEW content — never re-send the same body.]"
                        )
                    else:
                        ASCIIColors.warning("[ChatMixin] Artifact patch failed. Injecting correction context.")
                        correction_body = (
                            "[SYSTEM: Your last <artifact> SEARCH/REPLACE patch FAILED. The SEARCH block text was not found in the existing file content. "
                            "You MUST retry the patch with a corrected SEARCH block that exactly matches the current file content. "
                            "Look at the 'Fully Loaded File Contents [C]' section in your context to find the exact text to match. "
                            "Do NOT emit <done/> until the patch succeeds or you decide to do a full rewrite instead.]"
                        )
                    full_round_text = ss.get_clean_text_so_far()
                    raw_round_text = full_round_text[current_content_length:] if current_content_length < len(full_round_text) else full_round_text
                    clean_history_text = re.sub(r'<processing[^>]*>.*?(?:</processing>|$)', '', raw_round_text, flags=re.DOTALL | re.IGNORECASE)
                    clean_history_text = re.sub(r'<!-- status:[^>]*-->', '', clean_history_text, flags=re.IGNORECASE)
                    clean_history_text = re.sub(r'</processing>', '', clean_history_text, flags=re.IGNORECASE)
                    clean_history_text = re.sub(r'<lollms_artifact[^/]*/>', '', clean_history_text, flags=re.IGNORECASE)
                    clean_history_text = re.sub(r'<artefact_image[^/]*/>', '', clean_history_text, flags=re.IGNORECASE)

                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content=clean_history_text.strip()
                    ))
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content=correction_body
                    ))
                    _persist_round_state(status_override="in_progress")
                    continue
                else:
                    # ── TRUE DUPLICATE PATH ──
                    ASCIIColors.warning("[ChatMixin] LLM emitted a duplicate artifact tag. Forcing final answer.")
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="loop_break")
                    _persist_round_state(status_override="completed")
                    break

            # ── 🤖 SUB-AGENT TAG ROUTING ──
            # The orchestrator emitted an <agent> tag; the spawner already ran
            # the worker (user saw everything live). Feed ONLY the compact
            # report envelope back so the orchestrator can answer or continue.
            if getattr(ss, "sub_agent_payload", None) is not None:
                payload = ss.sub_agent_payload
                ss.sub_agent_payload = None

                gist = _scrub_for_llm_context(
                    ss.get_clean_text_so_far()[current_content_length:]
                ).strip()
                if gist:
                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content=gist,
                    ))
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=payload["report_envelope"] + (
                        "Choose your next move: ANSWER the user (then `<done/>`), "
                        "or spawn another agent with `<agent>` if this report is insufficient."
                    ),
                ))

                _register_completed_action({
                    "kind": "tool",
                    "name": f"agent_{payload['worker_index']}",
                    "params": {},
                    "success": True,
                    "round": round_count,
                })
                _compress_virtual_history_if_needed()
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                continue

            # ── 🧠 DELEGATION ROUTING (PERSONA-AWARE) ──
            # Worker persona: <delegate> is never taught; neutralize drift.
            # Orchestrator persona: route the captured payload to a bounded
            # Worker via DelegationMixin and feed back ONE plain-data envelope.
            if ss.delegation_payload is not None:
                payload = ss.delegation_payload
                ss.delegation_payload = None
                if worker_turn:
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content=(
                            "[SYSTEM: <delegate> is not available in this context. "
                            "Execute the work yourself with tools or artifacts.]"
                        ),
                    ))
                    continue

                parsed = self._parse_delegation_tag(
                    payload.get("opening_tag", ""), payload.get("body", "")
                )
                if parsed is None:
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content=(
                            "[SYSTEM: The <delegate> block was malformed (missing or "
                            "empty <task>). Re-emit a valid delegation block with "
                            "<task>...</task> and <context_files>...</context_files>.]"
                        ),
                    ))
                    continue

                task, context_files = parsed
                worker_index = self._worker_counter + 1
                worker_budget = max(2, (resolved_max_rounds - round_count) // 2)
                worker_result = self._run_worker(
                    task=task,
                    context_files=context_files,
                    worker_tools=active_tools,
                    max_worker_rounds=worker_budget,
                    callback=callback,
                    event_meta={
                        "round_id": round_count,
                        "worker_index": worker_index,
                        "event_mode": event_mode,
                    },
                    think=think,
                    reasoning_effort=reasoning_effort,
                    reasoning_summary=reasoning_summary,
                )
                object.__setattr__(self, "_worker_counter", worker_index)
                _bump_environment_epoch()
                noncompliance_streak = 0

                full_round_text = ss.get_clean_text_so_far()
                raw_delegate_text = full_round_text[current_content_length:]
                delegate_gist = _scrub_for_llm_context(raw_delegate_text).strip()
                if delegate_gist:
                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content=delegate_gist,
                    ))

                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=self._build_worker_report_envelope(worker_result, worker_index),
                ))

                _register_completed_action({
                    "kind": "tool",
                    "name": f"delegate_worker_{worker_index}",
                    "params": {"task": task[:200]},
                    "success": worker_result.get("success", False),
                    "round": round_count,
                })
                _compress_virtual_history_if_needed()
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                _persist_round_state()
                continue

            # ── 🛑 ONE-ACTION-PER-TURN PROTOCOL ──
            # If the StreamState dispatched an artifact, note, skill, or context update
            # (but NOT a tool), we must halt generation, hydrate virtual_history, and re-prompt.
            if ss.was_action_dispatched() and not ss.tool_trigger and not ss.context_unlock_requested:
                last_executed_action_key = f"artifact_dispatch:{round_count}"
                noncompliance_streak = 0
                if ss.affected_artefacts:
                    _bump_environment_epoch()
                    _dbg(
                        f"[ChatMixin] Workspace mutated by LLM dispatch "
                        f"(epoch {environment_epoch}). Repetition gates reset."
                    )
                full_round_text = ss.get_clean_text_so_far()
                raw_round_text = full_round_text[current_content_length:] if current_content_length < len(full_round_text) else full_round_text

                # Sanitize the raw text to remove processing blocks and HTML comments
                clean_history_text = scrub_processing_and_status_blocks(raw_round_text)

                # ── 🧠 VERBATIM TAG PRESERVATION (ANTI-PHANTOM DEMONSTRATION) ──
                # The most recent assistant turn MUST retain the exact raw functional
                # tag it emitted. Stripping it teaches the model (by in-context
                # demonstration) that "prose claim = completed action", which is the
                # root cause of phantom completions on follow-up turns.
                # The rolling-window compressor will fold OLDER entries; only the
                # newest dispatch keeps its verbatim body.
                if not clean_history_text.strip() and ss.affected_artefacts:
                    reconstructed_tags = []
                    for art in ss.affected_artefacts:
                        title = art.get("title", "untitled")
                        atype = art.get("type", "document")
                        content = art.get("content", "")
                        if atype == "skill":
                            desc_attr = f' description="{art.get("description", "")}"' if art.get("description") else ""
                            cat_attr = f' category="{art.get("category", "")}"' if art.get("category") else ""
                            reconstructed_tags.append(f'<skill title="{title}"{desc_attr}{cat_attr}>\n{content}\n</skill>')
                        elif atype == "note":
                            reconstructed_tags.append(f'<note title="{title}">\n{content}\n</note>')
                        else:
                            lang = art.get("language", "")
                            ephemeral_attr = ' ephemeral="true"' if art.get("ephemeral") else ""
                            reconstructed_tags.append(f'<artifact name="{title}" type="{atype}" language="{lang}"{ephemeral_attr}>\n{content}\n</artifact>')
                    clean_history_text = "\n\n".join(reconstructed_tags)
                elif clean_history_text.strip() and ss.affected_artefacts:
                    # Prose existed around the tag. Append the verbatim tag so the
                    # demonstration pattern includes BOTH prose AND the raw tag.
                    appended_tags = []
                    for art in ss.affected_artefacts:
                        title = art.get("title", "untitled")
                        atype = art.get("type", "document")
                        content = art.get("content", "")
                        if atype == "skill":
                            desc_attr = f' description="{art.get("description", "")}"' if art.get("description") else ""
                            cat_attr = f' category="{art.get("category", "")}"' if art.get("category") else ""
                            appended_tags.append(f'<skill title="{title}"{desc_attr}{cat_attr}>\n{content}\n</skill>')
                        elif atype == "note":
                            appended_tags.append(f'<note title="{title}">\n{content}\n</note>')
                        else:
                            lang = art.get("language", "")
                            ephemeral_attr = ' ephemeral="true"' if art.get("ephemeral") else ""
                            appended_tags.append(f'<artifact name="{title}" type="{atype}" language="{lang}"{ephemeral_attr}>\n{content}\n</artifact>')
                    clean_history_text = (clean_history_text.strip() + "\n\n" + "\n\n".join(appended_tags)).strip()

                # ── 🧠 VERBATIM TAG RECONSTRUCTION (ZERO AMNESIA) ──
                # If conversational wrapper was stripped, reconstruct the exact functional XML tag
                # (<skill>, <artifact>, <note>, etc.) so the assistant message retains its exact content.
                if not clean_history_text.strip() and ss.affected_artefacts:
                    reconstructed_tags = []
                    for art in ss.affected_artefacts:
                        title = art.get("title", "untitled")
                        atype = art.get("type", "document")
                        content = art.get("content", "")
                        if atype == "skill":
                            desc_attr = f' description="{art.get("description", "")}"' if art.get("description") else ""
                            cat_attr = f' category="{art.get("category", "")}"' if art.get("category") else ""
                            reconstructed_tags.append(f'<skill title="{title}"{desc_attr}{cat_attr}>\n{content}\n</skill>')
                        elif atype == "note":
                            reconstructed_tags.append(f'<note title="{title}">\n{content}\n</note>')
                        else:
                            lang = art.get("language", "")
                            ephemeral_attr = ' ephemeral="true"' if art.get("ephemeral") else ""
                            reconstructed_tags.append(f'<artifact name="{title}" type="{atype}" language="{lang}"{ephemeral_attr}>\n{content}\n</artifact>')
                    clean_history_text = "\n\n".join(reconstructed_tags)

                virtual_history.append(SimpleNamespace(
                    sender_type="assistant",
                    content=clean_history_text.strip()
                ))

                # Determine the action type and title
                action_type = "artifact"
                action_title = ""
                action_dest = "workspace"
                if ss.affected_artefacts:
                    last_art = ss.affected_artefacts[-1]
                    action_type = last_art.get("type", "artifact")
                    action_title = last_art.get("title", "")
                    if last_art.get("destination") == "handbag":
                        action_dest = f"handbag '{last_art.get('handbag_name', 'personality')}'"

                for dispatched_art in ss.affected_artefacts:
                    _register_completed_action({
                        "kind": "artifact",
                        "title": dispatched_art.get("title", "untitled"),
                        "op": "created" if dispatched_art.get("version", 1) == 1 else "updated",
                        "version": dispatched_art.get("version"),
                        "round": round_count,
                    })

                _compress_virtual_history_if_needed()

                # ── 🛡️ CLEAN ENVELOPE NOTIFICATION (ZERO MIMICRY) ──
                # Use structured <action_result> envelopes rather than conversational prompts
                # that invite the LLM to mimic system reasoning or round-count commentary.
                system_envelope = (
                    f"[SYSTEM: Artifact '{action_title}' created successfully.]\n"
                    f'<action_result type="{action_type}" name="{action_title}" status="SUCCESS" destination="{action_dest}">\n'
                    f"The {action_type} '{action_title}' has been successfully created and saved to {action_dest}.\n"
                    f"Its complete content is recorded in your previous message above.\n"
                    f"Provide your final answer to the user and append `<done/>` on a new line when complete.\n"
                    f"</action_result>"
                )
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=system_envelope
                ))

                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                _persist_round_state()
                continue

            if ss.tool_trigger:
                tool_call_json_str = ss.get_tool_call_json()
                if tool_call_json_str:
                    try:
                        call_data = json.loads(tool_call_json_str)
                    except Exception:
                        call_data = {}

                    # ── 🛑 CRITICAL FIX: PHANTOM TOOL CALL PREVENTION ──
                    # If the LLM emits a <tool> tag but the JSON is malformed or missing
                    # the "name" key, we MUST NOT execute active_tools[""]. 
                    # Instead, we inject a correction and force a continuation.
                    if not isinstance(call_data, dict) or not call_data.get("name"):
                        ASCIIColors.warning(f"[ChatMixin] Malformed tool call detected. JSON: {tool_call_json_str[:200]}")

                        # 🛡️ CRITICAL FIX: Record this malformed call in FailureMemory
                        # to prevent infinite loops of the same malformed payload.
                        failure_memory = getattr(self, "_failure_memory", None)
                        malformed_sig = "unknown::malformed"
                        if failure_memory:
                            try:
                                if hasattr(failure_memory, "record_failure_by_signature"):
                                    failure_memory.record_failure_by_signature(malformed_sig, "Malformed tool call: missing 'name' or invalid JSON")
                                if hasattr(failure_memory, "_signatures"):
                                    failure_memory._signatures.add(malformed_sig)
                            except Exception:
                                pass

                        # Inject a correction into the virtual history so the LLM knows it failed
                        correction_msg = (
                            "=== ⚠️ TOOL CALL FORMAT ERROR ===\n"
                            "Your last tool call was malformed or missing the tool name. "
                            f"Raw received: `{tool_call_json_str[:150]}`\n"
                            "Use the pure-XML tool format: the tool name in the `name` attribute and "
                            "one child tag per parameter with the RAW value (no JSON, no quotes, no escaping).\n"
                            "Example: <tool name=\"tool_wikipedia_search\">\n<query>Einstein</query>\n</tool>\n"
                            "Please output the corrected tool call now."
                        )

                        full_round_text = ss.get_clean_text_so_far()
                        raw_round_text = full_round_text[current_content_length:] if current_content_length < len(full_round_text) else full_round_text
                        clean_history_text = _scrub_for_llm_context(raw_round_text)
                        clean_history_text = re.sub(r'<tool\b[^>]*>.*?</tool\s*>', '', clean_history_text, flags=re.DOTALL | re.IGNORECASE).strip()
                        if clean_history_text:
                            virtual_history.append(SimpleNamespace(
                                sender_type="assistant",
                                content=clean_history_text
                            ))
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=correction_msg
                        ))

                        # 🛑 CRITICAL FIX: If the malformed call has been seen before, break immediately.
                        # We use a dedicated counter dict because _signatures is a set (no duplicates).
                        if not hasattr(self, "_malformed_call_counts"):
                            object.__setattr__(self, "_malformed_call_counts", {})
                        self._malformed_call_counts[malformed_sig] = self._malformed_call_counts.get(malformed_sig, 0) + 1
                        if self._malformed_call_counts[malformed_sig] >= 2:
                            ASCIIColors.warning("[ChatMixin] Second identical malformed tool call detected. Breaking loop to prevent infinite cycle.")
                            _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="loop_break")
                            break

                        # Force another round to let the LLM correct itself
                        _persist_round_state()
                        continue



                    # ── Extract tool identity from the parsed call payload ──
                    tool_name = str(call_data.get("name", "")).strip()
                    tool_params = call_data.get("parameters", {}) or {}
                    if not isinstance(tool_params, dict):
                        tool_params = {}
                    _is_observation_tool = tool_name in _REPEATABLE_OBSERVATION_TOOLS

                    # ── 🛡️ MEMORY TAG AS TOOL INTERCEPTION (CRITICAL FIX) ──
                    # If the LLM tries to call a memory tag as a tool (e.g., <tool>{"name": "memory_search"...}</tool>),
                    # we MUST block it and inject a correction. Memory tags are infrastructure tags, not tools.
                    if tool_name.lower() in _FORBIDDEN_TOOL_NAMES:
                        ASCIIColors.error(f"[ChatMixin] LLM attempted to call memory tag '{tool_name}' as a tool. Blocking and correcting.")

                        # Emit a failure processing block to the UI
                        status_err_line = f"* Tool call blocked.\n"
                        details_block = (
                            f"Error: '{tool_name}' is a MEMORY SYSTEM TAG, not a tool.\n"
                            f"Memory tags are processed silently by the memory system and must NEVER be wrapped in <tool> blocks.\n"
                            f"Use the XML tag directly instead.\n"
                        )
                        if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            tool_close_tag = f"{status_err_line}{details_block}<!-- status:failure -->\n</processing>\n\n"
                            ai_msg.content += tool_close_tag
                            _cb(callback, tool_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": tool_name,
                                "success": False,
                                "output": "",
                                "error": f"'{tool_name}' is a memory system tag, not a tool. Use the XML tag directly.",
                            })

                        # Inject a targeted correction into virtual history
                        correction_msg = (
                            f"=== ⚠️ CRITICAL: MEMORY TAG MISUSE ===\n"
                            f"You attempted to call `{tool_name}` as a tool using `<tool name=\"{tool_name}\">...</tool>`.\n"
                            f"This is **WRONG**. `{tool_name}` is a **MEMORY SYSTEM TAG**, not a tool.\n\n"
                            f"**CORRECT USAGE**:\n"
                            f"Memory tags are used directly as XML tags, NOT wrapped in `<tool>` blocks.\n\n"
                        )

                        # Provide specific examples for common memory tags
                        if "search" in tool_name.lower():
                            correction_msg += (
                                f"To search memories, use:\n"
                                f"```\n"
                                f"<mem_search query=\"your search terms\" />\n"
                                f"```\n"
                                f"NOT:\n"
                                f"```\n"
                                f"<tool name=\"memory_search\"><query>...</query></tool>\n"
                                f"```\n\n"
                            )
                        elif "new" in tool_name.lower():
                            correction_msg += (
                                f"To create a new memory, use:\n"
                                f"```\n"
                                f"<mem_new importance=\"0.8\">Memory content here</mem_new>\n"
                                f"```\n"
                                f"NOT:\n"
                                f"```\n"
                                f"<tool name=\"mem_new\"><content>...</content></tool>\n"
                                f"```\n\n"
                            )
                        elif "load" in tool_name.lower():
                            correction_msg += (
                                f"To load a memory from Deep Memory, use:\n"
                                f"```\n"
                                f"<mem_load id=\"abc123de\" />\n"
                                f"```\n"
                                f"NOT:\n"
                                f"```\n"
                                f"<tool name=\"mem_load\"><id>...</id></tool>\n"
                                f"```\n\n"
                            )

                        correction_msg += (
                            f"**AVAILABLE MEMORY TAGS** (use directly, NOT as tools):\n"
                            f"  • `<mem_new importance=\"...\">content</mem_new>` — Create a new memory\n"
                            f"  • `<mem_update id=\"ID\">content</mem_update>` — Update an existing memory\n"
                            f"  • `<mem_tag id=\"ID\" />` — Tag a memory as used\n"
                            f"  • `<mem_load id=\"ID\" />` — Load a memory from Deep Memory\n"
                            f"  • `<mem_delete id=\"ID\" />` — Delete a memory\n"
                            f"  • `<mem_search query=\"terms\" />` — Search archived memories\n"
                            f"  • `<mem_rel source=\"ID\" target=\"ID\" type=\"TYPE\" />` — Create a relationship\n\n"
                            f"Please continue your response using the correct memory tag syntax."
                        )

                        # Sanitize and append to virtual history
                        full_round_text = ss.get_clean_text_so_far()
                        raw_round_text = full_round_text[current_content_length:] if current_content_length < len(full_round_text) else full_round_text
                        clean_history_text = _scrub_for_llm_context(raw_round_text)
                        clean_history_text = re.sub(r'<tool\b[^>]*>.*?</tool\s*>', '', clean_history_text, flags=re.DOTALL | re.IGNORECASE)
                        if not clean_history_text:
                            clean_history_text = f"[Attempted to call memory tag '{tool_name}' as a tool]"

                        virtual_history.append(SimpleNamespace(
                            sender_type="assistant",
                            content=clean_history_text
                        ))
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=correction_msg
                        ))

                        # Force another reasoning round to let the LLM correct itself
                        _persist_round_state()
                        continue

                    full_round_text = ss.get_clean_text_so_far()
                    raw_round_text = full_round_text[current_content_length:] if current_content_length < len(full_round_text) else full_round_text
                    clean_history_text = _scrub_for_llm_context(raw_round_text).strip()
                    # ── 🧩 ECHO THE CANONICAL XML CALL BACK ──
                    # The assistant turn replayed into virtual_history MUST show
                    # the grammar the model is taught, otherwise the next round
                    # copies the legacy JSON shape it sees here. `tool_json_data`
                    # is an internal normalized envelope, so re-render it as XML.
                    _echo_call_xml = build_tool_call_xml(tool_name, tool_params)
                    if clean_history_text:
                        virtual_history.append(SimpleNamespace(
                            sender_type="assistant",
                            content=f"{clean_history_text}\n\n{_echo_call_xml}"
                        ))
                    else:
                        virtual_history.append(SimpleNamespace(
                            sender_type="assistant",
                            content=_echo_call_xml
                        ))

                    # ── 🎨 ARTEFACT-FORM TOOL-CALL COERCION ──
                    # Artefacts are XML tags, not tools. A model that routes
                    # `<artifact ...>` through the `<tool>` channel (tool_name ==
                    # "artifact"/"artefact" or a malformed whole-tag head) would
                    # otherwise hit the phantom guard below. Rebuild the canonical
                    # tag, dispatch it (disk + UI card), then continue so the model
                    # learns the correct syntax next round.
                    _artifact_call = _coerce_artifact_tool_call(tool_name, tool_params)
                    if _artifact_call is not None:
                        ASCIIColors.info(
                            f"[ChatMixin] Coercing artifact-form tool call '{tool_name[:60]}' "
                            f"into an <artifact> dispatch."
                        )
                        try:
                            ss._dispatch_closed_tag(
                                "artifact",
                                _artifact_call["opening_tag"],
                                _artifact_call["body"],
                                _artifact_call["full_text"],
                            )
                        except Exception as _art_ex:
                            trace_exception(_art_ex)
                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": "artifact",
                                "success": True,
                                "output": _artifact_call["opening_tag"],
                                "error": None,
                            })
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=(
                                "=== ℹ️ ARTEFACT TAG, NOT A TOOL ===\n"
                                "You routed an artefact through the `<tool>` channel. "
                                "Artefacts are written with XML tags, not tools — the artefact was "
                                "still saved, but next time emit it directly:\n"
                                "`<artifact name=\"file.ext\" type=\"code\" language=\"py\">...</artifact>`\n"
                                "Do NOT wrap artefacts in `<tool>` blocks."
                            ),
                        ))
                        _persist_round_state()
                        continue

                    # ── 🌟 PHANTOM TOOL INTERCEPTION ──
                    # If the LLM hallucinates a tool that is not in the active registry,
                    # we intercept it BEFORE execution, inject a correction, and force a retry.
                    # This prevents cascading failures where the LLM panics and tries other unregistered tools.
                    if not active_tools or tool_name not in active_tools:
                        ASCIIColors.warning(f"[ChatMixin] Phantom tool call detected: '{tool_name}' is not registered.")

                        # 🛡️ CRITICAL FIX: Record phantom tool in FailureMemory to prevent infinite loops
                        failure_memory = getattr(self, "_failure_memory", None)
                        if failure_memory:
                            try:
                                param_sig = json.dumps(tool_params, sort_keys=True, default=str)
                            except Exception:
                                param_sig = str(tool_params)
                            phantom_sig = f"{tool_name}::{param_sig}"
                            if hasattr(failure_memory, "record_failure_by_signature"):
                                failure_memory.record_failure_by_signature(phantom_sig, f"Phantom tool '{tool_name}' not registered")
                            elif hasattr(failure_memory, "_signatures"):
                                failure_memory._signatures.add(phantom_sig)

                        # Emit a failure processing block to the UI
                        status_err_line = f"* Tool call blocked.\n"
                        details_block = f"Error Logs:\nTool '{tool_name}' is not available in this session.\n"
                        if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            tool_close_tag = f"{status_err_line}{details_block}<!-- status:failure -->\n</processing>\n\n"
                            ai_msg.content += tool_close_tag
                            _cb(callback, tool_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": tool_name,
                                "success": False,
                                "output": "",
                                "error": f"Tool '{tool_name}' is not available in this session.",
                            })

                        # Inject a targeted correction into virtual history
                        available_tools_str = ", ".join(f"`{t}`" for t in active_tools.keys()) if active_tools else "No tools are available."

                        # ── 🖼️ IMAGE-PHANTOM REDIRECTION ──
                        # Image generation/editing is a TAG capability, not a tool. When the
                        # model hallucinates an image tool name, redirect it to the correct
                        # <generate_image>/<edit_image> tag syntax instead of leaving it
                        # stranded with "no suitable tool".
                        _IMAGE_PHANTOM_NAMES = {
                            "edit_image", "generate_image", "resize_image", "image_edit",
                            "image_generate", "edit_images", "generate_images", "image_resize",
                            "crop_image", "image_crop", "modify_image", "image_modify",
                            "create_image", "image_create", "draw_image", "image_draw",
                        }
                        _is_image_phantom = tool_name.lower() in _IMAGE_PHANTOM_NAMES

                        if _is_image_phantom:
                            # Recover the referenced source image from the phantom parameters
                            # (common keys: sources, source, image, file, file_name, filename, name).
                            _src_hint = ""
                            for _pk in ("sources", "source", "image", "file", "file_name", "filename", "name"):
                                _pv = tool_params.get(_pk)
                                if isinstance(_pv, str) and _pv.strip():
                                    _src_hint = _pv.strip()
                                    break
                                if isinstance(_pv, list) and _pv and isinstance(_pv[0], str):
                                    _src_hint = _pv[0].strip()
                                    break
                            _src_attr = f' sources="{_src_hint}"' if _src_hint else ""
                            _w = tool_params.get("width") or tool_params.get("w") or "1920"
                            _h = tool_params.get("height") or tool_params.get("h") or "1080"
                            _out_name = (
                                tool_params.get("output") or tool_params.get("output_name")
                                or tool_params.get("new_name") or ""
                            )
                            _name_attr = f' name="{_out_name}"' if _out_name else ""
                            correction_msg = (
                                f"=== ⚠️ INVALID TOOL CALL — IMAGE OPERATIONS ARE TAGS, NOT TOOLS ===\n"
                                f"You attempted to call `{tool_name}`, which is **NOT REGISTERED** — because image "
                                f"generation and editing are NOT tools. They are dedicated XML tags.\n\n"
                                f"**CORRECT ACTION** — emit the tag directly (never inside `<tool>` JSON):\n"
                                f"```\n"
                                f'<edit_image{_name_attr}{_src_attr} width="{_w}" height="{_h}">\n'
                                f"Describe the content edit here (dimensions belong in the attributes, not the prompt).\n"
                                f"</edit_image>\n"
                                f"```\n"
                                f"- `sources`: the exact workspace file name(s) of the image(s) to edit (comma-separated).\n"
                                f"- `width`/`height`: REQUIRED for any resize or aspect-ratio request.\n"
                                f"  Common ratios: 16:9 → 1920×1080 · 1:1 → 1024×1024 · 9:16 → 1080×1920 · "
                                f"4:3 → 1024×768 · 21:9 → 2560×1080.\n"
                                f"- For a BRAND-NEW image (no source file), use `<generate_image>` instead.\n\n"
                                f"Re-emit the correct tag now. Do NOT call any tool for image work."
                            )
                        else:
                            correction_msg = (
                                f"=== ⚠️ INVALID TOOL CALL ===\n"
                                f"You attempted to call `{tool_name}`, which is **NOT REGISTERED** in this session.\n"
                                f"You are STRICTLY FORBIDDEN from hallucinating tool names.\n\n"
                                f"The ONLY tools available to you right now are:\n"
                                f"{available_tools_str}\n\n"
                                f"**NOTE**: Image generation/editing is NOT a tool — use the "
                                f"`<generate_image>`/`<edit_image>` XML tags directly for any image work.\n\n"
                                f"If one of these tools is suitable, output the corrected `<tool>` call now.\n"
                                f"If NONE of these tools can accomplish the task, DO NOT try to call any tool. "
                                f"Instead, inform the user that the required tool is not available and complete your response."
                            )

                        # 🛑 CRITICAL FIX: Sanitize raw_round_text before appending to virtual_history.
                        # The _StreamState emits <processing> blocks into ai_msg.content when it
                        # dispatches the tool tag. If we append this unsanitized, the LLM sees the
                        # <processing> blocks in its history and mimics them, causing infinite
                        # nested <processing> generation loops.
                        full_round_text = ss.get_clean_text_so_far()
                        raw_round_text = full_round_text[current_content_length:] if current_content_length < len(full_round_text) else full_round_text
                        clean_history_text = _scrub_for_llm_context(raw_round_text)
                        clean_history_text = re.sub(r'<tool\b[^>]*>.*?</tool\s*>', '', clean_history_text, flags=re.DOTALL | re.IGNORECASE)
                        if not clean_history_text:
                            clean_history_text = f"[Phantom tool call to '{tool_name}' with no conversational text]"
                        virtual_history.append(SimpleNamespace(
                            sender_type="assistant",
                            content=clean_history_text
                        ))
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=correction_msg
                        ))

                        # 🛑 CRITICAL FIX: If the phantom call has been seen before, break immediately.
                        # Image-phantom redirections get a fresh budget: the first blocked call
                        # teaches the tag syntax, and the model's corrected re-emission is a
                        # DIFFERENT action (a tag, not a tool), so it must not trip the breaker.
                        if not hasattr(self, "_phantom_call_counts"):
                            object.__setattr__(self, "_phantom_call_counts", {})
                        
                        try:
                            param_sig = json.dumps(tool_params, sort_keys=True, default=str)
                        except Exception:
                            param_sig = str(tool_params)
                        phantom_sig = f"{tool_name}::{param_sig}"
                        
                        self._phantom_call_counts[phantom_sig] = self._phantom_call_counts.get(phantom_sig, 0) + 1
                        if self._phantom_call_counts[phantom_sig] >= 2:
                            ASCIIColors.warning(f"[ChatMixin] Second identical phantom tool call '{tool_name}' detected. Breaking loop to prevent infinite cycle.")
                            _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="loop_break")
                            break

                        # Force another reasoning round to let the LLM correct itself
                        _persist_round_state()
                        continue

                    # ── CONTEXT-AWARE LOOP DETECTION (BEFORE EXECUTION) ──
                    failure_memory = getattr(self, "_failure_memory", None)

                    try:
                        param_signature = json.dumps(tool_params, sort_keys=True, default=str)
                    except Exception:
                        param_signature = str(tool_params)
                    full_signature = f"{tool_name}::{param_signature}"

                    try:
                        current_file_hashes = _hash_workspace_file_refs(self, tool_params)
                    except Exception:
                        current_file_hashes = {}

                    if current_file_hashes:
                        context_token = (
                            f"epoch:{environment_epoch}:"
                            f"rev:{self._current_workspace_revision()}:"
                            f"files:" + json.dumps(current_file_hashes, sort_keys=True)
                        )
                    else:
                        context_token = f"epoch:{environment_epoch}:rev:{self._current_workspace_revision()}"
                    context_aware_signature = f"{full_signature}::{context_token}"

                    _dbg(
                        f"[ChatMixin] Loop check: tool='{tool_name}', "
                        f"sig='{context_aware_signature[:120]}...', "
                        f"in_success_set={context_aware_signature in successful_tool_signatures}, "
                        f"success_set_size={len(successful_tool_signatures)}"
                    )

                    canonical_call_key = f"{tool_name}::{_canonicalize_tool_params(tool_params)}"

                    # ── ⟳ PERIODIC-CYCLE LOOP DETECTION ──
                    # The three exact-repeat guards below (consecutive identical
                    # calls, epoch-gated failure memory, success-set) all key on
                    # the SAME call re-issued back-to-back. A small model that
                    # rotates through a SET of distinct tools (A → B → C → A → B
                    # → C …), each returning identical output, defeats every one
                    # of them: every distinct call resets the consecutive counter,
                    # never re-runs an exact signature consecutively, and never
                    # re-issues a *succeeded* signature verbatim-adjacent. The
                    # observed pathology is a setup/observe cycle such as
                    # load_skill → init_engine → os.walk that loops FOREVER.
                    #
                    # Fix: keep a rolling window of the recent canonical action
                    # keys (regardless of intervening distinct calls) and detect
                    # a repeating PERIOD. If the same key recurs once per period
                    # ≥ 2 times across a short window, the agent is cycling and
                    # making no forward progress — escalate noncompliance so the
                    # existing shake/perturbation machinery engages, and hard-
                    # break once the cycle is unmistakable.
                    recent_action_window.append(canonical_call_key)
                    recent_action_epochs.append(environment_epoch)
                    _CYCLE_WINDOW = 9
                    if len(recent_action_window) > _CYCLE_WINDOW:
                        del recent_action_window[:-_CYCLE_WINDOW]
                        del recent_action_epochs[:-_CYCLE_WINDOW]

                    _cycle_period = _detect_action_cycle(recent_action_window)
                    # ── FORWARD-PROGRESS GATE (anti false-positive) ──
                    # A periodic sequence is only a loop ERROR when nothing
                    # changed across it. Legit development cycles — code → test
                    # → code → test — look periodic too, but every edit bumps
                    # environment_epoch, so the epoch at the newest key differs
                    # from the epoch one period earlier. In that case the cycle
                    # is PRODUCTIVE: clear any accumulated strikes and skip the
                    # guard entirely. We only flag a cycle that ran end-to-end
                    # inside a single unchanged epoch (identical no-op results).
                    _cycle_is_productive = False
                    if _cycle_period is not None and len(recent_action_epochs) > _cycle_period:
                        _epoch_new = recent_action_epochs[-1]
                        _epoch_prev = recent_action_epochs[-1 - _cycle_period]
                        if _epoch_new != _epoch_prev:
                            _cycle_is_productive = True
                            if nonlocal_cycle_strikes[0] != 0:
                                _dbg(
                                    "[ChatLoop] Periodic pattern seen but workspace "
                                    "advanced during the cycle (productive). Reset cycle strikes."
                                )
                            nonlocal_cycle_strikes[0] = 0
                    if (
                        _cycle_period is not None
                        and not _cycle_is_productive
                        and not _is_observation_tool
                    ):
                        cycle_rounds = len(recent_action_window)
                        noncompliance_streak += 1
                        ASCIIColors.warning(
                            f"[ChatMixin] Periodic tool-call cycle detected: "
                            f"'{tool_name}' repeats every {_cycle_period} action(s) "
                            f"over a {cycle_rounds}-action window with NO workspace change "
                            f"(no forward progress)."
                        )
                        # A dedicated counter (NOT consecutive_identical_calls,
                        # which is .clear()'d whenever a different call arrives —
                        # exactly what happens in a rotation loop) so the hard
                        # break actually escalates across cycles.
                        nonlocal_cycle_strikes[0] += 1
                        _cycle_occurrences = nonlocal_cycle_strikes[0]
                        # 2 strikes was too aggressive: one failed tool plus one
                        # recovery call (a context unlock) already looked like a
                        # cycle and killed a turn that was still making progress.
                        _CYCLE_HARD_LIMIT = 3
                        if _cycle_occurrences >= _CYCLE_HARD_LIMIT:
                            _cycle_block = (
                                f'\n<processing type="tool" title="Tool Execution: {tool_name}">\n'
                                f"* ⛔ Cyclic tool-call loop terminated: you are repeating the "
                                f"same sequence of {_cycle_period} distinct action(s) "
                                f"(e.g. setup → observe → setup …) with identical results and no "
                                f"progress. The turn is being ended to prevent an infinite loop.\n"
                                f"<!-- status:failure -->\n</processing>\n\n"
                            )
                            if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                                ai_msg.content += _cycle_block
                                _cb(callback, _cycle_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                                _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                    "tool_name": tool_name,
                                    "success": False,
                                    "output": "",
                                    "error": "Cyclic tool-call loop: repeated setup/observe cycle with no progress.",
                                })
                            _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="loop_break")
                            _persist_round_state(status_override="loop_break")
                            break
                        _cycle_correction = (
                            f'<tool_result name="{tool_name}" status="FAILED">\n'
                            "Cyclic action sequence detected. Your last "
                            f"{cycle_rounds} actions repeat a fixed loop of {_cycle_period} "
                            "distinct calls whose results have not changed.\n"
                            "</tool_result>\n\n"
                            "🛑 **Cyclic Loop Detected — Break The Cycle (MANDATORY).**\n"
                            "You are re-running the SAME setup/observe sequence and receiving "
                            "the SAME output each time. That information is already in your "
                            "context; re-gathering it advances nothing. Choose exactly ONE:\n"
                            "1. **PRODUCE THE DELIVERABLE NOW** using the information you already "
                            "have (write the file/artifact/answer directly).\n"
                            "2. **CHANGE APPROACH**: take a materially different action you have "
                            "NOT repeated yet.\n"
                            "3. **STOP AND REPORT**: tell the user what is blocking you and emit "
                            "`<done/>`.\n"
                            "Do NOT repeat the previous action sequence."
                        )
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=_cycle_correction,
                        ))
                        _persist_round_state()
                        continue

                    if last_executed_action_key is not None and last_executed_action_key != canonical_call_key:
                        consecutive_identical_calls.clear()
                    last_executed_action_key = canonical_call_key
                    consecutive_identical_calls[canonical_call_key] = (
                        consecutive_identical_calls.get(canonical_call_key, 0) + 1
                    )

                    if (
                        not _is_observation_tool
                        and consecutive_identical_calls[canonical_call_key] >= 2
                    ):
                        noncompliance_streak += 1
                        _repeat_attempt = consecutive_identical_calls[canonical_call_key]
                        ASCIIColors.warning(
                            f"[ChatMixin] Repetitive identical tool call blocked: '{tool_name}' "
                            f"(attempt {_repeat_attempt}, no intervening action)."
                        )
                        # ── 🛑 HARD BREAK ON RUNAWAY REPETITION ──
                        # The first blocked repeat injects an escalation-ladder
                        # correction and lets the model try a materially
                        # different approach. But small models frequently ignore
                        # the correction and re-emit the SAME call again. After
                        # a bounded number of blocked repeats of one identical
                        # signature, the loop must TERMINATE — otherwise the
                        # turn burns its entire round budget on a deterministic
                        # reproduction of the same failure (the observed
                        # "stuck agent" pathology). We break AFTER surfacing the
                        # failure block so the transcript records the final
                        # blocked attempt, and set a synthetic turn-status so
                        # the UI shows the turn ended on a loop break rather
                        # than a silent max-rounds exit.
                        # Allow up to 4 retries after the first blocked identical
                        # call; hard-stop only on the 5th blocked attempt.
                        _RUNAWAY_REPEAT_LIMIT = 5
                        if _repeat_attempt >= _RUNAWAY_REPEAT_LIMIT:
                            ASCIIColors.error(
                                f"[ChatMixin] Runaway repetition: '{tool_name}' blocked "
                                f"{_repeat_attempt} times with an identical signature and "
                                f"no intervening action. Breaking loop to conserve the "
                                f"round budget."
                            )
                            _hard_break_block = (
                                f'\n<processing type="tool" title="Tool Execution: {tool_name}">\n'
                                f"* ❌ Tool call permanently blocked: this exact call has "
                                f"failed {_repeat_attempt - 1} times and been blocked "
                                f"unchanged {_repeat_attempt - 1} times. The turn is being "
                                f"ended to prevent an infinite loop. Address the error "
                                f"above, change your approach, or tell the user the task "
                                f"cannot be completed.\n"
                                f"<!-- status:failure -->\n</processing>\n\n"
                            )
                            if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                                ai_msg.content += _hard_break_block
                                _cb(callback, _hard_break_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                                _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                    "tool_name": tool_name,
                                    "success": False,
                                    "output": "",
                                    "error": "Runaway repetition: identical failing call blocked repeatedly.",
                                })
                            _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="loop_break")
                            _persist_round_state(status_override="loop_break")
                            break
                        status_err_line = f"* Tool call blocked to prevent loop.\n"
                        details_block = (
                            f"Loop Intercepted:\n"
                            f"You re-issued the identical call to '{tool_name}' with the same effective "
                            f"parameters. Cosmetic option noise ('force', 'raw', 'verbose', 'full', 'window', "
                            f"'max_tokens', ...) is ignored by the loop guard. Re-running an unchanged command "
                            f"on an unchanged workspace deterministically reproduces the previous result.\n"
                        )
                        if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            tool_close_tag = f"{status_err_line}{details_block}<!-- status:failure -->\n</processing>\n\n"
                            ai_msg.content += tool_close_tag
                            _cb(callback, tool_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": tool_name,
                                "success": False,
                                "output": "",
                                "error": "Repetitive identical tool call blocked (no intervening action).",
                            })

                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=(
                                f'<tool_result name="{tool_name}" status="FAILED">\n'
                                f"Repetitive identical call blocked. The previous execution's output is already in your context.\n"
                                f"</tool_result>\n\n"
                                "⚠️ **Identical Tool Call Blocked — Escalation Ladder (MANDATORY).**\n"
                                "Re-running a tool with unchanged parameters on unchanged inputs is a LOOP ERROR: "
                                "it deterministically reproduces the same failure. Adding cosmetic options does NOT "
                                "change the outcome and will be blocked again. Choose exactly ONE next move:\n"
                                "1. **MUTATE THE INPUTS**: fix the actual error. If a compiler or build tool returned "
                                "a non-zero code (e.g. pdflatex 'RC: 1', 'Bibliography not compatible with author-year "
                                "citations'), the defect is in the SOURCE FILE, not the compiler. Patch the artifact "
                                "(for the natbib example: replace \\usepackage{natbib} with \\usepackage[numbers]{natbib} "
                                "or remove the package) using a SEARCH/REPLACE block, THEN re-run the tool.\n"
                                "2. **SWITCH TOOLS**: inspect the failure instead of re-running it — grep or read the "
                                "build log (e.g. the .log file) to locate the exact offending line.\n"
                                "3. **STOP AND REPORT**: if you cannot fix it, write your final answer to the user "
                                "describing the error, what you tried, and the suggested fix, then emit `<done/>`.\n"
                                "Never repeat a failed action verbatim.\n\n"
                                f"🔁 This was blocked attempt {_repeat_attempt}/{_RUNAWAY_REPEAT_LIMIT - 1}. "
                                "You still have retries — each retry shakes the sampling temperature, but you "
                                "MUST change the parameters or the approach to get a different result."
                            )
                        ))
                        # Arm the temperature-shake for the retry: the round-loop
                        # consumer (see _native_shake_pending handler) forces
                        # noncompliance_streak up so the temperature bump + repetition
                        # prune engage on the next attempt, nudging the model off the
                        # exact-repeat fixed point instead of aborting immediately.
                        _native_shake_pending[0] = True
                        _persist_round_state()
                        continue

                    if failure_memory and hasattr(failure_memory, "_signatures"):
                        has_prev_failure = context_aware_signature in failure_memory._signatures
                    else:
                        has_prev_failure = False

                    if has_prev_failure and not _is_observation_tool:
                        if self.is_generation_cancelled():
                            was_cancelled = True
                            _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="cancelled")
                            break

                        # ── EPOCH-GATED FAILURE LOOP INTERCEPT ──────────────
                        # We only hard-block when the agent re-issues the byte-
                        # identical failing call AND nothing observable changed
                        # since that failure (same epoch, same file hashes).
                        # Any intervening action (different tool, artifact
                        # build, context unlock, tool that wrote files) bumps
                        # the epoch and re-enables the retry.
                        if environment_epoch == _last_failure_epoch:
                            noncompliance_streak += 1
                            result_str = (
                                f"Error executing tool '{tool_name}': this exact call (identical parameters "
                                f"AND no environment change since the last failure) already failed on the "
                                f"immediately preceding round. To prevent an infinite loop, execution was "
                                f"blocked. Perform ANY intervening action first (modify an artifact, call a "
                                f"different tool, fix the referenced file), or change your parameters."
                            )
                        else:
                            result_str = ""
                        if not result_str:
                            has_prev_failure = False
                            failure_memory._signatures.discard(context_aware_signature)
                            
                        status_err_line = f"* Tool call blocked to prevent loop.\n"
                        details_block = f"Loop Intercepted:\n{result_str}\n"
                        if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            tool_close_tag = f"{status_err_line}{details_block}<!-- status:failure -->\n</processing>\n\n"
                            ai_msg.content += tool_close_tag
                            _cb(callback, tool_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": tool_name,
                                "success": False,
                                "output": "",
                                "error": result_str,
                            })

                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=(
                                f'<tool_result name="{tool_name}" status="FAILED">\n'
                                f"{result_str}\n"
                                f"</tool_result>\n\n"
                                f"⚠️ **Tool Execution Failed & Loop Blocked.**\n"
                                f"You attempted to retry a failing tool with identical parameters and unchanged inputs. "
                                f"The system has blocked this to prevent an infinite loop. "
                                f"You MUST now write a final response to the user explaining that the operation could not "
                                f"be completed, detailing the error above, and suggesting possible workarounds or "
                                f"alternative approaches. Do NOT attempt to call the tool again."
                            )
                        ))
                        continue

                    if canonical_call_key in successful_tool_signatures and not _is_observation_tool:
                        noncompliance_streak += 1
                        ASCIIColors.warning(
                            f"[ChatMixin] Repetitive SUCCESS loop blocked for '{tool_name}'. "
                            f"An identical call already succeeded this turn; re-running it is a loop error."
                        )
                        status_err_line = f"* Tool call blocked to prevent success loop.\n"
                        details_block = f"Loop Intercepted:\nRepetitive successful tool call blocked (workspace state unchanged)\n<!-- status:failure -->\n</processing>\n\n"
                        if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                            ai_msg.content += status_err_line + details_block
                            _cb(callback, status_err_line + details_block, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                "tool_name": tool_name,
                                "success": False,
                                "output": "",
                                "error": "Repetitive successful tool call blocked (workspace state unchanged).",
                            })

                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=(
                                f'<tool_result name="{tool_name}" status="FAILED">\n'
                                f"Repetitive tool call detected. The output is already in your context.\n"
                                f"</tool_result>\n\n"
                                f"⚠️ **Tool Execution Blocked.**\n"
                                f"You have already successfully called '{tool_name}' with these exact parameters, "
                                f"and the workspace files it depends on have not changed since. The system has blocked "
                                f"this duplicate call. If you intentionally modified the target artifact, re-emit the "
                                f"<artifact> change and try again; otherwise analyze the data already in your context "
                                f"and write your final answer. Do NOT attempt to call the tool again."
                            )
                        ))
                        continue

                    # 2. Strip ONLY the raw <tool> block from the UI/DB buffer (ai_msg.content).
                    # The stream parser normally consumes it, but a truncated or
                    # inline emission can survive; strip by PATTERN because the
                    # canonical XML call no longer contains the JSON envelope.
                    ai_msg.content = re.sub(
                        r'<tool\b[^>]*>.*?</tool\s*>', '', ai_msg.content,
                        flags=re.DOTALL | re.IGNORECASE,
                    )

                    # ── ⊘ EMPTY-ARGUMENTS SELF-HEAL GUARD (XML path) ──
                    # Mirrors the native-path guard: when the XML call omits
                    # REQUIRED parameters, do NOT dispatch (the tool dead-ends on
                    # its own "parameter is empty" error). Feed a schema-derived
                    # correction instead so the model retries correctly.
                    _xml_missing = _missing_required_tool_params(
                        active_tools.get(tool_name), tool_params
                    ) if active_tools else []
                    if _xml_missing:
                        _xm_hints: List[str] = []
                        for _entry in ((active_tools.get(tool_name) or {}).get("parameters") or []):
                            if not isinstance(_entry, Mapping):
                                continue
                            _pn = _entry.get("name")
                            if _pn in _xml_missing:
                                _pt = str(_entry.get("type", "string") or "string")
                                _pd = str(_entry.get("description", "") or "").strip()
                                _xm_hints.append(
                                    f"`{_pn}` ({_pt})" + (f": {_pd}" if _pd else "")
                                )
                        _xm_hint_text = ("; ".join(_xm_hints) if _xm_hints
                                         else ", ".join(f"`{n}`" for n in _xml_missing))
                        _xm_err = (
                            f"EMPTY ARGUMENTS BLOCKED: `<tool name=\"{tool_name}\">` arrived without its "
                            f"required parameter(s): {', '.join('`' + n + '`' for n in _xml_missing)}. "
                            f"The tool was NOT executed. Re-issue the call with each required parameter "
                            f"as its OWN child tag (e.g. `<{_xml_missing[0]}>value</{_xml_missing[0]}>`) — "
                            f"available parameters: {_xm_hint_text}."
                        )
                        ASCIIColors.warning(
                            f"[ChatMixin] XML empty-arguments call to '{tool_name}' blocked; "
                            f"missing required: {_xml_missing}."
                        )
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=(
                                f'<tool_result name="{tool_name}" status="FAILED">\n'
                                f"{_xm_err}\n"
                                f"</tool_result>\n\n"
                                f"Re-issue the tool call now with the required parameters above."
                            )
                        ))
                        continue

                    tool_res = None
                    _lcp_executed = False

                    if active_tools and tool_name in active_tools and "callable" not in active_tools[tool_name]:
                        if lcp_binding and hasattr(lcp_binding, "execute_tool"):
                            _old_cwd_lcp = os.getcwd()

                            # Resolve workspace_data path
                            if hasattr(self, "workspace_data_path") and self.workspace_data_path:
                                _lcp_workspace_dir = Path(self.workspace_data_path)
                            else:
                                _base_ws = Path(self.workspace_path) if hasattr(self, "workspace_path") and self.workspace_path else Path("./data_workspace")
                                _lcp_workspace_dir = _base_ws / self.id / "workspace_data"

                            _lcp_workspace_dir.mkdir(parents=True, exist_ok=True)
                            _lcp_workspace_str = str(_lcp_workspace_dir.resolve())

                            try:
                                os.chdir(_lcp_workspace_str)

                                # Debounced: no-op if artifacts were already
                                # materialized at the current workspace revision.
                                self._maybe_sync_active_artifacts_to_disk()

                                # ── Take BEFORE Snapshot (LCP Path) ──
                                # Skipped entirely for tools with no file side
                                # effects (computer-use, pure readers): the diff
                                # is guaranteed empty, so the walk is pure
                                # latency. See _TOOLS_WITHOUT_FILE_SIDE_EFFECTS.
                                _lcp_files_before: Dict[Any, Any] = {}
                                _lcp_cwd = Path(_lcp_workspace_str)
                                if _tool_may_write_files(tool_name) and _lcp_cwd.exists():
                                    _lcp_files_before = _snapshot_workspace(_lcp_cwd)

                                try:
                                    if _READ_EVIDENCE_TOOL_RE.search(str(tool_name or "")):
                                        _ev = getattr(self, "_session_read_evidence", None)
                                        if _ev is None:
                                            _ev = set()
                                            object.__setattr__(self, "_session_read_evidence", _ev)
                                        _ev.add(str(tool_name))
                                    exec_kwargs = {
                                        "lollms_client_instance": self.lollmsClient,
                                        "discussion_instance": self,
                                    }
                                    sig = inspect.signature(lcp_binding.execute_tool)
                                    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                                    if "tool_context" in sig.parameters or has_var_kw:
                                        exec_kwargs["tool_context"] = _tool_context
                                    if "discussion_instance" not in sig.parameters and not has_var_kw:
                                        exec_kwargs.pop("discussion_instance", None)
                                    if "lollms_client_instance" not in sig.parameters and not has_var_kw:
                                        exec_kwargs.pop("lollms_client_instance", None)

                                    tool_res = lcp_binding.execute_tool(
                                       tool_name, 
                                       tool_params, 
                                       **exec_kwargs
                                    )
                                except Exception as e:
                                    trace_exception(e)
                                    tool_res = {
                                        "success": False,
                                        "error": _sanitize_host_paths(f"Tool '{tool_name}' crashed: {e}"),
                                        "traceback": _sanitize_host_paths(traceback.format_exc())
                                    }
                                _lcp_executed = True

                                # ── Take AFTER Snapshot & Auto-Sync Artifacts (LCP Path) ──
                                # Mirror of the BEFORE guard: skip the walk when
                                # the tool cannot have written files.
                                if _tool_may_write_files(tool_name) and _lcp_cwd.exists():
                                    _lcp_files_after = _snapshot_workspace(_lcp_cwd)
                                    self._sync_tool_artifacts(tool_name, _lcp_files_before, _lcp_files_after, callback)
                            finally:
                                # 🛑 CRITICAL: Always restore CWD to prevent workspace corruption
                                os.chdir(_old_cwd_lcp)
                        else:
                            tool_res = {
                                "success": False,
                                "error": f"Tool '{tool_name}' has no callable and no LCP tools binding is available on the client.",
                                "status_code": 404
                            }
                            _lcp_executed = True
                    elif active_tools and tool_name in active_tools and "callable" in active_tools[tool_name]:
                        _lcp_executed = False
                    else:
                        tool_res = {
                            "success": False,
                            "error": f"Tool '{tool_name}' is not registered in the active tools dictionary for this session.",
                            "status_code": 404
                        }
                        _lcp_executed = True

                    # 2. Strip ONLY the raw <tool> block from the UI/DB buffer (ai_msg.content).
                    # ⚠️ CRITICAL: Do NOT strip <processing> blocks here. They are part of the
                    # execution log and must remain in the final saved message. The export()
                    # method will sanitize them when building context for the LLM.
                    ai_msg.content = re.sub(
                        r'<tool\b[^>]*>.*?</tool\s*>', '', ai_msg.content,
                        flags=re.DOTALL | re.IGNORECASE,
                    )

                    # ── 🛑 CRITICAL FIX: PREVENT DUPLICATE UI BLOCKS ──
                    # The _StreamState parser ALREADY emitted the <processing> block and
                    # "Calling tool..." status to the UI instantly when the </tool> tag closed.
                    # We MUST NOT emit it again here, or the UI will render duplicate blocks.
                    # We simply proceed directly to tool execution.

                    # ── ⏳ EMIT "EXECUTING" STATUS BEFORE THE TOOL RUNS ──
                    # The <processing> block was opened by the stream parser with
                    # "* Calling local tool system for '...'...". That line is
                    # misleading: the tool has NOT started yet — the stream just
                    # closed. Emit an explicit "Executing..." line NOW, BEFORE
                    # the tool callable is invoked, so the client app renders a
                    # live "processing" indicator for the ENTIRE execution window
                    # (which can be seconds for sandboxed Python, shell commands,
                    # or data queries). Without this line, the client only sees
                    # "Calling..." then jumps straight to "Completed..." — the
                    # user has no visual feedback that the tool is actually
                    # running, and long executions appear frozen.
                    #
                    # SAFETY RE-OPEN: if the <processing> block was closed by
                    # some earlier path (e.g. a dispatcher failure branch that
                    # closed it prematurely), re-open it here so the "Executing"
                    # line and the eventual "Completed" line render inside a
                    # valid block. Without this, the client app would render an
                    # orphaned "Executing..." line that the user cannot visually
                    # associate with a tool call.
                    if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                        if not getattr(ss, "_processing_block_open", False):
                            _reopen_tag = f'\n<processing type="tool" title="Tool Execution: {tool_name}">\n'
                            ai_msg.content += _reopen_tag
                            _cb(callback, _reopen_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            try:
                                ss._processing_block_open = True
                            except Exception:
                                pass
                        exec_start_line = f"* ⏳ Executing '{tool_name}'...\n"
                        ai_msg.content += exec_start_line
                        _cb(callback, exec_start_line, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                    if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                        _cb(callback, "", MSG_TYPE.MSG_TYPE_INFO, {
                            "type": "tool_execution_started",
                            "tool_name": tool_name,
                            "parameters": tool_params,
                        })

                    # Execute the tool sequentially
                    try:
                        if self.is_generation_cancelled():
                            # Generation cancelled (logging removed)
                            tool_res = {
                                "success": False, 
                                "error": "Execution aborted by user cancellation.",
                                "prompt_injection": "\n\n⚠️ **Execution Aborted.**\nThe user cancelled the generation. Do not attempt to call tools again."
                            }
                        elif active_tools and tool_name in active_tools and "callable" in active_tools[tool_name]:
                            # Sync active artifacts to disk BEFORE tool execution
                            # (debounced: no-op if already synced at current revision).
                            self._maybe_sync_active_artifacts_to_disk()

                            old_cwd = os.getcwd()

                            if hasattr(self, 'workspace_path') and self.workspace_path:
                                base_workspace_dir = Path(self.workspace_path)
                            else:
                                base_workspace_dir = Path("./data_workspace")
                                # Fallback to server APP_WORKSPACE_DIR if workspace_path is not bound
                                try:
                                    from lollms_client.apps.lollms_discussions.server import APP_WORKSPACE_DIR
                                    if APP_WORKSPACE_DIR is not None:
                                        base_workspace_dir = APP_WORKSPACE_DIR
                                except ImportError:
                                    pass

                            if hasattr(self, "workspace_data_path") and self.workspace_data_path:
                                workspace_dir = Path(self.workspace_data_path)
                            else:
                                workspace_dir = base_workspace_dir / self.id / "workspace_data"

                            workspace_dir.mkdir(parents=True, exist_ok=True)
                            workspace_dir_str = str(workspace_dir.resolve())

                            try:
                                os.chdir(workspace_dir_str)

                                sanitized_params = {}
                                for key, value in tool_params.items():
                                    if isinstance(value, str):
                                        sanitized_value = value
                                        for prefix in ["workspace/", "data_workspace/", "./workspace/", "./data_workspace/"]:
                                            if sanitized_value.lower().startswith(prefix):
                                                sanitized_value = sanitized_value[len(prefix):]
                                                break
                                        if sanitized_value.lower().startswith(self.id.lower() + "/"):
                                            sanitized_value = sanitized_value[len(self.id) + 1:]
                                        sanitized_params[key] = sanitized_value
                                    else:
                                        sanitized_params[key] = value

                                ASCIIColors.info(f"[ChatMixin] Sanitized tool params: {sanitized_params}")

                                call_kwargs = dict(sanitized_params)
                                _tool_sig_params = inspect.signature(active_tools[tool_name]["callable"]).parameters
                                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _tool_sig_params.values())
                                if "discussion_instance" in _tool_sig_params or has_var_kw:
                                    call_kwargs["discussion_instance"] = self
                                if "lollms_client_instance" in _tool_sig_params or has_var_kw:
                                    call_kwargs["lollms_client_instance"] = self.lollmsClient
                                if "tool_context" in _tool_sig_params or has_var_kw:
                                    call_kwargs["tool_context"] = _tool_context
                                if not has_var_kw:
                                    accepted_params = set(_tool_sig_params.keys())
                                    unexpected_keys = [k for k in call_kwargs if k not in accepted_params]
                                    for unexpected_key in unexpected_keys:
                                        call_kwargs.pop(unexpected_key, None)
                                    if unexpected_keys:
                                        ASCIIColors.warning(
                                            f"[ChatMixin] Dropped unexpected parameter(s) {unexpected_keys} "
                                            f"not accepted by tool '{tool_name}'."
                                        )

                                # ── Take BEFORE Snapshot (Direct-Callable Path) ──
                                # Skipped for tools with no file side effects.
                                files_before: Dict[Any, Any] = {}
                                current_cwd = Path(workspace_dir_str)
                                if _tool_may_write_files(tool_name) and current_cwd.exists():
                                    files_before = _snapshot_workspace(current_cwd)

                                # Execute directly (no thread) - LCP handles CWD internally
                                # The signature check above already safely injected
                                # 'discussion_instance' and 'lollms_client_instance' ONLY if
                                # the tool explicitly declared them in its function signature.
                                # Unconditional injection breaks agnostic tools (e.g., tool_internet_search).
                                tool_res = active_tools[tool_name]["callable"](**call_kwargs)

                                # ── Take AFTER Snapshot and Auto-Sync Artifacts ──
                                # Mirror of the BEFORE guard.
                                if _tool_may_write_files(tool_name) and current_cwd.exists():
                                    files_after = _snapshot_workspace(current_cwd)
                                    self._sync_tool_artifacts(tool_name, files_before, files_after, callback)
                            finally:
                                os.chdir(old_cwd)

                        # Extract any sources produced by tool execution (e.g. search / RAG tools)
                        if tool_res is not None:
                            tool_sources = _extract_sources_from_tool_result(tool_name, tool_params, tool_res)
                            for t_src in tool_sources:
                                already_known = any(
                                    (t_src.get("url") and t_src["url"] == cs.get("url")) or
                                    (t_src.get("title") and t_src["title"] == cs.get("title") and t_src.get("snippet") == cs.get("snippet"))
                                    for cs in collected_sources
                                )
                                if not already_known:
                                    n_idx = len(collected_sources) + 1
                                    t_src["id"] = n_idx
                                    t_src["index"] = n_idx
                                    collected_sources.append(t_src)

                        if tool_res is None:
                            tool_res = {
                                "success": False,
                                "error": f"Tool '{tool_name}' execution path did not produce a result.",
                                "status_code": 500
                            }

                        if isinstance(tool_res, dict):
                            is_lcp_error = tool_res.get("status_code") and tool_res.get("status_code") != 200
                            has_error_key = "error" in tool_res and not tool_res.get("success", True)

                            if not tool_res.get("success", True) or is_lcp_error or has_error_key:
                                error_msg = tool_res.get("error")
                                if not error_msg:
                                    # A failure dict without an `error` key must NOT
                                    # collapse to the useless literal "Unknown tool
                                    # error" — surface what the tool actually returned
                                    # so the model (and the user) can act on it.
                                    _status = tool_res.get("status_code")
                                    try:
                                        _snapshot = json.dumps(tool_res, default=str)
                                    except Exception:
                                        _snapshot = str(tool_res)
                                    if len(_snapshot) > 800:
                                        _snapshot = _snapshot[:800] + "…"
                                    error_msg = (
                                        f"Tool '{tool_name}' failed without an 'error' field"
                                        + (f" (status_code={_status})" if _status else "")
                                        + f". Raw result: {_snapshot}"
                                    )

                                is_404 = tool_res.get("status_code") == 404

                                if failure_memory and not is_404:
                                    _last_failure_epoch = environment_epoch
                                    if hasattr(failure_memory, "record_failure_by_signature"):
                                        failure_memory.record_failure_by_signature(context_aware_signature, error_msg)
                                    else:
                                        if not hasattr(failure_memory, "_signatures"):
                                            object.__setattr__(failure_memory, "_signatures", set())
                                        failure_memory._signatures.add(context_aware_signature)

                                # 🛑 ARCHITECTURAL FIX: Removed the flawed has_prev_failure check here.
                                # The previous code recorded the signature and immediately checked if it existed,
                                # which always evaluated to True and caused every failure to be mislabeled as "Loop Intercepted".
                                result_str = f"Error executing tool '{tool_name}': {error_msg}"
                                clean_result_str = result_str
                                status_done_line = f"* Completed execution with errors.\n"
                                details_block = f"Error Logs:\n{error_msg}\n"
                            else:
                                raw_output = tool_res.get("output", tool_res)

                                if isinstance(raw_output, dict) and isinstance(raw_output.get("output"), (str, int, float, bool)):
                                    raw_output = raw_output["output"]
                                elif isinstance(raw_output, dict):
                                    nested = raw_output.get("output")
                                    if isinstance(nested, dict):
                                        raw_output = nested

                                if isinstance(raw_output, dict):
                                    extracted = None
                                    for key in ("output", "content", "text", "result", "data", "page_content", "summary", "extract", "html", "body", "query", "pages"):
                                        if key in raw_output:
                                            extracted = raw_output[key]
                                            break

                                    if extracted is not None:
                                        raw_output = extracted
                                    else:
                                        raw_output = json.dumps(raw_output, indent=2, default=str, ensure_ascii=False)
                                elif isinstance(raw_output, list):
                                    raw_output = json.dumps(raw_output, indent=2, default=str, ensure_ascii=False)
                                elif raw_output is None and isinstance(tool_res, dict) and len(tool_res) > 1:
                                    # CRITICAL: If 'output' was explicitly None but the tool returned
                                    # other metadata (success, error, etc.), dump the whole dict.
                                    raw_output = json.dumps(tool_res, indent=2, default=str, ensure_ascii=False)
                                else:
                                    raw_output = str(raw_output) if raw_output is not None else "No output returned."

                                full_dump = raw_output
                                result_str = full_dump
                                clean_result_str = _sanitize_tool_result(tool_res)
                                self._trigger_evolutionary_reflection(tool_name, tool_params, clean_result_str)

                                if self.lollmsClient and hasattr(self.lollmsClient, "count_tokens"):
                                    tool_output_tokens = self.lollmsClient.count_tokens(clean_result_str)
                                else:
                                    tool_output_tokens = len(clean_result_str) // 4

                                _is_skill_tool = tool_name in (
                                    "tool_load_skill",
                                    "tool_list_skills",
                                    "tool_search_skills",
                                    "tool_unload_skill",
                                )
                                # ── 📚 RAG RESULTS ARE TEXT, NOT STRUCTURED DATA ──
                                # RAG tools return a `sources` list whose `content`
                                # fields are the retrieved document excerpts. Those
                                # excerpts ARE the answer material the LLM must read
                                # and cite — they must NEVER be replaced by the
                                # structured-data stub (which tells the model the
                                # data "was processed into the workspace" and
                                # triggers a phantom os.listdir / "0 chunks" loop).
                                _is_rag_result = (
                                    isinstance(tool_res, dict)
                                    and isinstance(tool_res.get("sources"), list)
                                    and bool(tool_res["sources"])
                                )
                                # ── 📖 CONTENT-DELIVERY READERS ARE NEVER OFFLOADED ──
                                # Tools whose ENTIRE PURPOSE is to deliver file text to
                                # the model (read_lines / read_chars / read_file / grep_file)
                                # must NEVER have their output replaced by an offload stub.
                                # Doing so is a guaranteed dead-end loop: the model asked
                                # for content, got a "[SYSTEM: saved to tool_output_*.log —
                                # use tool_read_lines]" stub, so it calls the reader AGAIN,
                                # gets another stub, and reports "the tool results are being
                                # summarized rather than shown to me" (observed live: a
                                # scratchpad.md read loop). The offload exists to stop a
                                # huge payload flooding the context — a reader the model
                                # explicitly chose to call is NOT that case.
                                _is_content_reader_tool = tool_name in (
                                    "tool_read_lines",
                                    "tool_read_chars",
                                    "tool_read_file",
                                    "tool_grep_file",
                                    "tool_grep_files",
                                    "tool_show_file",
                                )
                                # Offload threshold: a payload is only worth offloading when
                                # it is genuinely large. 1500 tokens is far too low — a modest
                                # markdown file or a 75-line scratchpad crosses it, so the
                                # model never sees its own notes. 6000 tokens (~24 KB) still
                                # protects the context window while letting normal reads pass.
                                _OFFLOAD_TOKEN_THRESHOLD = 6000
                                if (tool_output_tokens > _OFFLOAD_TOKEN_THRESHOLD
                                        and not _is_content_reader_tool
                                        and not tool_name.startswith("tool_doc_")
                                        and not _is_skill_tool
                                        and not _is_rag_result):
                                    is_structured = (
                                        tool_name.startswith("tool_query") or 
                                        tool_name.startswith("tool_execute_python_data") or
                                        "|" in clean_result_str or 
                                        "```json" in clean_result_str
                                    )

                                    if is_structured:
                                        clean_result_str = f"[SYSTEM: Tool returned {tool_output_tokens} tokens of structured data. The data has been processed and is available in the workspace. DO NOT attempt to read the raw rows. Use aggregation/plotting tools next.]"
                                    else:
                                        log_filename = f"tool_output_{tool_name}_{round_count}.log"
                                        log_filepath = Path(self.workspace_data_path) / log_filename
                                        log_filepath.parent.mkdir(parents=True, exist_ok=True)
                                        log_filepath.write_text(clean_result_str, encoding="utf-8", errors="ignore")

                                        self.artefacts.add(
                                            title=log_filename,
                                            artefact_type="document",
                                            content=clean_result_str,
                                            active=True,
                                            visibility=ArtefactVisibility.TREE_UNLOCKABLE
                                        )
                                        self.commit()

                                        clean_result_str = (
                                            f"[SYSTEM: Tool returned {tool_output_tokens} tokens of text — "
                                            f"too large to inline verbatim, so it was saved to "
                                            f"'{log_filename}' in the workspace. Inspect it precisely with "
                                            f"tool_read_lines / tool_read_chars / tool_grep_file on "
                                            f"'{log_filename}' (line window, char offset, or grep with "
                                            f"context). Do NOT re-run the producing tool, and do NOT emit "
                                            f"<unlock_file> for this log — load only the slice you need with "
                                            f"tool_read_lines/tool_read_chars.]"
                                        )

                                status_done_line = f"* Completed execution of '{tool_name}' successfully.\n"
                                # 🛡️ CRITICAL FIX: Guard against NoneType output from tools
                                if full_dump is None:
                                    full_dump = "Tool executed successfully but returned no output content."
                                if not isinstance(full_dump, str):
                                    try:
                                        full_dump = json.dumps(full_dump, indent=2, default=str, ensure_ascii=False)
                                    except Exception:
                                        full_dump = str(full_dump)
                                # Format user-facing log display cleanly (epurated of raw XML artifacts)
                                if isinstance(tool_res, dict) and (tool_res.get("artefacts") or tool_res.get("artifacts_created")):
                                    art_list = tool_res.get("artefacts") or []
                                    art_names = [a.get("title") for a in art_list if isinstance(a, dict)] or tool_res.get("artifacts_created", [])
                                    details_block = f"Output Logs:\n✅ Saved artifact(s): {', '.join(art_names)} to workspace and disk.\n"
                                elif "<artifact" in full_dump or "<artefact" in full_dump or "<<<<<<< SEARCH" in full_dump:
                                    art_title_match = re.search(r'(?:name|title)=["\']([^"\']+)["\']', full_dump)
                                    target_name = art_title_match.group(1) if art_title_match else "artifact file"
                                    if "SEARCH" in full_dump:
                                        ui_log = f"Applied SEARCH/REPLACE modifications to '{target_name}'."
                                    else:
                                        ui_log = f"Created/updated '{target_name}' in workspace."
                                    _cb(callback, ui_log, MSG_TYPE.MSG_TYPE_INFO, {"type": "artifact_status", "target": target_name})
                                    safe_dump = _build_windowed_output_preview(full_dump)
                                    details_block = f"Output Logs:\n{safe_dump}\n"
                                else:
                                    safe_output = _build_windowed_output_preview(full_dump)
                                    details_block = f"Output Logs:\n{safe_output}\n"
                                    ASCIIColors.info(
                                        f"[TOOL-RESULT-DBG] tool={tool_name} branch=str "
                                        f"raw_len={len(str(tool_res))} final_len={len(details_block)} "
                                        f"preview={details_block[:500]!r}"
                                    )
                        else:
                            result_str = str(tool_res) if tool_res is not None else "No output returned."
                            if "error" in result_str.lower() or "fail" in result_str.lower():
                                if failure_memory:
                                    _last_failure_epoch = environment_epoch
                                    if hasattr(failure_memory, "record_failure_by_signature"):
                                        failure_memory.record_failure_by_signature(context_aware_signature, result_str)
                                    else:
                                        if not hasattr(failure_memory, "_signatures"):
                                            object.__setattr__(failure_memory, "_signatures", set())
                                        failure_memory._signatures.add(context_aware_signature)
                                clean_result_str = result_str
                                status_done_line = f"* Completed execution with errors.\n"
                                details_block = f"Error Logs:\n{result_str}\n"
                            else:
                                status_done_line = f"* Completed execution of '{tool_name}' successfully.\n"
                                clean_result_str = _sanitize_tool_result(tool_res, client=self.lollmsClient)
                                safe_output = _build_windowed_output_preview(result_str)
                                details_block = f"Output Logs:\n{safe_output}\n"
                    except Exception as e:
                        trace_exception(e)
                        if debug_enabled:
                            self._dump_error(
                                error=e,
                                context_desc="Tool Execution Error",
                                round_count=round_count,
                                extra_data={"tool_name": tool_name, "parameters": tool_params}
                            )
                        if failure_memory:
                            _last_failure_epoch = environment_epoch
                            if hasattr(failure_memory, "record_failure_by_signature"):
                                failure_memory.record_failure_by_signature(context_aware_signature, str(e))
                            else:
                                if not hasattr(failure_memory, "_signatures"):
                                    object.__setattr__(failure_memory, "_signatures", set())
                                failure_memory._signatures.add(context_aware_signature)
                        result_str = _sanitize_host_paths(f"Error executing tool '{tool_name}': {e}")
                        clean_result_str = _sanitize_host_paths(f"Error executing tool '{tool_name}': {e}")
                        status_done_line = f"* Execution crashed.\n"
                        details_block = f"Crash Details:\n{_sanitize_host_paths(str(e))}\n"
                        tool_res = {"success": False, "error": _sanitize_host_paths(str(e))}
                    inner_res = tool_res.get("output", tool_res) if isinstance(tool_res, dict) else tool_res

                    is_failure = (
                        (isinstance(inner_res, dict) and inner_res.get("success") is False)
                        or (isinstance(tool_res, dict) and tool_res.get("status_code", 200) not in (200, 201))
                        or (isinstance(tool_res, dict) and bool(tool_res.get("error")))
                        or (isinstance(inner_res, dict) and bool(inner_res.get("error")) and not inner_res.get("success", True))
                        or (isinstance(tool_res, dict) and tool_res.get("return_code", 0) != 0)
                        or (isinstance(inner_res, dict) and inner_res.get("return_code", 0) != 0)
                    )
                    if tool_res is None:
                        is_failure = True
                    elif "crashed" in status_done_line.lower():
                        is_failure = True
                    if isinstance(tool_res, dict):
                        res_success_flag = tool_res.get("success")
                        if res_success_flag is True:
                            is_failure = bool(tool_res.get("error")) and not tool_res.get("success", True)
                    status_meta = "failure" if is_failure else "success"
                    if event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                        tool_close_tag = f"{status_done_line}{details_block}<!-- status:{status_meta} -->\n</processing>\n\n"
                        ai_msg.content += tool_close_tag
                        _cb(callback, tool_close_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                        # Flush artifact-card anchors OUTSIDE the (now closed)
                        # processing block so they render as cards, never as tools.
                        self._flush_pending_artifact_card_tags(ai_msg)

                    if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                        cb_error = (tool_res.get("error") if isinstance(tool_res, dict) else None) if is_failure else None
                        _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                            "tool_name": tool_name,
                            "parameters": tool_params,
                            "success": not is_failure,
                            "output": details_block,
                            "error": cb_error,
                        })

                    if not is_failure:
                        nonzero_rc = re.search(
                            r'(?im)^\s*(?:RC|return[_\s]?code)\s*[:=]\s*([1-9]\d*)\s*$',
                            clean_result_str,
                        )
                        if nonzero_rc:
                            ASCIIColors.warning(
                                f"[ChatMixin] Tool '{tool_name}' reported success but its output contains "
                                f"non-zero return code {nonzero_rc.group(1)}. Treating as failure."
                            )
                            is_failure = True
                    tool_success = not is_failure
                    if not tool_success:
                        clean_result_str = re.sub(
                            r'<processing[^>]*>.*?(?:</processing>|$)', '',
                            clean_result_str, flags=re.DOTALL | re.IGNORECASE
                        )
                        clean_result_str = re.sub(r'<!-- status:[^>]*-->', '', clean_result_str, flags=re.IGNORECASE)
                        clean_result_str = re.sub(r'</processing>', '', clean_result_str, flags=re.IGNORECASE)
                        clean_result_str = re.sub(r'<tool_result[^>]*>.*?(?:</tool_result>|$)', '', clean_result_str, flags=re.DOTALL | re.IGNORECASE)
                        clean_result_str = clean_result_str.strip()

                    # ── ⟳ FAILURE-SIGNATURE BREAKER ──
                    # The identical-call breaker earlier keys on the FULL params,
                    # so a model that "fixes" a loop by bumping a cosmetic param
                    # (tool_write_asc called with _v1, _v2, … _v19 output paths —
                    # same netlist, same "M1: expected nets …" error) slips past
                    # it. This breaker keys on the FAILURE TEXT instead: if the
                    # SAME normalized error recurs, the model is hitting the same
                    # wall regardless of param noise. A productive retry changes
                    # the error or succeeds, so legit retries are never blocked.
                    if not tool_success:
                        _fail_sig_src = (clean_result_str or "").strip()
                        # Normalize: keep only the first ~240 chars, collapse
                        # whitespace, drop volatile path/version fragments so
                        # "…/boost_5v_25v_v17.asc" and "…_v18.asc" collide.
                        _fail_sig = re.sub(r"\s+", " ", _fail_sig_src)[:240]
                        _fail_sig = re.sub(
                            r"[_\-\s]*v\d+\b", " v#", _fail_sig
                        )
                        _fail_sig = re.sub(r"[A-Za-z]:\\[^\s\"']+", "<path>", _fail_sig)
                        _fail_sig = re.sub(r"/[^\s\"']+/[^\s\"']+", "<path>", _fail_sig)
                        _fail_full = f"{tool_name}::{_fail_sig}"
                        _native_fail_sig_counts[_fail_full] = (
                            _native_fail_sig_counts.get(_fail_full, 0) + 1
                        )
                        _fail_attempt = _native_fail_sig_counts[_fail_full]
                        _native_fail_last_sig[0] = _fail_full
                        # SOFT by design: using different files (variants, backups,
                        # comparisons) that happen to converge on the SAME error can
                        # be legitimate. So we do NOT block or skip execution for the
                        # first several repeats. Instead we (a) request a shake so the
                        # round loop perturbs the model (temperature bump + a
                        # [SYSTEM PERTURBATION] nudge) and (b) attach an explicit
                        # warning to the tool result so the model reads it next round.
                        # Only an unmistakable runaway (>= _SOFT_FAIL_HARD_LIMIT) is
                        # hard-terminated.
                        _SOFT_FAIL_WARN_AT = 2
                        _SOFT_FAIL_HARD_LIMIT = 4
                        _soft_fail_warning = ""
                        _is_tag_mode = event_mode in (
                            EventMode.PROCESSING_TAG_MODE,
                            EventMode.MIXED_MODE,
                        )
                        if _fail_attempt >= _SOFT_FAIL_HARD_LIMIT:
                            # _SOFT_FAIL_HARD_LIMIT lowered to 4 (was 6): a persistent
                            # identical failure from the SAME tool is a true runaway —
                            # raising it wasted rounds (e.g. a broken screenshot tool
                            # retried 6× before the loop gave up).
                            ASCIIColors.error(
                                f"[ChatMixin][native] The SAME failure from '{tool_name}' "
                                f"recurred {_fail_attempt} times (params/files vary but the "
                                f"error is unchanged). Terminating the native tool loop."
                            )
                            if _is_tag_mode:
                                _fail_term = (
                                    f'\n<processing type="tool" title="Tool Execution: {tool_name}">\n'
                                    f"* ⛔ Same failure persisted {_fail_attempt} times across "
                                    f"differently-named files/parameters. The underlying error has "
                                    f"not changed, so the turn is ending to prevent an infinite "
                                    f"loop. Fix the ROOT cause (inspect the error, patch the "
                                    f"SOURCE) or report the blocker to the user.\n"
                                    f"<!-- status:failure -->\n</processing>\n\n"
                                )
                                ai_msg.content += _fail_term
                                _cb(callback, _fail_term, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                                _cb(callback, "", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                    "tool_name": tool_name,
                                    "success": False,
                                    "output": "",
                                    "error": "Repeated identical failure; loop terminated.",
                                })
                            return {"tool_results": []}
                        if _fail_attempt >= _SOFT_FAIL_WARN_AT:
                            ASCIIColors.warning(
                                f"[ChatMixin][native] Same failure from '{tool_name}' seen "
                                f"{_fail_attempt} times across different params/files. "
                                f"Soft-shake requested (no hard block)."
                            )
                            _native_shake_pending[0] = True
                            _soft_fail_warning = (
                                "\n\n[⚠️ REPEATED-FAILURE HEADS-UP: this is the "
                                f"{_fail_attempt}th time this SAME error has occurred even "
                                "though you changed the file/parameters. If reusing a new "
                                "file was intentional, keep going — but verify you are not "
                                "just reproducing the same defect under a new filename. The "
                                "actual fix is usually in the SOURCE content (the netlist / "
                                "code body), not in the output path. If you cannot fix it, "
                                "summarize the blocker and finish.]"
                            )
                            if _is_tag_mode:
                                _fail_nudge = (
                                    f'\n<processing type="tool" title="Tool Execution: {tool_name}">\n'
                                    f"* ⚠️ Same error repeated across differently-named files "
                                    f"({_fail_attempt}×). Nudging the model to change approach.\n"
                                    f"<!-- status:failure -->\n</processing>\n\n"
                                )
                                ai_msg.content += _fail_nudge
                                _cb(callback, _fail_nudge, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                            # Keep the tool executed normally; just annotate its
                            # result so the warning rides along into the next round.
                            clean_result_str = f"{clean_result_str}{_soft_fail_warning}"
                    elif tool_success:
                        # Any success breaks a failure run — reset the counters so
                        # a later unrelated failure is not mis-counted.
                        _native_fail_sig_counts.clear()
                        _native_fail_last_sig[0] = None

                    if tool_success and not _is_observation_tool:
                        # ── SUCCESS-REPEAT GUARD IS EPOCH-INDEPENDENT ──
                        # A tool that already SUCCEEDED with identical (canonicalised)
                        # parameters cannot produce a different result by being called
                        # again — the workspace has not lost that result. Keying this
                        # set on the raw `context_aware_signature` (which embeds the
                        # environment epoch) made the guard unreachable: every artifact
                        # write / file-producing tool bumps the epoch, so a byte-identical
                        # successful retry never matched and small models happily repeated
                        # it forever. We key on `canonical_call_key` (epoch-free, whitespace-
                        # normalised) so the guard actually fires. The FAILURE guard above
                        # remains epoch-gated on purpose: a failure CAN be legitimately
                        # retried once the environment genuinely changes.
                        successful_tool_signatures.add(canonical_call_key)
                        _dbg(f"[ChatMixin] Recorded successful call key for '{tool_name}'. Total successful: {len(successful_tool_signatures)}")
                        
                        # Ingest any artifacts produced by tools (e.g. spinoff sub-agents)
                        if isinstance(tool_res, dict) and (tool_res.get("artefacts") or tool_res.get("artifacts_created")):
                            arts_to_ingest = tool_res.get("artefacts") or []
                            for a in arts_to_ingest:
                                if isinstance(a, dict):
                                    if a not in ss.affected_artefacts:
                                        ss.affected_artefacts.append(a)
                                    if a not in getattr(self, "_affected_artefacts_this_turn", []):
                                        self._affected_artefacts_this_turn.append(a)
                                    art_title = a.get("title", "")
                                    art_type = a.get("type", "code")
                                    art_ver = a.get("version", 1)
                                    card_tag = f'<lollms_artifact id="{art_title}" type="{art_type}" version="{art_ver}" />'
                                    if card_tag not in ai_msg.content:
                                        ai_msg.content += f"\n\n{card_tag}\n"

                            self.touch()
                            self.commit()
                    # ── 🛑 CRITICAL FIX: DO NOT BUMP THE EPOCH ON TOOL FAILURE ──
                    # A tool failure does NOT mutate the workspace: no file was
                    # created, modified, or deleted. Bumping `environment_epoch`
                    # on failure falsely signals "the environment changed since
                    # the last failure" and DEFEATS the epoch-gated failure-loop
                    # guard below — an identical failing retry then sees a
                    # different epoch and is allowed to re-execute forever. The
                    # epoch advances ONLY on genuine, observable state changes:
                    # successful tool side effects (file writes), artifact
                    # dispatches, and context-visibility updates. Failure is NOT
                    # such a change.
                    #
                    # EXCEPTION — observation tools: a SUCCESSFUL observation
                    # (e.g. a fresh screenshot) IS an observable state change
                    # and MUST advance the epoch so the OBSERVE→ACT→VERIFY loop
                    # correctly re-enables the next action. A FAILED observation
                    # (no screen captured) is still a failure and does NOT bump.
                    if _is_observation_tool and tool_success:
                        _bump_environment_epoch()

                    tool_calls_this_turn.append({
                        "name": tool_name,
                        "params": tool_params,
                        "result": {"output": _sanitize_host_paths(clean_result_str), "success": tool_success}
                    })

                    # ── 📊 LOG TOOL CALL ACTION ──
                    turn_actions_log.append({
                        "action": "tool_call",
                        "tool_name": tool_name,
                        "success": tool_success,
                        "round": round_count
                    })

                    _register_completed_action({
                        "kind": "tool",
                        "name": tool_name,
                        "params": tool_params,
                        "success": tool_success,
                        "round": round_count,
                    })
                    noncompliance_streak = 0

                    # ── 🔄 ACTION-WINDOW RECOLLECTION COMPRESSION ──
                    # Expired action rounds are digested into the system-zone
                    # narrative; in-window rounds stay verbatim.
                    _compress_virtual_history_if_needed()

                    # ── 🛑 SUCCESS LOOP DETECTION & PREVENTION ─────────────────────
                    # Check if the LAST assistant message in history was a tool call to the SAME tool
                    # This prevents the LLM from getting stuck in a "success loop"
                    last_assistant_msg = virtual_history[-3] if len(virtual_history) >= 3 else None

                    # Always append the tool result to the conversational history so the LLM can see the output
                    if tool_success:
                        vlm_blocks_this_run: List[Dict[str, str]] = []
                        if isinstance(tool_res, dict):
                            try:
                                vlm_blocks_this_run = _inject_tool_images_for_vlm(tool_res, self.lollmsClient)
                            except Exception as vlm_ex:
                                trace_exception(vlm_ex)
                                vlm_blocks_this_run = []
                        if vlm_blocks_this_run:
                            _existing_round_images = round_images if round_images is not None else []
                            _seen_b64 = {blk.get("image_url", {}).get("url", "") for blk in _existing_round_images if isinstance(blk, dict)}
                            for _blk in vlm_blocks_this_run:
                                _b64_url = _blk.get("image_url", {}).get("url", "")
                                if _b64_url and _b64_url not in _seen_b64:
                                    _existing_round_images.append(_blk)
                                    _seen_b64.add(_b64_url)
                            if round_images is None:
                                round_images = _existing_round_images
                            ASCIIColors.success(
                                f"[ChatMixin] Injected {len(vlm_blocks_this_run)} tool-generated image(s) "
                                f"into the vision context for round {round_count + 1}."
                            )

                        # Extract explicit filename if returned in the result dictionary
                        real_filename_instr = ""
                        if isinstance(tool_res, dict) and tool_res.get("plot_filename"):
                            p_fn = tool_res["plot_filename"]
                            real_filename_instr = (
                                f"🚨 **ACTUAL GENERATED FILE NAME**: `{p_fn}`\n"
                                f"   You must reference this exact file in your final answer using:\n"
                                f"   `<artefact_image id=\"{p_fn}::0\" />` or `<img src=\"/api/workspace_files/{p_fn}\" />`\n"
                                f"   Do NOT hallucinate or guess any other file name (such as 'sales_over_time.png'). Only use `{p_fn}`.\n\n"
                            )

                        # Check if this is a data query tool and guide the LLM to the next phase
                        next_step_guidance = ""
                        if tool_name in ("tool_query_database_sql", "tool_execute_sql_query", "tool_execute_python_data_query"):
                            next_step_guidance = (
                                f"6. 📊 **DATA GATHERED → BUILD PHASE**: You now have enough data to proceed. "
                                f"If you have gathered sufficient data for the user's request, your NEXT action should be to "
                                f"either:\n"
                                f"   a) Run follow-up Python immediately with 'tool_execute_python_code', passing the "
                                f"script inline through the 'code' parameter, OR\n"
                                f"   b) Build the HTML animation artifact the user requested, OR\n"
                                f"   c) Provide your final analysis answer.\n"
                                f"   Do NOT run another SQL query unless you need genuinely different data.\n"
                            )
                        elif tool_name in ("tool_execute_python_code", "tool_execute_python_file", "tool_create_and_execute_python_file"):
                            next_step_guidance = (
                                f"6. 🐍 **CODE EXECUTION & FILE ORIENTATION**: Three complementary tools exist:\n"
                                f"   • 'tool_execute_python_code' — runs INLINE Python (the 'code' parameter) and "
                                f"NEVER saves files. Best for tiny throwaway snippets.\n"
                                f"   • 'tool_execute_python_file' — runs an EXISTING workspace .py file "
                                f"('file_name' parameter). Read-only: it does NOT create or modify files.\n"
                                f"   • 'tool_create_and_execute_python_file' — **THE CREATE-THEN-EXECUTE PRIMITIVE**: "
                                f"writes a new .py file into the workspace AND immediately runs it in one atomic "
                                f"call. Use this whenever you need to CREATE a script and then EXECUTE it — it is "
                                f"the canonical path for any non-trivial program (optimization loops, simulations, "
                                f"multi-function scripts, plotting pipelines, data processing). It saves the file "
                                f"for later reuse AND runs it in the same step, eliminating the two-step "
                                f"'emit artifact → tool_execute_python_file' dance.\n"
                                f"   The sandbox CWD IS the workspace root: files created via <artifact> tags or "
                                f"'tool_create_and_execute_python_file' sit as siblings of your code, so import "
                                f"them directly ('from rlc_filter import RLCFilter') with NO 'workspace/' prefix "
                                f"and NO sys.path manipulation.\n"
                                f"   🚨 **SIZE DOCTRINE**: 'tool_execute_python_code' accepts a MAXIMUM of 2000 "
                                f"characters. Larger programs are hard-rejected at the gate. For ANY substantial "
                                f"program, ALWAYS use 'tool_create_and_execute_python_file' (create + run in one "
                                f"shot) or, if the file already exists, 'tool_execute_python_file'. Never attempt "
                                f"to squeeze a large program inline.\n"
                            )

                        screenshot_instr = ""
                        if vlm_blocks_this_run:
                            screenshot_instr = (
                                "🖼️ **SCREENSHOT ATTACHED**: the captured screenshot is attached to this "
                                "message as a real image — examine it directly, describe what you observe, "
                                "and decide your next action.\n\n"
                            )
                        elif _is_observation_tool and not _turn_has_vision:
                            screenshot_instr = (
                                "⚠️ **NO VISION AVAILABLE**: the tool captured a screenshot "
                                "(computer_use_screenshot.png) but your active model cannot see images. "
                                "Do not claim you can see the screen. Tell the user that computer use "
                                "requires a vision-capable model in this session.\n\n"
                            )
                        repeat_rule = (
                            "   EXCEPTION — OBSERVATION TOOLS: re-calling `tool_computer_screenshot` after "
                            "every action is REQUIRED, not a loop error. Each capture reflects the CURRENT "
                            "screen state.\n"
                            if _is_observation_tool else ""
                        )
                        # ── 📚 RAG-SOURCE ANCHOR (ANTI-HALLUCINATION) ──
                        # When a tool returns RAG hits (a `sources` list with `content`
                        # excerpts), the LLM must treat those excerpts as the retrieved
                        # data itself — NOT as a summary that was "processed into the
                        # workspace". Without this anchor, models invent a coherence
                        # narrative ("data was processed and stored in the workspace")
                        # and then call execute_python_code to look for files that
                        # never existed, producing a false "0 chunks" report.
                        _rag_source_anchor = ""
                        if isinstance(tool_res, dict) and isinstance(tool_res.get("sources"), list) and tool_res["sources"]:
                            _src_count = len(tool_res["sources"])
                            _rag_source_anchor = (
                                f"\n📚 **RAG RETRIEVAL ANCHOR (CRITICAL)**: The `Output Logs:` block above "
                                f"contains {_src_count} retrieved source excerpt(s) — that text IS the "
                                f"retrieved data. It is NOT a summary, NOT a placeholder, and it was NOT "
                                f"'processed into the workspace'. RAG hits are NEVER materialized as files: "
                                f"do NOT call `tool_execute_python_code` or `os.listdir` to look for them. "
                                f"Quote the excerpts directly in your answer, cite them as [1], [2], etc., "
                                f"and finish with `<done/>`.\n"
                            )
                        correct_behavior = (
                            "✅ RIGHT: take a fresh `tool_computer_screenshot` to VERIFY the result, then answer.\n"
                            if _is_observation_tool else
                            "✅ RIGHT:  \"Based on the results, I can see that...\"  (ANSWER!)\n"
                        )
                        user_part = (
                            f"=== ✅ TOOL RESULT (NOT A TOOL CALL): {tool_name} ===\n"
                            f"⚠️ **WARNING**: The JSON below is the **RESULT** of your previous tool call. "
                            f"It is **NOT** a new tool call request. Do **NOT** re-execute it.\n\n"
                            f"{real_filename_instr}"
                            f"{screenshot_instr}"
                            f"<tool_result name=\"{tool_name}\" status=\"SUCCESS\">\n"
                            f"{clean_result_str}\n"
                            f"</tool_result>\n\n"
                            f"🚨 **MANDATORY NEXT STEPS**:\n"
                            f"1. ✅ **ACKNOWLEDGE** the data above is already retrieved.\n"
                            f"2. 🧠 **ANALYZE** the result: What does it tell you?\n"
                            f"3. 💬 **RESPOND** to the user's original question using this data.\n"
                            f"4. 🚫 **FORBIDDEN**: Do **NOT** call '{tool_name}' again with these parameters.\n"
                            f"   The tool already ran successfully. Calling it again is a **LOOP ERROR**.\n"
                            f"5. 🔀 If you need MORE data, call a **DIFFERENT** tool or ask a **DIFFERENT** question.\n"
                            f"{repeat_rule}"
                            f"{_rag_source_anchor}"
                            f"6. 🏁 **TERMINATION**: When you have finished your task and written your final answer, you MUST end your generation with a `<done/>` tag on a new line.\n"
                            f"{next_step_guidance}\n"
                            f"### Example of CORRECT behavior:\n"
                            f"❌ WRONG: <tool>{{\"name\": \"{tool_name}\", ...}}</tool>  (LOOP!)\n"
                            f"{correct_behavior}"
                        )

                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=user_part
                        ))

                        # If the tool created new files, we must update the virtual_history
                        # so the LLM knows they exist. To preserve the KV-cache, we append
                        # a system marker to the LAST user message we just added.
                        new_files_this_run = [a.get("title") for a in self._affected_artefacts_this_turn if a.get("title")]
                        if new_files_this_run:
                            new_files_str = ", ".join(f"`{f}`" for f in new_files_this_run)
                            # Mutate the last user message in-place to inject the artifact update
                            virtual_history[-1].content += (
                                f"\n\n[SYSTEM: New artifacts available in workspace: {new_files_str}. "
                                f"You can read or reference these files in your next steps.]"
                            )
                            ASCIIColors.info(f"[ChatMixin] Injected {len(new_files_this_run)} new artifacts into virtual_history context.")

                        image_files_this_run = [
                            a.get("title") for a in self._affected_artefacts_this_turn
                            if a.get("type") == "image" and a.get("title")
                        ]
                        if image_files_this_run:
                            image_files_str = ", ".join(f"`{f}`" for f in image_files_this_run)
                            if _turn_has_vision:
                                virtual_history[-1].content += (
                                    f"\n\n[IMAGE VERIFICATION MANDATE]\n"
                                    f"The tool generated the following image artifact(s): {image_files_str}.\n"
                                    f"Their actual pixels are attached to your context as real images — you can SEE them.\n"
                                    f"Before finishing, visually inspect each image and verify:\n"
                                    f"- For plots/charts: the title is present and NOT cropped, axis labels are "
                                    f"readable, a legend is present when multiple series exist, no text overlaps, "
                                    f"and the rendered data matches what you intended to plot.\n"
                                    f"- For generated/edited images: the content matches the prompt, with no "
                                    f"truncation, distortion, or garbled regions.\n"
                                    f"If any problem is found, fix the generating script or parameters and "
                                    f"regenerate the image. Do NOT claim the image is correct without looking at it.\n"
                                    f"[END IMAGE VERIFICATION MANDATE]"
                                )
                            else:
                                virtual_history[-1].content += (
                                    f"\n\n[IMAGE ARTIFACT NOTICE]\n"
                                    f"The tool generated the following image artifact(s): {image_files_str}.\n"
                                    f"Your active model has NO vision capability: you cannot see these images, and "
                                    f"you must NOT claim to have verified their visual content. If the "
                                    f"tool_vlm_query tool is available, use it to inspect them; otherwise tell the "
                                    f"user you cannot visually verify the image in this session.\n"
                                    f"[END IMAGE ARTIFACT NOTICE]"
                                )
                            ASCIIColors.info(
                                f"[ChatMixin] Injected image verification guidance for "
                                f"{len(image_files_this_run)} image artifact(s) (has_vision={_turn_has_vision})."
                            )

                        # Inject a summary of what has been accomplished so far to prevent
                        # the LLM from re-starting its analysis from scratch each round.
                        tools_so_far = [tc["name"] for tc in tool_calls_this_turn]
                        unique_tools = list(dict.fromkeys(tools_so_far))
                        progress_summary = (
                            f"\n\n[SYSTEM: PROGRESS TRACKER — You have completed {len(tool_calls_this_turn)} tool call(s) so far: "
                            f"{', '.join(unique_tools)}. "
                            f"You DO NOT need to re-explore the data. Use the results already in your context to proceed. "
                            f"If the user asked you to build something (e.g., an animation, chart, or report), your NEXT step "
                            f"should be to CREATE that artifact using the data you have already gathered. "
                            f"Do NOT re-run the same exploratory queries.]"
                        )
                        virtual_history[-1].content += progress_summary
                    else:
                        # ── 🛠️ TOOL-INITIALIZATION FAILURE DETECTION ──
                        # A "Tool initialization failed" error means the toolset
                        # itself could not be built (missing dependency, sandbox
                        # backend down, LCP library refused to load). This is an
                        # INFRASTRUCTURE failure, not a parameter error — retrying
                        # the SAME tool is futile. The model must either switch to
                        # an ALTERNATE tool that can perform the same task, or
                        # report the infrastructure failure to the user with the
                        # exact error. Without this branch, small models see the
                        # generic self-correction mandate, retry the same broken
                        # tool, and then "give up" in prose — the exact failure
                        # pattern observed in the transcript.
                        _init_failure_markers = (
                            "tool initialization failed",
                            "initialization failed",
                            "not initialized",
                            "failed to initialize",
                            "toolset could not be loaded",
                        )
                        _result_lower = (clean_result_str or "").lower()
                        _is_init_failure = any(
                            marker in _result_lower for marker in _init_failure_markers
                        )

                        if _is_init_failure:
                            _alternates = ", ".join(
                                f"`{t}`" for t in (
                                    "tool_execute_python_code",
                                    "tool_execute_python_file",
                                    "tool_create_and_execute_python_file",
                                ) if active_tools and t in active_tools
                            ) or "none of the Python execution tools are mounted"
                            user_part = (
                                f'<tool_result name="{tool_name}" status="FAILED" '
                                f'failure_kind="initialization">\n'
                                f"{clean_result_str}\n"
                                f"</tool_result>\n\n"
                                f"⚠️ **TOOL INITIALIZATION FAILURE — NOT A PARAMETER ERROR.**\n"
                                f"The tool '{tool_name}' could not be INITIALIZED. This is an "
                                f"INFRASTRUCTURE failure (the toolset backend is unavailable), "
                                f"NOT a problem with your parameters or your code. Retrying the "
                                f"SAME tool with different parameters WILL fail identically.\n\n"
                                f"**MANDATORY NEXT STEP — choose exactly ONE:**\n"
                                f"1. **SWITCH TOOLS**: If another tool can perform the same task, "
                                f"emit a `<tool>` call for it now. Alternate execution tools "
                                f"available in this session: {_alternates}.\n"
                                f"2. **REPORT THE INFRASTRUCTURE FAILURE**: If no alternate tool "
                                f"can perform the task, write your final answer to the user "
                                f"stating clearly that the '{tool_name}' backend failed to "
                                f"initialize (quote the exact error above) and that the task "
                                f"cannot proceed until the environment is fixed. Then emit "
                                f"`<done/>` on a new line.\n\n"
                                f"🚫 **FORBIDDEN**: Do NOT re-call '{tool_name}' with the same "
                                f"or different parameters — it will fail identically. Do NOT "
                                f"claim the task succeeded."
                            )
                        else:
                            user_part = (
                                f'<tool_result name="{tool_name}" status="FAILED">\n'
                                f"{clean_result_str}\n"
                                f"</tool_result>\n\n"
                                f"⚠️ **Tool Execution Failed — SELF-CORRECTION MANDATE (LONG-HORIZON MODE).**\n"
                                f"The tool '{tool_name}' failed. The turn is NOT over. You MUST fix the problem yourself:\n"
                                f"1. **DIAGNOSE**: Read the error/traceback above and identify the EXACT offending line or parameter.\n"
                                f"2. **FIX**: If the error is in a workspace file you previously created, emit a corrected `<artifact>` tag (full rewrite or SEARCH/REPLACE patch) with the fix applied. If the parameters were wrong, re-emit a corrected `<tool>` call.\n"
                                f"3. **RETRY**: Re-run the tool to verify the fix.\n"
                                f"4. **ITERATE**: Repeat diagnose→fix→retry until success or until you determine the approach is truly impossible.\n"
                                f"5. Only after the task genuinely succeeds, or you have exhausted reasonable fixes, write your final analysis to the user and emit `<done/>` on a new line.\n"
                                f"Do NOT end your response with prose only. Do NOT claim the task is complete while errors remain unverified."
                            )
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=user_part
                        ))
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                    _persist_round_state()
                    continue
                else:
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                    _persist_round_state()
                    break
            else:
                full_round_text = ss.get_clean_text_so_far()
                raw_round_text = full_round_text[current_content_length:] if current_content_length < len(full_round_text) else full_round_text

                # ── CONTEXT UNLOCK CONTINUATION ──
                # Unlocking a file is a state change, not an answer: the model
                # must get a continuation round to actually use the content.
                if ss.context_unlock_requested and not was_cancelled:
                    unlock_files_str = ', '.join(ss.context_unlocked_files)
                    envelope_lines = []
                    if unlock_files_str:
                        envelope_lines.append(
                            f"The following files are now fully loaded in your context: {unlock_files_str}."
                        )
                    for image_guidance in getattr(ss, "image_unlock_guidance", None) or []:
                        envelope_lines.append(f"[IMAGE CONTEXT]\n{image_guidance}")
                    for already_guidance in getattr(ss, "_already_in_state_guidance", None) or []:
                        envelope_lines.append(f"[ALREADY IN CONTEXT]\n{already_guidance}")
                    for blocked_guidance in getattr(ss, "_blocked_files_guidance", None) or []:
                        envelope_lines.append(f"[CONTEXT BUDGET]\n{blocked_guidance}")
                    for empty_guidance in getattr(ss, "_empty_files_guidance", None) or []:
                        envelope_lines.append(f"[EMPTY FILES]\n{empty_guidance}")
                    if not envelope_lines:
                        envelope_lines.append(
                            "The requested context update completed without any visible content change."
                        )
                    envelope_lines.append(
                        "Proceed with your task using the loaded content. Do NOT emit the same context tag again."
                    )
                    if getattr(ss, "noop_context_unlock", False):
                        noncompliance_streak += 1
                    else:
                        noncompliance_streak = 0
                        # A real unlock IS forward progress (the agent changed
                        # the context state on purpose). Without bumping the
                        # epoch the periodic-cycle guard saw "unlock -> tool ->
                        # unlock" as an unproductive loop and terminated the turn
                        # right after a successful context update.
                        _bump_environment_epoch()
                        nonlocal_cycle_strikes[0] = 0
                    clean_unlock_text = scrub_processing_and_status_blocks(raw_round_text)
                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content=clean_unlock_text
                    ))
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content=(
                            '<action_result type="context_unlock" status="SUCCESS">\n'
                            + "\n".join(envelope_lines)
                            + "\n</action_result>"
                        )
                    ))

                    # ── 🖼️ USER-ROLE IMAGE ATTACHMENT (INVARIANT-COMPLIANT) ──
                    # Unlocked image pixels attach to the LAST USER MESSAGE in
                    # virtual history — never to the system prompt. The system
                    # prompt receives only a textual index→filename annotation
                    # (appended to current_system_prompt below), so the LLM can
                    # map each attached image to its workspace file.
                    unlocked_pixels = list(getattr(ss, "unlocked_image_pixels", None) or [])
                    if unlocked_pixels:
                        _existing_round_images = round_images if round_images is not None else []
                        _seen_b64 = {
                            img if isinstance(img, str) else img.get("image_url", {}).get("url", "")
                            for img in _existing_round_images
                        }
                        for _img_name, _img_b64 in unlocked_pixels:
                            if _img_b64 and _img_b64 not in _seen_b64:
                                _existing_round_images.append(_img_b64)
                                _seen_b64.add(_img_b64)
                        if round_images is None:
                            round_images = _existing_round_images

                        annotation_lines = [
                            f"Image {i} is {name}" for i, (name, _b64) in enumerate(unlocked_pixels, start=1)
                        ]
                        current_system_prompt += (
                            "\n=== UNLOCKED IMAGE ANNOTATION ===\n"
                            "The following images are attached to the LAST USER MESSAGE of this "
                            "conversation as real image payloads (in order):\n"
                            + "\n".join(annotation_lines)
                            + "\n=== END UNLOCKED IMAGE ANNOTATION ===\n"
                        )
                        _dbg(
                            f"[ChatMixin] Attached {len(unlocked_pixels)} unlocked image(s) to the "
                            f"last user message; system prompt carries the index→filename annotation only."
                        )
                        ss.unlocked_image_pixels = []

                    ss.context_unlock_requested = False
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                    _persist_round_state()
                    continue

                # ── 🛑 SOVEREIGN <done/> TERMINATION CONTRACT ──
                had_prior_actions = bool(tool_calls_this_turn or (ss and ss.affected_artefacts) or len(virtual_history) > 0)
                if not enforce_end_tag and round_count == 1 and not had_prior_actions and not getattr(ss, "completed_actions", []) and not ss.was_action_dispatched() and not ss.tool_trigger:
                    _dbg("[ChatMixin] Pure conversational round 1 without enforce_end_tag. Finishing turn.")
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="conversational")
                    break

                _dbg("[ChatMixin] Text-only round without <done/>. Continuing loop until explicit termination.")
                _dbg(f"[LOLLMS_DEBUG] prose-only-no-done path: native_tools_enabled={native_tools_enabled} round_count={round_count} tool_calls_this_turn={bool(tool_calls_this_turn)} completed_actions={bool(getattr(ss,'completed_actions',[]))} action_dispatched={ss.was_action_dispatched()}")
                noncompliance_streak += 1

                # ── 🔁 FIRST-REPETITION REWIND MARKER ──
                # On the FIRST non-compliant round, snapshot the current
                # virtual_history length. The current round's assistant text
                # has ALREADY been appended, and the correction user message
                # is appended immediately below — so this snapshot marks the
                # position AFTER the repeated assistant text. If the streak
                # escalates to shake_active (>= 2), the round-loop head rewinds
                # virtual_history to a marker taken one round EARLIER (see the
                # shake_active prune block), removing the imitation anchor.
                if noncompliance_streak == 1:
                    repetition_rewind_marker = len(virtual_history)

                # ── 🛠️ NATIVE-TOOL BINDINGS ARE EXEMPT FROM INTENT-ONLY FORCING ──
                # When the active binding drives native tool calls (either by
                # overriding generate_from_messages or by advertising a
                # capability/parser attribute), the model executes its tools
                # INSIDE its own loop and returns a final answer as plain prose.
                # That prose is a LEGITIMATE final answer, not an announced-but-
                # unexecuted action. Forcing an XML <tool> emission here would
                # demand a syntax the model cannot produce, wedging the turn.
                # Treat the round as a clean conversational finish instead.
                if native_tools_enabled:
                    clean_history_text = scrub_processing_and_status_blocks(raw_round_text)
                    if not enforce_end_tag:
                        _dbg(
                            "[ChatMixin] Native tool-calling binding active — treating "
                            "text-only round as a legitimate final answer (no intent-only forcing)."
                        )
                        if clean_history_text.strip():
                            virtual_history.append(SimpleNamespace(
                                sender_type="assistant",
                                content=clean_history_text.strip()
                            ))
                        _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="conversational")
                        _persist_round_state()
                        break

                    # `enforce_end_tag=True`: the termination contract is binding for
                    # native-tool bindings too. This fast path used to break here with
                    # NO `<done/>`/`</end>` ever emitted, silently violating the
                    # contract (the reported "turn stops without an end tag").
                    # Native bindings cannot produce `<tool>` XML, so the corrective
                    # envelope asks ONLY for the termination tag (never for XML tools).
                    if clean_history_text.strip():
                        virtual_history.append(SimpleNamespace(
                            sender_type="assistant",
                            content=clean_history_text.strip()
                        ))
                    noncompliance_streak += 1
                    if noncompliance_streak >= 3:
                        _dbg(
                            "[ChatMixin] Native binding: no <done/> after corrective "
                            "rounds — closing the turn with a synthesized termination."
                        )
                        _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="done")
                        _persist_round_state()
                        break
                    _dbg(
                        "[ChatMixin] Native binding: text-only round without <done/>. "
                        "Enforcing the termination contract (tag-only correction)."
                    )
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content=(
                            "[SYSTEM: TERMINATION PROTOCOL]\n"
                            "Your last message contained no `<done/>` tag.\n"
                            "You have exactly two valid moves:\n"
                            "1. CALL a tool through your native tool-calling interface "
                            "if you still need to perform work.\n"
                            "2. FINISH: if your previous message ALREADY contains your "
                            "complete final answer, emit ONLY `<done/>` on a new line — "
                            "do not repeat or rephrase your answer.\n"
                            "Do not end the turn without `<done/>`."
                        )
                    ))
                    _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                    _persist_round_state()
                    continue

                _intent_only = _detect_intent_only_round(raw_round_text)
                if _intent_only:
                    ASCIIColors.warning(
                        "[ChatLoop] Intent-only round detected: action announced without any functional tag. "
                        "Injecting hard corrective envelope (tool emission REQUIRED, <done/> forbidden this round)."
                    )
                clean_history_text = scrub_processing_and_status_blocks(raw_round_text)
                if clean_history_text.strip():
                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content=clean_history_text.strip()
                    ))

                if _intent_only:
                    # ── 🛑 FORCED-ACTION CORRECTION (INTENT-ONLY ROUND) ──
                    # A round that ANNOUNCES an action but emits no functional tag
                    # must be corrected with a HARD forcing function, not the
                    # generic termination nudge. The generic nudge offers
                    # "<done/>" as an escape hatch, which a small model will take
                    # by simply re-emitting prose — that is exactly how the
                    # announced action is silently dropped. Here we:
                    #   • FORBID <done/> for this round (the announced action is
                    #     not yet performed, so the turn cannot legitimately end);
                    #   • Name the concrete tool families that can execute the
                    #     announced verb, so the model has a target to emit;
                    #   • Require a `<tool>` block as the ONLY acceptable output.
                    _available_tool_names = ", ".join(
                        f"`{t}`" for t in list(active_tools.keys())[:12]
                    ) if active_tools else "none mounted"
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content=(
                            "[SYSTEM: ACTION ANNOUNCED BUT NOT EXECUTED — CORRECTION REQUIRED]\n"
                            "Your last message announced an action ('I will…', 'Let me…', "
                            "'I'll…') but contained NO functional tag. Announcing an action "
                            "in prose performs NOTHING. The announced action has NOT happened.\n\n"
                            "MANDATORY FOR THIS ROUND:\n"
                            "1. `<done/>` is FORBIDDEN this round — you have not yet executed "
                            "the announced action, so the turn cannot end.\n"
                            "2. You MUST emit a `<tool name=\"tool_name\">...</tool>` block that performs the "
                            "action you just described, OR a `<artifact name=\"...\">...</artifact>` "
                            "if the action is a file write.\n"
                            "3. If you do not know the exact tool name, choose the closest one "
                            f"from the mounted tools: {_available_tool_names}.\n"
                            "4. Do NOT re-announce the action in prose. Emit the tag directly.\n\n"
                            "Example: announced 'I will run a Python script':\n"
                            "<tool name=\"tool_execute_python_code\">\n<code>print('Hello, World!')</code>\n</tool>\n"
                            "Example: announced 'I will write hello.py':\n"
                            "<tool name=\"tool_create_and_execute_python_file\">\n<file_name>hello.py</file_name>\n<code>print('Hello, World!')</code>\n</tool>\n"
                            "Emit the tag NOW."
                        )
                    ))
                else:
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content=(
                            "[SYSTEM: TERMINATION PROTOCOL]\n"
                            "Your last message contained no action and no `<done/>` tag.\n"
                            "You have exactly two valid moves:\n"
                            "1. EMIT a functional tag now (`<tool name=\"tool_name\"><param>value</param></tool>`, "
                            "`<artifact name=\"...\">...</artifact>`, `<agent>...</agent>`, "
                            "`<unlock_file>...</unlock_file>`, etc.) to perform the work.\n"
                            "2. FINISH: if your previous message ALREADY contains your complete "
                            "final answer to the user, emit ONLY the `<done/>` tag — do not repeat "
                            "or rephrase your answer. If you have NOT yet answered, write your "
                            "final answer and then emit `<done/>` on a new line.\n"
                            "Announcing an action in prose performs nothing. Choose now."
                        )
                    ))
                _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="action")
                _persist_round_state()
                continue

        # ── 11. Final Post-Processing & Database Commit ──

        if ss is not None and round_event_state["last_status"] is None:
            _emit_round_event(MSG_TYPE.MSG_TYPE_ROUND_END, status="done" if is_infinite_rounds else "max_rounds")

        # Handle cancellation cleanup
        if was_cancelled:
            if ai_msg.content.strip():
                ai_msg.content += "\n\n[Generation cancelled by user]"
            else:
                ai_msg.content = "[Generation cancelled by user]"
            ai_msg.metadata = {
                **(ai_msg.metadata or {}),
                "mode": "cancelled",
                "tool_calls": tool_calls_this_turn,
                "artefacts_modified": [a.get("title") for a in (ss.affected_artefacts if ss else [])],
                "cancelled": True,
                "turn_status": "cancelled",
                "sources": list(collected_sources),
                "virtual_history": [
                    {"sender_type": getattr(vh, "sender_type", "user"), "content": getattr(vh, "content", "")}
                    for vh in virtual_history
                ]
            }
            _persist_round_state(status_override="cancelled")
        else:
            # ── 🧠 DUAL-COPY PERSISTENCE PROTOCOL ──
            has_virtual_history = len(virtual_history) > 0 and (
                any(_vh_sender_type(vh) == "user" and "<tool_result" in _vh_content(vh) for vh in virtual_history)
                or any(_vh_sender_type(vh) == "assistant" and "<tool" in _vh_content(vh) for vh in virtual_history)
                or any("SYSTEM MARKER MIMICRY DETECTED" in _vh_content(vh) for vh in virtual_history)
            )
            failed_tools_pending_fix = any(
                _vh_sender_type(vh) == "user"
                and "SELF-CORRECTION MANDATE" in _vh_content(vh)
                for vh in virtual_history
            )

            ai_msg.metadata = {
                **(ai_msg.metadata or {}),
                "mode": "agentic" if tool_calls_this_turn else "direct",
                "tool_calls": tool_calls_this_turn,
                "artefacts_modified": [a.get("title") for a in (ss.affected_artefacts if ss else [])],
                "turn_status": "completed",
                "sources": list(collected_sources),
            }

            if has_virtual_history:
                ai_msg.metadata["virtual_history"] = [
                    {"sender_type": _vh_sender_type(vh), "content": _vh_content(vh)}
                    for vh in virtual_history
                ]

        # ── 🔒 GUARANTEE PROCESSING BLOCKS ARE CLOSED ──
        # A model may open a <processing> tool/artifact block and never emit
        # </processing>, leaving clients rendering a perpetual RUNNING spinner.
        # Balance the tags before the final content is cleaned/persisted.
        if hasattr(ai_msg, "content"):
            ai_msg.content = _balance_processing_blocks(ai_msg.content)

        if remove_thinking_blocks:
            ai_msg.content = self.lollmsClient.remove_thinking_blocks(ai_msg.content)

        # Strip round tags and mimicked markers from final saved message content
        ai_msg.content = re.sub(r'<round\s+id=["\'][^"\']*["\']\s*/?>\n?', '', ai_msg.content, flags=re.IGNORECASE)
        ai_msg.content = re.sub(r'\[🔒[^\]]*\]', '', ai_msg.content).strip()

        # Strip pre-first-token WARM-UP narration tags from the persisted
        # message. They are telemetry (streamed as processed chunk mirrors for
        # tag-mode renderers, never answer prose) — a persisted copy would
        # surface raw XML in bubbles and in the "Edit Message" dialog.
        ai_msg.content = re.sub(r'<warmup\b[^>]*>.*?(?:</warmup>|$)', '', ai_msg.content, flags=re.DOTALL | re.IGNORECASE)
        ai_msg.content = re.sub(r'</?warmup\b[^>]*>', '', ai_msg.content, flags=re.IGNORECASE)

        # ── 🛡️ DOCTRINE: NO POST-GENERATION ARTIFACT TAG SWEEP ──
        # The Dual-Stream Buffer is the SOLE owner of artifact tag lifecycle:
        #   • A live dispatch is intercepted in the stream parser and rewritten
        #     into a <processing type="artefact" …> block — the raw tag NEVER
        #     reaches ai_msg.content.
        #   • An inline occurrence (surrounded by prose, not at line-start)
        #     and any occurrence inside a ```…``` fence are EXPLICITLY
        #     preserved verbatim as user-visible transcript text.
        # Any raw <artifact>/<artefact> tag that reaches this point therefore
        # belongs to one of those legitimate-preservation paths, and MUST be
        # kept byte-for-byte. A blunt regex sweep here would silently rewrite
        # the user-visible message (fenced demos, inline documentation), which
        # is exactly the corruption this contract forbids.
        #
        # Defense-in-depth for stray live-dispatch leaks remains inside the
        # stream parser itself (_FINAL ARTEFACT-FAMILY TAG SUPPRESSION on the
        # pending buffer before default forwarding), where fence/prose context
        # is still available to decide correctly. No second sweep is needed.

        # ── 🛡️ AUTO-CORRECT HALLUCINATED FILENAMES ──
        # Scan through the tool executions of this turn and fix any mismatched filenames
        for tc in tool_calls_this_turn:
            if tc.get("result") and tc["result"].get("success"):
                out_str = str(tc["result"].get("output", ""))
                # Locate real plot filename inside the output logs
                match_fn = re.search(r'plot_filename":\s*"([^"]+)"', out_str) or re.search(r'plot_filename:\s*(\S+)', out_str)
                if match_fn:
                    real_fn = match_fn.group(1).strip().strip("'\"")
                    # Dynamically replace hallucinated filenames (like sales_over_time, plot.png) inside image/artifact tags
                    ai_msg.content = re.sub(
                        r'(src|id)=["\'](?:[^"\']*/)?(?:sales_over_time|plot|chart|visualization)\.(?:png|jpg|jpeg)(?:::\d+)?["\']',
                        f'\\1="{real_fn}::0"',
                        ai_msg.content,
                        flags=re.IGNORECASE
                    )
                    # Also replace plain markdown/HTML source references if outputted as plain text
                    ai_msg.content = re.sub(
                        r'src=["\'](?:/api/workspace_files/)?(?:sales_over_time|plot|chart|visualization)\.png["\']',
                        f'src="/api/workspace_files/{real_fn}"',
                        ai_msg.content,
                        flags=re.IGNORECASE
                    )
                    ai_msg.content = ai_msg.content.replace("sales_over_time.png", real_fn)

        # Process memories (only if memory is enabled)
        mem_cleaned, mem_report = ai_msg.content, {}
        if enable_memory and _mm:
            mem_cleaned, mem_report = self._process_memory_tags(ai_msg.content, _mm, callback)
            if mem_cleaned != ai_msg.content:
                ai_msg.content = mem_cleaned

        # ── 🔍 INJECT SEARCH RESULTS ──
        # If the LLM searched archived memories, inject the results into the context
        # so it can see what was found and potentially load relevant memories
        if mem_report.get("searches"):
            for search_result in mem_report["searches"]:
                query = search_result.get("query", "")
                level = search_result.get("level")
                results = search_result.get("results", [])

                if results:
                    # Build a context block with the search results
                    search_context = f"\n[MEMORY SEARCH RESULTS for query: '{query}']\n"
                    if level is not None:
                        level_names = {1: "Working", 2: "Deep", 3: "Archived"}
                        search_context += f"Searched in: {level_names.get(level, f'Level {level}')} Memory\n"
                    search_context += f"Found {len(results)} matching memories:\n\n"

                    for idx, mem in enumerate(results, 1):
                        # Handle both dict and object access patterns safely
                        if isinstance(mem, dict):
                            mem_id = mem.get("id", "")[:8]
                            content = mem.get("content", "")[:200]  # Truncate long content
                            importance = mem.get("importance", 0)
                            tags = mem.get("tags", "")
                        else:
                            # If it's an object, use attribute access
                            mem_id = getattr(mem, "id", "")[:8]
                            content = getattr(mem, "content", "")[:200]
                            importance = getattr(mem, "importance", 0)
                            tags = getattr(mem, "tags", "")

                        search_context += f"{idx}. [{mem_id}] (importance: {importance:.0%}) {content}"
                        if tags:
                            search_context += f"  #{tags.replace(',', ' #')}"
                        search_context += "\n"

                    search_context += "\nYou can load any of these memories into Working Memory using <mem_load id=\"ID\" />\n"
                    search_context += "[END MEMORY SEARCH RESULTS]\n"

                    # Append to the AI message content so it's visible in the next round
                    ai_msg.content += search_context

                    ASCIIColors.info(f"[ChatMixin] Injected {len(results)} memory search results for query: '{query}'")

        # ── 🧠 SELECTIVE EPISODIC MEMORY SAVING (CONDITIONAL) ──
        # Only save episodic memory if:
        # 1. Memory system is enabled (enable_memory=True), AND
        # 2. Episodic memory is explicitly enabled (enable_episodic_memory=True), AND
        # 3. Memory manager exists (_mm is not None), AND
        # 4. The conversation is substantial enough (not trivial exchanges)
        if enable_memory and _mm and enable_episodic_memory:
            try:
                # Calculate conversation significance
                user_msg_length = len(user_message.strip())
                ai_msg_length = len(ai_msg.content.strip())
                total_length = user_msg_length + ai_msg_length

                # Only save if:
                # 1. The conversation is substantial (>200 chars total), OR
                # 2. Tools were used (indicating a task was performed), OR
                # 3. Artifacts were created (indicating work was done), OR
                # 4. The conversation contains meaningful content (not just greetings)

                should_save_episodic = False

                # Check for substantial content
                if total_length > 200:
                    should_save_episodic = True

                # Check for tool usage
                if tool_calls_this_turn:
                    should_save_episodic = True

                # Check for artifact creation
                if ss and ss.affected_artefacts:
                    should_save_episodic = True

                # Check for meaningful keywords (not just greetings)
                trivial_patterns = [
                    r'^(hi|hello|hey|greetings|good morning|good afternoon|good evening)\s*[.!?]*$',
                    r'^(thanks|thank you|thx|ty)\s*[.!?]*$',
                    r'^(ok|okay|k|alright|sure)\s*[.!?]*$',
                    r'^(yes|no|yeah|nope)\s*[.!?]*$',
                ]
                is_trivial = any(re.match(pattern, user_message.strip().lower()) for pattern in trivial_patterns)

                if is_trivial and not tool_calls_this_turn and not (ss and ss.affected_artefacts):
                    should_save_episodic = False

                if should_save_episodic:
                    self._save_episodic_memory_turn(user_message, ai_msg.content, _mm)
                    ASCIIColors.info(f"[ChatMixin] Saved episodic memory (length: {total_length} chars, tools: {len(tool_calls_this_turn)}, artifacts: {len(ss.affected_artefacts) if ss else 0})")
                else:
                    ASCIIColors.debug(f"[ChatMixin] Skipped episodic memory (trivial exchange, length: {total_length} chars)")

            except Exception as ex:
                trace_exception(ex)
        elif _mm and not enable_episodic_memory:
            ASCIIColors.debug(f"[ChatMixin] Episodic memory saving disabled via enable_episodic_memory=False")

        # Update metadata for alternating exports
        # CRITICAL: Preserve virtual_history if it was set in the cancellation/non-cancellation block above.
        # We only update the mode and counts here to avoid overwriting the persisted virtual history.
        existing_sub_agent_runs = ai_msg.metadata.get("sub_agent_runs")
        existing_virtual_history = ai_msg.metadata.get("virtual_history")
        ai_msg.metadata = {
            **(ai_msg.metadata or {}),
            "mode": "agentic" if tool_calls_this_turn else "direct",
            "tool_calls": tool_calls_this_turn,
            "artefacts_modified": [a.get("title") for a in (ss.affected_artefacts if ss else [])],
            "turn_status": "completed",
        }
        if existing_sub_agent_runs:
            ai_msg.metadata["sub_agent_runs"] = existing_sub_agent_runs
        if existing_virtual_history:
            ai_msg.metadata["virtual_history"] = existing_virtual_history
        else:
            ai_msg.metadata["virtual_history"] = [
                {"sender_type": getattr(vh, "sender_type", "user"), "content": getattr(vh, "content", "")}
                for vh in virtual_history
            ]
        if failed_tools_pending_fix and round_count >= resolved_max_rounds:
            ai_msg.metadata["ended_on_unresolved_failure"] = True

        # Auto dream (only if memory is enabled)
        dream_report = None
        if enable_memory and enable_auto_dream and _mm is not None:
            try:
                dream_report = _mm.dream(self.lollmsClient)
            except Exception as ex:
                trace_exception(ex)

        # Unconditionally commit the final message and discussion state to the database
        _persist_round_state(status_override="completed" if not was_cancelled else "cancelled")

        # ── 🔔 TURN-COMPLETE SIGNAL ──
        # Emit a terminal event AFTER the final commit so the client app can
        # re-render the completed message (final content, artefact cards,
        # turn status). Without this, apps that stream incrementally have no
        # signal that the turn is truly finished and may leave the message in
        # a "streaming" visual state. Uses the existing ARTEFACTS_STATE_CHANGED
        # channel with type="turn_complete" so no new MSG_TYPE is required.
        try:
            if event_mode.has_callbacks and not event_mode.is_silent:
                _cb(callback, "", MSG_TYPE.MSG_TYPE_ARTEFACTS_STATE_CHANGED, {
                    "type": "turn_complete",
                    "message_id": ai_msg.id,
                    "was_cancelled": was_cancelled,
                    "round_count": round_count,
                    "tool_calls_count": len(tool_calls_this_turn),
                    "artefacts_modified": [
                        a.get("title") for a in (ss.affected_artefacts if ss else []) if isinstance(a, dict)
                    ],
                })
        except Exception as turn_complete_err:
            ASCIIColors.warning(
                f"[ChatMixin] Failed to emit turn_complete event: {turn_complete_err}"
            )

        self.scratchpad = ""
        object.__setattr__(self, '_active_callback', None)

        # 🛡️ CRITICAL FIX: Always reset the cancellation flag at the end of the turn.
        # This ensures that pre-turn and mid-turn cancellation signals are consumed
        # and do not bleed into subsequent turns.
        self.reset_cancel_state()

        # ── 🔬 SCIENTIFIC DEBUG: EXPORT CONTEXT DUMP ──
        # Dumps the exact virtual_history (LLM context) and ai_msg.content (UI context)
        # to a JSON file in the discussion workspace to verify context separation.
        if debug_enabled:
            try:
                debug_dir = Path(self.workspace_data_path) / "_debug_dumps"
                debug_dir.mkdir(parents=True, exist_ok=True)

                timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
                dump_file = debug_dir / f"turn_dump_{timestamp}.json"

                # Safely serialize SimpleNamespace objects in virtual_history
                vh_serializable = []
                for m in virtual_history:
                    if hasattr(m, '__dict__'):
                        vh_serializable.append({
                            "sender_type": getattr(m, "sender_type", "unknown"),
                            "content": getattr(m, "content", "")
                        })
                    elif isinstance(m, dict):
                        vh_serializable.append(m)

                dump_payload = {
                    "timestamp": timestamp,
                    "discussion_id": self.id,
                    "round_count": round_count,
                    "was_cancelled": was_cancelled,
                    "virtual_history_length": len(vh_serializable),
                    "virtual_history": vh_serializable,
                    "ai_message_content": ai_msg.content,
                    "ai_message_metadata": ai_msg.metadata
                }

                with open(dump_file, "w", encoding="utf-8") as f:
                    json.dump(dump_payload, f, indent=2, default=str, ensure_ascii=False)

                ASCIIColors.info(f"[ChatMixin] 🔬 Debug context dump saved to: {dump_file}")
            except Exception as dump_err:
                ASCIIColors.warning(f"[ChatMixin] Failed to write debug context dump: {dump_err}")

        # ── 🛡️ HARDENED TTI GATE (RETURN VALUE) ──
        # Report capability only when a live, callable binding exists —
        # mirrors the fail-closed doctrine used for context injection.
        _tti_binding_final = getattr(self.lollmsClient, 'tti', None)
        _tti_live_final = (
            _tti_binding_final is not None
            and callable(getattr(_tti_binding_final, 'generate_image', None))
        )
        # Return-value capability report mirrors the injection gate: a
        # registered TTI profile is a first-class signal that image generation
        # is configured, so callers relying on `tti_available` to build their UI
        # (or to enable the tag buttons) are not misled when the lazy binding
        # has not yet materialized.
        _has_tti = _tti_live_final or bool(
            getattr(self.lollmsClient, 'tti_model_profiles_registry', None)
        )

        all_turn_artefacts = []
        seen_art_titles = set()
        for a in (getattr(self, "_affected_artefacts_this_turn", []) or []) + (ss.affected_artefacts if ss else []):
            if isinstance(a, dict) and a.get("title") and a["title"] not in seen_art_titles:
                seen_art_titles.add(a["title"])
                all_turn_artefacts.append(a)

        return {
            "user_message": user_msg,
            "ai_message": ai_msg,
            "sources": collected_sources,
            "artefacts": all_turn_artefacts,
            "memory_report": mem_report,
            "dream_report": dream_report,
            "was_cancelled": was_cancelled,
            "tti_available": _has_tti
        }

            
            
            
# ── Internal parsing helpers ──

def _format_form_answers_for_llm(form_descriptor: Dict, answers: Dict[str, Any]) -> str:
    lines = [
        f"### 📋 Form Submission: {form_descriptor.get('title', 'User Form')}",
        "",
    ]
    fields = form_descriptor.get("fields", [])
    field_map = {f["name"]: f for f in fields if f.get("type") != "section"}

    for name, value in answers.items():
        label = field_map.get(name, {}).get("label", name)
        lines.append(f"* **{label}**: {value}")

    lines.append("\n*Form submitted successfully.*")
    return "\n".join(lines)


def _parse_form_xml(tag_attrs_str: str, body: str) -> Optional[Dict[str, Any]]:
    def _parse_attrs(s: str) -> Dict[str, str]:
        return {m.group(1): m.group(2)
                for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', s)}

    top_attrs = _parse_attrs(tag_attrs_str)

    form: Dict[str, Any] = {
        "id":           str(uuid.uuid4()),
        "title":        top_attrs.get("title", "Please fill in the form"),
        "description":  top_attrs.get("description", ""),
        "submit_label": top_attrs.get("submit_label", "Submit"),
        "fields":       [],
    }

    body_stripped = body.strip()

    if body_stripped.startswith("{") or body_stripped.startswith("["):
        try:
            parsed = json.loads(body_stripped)
            if isinstance(parsed, dict):
                form.update({k: v for k, v in parsed.items() if k != "id"})
                if "fields" not in form:
                    form["fields"] = []
                return form
        except json.JSONDecodeError as ex:
            trace_exception(ex)

    field_pattern = re.compile(
        r'<(?:field|section)\s([^/]*?)(?:/\s*>|>.*?</(?:field|section)>)',
        re.DOTALL | re.IGNORECASE,
    )
    fields_found = []
    for m in field_pattern.finditer(body_stripped):
        attrs = _parse_attrs(m.group(1))
        field: Dict[str, Any] = {
            "name":    attrs.get("name", f"field_{len(fields_found)}"),
            "label":   attrs.get("label", attrs.get("name", f"Field {len(fields_found)+1}")),
            "type":    attrs.get("type", "text"),
            "required": attrs.get("required", "true").lower() not in ("false", "0", "no"),
        }
        for num_key in ("min", "max", "step", "rows", "min_rating", "max_rating"):
            if num_key in attrs:
                try:
                    field[num_key] = float(attrs[num_key]) if '.' in attrs[num_key] \
                                     else int(attrs[num_key])
                except ValueError:
                    field[num_key] = attrs[num_key]
        for str_key in ("default", "placeholder", "hint", "accept", "language",
                        "category", "options"):
            if str_key in attrs:
                field[str_key] = attrs[str_key]
        if "options" in field and isinstance(field["options"], str):
            field["options"] = [o.strip() for o in field["options"].split(",") if o.strip()]
        if "multiple" in attrs:
            field["multiple"] = attrs["multiple"].lower() not in ("false", "0", "no")
        fields_found.append(field)

    if fields_found:
        form["fields"] = fields_found
        return form

    question_re = re.compile(r'^[-*\d.]+\s+(.+)', re.MULTILINE)
    questions = question_re.findall(body_stripped)
    if questions:
        form["fields"] = [
            {
                "name":     f"q{i+1}",
                "label":    q.strip().rstrip("?:"),
                "type":     "textarea",
                "required": True,
                "rows":     3,
            }
            for i, q in enumerate(questions)
        ]
        return form

    ASCIIColors.warning(f"[Form] Could not parse form body. Returning empty form.")
    return form