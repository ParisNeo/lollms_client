from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable

class MSG_TYPE(Enum):
    # Messaging
    MSG_TYPE_CHUNK                      = 0  # A chunk of a message (used for classical chat)
    MSG_TYPE_CONTENT                    = 1  # A full message (for some personality the answer is sent in bulk)
    MSG_TYPE_CONTENT_INVISIBLE_TO_AI    = 2  # A full message (for some personality the answer is sent in bulk)
    MSG_TYPE_CONTENT_INVISIBLE_TO_USER  = 3  # A full message (for some personality the answer is sent in bulk)

    # Thoughts
    MSG_TYPE_THOUGHT_CHUNK              = 4  # A chunk of a thought content (used for classical chat)
    MSG_TYPE_THOUGHT_CONTENT            = 5  # A full thought content (for some personality the answer is sent in bulk)

    # Informations
    MSG_TYPE_EXCEPTION                  = 6  # An exception occured
    MSG_TYPE_WARNING                    = 7  # A warning occured
    MSG_TYPE_INFO                       = 8  # An information to be shown to user

    # Steps
    MSG_TYPE_STEP                       = 9  # An instant step (a step that doesn't need time to be executed)
    MSG_TYPE_STEP_START                 = 10 # A step has started
    MSG_TYPE_STEP_PROGRESS              = 11 # The progress value (text contains a percentage)
    MSG_TYPE_STEP_END                   = 12 # A step has been done

    # Extra
    MSG_TYPE_JSON_INFOS                 = 13 # A JSON output useful for summarizing the process
    MSG_TYPE_REF                        = 14 # References (in form of [text](path))
    MSG_TYPE_CODE                       = 15 # A javascript code to execute
    MSG_TYPE_UI                         = 16 # A vue.js component to show

    # Commands
    MSG_TYPE_NEW_MESSAGE                = 17 # A new message
    MSG_TYPE_FINISHED_MESSAGE           = 18 # End of current message

    # Tool calling
    MSG_TYPE_TOOL_CALL                  = 19 # a tool call
    MSG_TYPE_TOOL_OUTPUT                = 20 # the output of the tool

    MSG_TYPE_REASONING                  = 21 # the ai shows its reasoning
    MSG_TYPE_SCRATCHPAD                 = 22 # the ai shows its scratchpad
    MSG_TYPE_OBSERVATION                = 23 # the ai shows its reasoning

    MSG_TYPE_ERROR                      = 24 # a severe error happened
    MSG_TYPE_GENERATING_TITLE_START     = 25 # title generation started
    MSG_TYPE_GENERATING_TITLE_END       = 26 # title generation done

    MSG_TYPE_SOURCES_LIST               = 27 # List of sources provided

    MSG_TYPE_INIT_PROGRESS              = 28 # Initialization progress
    MSG_TYPE_ARTEFACTS_STATE_CHANGED    = 29 # Artefact was created, updated, or reverted

    MSG_TYPE_TOOLS_LIST                 = 30 # Structured list of all available tools
    MSG_TYPE_CONTEXT_COMPRESSION        = 31 # Context was compressed

    # ── Swarm events (added by lollms_swarm.py at import time) ───────────────
    # Values 32–37 are reserved for swarm events and registered dynamically.
    # Documented here for reference only — do not hardcode these values.
    #
    # MSG_TYPE_SWARM_AGENT_START        = 32
    # MSG_TYPE_SWARM_AGENT_END          = 33
    # MSG_TYPE_SWARM_ROUND_START        = 34
    # MSG_TYPE_SWARM_ROUND_END          = 35
    # MSG_TYPE_SWARM_HLF                = 36
    # MSG_TYPE_SWARM_CONSENSUS          = 37

    # ── Secondary content streams ─────────────────────────────────────────────
    # These events carry the raw content being built inside XML tags
    # (<artefact>, <note>, <skill>) on a SEPARATE stream
    # from the main chat bubble (MSG_TYPE_CHUNK).
    #
    # Contract
    # --------
    # For each tag the LLM opens, the framework fires:
    #   1. An "open" announcement on MSG_TYPE_CHUNK with meta={type:"artefact_update"|
    #      "note_start"|"skill_start"|"inline_widget_start"} — no content payload.
    #   2. Zero or more *_CHUNK events carrying raw content fragments as they stream.
    #   3. One *_DONE event carrying the complete raw content + full attribute meta.
    #
    # The *_DONE event fires BEFORE _post_process_llm_response runs, giving the app
    # the opportunity to preview or cache the content independently. Post-processing
    # still runs afterward and fires MSG_TYPE_ARTEFACTS_STATE_CHANGED as usual.
    #
    # meta dict shapes
    # ----------------
    # MSG_TYPE_ARTEFACT_CHUNK:
    #   {"title": str, "chunk": str, "art_type": str, "language": str|None}
    #
    # MSG_TYPE_ARTEFACT_DONE:
    #   {"title": str, "content": str, "art_type": str, "language": str|None,
    #    "is_patch": bool,   ← True when content contains <<<<<<< SEARCH markers
    #    "attrs": dict}      ← all other XML attributes from the opening tag
    #
    # MSG_TYPE_NOTE_CHUNK:
    #   {"title": str, "chunk": str}
    #
    # MSG_TYPE_NOTE_DONE:
    #   {"title": str, "content": str}
    #
    # MSG_TYPE_SKILL_CHUNK:
    #   {"title": str, "chunk": str, "category": str, "description": str}
    #
    # MSG_TYPE_SKILL_DONE:
    #   {"title": str, "content": str, "category": str, "description": str}
    #
    # MSG_TYPE_WIDGET_CHUNK:
    #   {"title": str, "chunk": str, "widget_type": str}
    #
    # MSG_TYPE_WIDGET_DONE:
    #   {"title": str, "content": str, "widget_type": str}
    #   NOTE: content here is the raw HTML/CSS/JS source validated on arrival.
    #   The app should NOT attempt to render/mount it inline — wait for the
    #   lollms_widget anchor in the final message and use metadata["inline_widgets"].

    MSG_TYPE_ARTEFACT_CHUNK             = 38 # streaming content chunk of an artefact being built
    MSG_TYPE_ARTEFACT_DONE              = 39 # complete raw artefact content ready (pre-post-processing)
    MSG_TYPE_NOTE_CHUNK                 = 40 # streaming content chunk of a note being built
    MSG_TYPE_NOTE_DONE                  = 41 # complete raw note content ready
    MSG_TYPE_SKILL_CHUNK                = 42 # streaming content chunk of a skill being built
    MSG_TYPE_SKILL_DONE                 = 43 # complete raw skill content ready
    MSG_TYPE_WIDGET_CHUNK               = 44 # streaming content chunk of a widget being built
    MSG_TYPE_WIDGET_DONE                = 45 # complete raw widget source (validated HTML/CSS/JS only)

    MSG_TYPE_FORM_READY                 = 46 # complete parsed form descriptor ready for rendering
    MSG_TYPE_FORM_SUBMITTED             = 47 # user answers injected back into generation context

    MSG_TYPE_CODING_PLAN_CHUNK          = 48 # streaming chunk of a coding/update plan
    MSG_TYPE_CODING_PLAN_DONE           = 49 # complete coding plan ready for execution

    # ── FULL_CALLBACK_MODE Events ─────────────────────────────────────────────
    # These events provide granular, structured telemetry for tool executions,
    # artifact builds, and context updates without injecting <processing> tags
    # into the LLM's conversational text buffer.
    #
    # Contract
    # --------
    # When EventMode.FULL_CALLBACK_MODE is active, ChatMixin emits these events
    # with structured metadata instead of (or alongside, in MIXED_MODE) processing tags.
    #
    # meta dict shapes
    # ----------------
    # MSG_TYPE_TOOL_START: {"tool_name": str, "parameters": dict}
    # MSG_TYPE_TOOL_END:   {"tool_name": str, "success": bool, "output": str, "error": str|None}
    #
    # MSG_TYPE_ARTEFACT_BUILD_START: {
    #     "title": str, "art_type": str, "language": str|None, "is_patch": bool, "operation": str,
    #     "line_count": int, "size_chars": int, "current_section": str|None, "sections": list,
    #     "stream_complete": bool
    # }
    # MSG_TYPE_ARTEFACT_BUILD_END: {
    #     "title": str, "art_type": str, "version": int, "success": bool, "is_patch": bool,
    #     "operation": str, "line_count": int, "size_chars": int, "estimated_tokens": int,
    #     "sections": list, "sections_count": int, "patch_stats": dict|None, "preview": str,
    #     "error": str|None, "stream_complete": bool
    # }
    #
    # MSG_TYPE_CONTEXT_UPDATE: {"action": str ("unlock"|"lock"|"hide"), "files": list[str], "status": str}

    MSG_TYPE_TOOL_START                = 50 # a tool execution has begun
    MSG_TYPE_TOOL_END                  = 51 # a tool execution has completed

    MSG_TYPE_ARTEFACT_BUILD_START      = 52 # an artifact is being built or patched
    MSG_TYPE_ARTEFACT_BUILD_END        = 53 # an artifact has been successfully built or patched

    MSG_TYPE_CONTEXT_UPDATE            = 54 # context visibility has been updated (unlock/lock/hide)
    MSG_TYPE_ARTEFACT_SYMBOL_DETECTED  = 55 # a structural symbol (class, method, function, section) was detected
    MSG_TYPE_SCRATCHPAD_UPDATE         = 56 # the persistent scratchpad was updated or cleared

    # ── Agentic round lifecycle events ────────────────────────────────────────
    # Fired by ChatMixin once per reasoning round so the app can render per-round
    # progress chips (e.g., "Round 2/20") and final-state markers.
    #
    # Contract
    # --------
    # MSG_TYPE_ROUND_START fires immediately after the round counter is incremented,
    # before generation begins.
    #   meta: {"round_id": int, "max_rounds": int}
    #
    # MSG_TYPE_ROUND_END fires exactly once per round, at its terminal outcome.
    #   meta: {"round_id": int, "status": str}
    #   status is one of:
    #     "done"          — LLM emitted <done/> termination tag
    #     "cancelled"     — user cancellation observed
    #     "action"        — round dispatched an action; loop continues next round
    #     "text_stall"    — text-only stall limit reached; loop terminated
    #     "loop_break"    — duplicate/phantom/malformed-call guard broke the loop
    #     "max_rounds"    — round budget exhausted
    #     "conversational"— round 1 pure conversational answer completed the turn
    #
    # These events are callback-only: they are never written to ai_msg.content or
    # virtual_history, and are suppressed entirely in EventMode.SILENT_MODE.

    MSG_TYPE_ROUND_START               = 57 # an agentic reasoning round has begun
    MSG_TYPE_ROUND_END                 = 58 # an agentic reasoning round has reached its terminal outcome

    # ── Orchestrator→Worker delegation lifecycle events ──────────────────────
    # Fired by DelegationMixin when the Orchestrator tier spawns a bounded
    # Worker sub-agent to execute a delegated <task>.
    #
    # Contract
    # --------
    # MSG_TYPE_WORKER_SPAWN_START fires immediately before the Worker's own
    # chat() loop begins. meta: {
    #     "round_id": int,             # orchestrator round that delegated
    #     "worker_index": int,         # 1-based worker counter for the discussion
    #     "task": str,                 # capped at 500 chars
    #     "context_files": list[str],  # resolved file names requested for the task
    #     "max_rounds": int            # the worker's own bounded round budget
    # }
    #
    # MSG_TYPE_WORKER_SPAWN_END fires exactly once when the Worker loop
    # completes (or crashes — the event always fires; failure is data, not an
    # exception). meta: {
    #     "round_id": int,
    #     "worker_index": int,
    #     "success": bool,             # True iff a non-empty report was produced
    #     "report_digest": str,        # capped at 2000 chars
    #     "files": list[str],          # artifacts created/modified by the worker
    #     "error": str|None
    # }
    #
    # These events are callback-only telemetry: they never enter
    # ai_msg.content or virtual_history, and they are suppressed in
    # EventMode.SILENT_MODE. They describe a SUB-AGENT lifecycle, not a tool
    # call — do not conflate them with MSG_TYPE_TOOL_START/TOOL_END.

    MSG_TYPE_WORKER_SPAWN_START        = 59 # a delegated worker agent has been spawned
    MSG_TYPE_WORKER_SPAWN_END          = 60 # a delegated worker agent has completed (or crashed)
    MSG_TYPE_AGENT_SPAWN               = 61 # an <agent> tag was intercepted and a sub-agent spawned

    # ── Context compression lifecycle events ─────────────────────────────────
    # Emitted by LollmsDiscussion.compress_context() (CompressionMixin) to keep
    # the calling application informed throughout a compression pass.
    #
    # meta dict shapes
    # ----------------
    # MSG_TYPE_CONTEXT_COMPRESSION_START:
    #   {"threshold": float, "usage_ratio": float, "strategy": str}
    # MSG_TYPE_CONTEXT_COMPRESSION_PROGRESS:
    #   {"stage": str, "current": int, "total": int, "detail": str}
    # MSG_TYPE_CONTEXT_COMPRESSION_CHUNKING:
    #   {"chunk_index": int, "chunk_total": int, "chunk_chars": int,
    #    "message_range": [start, end]}
    # MSG_TYPE_CONTEXT_COMPRESSION_DONE:
    #   {"strategy": str, "freed_chars": int, "projected_chars": int,
    #    "original_chars": int, "message_count": int, "chunk_count": int,
    #    "marker": dict|None}
    # MSG_TYPE_CONTEXT_COMPRESSION_SKIPPED:
    #   {"threshold": float, "usage_ratio": float, "reason": str}
    # MSG_TYPE_CONTEXT_COMPRESSION_FAILED:
    #   {"stage": str, "error": str}
    # MSG_TYPE_CONTEXT_COMPRESSION_INVALIDATED:
    #   {"reason": str, "marker": dict|None}
    #
    # These are callback-only telemetry: they never enter ai_msg.content or
    # virtual_history and are suppressed in EventMode.SILENT_MODE.

    MSG_TYPE_CONTEXT_COMPRESSION_START       = 62 # a compression pass has begun
    MSG_TYPE_CONTEXT_COMPRESSION_PROGRESS    = 63 # compression stage progress
    MSG_TYPE_CONTEXT_COMPRESSION_CHUNKING    = 64 # a history chunk is being compressed
    MSG_TYPE_CONTEXT_COMPRESSION_DONE        = 65 # compression pass completed
    MSG_TYPE_CONTEXT_COMPRESSION_SKIPPED     = 66 # under threshold; nothing to do
    MSG_TYPE_CONTEXT_COMPRESSION_FAILED      = 67 # a compression stage failed
    MSG_TYPE_CONTEXT_COMPRESSION_INVALIDATED = 68 # a prior compression was invalidated by branching

    # ── Pre-first-token WARM-UP events ────────────────────────────────────────
    # Emitted by ChatMixin.chat() while the turn is being PREPARED — i.e. before
    # the LLM binding starts streaming its first token. A slow server / model
    # load can leave the host application waiting several seconds to minutes
    # with no visible activity; these events narrate what is being done so a
    # progress bar can show real stage labels instead of a static spinner.
    #
    # Renderer contract
    # -----------------
    # - FULL_CALLBACK_MODE : one MSG_TYPE_WARMUP event per stage, text=human
    #   readable label, meta={"stage", "round_id", "status", "progress", ...}.
    # - MIXED_MODE         : the structured event AND a processed chunk carrying
    #   the inline <warmup> tag (MSG_TYPE_CHUNK with meta["was_processed"]=True,
    #   meta["event_type"]="warmup", meta["warmup"]=True) in the text stream.
    # - PROCESSING_TAG_MODE: only the processed chunk carrying the <warmup> tag
    #   (no structured event) — keeps the single-channel contract.
    # - SILENT_MODE        : nothing.
    #
    # INLINE <warmup> TAG (tag modes)
    # -------------------------------
    # The tag-mode mirror is NOT raw text: it is a self-contained, own-line tag
    # whose attributes hold the structured fields and whose body holds the
    # human-readable label (already composed as stage message + detail):
    #
    #   <warmup stage="rag" status="done" round_id="1" elapsed_s="1.204"
    #           detail="(3 source(s))">Searching your documents… (3 source(s))</warmup>
    #
    # Attribute values AND the body are XML-escaped. The trailing "\n" places the
    # tag on its own line so a line-oriented parser can detect it without
    # splitting answer text. format_user_view() strips <warmup …>…</warmup> (and
    # any orphan opener/closer), so the tag never lands in ai_msg.content.
    # In MIXED_MODE the tag accompanies the structured event — render exactly
    # one of the two channels, never both.
    #
    # STATUS values
    # -------------
    #   "start"    — a preparation stage began (meta["stage"] identifies it)
    #   "done"     — a preparation stage completed
    #   "waiting"  — all client-side prep is done; waiting on the model
    #   "ready"    — first token received (emitted once per round)
    #
    # STAGE values (extensible; unknown stages must be tolerated by renderers)
    #   "memory" | "rag" | "web_search" | "context" | "tools" | "prompt"
    #   | "compression" | "model" | "first_token"
    #
    # meta dict shape
    # ---------------
    #   {
    #     "stage":       str,      # one of the STAGE values above
    #     "status":      str,      # "start" | "done" | "waiting" | "ready"
    #     "detail":      str,      # optional human-readable sub-detail
    #     "round_id":    int|None, # agentic round this warm-up belongs to
    #     "progress":    float|None, # optional 0.0–1.0 for renderers that draw a bar
    #     "elapsed_s":   float,    # seconds since the turn started preparing
    #     "was_processed": True,   # mirrors the chunk flag for tag-mode renderers
    #     "event_type":  "warmup", # present on the processed-chunk mirror only
    #     "warmup":      True,     # present on the processed-chunk mirror only
    #   }
    #
    # These events are callback-only telemetry: they never enter
    # ai_msg.content (beyond the optional <warmup> tag mirror, stripped by
    # format_user_view) or virtual_history.

    MSG_TYPE_WARMUP                = 69 # pre-first-token preparation stage narration

    # Convenience namespace so callers may write MSG_TYPE.CONTEXT_COMPRESSION.START.
    # NOTE: assigned after the class body (see below) — placeholder here keeps
    # enum values contiguous and documented in one place.


# Convenience namespace for context-compression events. Kept as a plain class
# (not an Enum) so it can be hung off the Enum class as an attribute after the
# fact — Enum forbids adding members in the class body conditionally, but
# permits non-member attributes.
class _ContextCompressionEvents:
    START       = MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_START
    PROGRESS    = MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_PROGRESS
    CHUNKING    = MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_CHUNKING
    DONE        = MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_DONE
    SKIPPED     = MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_SKIPPED
    FAILED      = MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_FAILED
    INVALIDATED = MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_INVALIDATED


MSG_TYPE.CONTEXT_COMPRESSION = _ContextCompressionEvents

# Well-known warm-up stages (MSG_TYPE_WARMUP events). Renderers may map these
# to localized labels; unknown stages must be shown verbatim.
WARMUP_STAGES = {
    "memory": "Loading memory context…",
    "rag": "Searching your documents…",
    "web_search": "Searching the web…",
    "context": "Gathering conversation context…",
    "tools": "Preparing tools…",
    "prompt": "Building the prompt…",
    "compression": "Compressing conversation history…",
    "model": "Waiting for the model to respond…",
    "first_token": "First token received",
}


class EventMode(Enum):
    """
    Defines how the ChatMixin or LollmsPersonality reports execution events to
    the UI/callback.

    Renderer contract (per mode)
    ----------------------------
    MSG_TYPE_CHUNK is the ONLY event guaranteed in every mode. All other
    MSG_TYPE_* events are callback-mode-only (FULL_CALLBACK_MODE / MIXED_MODE).
    Feature properties (has_tags / has_callbacks / has_thought_tags /
    has_thought_events / is_silent) are the supported way to branch on the mode;
    never depend on raw integer values.

        Mode                  | MSG_TYPE_CHUNK carries         | Dedicated MSG_TYPE_* events
        ----------------------+--------------------------------+----------------------------
        PROCESSING_TAG_MODE   | answer text + processing/think | none
                              | tags (machinery = was_processed)|
        FULL_CALLBACK_MODE    | plain answer text only         | yes (structured meta)
        MIXED_MODE            | both tags and answer text      | yes (both channels fed)
        SILENT_MODE           | plain answer text only         | none (all telemetry off)

    Chunk meta flags worth knowing:
      - was_processed=True        machinery text in a tag-mode stream (never answer)
      - live_artifact_chunk=True  fragment of an artifact body during build
      - live_tool_chunk=True      fragment of a raw tool-call tag (not for display)
      - tool_progress=True        intermediate output from a running tool

    Full contract, event catalogue and a renderer skeleton:
    see docs/STREAMING_MODES.md.
    """
    PROCESSING_TAG_MODE = 0  # Default: injects processing/think tags into the message stream.
    FULL_CALLBACK_MODE  = 1  # Emits dedicated MSG_TYPE_* events; no tags in the text stream.
    MIXED_MODE          = 2  # Emits both tags AND dedicated MSG_TYPE_* events.
    SILENT_MODE         = 3  # Suppresses all event reporting; only final answer text is streamed.

    @property
    def has_tags(self) -> bool:
        """Returns True if this mode renders inline XML processing and think tags in the text stream."""
        return self in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE)

    @property
    def has_callbacks(self) -> bool:
        """Returns True if this mode emits out-of-band structured callback events with metadata."""
        return self in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE)

    @property
    def has_thought_events(self) -> bool:
        """Returns True if thinking should be emitted as dedicated MSG_TYPE_THOUGHT_CHUNK events."""
        return self in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE)

    @property
    def has_thought_tags(self) -> bool:
        """Returns True if thinking should be embedded as inline <think>...</think> tags in MSG_TYPE_CHUNK."""
        return self in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE)

    @property
    def is_silent(self) -> bool:
        """Returns True if all progress reporting, events, and special tags are suppressed."""
        return self == EventMode.SILENT_MODE


class ToolContext:
    """
    Unified context object passed to LCP tools during execution.

    Replaces the legacy pattern of passing separate `lollms_client_instance`
    and `discussion_instance` parameters. Provides a single, capability-rich
    handle that tools can introspect for multi-model access, discussion history,
    memory, data zones, personality, and a direct progress callback channel.

    Tools that accept an optional `tool_context: Optional[ToolContext]` parameter
    can use it to:
      - Stream intermediate output to the UI via `emit_progress()`
      - Access the active LLM client for multi-model operations
      - Query discussion history, artifacts, and memory
      - Respect the active EventMode for structured event emission
    """

    def __init__(
        self,
        client: Any = None,
        discussion: Any = None,
        personality: Any = None,
        callback: Optional[Callable] = None,
        event_mode: EventMode = EventMode.PROCESSING_TAG_MODE,
        workspace_path: Optional[Path] = None,
        security_profile: Optional[str] = None,
        secret_binding: Any = None,
        auth_epoch: int = 0,
        tenant_context: Any = None,
        denied_tool_names: Optional[set] = None,
    ):
        self.client = client
        self.discussion = discussion
        self.personality = personality
        self.callback = callback
        self.event_mode = event_mode
        self.workspace_path = workspace_path
        # ── Security identity ───────────────────────────────────────────
        # The profile NAME and the secret binding are the only two security
        # facts a tool needs. The actual credential lives in the secret
        # subsystem; this context never carries a value.
        self.security_profile = security_profile
        self.secret_binding = secret_binding
        self.auth_epoch = auth_epoch
        self.tenant_context = tenant_context
        #: Optional deny-list of MCP tool names extracted from handbag
        #: ``spec.security.denied_tools``. The dispatch seam must refuse any
        #: name in this set before the transport runs.
        self.denied_tool_names = set(denied_tool_names or ())

    def emit_progress(self, text: str, meta: Optional[Dict[str, Any]] = None) -> bool:
        """
        Emits a progress update to the UI, respecting the active EventMode.

        In PROCESSING_TAG_MODE: emits as MSG_TYPE_CHUNK with was_processed=True and tool_progress=True.
        In FULL_CALLBACK_MODE: emits as MSG_TYPE_INFO with tool_progress=True.
        In MIXED_MODE: emits both.
        In SILENT_MODE: no-op.

        Returns True if the callback was invoked successfully, False otherwise.
        """
        if self.callback is None:
            return True
        if self.event_mode.is_silent:
            return True

        merged_meta = dict(meta or {})
        merged_meta["tool_progress"] = True

        if self.event_mode == EventMode.PROCESSING_TAG_MODE:
            merged_meta["was_processed"] = True
            return _cb(self.callback, text, MSG_TYPE.MSG_TYPE_CHUNK, merged_meta)
        elif self.event_mode.has_callbacks:
            return _cb(self.callback, text, MSG_TYPE.MSG_TYPE_INFO, merged_meta)
        elif self.event_mode.has_tags:
            merged_meta["was_processed"] = True
            return _cb(self.callback, text, MSG_TYPE.MSG_TYPE_CHUNK, merged_meta)
        return True

    def emit_tool_event(self, msg_type: MSG_TYPE, text: str = "", meta: Optional[Dict[str, Any]] = None) -> bool:
        """
        Emits a structured tool event (e.g., MSG_TYPE_TOOL_START, MSG_TYPE_TOOL_END)
        only when the event mode supports callbacks. No-op in tag-only or silent modes.
        """
        if self.callback is None or not self.event_mode.has_callbacks:
            return True
        return _cb(self.callback, text, msg_type, meta or {})

    @property
    def workspace_root(self) -> Path:
        """Returns the resolved workspace root path."""
        if self.workspace_path:
            return Path(self.workspace_path).resolve()
        if self.discussion and getattr(self.discussion, "workspace_data_path", None):
            return Path(self.discussion.workspace_data_path).resolve()
        return Path.cwd().resolve()

    def workspace_cwd(self):
        """
        Context manager that guarantees CWD == authoritative workspace root
        for the duration of a tool execution.

        Resolves the root via the workspace_root chain, ensures it exists,
        chdirs into it on entry, and restores the original CWD on exit —
        even on exceptions. Yields the resolved root Path so callers can
        snapshot or resolve files against it.
        """
        import os
        from contextlib import contextmanager

        @contextmanager
        def _manager():
            root = self.workspace_root
            try:
                root.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
            original_cwd = os.getcwd()
            try:
                os.chdir(root)
                yield root
            finally:
                try:
                    os.chdir(original_cwd)
                except Exception:
                    pass

        return _manager()


def _cb(callback: Optional[Callable], text: str, msg_type: MSG_TYPE, meta: Optional[Dict] = None) -> bool:
    if callback is None:
        return True
    try:
        result = callback(text, msg_type, meta or {})
        return result is not False
    except Exception:
        return True

def normalize_event_mode(mode: Any) -> EventMode:
    """Normalizes an EventMode enum, integer value, or string to a canonical EventMode."""
    if isinstance(mode, EventMode):
        return mode
    if isinstance(mode, str):
        clean = mode.strip().upper()
        if hasattr(EventMode, clean):
            return EventMode[clean]
        if "FULL" in clean or "CALLBACK" in clean:
            return EventMode.FULL_CALLBACK_MODE
        if "MIXED" in clean:
            return EventMode.MIXED_MODE
        if "SILENT" in clean:
            return EventMode.SILENT_MODE
        return EventMode.PROCESSING_TAG_MODE
    if isinstance(mode, int):
        for em in EventMode:
            if em.value == mode:
                return em
    return EventMode.PROCESSING_TAG_MODE


class LCPResult:
    """
    Highly typed, robust schema representing a multi-structured LCP Tool Execution Result.
    Supports returning any combination of text output, prompt injections, base64 images,
    extracted code blocks, file paths, structured sources, and execution status.
    """
    def __init__(
        self,
        success: bool = True,
        output: str = "",
        prompt_injection: Optional[str] = None,
        images: Optional[List[str]] = None,
        code_blocks: Optional[List[Dict[str, str]]] = None,
        paths: Optional[List[str]] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.success = success
        self.output = output
        self.prompt_injection = prompt_injection
        self.images = images or []
        self.code_blocks = code_blocks or []
        self.paths = paths or []
        self.sources = sources or []
        self.error = error
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "output": self.output,
            "prompt_injection": self.prompt_injection,
            "images": self.images,
            "code_blocks": self.code_blocks,
            "paths": self.paths,
            "sources": self.sources,
            "error": self.error,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LCPResult":
        return cls(
            success=data.get("success", True),
            output=data.get("output", ""),
            prompt_injection=data.get("prompt_injection"),
            images=data.get("images"),
            code_blocks=data.get("code_blocks"),
            paths=data.get("paths"),
            sources=data.get("sources"),
            error=data.get("error"),
            metadata=data.get("metadata")
        )
    # ── Form / Frame system ───────────────────────────────────────────────────
    # lollms_form allows the AI to solicit structured data from the user.
    # The UI renders a rich, interactive form. Submission pauses the AI until
    # the user provides the answers, which are then injected as a tool_result.
    #
    # Lifecycle
    # ---------
    # 1. AI emits <lollms_form> XML block.
    # 2. Framework parses block into a Form Descriptor and fires MSG_TYPE_FORM_READY.
    # 3. UI renders component. AI generation is PAUSED.
    # 4. User submits. UI calls `/api/discussions/{id}/forms/{id}/submit`.
    # 5. Framework resumes generation with the JSON response.
    #
    # Supported Field Types & Attributes
    # ---------------------------------
    # - text: Single line input. (placeholder, default)
    # - textarea: Multi-line input. (rows, placeholder, default)
    # - number: Numeric input. (min, max, step, default)
    # - range: Slider control. (min, max, step, default)
    # - select: Dropdown list. (options="A,B,C", multiple=true/false)
    # - radio: Radio group. (options="A,B,C")
    # - checkbox: Single toggle. (default=true/false)
    # - rating: Star rating. (max=5, default=3)
    # - section: Header divider. (label="Section Name")


class SENDER_TYPES(Enum):
    SENDER_TYPES_USER               = 0  # Sent by user
    SENDER_TYPES_AI                 = 1  # Sent by ai
    SENDER_TYPES_SYSTEM             = 2  # Sent by the system


class SUMMARY_MODE(Enum):
    SUMMARY_MODE_SEQUENCIAL         = 0
    SUMMARY_MODE_HIERARCHICAL       = 0


class ELF_COMPLETION_FORMAT(Enum):
    Instruct = 0
    Chat = 1

    @classmethod
    def from_string(cls, format_string: str) -> 'ELF_COMPLETION_FORMAT':
        format_mapping = {
            "Instruct": cls.Instruct,
            "Chat": cls.Chat,
        }
        try:
            return format_mapping[format_string.upper()]
        except KeyError:
            raise ValueError(
                f"Invalid format string: {format_string}. "
                f"Must be one of {list(format_mapping.keys())}."
            )

    def __str__(self):
        return self.name