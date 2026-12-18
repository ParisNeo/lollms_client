# lollms_discussion/_mixin_utils.py
# UtilsMixin: branch management, pruning, context status,
#             image helpers, metadata, legacy artefact shims, serialisation.

import json
import re
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

from ascii_colors import ASCIIColors, trace_exception

from lollms_client.lollms_utilities import build_image_dicts
from lollms_client.lollms_artefact import ArtefactType, ArtefactVisibility, sanitize_artifact_filename
import ascii_colors as logging

# Create module-level loggers for easy access
logger = logging.getLogger(__name__)
discussion_logger = logging.getLogger("lollms_client.lollms_discussion._mixin_utils")

# Fixed estimate (tokens) charged per native tool call round-trip: the assistant
# `tool_calls` record plus the matching tool-role response message. The exact
# provider serialization is opaque, so this is a deliberate conservative floor
# used by `_estimate_native_tool_overhead`.
_NATIVE_TOOL_CALL_TOKENS = 48


def utc_now_iso() -> str:
    """Single source of truth for ISO-8601 UTC timestamps (seconds precision)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# Section headers emitted by ``LollmsArtefact.build_artefacts_context_zone()``.
# Used to split the monolithic artefacts zone into a workspace-tree portion and
# a file portion (tag reference + loaded [M]/[C] bodies) so the context status
# can attribute their token cost to distinct buckets.
_ARTEFACT_TREE_HEADER = "## Workspace Directory Tree Index"
_ARTEFACT_REFERENCE_HEADER = "## Artefact Tag Reference"
_ARTEFACT_FILE_HEADERS = (
    "## Partial File Signatures & Metadata [M]",
    "## Fully Loaded File Contents [C]",
)


def _split_artefacts_zone_for_status(zone_text: str) -> "tuple[str, str]":
    """Split an artefacts context zone into ``(tree_text, files_text)``.

    ``tree_text`` holds only the ``## Workspace Directory Tree Index`` block
    (the filesystem map). ``files_text`` holds everything else: the artefact
    tag reference plus any loaded ``[M]`` / ``[C]`` file bodies. Both are
    returned stripped; an empty string means the section was absent.
    """
    if not zone_text:
        return "", ""

    tree_start = zone_text.find(_ARTEFACT_TREE_HEADER)
    reference_start = zone_text.find(_ARTEFACT_REFERENCE_HEADER)

    if tree_start == -1:
        # Unknown layout (no tree header) — treat the whole zone as files.
        return "", zone_text.strip()

    tree_end = reference_start if reference_start != -1 else len(zone_text)
    tree_text = zone_text[tree_start:tree_end].strip()

    files_start = reference_start if reference_start != -1 else tree_end
    files_text = zone_text[files_start:].strip() if files_start < len(zone_text) else ""

    return tree_text, files_text

class UtilsMixin:
    """
    All utility methods: regenerate_branch, delete_branch, summarize_and_prune,
    memorize, get_context_status, image helpers, metadata helpers, legacy artefact shims,
    JSON serialisation / deserialisation, clone_without_messages, and fix_orphan_messages.
    """

    # ---- Branch Methods --------------------------------------------

    def regenerate_branch(self, branch_tip_id=None, **kwargs):
        self._rebuild_message_index()
        target_id = branch_tip_id if branch_tip_id is not None else self.active_branch_id
        if not target_id or target_id not in self._message_index:
            raise ValueError("Regeneration failed: Target message ID not found.")
        target_msg = self._message_index[target_id]
        if target_msg.sender_type == 'assistant':
            user_parent_id = target_msg.parent_id
            if user_parent_id is None or user_parent_id not in self._message_index:
                raise ValueError("Regeneration failed: No valid user parent.")
            user_msg_to_regenerate_from = self._message_index[user_parent_id]
            self.remove_message(target_id)
        elif target_msg.sender_type == 'user':
            user_msg_to_regenerate_from = target_msg
        else:
            raise ValueError(f"Unexpected sender type: '{target_msg.sender_type}'.")
        self.active_branch_id = user_msg_to_regenerate_from.id
        if self.lollmsClient and hasattr(self.lollmsClient, 'chat') and callable(self.lollmsClient.chat):
            try:
                import inspect
                sig = inspect.signature(self.lollmsClient.chat)
                if "discussion" in sig.parameters:
                    return self.lollmsClient.chat(self, user_message="", add_user_message=False,
                                                  branch_tip_id=user_msg_to_regenerate_from.id, **kwargs)
                else:
                    return self.lollmsClient.chat(user_message="", add_user_message=False,
                                                  branch_tip_id=user_msg_to_regenerate_from.id, **kwargs)
            except Exception:
                pass
        return self.chat(user_message="", add_user_message=False,
                         branch_tip_id=user_msg_to_regenerate_from.id, **kwargs)

    def delete_branch(self, message_id: str):
        return self.prune_branch(message_id)

    def _sanitize_for_user_view(self, content: str) -> str:
        """
        Sanitizes assistant message content for User/Database view.
        Removes functional tags and processing blocks, leaving only the final conversational text.
        """
        content = re.sub(r'<processing[^>]*>.*?</processing>', '', content, flags=re.DOTALL | re.IGNORECASE)
        return content.strip()

    def _apply_three_view_protocol(self, msg, raw_content: str, distance_from_end: int = 0) -> str:
        """
        Applies the Three-View Protocol to LLM context export.

        1. Recent Assistant Messages (Original View): Preserves functional XML tags
           (<artifact>, <tool>, <note>, <skill>) for KV-cache alignment and positive
           tag-emission demonstration, while scrubbing system execution logs.
        2. Older Assistant Messages (Reduced View): Replaces functional tags with opaque placeholders.
        3. User Messages: Always preserved verbatim.

        ANTI-MIMICRY INVARIANT: <processing> blocks and <!-- status:... --> comments
        are system-generated execution logs. They are NEVER part of the model's
        intended output and are therefore scrubbed from EVERY assistant message,
        including the most recent one. Allowing them into context teaches the
        model (by in-context demonstration) to emit them itself, which trips the
        anti-mimicry halt guard in _StreamState.feed() and produces empty responses.
        """
        from ._context_sanitizer import (
            sanitize_context_for_llm,
            scrub_processing_and_status_blocks,
        )

        if msg.sender_type != 'assistant':
            return raw_content

        if distance_from_end == 0:
            # C1: KV-Cache Preservation. Keep functional tags verbatim, but strip
            # system execution logs (<processing>, status comments, rendering anchors).
            return scrub_processing_and_status_blocks(raw_content)

        # C2 & C3: Context Diet & Anti-Mimicry. Sanitize older messages.
        return sanitize_context_for_llm(raw_content)

    def summarize_and_prune(self, max_tokens=None, preserve_last_n=4, force_technical=False):
        """
        Generates a persistent technical synopsis and prunes the context.
        If force_technical=True, it generates a state-based synopsis instead of a prose summary.
        """
        branch_tip_id = self.active_branch_id
        if not branch_tip_id:
            return

        branch = self.get_branch(branch_tip_id)

        import hashlib
        fingerprint = hashlib.sha256("".join([f"{m.id}:{hash(m.content)}" for m in branch]).encode()).hexdigest()

        meta = dict(self.metadata or {})
        if not force_technical and max_tokens:
            current_text = self.export("lollms_text", branch_tip_id, 999999)
            if self.lollmsClient.count_tokens(current_text) <= max_tokens:
                return

        if meta.get("last_synopsis_fingerprint") == fingerprint and self.pruning_summary:
            return 

        if len(branch) <= preserve_last_n and not force_technical:
            return

        to_sum = branch[:-preserve_last_n] if not force_technical else branch
        text_to_sum = "\n\n".join(f"{m.sender}: {m.content}" for m in to_sum)

        prompt = (
            "You are a Technical State Auditor. Generate a 'Project State Synopsis'.\n"
            "1. List all technical decisions made.\n"
            "2. Identify the current goal and any constraints.\n"
            "3. Summarize the state of any code or document logic discussed.\n"
            "4. IGNORE all natural language greetings or prose logs.\n"
            "Return a dense, technical block. DO NOT use conversational filler.\n\n"
            f"--- LOGS ---\n{text_to_sum}\n--- SYNOPSIS:"
        )

        try:
            synopsis = self.lollmsClient.generate_text(prompt, n_predict=1024, temperature=0.1)
            self.pruning_summary = synopsis.strip()
            self.pruning_point_id = branch[-preserve_last_n].id if not force_technical else branch[-1].id
            meta["last_synopsis_fingerprint"] = fingerprint
            self.metadata = meta
            self.touch()
            ASCIIColors.success("[Tenacious Memory] Persistent Technical Synopsis updated.")
        except Exception as e:
            trace_exception(e)

    def memorize(self, branch_tip_id=None):
        try:
            ctx = self.export("markdown", branch_tip_id=branch_tip_id)
            if not ctx.strip():
                return None
            
            prompt = (
                "Extract technical content (equations, code, solutions) for future reference "
                "from the following conversation:\n\n" + ctx
            )
            response = self.lollmsClient.generate_text(
                prompt,
                system_prompt="Extract detailed technical content. Return JSON only.",
                temperature=0.1
            )
            if not response or not isinstance(response, str):
                return None
            
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            entry = f"--- Memory entry from {timestamp} ---\n{response.strip()}"
            if self.memory:
                self.memory = self.memory.rstrip() + "\n\n" + entry
            else:
                self.memory = entry
            
            self.touch()
            return response
        except Exception as e:
            trace_exception(e)
            return None

    def count_discussion_tokens(self, branch_tip_id=None) -> int:
        status = self.get_context_status(branch_tip_id)
        return status["current_tokens"]

    def _resolve_model_name_for_profile(self, model_profile_name: Optional[str]) -> Optional[str]:
        """
        Resolves a model-profile NAME to the concrete model name backing it.

        Model profiles are declared on ``LollmsClient`` under
        ``llm_model_profiles_registry`` (``{alias: LollmsModelProfile}``). Each
        profile carries a ``model_name`` (and a ``forced_context_size`` when the
        host pinned one). We accept either a profile alias or a raw model name:
        an alias is looked up in the registry, a raw model name is passed through
        untouched so ``client.get_ctx_size(model_name)`` can still resolve it.
        """
        if not model_profile_name:
            return None

        client = getattr(self, "lollmsClient", None)
        registry = getattr(client, "llm_model_profiles_registry", None) if client else None
        if isinstance(registry, dict):
            profile = registry.get(model_profile_name)
            if profile is not None:
                model_name = getattr(profile, "model_name", None)
                if model_name:
                    return model_name
        # Not a known alias — treat the value as a literal model name.
        return model_profile_name

    def _resolve_max_context_size(self, model_profile_name: Optional[str] = None) -> int:
        """
        Resolves the model's real context window, even before the first
        generation has run.

        ``self.max_context_size`` is supplied by the host and stays ``None``
        until the host (or a generation) explicitly sets it. Before the first
        generation, ``get_context_status`` must still report the model's true
        window rather than a blind 8192 fallback — otherwise the client UI
        misreports usage (e.g. "5% of 8192" for a 128k-token model).

        ``model_profile_name`` (optional) overrides the resolution to compute
        the window of a SPECIFIC model profile instead of the active one. The
        profile alias is resolved to its concrete ``model_name`` and forwarded
        to the binding probe; an explicit profile never mutates
        ``self.max_context_size`` (that cached value tracks the active model).

        Resolution order (first positive value wins):
          1. A profile-declared ``forced_context_size`` (explicit override).
          2. The host-provided ``self.max_context_size`` (only when no profile
             override was requested).
          3. The binding's ``_get_ctx_size(model_name)`` / ``get_ctx_size(model_name)``.
          4. ``self.lollmsClient.default_ctx_size``.
          5. A conservative 8192 fallback.

        A successfully-resolved value is cached onto ``self.max_context_size``
        only for the ACTIVE model (no explicit profile), so subsequent calls are
        O(1) and the value stays stable after generation begins.
        """
        client = getattr(self, "lollmsClient", None)
        target_model_name = self._resolve_model_name_for_profile(model_profile_name)

        # Layer 1: an explicit profile may pin its own forced context size.
        if model_profile_name:
            registry = getattr(client, "llm_model_profiles_registry", None) if client else None
            if isinstance(registry, dict):
                profile = registry.get(model_profile_name)
                forced = getattr(profile, "forced_context_size", None) if profile else None
                if isinstance(forced, int) and forced > 0:
                    return forced

        # Layer 2: host-provided window (only relevant for the active model).
        if not model_profile_name:
            provided = getattr(self, "max_context_size", None)
            if isinstance(provided, int) and provided > 0:
                return provided

        # Layer 3: binding probe, forwarding the resolved model name when known.
        resolved: Optional[int] = None
        if client is not None:
            for probe_name in ("get_ctx_size", "_get_ctx_size"):
                probe = getattr(client, probe_name, None)
                if not callable(probe):
                    continue
                try:
                    candidate = probe(target_model_name) if target_model_name else probe()
                except TypeError:
                    try:
                        candidate = probe()
                    except Exception:
                        continue
                except Exception:
                    continue
                if isinstance(candidate, int) and candidate > 0:
                    resolved = candidate
                    break
            if resolved is None:
                default_ctx = getattr(client, "default_ctx_size", None)
                if isinstance(default_ctx, int) and default_ctx > 0:
                    resolved = default_ctx

        if resolved is None:
            resolved = 8192

        # Cache only the ACTIVE model's window so it stays consistent post-generation.
        if not model_profile_name:
            try:
                self.max_context_size = resolved
            except Exception:
                pass
        return resolved

    def _image_tokens_for(self, img_data: Any) -> int:
        """
        Best-effort image token estimate.

        Uses the binding's ``count_image_tokens`` when available; otherwise falls
        back to a conservative heuristic based on base64 payload length so that
        image usage is never silently dropped from the context composition.
        """
        if not img_data:
            return 0
        client = self.lollmsClient
        counter = getattr(client, "count_image_tokens", None) if client else None
        if callable(counter):
            try:
                val = counter(img_data)
                if isinstance(val, (int, float)) and val >= 0:
                    return int(val)
            except Exception:
                pass
        try:
            if isinstance(img_data, dict):
                raw = img_data.get("data") or img_data.get("base64") or ""
            else:
                raw = img_data
            if isinstance(raw, str) and raw:
                # ~1 vision token per 750 base64 chars (conservative tile proxy).
                return max(1, len(raw) // 750)
        except Exception:
            pass
        return 0

    def _collect_personality_prompt_zones(self, personality) -> Dict[str, str]:
        """
        Mirrors the base system-prompt assembly performed by ``chat()`` when a
        ``personality`` is active, so a *fresh* discussion can report the real
        prompt composition instead of an (almost) empty system zone.

        Returns a mapping of zone name -> text that the personality contributes
        BEFORE the discussion's own turn-level feature builders run. This is a
        pure, read-only probe: nothing is cached, mutated, or committed.
        """
        zones: Dict[str, str] = {}
        if personality is None:
            return zones

        # Base persona instructions (what chat() seeds sys_prompt with).
        persona_prompt = getattr(personality, "system_prompt", None) or ""
        if persona_prompt.strip():
            zones["personality_system_prompt"] = persona_prompt

        # Progressive skill enhancement block (visible/loadable/searchable tiers).
        skills_manager = getattr(personality, "skills_manager", None)
        if skills_manager is not None:
            try:
                skills_ctx = skills_manager.build_context()
            except Exception:
                skills_ctx = ""
            if skills_ctx and skills_ctx.strip():
                zones["personality_skills"] = skills_ctx

        # Tool registry prompt (handbag tools / explicit allowlist). Only the
        # tool-calling grammar block is included, matching the worker persona
        # (the Orchestrator tier injects no tool syntax at all).
        tool_specs_fn = getattr(personality, "tool_specs", None)
        if callable(tool_specs_fn):
            try:
                specs = tool_specs_fn()
            except Exception:
                specs = None
            if isinstance(specs, dict) and specs:
                try:
                    tool_prompt = self._build_tool_prompt(specs, orchestrator_persona=False)
                except Exception:
                    tool_prompt = ""
                if tool_prompt and tool_prompt.strip():
                    zones["personality_tools"] = tool_prompt

        return zones

    def _estimate_native_tool_overhead(self, native_tools_schema: Optional[List[Dict[str, Any]]] = None) -> int:
        """
        Best-effort token estimate for the *native tool-calling protocol* overhead.

        With provider-level tool calling the tool JSON schema itself is sent to
        the model (outside the prompt text we control), and the model emits
        structured tool-call objects that are echoed back into the next request
        as assistant tool_call records plus matching tool result messages. We do
        NOT control how the provider frames that — so we take an explicit,
        documented guess:

          • Schema overhead: the JSON-encoded tool definitions the binding
            forwards. Measured here when a schema is supplied; otherwise 0 (the
            caller had no schema in scope).

          • Protocol framing overhead: a per-tool constant covering the
            provider's wrapper keys (``"type":"function"``, ``"function":{...}``,
            name/description/parameters scaffolding) that are NOT part of the
            user-visible schema string we can measure. Charged per tool.

          • Round-trip assistant/tool scaffolding: once the model starts calling
            tools, every completed call adds an assistant ``tool_calls`` record
            and a tool-role response message. Each is charged a fixed estimate
            (``_NATIVE_TOOL_CALL_TOKENS``) — the exact serialization is
            provider-owned, so this is deliberately conservative.

        This estimate is ADDITIVE to the prompt-composition breakdown: it
        represents context that will exist at generation time but is not part of
        the assembled system/history text. Hosts use it to avoid under-reporting
        usage on tool-heavy native-tool sessions.

        Returns an int token count (>= 0). Never raises.
        """
        schema = native_tools_schema or []
        if not schema:
            return 0
        try:
            import json as _json
            schema_text = _json.dumps(schema, ensure_ascii=False)
        except Exception:
            schema_text = str(schema)

        try:
            tokenizer = self.lollmsClient.count_tokens
            schema_tokens = int(tokenizer(schema_text)) if schema_text else 0
        except Exception:
            schema_tokens = max(1, len(schema_text) // 4) if schema_text else 0

        # Per-tool protocol framing constant (provider wrapper keys + grammar).
        per_tool_framing = 24
        n_tools = len(schema)
        framing_tokens = per_tool_framing * n_tools

        # Round-trip scaffolding: assistant tool_calls + tool result messages.
        # We cannot know how many calls a model will make, so we charge a single
        # representative round-trip per available tool as a conservative floor.
        call_tokens = _NATIVE_TOOL_CALL_TOKENS * n_tools

        return schema_tokens + framing_tokens + call_tokens

    def get_context_status(self, branch_tip_id=None, model: Optional[str] = None, personality: Optional[Any] = None, native_tools_schema: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Provides a detailed breakdown of token usage across all context zones.
        Optimized with persistent, change-invalidated caching to prevent network floods.

        Parameters
        ----------
        branch_tip_id : optional
            Branch tip to measure. Defaults to ``self.active_branch_id``. The
            ``message_history`` zone is rendered from this branch only.
        model : optional
            A model-profile alias (or raw model name) whose context window
            should be used for the ``max_tokens`` / ``percent`` computation.
            When omitted, the active model is used. This lets a host preview
            usage for another backend WITHOUT switching the active model.
            It also becomes the ``model`` value in the returned dict.
        personality : optional
            When supplied, the report mirrors what ``chat()`` would actually
            assemble for that persona — its base system prompt, skills context,
            and tool grammar — so a FRESH discussion (no messages yet) shows an
            accurate composition instead of a near-empty system zone.
            Personality-derived zones are computed read-only and are NEVER
            written into the persisted ``_token_cache`` (they are per-call).
        native_tools_schema : optional
            The native tool JSON schema the provider would receive. When given,
            a documented estimate of the *native tool-calling protocol* overhead
            (schema + framing + call round-trips, which live OUTSIDE our prompt
            text) is charged to the ``tool_protocol`` zone and the ``tools``
            bucket.

        Return value
        ------------
        A ``dict`` with the following top-level keys:

        ``model`` : str | None
            The model name the report was computed for (the ``model`` argument,
            else ``self.lollmsClient.model_name``). Purely informative; it does
            NOT switch the active model.

        ``max_tokens`` : int
            The context window size (in tokens) resolved for ``model``. Sourced
            from the model-profile/context-size registry; used as the
            denominator of ``percent``.

        ``current_tokens`` : int
            The TOTAL number of tokens the assembled context currently occupies.
            Computed as the SUM of every top-level zone's ``tokens`` (see
            ``zones``), so any negative zone (``compression_savings``) reduces
            it. This is the headline number a UI shows as "used / max".

        ``percent`` : float
            ``current_tokens / max_tokens * 100`` rounded to 2 decimals (0.0
            when ``max_tokens`` is 0). Convenience for progress bars / thresholds.

        ``zones`` : dict[str, dict]
            The **additive** per-zone attribution. Each zone is a dict with:
              * ``tokens`` (int) — the zone's token contribution. Zones are
                mutually exclusive for total-summing purposes: ``current_tokens``
                is their plain sum. A zone is present only when it is non-empty
                (or, for estimate-only zones, when the estimate > 0).
            Possible zone keys:
              * ``system_context`` — everything the system prompt block contains:
                the discussion's own system prompt + the full data zone (memory,
                user/discussion/personality data zones, active artefacts) + the
                active-memories block + pruning summary + the per-call personality
                prompt overlay. Its dict ALSO carries a nested ``breakdown``
                (``zone_breakdown``) that separates that content into sub-entries
                (see "system_context.breakdown" below).
              * ``workspace_tree`` — *only* the "## Workspace Directory Tree
                Index" portion of the artefacts zone (the filesystem map). Measured
                separately so the tree cost is visible; it is NOT re-added on top
                of ``system_context`` — this key is the tree slice already counted
                inside it (see caveat in the note below).
              * ``artefact_files`` — the tokens of the loaded artefact bodies
                (``[C]`` fully-loaded / ``[S]`` single-round text) plus their
                per-type rollup in ``types`` (``{artefact_type: {tokens, count}}``).
              * ``message_history`` — the conversation rendered along the active
                branch (respecting the pruning cutoff). Its dict carries a nested
                ``breakdown`` = ``{text_tokens, image_tokens, message_count}``.
              * ``discussion_images`` — discussion-level (non-message) images
                attached to the discussion; dict = ``{tokens, count}``.
              * ``tool_protocol`` — ESTIMATE of native tool-calling overhead
                (provider-side schema + framing + call round-trips) when
                ``native_tools_schema`` was supplied; dict =
                ``{tokens, breakdown:{tool_count, note}}``.
              * ``compression_savings`` — NEGATIVE ``tokens`` = context reclaimed
                by an active, still-valid compression fold. Because totals are
                a plain sum, this subtracts the saving from ``current_tokens``.

        ``breakdown`` : dict[str, int]
            The **human-facing consolidated categories** (a different lens over
            the same content as ``zones``; do NOT add it to ``zones`` or you
            double-count). Always present, with these keys:
              * ``system_prompt`` — tokens of the discussion's own system prompt;
                falls back to the personality base prompt when the discussion
                has none.
              * ``skills`` — tokens of SKILL-type artefacts + personality skills
                context.
              * ``tools`` — tokens of TOOL-type artefacts + personality tool
                grammar + the native ``tool_protocol`` estimate.
              * ``files`` — tokens of all NON-skill, NON-tool artefact bodies
                (file/code/document/note/image/presentation/...). The workspace
                TREE is NOT included here (it is billed under ``workspace_tree``).
              * ``workspace_tree`` — the filesystem-map token cost (the tree part
                of the artefacts zone).
              * ``history`` — TEXT tokens of the rendered message history
                (excludes message image tokens).
              * ``images`` — image tokens from BOTH discussion-level images and
                per-message images.
              * ``native_tool_overhead`` — the raw native tool-calling estimate
                (also rolled into ``tools``).
              * ``compression_savings`` — tokens reclaimed by an active fold
                (reported as a positive saving here).
              * ``memory`` — tokens of the memory zone + working/deep memory +
                the pruning-summary/compression synopsis.
              * ``data_zones`` — tokens of the user/discussion/personality data
                zones + the scratchpad.

        ``images`` : dict
            An additive top-level image summary so a UI can surface image usage
            without parsing zone sub-dicts:
              * ``discussion_images`` = ``{count, tokens}``
              * ``message_images`` = ``{count, tokens}``
              * ``total_images`` = discussion + message image count
              * ``total_image_tokens`` = discussion + message image tokens
            These tokens are also included in ``zones`` (as
            ``discussion_images`` and inside ``message_history``) — do NOT add
            this summary on top of ``current_tokens``.

        ``system_context.breakdown`` (nested)
        ------------------------------------
        ``zones["system_context"]["breakdown"]`` is a dict of sub-entries, each
        ``{"tokens": int}`` (some carry extra fields), describing what composes
        the system block. Present only for non-empty parts:
              * ``system_prompt`` — the discussion's own system prompt.
              * ``memory`` — the discussion ``memory`` field.
              * ``user_data_zone`` / ``discussion_data_zone`` /
                ``personality_data_zone`` / ``scratchpad`` — each data zone.
              * ``pruning_summary`` — the "Conversation Summary" folding block.
              * ``working_memory`` / ``deep_memory`` — memory-manager zones.
              * ``personality_system_prompt`` / ``personality_skills`` /
                ``personality_tools`` — per-call personality overlay parts.
              * ``workspace_tree`` — the filesystem-map slice (mirrors the
                top-level value).
              * ``artefact_files`` — loaded artefact-body tokens; carries a
                ``types`` rollup ``{artefact_type: {tokens, count}}``.

        Notes
        -----
        * ``current_tokens`` is the plain SUM of ``zones[*]["tokens"]``. New
          sub-attribution MUST be written into a zone's nested ``breakdown``
          (e.g. ``system_context.breakdown``), NEVER as a second top-level zone
          that repeats content already inside ``system_context`` — doing so
          would double-count the total.
        * ``zones`` and ``breakdown`` are two views of the SAME content; sum
          only ONE of them for an authoritative total (``current_tokens`` uses
          ``zones``).
        * ``workspace_tree`` / ``artefact_files`` are exposed as top-level zones
          only to make the tree/files split visible; they are sub-slices of the
          already-counted ``system_context`` and are therefore excluded from the
          naive ``sum(zones)`` total via the note in the code (see implementation
          comment) — ``current_tokens`` reflects the true, non-double-counted
          usage.
        * Personality overlay tokens are per-call projections and are NEVER
          persisted into the discussion's ``_token_cache``.
        """
        import hashlib
        max_ctx = self._resolve_max_context_size(model_profile_name=model)

        result = {
            "max_tokens": max_ctx,
            "current_tokens": 0,
            "percent": 0.0,
            "model": model or getattr(self.lollmsClient, "model_name", None),
            "zones": {},
            "breakdown": {},
        }
        tokenizer = self.lollmsClient.count_tokens
        # Accumulators for the human-facing category breakdown.
        breakdown = {
            "system_prompt": 0,
            "skills": 0,
            "tools": 0,
            "images": 0,
            "workspace_tree": 0,
            "files": 0,
            "history": 0,
            # Native-tool-calling protocol overhead (schema + framing + call
            # round-trips) the provider adds outside our prompt text.
            "native_tool_overhead": 0,
            # Net tokens reclaimed by an applied context compression (reported
            # as a POSITIVE saving and subtracted from the effective total).
            "compression_savings": 0,
        }

        def _tokenize(text: str) -> int:
            if not text:
                return 0
            try:
                return int(tokenizer(text))
            except Exception:
                return max(1, len(text) // 4)
        
        meta = dict(self.metadata or {})
        token_cache = meta.setdefault("_token_cache", {})
        cache_dirty = False

        def _get_cached_tokens(text_block: str, category_key: str) -> int:
            nonlocal cache_dirty
            if not text_block:
                return 0
            h = hashlib.md5(text_block.encode('utf-8', errors='ignore')).hexdigest()
            cache_entry = token_cache.get(category_key, {})
            if cache_entry.get("hash") == h:
                return cache_entry["tokens"]
            
            count = tokenizer(text_block)
            token_cache[category_key] = {"hash": h, "tokens": count}
            cache_dirty = True
            return count

        system_prompt_text = (self._system_prompt or "").strip()
        pruning_block = ""
        if self.pruning_summary and self.pruning_point_id:
            pruning_block = f"--- Conversation Summary ---\n{self.pruning_summary.strip()}"
        
        zone_breakdown = {}
        zone_map = [
            ("system_prompt", system_prompt_text),
            ("memory", (self.memory or "")),
            ("user_data_zone", (self.user_data_zone or "")),
            ("discussion_data_zone", (self.discussion_data_zone or "")),
            ("personality_data_zone", (self.personality_data_zone or "")),
            ("scratchpad", (getattr(self, "scratchpad", "") or "")),
            ("pruning_summary", (pruning_block or ""))
        ]

        for key, text_val in zone_map:
            val = (text_val or "").strip()
            if val:
                zone_breakdown[key] = {"tokens": _get_cached_tokens(val, f"zone_{key}")}

        # ── Optional personality prompt overlay (READ-ONLY, per-call) ──
        # In a FRESH discussion the persisted zones are almost empty, yet chat()
        # would still assemble a substantial prompt from the active personality
        # (base system prompt + skills context + tool grammar). When a
        # ``personality`` is supplied we mirror that composition here so the
        # audit reflects what the model will actually be sent. These tokens are
        # computed directly (never via ``_get_cached_tokens``) so they never
        # pollute the persisted ``_token_cache``; they are per-call projections.
        personality_zones = self._collect_personality_prompt_zones(personality)
        personality_prompt_tokens = 0
        personality_skills_tokens = 0
        personality_tools_tokens = 0
        for pz_key, pz_text in personality_zones.items():
            pz_tokens = _tokenize(pz_text)
            zone_breakdown[pz_key] = {"tokens": pz_tokens}
            if pz_key == "personality_system_prompt":
                personality_prompt_tokens += pz_tokens
            elif pz_key == "personality_skills":
                personality_skills_tokens += pz_tokens
            elif pz_key == "personality_tools":
                personality_tools_tokens += pz_tokens

        # The system prompt is the model's own persona/instructions block; the
        # rest of the data zones are reported independently below. A personality
        # override contributes its base prompt ONLY when the discussion has no
        # own system prompt (chat() always prefers an explicit discussion prompt).
        breakdown["system_prompt"] = zone_breakdown.get("system_prompt", {}).get("tokens", 0)
        if not system_prompt_text and personality_prompt_tokens:
            breakdown["system_prompt"] = personality_prompt_tokens
        breakdown["skills"] += personality_skills_tokens
        breakdown["tools"] += personality_tools_tokens

        _mm = getattr(self, "memory_manager", None)
        if _mm:
            working_txt = _mm.build_working_zone(token_counter=tokenizer)
            deep_txt = _mm.build_handles_zone(token_counter=tokenizer)
            if working_txt: 
                zone_breakdown["working_memory"] = {"tokens": _get_cached_tokens(working_txt, "working_mem")}
            if deep_txt: 
                zone_breakdown["deep_memory"] = {"tokens": _get_cached_tokens(deep_txt, "deep_mem_handles")}

        # Bill ONLY artefacts whose body is actually rendered in the data zone.
        #
        # ``is_loaded`` (from ``list_artefacts``) is the single source of truth:
        # it is True iff the ``--- Document: {title} v{version} ---`` marker for
        # that artefact is present in ``discussion_data_zone``. Counting by raw
        # ``visibility`` was wrong: a ``visibility="full"`` artefact whose body
        # has been unloaded (``is_loaded=False``) still reported its full token
        # cost, so the UI billed "files" for payloads no longer in context —
        # the "0 loaded but 158k file tokens" bug.
        # Bill ONLY artefacts whose body is ACTUALLY rendered in the context
        # zone. Two independent gates decide that (mirror them exactly here):
        #   1. ``active`` — a deactivated artefact (active=False) has no body in
        #      context regardless of its ``visibility`` (see
        #      ``build_artefacts_context_zone``).
        #   2. ``visibility in (FULL, SINGLE_ROUND)`` — only these surface a full
        #      body; METADATA shows signatures only, tree tiers show none.
        # The previous marker-in-``discussion_data_zone`` check was unreliable:
        # the body zone is built LIVE from ``visibility``/``active`` and is not
        # necessarily persisted in ``discussion_data_zone``, so that probe read
        # 0 loaded while the live zone billed ~159k tokens.
        try:
            all_raw_artefacts = self.artefacts._get_all_raw()
        except Exception:
            all_raw_artefacts = []
        visible_artefacts = []
        for a in all_raw_artefacts:
            # CONTEXT_TOKEN_REPORTING: only bill artefacts whose BODY is
            # actually mounted into the prompt as a ``[C]`` block. Mirror
            # the exact mount predicate used by
            # ``build_artefacts_context_zone``: the artefact must be
            # ``active``/loaded AND its visibility tier must carry the full
            # body (FULL or SINGLE_ROUND). Inactive artefacts and non-FULL
            # tiers (TREE_ONLY, METADATA, REFERENCE, ...) still show up in
            # the workspace listing, but contribute 0 tokens here.
            if not a.get("active", True):
                continue
            # Default MUST be HIDDEN (mirrors build_artefacts_context_zone).
            # Persisted records frequently omit the key; defaulting to FULL billed
            # every workspace file even though none was mounted as [C].
            if a.get("visibility", ArtefactVisibility.HIDDEN) not in (
                ArtefactVisibility.FULL, ArtefactVisibility.SINGLE_ROUND
            ):
                continue
            # Also exclude the same ignored paths / image pseudo-entries the
            # renderer skips, so the report matches [C] blocks 1:1.
            if a.get("title", "").endswith("::images"):
                continue
            if not a.get("title"):
                continue
            visible_artefacts.append(a)

        active_artefacts_by_type = {}
        total_art_tokens = 0

        for art in visible_artefacts:
            atype = art.get('type', 'document')


            # Resolve the artefact's TEXT the same way the context zone does:
            # disk-backed artefacts read from disk, in-memory ones carry
            # ``content``, and binary content is represented by its ``.lam``
            # schema. Only TREE/METADATA-only artefacts have no body text.
            if art.get("content_source") == "disk":
                content = (self.artefacts._read_content_from_disk(art) or "").strip()
            else:
                content = (art.get("content") or "").strip()
            if not content:
                content = (self.artefacts._read_content_from_disk(art) or "").strip()
            if not content and not art.get('url'):
                continue

            art_tokens = art.get("token_count")
            if art_tokens is None:
                lang = art.get('language') or ''
                header = f"###[{atype.capitalize()}] {art['title']} (v{art['version']})\n"
                fence = f"```{lang}\n{content}\n```" if content else ""
                art_block = header + fence
                art_tokens = _get_cached_tokens(art_block, f"art_{art['title']}_v{art.get('version', 1)}")
                art["token_count"] = art_tokens
                cache_dirty = True

            if atype not in active_artefacts_by_type:
                active_artefacts_by_type[atype] = {"tokens": 0, "count": 0}

            active_artefacts_by_type[atype]["tokens"] += art_tokens
            active_artefacts_by_type[atype]["count"] += 1
            total_art_tokens += art_tokens

        # Split the artefacts zone into its workspace-tree portion and its file
        # portion (tag reference + loaded [M]/[C] bodies) so the decomposition
        # can surface the FILESYSTEM MAP separately from the file payloads.
        # Both sub-entries live INSIDE zone_breakdown (under system_context),
        # so they never inflate the top-level additive zone total.
        try:
            artefacts_zone = self.artefacts.build_artefacts_context_zone()
        except Exception:
            artefacts_zone = ""
        tree_text, files_zone_text = _split_artefacts_zone_for_status(artefacts_zone or "")
        tree_tokens = _tokenize(tree_text)
        if tree_tokens > 0:
            # Sub-attribution INSIDE system_context.breakdown — the tree is part
            # of the system block, so it must never become its own top-level zone
            # (that would double-count against system_context in current_tokens).
            zone_breakdown["workspace_tree"] = {"tokens": tree_tokens}
            breakdown["workspace_tree"] = tree_tokens
        if total_art_tokens > 0:
            zone_breakdown["artefact_files"] = {
                "tokens": total_art_tokens,
                "types": active_artefacts_by_type,
            }

        # Attribute artefact tokens to the human-facing categories. Skills and
        # tools are their own buckets; every other artefact type (file, code,
        # document, note, image, presentation, ...) counts as "files".
        breakdown["skills"] = active_artefacts_by_type.get(ArtefactType.SKILL, {}).get("tokens", 0)
        breakdown["tools"] = active_artefacts_by_type.get(ArtefactType.TOOL, {}).get("tokens", 0)
        non_skill_tool_tokens = sum(
            info.get("tokens", 0)
            for atype, info in active_artefacts_by_type.items()
            if atype not in (ArtefactType.SKILL, ArtefactType.TOOL)
        )
        breakdown["files"] += non_skill_tool_tokens

        full_data_zone = self.get_full_data_zone()

        mem_block = ""
        _mm = getattr(self, "memory_manager", None)
        if _mm:
            mem_block = self._build_memory_context_block(_mm, token_counter=tokenizer)

        full_sys_content = f"{system_prompt_text}\n\n{full_data_zone}".strip()
        if mem_block:
            full_sys_content += "\n\n=== ACTIVE MEMORIES ===\n" + mem_block
        if pruning_block:
            full_sys_content += "\n\n" + pruning_block

        # When a personality overlay supplied a base prompt/skills/tools block,
        # fold it into the reported system context so the zone total reflects
        # the real assembled prompt. The overlay text is appended as a per-call
        # projection (NOT cached), so the cached value is the discussion-only
        # baseline and the overlay tokens are added on top.
        personality_overlay_tokens = (
            personality_prompt_tokens
            + personality_skills_tokens
            + personality_tools_tokens
        )

        sys_block_formatted = f"!@>system:\n{full_sys_content}\n"

        sys_tokens = _get_cached_tokens(sys_block_formatted, "full_system_context")
        sys_tokens += personality_overlay_tokens
        result["zones"]["system_context"] = {
            "tokens": sys_tokens,
            "breakdown": zone_breakdown
        }

        branch_tip_id = branch_tip_id or self.active_branch_id
        history_tokens = 0
        history_breakdown = {"text_tokens": 0, "image_tokens": 0, "message_count": 0}
        
        if branch_tip_id:
            branch = self.get_branch(branch_tip_id)
            msgs_to_render = branch
            if self.pruning_summary and self.pruning_point_id:
                pi = next((i for i, m in enumerate(branch) if m.id == self.pruning_point_id), -1)
                if pi != -1:
                    msgs_to_render = branch[pi:]
            
            history_breakdown["message_count"] = len(msgs_to_render)
            
            for msg in msgs_to_render:
                sender_clean = msg.sender.replace(':', '').replace('!@>', '')
                content = msg.content.strip()
                
                active_imgs = msg.get_active_images()
                img_count = len(active_imgs)
                img_toks = 0
                if img_count > 0:
                    img_toks = sum(self._image_tokens_for(img_data) for img_data in active_imgs)
                    history_breakdown["image_tokens"] += img_toks
                    content += f"\n({img_count} image(s) attached)"
                
                msg_text = f"!@>{sender_clean}:\n{content}\n"
                
                # The annotation is appended to `content` above when images are
                # present, so `msg_text` already includes it. The cached
                # `msg.tokens` value, however, is the TEXT-ONLY count (computed
                # without the annotation) so it stays stable across image
                # toggles. We therefore always add the annotation delta when
                # images are present, regardless of whether `msg.tokens` was
                # cached or freshly computed.
                annotation = f"\n({img_count} image(s) attached)" if img_count > 0 else ""
                annotation_toks = tokenizer(annotation) if annotation else 0

                if getattr(msg, "tokens", None) is not None and msg.tokens > 0:
                    msg_toks = msg.tokens + annotation_toks
                else:
                    # Persist text-only count so it stays stable across image toggles.
                    text_only = f"!@>{sender_clean}:\n{msg.content}\n"
                    msg.tokens = tokenizer(text_only)
                    msg_toks = msg.tokens + annotation_toks
                    cache_dirty = True
                
                history_breakdown["text_tokens"] += msg_toks
            
            history_tokens = history_breakdown["text_tokens"] + history_breakdown["image_tokens"]
            result["zones"]["message_history"] = {
                "tokens": history_tokens,
                "breakdown": history_breakdown
            }
            breakdown["history"] = history_breakdown["text_tokens"]
            breakdown["images"] += history_breakdown["image_tokens"]

        disc_imgs = self.get_discussion_images()
        active_disc_imgs = [i for i in disc_imgs if i.get('active', True)]
        disc_img_tokens = 0
        if active_disc_imgs:
            disc_img_tokens = sum(self._image_tokens_for(i['data']) for i in active_disc_imgs)
            result["zones"]["discussion_images"] = {
                "tokens": disc_img_tokens,
                "count": len(active_disc_imgs)
            }
            breakdown["images"] += disc_img_tokens

        # Additive top-level image summary so any UI can surface image usage
        # without parsing zone sub-dicts.
        msg_img_tokens = history_breakdown.get("image_tokens", 0)
        msg_img_count = 0
        if branch_tip_id:
            for _m in msgs_to_render:
                msg_img_count += len(_m.get_active_images())
        result["images"] = {
            "discussion_images": {
                "count": len(active_disc_imgs),
                "tokens": disc_img_tokens,
            },
            "message_images": {
                "count": msg_img_count,
                "tokens": msg_img_tokens,
            },
            "total_images": len(active_disc_imgs) + msg_img_count,
            "total_image_tokens": disc_img_tokens + msg_img_tokens,
        }

        # Memory blocks are not part of the system_prompt / files buckets above;
        # surface them through the breakdown so the categories stay exhaustive.
        memory_tokens = (
            zone_breakdown.get("memory", {}).get("tokens", 0)
            + zone_breakdown.get("working_memory", {}).get("tokens", 0)
            + zone_breakdown.get("deep_memory", {}).get("tokens", 0)
            + zone_breakdown.get("pruning_summary", {}).get("tokens", 0)
        )

        # ── Native tool-calling protocol overhead (BEST-EFFORT GUESS) ──
        # The tool JSON schema and the assistant/tool round-trip records are
        # framed by the provider, outside the prompt text this method measures.
        # We charge a documented estimate so a native-tool session does not
        # under-report its true usage. Added as its own breakdown bucket AND
        # surfaced as a dedicated ``tool_protocol`` zone so it contributes to
        # the total (and therefore the percent / compression threshold check).
        native_tool_overhead = self._estimate_native_tool_overhead(native_tools_schema)
        breakdown["native_tool_overhead"] = native_tool_overhead
        # Roll the native protocol cost into the human-facing ``tools`` bucket so
        # a UI that buckets strictly by ``breakdown`` accounts for Tier A cost
        # too (artefact-tool tokens were already added to this bucket earlier).
        breakdown["tools"] += native_tool_overhead
        if native_tool_overhead > 0:
            result["zones"]["tool_protocol"] = {
                "tokens": native_tool_overhead,
                "breakdown": {
                    "tool_count": len(native_tools_schema or []),
                    "note": "native tool-calling schema + call round-trip estimate",
                },
            }

        # ── Compression savings (subtractive) ──
        # When a compression marker is active and still valid for the active
        # branch, the planner's projected saving is real context that is NOT
        # being sent. We report it as a positive saving and subtract it from the
        # effective history contribution below so the total reflects the folded
        # state rather than the pre-fold history.
        compression_savings = 0
        try:
            _comp = getattr(self, "get_compression_marker", None)
            _valid = getattr(self, "is_compression_valid", None)
            if callable(_comp) and callable(_valid) and _valid():
                _marker = _comp()
                if _marker is not None:
                    compression_savings = max(
                        0, int(_marker.original_chars) - int(_marker.projected_chars)
                    ) // 4  # chars → approx tokens
        except Exception:
            compression_savings = 0
        breakdown["compression_savings"] = compression_savings
        if compression_savings > 0:
            result["zones"]["compression_savings"] = {
                "tokens": -compression_savings,  # negative zone: reclaimed context
                "breakdown": {"note": "active compression fold (reclaimed tokens)"},
            }

        result["breakdown"] = breakdown
        result["breakdown"]["memory"] = memory_tokens
        result["breakdown"]["data_zones"] = (
            zone_breakdown.get("user_data_zone", {}).get("tokens", 0)
            + zone_breakdown.get("discussion_data_zone", {}).get("tokens", 0)
            + zone_breakdown.get("personality_data_zone", {}).get("tokens", 0)
            + zone_breakdown.get("scratchpad", {}).get("tokens", 0)
        )

        total_tokens = sum(z.get("tokens", 0) for z in result["zones"].values())
        result["current_tokens"] = total_tokens
        result["percent"] = round((total_tokens / max_ctx) * 100, 2) if max_ctx else 0.0

        if cache_dirty:
            self.metadata = meta
            self.touch()
            self.commit()

        return result

    def get_all_images(self, branch_tip_id=None):
        all_imgs = []
        branch = self.get_branch(branch_tip_id or self.active_branch_id)
        if not branch:
            return []
        for msg in branch:
            for i, img_info in enumerate(msg.get_all_images()):
                all_imgs.append({"message_id":msg.id,"index":i,
                                  "data":img_info["data"],"active":img_info["active"]})
        return all_imgs

    def get_active_images(self, branch_tip_id=None):
        """
        Returns all active images for the chat context:
        discussion-level images + per-message active images + active artifact images.
        """
        discussion_imgs = self.get_discussion_images()
        active = [i['data'] for i in discussion_imgs if i.get('active', True)]
        branch = self.get_branch(branch_tip_id or self.active_branch_id)
        if branch:
            for msg in branch:
                active.extend(msg.get_active_images())

        active_art_images = self.artefacts.get_context_images()
        for img in active_art_images:
            if img.get("data") and img["data"] not in active:
                active.append(img["data"])

        return active

    def switch_to_branch(self, branch_id):
        if branch_id not in self._message_index:
            ASCIIColors.warning(f"Non-existent branch ID: {branch_id}")
            return
        self.active_branch_id = branch_id
        self.touch()

    def auto_title(self):
        try:
            if self.metadata is None:
                self.metadata = {}
            discussion = self.export("markdown", suppress_system_prompt=True, suppress_images=True)[0:1000]
            infos = self.lollmsClient.generate_structured_content(
                prompt=f"Build a title for:\n{discussion}",
                system_prompt="You are a title builder.",
                schema={"title": "Short catchy title for the discussion."}
            )
            if infos is None or "title" not in infos:
                raise ValueError("Title generation failed.")
            title = infos["title"]
            new_meta = (self.metadata or {}).copy()
            new_meta['title'] = title
            self.metadata = new_meta
            self.commit()
            return title
        except Exception as ex:
            trace_exception(ex)

    def set_metadata_item(self, itemname, item_value):
        new_meta = (self.metadata or {}).copy()
        new_meta[itemname] = item_value
        self.metadata = new_meta
        self.commit()

    def add_discussion_image(self, image_b64, source="user", active=True):
        current = self.get_discussion_images()
        current.append({"data":image_b64,"source":source,"active":active,
                         "created_at":utc_now_iso()})
        self.images = current
        self._invalidate_discussion_image_token_cache()
        self.touch()

    def get_discussion_images(self):
        if not self.images or len(self.images)==0 or type(self.images) is not list:
            return []
        if isinstance(self.images[0], str):
            ASCIIColors.yellow(f"Discussion {self.id}: Upgrading legacy image format.")
            upgraded = [{"data":s,"source":"user","active":True,
                          "created_at":utc_now_iso()} for s in self.images]
            self.images = upgraded
            self.touch()
        return self.images

    def toggle_discussion_image_activation(self, index, active=None):
        current = self.get_discussion_images()
        if index >= len(current):
            raise IndexError("Discussion image index out of range.")
        current[index]["active"] = not current[index].get("active",True) if active is None else bool(active)
        self.images = current
        self._invalidate_discussion_image_token_cache()
        self.touch()

    def remove_discussion_image(self, index, commit=True):
        current = self.get_discussion_images()
        if index >= len(current):
            raise IndexError("Discussion image index out of range.")
        del current[index]
        self.images = current
        self._invalidate_discussion_image_token_cache()
        self.touch()
        if commit:
            self.commit()

    def _invalidate_discussion_image_token_cache(self):
        """Drops cached discussion-image token counts so the next status call recomputes."""
        meta = dict(self.metadata or {})
        cache = meta.get("_token_cache")
        if isinstance(cache, dict):
            cache.pop("discussion_images", None)
            self.metadata = meta

    def fix_orphan_messages(self):
        ASCIIColors.info(f"Checking discussion {self.id} for orphans...")
        self._rebuild_message_index()
        all_msgs = list(self._message_index.values())
        if not all_msgs:
            return
        msg_map = {m.id: m for m in all_msgs}
        root_msgs = []
        children_map = {m.id: [] for m in all_msgs}
        for m in all_msgs:
            if m.parent_id is None:
                root_msgs.append(m)
            elif m.parent_id in msg_map:
                children_map[m.parent_id].append(m.id)
        root_msgs.sort(key=lambda m: m.created_at)
        primary_root = root_msgs[0] if root_msgs else None
        reachable = set()
        queue = [r.id for r in root_msgs]
        reachable.update(queue)
        qi = 0
        while qi < len(queue):
            cur = queue[qi]; qi += 1
            for cid in children_map.get(cur,[]):
                if cid not in reachable:
                    reachable.add(cid); queue.append(cid)
        orphans = set(msg_map.keys()) - reachable
        if not orphans:
            ASCIIColors.success("No orphans found.")
            return
        orphan_tops = set()
        for oid in orphans:
            cur = oid
            while msg_map[cur].parent_id is not None and msg_map[cur].parent_id in orphans:
                cur = msg_map[cur].parent_id
            orphan_tops.add(cur)
        sorted_tops = sorted([msg_map[t] for t in orphan_tops], key=lambda m: m.created_at)
        reparented = 0
        if not primary_root:
            if sorted_tops:
                sorted_tops[0].parent_id = None
                primary_root = sorted_tops[0]
                reparented += 1
                sorted_tops = sorted_tops[1:]
        if primary_root:
            for top in sorted_tops:
                if top.id != primary_root.id:
                    top.parent_id = primary_root.id
                    reparented += 1
        if reparented > 0:
            self.touch(); self.commit()
            self._rebuild_message_index(); self._validate_and_set_active_branch()

    @property
    def system_prompt(self):
        return self._system_prompt

    # ── Legacy Artefact Shim Methods ─────────────────────────────────────
    def list_artefacts(self):
        return self.artefacts.list_artefacts()

    def add_artefact(self, title, content="", images=None, audios=None, videos=None,
                     zip_content=None, version=1, **extra_data):
        return self.artefacts.add_artefact(title, content, images, audios, videos,
                                           zip_content, version, **extra_data)

    def get_artefact(self, title, version=None):
        return self.artefacts.get_artefact(title, version)

    def update_artefact(self, title, new_content, new_images=None, **extra_data):
        return self.artefacts.update_artefact(title, new_content, new_images, **extra_data)

    def remove_artefact(self, title, version=None):
        return self.artefacts.remove_artefact(title, version)
    
    def export_artefact(self, title: str) -> Optional[Dict[str, Any]]:
        return self.artefacts.export_artefact(title)

    def import_artefact(self, artefact_data: Dict[str, Any], activate: bool = True) -> Optional[Dict[str, Any]]:
        return self.artefacts.import_artefact(artefact_data, activate=activate)
    
    def load_artefact_into_data_zone(self, title, version=None):
        a = self.artefacts.get(title, version)
        if not a:
            raise ValueError(f"Artefact '{title}' not found.")
        self.artefacts.activate(title, version or a['version'])
        if a.get('content'):
            section = (
                f"--- Document: {a['title']} v{a['version']} ---\n"
                f"{a['content']}\n"
                f"--- End Document: {a['title']} ---\n\n"
            )
            if section not in (self.discussion_data_zone or ""):
                self.discussion_data_zone = (self.discussion_data_zone or "").rstrip() + "\n\n" + section
        self.touch(); self.commit()

    def unload_artefact_from_data_zone(self, title, version=None):
        a = self.artefacts.get(title, version)
        if not a:
            raise ValueError(f"Artefact '{title}' not found.")
        self.artefacts.deactivate(title, version or a['version'])
        if self.discussion_data_zone and a.get('content'):
            pattern = (rf"\n*\s*--- Document: {re.escape(a['title'])} v{a['version']} ---"
                       rf".*?--- End Document: {re.escape(a['title'])} ---\s*\n*")
            self.discussion_data_zone = re.sub(pattern, "", self.discussion_data_zone, flags=re.DOTALL).strip()
        self.touch(); self.commit()

    def is_artefact_loaded(self, title, version=None):
        a = self.artefacts.get(title, version)
        if not a:
            return False
        return a.get('active', False)

    def export_as_artefact(self, title, version=1, **extra_data):
        content = (self.discussion_data_zone or "").strip()
        if not content:
            raise ValueError("Discussion data zone is empty.")
        return self.artefacts.add(title=title, artefact_type=ArtefactType.DOCUMENT,
                                  content=content, version=version, **extra_data)

    def clone_without_messages(self):
        from . import LollmsDiscussion
        clean_metadata = dict(self.metadata or {})
        clean_metadata.pop("_token_cache", None)
        return LollmsDiscussion.create_new(
            lollms_client=self.lollmsClient, db_manager=self.db_manager,
            system_prompt=self.system_prompt,
            user_data_zone=self.user_data_zone,
            discussion_data_zone=self.discussion_data_zone,
            personality_data_zone=self.personality_data_zone,
            memory=self.memory, participants=self.participants,
            discussion_metadata=clean_metadata,
            images=[i.copy() for i in self.get_discussion_images()],
        )

    def export_to_json_str(self):
        export_data = {
            "id": self.id, "system_prompt": self.system_prompt,
            "user_data_zone": self.user_data_zone,
            "discussion_data_zone": self.discussion_data_zone,
            "personality_data_zone": self.personality_data_zone,
            "memory": self.memory, "participants": self.participants,
            "active_branch_id": self.active_branch_id,
            "discussion_metadata": self.metadata,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "pruning_summary": self.pruning_summary,
            "pruning_point_id": self.pruning_point_id,
            "images": self.get_discussion_images(),
            "messages": []
        }
        for msg in self.get_all_messages_flat():
            export_data["messages"].append({
                "id": msg.id, "discussion_id": msg.discussion_id, "parent_id": msg.parent_id,
                "sender": msg.sender, "sender_type": msg.sender_type,
                "raw_content": msg.raw_content, "thoughts": msg.thoughts, "content": msg.content,
                "scratchpad": msg.scratchpad, "tokens": msg.tokens,
                "binding_name": msg.binding_name, "model_name": msg.model_name,
                "generation_speed": msg.generation_speed, "message_metadata": msg.metadata,
                "images": msg.images, "active_images": msg.active_images,
                "created_at": msg.created_at.isoformat() if msg.created_at else None,
            })
        return json.dumps(export_data, indent=2)

    # ── Standalone Artefact Archive (SAA) Methods ─────────────────────────────
    def get_standalone_archive_dir(self) -> Path:
        base_workspace = Path(self.workspace_path).parent if hasattr(self, 'workspace_path') and self.workspace_path else Path("./data_workspace")
        archive_dir = base_workspace / "standalone_artefacts"
        archive_dir.mkdir(parents=True, exist_ok=True)
        return archive_dir

    def save_artefact_to_global_archive(self, title: str) -> Path:
        archive_dir = self.get_standalone_archive_dir()
        safe_title = sanitize_artifact_filename(title)
        output_path = archive_dir / f"{safe_title}.laa"
        result_path = self.artefacts.export_artefact_to_archive(title, output_path)
        ASCIIColors.info(f"[UtilsMixin] Artefact '{title}' saved to global archive at {result_path}")
        return result_path

    def load_artefact_from_global_archive(self, title: str, activate: bool = True) -> Optional[Dict[str, Any]]:
        archive_dir = self.get_standalone_archive_dir()
        safe_title = sanitize_artifact_filename(title)
        laa_path = archive_dir / f"{safe_title}.laa"
        if not laa_path.exists():
            ASCIIColors.warning(f"[UtilsMixin] Artefact '{title}' not found in global archive at {laa_path}")
            return None
        result = self.artefacts.import_artefact_from_archive(laa_path, activate=activate)
        ASCIIColors.info(f"[UtilsMixin] Artefact '{title}' loaded from global archive into discussion.")
        return result

    def list_global_archive_artefacts(self) -> List[str]:
        archive_dir = self.get_standalone_archive_dir()
        return [f.stem for f in archive_dir.glob("*.laa")]

    # ── Artefact Library and Bundle (.lab) Methods ────────────────────────────
    def save_artefact_bundle_to_global_archive(self, paths: List[Union[str, Path]], bundle_name: Optional[str] = None, include_versions: bool = False) -> Path:
        archive_dir = self.get_standalone_archive_dir()
        safe_name = sanitize_artifact_filename(bundle_name) if bundle_name else f"bundle_{uuid.uuid4().hex[:6]}"
        output_path = archive_dir / f"{safe_name}.lab"
        result_path = self.artefacts.export_artefact_bundle(paths, output_path, include_versions=include_versions)
        ASCIIColors.info(f"[UtilsMixin] Artefact bundle saved to global archive at {result_path}")
        return result_path

    def load_artefact_bundle_from_global_archive(self, bundle_name: str, activate: bool = True) -> List[Dict[str, Any]]:
        archive_dir = self.get_standalone_archive_dir()
        safe_name = sanitize_artifact_filename(bundle_name)
        lab_path = archive_dir / f"{safe_name}.lab"
        if not lab_path.exists():
            ASCIIColors.warning(f"[UtilsMixin] Bundle '{bundle_name}' not found in global archive at {lab_path}")
            return []
        result = self.artefacts.import_artefact_bundle(lab_path, activate=activate)
        ASCIIColors.info(f"[UtilsMixin] Loaded {len(result)} artefacts from bundle '{bundle_name}' into discussion.")
        return result

    def list_global_archive_bundles(self) -> List[str]:
        archive_dir = self.get_standalone_archive_dir()
        return [f.stem for f in archive_dir.glob("*.lab")]

    @classmethod
    def import_from_json_str(cls, json_str, lollms_client, db_manager=None):
        data = json.loads(json_str)
        message_data_list = data.pop("messages", [])
        data.pop("active_images", None)
        new_discussion = cls.create_new(lollms_client=lollms_client, db_manager=db_manager, **data)
        for msg_data in message_data_list:
            if 'created_at' in msg_data and msg_data['created_at']:
                msg_data['created_at'] = datetime.fromisoformat(msg_data['created_at'])
            new_discussion.add_message(**msg_data)
        new_discussion.active_branch_id = data.get('active_branch_id')
        if db_manager:
            new_discussion.commit()
        return new_discussion 

    def get_artefact_content(self, artefact_title_or_path: str, version: Optional[int] = None) -> Optional[str]:
        artefact = self.artefacts.get(artefact_title_or_path, version)
        if artefact is None:
            return None

        ws_data_path = getattr(self, "workspace_data_path", None)
        if ws_data_path:
            ws_dir = Path(ws_data_path)
        else:
            base_ws = Path(self.workspace_path) if hasattr(self, 'workspace_path') and self.workspace_path else Path("./data_workspace")
            ws_dir = base_ws / str(self.id) / "workspace_data"

        filename = artefact.get('physical_path') or artefact.get('title', '')
        clean_rel = filename.replace("\\", "/").lstrip("/")
        file_path = ws_dir / clean_rel

        try:
            if file_path.exists():
                from lollms_client.lollms_artefact.lollms_artefact import is_binary_file
                if is_binary_file(file_path):
                    lam = self.artefacts._get_lam_content(artefact)
                    if lam:
                        return lam
                    return f"[Non-textual file: {clean_rel} ({file_path.stat().st_size:,} bytes). Raw binary content is withheld to protect the context window.]"
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()

            ASCIIColors.info(f"[UtilsMixin] Artefact '{artefact_title_or_path}' file not found on disk, attempting sync...")
            self.artefacts._sync_to_disk_workspace(
                title=artefact.get("title", filename),
                content=artefact.get("content", ""),
                version=artefact.get("version", 1),
                atype=artefact.get("type", "document"),
                language=artefact.get("language")
            )

            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()

        except Exception as e:
            ASCIIColors.warning(f"[UtilsMixin] Failed to read artefact '{artefact_title_or_path}': {e}")

        if artefact.get("content"):
            return artefact["content"]

        return None