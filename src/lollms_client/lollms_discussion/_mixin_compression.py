
# lollms_discussion/_mixin_compression.py
#
# Context compression mechanics for a discussion.
#
# This mixin is the *actionable* layer on top of the pure planner in
# `_context_compressor.py`. It answers three questions the caller (a host app or
# the chat loop) asks:
#
#   1. Is the active branch's context over a user-configured threshold?
#      → `should_compress_context()`  (starts at 95% by default)
#
#   2. What should we do — unload pinned files/images, or fold the older history
#      into a single compact note stored in discussion metadata?
#      → `compress_context()` plans, then enacts whichever combination gets us
#        back under budget. When history folding is required and the span is too
#        large to summarize in one shot, it is split into chunks, each chunk is
#        compressed, and the chunk-notes themselves are compressed again.
#
#   3. Has a branch changed in a way that invalidates a prior compression?
#      → `_invalidate_compression_if_stale()` (called from `__setattr__` hooks on
#        branch switches). A fold is tied to the branch tip + the protected
#        ancestor prefix at compression time; switching to/forking from a branch
#        that does not share that prefix drops the stale marker.
#
# Persistence
# -----------
# The applied fold (and the record that lets us invalidate it) is stored under
# `self.metadata["context_compression"]` as a `CompressionMarker.to_dict()`.
# `self.metadata` is the live `discussion_metadata` dict; we mutate it in place
# and call `self.commit()` (which flags the column modified) so it persists.
#
# Callbacks
# ---------
# Every meaningful step emits a `MSG_TYPE_CONTEXT_COMPRESSION_*` event so the
# calling app can render progress. Chunking emits CHUNKING per chunk; the whole
# pass emits START → (PROGRESS|CHUNKING)* → DONE (or SKIPPED / FAILED). All are
# callback-only telemetry and are suppressed in `EventMode.SILENT_MODE`.

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from lollms_client.lollms_types import MSG_TYPE, EventMode, _cb

from ._context_compressor import (
    ContextCompressor,
    CompressionMarker,
    CompressionPlan,
    HistoryMessage,
    PinnedFile,
    ImageRef,
    apply_plan,
)

# Default threshold (fraction of the model context window) at which compression
# is allowed to trigger. The user can override per call / per discussion.
DEFAULT_COMPRESSION_THRESHOLD = 0.95

# metadata key under which the applied marker is persisted.
_MARKER_KEY = "context_compression"

# A single message whose content exceeds this is chunked internally before its
# slice is summarized (guards against one giant tool dump blowing a chunk call).
_DEFAULT_MAX_CHUNK_CHARS = 24_000


class CompressionMixin:
    """Threshold-driven, branch-aware context compression for a discussion."""

    # ── public API ─────────────────────────────────────────────────────────

    def should_compress_context(
        self,
        *,
        threshold: float = DEFAULT_COMPRESSION_THRESHOLD,
        model: Optional[str] = None,
        personality: Optional[Any] = None,
        branch_tip_id: Optional[Any] = None,
    ) -> bool:
        """
        Return True when the active branch's token usage is at/above `threshold`
        (a fraction in (0, 1], default 0.95). Cheap: reuses `get_context_status`
        caching. Never raises — a status failure reports False (fail-open: the
        caller keeps working normally).
        """
        ratio = self._context_usage_ratio(
            model=model, personality=personality, branch_tip_id=branch_tip_id
        )
        if ratio is None:
            return False
        return ratio >= float(threshold)

    def compress_context(
        self,
        *,
        threshold: float = DEFAULT_COMPRESSION_THRESHOLD,
        force: bool = False,
        strategy: str = "auto",
        model: Optional[str] = None,
        personality: Optional[Any] = None,
        branch_tip_id: Optional[Any] = None,
        summarize_fn: Optional[Callable[[str, int, int], str]] = None,
        max_chunk_chars: int = _DEFAULT_MAX_CHUNK_CHARS,
        callback: Optional[Callable] = None,
        event_mode: EventMode = EventMode.FULL_CALLBACK_MODE,
    ) -> Dict[str, Any]:
        """
        Compress the active branch's context if it is over `threshold` (or if
        `force=True`). Returns a summary dict describing what happened.

        Parameters
        ----------
        threshold : float
            Fraction of the model window at which compression fires (0.95 def).
        force : bool
            Skip the threshold check and compress regardless.
        strategy : str
            'auto' (images → files → history, weighted), 'files' (unload pinned
            files/images only), or 'history' (fold history only).
        summarize_fn : Callable[[text, index, total], str] | None
            Required to actually fold history. `index` is the 0-based chunk
            index and `total` the number of chunks; `index == -1` requests the
            final merge of the combined chunk-notes. When omitted and history
            folding is needed, the pass degrades to file/image unloading only.
        max_chunk_chars : int
            Max characters per summarized chunk (bigger spans are split).
        callback / event_mode
            Receive MSG_TYPE_CONTEXT_COMPRESSION_* progress events.

        Returns
        -------
        dict with keys: status ('skipped'|'applied'|'failed'|'noop'),
        strategy, freed_chars, original_chars, projected_chars,
        message_count, chunk_count, marker (dict|None), reason (str|None).
        """
        emit = self._compression_emitter(callback, event_mode)

        # ── 1. Resolve branch tip + current usage ──────────────────────────
        tip = branch_tip_id if branch_tip_id is not None else self._active_branch_tip_id()
        usage_ratio = self._context_usage_ratio(
            model=model, personality=personality, branch_tip_id=tip
        )
        if usage_ratio is None:
            emit(
                MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_FAILED,
                meta={"stage": "context_status", "error": "context status unavailable"},
            )
            return {"status": "failed", "reason": "context status unavailable"}

        if not force and usage_ratio < float(threshold):
            emit(
                MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_SKIPPED,
                meta={
                    "threshold": float(threshold),
                    "usage_ratio": usage_ratio,
                    "reason": "under threshold",
                },
            )
            return {"status": "skipped", "usage_ratio": usage_ratio}

        emit(
            MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_START,
            meta={
                "threshold": float(threshold),
                "usage_ratio": usage_ratio,
                "strategy": strategy,
            },
        )

        # Auto-build a summarizer from the live binding so callers can invoke
        # compression with only `model`/`personality` (no explicit fn needed).
        if summarize_fn is None and strategy != "files":
            summarize_fn = self._default_summarizer(model=model, personality=personality)

        try:
            return self._run_compression_pass(
                tip=tip,
                strategy=strategy,
                summarize_fn=summarize_fn,
                max_chunk_chars=max_chunk_chars,
                emit=emit,
                model=model,
                personality=personality,
            )
        except Exception as exc:  # noqa: BLE001 - surface as event, never crash chat
            emit(
                MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_FAILED,
                meta={"stage": "apply", "error": str(exc)},
            )
            return {"status": "failed", "reason": str(exc)}

    def _default_summarizer(
        self,
        *,
        model: Optional[str] = None,
        personality: Optional[Any] = None,
    ) -> Optional[Callable[[str, int, int], str]]:
        """Build a summarize_fn bound to this discussion's own LLM client.

        Returns ``None`` when no usable binding (``self.lollmsClient``) exposes
        ``generate_text`` — in that case history folding falls back to file /
        image unloading only, exactly as when the caller omits ``summarize_fn``.
        The resulting callable has the ``(text, index, total) -> str`` contract
        expected by ``_maybe_fold_history``.
        """
        client = getattr(self, "lollmsClient", None)
        if client is None or not hasattr(client, "generate_text"):
            return None

        def _summarize(text: str, index: int, total: int) -> str:
            if index == -1:
                prompt = (
                    "Merge the following partial summaries into a single coherent "
                    "synopsis of the earlier conversation. Preserve decisions, "
                    "facts, identifiers and open questions; drop chatter.\n\n"
                    f"{text}"
                )
            else:
                prompt = (
                    f"Summarize conversation chunk {index + 1} of {total} "
                    "concisely. Preserve decisions, facts, identifiers and open "
                    "questions; drop chit-chat.\n\n"
                    f"{text}"
                )
            return client.generate_text(prompt, model_name=model) or ""

        return _summarize

    def compress_context_with(
        self,
        *,
        model: Optional[str] = None,
        personality: Optional[Any] = None,
        threshold: float = DEFAULT_COMPRESSION_THRESHOLD,
        force: bool = True,
        strategy: str = "auto",
        branch_tip_id: Optional[Any] = None,
        max_chunk_chars: int = _DEFAULT_MAX_CHUNK_CHARS,
        callback: Optional[Callable] = None,
        event_mode: EventMode = EventMode.FULL_CALLBACK_MODE,
    ) -> Dict[str, Any]:
        """Compress the active branch's context using this discussion's own LLM.

        Convenience wrapper around :meth:`compress_context` that needs only the
        ``model`` and ``personality`` (the same pair accepted by
        :meth:`get_context_status`) and performs an *internal* summarization via
        the bound ``self.lollmsClient``. Defaults to ``force=True`` so it always
        acts when called explicitly, regardless of the current usage ratio.

        Returns the same dict as :meth:`compress_context`.
        """
        return self.compress_context(
            threshold=threshold,
            force=force,
            strategy=strategy,
            model=model,
            personality=personality,
            branch_tip_id=branch_tip_id,
            summarize_fn=None,
            max_chunk_chars=max_chunk_chars,
            callback=callback,
            event_mode=event_mode,
        )

    def invalidate_compression(self, *, reason: str = "manual") -> bool:
        """Drop any persisted compression marker. Returns True if one existed."""
        marker = self.get_compression_marker()
        if marker is None:
            return False
        meta = self.metadata
        if isinstance(meta, dict) and _MARKER_KEY in meta:
            del meta[_MARKER_KEY]
            self.commit()
        self._emit_ctx_compression(
            MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_INVALIDATED,
            meta={"reason": reason, "marker": marker.to_dict()},
        )
        return True

    def get_compression_marker(self) -> Optional[CompressionMarker]:
        """Return the persisted marker for this discussion, if any."""
        meta = self.metadata or {}
        raw = meta.get(_MARKER_KEY) if isinstance(meta, dict) else None
        if not raw:
            return None
        try:
            return CompressionMarker.from_dict(raw)
        except Exception:
            return None

    def is_compression_valid(self) -> bool:
        """
        True when a persisted marker still matches the active branch (its
        protected prefix is an ancestor-chain prefix of the active tip).
        """
        marker = self.get_compression_marker()
        if marker is None:
            return False
        tip = self._active_branch_tip_id()
        return self._marker_matches_branch(marker, tip)

    # ── internal: the compression pass ─────────────────────────────────────

    def _run_compression_pass(
        self,
        *,
        tip: Any,
        strategy: str,
        summarize_fn: Optional[Callable[[str, int, int], str]],
        max_chunk_chars: int,
        emit: Callable[..., bool],
        model: Optional[str],
        personality: Optional[Any],
    ) -> Dict[str, Any]:
        branch = self.get_branch(tip) if tip is not None else self.get_messages()
        history = list(branch or [])

        compressor = self._build_compressor(model=model)
        pinned_files = self._pinned_files_snapshot()
        images = self._image_refs_snapshot(branch_tip_id=tip)
        hist_msgs = self._history_to_compressor_messages(history)

        plan: CompressionPlan = compressor.plan(
            pinned_files, images, hist_msgs,
            fixed_overhead_chars=compressor.context_threshold_chars,
        )

        summarize_fn = summarize_fn if strategy != "files" else None
        note_text = self._maybe_fold_history(
            compressor=compressor,
            plan=plan,
            hist_msgs=hist_msgs,
            summarize_fn=summarize_fn,
            max_chunk_chars=max_chunk_chars,
            emit=emit,
            current=plan.original_chars,
        )

        applied = apply_plan(plan, pinned_files, images, note_text=note_text)

        # Enact the file lever: a planned drop is meaningless until the
        # artefacts actually leave the FULL visibility tier, otherwise the next
        # prompt re-injects the very bytes we just accounted as freed.
        self._unload_pinned_files(applied.dropped_file_names)

        marker = self._persist_compression_marker(
            tip=tip,
            branch=branch,
            applied=applied,
            note=note_text,
            plan=plan,
        )

        freed = max(0, plan.original_chars - plan.projected_chars)
        emit(
            MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_DONE,
            meta={
                "strategy": strategy,
                "freed_chars": freed,
                "projected_chars": plan.projected_chars,
                "original_chars": plan.original_chars,
                "message_count": len(applied.folded_message_indices),
                "chunk_count": marker.chunk_count if marker else 0,
                "marker": marker.to_dict() if marker else None,
            },
        )
        return {
            "status": "applied",
            "strategy": strategy,
            "freed_chars": freed,
            "original_chars": plan.original_chars,
            "projected_chars": plan.projected_chars,
            "message_count": len(applied.folded_message_indices),
            "chunk_count": marker.chunk_count if marker else 0,
            "marker": marker.to_dict() if marker else None,
            "dropped_files": applied.dropped_file_names,
            "dropped_images": applied.dropped_image_names,
        }

    def _maybe_fold_history(
        self,
        *,
        compressor: ContextCompressor,
        plan: CompressionPlan,
        hist_msgs: Sequence[HistoryMessage],
        summarize_fn: Optional[Callable[[str, int, int], str]],
        max_chunk_chars: int,
        emit: Callable[..., bool],
        current: int,
    ) -> Optional[str]:
        if summarize_fn is None:
            return None
        # Only fold if the planner actually decided to (over target).
        needs_fold = any(a.kind == "compress_span" for a in plan.actions) or (
            plan.projected_chars > plan.target_chars
        )
        if not needs_fold:
            return None

        def _wrapped(text: str, index: int, total: int) -> str:
            emit(
                MSG_TYPE.MSG_TYPE_CONTEXT_COMPRESSION_CHUNKING,
                meta={"chunk_index": index, "chunk_total": total, "chunk_chars": len(text)},
            )
            return summarize_fn(text, index, total)

        resolver = self._chunk_text_resolver
        return compressor.compress_history_chunked(
            hist_msgs, plan, current, _wrapped,
            max_chunk_chars=max_chunk_chars,
            chunk_text_resolver=resolver,
        )

    # ── internal: persist + invalidation ───────────────────────────────────

    def _persist_compression_marker(
        self,
        *,
        tip: Any,
        branch: Sequence[Any],
        applied: Any,
        note: Optional[str],
        plan: CompressionPlan,
    ) -> Optional[CompressionMarker]:
        if not applied.dropped_file_names and not applied.dropped_image_names and not note:
            return None
        protected_prefix = [getattr(m, "id", None) for m in (branch or [])]
        chunk_count = 0
        if note:
            for a in plan.actions:
                if a.kind == "compress_span":
                    chunk_count = int(a.detail.get("chunk_count") or 0)
        marker = CompressionMarker(
            branch_tip_id=getattr(tip, "id", tip),
            protected_prefix=protected_prefix,
            folded_message_indices=list(applied.folded_message_indices),
            dropped_file_names=list(applied.dropped_file_names),
            dropped_image_names=list(applied.dropped_image_names),
            note=note or "",
            source_message_count=len(branch or []),
            chunk_count=chunk_count,
            strategy="history" if note else "files",
            original_chars=plan.original_chars,
            projected_chars=plan.projected_chars,
        )
        meta = self.metadata
        if isinstance(meta, dict):
            meta[_MARKER_KEY] = marker.to_dict()
            self.commit()
        return marker

    def _invalidate_compression_if_stale(self, *, reason: str = "branch_changed") -> None:
        """
        Called on branch switches / new messages. Drops the marker when the
        active branch no longer shares the marker's protected prefix. Never
        raises (must be safe inside __setattr__).
        """
        try:
            marker = self.get_compression_marker()
            if marker is None:
                return
            tip = self._active_branch_tip_id()
            if not self._marker_matches_branch(marker, tip):
                self.invalidate_compression(reason=reason)
        except Exception:
            pass

    def _marker_matches_branch(self, marker: CompressionMarker, tip: Any) -> bool:
        prefix = [p for p in (marker.protected_prefix or []) if p is not None]
        if not prefix:
            return True  # nothing to protect; marker is trivially valid
        if tip is None:
            return False
        try:
            chain = self.get_branch(tip)
        except Exception:
            return False
        chain_ids = [getattr(m, "id", None) for m in (chain or [])]
        n = len(prefix)
        return chain_ids[:n] == prefix

    # ── internal: adapters to the live discussion ──────────────────────────

    def _build_compressor(self, *, model: Optional[str] = None) -> ContextCompressor:
        try:
            max_ctx = self._resolve_max_context_size(model_profile_name=model) or 8192
        except Exception:
            max_ctx = 8192
        # token budget → char budget (≈4 chars/token). Threshold/target are in
        # chars for the pure planner; scale them off the real context window.
        threshold_chars = int(max_ctx * 4 * DEFAULT_COMPRESSION_THRESHOLD)
        target_chars = int(threshold_chars * 0.75)
        return ContextCompressor(
            context_threshold_chars=threshold_chars,
            target_chars=target_chars,
        )

    def _active_branch_tip_id(self) -> Any:
        return getattr(self, "active_branch_id", None)

    def _context_usage_ratio(
        self,
        *,
        model: Optional[str],
        personality: Optional[Any],
        branch_tip_id: Optional[Any],
    ) -> Optional[float]:
        try:
            status = self.get_context_status(
                branch_tip_id=branch_tip_id, model=model, personality=personality
            )
        except Exception:
            return None
        max_tokens = int(status.get("max_tokens") or 0)
        current = int(status.get("current_tokens") or 0)
        if max_tokens <= 0:
            return None
        return current / float(max_tokens)

    def _pinned_files_snapshot(self) -> List[PinnedFile]:
        """
        Snapshot the currently-in-context files: every artefact at FULL
        visibility (i.e. actually injected into the prompt right now). Sources
        come from the ArtefactManager registry, not a `data_zone` attribute
        (which does not exist on the discussion).
        """
        files: List[PinnedFile] = []
        try:
            manager = getattr(self, "artefacts", None)
            raw = manager._get_all_raw() if manager is not None else []
        except Exception:
            raw = []
        full_visibility = "full"
        for entry in raw or []:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("visibility", "")).lower() != full_visibility:
                continue
            name = entry.get("title") or entry.get("physical_path") or "artefact"
            size_chars = self._artefact_body_size_chars(entry)
            if size_chars > 0:
                files.append(PinnedFile(name=str(name), size_chars=size_chars))
        return files

    def _artefact_body_size_chars(self, entry: Dict[str, Any]) -> int:
        """Return the number of characters this artefact injects into the prompt.

        `_get_all_raw()` carries an EMPTY ``content`` for text artefacts (the
        body lives on disk / behind the content API), so sizing straight off
        the raw record reports 0 for every file and the unload lever never
        fires — the exact "files bloat the context and never get unloaded" gap.
        Resolve the real body: inline content → disk read → ``get_content`` API.
        """
        content = entry.get("content") or ""
        if isinstance(content, str) and content:
            return len(content)

        physical_path = entry.get("physical_path")
        if physical_path:
            try:
                from pathlib import Path as _Path
                p = _Path(str(physical_path))
                if p.is_file():
                    return p.stat().st_size
            except Exception:
                pass

        manager = getattr(self, "artefacts", None)
        reader = getattr(manager, "_read_content_from_disk", None)
        if callable(reader):
            try:
                body = reader(entry) or ""
                if isinstance(body, str):
                    return len(body)
            except Exception:
                pass
        return 0

    def _unload_pinned_files(self, titles: Sequence[str]) -> None:
        """Demote the named FULL artefacts out of the prompt (never delete them).

        FULL is the only tier that injects the whole body every round; demoting
        to METADATA keeps the file discoverable/editable (name + schema) while
        reclaiming its bytes. Uses ``set_visibility`` so the exclusivity
        invariant (only FULL sets ``active=True``) is preserved.
        """
        if not titles:
            return
        manager = getattr(self, "artefacts", None)
        setter = getattr(manager, "set_visibility", None)
        if not callable(setter):
            return
        for title in titles:
            try:
                setter(str(title), "metadata")
            except Exception:
                continue

    def _image_refs_snapshot(self, *, branch_tip_id: Optional[Any] = None) -> List[ImageRef]:
        refs: List[ImageRef] = []
        try:
            for img in (self.get_active_images(branch_tip_id=branch_tip_id) or []):
                name = img.get("name") if isinstance(img, dict) else str(img)
                refs.append(ImageRef(name=str(name)))
        except Exception:
            pass
        return refs

    def _history_to_compressor_messages(
        self, history: Sequence[Any],
    ) -> List[HistoryMessage]:
        msgs: List[HistoryMessage] = []
        for i, m in enumerate(history or []):
            role = str(getattr(m, "sender_type", "") or getattr(m, "sender", "") or "").lower()
            role = "system" if "system" in role else ("ai" if ("ai" in role or "assistant" in role) else "user")
            content = getattr(m, "content", "") or ""
            meta = getattr(m, "metadata", None) or {}
            is_tool = bool(
                isinstance(meta, dict)
                and (meta.get("tool_calls") or meta.get("tool_result") or meta.get("is_tool"))
            )
            msgs.append(
                HistoryMessage(
                    index=i,
                    role=role,
                    size_chars=len(content),
                    is_tool_structure=is_tool,
                )
            )
        return msgs

    def _chunk_text_resolver(self, msg: HistoryMessage) -> str:
        """Map a compressor HistoryMessage back to the real message text."""
        try:
            branch = self.get_branch(self._active_branch_tip_id())
            if 0 <= msg.index < len(branch):
                return getattr(branch[msg.index], "content", "") or ""
        except Exception:
            pass
        return ""

    # ── internal: event emitter ─────────────────────────────────────────────

    def _compression_emitter(
        self, callback: Optional[Callable], event_mode: EventMode,
    ) -> Callable[..., bool]:
        # Fall back to the discussion-level callback if none was passed.
        if callback is None:
            callback = getattr(self, "callback", None)

        def emit(msg_type: MSG_TYPE, *, text: str = "", meta: Optional[Dict] = None) -> bool:
            if event_mode.is_silent:
                return True
            return _cb(callback, text, msg_type, meta or {})

        return emit

    def _emit_ctx_compression(self, msg_type: MSG_TYPE, *, meta: Optional[Dict] = None) -> None:
        emit = self._compression_emitter(None, EventMode.FULL_CALLBACK_MODE)
        emit(msg_type, meta=meta)


__all__ = ["CompressionMixin", "DEFAULT_COMPRESSION_THRESHOLD"]
