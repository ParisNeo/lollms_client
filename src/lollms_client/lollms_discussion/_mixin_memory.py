# lollms_discussion/_mixin_memory.py
# ─────────────────────────────────────────────────────────────────────────────
# MemoryMixin — integrates LollmsMemoryManager into LollmsDiscussion.

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, TYPE_CHECKING
import re
from ascii_colors import ASCIIColors
from datetime import datetime
from lollms_client.lollms_memory import FailureMemory

if TYPE_CHECKING:
    from lollms_client.lollms_memory import LollmsMemoryManager

class MemoryMixin:
    """Adds multi-level persistent memory to LollmsDiscussion."""

    def _init_memory(self, memory_manager: Optional['LollmsMemoryManager'] = None,
                     user_id: Optional[str] = None):
        object.__setattr__(self, 'memory_manager', memory_manager)
        # Initialize the transient short-term FailureMemory
        if not hasattr(self, "failure_memory") or not self.failure_memory:
            object.__setattr__(self, "failure_memory", FailureMemory())
        # HYDRATE-ONCE state: memory is searched from the FIRST user prompt of
        # the discussion and frozen; afterwards the LLM recalls on demand
        # (<mem_search> / memory tools). Never re-queried automatically.
        object.__setattr__(self, '_memory_hydrated', False)
        object.__setattr__(self, '_hydrated_memory_block', '')
        # Three-tier persistent memory (global / personality / project). Works in
        # LollmsDiscussion identically to LollmsPersonality: the objective and
        # findings survive context compression because they are re-injected from
        # their stores.
        try:
            from lollms_client.lollms_tiered_memory import TieredMemory
            ws = None
            for attr in ("workspace_path", "project_path", "working_dir"):
                _cand = getattr(self, attr, None)
                if _cand:
                    ws = _cand
                    break
            _pdb = getattr(memory_manager, "db_path", None) if memory_manager is not None else None
            object.__setattr__(
                self,
                '_tiered_memory',
                TieredMemory(workspace_path=ws, personality_db_path=_pdb, user_id=user_id),
            )
        except Exception as _tm_err:
            object.__setattr__(self, '_tiered_memory', None)
            ASCIIColors.warning(f"[LollmsDiscussion] TieredMemory init failed: {_tm_err}")

    # ──────────────────────────────────────────── user-memory routing
    def _check_user_routing(self, scope: str) -> None:
        """Enforce the multi-user contract for USER-scope memory access.

        With ``strict_user_isolation=True`` a USER-scope write/read without a
        verified ``user_id`` is refused. Single-user hosts keep the historical
        shared-store behaviour (with a one-time warning on first misuse).
        """
        from lollms_client.lollms_tiered_memory import SCOPE_GLOBAL
        if scope != SCOPE_GLOBAL:
            return
        tm = getattr(self, '_tiered_memory', None)
        if tm is None or tm.is_user_scoped:
            return
        if getattr(self, 'strict_user_isolation', False):
            raise PermissionError(
                "USER memory access refused: strict_user_isolation is on and no user_id "
                "was set on this discussion. Call discussion.set_user_id(<verified id>) "
                "or construct it with user_id=… ."
            )
        if not getattr(self, '_user_scope_warned', False):
            object.__setattr__(self, '_user_scope_warned', True)
            ASCIIColors.warning(
                "[LollmsDiscussion] USER-scope memory is using the SHARED global store — "
                "set user_id=… (or call set_user_id) to isolate it per user."
            )

    def set_user_id(self, user_id: Optional[str]) -> None:
        """Route USER-scope memories to ``user_id``'s isolated store.

        Call this from your application *after* you verified the user's identity
        (session cookie, JWT, …). Passing ``None`` returns to the shared store.
        PROJECT and PERSONALITY memories are unaffected.
        """
        object.__setattr__(self, 'user_id', user_id)
        tm = getattr(self, '_tiered_memory', None)
        if tm is not None:
            tm.set_user_id(user_id)

    def remember_user(self, content: str, *, tags: Optional[List[str]] = None,
                      importance: float = 0.8) -> Optional[str]:
        """Persist a fact about the USER (global, cross-project, user-isolated)."""
        return self.save_finding(content, scope="global", tags=tags, importance=importance)

    def remember_personality(self, content: str, *, tags: Optional[List[str]] = None,
                             importance: float = 0.8) -> Optional[str]:
        """Persist a lesson for the PERSONALITY (its own experience store)."""
        return self.save_finding(content, scope="personality", tags=tags, importance=importance)

    def remember_project(self, content: str, *, tags: Optional[List[str]] = None,
                         importance: float = 0.85) -> Optional[str]:
        """Persist a durable fact about the PROJECT (workspace-scoped)."""
        return self.save_finding(content, scope="project", tags=tags, importance=importance)

    def save_finding(self, content: str, *, scope: str = "project", tags: Optional[List[str]] = None, importance: float = 0.85) -> Optional[str]:
        """Persist an important finding (or the objective) so compression can't lose it."""
        tm = getattr(self, '_tiered_memory', None)
        if tm is None:
            return None
        try:
            from lollms_client.lollms_tiered_memory import SCOPE_GLOBAL
            if str(scope).strip().lower() in ("global", "user"):
                self._check_user_routing(SCOPE_GLOBAL)
            tag_list = list(tags or [])
            if any(str(t).lower() == "objective" for t in tag_list):
                return tm.set_objectives(content, scope=scope)
            return tm.save_finding(content, scope=scope, tags=tag_list, importance=importance)
        except PermissionError:
            raise
        except Exception as exc:
            ASCIIColors.warning(f"[LollmsDiscussion] save_finding failed: {exc}")
            return None

    def set_objectives(self, objectives, *, scope: str = "project") -> Optional[str]:
        """Persist the current task objectives (compression-proof)."""
        tm = getattr(self, '_tiered_memory', None)
        if tm is None:
            return None
        try:
            return tm.set_objectives(objectives, scope=scope)
        except Exception:
            return None

    def _trigger_evolutionary_reflection(self, tool_name: str, params: Dict[str, Any], result: str):
        """Generates a high-density lesson learned from successful recovery and saves it to long-term memory."""
        if not getattr(self, "memory_manager", None) or not getattr(self, "lollmsClient", None):
            return

        failures = [f for f in self.failure_memory.failures if f["tool_name"] == tool_name]
        if not failures:
            return

        failure_details = "\n".join([
            f"Attempt {idx+1}: Params={json.dumps(f['params'])} | Error={f['error']}"
            for idx, f in enumerate(failures)
        ])

        prompt = (
            "You are a Synaptic Reflection Engine.\n"
            f"A tool execution for '{tool_name}' just succeeded after previous failures in this session.\n\n"
            "=== PREVIOUS FAILURES ===\n"
            f"{failure_details}\n\n"
            "=== SUCCESSFUL ATTEMPT ===\n"
            f"Params: {json.dumps(params)}\n"
            f"Result: {str(result)[:1000]}\n\n"
            "Your task is to write a concise, high-density technical lesson summarizing why "
            "the previous attempts failed and how the successful configuration resolved it. "
            "Focus on specific rules, parameter mappings, or platform-specific constraints.\n\n"
            "Requirements:\n"
            "1. Output ONLY the technical lesson as a clear, standalone paragraph.\n"
            "2. Keep it professional, objective, and action-oriented.\n"
            "3. Do not write preamble, conversational text, or explanations."
        )
        try:
            lesson = self.lollmsClient.generate_text(prompt=prompt, temperature=0.1).strip()
            if lesson:
                self.memory_manager.add(
                    content=f"Technical Lesson Learned: {lesson}",
                    importance=1.0,
                    tags=["technical_lesson", "recovery", tool_name],
                    subject=tool_name,
                    predicate="IMPLEMENTS",
                    obj="recovery_pattern"
                )
                ASCIIColors.success(f"[FailureMemory] Promoted successful recovery lesson to long-term memory: '{lesson[:60]}...'")
                # Clear failures for this tool once reflected to prevent duplicate reflections
                self.failure_memory.failures = [f for f in self.failure_memory.failures if f["tool_name"] != tool_name]
        except Exception as e:
            ASCIIColors.warning(f"Failed to generate evolutionary reflection: {e}")

    def _get_memory_manager(self, override: Optional['LollmsMemoryManager']) -> Optional['LollmsMemoryManager']:
        return override if override is not None else getattr(self, 'memory_manager', None)

    def _memory_pre_turn(self, mm: Optional['LollmsMemoryManager'], user_message: Optional[str] = None, enable_deep_memory_pulling: bool = True, token_counter=None):
        if mm is None: return
        import time
        start_time = time.time()
        try:
            mm.apply_decay()
            if time.time() - start_time > 4.0:
                raise TimeoutError("Memory operations exceeded pre-turn safety budget.")

            # HYDRATE-ONCE CONTRACT: the deep-memory pull runs ONLY the first time
            # (see hydrate_memory_once). Afterwards the LLM recalls on demand via
            # <mem_search> / memory tools — we never re-query on every turn.
            if user_message and enable_deep_memory_pulling and not getattr(self, '_memory_hydrated', False):
                mm.auto_pull_deep_memories(user_message)
                object.__setattr__(self, '_memory_hydrated', True)

            if time.time() - start_time > 4.5:
                raise TimeoutError("Memory operations exceeded pre-turn safety budget.")

            mm.enforce_budget(token_counter=token_counter)
        except Exception:
            pass

    def hydrate_memory_once(self, user_message: str, mm: Optional['LollmsMemoryManager'] = None) -> str:
        """Hydrate memory from the FIRST user prompt of a discussion — exactly once.

        Runs the deep-memory pull (when a memory manager is present) and freezes
        the tiered (global / personality / project) context block built with
        ``user_message`` as the query. The frozen block is re-injected verbatim
        on every later turn, so it stays KV-cache-stable and is never re-searched.

        Afterwards the model recalls more on demand via ``<mem_search query=…>``
        or ``<mem_load id=…>`; automatic query-based retrieval is NOT repeated.
        """
        if getattr(self, '_memory_hydrated', False):
            return getattr(self, '_hydrated_memory_block', '') or ''
        if mm is None:
            try:
                mm = getattr(self, 'memory_manager', None)
            except Exception:
                mm = None
        try:
            if mm is not None and user_message:
                mm.auto_pull_deep_memories(user_message)
        except Exception as ex:
            if getattr(self, '_debug_mode', False) or getattr(self, 'debug_mode', False):
                from lollms_client.lollms_tiered_memory import debug_log
                debug_log(f"initial hydrate deep-pull failed: {ex}")
        block = ""
        try:
            tm = getattr(self, '_tiered_memory', None)
            if tm is not None:
                block = tm.build_context_blocks(user_message or '') or ""
        except Exception as ex:
            if getattr(self, '_debug_mode', False) or getattr(self, 'debug_mode', False):
                from lollms_client.lollms_tiered_memory import debug_log
                debug_log(f"initial hydrate tiered block failed: {ex}")
        object.__setattr__(self, '_memory_hydrated', True)
        object.__setattr__(self, '_hydrated_memory_block', block)
        # Seed the per-turn hydration tracker with what the frozen block covers,
        # and (debug) report which memories were hydrated, per tier.
        try:
            _seed_ids = set(getattr(self, '_hydrated_memory_ids', set()) or set())
            tm_seed = getattr(self, '_tiered_memory', None)
            if tm_seed is not None:
                _seed = tm_seed.hydrate_for_prompt(user_message or '', already_hydrated=set())
                _seed_ids |= {str(h.get('id')) for h in (_seed.get('hydrated') or [])}
                if getattr(self, '_debug_mode', False) or getattr(self, 'debug_mode', False):
                    from lollms_client.lollms_tiered_memory import debug_log, format_hydration_report
                    asc = _seed.get('by_scope') or {}
                    counts = {s: len(asc.get(s) or []) for s in ('global', 'personality', 'project')}
                    debug_log(format_hydration_report(counts, label="hydrated at discussion start"))
                    for _h in (_seed.get('hydrated') or []):
                        debug_log(
                            f"  ▸ [{_h.get('scope')}] {str(_h.get('content',''))[:110]} "
                            f"(score {_h.get('score')})"
                        )
            object.__setattr__(self, '_hydrated_memory_ids', _seed_ids)
        except Exception:
            pass
        return block

    def hydrate_memory_delta(self, user_message: str) -> str:
        """Hydrate ONLY the memories relevant to ``user_message`` that were not
        already loaded in this discussion. Returns the block to attach to the
        last user message (empty string when nothing new is relevant)."""
        tm = getattr(self, '_tiered_memory', None)
        if tm is None or not user_message:
            return ""
        try:
            _already = set(getattr(self, '_hydrated_memory_ids', set()) or set())
            delta = tm.hydrate_for_prompt(user_message, already_hydrated=_already)
            new = delta.get('hydrated') or []
            if not new:
                return ""
            for h in new:
                _already.add(str(h.get('id')))
            object.__setattr__(self, '_hydrated_memory_ids', _already)
            if getattr(self, '_debug_mode', False) or getattr(self, 'debug_mode', False):
                from lollms_client.lollms_tiered_memory import debug_log, format_hydration_report
                asc = delta.get('by_scope') or {}
                counts = {s: len(asc.get(s) or []) for s in ('global', 'personality', 'project')}
                debug_log(format_hydration_report(counts, label="delta-hydrated this turn (discussion)"))
                for h in new:
                    debug_log(
                        f"  ▸ [{h.get('scope')}] {str(h.get('content',''))[:110]} "
                        f"(score {h.get('score')})"
                    )
            return delta.get('block') or ""
        except Exception as ex:
            if getattr(self, '_debug_mode', False) or getattr(self, 'debug_mode', False):
                from lollms_client.lollms_tiered_memory import debug_log
                debug_log(f"discussion delta memory hydration failed: {ex}")
            return ""

    def _build_memory_system_instructions(self, mm: Optional['LollmsMemoryManager']) -> str:
        return mm.build_system_instructions() if mm else ""

    def _build_memory_context_block(self, mm: Optional['LollmsMemoryManager'], token_counter=None) -> str:
        parts = []
        if mm is not None:
            working = mm.build_working_zone(token_counter=token_counter)
            handles = mm.build_handles_zone(token_counter=token_counter)
            parts.extend(p for p in (working, handles) if p)
        # Tiered (global / personality / project) blocks. HYDRATE-ONCE:
        # once the discussion has been hydrated from its first prompt, the
        # frozen snapshot is reused verbatim (KV-cache-stable, never re-searched).
        # Before hydration we fall back to the top-importance (no-query) view.
        try:
            tm = getattr(self, '_tiered_memory', None)
            if tm is not None:
                if getattr(self, '_memory_hydrated', False):
                    _tb = getattr(self, '_hydrated_memory_block', '') or ''
                else:
                    _tb = tm.build_context_blocks('')
                if _tb:
                    parts.append(_tb)
        except Exception as _tb_err:
            ASCIIColors.warning(f"[LollmsDiscussion] Tiered context block failed: {_tb_err}")
        return "\n".join(parts) if parts else ""

    def _is_turn_worth_memorizing(self, user_text: str, ai_text: str) -> bool:
        """Filters out conversational noise, small talk, errors, and status updates."""
        u_clean = user_text.lower().strip()
        a_clean = ai_text.lower().strip()

        # 1. Skip empty or extremely short turns
        if len(u_clean) < 10 or len(a_clean) < 15:
            return False

        # 2. Filter common greetings, pleasantries, and trivial social fluff
        fluff_patterns = [
            r"^(hello|hi|hey|bonjour|salut|good morning|good afternoon|good evening|howdy|yo)\b",
            r"^(thanks|thank you|merci|cool|ok|okay|yes|no|oui|non|perfect|awesome|great|super|agreed)\b",
            r"^(bye|goodbye|au revoir|see you)\b"
        ]
        for pattern in fluff_patterns:
            if re.match(pattern, u_clean) and len(u_clean) < 30:
                return False
            if re.match(pattern, a_clean) and len(a_clean) < 40:
                return False

        # 3. Filter structural execution errors, rejections, and raw debugging/diff blocks
        noise_terms = [
            "rejected:", "failed to match", "search/replace", "error executing", 
            "invalid token", "traceback", "syntaxerror", "connection refused",
            "log mimicry", "processing_open", "processing_close"
        ]
        if any(term in u_clean or term in a_clean for term in noise_terms):
            return False

        # 4. Filter code-heavy responses (e.g. containing markdown code blocks, script blocks, or CSS)
        if "```" in a_clean or "<script" in a_clean or "canvas" in a_clean or "const " in a_clean:
            return False

        return True

    def _save_episodic_memory_turn(self, user_msg_content: str, ai_msg_content: str, mm: Any, level: int = 1):
        """
        Saves the current turn as an episodic memory (Level 1 Working Memory by default).
        """
        if not mm:
            return

        try:
            # 🧹 Pre-Sanitization Protocol: Strip all functional XML tags to prevent memory pollution
            clean_ai_content = re.sub(r'<tool>.*?</tool>', '', ai_msg_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<processing[^>]*>.*?</processing>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<artifact[^>]*>.*?</artifact>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<artefact[^>]*>.*?</artefact>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<mem_new[^>]*>.*?</mem_new>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<scratchpad[^>]*>.*?</scratchpad>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<note[^>]*>.*?</note>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<skill[^>]*>.*?</skill>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<lollms_inline[^>]*>.*?</lollms_inline>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<lollms_form[^>]*>.*?</lollms_form>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<generate_image[^>]*>.*?</generate_image>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<edit_image[^>]*>.*?</edit_image>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<mem_tag\s+id=["\'][^"\']+["\']\s*/?>', '', clean_ai_content, flags=re.IGNORECASE)
            clean_ai_content = re.sub(r'<mem_load\s+id=["\'][^"\']+["\']\s*/?>', '', clean_ai_content, flags=re.IGNORECASE)
            clean_ai_content = re.sub(r'<mem_delete\s+id=["\'][^"\']+["\']\s*/?>', '', clean_ai_content, flags=re.IGNORECASE)
            clean_ai_content = re.sub(r'<mem_update\s+id=["\'][^"\']+["\']>.*?</mem_update>', '', clean_ai_content, flags=re.DOTALL | re.IGNORECASE)
            clean_ai_content = re.sub(r'<mem_search\s+query=["\'][^"\']+["\']\s*/?>', '', clean_ai_content, flags=re.IGNORECASE)
            clean_ai_content = clean_ai_content.strip()

            # Skip if the AI response is empty after sanitization
            if not clean_ai_content:
                ASCIIColors.debug("[Memory] Skipping episodic memory save (AI response empty after sanitization).")
                return

            # Build the episodic entry
            timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
            episode_content = (
                f"Event/Interaction on {timestamp}: "
                f"User asked: \"{user_msg_content[:300]}\" "
                f"AI responded: \"{clean_ai_content[:500]}\""
            )

            # Save as episodic memory (Level 1 by default, configurable)
            mm.add(
                content=episode_content,
                importance=0.75,
                tags=["episode", "conversation", "interaction"],
                subject_group="episodic_history",
                subject="user",
                predicate="RELATED_TO",
                obj="conversation",
                level=level
            )
            ASCIIColors.info(f"[Memory] Saved episodic memory (Level {level}): {episode_content[:80]}...")
        except Exception as e:
            ASCIIColors.warning(f"[Memory] Failed to save episodic memory: {e}")


            
    def _process_memory_tags(self, text: str, mm: Optional['LollmsMemoryManager'], callback=None) -> tuple:
        # Tiered-memory <finding> tags are handled even without a memory_manager.
        extra_report: Dict[str, Any] = {}
        try:
            from lollms_client.lollms_tiered_memory import parse_finding_tags, strip_finding_tags
            if text and "<finding" in text.lower():
                _findings = parse_finding_tags(text)
                if _findings:
                    _tm = getattr(self, '_tiered_memory', None)
                    _saved = []
                    if _tm is not None:
                        for _f in _findings:
                            try:
                                if "objective" in [str(t).lower() for t in _f.get("tags", [])]:
                                    _tm.set_objectives(_f["content"], scope=_f["scope"])
                                else:
                                    _tm.save_finding(_f["content"], scope=_f["scope"], tags=_f.get("tags"), importance=_f.get("importance", 0.85))
                                _saved.append(_f["content"])
                            except Exception as _fe:
                                ASCIIColors.warning(f"[Memory] finding save failed: {_fe}")
                    text = strip_finding_tags(text)
                    if _saved:
                        extra_report["findings"] = _saved
        except Exception as _ff_err:
            ASCIIColors.warning(f"[Memory] finding parse failed: {_ff_err}")
        if mm is None:
            return text, extra_report
        from lollms_client.lollms_types import MSG_TYPE
        cleaned, report = mm.process_llm_output(text)
        if extra_report:
            report = {**report, **extra_report}

        # Ensure search results are properly formatted as dictionaries
        if report.get("searches"):
            for search_result in report["searches"]:
                if "results" in search_result:
                    # Ensure each result is a dict, not an object
                    formatted_results = []
                    for mem in search_result["results"]:
                        if isinstance(mem, dict):
                            formatted_results.append(mem)
                        else:
                            # Convert object to dict if needed
                            formatted_results.append({
                                "id": getattr(mem, "id", ""),
                                "content": getattr(mem, "content", ""),
                                "importance": getattr(mem, "importance", 0),
                                "tags": getattr(mem, "tags", ""),
                                "level": getattr(mem, "level", 3)
                            })
                    search_result["results"] = formatted_results

        if any(report.values()):
            if callback:
                try: callback(json.dumps(report, default=str), MSG_TYPE.MSG_TYPE_INFO, {"type": "memory_update", "report": report})
                except Exception: pass
        return cleaned, report

    def _inject_memory_into_messages(self, messages: list, mm: Optional['LollmsMemoryManager'], format_type: str, token_counter=None) -> list:
        if mm is None or format_type not in ("openai_chat", "ollama_chat"): return messages
        block = self._build_memory_context_block(mm, token_counter)
        if not block: return messages
        for i in range(len(messages) - 1, -1, -1):
            if isinstance(messages[i], dict) and messages[i].get("role") == "user":
                mem_msg = {"role": "user", "content": f"[MEMORY CONTEXT]\n{block}\n[/MEMORY CONTEXT]"}
                return messages[:i] + [mem_msg] + messages[i:]
        return messages

    # ── High-Level Memory Management Delegator Methods (UI-Ready) ──────────

    def add_memory(
        self,
        content: str,
        importance: Optional[float] = None,
        tags: Optional[List[str]] = None,
        subject_group: Optional[str] = None,
        level: int = 1
    ) -> Optional[Dict]:
        """Manually add a memory directly to the persistent layer."""
        if self.memory_manager:
            return self.memory_manager.add(content, importance, tags, subject_group, level)
        return None

    def get_memory(self, memory_id: str) -> Optional[Dict]:
        """Retrieve an individual memory by its ID."""
        if self.memory_manager:
            return self.memory_manager.get(memory_id)
        return None

    def update_memory(self, memory_id: str, new_content: str) -> Optional[Dict]:
        """Manually update the content of an active memory."""
        if self.memory_manager:
            return self.memory_manager.update(memory_id, new_content)
        return None

    def edit_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        importance: Optional[float] = None,
        level: Optional[int] = None,
        tags: Optional[List[str]] = None,
        subject_group: Optional[str] = None
    ) -> Optional[Dict]:
        """Manually edit any aspect of a memory (content, weight, tags, tier level)."""
        if self.memory_manager:
            return self.memory_manager.edit_memory(memory_id, content, importance, level, tags, subject_group)
        return None

    def delete_memory(self, memory_id: str) -> bool:
        """Permanently delete/forget a memory."""
        if self.memory_manager:
            return self.memory_manager.delete(memory_id)
        return False

    def clear_memories_of_level(self, level: int) -> bool:
        """Delete all memories of the specified level."""
        if self.memory_manager:
            self.memory_manager.clear_level(level)
            return True
        return False

    def load_memory_to_working(self, memory_id: str) -> Optional[Dict]:
        """Promote a Deep Memory handle back to Working Memory (Level 1)."""
        if self.memory_manager:
            return self.memory_manager.load_to_working(memory_id)
        return None

    def list_all_memories(
        self,
        level: Optional[int] = None,
        search_query: Optional[str] = None,
        page: int = 1,
        page_size: int = 50
    ) -> Dict[str, Any]:
        """List all memories with optional level filtering, searching, and pagination."""
        if self.memory_manager:
            return self.memory_manager.list_all(level, search_query, page, page_size)
        return {"total": 0, "page": page, "page_size": page_size, "pages": 0, "memories": []}

    def search_memories(
        self,
        text: Optional[str] = None,
        query: Optional[str] = None,
        search_query: Optional[str] = None,
        top_k: int = 5,
        level: Optional[int] = None,
        **kwargs
    ) -> List[Dict]:
        """Perform a keyword search on the database memories."""
        if self.memory_manager:
            search_term = text if text is not None else (query if query is not None else (search_query or kwargs.get("q", "")))
            if hasattr(self.memory_manager, "search"):
                return self.memory_manager.search(text=search_term or "", top_k=top_k, level=level, **kwargs)
            return self.memory_manager.query(text=search_term or "", top_k=top_k, level=level)
        return []

    def query_memories(self, text: str, top_k: int = 5, level: Optional[int] = None) -> List[Dict]:
        """Perform a keyword search on the database memories."""
        if self.memory_manager:
            return self.memory_manager.query(text, top_k, level)
        return []

    def dream_memories(self, lollms_client: Optional[Any] = None) -> Optional[Dict]:
        """Trigger an on-demand subconscious dream consolidation pass."""
        if self.memory_manager:
            return self.memory_manager.dream(lollms_client)
        return None

    def add_memory_relationship(self, source_id: str, target_id: str, relationship_type: str = "RELATED_TO", weight: float = 1.0, metadata: Optional[Dict] = None) -> Optional[Dict]:
        """Create an explicit graph relationship between two memories."""
        if self.memory_manager:
            return self.memory_manager.add_relationship(source_id, target_id, relationship_type, weight, metadata)
        return None

    def remove_memory_relationship(self, source_id: str, target_id: str) -> bool:
        """Remove a graph relationship between two memories."""
        if self.memory_manager:
            return self.memory_manager.remove_relationship(source_id, target_id)
        return False

    def get_memory_relationships(self, memory_id: str, relationship_type: Optional[str] = None) -> List[Dict]:
        """Get all relationships for a memory node."""
        if self.memory_manager:
            return self.memory_manager.get_relationships(memory_id, relationship_type)
        return []

    def traverse_memory_graph(self, start_id: str, max_depth: int = 3, relationship_types: Optional[List[str]] = None) -> List[Dict]:
        """Perform BFS traversal of the memory graph from a starting node."""
        if self.memory_manager:
            return self.memory_manager.traverse_graph(start_id, max_depth, relationship_types)
        return []

    def get_high_centrality_memories(self, top_k: int = 10, level: Optional[int] = None) -> List[Dict]:
        """Get memories with highest graph centrality (most connected/important)."""
        if self.memory_manager:
            return self.memory_manager.get_high_centrality_memories(top_k, level)
        return []

    def recalculate_memory_centrality(self):
        """Recalculate centrality scores for all memories (expensive operation)."""
        if self.memory_manager:
            self.memory_manager.recalculate_all_centrality()
