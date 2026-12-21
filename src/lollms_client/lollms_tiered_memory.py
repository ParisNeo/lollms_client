
"""
lollms_tiered_memory.py — Three-tier persistent memory (global / personality / project).

The tiered memory system keeps knowledge alive across context compression and
across sessions. It is deliberately split into three *scopes*, each backed by
its own SQLite database through :class:`~lollms_client.lollms_memory.LollmsMemoryManager`:

- **global**      — system-wide facts: user preferences, user name, intimate
  knowledge. Shared by everything running under the same data directory.
- **personality** — the persona's accumulated *experience*: cross-platform /
  cross-user lessons it learned over time (the handbag memory DB when present).
- **project**     — project-bound findings: durable facts about the current
  workspace, retained for future sessions (``<workspace>/.lollms_code/``).

Use it from either chat path::

    tm = TieredMemory(workspace_path=ws, personality_db_path=hb_db)
    tm.remember("global", "The user's name is Saif", tags=["identity"], importance=1.0)
    tm.save_finding("The build tool is `make`, not ninja", scope="project", tags=["build"])
    block = tm.build_context_blocks("build setup")   # ready for the system prompt

A lightweight XML grammar is also provided (``<finding scope="project">…</finding>``)
so the model can persist a finding — or the current task objective — at any
moment, guaranteeing compression can never lose it.

.. note::
   Every store is created lazily and failures are swallowed (logged as
   warnings) so a missing/unwritable database never breaks a chat turn.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from ascii_colors import ASCIIColors

SCOPE_GLOBAL = "global"
SCOPE_PERSONALITY = "personality"
SCOPE_PROJECT = "project"

ALL_SCOPES: tuple = (SCOPE_GLOBAL, SCOPE_PERSONALITY, SCOPE_PROJECT)

_SCOPE_TITLES = {
    SCOPE_GLOBAL: "GLOBAL MEMORY (system-wide: user preferences, identity)",
    SCOPE_PERSONALITY: "PERSONALITY MEMORY (experience accumulated over time)",
    SCOPE_PROJECT: "PROJECT MEMORY (durable findings about this project)",
}

_OBJECTIVE_TAG = "objective"
_FINDING_TAG = "finding"


def _default_data_dir() -> Path:
    """Resolve the shared lollms data directory (created if missing)."""
    env = os.environ.get("LOLLMS_DATA_DIR") or os.environ.get("LLOLLMS_DATA")
    base = Path(env) if env else (Path.home() / ".lollms")
    try:
        base.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return base


def _sqlite_url(path: Path) -> str:
    """Build a forward-slash sqlite URL (SQLAlchemy-friendly on Windows)."""
    return "sqlite:///" + str(path).replace("\\", "/")


# ────────────────────────────────────────────── hashtags + pumping
# Hashtag structure: every tag is normalised to a `#lower_snake` hashtag so
# tags are uniform and greppable (`#coding_style`, `#user_name`, `#pinned`).
PUMP_TAGS = frozenset({
    "identity", "user_name", "user-name", "username", "coding_style",
    "coding-style", "preference", "preferences", "pinned", "always",
    "objective", "core",
})
PUMP_BOOST = 0.35
_PUMP_IMPORTANCE_FLOOR = 0.95


def normalize_tag(tag: str) -> str:
    """Normalise one tag to a ``#lower_snake`` hashtag."""
    t = str(tag or "").strip().lower()
    if not t:
        return ""
    t = t.lstrip("#").strip()
    t = re.sub(r"[\s\-]+", "_", t)
    t = re.sub(r"[^a-z0-9_#]+", "_", t).strip("_")
    return f"#{t}" if t else ""


def normalize_tags(tags: Optional[Iterable[str]]) -> List[str]:
    """Normalise an iterable of tags into a de-duplicated hashtag list."""
    out: List[str] = []
    seen: set = set()
    for raw in tags or []:
        n = normalize_tag(raw)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


_HASHTAG_RE = re.compile(r"(?<![\w#])#([A-Za-z][A-Za-z0-9_\-]{1,40})")


def extract_hashtags(text: str) -> List[str]:
    """Extract ``#hashtags`` found anywhere in *text* (normalised)."""
    return normalize_tags(m.group(1) for m in _HASHTAG_RE.finditer(str(text or "")))


def is_pumped(tags: Optional[Iterable[str]]) -> bool:
    """True when any tag marks the memory as *pumped* (always-relevant)."""
    for t in tags or []:
        bare = str(t or "").strip().lstrip("#").lower().replace("-", "_")
        if bare in {p.replace("-", "_") for p in PUMP_TAGS}:
            return True
    return False


def _record_score(rec: Dict[str, Any], base: float = 0.0) -> float:
    """Effective ranking score: importance + pump boost (pumped memories win)."""
    imp = float(rec.get("importance", 0) or 0)
    tags = str(rec.get("tags", "") or "").split(",")
    boost = PUMP_BOOST if is_pumped(tags) else 0.0
    return base + imp + boost


class TieredMemory:
    """Three-scope memory façade (global / personality / project).

    Parameters
    ----------
    workspace_path:
        Project root. When given, the *project* scope persists under
        ``<workspace>/.lollms_code/`` (reusing the existing ProjectMemory DB).
    personality_db_path:
        Existing handbag memory database URL/path for the *personality* scope.
        When omitted a default ``<data_dir>/memory/personality_<owner>.db`` is
        used.
    global_db_path:
        Override for the *global* scope database. Default:
        ``<data_dir>/memory/global_memory.db``.
    data_dir:
        Base data directory (defaults to ``$LOLLMS_DATA_DIR`` or ``~/.lollms``).
    owner_id:
        Optional owner identifier (defaults to ``"lollms"`` for global, the
        workspace name for project, etc.).
    """

    def __init__(
        self,
        workspace_path: Union[str, Path, None] = None,
        *,
        personality_db_path: Optional[str] = None,
        global_db_path: Optional[str] = None,
        data_dir: Union[str, Path, None] = None,
        owner_id: Optional[str] = None,
    ) -> None:
        self.workspace_path: Optional[Path] = (
            Path(workspace_path).resolve() if workspace_path else None
        )
        self._data_dir = Path(data_dir) if data_dir else _default_data_dir()
        self._personality_db_path = personality_db_path
        self._global_db_path = global_db_path
        self._owner_id = owner_id
        # Lazy store handles, keyed by scope
        self._stores: Dict[str, Any] = {}

    # ────────────────────────────────────────────── store resolution
    def _scope_db_url(self, scope: str) -> Optional[str]:
        """Return the sqlite URL for a scope, or None when unavailable."""
        mem_dir = self._data_dir / "memory"
        if scope == SCOPE_GLOBAL:
            if self._global_db_path:
                p = Path(self._global_db_path.replace("sqlite:///", ""))
                return self._global_db_path if self._global_db_path.startswith("sqlite://") else _sqlite_url(p)
            return _sqlite_url(mem_dir / "global_memory.db")
        if scope == SCOPE_PERSONALITY:
            if self._personality_db_path:
                return (
                    self._personality_db_path
                    if str(self._personality_db_path).startswith("sqlite://")
                    else _sqlite_url(Path(self._personality_db_path))
                )
            slug = re.sub(r"\W+", "_", (self._owner_id or "default")).strip("_") or "default"
            return _sqlite_url(mem_dir / f"personality_{slug}.db")
        if scope == SCOPE_PROJECT:
            if not self.workspace_path:
                return None
            return _sqlite_url(self.workspace_path / ".lollms_code" / "episodic_memory.db")
        return None

    def _scope_owner(self, scope: str) -> str:
        if scope == SCOPE_GLOBAL:
            return "global_memory"
        if scope == SCOPE_PERSONALITY:
            return f"personality_{self._owner_id or 'default'}"
        if scope == SCOPE_PROJECT:
            name = self.workspace_path.name if self.workspace_path else "default"
            return f"project_{name}"
        return "default"

    def get_store(self, scope: str) -> Optional[Any]:
        """Return (creating lazily) the LollmsMemoryManager for *scope*."""
        scope = self._normalize_scope(scope)
        if scope in self._stores:
            return self._stores[scope]
        url = self._scope_db_url(scope)
        if not url:
            self._stores[scope] = None
            return None
        try:
            from lollms_client.lollms_memory import LollmsMemoryManager, MemoryConfig
            disk = Path(url.replace("sqlite:///", ""))
            disk.parent.mkdir(parents=True, exist_ok=True)
            mgr = LollmsMemoryManager(
                db_path=url,
                owner_id=self._scope_owner(scope),
                config=MemoryConfig(working_token_budget=2000),
            )
            self._stores[scope] = mgr
            return mgr
        except Exception as exc:
            ASCIIColors.warning(f"[TieredMemory] Could not open '{scope}' store: {exc}")
            self._stores[scope] = None
            return None

    @staticmethod
    def _normalize_scope(scope: Optional[str]) -> str:
        s = (scope or SCOPE_PROJECT).strip().lower()
        if s in ("global", "system", "user", "preferences"):
            return SCOPE_GLOBAL
        if s in ("personality", "persona", "experience", "handbag"):
            return SCOPE_PERSONALITY
        if s in ("project", "workspace", "repo", "local"):
            return SCOPE_PROJECT
        return s if s in ALL_SCOPES else SCOPE_PROJECT

    # ────────────────────────────────────────────── write / read API
    def remember(
        self,
        content: str,
        *,
        scope: str = SCOPE_PROJECT,
        tags: Optional[Iterable[str]] = None,
        importance: float = 0.75,
        level: int = 2,
        pump: bool = False,
    ) -> Optional[str]:
        """Persist a memory in *scope*. Returns the memory id, or None on failure.

        Tags are normalised to ``#hashtags``; ``#hashtags`` present in *content*
        are extracted too. ``pump=True`` (or a pump tag such as ``#user_name`` /
        ``#coding_style`` / ``#identity``) marks the memory as always-relevant —
        its importance is floored and it is rank-boosted in every search.
        """
        if not content or not str(content).strip():
            return None
        mgr = self.get_store(scope)
        if not mgr:
            return None
        try:
            text = str(content).strip()
            norm = normalize_tags(list(tags or []) + extract_hashtags(text))
            if pump:
                norm = normalize_tags(list(norm) + ["#pinned"])
            if is_pumped(norm):
                importance = max(float(importance), _PUMP_IMPORTANCE_FLOOR)
            rec = mgr.add(
                content=text,
                importance=max(0.0, min(1.0, float(importance))),
                tags=norm,
                level=1 if is_pumped(norm) else level,
            )
            if isinstance(rec, dict):
                return rec.get("id")
            if isinstance(rec, str):
                return rec
            return None
        except Exception as exc:
            ASCIIColors.warning(f"[TieredMemory] remember({scope}) failed: {exc}")
            return None

    def save_finding(
        self,
        content: str,
        *,
        scope: str = SCOPE_PROJECT,
        tags: Optional[Iterable[str]] = None,
        importance: float = 0.85,
        pump: bool = False,
    ) -> Optional[str]:
        """Save an important finding. Always tagged ``#finding`` for easy recall.

        Pass ``pump=True`` (or a pump tag such as ``#coding_style``) to make the
        finding always-relevant: it is then rank-boosted in every search.
        """
        merged = [_FINDING_TAG] + [str(t) for t in (tags or []) if str(t).strip()]
        return self.remember(content, scope=scope, tags=merged, importance=importance, level=2, pump=pump)

    def set_objectives(self, objectives: Union[str, Sequence[str]], *, scope: str = SCOPE_PROJECT) -> Optional[str]:
        """Persist the CURRENT TASK OBJECTIVES so compression can never lose them."""
        if isinstance(objectives, (list, tuple)):
            text = " | ".join(str(o).strip() for o in objectives if str(o).strip())
        else:
            text = str(objectives or "").strip()
        if not text:
            return None
        return self.remember(
            f"ACTIVE OBJECTIVE: {text}",
            scope=scope,
            tags=[_OBJECTIVE_TAG, "task"],
            importance=1.0,
            level=1,
        )

    def get_objectives(self, *, scope: str = SCOPE_PROJECT, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return the persisted objective records for *scope* (most important first).

        Uses ``list_all`` + a client-side tag filter rather than the semantic
        ``query()`` (whose tokenizer strips punctuation from the query but not
        from stored content — e.g. ``"ACTIVE OBJECTIVE:"`` would never match).
        """
        mgr = self.get_store(scope)
        if not mgr:
            return []
        try:
            listing = mgr.list_all(level=None, page=1, page_size=max(50, top_k * 10), ignore_owner=False)
            out = []
            for h in listing.get("memories", []) or []:
                tags = str(h.get("tags") or "").lower()
                content = str(h.get("content", "")).lower()
                if _OBJECTIVE_TAG in tags or "active objective" in content:
                    out.append(h)
            out.sort(key=lambda x: float(x.get("importance", 0) or 0), reverse=True)
            return out[:top_k]
        except Exception:
            return []

    def search(self, query: str, *, scope: str = "all", top_k: int = 5) -> List[Dict[str, Any]]:
        """Search one scope or every scope (``scope="all"``).

        An empty query lists the highest-importance memories per scope.
        """
        scopes = ALL_SCOPES if str(scope).lower() == "all" else (self._normalize_scope(scope),)
        results: List[Dict[str, Any]] = []
        for sc in scopes:
            mgr = self.get_store(sc)
            if not mgr:
                continue
            try:
                hits = mgr.query(query, top_k=max(top_k * 3, top_k)) or [] if query else []
                # Candidate pool is topped up from `list_all` because `query()`
                # is a brittle token match (e.g. "user's" never matches "user").
                # Pumped (/pinned) records are ALWAYS candidates so always-relevant
                # memories (user name, coding style …) are never missed.
                try:
                    listing = mgr.list_all(
                        level=None, page=1, page_size=max(50, top_k * 6),
                        ignore_owner=False, order_by="importance_desc",
                    ).get("memories", []) or []
                except Exception:
                    listing = []
                q_tokens = [w for w in re.split(r"[^a-z0-9_#]+", str(query or "").lower()) if len(w) >= 3]
                pool: Dict[Any, Dict[str, Any]] = {}
                for h in hits:
                    if isinstance(h, dict) and h.get("id") is not None:
                        pool[h.get("id")] = dict(h)
                for h in listing:
                    if not isinstance(h, dict):
                        continue
                    hid = h.get("id")
                    if hid in pool:
                        continue
                    tags = str(h.get("tags") or "")
                    content_l = str(h.get("content") or "").lower()
                    if is_pumped(tags.split(",")) or (not q_tokens) or any(tok in content_l for tok in q_tokens):
                        pool[hid] = dict(h)
                # PUMP-AWARE RANKING: pumped (/pinned) memories outrank the rest.
                ranked = []
                for h in pool.values():
                    h["scope"] = sc
                    ranked.append((_record_score(h), h))
                ranked.sort(key=lambda x: x[0], reverse=True)
                results.extend(h for _, h in ranked[:top_k])
            except Exception:
                continue
        results.sort(key=lambda h: _record_score(h), reverse=True)
        # de-duplicate on id (a record could surface from more than one path)
        seen_ids: set = set()
        deduped: List[Dict[str, Any]] = []
        for h in results:
            hid = h.get("id")
            if hid in seen_ids:
                continue
            seen_ids.add(hid)
            deduped.append(h)
        return deduped[:top_k] if str(scope).lower() != "all" else deduped

    # ────────────────────────────────────────────── pumping
    def pump(self, memory_id: str, *, scope: str = SCOPE_PROJECT, boost: Optional[float] = None) -> bool:
        """Mark a memory as always-relevant (pumped): raise importance + add #pinned.

        ``boost`` is accepted for API symmetry; the systemic rank boost comes
        from :data:`PUMP_BOOST` and the ``#pinned`` tag.
        """
        mgr = self.get_store(scope)
        if not mgr or not memory_id:
            return False
        try:
            rec = mgr.get(memory_id)
            if not rec:
                return False
            cur_tags = [t for t in str(rec.get("tags") or "").split(",") if t.strip()]
            new_tags = normalize_tags(cur_tags + ["#pinned"])
            new_imp = max(float(rec.get("importance", 0) or 0), _PUMP_IMPORTANCE_FLOOR)
            mgr.edit_memory(memory_id, content=rec.get("content", ""), importance=new_imp,
                            level=1, tags=new_tags, subject_group=rec.get("subject_group"))
            try:
                mgr._clear_cache()
            except Exception:
                pass
            return True
        except Exception as exc:
            ASCIIColors.warning(f"[TieredMemory] pump failed: {exc}")
            return False

    def unpump(self, memory_id: str, *, scope: str = SCOPE_PROJECT) -> bool:
        """Remove the ``#pinned`` pump tag from a memory."""
        mgr = self.get_store(scope)
        if not mgr or not memory_id:
            return False
        try:
            rec = mgr.get(memory_id)
            if not rec:
                return False
            cur_tags = [t for t in str(rec.get("tags") or "").split(",") if t.strip()]
            new_tags = normalize_tags(
                t for t in cur_tags if str(t).strip().lstrip("#").lower() != "pinned"
            )
            mgr.edit_memory(memory_id, content=rec.get("content", ""),
                            importance=float(rec.get("importance", 0) or 0), level=rec.get("level", 2),
                            tags=new_tags, subject_group=rec.get("subject_group"))
            try:
                mgr._clear_cache()
            except Exception:
                pass
            return True
        except Exception as exc:
            ASCIIColors.warning(f"[TieredMemory] unpump failed: {exc}")
            return False

    # ────────────────────────────────────────────── graph
    def link(self, source_id: str, target_id: str, *, relationship_type: str = "RELATED_TO",
             weight: float = 1.0, scope: str = SCOPE_PROJECT, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Create an explicit graph edge between two memories in the same scope."""
        mgr = self.get_store(scope)
        if not mgr:
            return False
        try:
            return mgr.add_relationship(source_id, target_id, relationship_type, weight, metadata) is not None
        except Exception as exc:
            ASCIIColors.warning(f"[TieredMemory] link failed: {exc}")
            return False

    def related(self, memory_id: str, *, depth: int = 2, scope: str = SCOPE_PROJECT) -> List[Dict[str, Any]]:
        """BFS over the graph from *memory_id*; each node gets ``_depth`` and ``scope``."""
        mgr = self.get_store(scope)
        if not mgr or not memory_id:
            return []
        try:
            nodes = mgr.traverse_graph(memory_id, max_depth=depth) or []
            out = []
            for n in nodes:
                if isinstance(n, dict):
                    n = dict(n)
                    n["scope"] = scope
                    out.append(n)
            return out
        except Exception as exc:
            ASCIIColors.warning(f"[TieredMemory] related failed: {exc}")
            return []

    def search_graph(self, query: str, *, scope: str = "all", top_k: int = 5,
                     hops: int = 1) -> List[Dict[str, Any]]:
        """Semantic search + graph crossing: seed hits expanded by ``hops`` neighbors.

        Each result carries ``_score`` (importance + pump boost, decayed by graph
        distance) and ``_depth`` (0 for seed hits).
        """
        seeds = self.search(query, scope=scope, top_k=top_k)
        scopes = ALL_SCOPES if str(scope).lower() == "all" else (self._normalize_scope(scope),)
        seen: set = set()
        scored: List[Tuple[float, Dict[str, Any]]] = []

        for s in seeds:
            sid = s.get("id")
            if not sid or sid in seen:
                continue
            seen.add(sid)
            s = dict(s)
            s["_depth"] = 0
            s["_score"] = round(_record_score(s), 4)
            scored.append((s["_score"], s))

        if hops > 0:
            for sc in scopes:
                mgr = self.get_store(sc)
                if not mgr:
                    continue
                for _, s in list(scored):
                    sid = s.get("id")
                    if not sid or s.get("scope") != sc and scope != "all":
                        continue
                    try:
                        neigh = mgr.traverse_graph(sid, max_depth=hops) or []
                    except Exception:
                        neigh = []
                    for n in neigh:
                        if not isinstance(n, dict):
                            continue
                        nid = n.get("id")
                        if not nid or nid in seen:
                            continue
                        seen.add(nid)
                        n = dict(n)
                        n["scope"] = sc
                        depth = int(n.get("_depth", 1) or 1)
                        n["_score"] = round(_record_score(n, base=0.0) / (1.0 + 0.5 * depth), 4)
                        scored.append((n["_score"], n))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:max(top_k * (1 + hops), top_k)]]

    # ────────────────────────────────────────────── SPARQL-like query (subset)
    _SPARQL_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+)", re.IGNORECASE)
    _SPARQL_CONTAINS_RE = re.compile(
        r"FILTER\s*\(\s*CONTAINS\s*\(\s*\?(\w+)\s*,\s*[\"']([^\"']*)[\"']\s*\)\s*\)", re.IGNORECASE
    )

    def sparql(self, query: str, *, scope: str = "all", limit: int = 50) -> List[Dict[str, Any]]:
        """Run a **subset** of SPARQL over the memory ontology.

        Supported grammar (deliberately small and honest)::

            SELECT ?s ?p ?o WHERE {
                ?s RELATED_TO ?o .
                FILTER(CONTAINS(?o, "coding"))
            } LIMIT 20

        Triple patterns match each memory record's
        ``(subject, predicate, object)`` fields; a bare-word object/predicate is
        matched as an ontology value, a ``"quoted"`` value as a substring of the
        content, and ``?var`` as a variable. ``FILTER(CONTAINS(?var, "text"))``
        and ``LIMIT n`` are honoured. Returns a list of binding dicts.
        """
        if not query or not str(query).strip():
            return []
        q = str(query)
        # LIMIT
        m_lim = self._SPARQL_LIMIT_RE.search(q)
        if m_lim:
            try:
                limit = max(1, int(m_lim.group(1)))
            except Exception:
                pass
        # FILTER(CONTAINS(?var, "text"))
        filters = [(v, t.lower()) for v, t in self._SPARQL_CONTAINS_RE.findall(q)]
        # WHERE { ... }
        m_where = re.search(r"\bWHERE\s*\{(.*)\}", q, re.DOTALL | re.IGNORECASE)
        body = m_where.group(1) if m_where else q
        # Strip FILTER(...) clauses from the triple body
        body_no_filter = self._SPARQL_CONTAINS_RE.sub("", body)
        patterns = []
        for raw in body_no_filter.split("."):
            parts = raw.strip().split()
            if len(parts) < 3:
                continue
            s, p, o = parts[0], parts[1], parts[2].strip(";,")
            patterns.append((s, p, o))

        scopes = ALL_SCOPES if str(scope).lower() == "all" else (self._normalize_scope(scope),)
        records: List[Dict[str, Any]] = []
        for sc in scopes:
            mgr = self.get_store(sc)
            if not mgr:
                continue
            try:
                listing = mgr.list_all(level=None, page=1, page_size=max(200, limit * 4), ignore_owner=False)
                for r in listing.get("memories", []) or []:
                    if isinstance(r, dict):
                        r = dict(r)
                        r["scope"] = sc
                        records.append(r)
            except Exception:
                continue

        def _val_matches(value: str, term: str, rec: Dict[str, Any]) -> bool:
            if term.startswith("?"):
                return True
            t = term.strip("\"'")
            if term.startswith(('"', "'")):
                return t.lower() in str(value or "").lower()
            return t.lower() in (str(value or "").lower(),)

        def _triple_matches(rec: Dict[str, Any], s: str, p: str, o: str) -> bool:
            subj = str(rec.get("subject") or rec.get("subject_group") or "").lower()
            pred = str(rec.get("predicate") or "").lower()
            obj = str(rec.get("object") or "").lower()
            content = str(rec.get("content") or "").lower()
            # predicate: match ontology predicate name or substring
            p_ok = p.startswith("?") or p.strip("\"'").lower() in (pred, "") or p.strip("\"'").lower() in content
            if not p_ok:
                return False
            s_ok = _val_matches(subj, s, rec) or _val_matches(content, s, rec) or (s.startswith("?"))
            if not s_ok:
                return False
            o_ok = _val_matches(obj, o, rec) or _val_matches(content, o, rec) or (o.startswith("?"))
            return o_ok

        rows: List[Dict[str, Any]] = []
        for rec in records:
            if not all(_triple_matches(rec, s, p, o) for s, p, o in patterns):
                continue
            ok = True
            for var, needle in filters:
                key = var.lstrip("?").lower()
                # ?s / ?p / ?o map to the ontology fields, falling back to the
                # record content (the auto-extracted triple is often generic).
                candidates = {
                    "s": [rec.get("subject"), rec.get("subject_group"), rec.get("content")],
                    "p": [rec.get("predicate"), rec.get("content")],
                    "o": [rec.get("object"), rec.get("content")],
                }.get(key, [rec.get(key), rec.get("content")])
                if not any(needle in str(c or "").lower() for c in candidates):
                    ok = False
                    break
            if ok:
                rows.append({
                    "s": rec.get("subject") or rec.get("content", "")[:80],
                    "p": rec.get("predicate"),
                    "o": rec.get("object") or (rec.get("content") or "")[:120],
                    "id": rec.get("id"),
                    "scope": rec.get("scope"),
                    "content": rec.get("content"),
                    "importance": rec.get("importance"),
                })
            if len(rows) >= limit:
                break
        return rows[:limit]

    def build_context_blocks(
        self,
        query: str = "",
        *,
        scopes: Sequence[str] = ALL_SCOPES,
        top_k: int = 4,
        include_objectives: bool = True,
    ) -> str:
        """Render labelled === <SCOPE> MEMORY === blocks for system-prompt injection.

        Objectives (tagged ``objective``) are always surfaced first for the
        project scope so that compression cannot lose the current task.
        """
        blocks: List[str] = []

        # 1) Current-task objectives — highest priority, project scope.
        if include_objectives and SCOPE_PROJECT in scopes:
            try:
                objs = self.get_objectives(scope=SCOPE_PROJECT, top_k=top_k)
                if objs:
                    lines = [
                        "=== ACTIVE TASK OBJECTIVES (persisted — survive compression) ===",
                    ]
                    for o in objs:
                        c = (o.get("content") or "").strip()
                        if c:
                            lines.append(f"- {c}")
                    lines.append("=== END ACTIVE TASK OBJECTIVES ===")
                    blocks.append("\n".join(lines))
            except Exception:
                pass

        # 2) Per-scope memory: ALWAYS include the highest-importance memories
        # (compression-proof, deterministic), topped up with semantic query hits.
        for scope in scopes:
            mgr = self.get_store(scope)
            if not mgr:
                continue
            seen_ids: set = set()
            ordered: List[Dict[str, Any]] = []

            def _add_hit(h: Any) -> None:
                if not isinstance(h, dict):
                    return
                hid = h.get("id")
                if hid in seen_ids:
                    return
                seen_ids.add(hid)
                ordered.append(h)

            # (a) query hits first (most relevant to the current turn)
            if query:
                try:
                    for h in mgr.query(query, top_k=top_k) or []:
                        _add_hit(h)
                except Exception:
                    pass
            # (b) top-importance memories — always surfaced so nothing durable is
            #     lost when compression drops the history.
            try:
                listing = mgr.list_all(level=None, page=1, page_size=max(20, top_k * 4), ignore_owner=False, order_by="importance_desc")
                for h in listing.get("memories", []) or []:
                    if len(ordered) >= max(top_k * 2, 6):
                        break
                    # skip the objective records here (rendered in their own block)
                    if _OBJECTIVE_TAG in str(h.get("tags") or "").lower():
                        continue
                    _add_hit(h)
            except Exception:
                pass

            lines: List[str] = []
            for h in ordered:
                c = (h.get("content") or "").strip()
                if not c:
                    continue
                imp = h.get("importance")
                imp_s = f" [{float(imp):.0%}]" if isinstance(imp, (int, float)) else ""
                lines.append(f"- {c}{imp_s}")
            if lines:
                title = _SCOPE_TITLES.get(scope, f"{scope.upper()} MEMORY")
                blocks.append(
                    "\n".join([f"=== {title} ==="] + lines + [f"=== END {scope.upper()} MEMORY ==="])
                )

        return "\n\n".join(blocks)

    def forget(self, memory_id: str, *, scope: str = SCOPE_PROJECT) -> bool:
        mgr = self.get_store(scope)
        if not mgr or not memory_id:
            return False
        try:
            mgr.delete(memory_id)
            return True
        except Exception:
            return False

    def wipe(self, scope: str = SCOPE_PROJECT) -> bool:
        """Erase every memory in *scope*."""
        mgr = self.get_store(scope)
        if not mgr:
            return False
        try:
            for level in (1, 2, 3, 4):
                try:
                    mgr.clear_level(level)
                except Exception:
                    pass
            return True
        except Exception as exc:
            ASCIIColors.warning(f"[TieredMemory] wipe({scope}) failed: {exc}")
            return False


# ────────────────────────────────────────────── XML finding parser
_FINDING_RE = re.compile(
    r"<finding\b(?P<attrs>[^>]*)>(?P<body>.*?)</finding>",
    re.DOTALL | re.IGNORECASE,
)


def parse_finding_tags(text: str) -> List[Dict[str, Any]]:
    """Extract ``<finding scope="project" tags="a,b" importance="0.9">…</finding>`` items.

    Returns a list of ``{"scope", "tags", "importance", "content"}`` dicts.
    The ``scope`` attribute is optional (defaults to ``project``).
    """
    out: List[Dict[str, Any]] = []
    if not text:
        return out
    for m in _FINDING_RE.finditer(text):
        attrs = m.group("attrs") or ""
        body = (m.group("body") or "").strip()
        if not body:
            continue
        scope = SCOPE_PROJECT
        tags: List[str] = []
        importance = 0.85
        sm = re.search(r'scope\s*=\s*["\']([^"\']+)["\']', attrs, re.IGNORECASE)
        if sm:
            scope = sm.group(1).strip().lower() or SCOPE_PROJECT
        tm = re.search(r'tags\s*=\s*["\']([^"\']*)["\']', attrs, re.IGNORECASE)
        if tm:
            tags = [t.strip() for t in re.split(r"[,\s]+", tm.group(1)) if t.strip()]
        im = re.search(r'importance\s*=\s*["\']?([0-9.]+)', attrs, re.IGNORECASE)
        if im:
            try:
                importance = max(0.0, min(1.0, float(im.group(1))))
            except Exception:
                importance = 0.85
        out.append({
            "scope": scope,
            "tags": tags,
            "importance": importance,
            "content": body,
        })
    return out


def strip_finding_tags(text: str) -> str:
    """Remove all ``<finding>…</finding>`` blocks from *text* (for clean output)."""
    if not text:
        return text
    return _FINDING_RE.sub("", text)


def build_finding_instructions() -> str:
    """System-prompt instructions teaching the three tiers, hashtags, pumping and recall."""
    return (
        "\n=== PERSISTENT TIERED MEMORY (SURVIVES CONTEXT COMPRESSION) ===\n"
        "Memory is HYDRATED ONCE at the start of the conversation; afterwards YOU decide what "
        "to recall. You have THREE persistent scopes:\n"
        "  • global      — system-wide: user preferences, user name, intimate knowledge.\n"
        "  • personality — your accumulated experience (cross-platform / cross-user lessons).\n"
        "  • project     — durable findings about THIS project for future sessions.\n"
        "PERSIST a finding at ANY time:\n"
        '  <finding scope="project" tags="#architecture #decision" importance="0.9">The finding text</finding>\n'
        "Persist the CURRENT TASK OBJECTIVE with the objective tag:\n"
        '  <finding scope="project" tags="#objective">The concrete objective of the current task</finding>\n'
        "TAGS ARE HASHTAGS: always write tags as #hashtags (#coding_style, #user_name, #build). "
        "Hashtags inside the text are captured automatically.\n"
        "PUMPED MEMORIES: tag a memory #user_name, #identity, #coding_style, #preference or "
        "#pinned to make it ALWAYS-RELEVANT — it is rank-boosted and surfaced first on every search.\n"
        "RECALL ON DEMAND (the model decides):\n"
        "  • Semantic:            tool_recall_memory(query, scope)   or  <mem_search query=\"...\" />\n"
        "  • Graph crossing:      tool_recall_memory(query, mode=\"graph\") — seed hits + linked neighbors\n"
        "  • SPARQL subset:       query prefixed with `sparql:` (e.g. sparql: SELECT ?s ?p ?o WHERE { ?s RELATED_TO ?o } LIMIT 10)\n"
        "  • Memory graph prefix: query prefixed with `graph:` for graph-crossing search\n"
        "LINK memories: tool_memory_link(source_id, target_id, relationship_type). "
        "BEFORE you finish a task, save important findings so they survive compression.\n"
        "=== END PERSISTENT TIERED MEMORY ===\n"
    )
