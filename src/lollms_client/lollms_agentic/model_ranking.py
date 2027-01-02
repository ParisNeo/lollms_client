
"""
model_ranking.py — Model capability profiling, ranking and strategy config
for the lollms-code Multi-Agent Collaboration mode.

Self-contained (stdlib + the shipped ``models_ctx_sizes.json`` asset) so it can
be exercised from the GUI, the CLI and tests without a live LLM binding.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

APP_CONFIG_DIR = Path.home() / ".lollms_client" / "lollms_code"
MODEL_RANKING_PATH = APP_CONFIG_DIR / "multi_agent_ranking.json"
RANKING_SCHEMA_VERSION = 1
RANKING_MODE_ACTIVE = "active"
RANKING_MODE_REVOKED = "revoked"

_VLM_PATTERNS = re.compile(
    r"(?:vision|vlm|vl[-_]|[-_]vl\b|pixtral|llava|internvl|qwen[-_.]?2?\.?5?[-_]?vl|"
    r"llama[-_]?3\.2.*vision|llama[-_]?4|gpt-4o|gpt-4\.1|gpt-5|gemini|"
    r"claude[-_]?3\.5|claude[-_]?3\.7|claude[-_]?(?:opus|sonnet)[-_]?4|"
    r"grok[-_]?2?[-_]?vision|grok[-_]?4|phi[-_]?4[-_]?multimodal|"
    r"minicpm.*v|kimi.*vl|glm[-_]?4\.?1?v)",
    re.IGNORECASE,
)
_VIDEO_PATTERNS = re.compile(
    r"(?:video|t2v|i2v|ttv|veo|sora|kling|wan[-_]?2|hunyuan[-_]?video|"
    r"cogvideo|ltx[-_]?video|flux.*video|vllm.*omni)",
    re.IGNORECASE,
)
_CODER_PATTERNS = re.compile(
    r"(?:coder|codex|devstral|codestral|starcoder|deepseek[-_]?coder|"
    r"code[-_]?llama|qwen.*coder|gpt-oss|morph|maestro[-_]?reasoning|"
    r"claude[-_]?(?:opus|sonnet)|gpt-5|gpt-4\.1|gemini[-_]?2\.?5[-_]?pro)",
    re.IGNORECASE,
)
_SECURITY_PATTERNS = re.compile(
    r"(?:security|sec[-_]?audit|harden|pentest|vuln|owasp|safety|guardrail|"
    r"red[-_]?team|exploit|audit)",
    re.IGNORECASE,
)
_REASONER_PATTERNS = re.compile(
    r"(?:r1|qwq|thinking|reasoner|reasoning|o1|o3|o4|magistral|"
    r"deepseek[-_]?r1|prover|opus|sonnet[-_]?4|gemini[-_]?2\.?5[-_]?pro|gpt-5)",
    re.IGNORECASE,
)
_TOOL_PATTERNS = re.compile(
    r"(?:gpt-4o|gpt-4\.1|gpt-5|claude[-_]?3\.[57]|claude[-_]?(?:opus|sonnet)[-_]?4|"
    r"gemini|qwen[-_]?2\.?5?[-_]?(?:coder|instruct)|llama[-_]?3\.\d|"
    r"mistral[-_]?large|devstral|codestral|deepseek[-_]?chat|kimi|grok)",
    re.IGNORECASE,
)

# Coarse relative cost buckets (USD per 1M prompt tokens). 0.0 = local/unknown.
_COST_HINTS: List[Tuple[re.Pattern, float]] = [
    (re.compile(r"(?:local|ollama|llama[-_]?cpp|vllm|sglang|openllm|zoo)", re.IGNORECASE), 0.0),
    (re.compile(r"(?:gpt-5|claude[-_]?opus|o1[-_]?pro|o3[-_]?pro)", re.IGNORECASE), 15.0),
    (re.compile(r"(?:gpt-4\.1|claude[-_]?sonnet|gemini[-_]?2\.?5[-_]?pro|grok[-_]?4)", re.IGNORECASE), 5.0),
    (re.compile(r"(?:gpt-4o|o3|o4[-_]?mini|gemini[-_]?2\.?5[-_]?flash|claude[-_]?3\.5)", re.IGNORECASE), 1.5),
    (re.compile(r"(?:mini|nano|haiku|flash[-_]?lite|turbo|small|7b|8b|9b|4b|3b|1\.5b)", re.IGNORECASE), 0.15),
    (re.compile(r":free\b", re.IGNORECASE), 0.0),
]

_ROLE_WEIGHTS = ("planner", "coder", "reasoner", "vision", "tool", "summarizer",
                 "text", "security", "scouting")

#: Purpose/skill axes an operator can score per model. Every entry starts at
#: 0.5 (neutral) and is either set MANUALLY (locked) or filled in AUTO mode by
#: derivation / internet knowledge. Selection uses them so a non-coding model is
#: never picked for coding and a simple text model handles non-critical work.
PURPOSE_KEYS = (
    "intelligence", "speed", "cost", "coding", "text_writing",
    "security", "scouting",
)
_PURPOSE_DEFAULT = 0.5
#: Human-friendly labels for the UI.
PURPOSE_LABELS = {
    "intelligence": "Intelligence (reasoning/planning)",
    "speed": "Speed (latency)",
    "cost": "Cost efficiency",
    "coding": "Coding",
    "text_writing": "Text / writing",
    "security": "Security review",
    "scouting": "Scouting / exploration",
}
#: Purpose axis → the collaboration role it primarily drives.
PURPOSE_ROLE_MAP = {
    "intelligence": "planner",
    "speed": "summarizer",
    "cost": "summarizer",
    "coding": "coder",
    "text_writing": "text",
    "security": "security",
    "scouting": "scouting",
}


def _default_purposes() -> Dict[str, float]:
    return {k: _PURPOSE_DEFAULT for k in PURPOSE_KEYS}


@dataclasses.dataclass
class ModelCapability:
    """A single model's probed capabilities and derived scores."""

    alias: str
    model_name: str = ""
    binding_name: str = ""
    #: Whether the harness may DRAW from this model. A disabled model stays
    #: visible in the ranking table but is never picked for any role — this is
    #: the operator's "exclude this model" switch.
    enabled: bool = True
    ctx_size: int = 8192
    is_vlm: bool = False
    supports_video: bool = False
    supports_tools: bool = True
    reasoning_class: str = "standard"
    cost_per_1m: float = 0.0
    is_local: bool = False
    # ── Behaviour axes (0..1, higher = better on that axis) ────────────────
    # Explicit, persisted selection axes so the harness can apply a POLICY:
    # orchestration wants `intelligence`, atomic workers want `speed`/`cost`.
    intelligence: float = 0.0
    speed: float = 0.0
    cost_score: float = 0.0
    # ── Purpose / skill axes (0..1, default 0.5 = neutral) ─────────────────
    # The operator-facing scoring surface. Auto mode fills these from
    # derivation / internet knowledge; a manual edit LOCKS the key so auto
    # never overwrites the operator's value.
    purposes: Dict[str, float] = dataclasses.field(default_factory=_default_purposes)
    purposes_locked: List[str] = dataclasses.field(default_factory=list)
    #: The operator's declared default in the wizard profile — a strong signal
    #: that this model is the one they actually want for collaboration.
    is_default: bool = False
    #: Operator-pinned rank (1-based). When set, this model is ordered by
    #: ``manual_rank`` BEFORE every auto-ranked model — the manual override
    #: always wins over the computed pertinence order. None = auto.
    manual_rank: Optional[int] = None
    rank: int = 0
    pertinence: float = 0.0
    role_scores: Dict[str, float] = dataclasses.field(default_factory=dict)
    source: str = "profile"
    notes: str = ""

    def purpose(self, key: str) -> float:
        """Purpose score 0..1 (defaults to the neutral 0.5 when unknown)."""
        v = (self.purposes or {}).get(key)
        try:
            return max(0.0, min(1.0, float(v))) if v is not None else _PURPOSE_DEFAULT
        except (TypeError, ValueError):
            return _PURPOSE_DEFAULT

    def set_purpose(self, key: str, value: Optional[float]) -> None:
        """Set a purpose score. A number LOCKS the axis (auto will not
        overwrite it); ``None`` unlocks it back to auto."""
        if key not in PURPOSE_KEYS:
            return
        if not self.purposes:
            self.purposes = _default_purposes()
        if value is None:
            self.purposes.pop(key, None)
            if key in self.purposes_locked:
                self.purposes_locked.remove(key)
            return
        try:
            v = max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return
        self.purposes[key] = round(v, 3)
        if key not in self.purposes_locked:
            self.purposes_locked.append(key)

    def is_purpose_locked(self, key: str) -> bool:
        return key in (self.purposes_locked or [])

    @property
    def quality_tier(self) -> str:
        """Coarse capability tier used for display + tie-breaking."""
        if self.reasoning_class == "frontier" or self.ctx_size >= 200_000:
            return "frontier"
        if self.reasoning_class == "strong" or self.ctx_size >= 65_536:
            return "strong"
        if self.reasoning_class == "standard" or self.ctx_size >= 16_384:
            return "standard"
        return "minimal"

    def score_breakdown(self) -> List[Dict[str, Any]]:
        """Transparent per-role contribution table for the ``pertinence`` score.

        Lets the UI explain WHY a model ranks where it does instead of showing
        an opaque number. Purely derived (not persisted).
        """
        rs = self.role_scores or {}
        weights = {"planner": 0.26, "coder": 0.26, "reasoner": 0.16,
                   "tool": 0.08, "vision": 0.08, "text": 0.06,
                   "security": 0.05, "scouting": 0.05}
        rows = [
            {"label": role, "weight": w, "value": round(rs.get(role, 0.0), 3),
             "contribution": round(w * rs.get(role, 0.0), 4)}
            for role, w in weights.items()
        ]
        for key in PURPOSE_KEYS:
            rows.append({
                "label": f"purpose:{key}", "weight": 1.0,
                "value": round(self.purpose(key), 3),
                "contribution": round(self.purpose(key), 4),
            })
        bonus = 0.0
        if self.supports_tools:
            bonus += 0.03
        if self.cost_per_1m <= 0.2:
            bonus += 0.02
        if getattr(self, "is_default", False):
            bonus += 0.04
        rows.append({"label": "bonuses", "weight": 1.0, "value": round(bonus, 3),
                     "contribution": round(bonus, 4)})
        return rows

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelCapability":
        known = {f.name for f in dataclasses.fields(cls)}
        payload = {k: v for k, v in (d or {}).items() if k in known}
        cap = cls(**payload)
        if not isinstance(cap.role_scores, dict):
            cap.role_scores = {}
        if not isinstance(cap.purposes, dict):
            cap.purposes = _default_purposes()
        else:
            cap.purposes = {str(k): v for k, v in cap.purposes.items() if k in PURPOSE_KEYS}
        if not isinstance(cap.purposes_locked, list):
            cap.purposes_locked = [str(k) for k in (cap.purposes_locked or [])]
        return cap


@dataclasses.dataclass
class ModelRankingConfig:
    """The persisted multi-agent strategy (active or revoked, editable)."""

    version: int = RANKING_SCHEMA_VERSION
    mode: str = RANKING_MODE_ACTIVE
    generated_at: float = 0.0
    harness_model: str = ""
    orchestrator_model: str = ""
    models: List[ModelCapability] = dataclasses.field(default_factory=list)
    internet: Dict[str, Any] = dataclasses.field(default_factory=dict)
    limits: Dict[str, Any] = dataclasses.field(default_factory=dict)
    provenance: Dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.mode == RANKING_MODE_ACTIVE and bool(self.active_models())

    def by_alias(self) -> Dict[str, ModelCapability]:
        return {m.alias: m for m in self.models}

    def ranked(self) -> List[ModelCapability]:
        """Models in display order: manual-pinned first, then auto rank."""
        def _key(m: ModelCapability):
            mr = getattr(m, "manual_rank", None)
            if mr:
                return (0, mr, -(m.pertinence or 0.0), m.alias)
            return (1, m.rank or 10**6, -(m.pertinence or 0.0), m.alias)
        return sorted(self.models, key=_key)

    def set_manual_rank(self, alias: str, position: Optional[int]) -> bool:
        """Pin ``alias`` to 1-based ``position`` (None clears the pin).

        Ranking the models by hand is an unambiguous request to USE the
        ranking, so it also (re)activates a revoked config.
        """
        for m in self.models:
            if m.alias == alias:
                m.manual_rank = int(position) if position else None
                m.source = "manual"
                if self.mode != RANKING_MODE_ACTIVE:
                    self.mode = RANKING_MODE_ACTIVE
                return True
        return False

    def next_manual_rank(self, alias: str) -> int:
        """A free manual position to pin ``alias`` at the bottom of the pins."""
        used = [m.manual_rank for m in self.models
                if getattr(m, "manual_rank", None) and m.alias != alias]
        return (max(used) + 1) if used else 1

    def move_manual(self, alias: str, delta: int) -> bool:
        """Move ``alias`` up (delta<0) or down (delta>0) in the manual order.

        Works even when the model is not yet pinned: the first move pins the
        whole current display order so the direction is always meaningful.
        """
        order = [m.alias for m in self.ranked()]
        if alias not in order:
            return False
        # Materialise the manual order for every model involved so the move
        # is stable, then swap neighbours.
        for i, a in enumerate(order, start=1):
            for m in self.models:
                if m.alias == a and m.manual_rank is None:
                    m.manual_rank = i
        idx = order.index(alias)
        new_idx = max(0, min(len(order) - 1, idx + delta))
        if new_idx == idx:
            return False
        order.insert(new_idx, order.pop(idx))
        for i, a in enumerate(order, start=1):
            for m in self.models:
                if m.alias == a:
                    m.manual_rank = i
        # Moving models by hand = the operator wants this ranking used.
        if self.mode != RANKING_MODE_ACTIVE:
            self.mode = RANKING_MODE_ACTIVE
        return True

    def clear_manual_ranks(self) -> None:
        for m in self.models:
            m.manual_rank = None

    def active_models(self) -> List[ModelCapability]:
        """The subset the harness may draw from (``enabled`` models), ranked."""
        return [m for m in self.ranked() if m.enabled]

    def best_for(self, role: str, exclude: Optional[Iterable[str]] = None) -> Optional[ModelCapability]:
        excluded = set(exclude or ())
        candidates = [m for m in self.active_models() if m.alias not in excluded]
        if not candidates:
            return None
        return max(candidates, key=lambda m: (m.role_scores.get(role, 0.0), -m.rank))

    def most_intelligent(self, exclude: Optional[Iterable[str]] = None) -> Optional[ModelCapability]:
        """The strongest model on the intelligence axis — the orchestrator pick."""
        excluded = set(exclude or ())
        candidates = [m for m in self.active_models() if m.alias not in excluded]
        if not candidates:
            return None
        return max(candidates, key=lambda m: (m.intelligence, m.pertinence, -m.rank))

    def best_worker(self, exclude: Optional[Iterable[str]] = None,
                    tier: str = "fastest") -> Optional[ModelCapability]:
        """Least capable-but-adequate model for an atomic worker step.

        ``tier`` = "fastest" (speed-weighted) or "cheapest" (cost-weighted);
        a model that cannot hold a decent context is skipped so we don't hand
        a real task to a 4k toy.
        """
        excluded = set(exclude or ())
        pool = [m for m in self.active_models() if m.alias not in excluded]
        if not pool:
            return None
        if tier == "cheapest":
            pool.sort(key=lambda m: (m.cost_score, m.speed, m.intelligence), reverse=True)
        else:
            pool.sort(key=lambda m: (m.speed, m.cost_score, m.intelligence), reverse=True)
        return pool[0]

    def set_purpose(self, alias: str, key: str, value: Optional[float]) -> bool:
        """Set (or clear, with None) a purpose axis on a model — MANUAL."""
        for m in self.models:
            if m.alias == alias:
                m.set_purpose(key, value)
                m.source = "manual"
                if self.mode != RANKING_MODE_ACTIVE:
                    self.mode = RANKING_MODE_ACTIVE
                return True
        return False

    def best_for_purpose(self, key: str,
                         exclude: Optional[Iterable[str]] = None) -> Optional[ModelCapability]:
        """The enabled model with the highest score on a purpose axis
        (e.g. ``coding``, ``text_writing``, ``security``, ``scouting``)."""
        excluded = set(exclude or ())
        pool = [m for m in self.active_models() if m.alias not in excluded]
        if not pool:
            return None
        return max(pool, key=lambda m: (m.purpose(key), -m.rank))

    def next_tier_up(self, after: ModelCapability,
                     exclude: Optional[Iterable[str]] = None) -> Optional[ModelCapability]:
        """The next-stronger model after ``after`` — the escalation step when a
        worker model's staged work is refused."""
        excluded = set(exclude or ()) | {after.alias}
        candidates = [m for m in self.active_models() if m.alias not in excluded]
        stronger = [m for m in candidates if m.intelligence > after.intelligence]
        if stronger:
            return min(stronger, key=lambda m: (m.intelligence, -m.rank))
        # No strictly stronger model: fall back to the most intelligent left.
        return self.most_intelligent(exclude=excluded)

    def resolve_model(self, wanted: str, fallback_role: str = "planner") -> Optional[ModelCapability]:
        if wanted:
            hit = self.by_alias().get(wanted)
            # A explicitly-named model is honoured ONLY if it is enabled: an
            # excluded model must never be drawn, even by name.
            if hit is not None and hit.enabled:
                return hit
        return self.best_for(fallback_role)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "mode": self.mode,
            "generated_at": self.generated_at,
            "harness_model": self.harness_model,
            "orchestrator_model": self.orchestrator_model,
            "models": [m.to_dict() for m in self.models],
            "internet": self.internet,
            "limits": self.limits,
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelRankingConfig":
        d = d or {}
        return cls(
            version=int(d.get("version") or RANKING_SCHEMA_VERSION),
            mode=str(d.get("mode") or RANKING_MODE_ACTIVE),
            generated_at=float(d.get("generated_at") or 0.0),
            harness_model=str(d.get("harness_model") or ""),
            orchestrator_model=str(d.get("orchestrator_model") or ""),
            models=[ModelCapability.from_dict(m) for m in (d.get("models") or []) if isinstance(m, dict)],
            internet=dict(d.get("internet") or {}),
            limits=dict(d.get("limits") or {}),
            provenance=dict(d.get("provenance") or {}),
        )

    def revoke(self) -> None:
        self.mode = RANKING_MODE_REVOKED

    def activate(self) -> None:
        self.mode = RANKING_MODE_ACTIVE

    def edit_model(self, alias: str, **changes) -> bool:
        known = {f.name for f in dataclasses.fields(ModelCapability)}
        for m in self.models:
            if m.alias == alias:
                for k, v in changes.items():
                    if k in known and k != "alias":
                        setattr(m, k, v)
                m.source = "manual"
                # Any manual edit means the operator is curating this ranking
                # — make sure it is not left revoked.
                if self.mode != RANKING_MODE_ACTIVE:
                    self.mode = RANKING_MODE_ACTIVE
                return True
        return False


# ── Context-size asset ───────────────────────────────────────────────────────
_ctx_cache: Optional[Dict[str, Any]] = None


def _load_ctx_sizes() -> Dict[str, Any]:
    global _ctx_cache
    if _ctx_cache is not None:
        return _ctx_cache
    candidates = [
        Path(__file__).resolve().parent.parent / "assets" / "models_ctx_sizes.json",
        Path(__file__).resolve().parent / "assets" / "models_ctx_sizes.json",
    ]
    for p in candidates:
        try:
            if p.is_file():
                _ctx_cache = json.loads(p.read_text(encoding="utf-8"))
                return _ctx_cache
        except Exception:
            continue
    _ctx_cache = {}
    return _ctx_cache


def lookup_ctx_size(model_name: str, default: int = 8192) -> int:
    """Resolve a model's context size from the shipped asset (exact→alias→prefix)."""
    if not model_name:
        return default
    data = _load_ctx_sizes()
    name = str(model_name).strip()
    exact = data.get("exact") or {}
    if name in exact:
        return int(exact[name])
    low = name.lower()
    for k, v in exact.items():
        if k.lower() == low:
            return int(v)
    aliases = data.get("aliases") or {}
    if name in aliases:
        return lookup_ctx_size(aliases[name], default)
    for k, v in aliases.items():
        if k.lower() == low:
            return lookup_ctx_size(v, default)
    prefix = data.get("prefix") or {}
    best_prefix = ""
    for k in prefix:
        if low.startswith(k.lower()) and len(k) > len(best_prefix):
            best_prefix = k
    if best_prefix:
        return int(prefix[best_prefix])

    # Vendor-prefixed assets ("qwen/qwen2.5-vl-72b-instruct", "meta-llama/…"):
    # a local profile is often named without its vendor prefix. Probe the
    # common vendor namespace by suffix/name match as a last resort.
    for vendor in ("qwen/", "meta-llama/", "google/", "mistralai/", "microsoft/",
                   "deepseek/", "moonshotai/", "x-ai/", "z-ai/", "thudm/",
                   "nousresearch/", "nvidia/", "cohere/", "amazon/", "arcee-ai/"):
        for k in exact:
            if k.lower().startswith(vendor) and k.lower()[len(vendor):] == low:
                return int(exact[k])
        for k in prefix:
            if k.lower().startswith(vendor) and low.startswith(k.lower()[len(vendor):]):
                return int(prefix[k])
    return default


# ── Profile normalization ────────────────────────────────────────────────────
def _first(d: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    low = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        lk = k.lower()
        if lk in low and low[lk] not in (None, ""):
            return low[lk]
    return default


def _coerce_bool(v: Any, default: bool = False) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return default


def _coerce_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


# Remote API models routinely expose >=32k context even when the local asset has
# no entry for their (often vendor-invented) name — "DeepSeekV4.1Flash", "LOLLMS".
# A 8192 floor would demote every unknown remote model to the bottom of the
# ranking, so unknown NON-local models get a conservative 32k floor instead.
_REMOTE_CTX_FLOOR = 32_768
_LOCAL_CTX_FLOOR = 8_192


def probe_profile(alias: str, profile: Dict[str, Any], binding_name: str = "") -> ModelCapability:
    """Turn one configured model profile dict into a ``ModelCapability``."""
    p = profile if isinstance(profile, dict) else {}
    model_name = str(_first(p, "model_name", "model", "name", default=alias) or alias)
    binding = str(_first(p, "binding_name", "binding", "binding_alias", default=binding_name) or "")
    # `forced_context_size` is the canonical sdk/lollms profile field name — it
    # MUST be checked or every profile declaring only that key falls back to the
    # asset lookup and gets the wrong context window.
    declared_ctx = _coerce_int(_first(
        p, "forced_context_size", "ctx_size", "context_size", "n_ctx",
        "max_tokens", "max_context_size", default=0,
    ))
    _is_local_binding = bool(re.search(
        r"(?:local|ollama|llama[-_]?cpp|vllm|sglang|openllm|zoo)", binding or alias,
        re.IGNORECASE,
    ))
    ctx = declared_ctx if declared_ctx > 0 else lookup_ctx_size(
        model_name, _LOCAL_CTX_FLOOR if _is_local_binding else _REMOTE_CTX_FLOOR)

    hay = f"{model_name} {alias} {binding}"

    is_vlm = _coerce_bool(_first(p, "is_vlm", "vision", "supports_vision", default=False)) \
        or bool(_VLM_PATTERNS.search(hay))
    supports_video = _coerce_bool(_first(p, "supports_video", "video", default=False)) \
        or bool(_VIDEO_PATTERNS.search(hay))
    supports_tools = _coerce_bool(_first(p, "supports_tools", "tools", "tool_calling", default=True))

    if _REASONER_PATTERNS.search(hay) or ctx >= 200_000:
        reasoning_class = "frontier" if ctx >= 200_000 else "strong"
    elif ctx >= 65_536:
        reasoning_class = "strong"
    elif ctx >= 16_384:
        reasoning_class = "standard"
    else:
        reasoning_class = "minimal"

    is_local = _is_local_binding or bool(re.search(
        r"(?:local|ollama|llama[-_]?cpp|vllm|sglang|openllm|zoo)", hay, re.IGNORECASE))

    cost = 0.0
    for pat, val in _COST_HINTS:
        if pat.search(hay):
            cost = val
            break

    cap = ModelCapability(
        alias=alias, model_name=model_name, binding_name=binding, ctx_size=ctx,
        is_vlm=is_vlm, supports_video=supports_video, supports_tools=supports_tools,
        reasoning_class=reasoning_class, cost_per_1m=cost, is_local=is_local, source="profile",
        is_default=_coerce_bool(_first(p, "is_default", "default", default=False)),
    )
    cap.role_scores = compute_role_scores(cap)
    cap.pertinence = round(compute_pertinence(cap), 3)
    return cap


def compute_role_scores(cap: ModelCapability) -> Dict[str, float]:
    """Score a model (0..1) for each collaboration role."""
    hay = f"{cap.model_name} {cap.alias} {cap.binding_name}"
    ctx_score = min(1.0, max(0.15, (cap.ctx_size / 200_000) ** 0.5))
    reasoning_boost = {"minimal": 0.2, "standard": 0.5, "strong": 0.8, "frontier": 1.0}.get(
        cap.reasoning_class, 0.5
    )
    tool_score = 0.9 if cap.supports_tools else 0.2

    # Vision: a *dedicated* VLM (named …-vl / vision / pixtral / llava) outranks a
    # generic multimodal model for image-heavy delegation; a plain text model
    # scores low. This keeps `best_for("vision")` pointed at a real VLM.
    is_dedicated_vlm = cap.is_vlm and bool(re.search(
        r"(?:[-_]vl\b|vlm|vision|pixtral|llava|internvl|multimodal|kimi[-_]?vl|"
        r"minicpm.*v|glm[-_]?4\.?1?v)", hay, re.IGNORECASE))
    if is_dedicated_vlm:
        vision_score = 1.0
    elif cap.is_vlm:
        vision_score = 0.82
    else:
        vision_score = 0.1

    code_hint = 1.0 if _CODER_PATTERNS.search(hay) else (
        0.75 if cap.reasoning_class in ("strong", "frontier") else 0.5
    )
    # Cost only matters for the summarizer role (cheap models do the digesting).
    cheap = 1.0 if cap.cost_per_1m <= 0.2 else (0.7 if cap.cost_per_1m <= 2.0 else 0.35)

    # ── Behaviour axes (derived, 0..1, higher = better on that axis) ────────
    # intelligence: reasoning strength + context + size hints.
    cap.intelligence = round(min(1.0, 0.70 * reasoning_boost + 0.25 * ctx_score
                                 + (0.05 if cap.supports_tools else 0.0)), 3)
    # speed: local & small models answer fast; frontier remote ones are slower.
    speed_base = 0.9 if cap.is_local else 0.55
    if cap.reasoning_class == "frontier":
        speed_base -= 0.25
    elif cap.reasoning_class == "strong":
        speed_base -= 0.12
    if cap.ctx_size and cap.ctx_size > 200_000 and cap.is_local:
        speed_base -= 0.10
    cap.speed = round(max(0.05, min(1.0, speed_base)), 3)
    # cost_score: 1.0 = free/cheap, 0.0 = expensive per 1M tokens.
    if cap.is_local or cap.cost_per_1m <= 0.0:
        cap.cost_score = 1.0
    else:
        cap.cost_score = round(max(0.05, min(1.0, 1.0 / (1.0 + cap.cost_per_1m))), 3)

    # ── Purpose axes: AUTO values for every axis the operator has NOT locked ─
    # An operator-set (locked) purpose is never overwritten by auto derivation.
    if not cap.purposes:
        cap.purposes = _default_purposes()
    _auto = {
        "intelligence": cap.intelligence,
        "speed": cap.speed,
        "cost": cap.cost_score,
        "coding": min(1.0, 0.6 * code_hint + 0.25 * reasoning_boost + 0.15 * ctx_score),
        # text/writing: a general language model is good here; a pure coder is
        # not ideal — coding names get a small penalty.
        "text_writing": min(1.0, 0.55 * reasoning_boost + 0.30 * ctx_score
                            + (0.15 if _CODER_PATTERNS.search(hay) is None else -0.05)),
        "security": min(1.0, 0.45 * reasoning_boost + 0.25 * ctx_score
                        + (0.30 if _SECURITY_PATTERNS.search(hay) else 0.0)),
        "scouting": min(1.0, 0.40 * reasoning_boost + 0.30 * ctx_score
                        + 0.30 * (cap.speed or 0.5)),
    }
    for _k, _v in _auto.items():
        if not cap.is_purpose_locked(_k):
            cap.purposes[_k] = round(max(0.0, min(1.0, _v)), 3)

    p_int = cap.purpose("intelligence")
    p_speed = cap.purpose("speed")
    p_cost = cap.purpose("cost")
    p_code = cap.purpose("coding")
    p_text = cap.purpose("text_writing")
    p_sec = cap.purpose("security")
    p_scout = cap.purpose("scouting")

    return {
        "planner": round(min(1.0, 0.50 * p_int + 0.30 * ctx_score + 0.20 * tool_score), 3),
        "coder": round(min(1.0, 0.70 * p_code + 0.15 * p_int + 0.15 * ctx_score), 3),
        "reasoner": round(min(1.0, 0.75 * p_int + 0.15 * ctx_score + 0.10 * tool_score), 3),
        "vision": round(min(1.0, 0.85 * vision_score + 0.15 * p_int), 3),
        "tool": round(min(1.0, 0.75 * tool_score + 0.15 * p_int + 0.10 * ctx_score), 3),
        "summarizer": round(min(1.0, 0.55 * p_speed + 0.25 * p_cost + 0.20 * p_text), 3),
        "text": round(min(1.0, 0.70 * p_text + 0.20 * p_int + 0.10 * ctx_score), 3),
        "security": round(min(1.0, 0.80 * p_sec + 0.20 * p_int), 3),
        "scouting": round(min(1.0, 0.70 * p_scout + 0.30 * p_speed), 3),
    }


def compute_pertinence(cap: ModelCapability) -> float:
    """Overall relevance of a model for multi-agent collaboration (0..1)."""
    rs = cap.role_scores or compute_role_scores(cap)
    core = (0.26 * rs.get("planner", 0.0) + 0.26 * rs.get("coder", 0.0)
            + 0.16 * rs.get("reasoner", 0.0) + 0.08 * rs.get("tool", 0.0)
            + 0.08 * rs.get("vision", 0.0) + 0.06 * rs.get("text", 0.0)
            + 0.05 * rs.get("security", 0.0) + 0.05 * rs.get("scouting", 0.0))
    if cap.supports_tools:
        core += 0.03
    if cap.cost_per_1m <= 0.2:
        core += 0.02
    # The profile the operator declared as DEFAULT gets a small nudge: it is
    # their deliberate choice and should stay near the top unless another
    # model is clearly more capable.
    if getattr(cap, "is_default", False):
        core += 0.04
    return max(0.0, min(1.0, core))


def rank_capabilities(capabilities: List[ModelCapability]) -> List[ModelCapability]:
    """Assign pertinence, rank and role-leader bonuses in place."""
    for cap in capabilities:
        if not cap.role_scores:
            cap.role_scores = compute_role_scores(cap)
        cap.pertinence = round(compute_pertinence(cap), 3)

    ordered = sorted(
        capabilities,
        key=lambda c: (-c.pertinence, -c.ctx_size, c.cost_per_1m, c.alias),
    )

    # Role-leader bonus: nudge ONLY the role whose top score is not already
    # saturated, so a generalist that happens to score high everywhere cannot
    # steal a role (e.g. "vision") from its dedicated specialist.
    for role in _ROLE_WEIGHTS:
        if not ordered:
            break
        leader = max(ordered, key=lambda c: c.role_scores.get(role, 0.0))
        cur = leader.role_scores.get(role, 0.0)
        if cur < 0.9:
            leader.role_scores[role] = round(min(1.0, cur + 0.02), 3)

    # Operator-pinned models first (in their manual order), then the rest by
    # their computed pertinence order. `manual_rank` always wins.
    pinned = sorted(
        (c for c in ordered if getattr(c, "manual_rank", None)),
        key=lambda c: (c.manual_rank, -c.pertinence, c.alias),
    )
    auto = [c for c in ordered if not getattr(c, "manual_rank", None)]
    final = pinned + auto
    for i, cap in enumerate(final, start=1):
        cap.rank = i
    return final


def build_capabilities(
    model_profiles: Dict[str, Any],
    binding_resolver: Optional[Callable[[str], str]] = None,
    default_binding: str = "",
) -> List[ModelCapability]:
    """Probe every configured model profile into a ranked capability list."""
    caps: List[ModelCapability] = []
    for alias, profile in (model_profiles or {}).items():
        binding = ""
        if binding_resolver is not None:
            try:
                binding = binding_resolver(alias) or ""
            except Exception:
                binding = ""
        caps.append(probe_profile(alias, profile if isinstance(profile, dict) else {}, binding or default_binding))
    return rank_capabilities(caps)


# ── Optional internet enrichment ─────────────────────────────────────────────
ENRICHMENT_PROMPT = (
    "You are a model-capability analyst. For EACH model below, return a single "
    "JSON object (no prose, no markdown) mapping the exact model name to an object "
    "with these keys: ctx_size (int), is_vlm (bool), supports_video (bool), "
    "supports_tools (bool), reasoning_class ('minimal'|'standard'|'strong'|'frontier'), "
    "cost_per_1m (float, USD), notes (short str), and a 'purposes' object scoring "
    "0..1 these axes: intelligence, speed, cost, coding, text_writing, security, "
    "scouting (a plain text-LLM is strong at text_writing, weak at coding; a coder "
    "model is the reverse; a security-tuned model scores high on security).\n"
    "Models:\n{models}\n"
)


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        parsed = json.loads(t)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    start, end = t.find("{"), t.rfind("}")
    if 0 <= start < end:
        try:
            parsed = json.loads(t[start:end + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def enrich_with_internet(
    capabilities: List[ModelCapability],
    llm_call: Callable[[str], str],
    sources: Optional[List[str]] = None,
    max_models: int = 40,
    verbose: bool = True,
    on_log: Optional[Callable[[str, str], None]] = None,
) -> Tuple[List[ModelCapability], Dict[str, Any]]:
    """Optionally refine capabilities via an LLM call + public knowledge.

    When ``verbose`` is True (the default) this narrates its progress — the
    models being asked, the LLM round-trip timing, and every capability that
    actually changed — so the operator can follow the internet enrichment in
    the CLI/GUI log instead of staring at a silent pause.
    """
    def _say(kind: str, msg: str) -> None:
        """Best-effort coloured narration (never breaks a headless caller).

        ``on_log(kind, msg)`` (when supplied) receives every line verbatim so
        callers can surface progress in a UI log pane or capture it in tests.
        """
        if on_log is not None:
            try:
                on_log(kind, msg)
            except Exception:
                pass
        if not verbose:
            return
        try:
            from ascii_colors import ASCIIColors
            fn = getattr(ASCIIColors, kind, None) or getattr(ASCIIColors, "info")
            fn(msg)
        except Exception:
            pass

    _t0 = time.time()
    meta: Dict[str, Any] = {
        "enabled": True, "sources": list(sources or ["model_knowledge"]),
        "asked": 0, "updated": 0, "error": None,
    }
    if not capabilities:
        _say("info", "🔎 Internet ranking: no models to enrich — skipping.")
        return capabilities, meta

    names = [c.model_name or c.alias for c in capabilities[:max_models]]
    meta["asked"] = len(names)
    _say("info",
         f"🌐 Internet ranking: asking the LLM about {len(names)} model(s) "
         f"[sources: {', '.join(meta['sources'])}]…")
    _preview = ", ".join(names[:10]) + (f" … (+{len(names) - 10} more)" if len(names) > 10 else "")
    _say("info", f"   Models: {_preview}")

    prompt = ENRICHMENT_PROMPT.format(models="\n".join(f"- {n}" for n in names))
    _say("gray", f"   ⏳ Sending enrichment prompt ({len(prompt)} chars)…")
    try:
        reply = llm_call(prompt)
    except Exception as ex:
        meta["error"] = f"{type(ex).__name__}: {ex}"
        _say("warning", f"   ⚠️ Internet ranking LLM call failed: {meta['error']}")
        return capabilities, meta

    _reply_chars = len(reply or "")
    _say("info", f"   ✅ LLM replied ({_reply_chars} chars, {time.time() - _t0:.1f}s) — parsing…")
    data = _extract_json_object(reply or "")
    if not data:
        meta["error"] = "enrichment reply was not parseable JSON"
        _say("warning", "   ⚠️ Enrichment reply was NOT parseable JSON — capabilities unchanged.")
        if reply:
            _say("gray", f"   ↳ reply head: {str(reply)[:200]!r}")
        return capabilities, meta

    by_name: Dict[str, ModelCapability] = {}
    for c in capabilities:
        by_name[(c.model_name or "").lower()] = c
        by_name[c.alias.lower()] = c

    unmatched: List[str] = []
    for raw_name, payload in data.items():
        if not isinstance(payload, dict):
            unmatched.append(str(raw_name))
            continue
        cap = by_name.get(str(raw_name).lower())
        if cap is None:
            unmatched.append(str(raw_name))
            continue

        changes: List[str] = []
        if payload.get("ctx_size"):
            old = cap.ctx_size
            cap.ctx_size = _coerce_int(payload["ctx_size"], cap.ctx_size)
            if cap.ctx_size != old:
                changes.append(f"ctx {old}→{cap.ctx_size}")
        for fld in ("is_vlm", "supports_video", "supports_tools"):
            if fld in payload:
                old = getattr(cap, fld)
                setattr(cap, fld, _coerce_bool(payload[fld], old))
                if getattr(cap, fld) != old:
                    changes.append(f"{fld} {old}→{getattr(cap, fld)}")
        if payload.get("reasoning_class") in ("minimal", "standard", "strong", "frontier"):
            old = cap.reasoning_class
            cap.reasoning_class = payload["reasoning_class"]
            if cap.reasoning_class != old:
                changes.append(f"reasoning {old}→{cap.reasoning_class}")
        if payload.get("cost_per_1m") is not None:
            try:
                new_cost = float(payload["cost_per_1m"])
                old = cap.cost_per_1m
                cap.cost_per_1m = new_cost
                if cap.cost_per_1m != old:
                    changes.append(f"cost {old}→{new_cost}")
            except Exception:
                pass
        if payload.get("notes"):
            new_notes = str(payload["notes"])[:300]
            if new_notes != cap.notes:
                changes.append(f"notes={new_notes!r}")
            cap.notes = new_notes
        # Purpose axes from the internet reply (auto mode). A MANUAL (locked)
        # axis is never overwritten — the operator's value always wins.
        _purp = payload.get("purposes")
        if isinstance(_purp, dict):
            for _k, _v in _purp.items():
                if _k not in PURPOSE_KEYS or cap.is_purpose_locked(_k):
                    continue
                try:
                    _val = max(0.0, min(1.0, float(_v)))
                except (TypeError, ValueError):
                    continue
                if abs(_val - cap.purpose(_k)) > 0.001:
                    changes.append(f"{_k} {cap.purpose(_k):.2f}→{_val:.2f}")
                if not cap.purposes:
                    cap.purposes = _default_purposes()
                cap.purposes[_k] = round(_val, 3)
                # Mark the internet-decided axis as locked so the subsequent
                # compute_role_scores() auto-derivation does not overwrite it.
                if _k not in cap.purposes_locked:
                    cap.purposes_locked.append(_k)

        cap.source = "internet"
        cap.role_scores = compute_role_scores(cap)
        meta["updated"] += 1
        _say("success",
             f"   • {cap.alias} ({cap.model_name or '-'}): "
             + (", ".join(changes) if changes else "capabilities confirmed (no change)"))

    if unmatched:
        _say("warning",
             f"   ⚠️ {len(unmatched)} reply entr{'y' if len(unmatched) == 1 else 'ies'} "
             f"did not match a ranked model: {', '.join(unmatched[:8])}"
             + (f" … (+{len(unmatched) - 8})" if len(unmatched) > 8 else ""))

    rank_capabilities(capabilities)
    _say("info",
         f"🏁 Internet ranking done: {meta['updated']}/{meta['asked']} model(s) enriched "
         f"in {time.time() - _t0:.1f}s.")
    return capabilities, meta


# ── Strategy building ────────────────────────────────────────────────────────
DEFAULT_LIMITS: Dict[str, Any] = {
    "max_orchestrator_rounds": 12,
    "max_worker_rounds": 6,
    "max_agents_per_turn": 6,
    "max_total_rounds": 80,
    "worker_extend_rounds": 3,
    "enable_findings_index": True,
    "enable_communication_hub": True,
}


def build_ranking_config(
    model_profiles: Dict[str, Any],
    binding_resolver: Optional[Callable[[str], str]] = None,
    llm_call: Optional[Callable[[str], str]] = None,
    enable_internet: bool = False,
    limits: Optional[Dict[str, Any]] = None,
) -> ModelRankingConfig:
    """Build a complete ranking strategy from the configured model profiles."""
    caps = build_capabilities(model_profiles, binding_resolver=binding_resolver)
    internet_meta: Dict[str, Any] = {"enabled": False, "sources": [], "asked": 0, "updated": 0, "error": None}
    if enable_internet and llm_call is not None and caps:
        caps, internet_meta = enrich_with_internet(caps, llm_call)

    merged_limits = dict(DEFAULT_LIMITS)
    if limits:
        merged_limits.update({k: v for k, v in limits.items() if v is not None})

    cfg = ModelRankingConfig(
        mode=RANKING_MODE_ACTIVE, generated_at=time.time(), models=caps,
        internet=internet_meta, limits=merged_limits,
        provenance={
            "generated_by": "lollms_agentic.model_ranking",
            "profile_count": len(model_profiles or {}),
            "config_id": f"ma_{uuid.uuid4().hex[:10]}",
        },
    )
    best = cfg.best_for("planner")
    if best:
        cfg.harness_model = best.alias
        cfg.orchestrator_model = best.alias
    return cfg


def reprocess_config(
    cfg: ModelRankingConfig,
    model_profiles: Optional[Dict[str, Any]] = None,
    binding_resolver: Optional[Callable[[str], str]] = None,
    llm_call: Optional[Callable[[str], str]] = None,
    enable_internet: bool = False,
) -> ModelRankingConfig:
    """Re-run capability probing + ranking while keeping operator overrides."""
    manual = {m.alias: dataclasses.replace(m) for m in cfg.models if m.source == "manual"}
    # The operator's include/exclude choice must survive a reprocess, even for
    # models whose capabilities were never manually edited (source == "profile").
    prev_enabled = {m.alias: m.enabled for m in cfg.models}
    if model_profiles:
        rebuilt = build_capabilities(model_profiles, binding_resolver=binding_resolver)
    else:
        rebuilt = rank_capabilities([dataclasses.replace(m) for m in cfg.models])

    prev_manual_rank = {
        m.alias: getattr(m, "manual_rank", None) for m in cfg.models
    }
    for m in rebuilt:
        if m.alias in prev_enabled:
            m.enabled = prev_enabled[m.alias]
        # The operator's manual rank pin survives ANY reprocess, regardless of
        # how the model's capabilities were sourced.
        if prev_manual_rank.get(m.alias):
            m.manual_rank = prev_manual_rank[m.alias]
        if m.alias in manual:
            prev = manual[m.alias]
            for f in dataclasses.fields(ModelCapability):
                if f.name == "alias":
                    continue
                # `binding_name` / `model_name` describe WHERE the model lives
                # (derived from the live profile). A manual *capability* edit
                # (ctx_size, role weights, …) must not freeze a STALE binding
                # snapshot in place — that would keep drawing the model through
                # a wrong/invalid binding forever (e.g. deepseek pinned to
                # llama_cpp_server after its profile was rebound to lollms).
                if f.name in ("binding_name", "model_name"):
                    continue
                setattr(m, f.name, getattr(prev, f.name))
            m.role_scores = compute_role_scores(m)
            m.pertinence = round(compute_pertinence(m), 3)

    if enable_internet and llm_call is not None and rebuilt:
        rebuilt, internet_meta = enrich_with_internet(rebuilt, llm_call)
        cfg.internet = internet_meta
    else:
        cfg.internet = {"enabled": False, "sources": [], "asked": 0, "updated": 0, "error": None}

    rank_capabilities(rebuilt)
    cfg.models = rebuilt
    cfg.generated_at = time.time()
    cfg.version = RANKING_SCHEMA_VERSION
    for attr, role in (("harness_model", "planner"), ("orchestrator_model", "planner")):
        cur = getattr(cfg, attr)
        if not cur or cur not in cfg.by_alias():
            best = cfg.best_for(role)
            setattr(cfg, attr, best.alias if best else "")
    return cfg


def sync_config_with_profiles(
    cfg: ModelRankingConfig,
    model_profiles: Optional[Dict[str, Any]] = None,
    binding_resolver: Optional[Callable[[str], str]] = None,
) -> Tuple[ModelRankingConfig, bool]:
    """Reconcile a saved ranking with the currently configured model profiles.

    The ranking is a *snapshot*: when the operator adds, renames, or removes a
    model profile the saved JSON goes stale and the new model never appears in
    the active-model selector. This helper compares the live profile aliases
    with the ranked aliases and, on any drift, rebuilds the capabilities from
    the live profiles (via :func:`reprocess_config`, which preserves ``enabled``
    flags and manual overrides). Returns ``(cfg, changed)``.

    A no-op when the aliases already match (or when no profiles are supplied),
    so it is cheap to call on every menu open / redraw.
    """
    if not model_profiles:
        return cfg, False
    live = {str(k) for k in model_profiles.keys()}
    ranked = {m.alias for m in cfg.models}
    if live == ranked:
        # Alias sets match — but the ranking can still be STALE on the binding
        # each model is drawn through (e.g. a profile was rebound from a local
        # llama_cpp binding to a remote lollms one, or a sibling-profile alias
        # was repaired). Compare the ranked binding against the live profile's
        # binding and reprocess on any drift.
        def _live_binding(alias: str) -> str:
            prof = model_profiles.get(alias) or {}
            if binding_resolver is not None:
                try:
                    return str(binding_resolver(alias) or prof.get("binding_name") or "")
                except Exception:
                    pass
            return str(prof.get("binding_name") or "")
        bindings_match = all(
            (m.binding_name or "") == _live_binding(m.alias)
            for m in cfg.models
            if isinstance(m, ModelCapability)
        )
        if bindings_match:
            return cfg, False
    updated = reprocess_config(
        cfg,
        model_profiles=model_profiles,
        binding_resolver=binding_resolver,
    ) if cfg.models else build_ranking_config(
        model_profiles, binding_resolver=binding_resolver,
    )
    return updated, True


# ── Persistence ──────────────────────────────────────────────────────────────
def load_config(path: Optional[Path] = None) -> ModelRankingConfig:
    p = Path(path) if path else MODEL_RANKING_PATH
    if not p.is_file():
        return ModelRankingConfig()
    try:
        return ModelRankingConfig.from_dict(json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return ModelRankingConfig()


def save_config(cfg: ModelRankingConfig, path: Optional[Path] = None) -> Path:
    """Persist the ranking strategy atomically, degrading gracefully.

    On Windows a second lollms-code process (or an editor/antivirus scan) can
    hold ``multi_agent_ranking.json`` open: ``os.replace`` then raises
    ``PermissionError`` and would blow up the whole config menu. Fall back to a
    plain overwrite, and if even that is denied just report the failure without
    raising — the caller's in-memory config is still correct.
    """
    p = Path(path) if path else MODEL_RANKING_PATH
    payload = json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        try:
            tmp.replace(p)
        except OSError:
            p.write_text(payload, encoding="utf-8")
            try:
                tmp.unlink()
            except OSError:
                pass
    except OSError as ex:
        from ascii_colors import ASCIIColors
        ASCIIColors.warning(
            f"[ModelRanking] could not persist {p}: {ex} — "
            "the ranking stays in memory for this session."
        )
    return p


def export_config(cfg: ModelRankingConfig, path: Path) -> Path:
    return save_config(cfg, Path(path))


def import_config(path: Path) -> ModelRankingConfig:
    return load_config(Path(path))


def summarize_config(cfg: ModelRankingConfig) -> str:
    if not cfg.models:
        return f"mode={cfg.mode} (no models ranked)"
    enabled = cfg.active_models()
    top = enabled[:3]
    top_txt = ", ".join(f"#{m.rank} {m.alias} ({m.pertinence:.2f})" for m in top) or "none"
    return (f"mode={cfg.mode} models={len(enabled)}/{len(cfg.models)} enabled "
            f"top=[{top_txt}] harness={cfg.harness_model or '-'}")
