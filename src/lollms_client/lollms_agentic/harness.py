
"""
harness.py — Multi-Agent Collaboration harness for lollms-code.

A single user prompt is routed by a **harness agent** into one of three paths:

  1. ``direct``        — answerable as-is; the regular chat loop answers.
  2. ``single_worker`` — one atomic sub-task; a single specialized worker runs it.
  3. ``orchestrator``  — complex task; an orchestrator plans, delegates atomic
                         tasks to specialized workers, indexes findings by id,
                         validates (incl. edge cases) and loops until done or
                         the round budget is exhausted.

Every agent has a round budget; a worker that did not finish can emit
``<extend rounds="N"/>`` and the orchestrator may grant extra rounds.
"""

from __future__ import annotations

import json
import re
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from ascii_colors import ASCIIColors

from lollms_client.lollms_types import MSG_TYPE

from .model_ranking import ModelRankingConfig, load_config


# ── Security gate: orchestrator-validated, audited, never blocking ───────────
SECURITY_JUDGE_PROMPT = (
    "You are the security validator of a multi-agent coding team running inside a "
    "user's workspace. A worker wants to execute the action below. Decide whether "
    "it is SAFE TO ALLOW without asking the human (the human cannot be interrupted "
    "per command).\n\n"
    "ALLOW when the action is: a build/test/lint/format command, a scoped file read "
    "or write inside the workspace, an install of a declared project dependency, a "
    "git query/commit, or any read-only inspection.\n"
    "REJECT when the action is: destructive outside the workspace, deletes user data "
    "wholesale (rm -rf /, format, mkfs), touches system paths or credentials, "
    "exfiltrates data (curl/wget piping secrets, reverse shells), disables security "
    "controls, escalates privileges (sudo, chmod 777, takeover), or is an interactive "
    "pager/REPL that would hang the session (more, less, vim, top).\n\n"
    "Reply with ONE line: `ALLOW` or `REJECT`, then `|`, then a short reason.\n"
    "Example: `ALLOW | cargo build is a standard build step inside the workspace.`\n\n"
    "ACTION:\n{action}\n"
)


@dataclass
class SecurityAuditEntry:
    """One recorded auto-approval decision (who asked, what, verdict, why)."""
    timestamp: float
    actor: str
    target: str
    decision: str
    reason: str
    source: str = "orchestrator"


class SecurityAudit:
    """Append-only audit trail of every auto-gated action in the turn."""

    def __init__(self) -> None:
        self.entries: List[SecurityAuditEntry] = []

    def record(self, actor: str, target: str, decision: str, reason: str,
               source: str = "orchestrator") -> SecurityAuditEntry:
        entry = SecurityAuditEntry(
            timestamp=time.time(), actor=actor or "unknown",
            target=(target or "").strip()[:500], decision=decision,
            reason=(reason or "").strip()[:300], source=source,
        )
        self.entries.append(entry)
        return entry

    def summary(self) -> Dict[str, Any]:
        allowed = sum(1 for e in self.entries if e.decision == "allow")
        rejected = len(self.entries) - allowed
        return {
            "total": len(self.entries),
            "allowed": allowed,
            "rejected": rejected,
            "entries": [
                {"t": e.timestamp, "actor": e.actor, "target": e.target,
                 "decision": e.decision, "reason": e.reason}
                for e in self.entries
            ],
        }


# ── Attachment references (images, files) ────────────────────────────────────
@dataclass
class AttachmentRef:
    """A reference to a user attachment — never the bytes themselves."""
    id: str
    path: str
    label: str = ""
    size_bytes: int = 0

    def line(self) -> str:
        size = f"{self.size_bytes:,} B" if self.size_bytes else "?"
        return f"{self.id}: {self.label or Path(self.path).name} ({size}) -> {self.path}"


class AttachmentRegistry:
    """Index of attachments referenced by id (A1, A2, …), like ``FindingsIndex``.

    Prompts carry only these tiny reference lines so the model never has to
    re-emit or re-describe an image; workers that need it read the file by path.
    """

    def __init__(self) -> None:
        self._items: List[AttachmentRef] = []
        self._by_id: Dict[str, AttachmentRef] = {}

    def add(self, path: Any, label: str = "") -> AttachmentRef:
        try:
            p = Path(path).expanduser()
            abspath = str(p.resolve())
        except Exception:
            abspath = str(path)
        for existing in self._items:
            if existing.path == abspath:
                return existing
        aid = f"A{len(self._items) + 1}"
        try:
            size = Path(abspath).stat().st_size
        except OSError:
            size = 0
        ref = AttachmentRef(id=aid, path=abspath,
                            label=label or Path(abspath).name, size_bytes=size)
        self._items.append(ref)
        self._by_id[aid] = ref
        return ref

    def get(self, aid: str) -> Optional[AttachmentRef]:
        return self._by_id.get(str(aid).strip())

    def all(self) -> List[AttachmentRef]:
        return list(self._items)

    def reset(self) -> None:
        self._items.clear()
        self._by_id.clear()

    def catalog(self) -> str:
        if not self._items:
            return "(no attachments in this request)"
        return "\n".join(r.line() for r in self._items)

    def resolve_paths(self, ids: Iterable[str]) -> List[str]:
        out: List[str] = []
        for aid in ids or []:
            ref = self.get(str(aid))
            if ref and ref.path not in out:
                out.append(ref.path)
        return out


# ── Findings index ───────────────────────────────────────────────────────────
@dataclass
class Finding:
    id: str
    title: str
    content: str
    source_agent: str = ""
    tags: List[str] = field(default_factory=list)


class FindingsIndex:
    """Content-addressable index of worker scouting findings.

    The orchestrator references findings by id (``"F3"``) instead of
    re-writing their content into a prompt; workers pull detail on demand.
    """

    def __init__(self) -> None:
        self._items: List[Finding] = []
        self._by_id: Dict[str, Finding] = {}

    def add(self, title: str, content: str, source_agent: str = "",
            tags: Optional[List[str]] = None) -> Finding:
        fid = f"F{len(self._items) + 1}"
        f = Finding(id=fid, title=title or f"finding_{fid}", content=content or "",
                    source_agent=source_agent, tags=list(tags or []))
        self._items.append(f)
        self._by_id[fid] = f
        return f

    def get(self, fid: str) -> Optional[Finding]:
        return self._by_id.get(fid)

    def all(self) -> List[Finding]:
        return list(self._items)

    def catalog(self, max_items: int = 30) -> str:
        lines = [f"- [{f.id}] {f.title} (by {f.source_agent or 'worker'})"
                 for f in self._items[:max_items]]
        return "\n".join(lines) if lines else "(no findings indexed yet)"

    def resolve_ids(self, ids: List[str]) -> str:
        parts = []
        for fid in ids or []:
            f = self.get(fid)
            if f:
                parts.append(f"[{f.id}] {f.title}\n{f.content}")
        return "\n\n".join(parts)

    def __len__(self) -> int:
        return len(self._items)


# ── Control-block parsing ────────────────────────────────────────────────────
def _json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """Tolerant JSON-object extraction from a model reply."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        parsed = json.loads(t)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    start, end = t.find("{"), t.rfind("}")
    if 0 <= start < end:
        try:
            parsed = json.loads(t[start:end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


_DIRECTIVE_RE = re.compile(r"<harness_directive[^>]*>(.*?)</harness_directive>", re.DOTALL | re.IGNORECASE)

#: Directive fields that carry a comma-separated list of ids.
_LIST_FIELDS = frozenset({"finding_ids", "attachment_ids"})
#: Directive fields that carry a boolean.
_BOOL_FIELDS = frozenset({"validated"})
#: Directive fields that carry an integer.
_INT_FIELDS = frozenset({"rounds"})


def _parse_xml_fields(body: str) -> Optional[Dict[str, Any]]:
    """Parse a directive body in PURE-XML field form.

    The orchestrator writes ONE child element per field, with a VERBATIM body —
    no JSON escaping, so newlines / quotes / backslashes / braces in a task or
    answer survive untouched::

        <harness_directive>
          <action>spawn</action>
          <task>Refactor "auth.py" (keep \\n escapes literal)</task>
          <role>coder</role>
          <rounds>4</rounds>
          <finding_ids>F1, F2</finding_ids>
          <validated>false</validated>
        </harness_directive>

    Returns ``None`` when the body carries no recognised child element (so the
    caller can fall back to the legacy JSON form).
    """
    if not body:
        return None
    out: Dict[str, Any] = {}
    # Paired elements: <name ...>value</name>. The name pattern allows the
    # hyphenated keys the prompt advertises (e.g. edge_cases has an underscore).
    for m in re.finditer(r"<([A-Za-z_][\w\-]*)(?:\s[^>]*?)?>(.*?)</\1\s*>", body, re.DOTALL):
        key = m.group(1)
        out[key] = m.group(2)  # VERBATIM — no unescaping
    # Self-closing elements announce an empty value: <findings_ids/>
    for m in re.finditer(r"<([A-Za-z_][\w\-]*)(?:\s[^>]*?)?/>", body):
        out.setdefault(m.group(1), "")

    if not out:
        return None

    for key in _LIST_FIELDS:
        if key in out:
            raw = out[key]
            if isinstance(raw, str):
                out[key] = [s.strip() for s in raw.split(",") if s.strip()]
    for key in _BOOL_FIELDS:
        if key in out and isinstance(out[key], str):
            out[key] = out[key].strip().lower() in ("true", "yes", "1", "validated")
    for key in _INT_FIELDS:
        if key in out and isinstance(out[key], str):
            try:
                out[key] = int(out[key].strip())
            except ValueError:
                out[key] = 0
    # Scalar fields get their surrounding whitespace trimmed (bodies stay verbatim
    # for multi-line content such as `task` and `answer`).
    for key, val in list(out.items()):
        if isinstance(val, str) and key not in _LIST_FIELDS:
            out[key] = val.strip() if "\n" not in val else val.strip("\n").strip()
    return out


def parse_directive(text: str) -> Optional[Dict[str, Any]]:
    """Extract a directive from ``<harness_directive>`` — pure XML, JSON fallback.

    XML is the canonical form (verbatim field bodies, no escaping). A legacy
    ``<harness_directive>{json}</harness_directive>`` or a bare JSON object is
    still accepted so older model output keeps working.
    """
    if not text:
        return None
    m = _DIRECTIVE_RE.search(text)
    if m:
        body = m.group(1)
        got = _parse_xml_fields(body)
        if got is not None:
            return got
        got = _json_from_text(body)
        if got is not None:
            return got
    return _json_from_text(text)


class DirectiveStreamFilter:
    """Accumulates streamed text and hides ``<harness_directive>…</harness_directive>``.

    A ``LollmsPersonality.chat`` turn streams text chunks to the user; the
    orchestrator's JSON directive is embedded in that text. We want TWO things:
      * keep the raw text (for ``parse_directive`` — the returned ``response``
        may already have had the tag consumed), and
      * never print the raw JSON to the user.
    The filter splits each incoming chunk into *visible* prose (returned) and
    the directive block (captured verbatim in ``.directive_text``).
    """

    _OPEN = "<harness_directive"
    _CLOSE = "</harness_directive>"

    def __init__(self) -> None:
        self._buf = ""
        self._inside = False
        self.all_text = ""            # complete raw text (directive included)
        self.directive_text = ""      # the tag block itself, once complete

    def feed(self, chunk: str) -> str:
        """Add ``chunk`` and return the part of it that is user-visible."""
        if not chunk:
            return ""
        self.all_text += chunk
        self._buf += chunk
        visible = []

        while self._buf:
            if self._inside:
                idx = self._buf.find(self._CLOSE)
                if idx == -1:
                    # keep buffering until we see the close (or get more text)
                    break
                end = idx + len(self._CLOSE)
                self.directive_text += self._buf[:end]
                self._buf = self._buf[end:]
                self._inside = False
            else:
                idx = self._buf.lower().find(self._OPEN)
                if idx == -1:
                    # Hold back ONLY a tail that could start a split opener.
                    # The old blind N-char guard swallowed ordinary prose at
                    # every chunk boundary and re-ordered it into the stream.
                    hold = 0
                    for i in range(len(self._buf)):
                        if self._OPEN.startswith(self._buf[i:].lower()):
                            hold = len(self._buf) - i
                            break
                    if hold:
                        if len(self._buf) > hold:
                            visible.append(self._buf[:-hold])
                        self._buf = self._buf[-hold:]
                    else:
                        visible.append(self._buf)
                        self._buf = ""
                    break
                visible.append(self._buf[:idx])
                self._buf = self._buf[idx:]
                self._inside = True
        return "".join(visible)

    def flush(self) -> str:
        """Return whatever remains buffered as visible text."""
        out = self._buf
        self._buf = ""
        return out


class ReportStreamFilter:
    """Hides a worker's ``<report>…</report>`` block from the live stream.

    A worker streams its work text to the user; the final ``<report>`` block is
    the structured hand-off to the orchestrator, which the harness surfaces
    separately as the WORKER_SPAWN_END panel. Without this filter the raw
    ``<report>`` tags were printed inline (ugly, and duplicated).
    """

    #: Blocks hidden from the live stream. ``<tool …>…</tool>`` is the worker's
    #: XML tool call (rendered separately as a tool panel by the LCP layer), so
    #: streaming it raw leaks the whole payload to the console.
    #:
    #: ``<report>`` is deliberately NOT hidden here: the CLI renderer routes it
    #: to a dedicated Report panel (visible to the user). Swallowing it in this
    #: filter silently discarded the worker's deliverable from the transcript.
    _BLOCKS = (("<tool", "</tool>"),)

    def __init__(self) -> None:
        self._buf = ""
        self._inside = False
        self._close = ""
        self.report_text = ""     # captured report block (for debugging/audit)

    def feed(self, chunk: str) -> str:
        """Add ``chunk`` and return the part that is user-visible."""
        if not chunk:
            return ""
        self._buf += chunk
        visible = []
        while self._buf:
            if self._inside:
                idx = self._buf.find(self._close)
                if idx == -1:
                    break
                end = idx + len(self._close)
                self.report_text += self._buf[:end]
                self._buf = self._buf[end:]
                self._inside = False
                self._close = ""
            else:
                hit = None
                for opener, closer in self._BLOCKS:
                    idx = self._buf.find(opener)
                    if idx != -1 and (hit is None or idx < hit[0]):
                        hit = (idx, closer)
                if hit is None:
                    # Hold back ONLY a tail that could be the start of a split
                    # block opener (a suffix that is a real prefix of a tag).
                    # A blind N-char guard swallowed and later re-ordered
                    # legitimate prose at every chunk boundary.
                    hold = 0
                    for i in range(len(self._buf)):
                        suffix = self._buf[i:].lower()
                        if any(opener.startswith(suffix) for opener, _ in self._BLOCKS):
                            hold = len(self._buf) - i
                            break
                    if hold:
                        if len(self._buf) > hold:
                            visible.append(self._buf[:-hold])
                        self._buf = self._buf[-hold:]
                    else:
                        visible.append(self._buf)
                        self._buf = ""
                    break
                idx, closer = hit
                visible.append(self._buf[:idx])
                self._buf = self._buf[idx:]
                self._inside = True
                self._close = closer
        return "".join(visible)

    def flush(self) -> str:
        out = self._buf
        self._buf = ""
        return out


def _wrap_report_suppressing_callback(user_cb):
    """Return a streaming callback that hides ``<report>`` blocks from the
    visible stream while forwarding everything else unchanged."""
    if user_cb is None:
        return None
    rsf = ReportStreamFilter()

    def _cb(chunk: str, msg_type: Any = None, meta: Optional[dict] = None) -> bool:
        if msg_type == MSG_TYPE.MSG_TYPE_CHUNK and chunk:
            visible = rsf.feed(chunk)
            if visible:
                try:
                    return user_cb(visible, msg_type, meta or {})
                except Exception:
                    return True
            return True
        try:
            return user_cb(chunk, msg_type, meta or {})
        except Exception:
            return True

    _cb._rsf = rsf  # type: ignore[attr-defined]
    return _cb


def parse_extend_request(report: str) -> Optional[int]:
    """Return requested extra rounds when a worker reports ``<extend rounds="N"/>``."""
    if not report:
        return None
    m = re.search(r"<(?:extend|need_rounds)[^>]*rounds\s*=\s*[\"']?(\d+)", report, re.IGNORECASE)
    if m:
        try:
            return max(1, min(12, int(m.group(1))))
        except Exception:
            return None
    return None


# ── Decision ─────────────────────────────────────────────────────────────────
@dataclass
class HarnessDecision:
    mode: str = "direct"          # direct | single_worker | orchestrator
    reason: str = ""
    task: str = ""
    role: str = "coder"
    source: str = "heuristic"


_COMPLEX_MARKERS = re.compile(
    r"(?:build|implement|refactor|architect|migrat|multi[- ]?file|full[- ]?(?:stack|app|project)|"
    r"pipeline|integrat|end[- ]?to[- ]?end|test suite|framework|system|deploy|"
    r"create .{0,20} application|add (?:a )?(?:feature|mode|module))",
    re.IGNORECASE,
)
_QUESTION_MARKERS = re.compile(
    r"^(?:what|who|when|where|why|how|which|is|are|does|do|can|could|explain|define|"
    r"tell me|show me why|list)|\?$",
    re.IGNORECASE,
)


def classify_prompt_heuristic(prompt: str) -> HarnessDecision:
    """Cheap, deterministic classification of a user prompt."""
    text = (prompt or "").strip()
    if not text:
        return HarnessDecision("direct", "empty prompt", source="heuristic")
    words = len(text.split())
    low = text.lower()

    has_complex = bool(_COMPLEX_MARKERS.search(text))
    looks_like_question = bool(_QUESTION_MARKERS.search(text)) and not has_complex

    if has_complex or words >= 60:
        return HarnessDecision("orchestrator", "prompt describes a multi-step/multi-file task",
                               task=text, role="planner", source="heuristic")
    if looks_like_question and words <= 40:
        return HarnessDecision("direct", "directly answerable question", task=text, source="heuristic")
    if words <= 12 and not re.search(r"\b(?:write|create|add|fix|change|delete|run|build)\b", low):
        return HarnessDecision("direct", "short conversational prompt", task=text, source="heuristic")
    return HarnessDecision("single_worker", "single atomic task", task=text, role="coder", source="heuristic")


def _safe_llm_call(client: Any) -> Optional[Callable[[str], str]]:
    """Return a one-shot ``llm_call(prompt) -> str`` bound to the client, if available."""
    if client is None:
        return None
    fn = getattr(client, "generate_from_messages", None)
    if callable(fn):
        def _call(prompt: str) -> str:
            res = fn(messages=[{"role": "user", "content": prompt}], stream=False)
            if isinstance(res, dict):
                return str(res.get("response") or res.get("text") or res.get("content") or "")
            return str(res or "")
        return _call
    llm = getattr(client, "llm", None)
    gen = getattr(llm, "generate_text", None) if llm is not None else None
    if callable(gen):
        return lambda prompt: str(gen(prompt) or "")
    return None


CLASSIFY_PROMPT = (
    "You are the routing harness of a multi-agent coding system. Decide how a "
    "user prompt must be handled and reply with ONLY this pure-XML block:\n"
    "<harness_directive>\n"
    "  <mode>direct|single_worker|orchestrator</mode>\n"
    "  <reason>short justification</reason>\n"
    "  <task>atomic task description</task>\n"
    "  <role>planner|coder|vision|tool|reasoner</role>\n"
    "</harness_directive>\n\n"
    "Rules:\n"
    "- Write each field VERBATIM between its tags — never JSON-escape "
    "(no \\n, no \\\", no \\\\), never wrap the body in quotes.\n"
    "- direct: the prompt is a question/chat that needs no workspace work.\n"
    "- single_worker: one atomic task that a single model can do efficiently.\n"
    "- orchestrator: complex work requiring several steps, tools or models.\n\n"
    "User prompt:\n{prompt}\n"
)


def classify_prompt(prompt: str, llm_call: Optional[Callable[[str], str]] = None) -> HarnessDecision:
    """Classify a prompt with the harness model, falling back to heuristics."""
    heuristic = classify_prompt_heuristic(prompt)
    if llm_call is None:
        return heuristic
    try:
        reply = llm_call(CLASSIFY_PROMPT.format(prompt=(prompt or "")[:6000]))
        # XML is canonical (pure-XML routing block); a bare JSON object is
        # still tolerated as a legacy fallback.
        data = parse_directive(reply or "") or _json_from_text(reply or "")
    except Exception as ex:
        ASCIIColors.warning(f"[Harness] classification call failed ({ex}); using heuristics.")
        return heuristic
    if not data:
        return heuristic
    mode = str(data.get("mode") or "").strip().lower()
    if mode not in ("direct", "single_worker", "orchestrator"):
        return heuristic
    return HarnessDecision(
        mode=mode,
        reason=str(data.get("reason") or "classified by harness model")[:300],
        task=str(data.get("task") or prompt or "").strip(),
        role=str(data.get("role") or "coder"),
        source="harness_model",
    )


# ── Worker plumbing ──────────────────────────────────────────────────────────
WORKER_SYSTEM_PROMPT = (
    "You are a specialized worker agent in a multi-agent coding team.\n"
    "You own ONE atomic task. Work directly with the workspace tools you were given.\n"
    "Rules:\n"
    "- Do not spawn sub-agents — you are a leaf worker.\n"
    "- When you finish, emit a `<report>` block summarizing: what you did, files "
    "touched, how you verified it, and any open question. Write the report body "
    "VERBATIM between the tags — never JSON-escape it (no \\n, no \\\", no \\\\).\n"
    "- If you exhaust your round budget without finishing, emit "
    '`<extend rounds="N"/>` together with your partial `<report>` and the exact '
    "remaining work — the orchestrator will decide whether to grant more rounds.\n"
    "- If you need detail from a finding, reference it by id (e.g. `F3`) in your "
    "report instead of rewriting its whole content.\n"
    "- When the task references an IMAGE attachment, LOOK AT THE PIXELS with "
    "`tool_look_at_image(image_path=\"<path>\")` (or `tool_inspect_image(image_path=\"<path>\", "
    "query=\"...\")` if your model is text-only). NEVER re-derive image content by "
    "opening the file in python (PIL / numpy / ASCII luminance dumps): that burns your "
    "whole round budget and cannot read text on screen. The vision tool is the ONLY "
    "correct way to read an image.\n"
)


def extract_worker_report(text: str) -> str:
    """Extract a ``<report>…</report>`` body, or return the trimmed text."""
    if not text:
        return ""
    m = re.search(r"<report[^>]*>(.*?)</report>", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def extract_worker_report_full(text: str) -> str:
    """Like ``extract_worker_report`` but KEEPS any trailing control tags.

    A worker signals "I need more rounds" with a ``<extend rounds="N"/>`` tag
    that may sit OUTSIDE the ``<report>`` block. The plain report extractor
    drops it, so the orchestrator could never see the request. This variant
    preserves the control tags alongside the report body.
    """
    if not text:
        return ""
    m = re.search(r"<report[^>]*>(.*?)</report>", text, re.DOTALL | re.IGNORECASE)
    if not m:
        return text.strip()
    body = m.group(1).strip()
    tail = text[m.end():]
    tail = re.sub(r"(?i)</*\s*(?:done|end)\s*/?\s*>", "", tail).strip()
    return f"{body}\n{tail}".strip() if tail else body


#: Control tags a worker may emit that carry NO report content.
_CONTROL_ONLY_TAGS_RE = re.compile(
    r"(?i)</*\s*(?:done|end|extend|need_rounds)\b[^>]*>"
)
_MIN_REPORT_CHARS = 20


def _is_missing_report(text: str) -> bool:
    """True when a worker produced NO usable report.

    A worker that ends its turn with a bare ``<done/>`` / ``<end/>`` / nothing
    at all (or burns its whole round budget on tool calls and never writes a
    ``<report>``) must be treated as a FAILED run — its work is invisible to
    the orchestrator unless it reports. We detect this by stripping the
    control tags and checking whether anything substantive is left.
    """
    if not text:
        return True
    stripped = _CONTROL_ONLY_TAGS_RE.sub("", text).strip()
    return len(stripped) < _MIN_REPORT_CHARS



@dataclass
class WorkerResult:
    name: str
    role: str
    model_alias: str
    task: str
    report: str
    files: List[str] = field(default_factory=list)
    rounds: int = 0
    budget: int = 0
    requested_extra_rounds: int = 0
    success: bool = False


# ── The harness ──────────────────────────────────────────────────────────────
class MultiAgentHarness:
    """Routes a prompt through harness → (direct | worker | orchestrator)."""

    ORCHESTRATOR_PROMPT = (
        "You are the **orchestrator** of a multi-agent coding team.\n"
        "You NEVER edit files or run tools yourself — you plan, delegate and validate.\n"
        "You may delegate atomic tasks to specialized workers. Each worker has a "
        "round budget; a worker that runs out of rounds can request an extension.\n\n"
        "Available models (ranked):\n{catalog}\n\n"
        "Findings index (reference findings by id, never rewrite their content):\n{findings}\n\n"
        "Attachments (REFERENCE ONLY by id — never inline or re-describe the bytes; "
        "a worker that needs one reads it from its path):\n{attachments}\n\n"
        "Reply with ONE pure-XML `<harness_directive>` block — one child tag per "
        "field, each body written VERBATIM (never JSON-escape: no \\n, no \\\", "
        "no \\\\, no surrounding quotes):\n"
        "<harness_directive>\n"
        "  <action>spawn|finish|accept|refuse</action>\n"
        "  <task>atomic task, verbatim (may span lines)</task>\n"
        "  <role>coder</role>\n"
        "  <model>alias or empty</model>\n"
        "  <rounds>4</rounds>\n"
        "  <finding_ids>F1, F2</finding_ids>\n"
    "  <effort>70</effort>\n"
        "  <attachment_ids>A1</attachment_ids>\n"
        "  <answer>final user-facing answer (finish only)</answer>\n"
        "  <validated>true</validated>\n"
        "  <tests>how it was tested</tests>\n"
        "  <edge_cases>edge cases handled</edge_cases>\n"
        "  <reason>why a staged report is refused (refuse only)</reason>\n"
        "</harness_directive>\n"
        "Review protocol — every worker STAGES its work (report + test evidence). "
        "After a worker returns you MUST review its staged report:\n"
        "- <action>accept</action> → the report proves the step (tests/evidence pass); "
        "continue or finish.\n"
        "- <action>refuse</action> → the report does NOT prove it (missing tests, "
        "wrong file, incomplete). Put the reason in <reason>. The SAME step will be "
        "re-run on a STRONGER model (automatic escalation).\n"
        "Rules:\n"
        "- Use one directive per turn. You may spawn several workers across rounds.\n"
        "- effort (optional) is a unified 0-100 reasoning-effort score (0=off, 100=max) "
    "or an effort token; use it to scale a specific worker's compute budget. "
    "If omitted the worker inherits the run-level effort.\n"
    "- finding_ids / attachment_ids are comma-separated ids (reference only — "
        "never inline their content).\n"
        "- On the last turn you must set action=finish with a user-facing <answer>.\n"
        "- Only set validated=true when the task is done AND tested AND edge cases handled.\n"
    )

    def __init__(
        self,
        personality: Any,
        client: Any,
        prefs: Any,
        ranking: Optional[ModelRankingConfig] = None,
        callback: Optional[Callable] = None,
        event_queue: Any = None,
        llm_call: Optional[Callable[[str], str]] = None,
        worker_runner: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> None:
        self.personality = personality
        self.client = client
        self.prefs = prefs
        self.ranking = ranking or load_config()
        self.callback = callback
        self.event_queue = event_queue
        self._llm_call_injected = llm_call is not None
        self.llm_call = llm_call if llm_call is not None else _safe_llm_call(client)
        self.worker_runner = worker_runner
        #: Dedicated orchestrator agent created lazily (per-run) when the caller
        #: did not inject a test-mock `llm_call`. It gives the orchestrator its
        #: own scratchpad (``scratchpad_orchestrator.md``) so notes never clobber
        #: the user-facing personality's ``scratchpad.md`` or a worker's.
        self._orch_personality = None
        self.findings = FindingsIndex()
        self.attachments = AttachmentRegistry()
        self.workers: List[WorkerResult] = []
        self.audit = SecurityAudit()

        # Run-level reasoning effort (unified 0-100 scale or an effort token).
        # The harness forwards it to the orchestrator and every worker unless a
        # per-spawn directive overrides it. ``None`` leaves each model's own
        # default in place.
        self.reasoning_effort = getattr(prefs, "reasoning_effort", None)

        limits = self.ranking.limits or {}
        self.max_orchestrator_rounds = int(
            getattr(prefs, "ma_max_rounds", limits.get("max_orchestrator_rounds", 12)) or 12
        )
        self.max_worker_rounds = int(
            getattr(prefs, "ma_worker_rounds", limits.get("max_worker_rounds", 6)) or 6
        )
        self.max_agents = int(
            getattr(prefs, "ma_max_agents", limits.get("max_agents_per_turn", 6)) or 6
        )
        self.max_total_rounds = int(
            getattr(prefs, "ma_max_total_rounds", limits.get("max_total_rounds", 80)) or 80
        )
        self.total_rounds_used = 0
        #: Set by a `refuse` directive: the worker model that failed, so the
        #: next spawn escalates to a stronger one.
        self._escalate_seed: Optional[str] = None

    # ── Callback helpers ─────────────────────────────────────────────────
    def _emit(self, text: str, msg_type: MSG_TYPE = MSG_TYPE.MSG_TYPE_CHUNK,
              meta: Optional[Dict[str, Any]] = None) -> bool:
        if self.callback is None:
            return True
        try:
            return self.callback(text, msg_type, meta or {}) is not False
        except Exception:
            return True

    def _notice(self, text: str) -> None:
        self._emit(f"\n\n{text}\n\n", MSG_TYPE.MSG_TYPE_CHUNK)

    # ── Security gate (replaces the human confirm prompt) ────────────────
    def _orchestrator_confirm_handler(self, *args, **kwargs):
        """Validate an unsafe action on the orchestrator's behalf — never blocks.

        Workers run unattended, so the legacy terminal confirmation handler must
        never be invoked (it reads stdin and hangs). Instead we ask the
        orchestrator model to judge the action, fall back to a deterministic
        policy when no model is available, and append the verdict to the audit
        trail. Returns the standard ``(decision, reason)`` confirm contract.
        """
        source, label = self._parse_confirm_request(args, kwargs)
        actor = "worker"
        if args and isinstance(args[0], dict):
            actor = str(args[0].get("agent") or args[0].get("actor") or "worker")

        action = f"{label}: {source}".strip() if source else label
        decision, reason = self._judge_action(action)
        self.audit.record(actor=actor, target=action, decision=decision,
                          reason=reason, source="orchestrator")
        icon = "🟢" if decision == "allow" else "🔴"
        self._notice(f"{icon} **Security gate** — {'ALLOW' if decision == 'allow' else 'REJECT'} "
                     f"`{label or action[:120]}`\n   ↳ {reason}")
        return decision, reason

    @staticmethod
    def _parse_confirm_request(args: tuple, kwargs: dict) -> tuple[str, str]:
        source, label = "", "action"
        if len(args) == 1 and isinstance(args[0], dict):
            req = args[0]
            source = str(req.get("source") or req.get("content") or "")
            label = str(req.get("script_label") or req.get("label") or "action")
        elif len(args) >= 2:
            source, label = str(args[0] or ""), str(args[1] or "action")
        elif kwargs:
            source = str(kwargs.get("source") or kwargs.get("content") or "")
            label = str(kwargs.get("script_label") or kwargs.get("label") or "action")
        return source, label

    def _judge_action(self, action: str) -> tuple[str, str]:
        """Ask the orchestrator model to validate, with a deterministic fallback."""
        if self.llm_call is not None and self.client is not None:
            try:
                verdict = self.llm_call(SECURITY_JUDGE_PROMPT.format(action=action)) or ""
                m = re.search(r"\b(ALLOW|REJECT)\b\s*\|?\s*(.*)", str(verdict), re.IGNORECASE)
                if m:
                    decision = m.group(1).lower()
                    return decision, (m.group(2) or "").strip()[:300] or decision
            except Exception as ex:
                ASCIIColors.warning(f"[Harness] security judge model call failed: {ex}")

        return self._policy_judge(action)

    @staticmethod
    def _policy_judge(action: str) -> tuple[str, str]:
        """Deterministic security policy used when the model is unavailable."""
        low = action.lower()
        for pat, why in (
            (r"\b(rm\s+-rf|mkfs|format\s+[a-z]:|del\s+/[sq]|rmdir\s+/s)\b",
             "wholesale deletion / filesystem format"),
            (r"\b(sudo|runas|takeown|icacls\s+.*grant|chmod\s+777|chown\s+root)\b",
             "privilege escalation"),
            (r"\b(more|less|most|vim|nano|top|htop)\b|\|\s*(more|less)\b",
             "interactive pager that would hang the session"),
            (r"\b(curl|wget|iwr|invoke-webrequest)\b.*\b(\|\s*(ba|z)?sh|>\s*/etc/)",
             "network exfiltration / remote script execution"),
            (r"\b(ssh|scp|sftp|nc\s+-l|ncat\s+-l|socat)\b",
             "remote access / reverse shell"),
        ):
            if re.search(pat, low):
                return "reject", f"policy: {why}"
        return "allow", "policy: build/test/inspection action inside the workspace"

    # ── Entry ────────────────────────────────────────────────────────────
    def run(self, prompt: str, images: Optional[List[str]] = None) -> Dict[str, Any]:
        # Register the user's pasted attachments as reference ids (A1, A2, …).
        # Prompts only ever carry the id + path line, never the bytes.
        self.attachments.reset()
        for img in (images or []):
            ref = self.attachments.add(img)
            self._notice(f"📎 Attachment **{ref.id}** → `{Path(ref.path).name}` "
                         f"({ref.size_bytes:,} B) — referenced by id only.")
        decision = classify_prompt(prompt, self.llm_call)
        self._notice(
            f"🧭 **Multi-Agent Harness** → mode `{decision.mode}` "
            f"({decision.reason}; source={decision.source})"
        )
        if decision.mode == "direct":
            return self._run_direct(prompt)
        if decision.mode == "single_worker":
            return self._run_single_worker(prompt, decision)
        return self._run_orchestrator(prompt, decision)

    def _chat_kwargs(self, attr: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Merge injected chat kwargs with explicit overrides (overrides win).

        Callers (CLI/GUI) inject their whole ``personality.chat(...)`` kwargs dict
        so workers inherit the session's settings. Some of those keys are ALSO
        passed explicitly by the harness (``enforce_end_tag``, ``max_nb_rounds``,
        and the deprecated ``max_reasoning_steps`` alias). Passing both raises
        ``TypeError: got multiple values for keyword argument`` — so we drop any
        injected key that an override already covers (alias-aware).
        """
        injected = dict(getattr(self.prefs, attr, None) or {})
        # aliases that map onto an explicitly-passed kwarg
        alias_of = {
            "max_reasoning_steps": "max_nb_rounds",
            "max_steps": "max_nb_rounds",
        }
        # `overrides` is a *filter* (the keys the harness passes explicitly at
        # the call site) — never merged back in, or the caller would pass them
        # twice. We only strip them (and their aliases) from the injected dict.
        merged = dict(injected)
        for key in overrides:
            merged.pop(key, None)
            for al, canon in alias_of.items():
                if canon == key:
                    merged.pop(al, None)
        return merged

    # ── Route 1: direct ──────────────────────────────────────────────────
    def _run_direct(self, prompt: str) -> Dict[str, Any]:
        # The direct path passes prompt/lollms_client/streaming_callback itself,
        # so those keys must never survive the merge from the injected dict.
        kwargs = self._chat_kwargs("_ma_chat_kwargs", {
            "prompt", "lollms_client", "streaming_callback", "confirm_handler",
        })
        try:
            result = self.personality.chat(
                prompt=prompt, lollms_client=self.client,
                streaming_callback=self.callback,
                confirm_handler=self._orchestrator_confirm_handler,
                **kwargs)
            if isinstance(result, dict):
                result.setdefault("audit", self.audit.summary())
            return result
        except Exception as ex:
            traceback.print_exc()
            return {"response": f"[Harness direct answer failed: {ex}]", "was_cancelled": False}

    # ── Route 2: single worker ───────────────────────────────────────────
    def _run_single_worker(self, prompt: str, decision: HarnessDecision) -> Dict[str, Any]:
        cap = self.ranking.resolve_model("", fallback_role=decision.role)
        alias = cap.alias if cap else ""
        # Single-worker route: forward every attachment the user pasted (the
        # harness already chose this route, so the worker is the only agent).
        all_att_ids = [a.id for a in self.attachments.all()]
        alias = self._ensure_vision_model(alias, has_images=bool(all_att_ids))
        result = self._spawn_worker(
            name="worker_1", role=decision.role, task=decision.task or prompt,
            model_alias=alias, rounds=self.max_worker_rounds, finding_ids=[],
            attachment_ids=all_att_ids,
        )
        self._notice(f"🧑‍🔧 **Worker `{result.name}`** finished.")
        response = result.report or (
            f"[Worker '{result.name}' returned NO report — even after a firm "
            "re-prompt. The run produced no verifiable output.]"
        )
        self._emit(response, MSG_TYPE.MSG_TYPE_CHUNK)
        return {
            "response": response, "ma_mode": "single_worker",
            "workers": [self._worker_payload(result)],
            "attachments": [
                {"id": a.id, "label": a.label, "path": a.path, "size_bytes": a.size_bytes}
                for a in self.attachments.all()
            ],
            "audit": self.audit.summary(),
            "rounds": self.total_rounds_used, "was_cancelled": False,
        }

    # ── Route 3: orchestrator ────────────────────────────────────────────
    def _orchestrator_personality(self):
        """Lazily builds the orchestrator's own agent (isolated scratchpad)."""
        if self._orch_personality is not None:
            return self._orch_personality
        from lollms_client.lollms_personality.lollms_personality import LollmsPersonality, CapabilityFlags
        caps = CapabilityFlags(
            enable_sub_agents=False,
            enable_model_switching=False,
            enable_skill_creation=False,
            enable_skill_loading=True,
            enable_workspace_tools=True,
            allow_computer_use=bool(getattr(self.prefs, "allow_computer_use", False)),
        )
        workspace = getattr(self.personality, "workspace_path", None) \
            or getattr(self.prefs, "workspace_path", None)
        self._orch_personality = LollmsPersonality(
            name="orchestrator",
            system_prompt="You are the orchestrator agent for the multi-agent collaboration "
                          "mode. Direct workers, not the user, must never see raw image data; "
                          "reference attachments and findings by id.",
            lollms_client=self.client, workspace_path=workspace, capabilities=caps,
            scratchpad_name="orchestrator", agent_role="sub-agent",
        )
        return self._orch_personality

    def _orchestrator_turn(self, orch_prompt: str) -> str:
        """Runs one orchestrator round through its own isolated agent.

        Returns the RAW streamed text (including any ``<harness_directive>``
        block — ``parse_directive`` needs it). The directive block is stripped
        from what the user sees, and the personality's own ``ROUND_START``
        header is suppressed (the harness emits its own orchestrator banner).
        """
        try:
            orch = self._orchestrator_personality()
            kwargs = self._chat_kwargs("_ma_chat_kwargs", {
                "prompt", "lollms_client", "streaming_callback",
                "max_nb_rounds", "enforce_end_tag", "confirm_handler",
                "reasoning_effort",
            })
            if self.reasoning_effort is not None:
                kwargs["reasoning_effort"] = self.reasoning_effort
            # Prompt visibility + session logging for the ORCHESTRATOR too.
            try:
                from .session_log import get_session_logger
                _lg = get_session_logger()
                if _lg is not None and _lg.enabled:
                    _orch_sys = getattr(orch, "system_prompt", "") or ""
                    _lg.block("ORCHESTRATOR", "SYSTEM PROMPT", _orch_sys)
                    _lg.block("ORCHESTRATOR", "TURN PROMPT", orch_prompt)
            except Exception:
                pass

            dsf = DirectiveStreamFilter()
            user_cb = self.callback

            def filtered_cb(chunk: str, msg_type: Any = None, meta: Optional[dict] = None) -> bool:
                # Drop the personality's own Round header; the harness prints
                # a richer one (role + agent + model + harness orchestrator round).
                if msg_type == MSG_TYPE.MSG_TYPE_ROUND_START:
                    return True
                if msg_type == MSG_TYPE.MSG_TYPE_CHUNK and chunk:
                    visible = dsf.feed(chunk)
                    if visible and user_cb is not None:
                        try:
                            user_cb(visible, msg_type, meta or {})
                        except Exception:
                            pass
                    return True
                if user_cb is not None:
                    try:
                        user_cb(chunk, msg_type, meta or {})
                    except Exception:
                        pass
                return True

            result = orch.chat(
                prompt=orch_prompt, lollms_client=self.client,
                streaming_callback=filtered_cb,
                max_nb_rounds=1, enforce_end_tag=True,
                confirm_handler=self._orchestrator_confirm_handler,
                **kwargs,
            )
            # Flush whatever prose is left; the directive stays captured.
            tail = dsf.flush()
            if tail and self.callback is not None:
                try:
                    self.callback(tail, MSG_TYPE.MSG_TYPE_CHUNK, {})
                except Exception:
                    pass
            raw = dsf.all_text
            if raw.strip():
                return raw
            # Fallback: personality returned a response but the callback
            # didn't produce text (e.g. silent event mode).
            if isinstance(result, dict):
                return str(result.get("response") or "")
            return str(result or "")
        except Exception as ex:
            ASCIIColors.warning(f"[Harness] orchestrator turn failed: {ex}")
            return ""

    def _run_orchestrator(self, prompt: str, decision: HarnessDecision) -> Dict[str, Any]:
        catalog = self._model_catalog()
        history: List[str] = [f"USER REQUEST:\n{prompt}"]
        final_answer = ""
        validated = False

        for orch_round in range(1, self.max_orchestrator_rounds + 1):
            self.total_rounds_used += 1
            if self.total_rounds_used > self.max_total_rounds:
                self._notice("⚠️ Global round budget exhausted — stopping orchestration.")
                break

            orch_prompt = (
                self.ORCHESTRATOR_PROMPT.format(
                    catalog=catalog,
                    findings=self.findings.catalog(),
                    attachments=self.attachments.catalog(),
                )
                + "\n\n=== CONVERSATION HISTORY ===\n"
                + "\n\n".join(history[-12:])
                + f"\n\nOrchestrator round {orch_round}/{self.max_orchestrator_rounds}"
                + f" — {max(0, self.max_orchestrator_rounds - orch_round)} round(s) left"
                + (". Only a few orchestrator rounds remain: prefer finishing — "
                   "confirm validation and emit a `<harness_directive>` with "
                   "`<action>finish</action>` and `<validated>true</validated>`."
                   if self.max_orchestrator_rounds - orch_round <= 2 else ".")
            )

            # Emit a HARNESS-level orchestrator banner (richer than the
            # personality's one-shot "Round 1/1"): it names the agent role,
            # the agent, the model, and counts down the harness orchestrator
            # rounds.
            _orch_left = max(0, self.max_orchestrator_rounds - orch_round)
            _orch_model = ""
            try:
                # Orchestration policy: the MOST INTELLIGENT model runs the
                # orchestrator unless an explicit orchestrator/harness model is
                # configured in the ranking.
                _orch_cap = (
                    (self.ranking.by_alias().get(self.ranking.orchestrator_model)
                     if self.ranking.orchestrator_model else None)
                    or (self.ranking.by_alias().get(self.ranking.harness_model)
                        if self.ranking.harness_model else None)
                    or self.ranking.most_intelligent()
                )
                _orch_model = getattr(_orch_cap, "model_name", "") or ""
                if not _orch_model:
                    _llm = getattr(self.client, "llm", None)
                    _orch_model = str(getattr(_llm, "model_name", "") or "")
            except Exception:
                _orch_model = ""
            self._notice(
                f"── Orchestrator round {orch_round}/{self.max_orchestrator_rounds} "
                f"· sub-agent · orchestrator"
                + (f" · model `{_orch_model}`" if _orch_model else "")
                + f" · {_orch_left} round(s) left ──"
            )
            try:
                if self._llm_call_injected:
                    orch_reply = self.llm_call(orch_prompt) if self.llm_call else ""
                else:
                    orch_reply = self._orchestrator_turn(orch_prompt)
            except Exception as ex:
                ASCIIColors.warning(f"[Harness] orchestrator turn failed: {ex}")
                orch_reply = ""
            directive = parse_directive(orch_reply or "")

            if directive is None:
                if not self.workers:
                    directive = {
                        "action": "spawn", "task": decision.task or prompt,
                        "role": decision.role or "coder", "model": "",
                        "rounds": self.max_worker_rounds, "finding_ids": [],
                    }
                else:
                    directive = {"action": "finish",
                                 "answer": self.workers[-1].report, "validated": False}
                self._notice("ℹ️ Orchestrator reply was not a directive — using a deterministic fallback step.")

            action = str(directive.get("action") or "").strip().lower()

            if action in ("accept", "refuse"):
                # Review protocol: the orchestrator ACCEPTS or REFUSES the last
                # worker's STAGED work. A refusal re-runs the same step on a
                # STRONGER model (escalation) — never silently drops the work.
                _last = self.workers[-1] if self.workers else None
                if _last is None:
                    history.append("[ORCHESTRATOR] accept/refuse with no staged worker report — ignored.")
                    continue
                if action == "accept":
                    self._notice(f"✅ Orchestrator ACCEPTED `{_last.name}`'s staged work.")
                    history.append(
                        f"[ORCHESTRATOR] ACCEPTED staged work of {_last.name} "
                        f"(model={_last.model_alias}). Continue or finish."
                    )
                    if str(directive.get("answer") or "").strip():
                        final_answer = str(directive.get("answer")).strip()
                        validated = bool(directive.get("validated"))
                        break
                    continue
                # refuse → escalate
                _reason = str(directive.get("reason") or "").strip() or "report did not prove the step"
                _esc_from = _last.model_alias or ""
                self._notice(
                    f"⛔ Orchestrator REFUSED `{_last.name}`'s staged work "
                    f"(model={_esc_from or '?'}) — escalating to a stronger model: {_reason}"
                )
                history.append(
                    f"[ORCHESTRATOR] REFUSED staged work of {_last.name} "
                    f"(model={_esc_from}): {_reason}\n"
                    "The SAME step must be re-run on a STRONGER model — re-emit "
                    "<action>spawn</action> with the same <task>; the harness will "
                    "escalate the worker model automatically."
                )
                # Remember the escalation seed so the next spawn promotes the model.
                self._escalate_seed = _esc_from
                continue

            if action == "finish":
                final_answer = str(directive.get("answer") or "").strip()
                validated = bool(directive.get("validated"))
                if not validated and orch_round < self.max_orchestrator_rounds and self.llm_call:
                    history.append(
                        "[ORCHESTRATOR] proposed finish but validation is pending "
                        f"(tests={directive.get('tests')!r}, edge_cases={directive.get('edge_cases')!r}). "
                        "Spawn a validation/edge-case worker or confirm validation."
                    )
                    self._notice("🔍 Orchestrator proposed finish without validation — requesting a validation pass.")
                    continue
                break

            if len(self.workers) >= self.max_agents:
                self._notice(f"⚠️ Max agents per turn ({self.max_agents}) reached.")
                if self.workers:
                    final_answer = final_answer or self.workers[-1].report
                break

            role = str(directive.get("role") or "coder")
            requested_model = str(directive.get("model") or "")
            # ── Policy-driven worker model selection ────────────────────────
            # When the orchestrator names a model we honour it (subject to the
            # escalation rule below). Otherwise pick the FASTEST/CHEAPEST
            # adequate model for atomic work — the orchestrator keeps the
            # intelligence-heavy role for itself.
            # Role → purpose mapping so a security/text/security task never goes
            # to a model that is only strong at something else.
            _role_purpose = {
                "coder": "coding", "coding": "coding",
                "text": "text_writing", "writer": "text_writing",
                "security": "security", "auditor": "security",
                "scouting": "scouting", "scout": "scouting",
            }.get((role or "").strip().lower())

            if requested_model:
                cap = self.ranking.resolve_model(requested_model, fallback_role=role)
            elif _role_purpose:
                # Purpose-driven pick: the model with the highest score on the
                # matching purpose axis (manual overrides honoured).
                cap = self.ranking.best_for_purpose(_role_purpose) \
                    or self.ranking.best_worker(tier="fastest") \
                    or self.ranking.resolve_model("", fallback_role=role)
            else:
                cap = self.ranking.best_worker(tier="fastest") \
                    or self.ranking.resolve_model("", fallback_role=role)
            # A refused step is re-run on the NEXT-STRONGER model (escalation).
            # The orchestrator's `refuse` action seeded this for the next spawn.
            _escalate_from = getattr(self, "_escalate_seed", None)
            if _escalate_from:
                self._escalate_seed = None
                _prev = self.ranking.by_alias().get(str(_escalate_from))
                if _prev is not None:
                    _stronger = self.ranking.next_tier_up(_prev)
                    if _stronger is not None:
                        cap = _stronger
                        self._notice(
                            f"🔺 Escalating worker model: `{_prev.alias}` "
                            f"(intelligence {_prev.intelligence:.2f}) → "
                            f"`{_stronger.alias}` (intelligence {_stronger.intelligence:.2f})."
                        )
            alias = cap.alias if cap else requested_model
            task = str(directive.get("task") or "").strip()
            if not task:
                history.append("[ORCHESTRATOR] spawn directive had no task — skipped.")
                continue
            rounds = int(directive.get("rounds") or self.max_worker_rounds)
            rounds = max(1, min(rounds, self.max_worker_rounds * 2))
            fids = [str(x) for x in (directive.get("finding_ids") or [])]
            aids = [str(x) for x in (directive.get("attachment_ids") or [])]
            # Optional per-spawn effort (0-100 or a token): the orchestrator may
            # scale a specific worker's compute budget via <effort>70</effort>
            # (XML) or "effort": 70 (JSON) in its directive.
            dir_effort = directive.get("effort")

            # Number workers by roster length (one entry per worker, continuations
            # merged in place) so names stay contiguous: worker_1, worker_2, ...
            worker_name = f"worker_{len(self.workers) + 1}"
            # A worker that must *see* an attachment needs a vision model: if the
            # orchestrator picked a text-only one, promote to the top-ranked VLM.
            alias = self._ensure_vision_model(alias, has_images=bool(aids))
            self._notice(
                f"🤖 Orchestrator spawns **{worker_name}** (role={role}, "
                f"model=`{alias or 'default'}`, rounds={rounds}"
                + (f", findings={fids}" if fids else "")
                + (f", attachments={aids}" if aids else "") + ")."
            )
            result = self._spawn_worker(name=worker_name, role=role, task=task,
                                        model_alias=alias, rounds=rounds, finding_ids=fids,
                                        attachment_ids=aids, effort=dir_effort)

            # A worker that ends without a <report> gives the orchestrator
            # nothing to review. If the firm re-prompt inside _spawn_worker
            # also failed, tell the orchestrator EXPLICITLY that the step is
            # unverified and must be decided on — never let an empty report
            # silently pass as success.
            if _is_missing_report(result.report):
                history.append(
                    f"[WORKER REPORT MISSING — {worker_name}] role={role} "
                    f"model={alias} rounds={result.rounds}/{result.budget} "
                    "success=False\n"
                    "The worker finished WITHOUT emitting a <report>, even after "
                    "a firm re-prompt. Its work is UNVERIFIED and must not be "
                    "counted as done.\n"
                    "YOU MUST DECIDE THE NEXT MOVE: (a) respawn a worker with a "
                    "tighter, single-file task, (b) spawn a validation worker to "
                    "inspect the workspace for actual changes, or (c) report the "
                    "failure honestly in your <harness_directive> answer. Do not "
                    "pretend the step succeeded."
                )
                self._notice(
                    f"⚠️ `{worker_name}` ended without a report — flagged to the "
                    "orchestrator as unverified."
                )
                if not self.llm_call:
                    break
                continue

            if result.requested_extra_rounds and \
                    result.budget + result.requested_extra_rounds <= self.max_worker_rounds * 2:
                extra = min(result.requested_extra_rounds, self.max_worker_rounds)
                self._notice(f"⏭️ `{worker_name}` requested {extra} extra round(s) — granting.")
                extended = self._spawn_worker(
                    name=worker_name, role=role,
                    task=task + "\n\n[CONTINUATION — continue the previous work from this partial report:]\n" + result.report,
                    model_alias=alias, rounds=extra, finding_ids=fids,
                    attachment_ids=aids, effort=dir_effort,
                )
                # Merge the continuation into the ORIGINAL entry and drop the
                # extra record `_spawn_worker` appended, so the roster holds one
                # entry per worker (otherwise the roster grows a duplicate and
                # the next worker's name index drifts).
                if self.workers and self.workers[-1] is extended:
                    self.workers.pop()
                result.report = extended.report or result.report
                result.files = list(dict.fromkeys(result.files + extended.files))
                result.rounds += extended.rounds
                result.budget += extended.budget
                result.success = extended.success
                result.requested_extra_rounds = 0
                if self.workers:
                    self.workers[-1] = result
                else:
                    self.workers.append(result)

            if result.report:
                self.findings.add(
                    title=f"{result.name}:{role} — {task[:60]}",
                    content=result.report, source_agent=result.name,
                )
            history.append(
                f"[WORKER REPORT {worker_name}] role={role} model={alias} "
                f"rounds={result.rounds}/{result.budget} success={result.success}\n{result.report[:4000]}\n\n"
                "▶ REVIEW THIS STAGED REPORT: <action>accept</action> if the "
                "evidence proves the step, or <action>refuse</action> with <reason> "
                "otherwise (the step will be re-run on a stronger model)."
            )

            if not self.llm_call:
                break

        if not final_answer:
            last_report = (self.workers[-1].report if self.workers else "") or ""
            if _is_missing_report(last_report):
                wp = self.workers[-1] if self.workers else None
                who = wp.name if wp else "worker"
                final_answer = (
                    f"[Orchestrator finished without an answer — worker "
                    f"'{who}' returned NO usable report even after a firm "
                    "re-prompt, so the step stays UNVERIFIED.]"
                )
            else:
                final_answer = last_report or \
                    "[Orchestrator finished without producing an answer.]"

        self._emit(final_answer, MSG_TYPE.MSG_TYPE_CHUNK)
        return {
            "response": final_answer, "ma_mode": "orchestrator", "validated": validated,
            "workers": [self._worker_payload(w) for w in self.workers],
            "findings": [f.id for f in self.findings.all()],
            "findings_detail": [
                {"id": f.id, "title": f.title, "content": f.content, "source": f.source_agent}
                for f in self.findings.all()
            ],
            "attachments": [
                {"id": a.id, "label": a.label, "path": a.path, "size_bytes": a.size_bytes}
                for a in self.attachments.all()
            ],
            "audit": self.audit.summary(),
            "rounds": self.total_rounds_used, "was_cancelled": False,
        }

    # ── Helpers ──────────────────────────────────────────────────────────
    def _model_catalog(self) -> str:
        # Only models the operator left ENABLED are offered to the orchestrator
        # — an excluded model must never appear in the catalog it picks from.
        get_active = getattr(self.ranking, "active_models", None)
        active = get_active() if callable(get_active) else [
            m for m in self.ranking.ranked() if getattr(m, "enabled", True)
        ]
        if not active:
            return "(no ranked models — using the default model)"
        lines = []
        for m in active[:20]:
            flags = []
            if m.is_vlm:
                flags.append("vlm")
            if m.supports_video:
                flags.append("video")
            if m.supports_tools:
                flags.append("tools")
            flags.append(f"ctx={m.ctx_size}")
            flags.append(f"reason={m.reasoning_class}")
            if m.cost_per_1m <= 0.2:
                flags.append("cheap")
            lines.append(f"- #{m.rank} `{m.alias}` ({m.model_name}) — pertinence={m.pertinence:.2f} "
                         f"[{', '.join(flags)}]")
        return "\n".join(lines)

    def _worker_payload(self, w: WorkerResult) -> Dict[str, Any]:
        return {"name": w.name, "role": w.role, "model": w.model_alias, "task": w.task,
                "rounds": w.rounds, "budget": w.budget, "success": w.success,
                "files": w.files, "report_digest": w.report[:500]}

    def _ensure_vision_model(self, alias: str, has_images: bool) -> str:
        """Promote ``alias`` to a vision-capable ranking model when images travel.

        Workers receive attachments as *references* (a workspace-local path), so
        they need a model that can actually ingest an image — otherwise the
        backend rejects the VLM call with a 400 ("not vision-capable"). When the
        requested alias is not a VLM, fall back to the top-ranked vision profile.
        """
        if not has_images or not self.ranking:
            return alias
        try:
            cap = self.ranking.by_alias().get(alias) if alias else None
            # A disabled (excluded) alias must not be kept — fall through to the
            # best enabled vision model instead.
            if cap is not None and cap.enabled and cap.is_vlm:
                return alias
            vlm = self.ranking.best_for("vision")
            if vlm is not None and (vlm.is_vlm or vlm.role_scores.get("vision", 0) > 0):
                if vlm.alias != alias:
                    self._notice(
                        f"👁️ `{alias or 'default'}` cannot read images — using "
                        f"vision model `{vlm.alias}` for this worker."
                    )
                return vlm.alias
        except Exception:
            pass
        return alias

    def _spawn_worker(self, name: str, role: str, task: str, model_alias: str,
                      rounds: int, finding_ids: List[str],
                      attachment_ids: Optional[List[str]] = None,
                      effort: Optional[Any] = None) -> WorkerResult:
        """Run one leaf worker through ``LollmsPersonality.chat`` (or an override).

        ``effort`` (unified 0-100 scale or a token) overrides the harness's
        run-level ``self.reasoning_effort`` for this worker only — this is how
        the orchestrator pins effort per delegation.
        """
        context_block = self.findings.resolve_ids(finding_ids)
        attachment_ids = [str(a) for a in (attachment_ids or [])]
        attachment_lines = "\n".join(
            r.line() for r in (self.attachments.get(a) for a in attachment_ids) if r
        )
        prompt_body = (
            f"=== ATOMIC TASK ===\n{task}\n\n"
            + (f"=== REFERENCED FINDINGS ===\n{context_block}\n\n" if context_block else "")
            + (f"=== REFERENCED ATTACHMENTS (images — open with the VISION tool) ===\n"
               f"{attachment_lines}\n\n"
               "Important: to see what one of these images shows, call "
               "`tool_look_at_image(image_path=\"<path>\")` (or "
               "`tool_inspect_image(image_path=\"<path>\", query=\"...\")` if your model "
               "is text-only). NEVER open the file in python/PIL to approximate the "
               "pixels — that wastes your round budget and cannot read on-screen text.\n\n"
               if attachment_lines else "")
            + f"Round budget: {rounds}. Finish with a <report>; if you run out of rounds, "
              f"emit `<extend rounds=\"N\"/>` with your partial report.\n"
        )

        effective_effort = effort if effort is not None else self.reasoning_effort

        # ── Prompt visibility + session logging ─────────────────────────────
        # The operator must be able to VERIFY what a sub-agent received.
        _worker_sys_prompt = WORKER_SYSTEM_PROMPT + f"\nRole: {role}\n"
        try:
            from .session_log import get_session_logger
            _lg = get_session_logger()
            if _lg is not None and _lg.enabled:
                _lg.block("WORKER", f"{name} SYSTEM PROMPT", _worker_sys_prompt)
                _lg.block("WORKER", f"{name} TASK PROMPT", prompt_body)
                _lg.log("WORKER", f"{name}: role={role} model={model_alias or 'default'} "
                                  f"rounds={rounds} findings={finding_ids} attachments={attachment_ids}")
        except Exception:
            pass
        if getattr(self.prefs, "ma_show_prompts", False):
            self._notice(
                f"🧾 `{name}` received:\n"
                f"— role: `{role}` · model: `{model_alias or 'default'}` · rounds: {rounds}\n"
                f"— SYSTEM PROMPT ({len(_worker_sys_prompt)} chars):\n```\n"
                f"{_worker_sys_prompt[:4000]}\n```\n"
                f"— TASK PROMPT ({len(prompt_body)} chars):\n```\n{prompt_body[:4000]}\n```"
            )

        if self.worker_runner is not None:
            payload = {"name": name, "role": role, "task": task, "model_alias": model_alias,
                       "rounds": rounds, "prompt": prompt_body, "finding_ids": finding_ids,
                       "attachment_ids": attachment_ids,
                       "reasoning_effort": effective_effort}
            try:
                res = self.worker_runner(payload)
                if isinstance(res, WorkerResult):
                    self.workers.append(res)
                    return res
                raw = getattr(res, "response", None)
                if raw is None and isinstance(res, dict):
                    raw = res.get("response")
                raw_text = str(raw or "")
                _runner_report = extract_worker_report(raw_text)
                wr = WorkerResult(name=name, role=role, model_alias=model_alias, task=task,
                                  report=_runner_report,
                                  rounds=rounds, budget=rounds,
                                  success=not _is_missing_report(_runner_report))
                wr.requested_extra_rounds = parse_extend_request(raw_text) or 0
                self.workers.append(wr)
                return wr
            except Exception as ex:
                traceback.print_exc()
                wr = WorkerResult(name=name, role=role, model_alias=model_alias, task=task,
                                  report=f"[Worker failed: {ex}]", rounds=0, budget=rounds, success=False)
                self.workers.append(wr)
                return wr

        from lollms_client.lollms_personality.lollms_personality import LollmsPersonality, CapabilityFlags

        caps = CapabilityFlags(
            enable_sub_agents=False,
            enable_model_switching=False,
            enable_skill_creation=False,
            enable_skill_loading=True,
            enable_workspace_tools=True,
            allow_computer_use=bool(getattr(self.prefs, "allow_computer_use", False)),
        )
        workspace = getattr(self.personality, "workspace_path", None) \
            or getattr(self.prefs, "workspace_path", None)

        worker = LollmsPersonality(
            name=name, system_prompt=_worker_sys_prompt,
            lollms_client=self.client, workspace_path=workspace, capabilities=caps,
            # Per-agent scratchpad: workers must NOT share the orchestrator's
            # or each other's scratchpad — otherwise concurrent writes mangle.
            scratchpad_name=name, agent_role="sub-agent",
        )

        switched = False
        if model_alias:
            profile = self.ranking.by_alias().get(model_alias)
            model_name = profile.model_name if profile else model_alias
            llm = getattr(self.client, "llm", None)
            if llm is not None:
                try:
                    if hasattr(llm, "switch_model"):
                        llm.switch_model(model_name)
                        switched = True
                    elif hasattr(llm, "model_name"):
                        setattr(llm, "model_name", model_name)
                except Exception as ex:
                    ASCIIColors.warning(f"[Harness] could not switch worker model to {model_name!r}: {ex}")

        try:
            kwargs = self._chat_kwargs("_ma_worker_chat_kwargs", {
                "prompt", "lollms_client", "streaming_callback",
                "max_nb_rounds", "enforce_end_tag", "confirm_handler",
                "reasoning_effort",
            })
            if effective_effort is not None:
                kwargs["reasoning_effort"] = effective_effort
            # Suppress the raw <tool …> / <report> XML from the visible stream:
            # tool calls are already rendered as their own panels, and the
            # report is surfaced by the WORKER_SPAWN_END panel. Without this
            # the whole payload (a full file!) leaked into the transcript.
            worker_cb = _wrap_report_suppressing_callback(self.callback)
            result = worker.chat(
                prompt=prompt_body, lollms_client=self.client,
                streaming_callback=worker_cb, max_nb_rounds=rounds,
                enforce_end_tag=True,
                # Workers never prompt the human: the orchestrator validates
                # (and audits) every unsafe action instead.
                confirm_handler=self._orchestrator_confirm_handler,
                **kwargs,
            )
            response = (result or {}).get("response", "") if isinstance(result, dict) else str(result or "")
            files = []
            if isinstance(result, dict):
                for a in (result.get("artefacts") or []):
                    if isinstance(a, dict) and a.get("title"):
                        files.append(a["title"])
            report_only = extract_worker_report(response)
            report_full = extract_worker_report_full(response)
            rounds_used = int((result.get("rounds") if isinstance(result, dict) else 0) or 0)

            # ── REPORT ENFORCEMENT ──────────────────────────────────────────
            # A leaf worker's ONLY output channel is its <report> block. If it
            # ended via <done/>/<end/> or simply ran out of rounds without one,
            # its work is invisible to the orchestrator. Firmly re-prompt it —
            # ONE short, tool-free turn — and demand the report before we give
            # up and report the run as failed.
            if _is_missing_report(report_only):
                self._notice(
                    f"📝 `{name}` finished without a report — firmly re-prompting "
                    "it for a <report>."
                )
                re_prompt = (
                    "⛔ STOP — YOU NEVER DELIVERED YOUR REPORT.\n\n"
                    "Your previous turn ended without a `<report>...</report>` block "
                    "(you emitted `<done/>`/`<end/>`, or ran out of rounds before "
                    "reporting). Without a report your entire run is DISCARDED — "
                    "the orchestrator cannot see what you did and will treat the "
                    "step as UNVERIFIED.\n\n"
                    "RULES FOR THIS FINAL TURN:\n"
                    "- Do NOT call any tool. Do NOT read or write files. Do NOT "
                    "start new work.\n"
                    "- Emit ONLY a `<report>...</report>` block.\n\n"
                    "Inside the <report>, state concretely:\n"
                    "1. What you inspected/attempted (paths, commands, findings)\n"
                    "2. What you created or modified (exact file names), or 'none'\n"
                    "3. What you found / concluded\n"
                    "4. What remains undone, or 'nothing'\n"
                )
                try:
                    re_kwargs = self._chat_kwargs("_ma_worker_chat_kwargs", {
                        "prompt", "lollms_client", "streaming_callback",
                        "max_nb_rounds", "enforce_end_tag", "confirm_handler",
                        "reasoning_effort",
                    })
                    if effective_effort is not None:
                        re_kwargs["reasoning_effort"] = effective_effort
                    re_result = worker.chat(
                        prompt=re_prompt, lollms_client=self.client,
                        streaming_callback=_wrap_report_suppressing_callback(self.callback),
                        max_nb_rounds=1,
                        enforce_end_tag=True,
                        confirm_handler=self._orchestrator_confirm_handler,
                        **re_kwargs,
                    )
                    re_response = (
                        (re_result or {}).get("response", "")
                        if isinstance(re_result, dict) else str(re_result or "")
                    )
                    re_report = extract_worker_report(re_response)
                    re_full = extract_worker_report_full(re_response)
                    # Charge the extra turn to the reported budget/rounds so
                    # accounting stays honest (one extra round was granted).
                    rounds_used += 1
                    rounds = rounds + 1
                    try:
                        self.total_rounds_used += 1
                    except Exception:
                        pass
                    if isinstance(re_result, dict):
                        for a in (re_result.get("artefacts") or []):
                            if isinstance(a, dict) and a.get("title"):
                                if a["title"] not in files:
                                    files.append(a["title"])
                    if not _is_missing_report(re_report):
                        report_only = re_report
                        report_full = re_full
                except Exception as ex:
                    traceback.print_exc()
                    ASCIIColors.warning(
                        f"[Harness] firm report re-prompt failed for {name}: {ex}"
                    )

            wr = WorkerResult(
                name=name, role=role, model_alias=model_alias, task=task, report=report_only,
                files=files, rounds=rounds_used, budget=rounds,
                success=not _is_missing_report(report_only),
            )
            # Extension requests may live OUTSIDE the <report> block → scan the
            # full output, not the report body.
            wr.requested_extra_rounds = parse_extend_request(report_full) or 0
            self.workers.append(wr)
            return wr
        except Exception as ex:
            traceback.print_exc()
            wr = WorkerResult(name=name, role=role, model_alias=model_alias, task=task,
                              report=f"[Worker failed: {ex}]", rounds=0, budget=rounds, success=False)
            self.workers.append(wr)
            return wr
        finally:
            if switched:
                try:
                    if hasattr(self.client.llm, "restore_original_model"):
                        self.client.llm.restore_original_model()
                except Exception:
                    pass


def build_harness(personality: Any, client: Any, prefs: Any,
                  callback: Optional[Callable] = None, event_queue: Any = None,
                  ranking_path: Optional[Any] = None) -> Optional[MultiAgentHarness]:
    """Build a harness for a turn, or ``None`` when the mode is disabled."""
    if not getattr(prefs, "enable_multi_agent_mode", False):
        return None
    ranking = load_config(ranking_path) if ranking_path else load_config()

    # Reconcile the saved ranking against the LIVE model profiles before the
    # harness draws from it — the JSON is a snapshot that goes stale when a
    # profile is added/removed/rebound (e.g. a model moved off a local
    # llama_cpp binding onto a remote lollms one). A stale binding would make
    # the harness attempt to load e.g. a remote model name through llama_cpp
    # ("Model not found"). Heal in place and persist when anything drifted.
    _live_profiles = getattr(prefs, "llm_model_profiles", None) or None
    if ranking.models and _live_profiles:
        try:
            from .model_ranking import sync_config_with_profiles, save_config
            ranking, _synced = sync_config_with_profiles(ranking, _live_profiles)
            if _synced and ranking.is_active:
                save_config(ranking, ranking_path)
        except Exception:
            pass

    if not ranking.is_active:
        if not ranking.models:
            ASCIIColors.warning(
                "[Harness] multi-agent mode is enabled but no model ranking has "
                "been staged yet — run the model ranking from Settings."
            )
        elif ranking.mode != "active":
            ASCIIColors.warning(
                "[Harness] the model ranking is REVOKED — re-activate it in "
                "Settings → Multi-Agent (or pin/rank any model) to use it."
            )
        else:
            ASCIIColors.warning(
                "[Harness] every ranked model is EXCLUDED — enable at least one "
                "in Settings → Multi-Agent → Active Models."
            )
    return MultiAgentHarness(personality, client, prefs, ranking=ranking,
                             callback=callback, event_queue=event_queue)
