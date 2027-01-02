
"""Render streamed ``<finding>`` memory tags as visual panels.

The agent writes tiered-memory notes into its prose as XML:

    <finding scope="project" tags="#objective">The user's goal is …</finding>

Those tags are *machine syntax*: the memory subsystem consumes them, and they
should never be dumped raw into the terminal transcript. This module is the
shared renderer glue for every CLI drone:

* :class:`FindingStreamFilter` — a chunk-splitting-tolerant text filter. Feed it
  streamed text, get back an ordered list of segments: plain prose to print as
  usual, and closed finding blocks to render as a panel. A ``<finding`` opener
  split across two chunks is held back until the ``>`` arrives, and an unclosed
  finding is held until its ``</finding>`` (or released verbatim at flush).
* :func:`render_finding_panel` — turn one parsed finding dict into an
  ``ascii_colors`` panel (falls back to plain text).

Kept dependency-free (no ``ascii_colors`` import at module load) so any drone
can import it cheaply; the panel call imports ``ascii_colors`` lazily.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Optional, Tuple

#: Short human labels for the memory scopes the agent writes to.
_SCOPE_LABELS = {
    "project": "Project memory",
    "global": "User memory",
    "personality": "Personality memory",
    "report": "Worker Report",
    "note": "Note",
}

_OPEN_TAG = "<finding"
_CLOSE_TAG = "</finding>"


@dataclass
class Finding:
    """One parsed ``<finding>`` block."""

    body: str
    scope: str = "project"
    tags: Tuple[str, ...] = ()
    importance: Optional[float] = None

    @property
    def label(self) -> str:
        return _SCOPE_LABELS.get(self.scope, f"{self.scope.title()} memory")

    @property
    def icon(self) -> str:
        return {"report": "📋", "note": "🗒️"}.get(self.scope, "🧠")

    @property
    def title(self) -> str:
        tag_badge = " ".join(f"#{t.lstrip('#')}" for t in self.tags)
        return f"{self.icon} {self.label}" + (f"  ·  {tag_badge}" if tag_badge else "")


def render_report_panel(body: str, printer: Optional[Callable[[str], None]] = None) -> None:
    """Render a streamed ``<report>…</report>`` block as its own panel.

    Reports are a distinct signature from memory findings: a structured worker
    hand-off, printed visibly (never swallowed) with a 📋 Report border.
    """
    render_finding_panel(
        Finding(body=(body or "").strip(), scope="report", tags=("report",)),
        printer=printer,
    )


def parse_finding(attrs: str, body: str) -> Finding:
    """Build a :class:`Finding` from a raw attribute string and body text."""
    import re

    scope = "project"
    tags: Tuple[str, ...] = ()
    importance: Optional[float] = None

    sm = re.search(r'scope\s*=\s*["\']([^"\']+)["\']', attrs or "", re.I)
    if sm:
        scope = (sm.group(1).strip().lower() or "project")
    tm = re.search(r'tags\s*=\s*["\']([^"\']*)["\']', attrs or "", re.I)
    if tm:
        parts = [t.strip() for t in re.split(r"[,\s]+", tm.group(1)) if t.strip()]
        tags = tuple(parts)
    im = re.search(r'importance\s*=\s*["\']?([0-9.]+)', attrs or "", re.I)
    if im:
        try:
            importance = max(0.0, min(1.0, float(im.group(1))))
        except ValueError:
            importance = None
    return Finding(body=(body or "").strip(), scope=scope, tags=tags, importance=importance)


# ── streaming filter ────────────────────────────────────────────────────────

#: Segment yielded by :meth:`FindingStreamFilter.feed`.
Segment = Tuple[str, Any]  # ("text", str) | ("finding", Finding)


class FindingStreamFilter:
    """Split streamed prose into plain text and closed ``<finding>`` blocks.

    Feed each streamed chunk to :meth:`feed`; iterate the returned segments in
    order. Call :meth:`flush` at the end of a round to release any half-written
    finding as plain text so nothing is silently lost.
    """

    def __init__(self) -> None:
        self._buffer = ""          # text not yet decided
        self._in_finding = False   # inside an open <finding>… (seen opener, not closer)
        self._finding_start = 0    # index in buffer where the open block starts

    @property
    def has_pending(self) -> bool:
        return self._in_finding or bool(self._buffer)

    def feed(self, text: str) -> List[Segment]:
        """Consume ``text`` (may be a partial tag) and return ready segments."""
        if not text:
            return []
        self._buffer += text
        return self._drain(final=False)

    def flush(self) -> List[Segment]:
        """Release any held text verbatim (used at end-of-round / reset)."""
        return self._drain(final=True)

    def reset(self) -> None:
        self._buffer = ""
        self._in_finding = False
        self._finding_start = 0

    # -- internals ---------------------------------------------------------

    def _drain(self, final: bool) -> List[Segment]:
        out: List[Segment] = []
        while True:
            if self._in_finding:
                close_idx = self._buffer.find(_CLOSE_TAG, self._finding_start)
                if close_idx == -1:
                    if not final:
                        break
                    # Unclosed: release verbatim as prose.
                    out.append(("text", self._buffer))
                    self._buffer = ""
                    self._in_finding = False
                    self._finding_start = 0
                    break
                block = self._buffer[: close_idx + len(_CLOSE_TAG)]
                rest = self._buffer[close_idx + len(_CLOSE_TAG):]
                if block.strip():
                    finding = self._parse_block(block)
                    if finding is not None:
                        out.append(("finding", finding))
                    else:
                        out.append(("text", block))
                self._buffer = rest
                self._in_finding = False
                self._finding_start = 0
                continue

            # Not in a finding: look for the next opener.
            open_idx = self._lower_find(_OPEN_TAG)
            if open_idx == -1:
                # Emit everything except a possible partial opener tail.
                hold = self._partial_open_tail()
                if hold:
                    if len(self._buffer) > hold:
                        out.append(("text", self._buffer[:-hold]))
                        self._buffer = self._buffer[-hold:]
                    if final:
                        out.append(("text", self._buffer))
                        self._buffer = ""
                    break
                if self._buffer:
                    out.append(("text", self._buffer))
                    self._buffer = ""
                break

            # Found an opener candidate — check it ends with a `>`.
            tag_end = self._buffer.find(">", open_idx)
            if tag_end == -1:
                if not final:
                    # Hold from the opener until the `>` arrives.
                    if open_idx > 0:
                        out.append(("text", self._buffer[:open_idx]))
                        self._buffer = self._buffer[open_idx:]
                    break
                # Final and never closed: emit verbatim.
                out.append(("text", self._buffer))
                self._buffer = ""
                break

            # Confirm it is `<finding ...>` or `<finding>` (not `<findings>`).
            opener = self._buffer[open_idx: tag_end + 1]
            if not self._is_finding_open(opener):
                out.append(("text", self._buffer[: tag_end + 1]))
                self._buffer = self._buffer[tag_end + 1:]
                continue

            if open_idx > 0:
                out.append(("text", self._buffer[:open_idx]))
            self._buffer = self._buffer[open_idx:]
            self._finding_start = 0
            self._in_finding = True
            # Loop to look for the closer.
        return out

    def _lower_find(self, needle: str) -> int:
        return self._buffer.lower().find(needle)

    def _is_finding_open(self, opener: str) -> bool:
        low = opener.lower()
        if not low.startswith("<finding"):
            return False
        # Reject `<findings>` / `<findingx>`.
        after = low[len("<finding"):]
        return bool(after) and (after[0] in (" ", "\t", "\n", "\r", ">"))

    def _partial_open_tail(self) -> int:
        """Length of a trailing fragment that might grow into ``<finding``."""
        # Look back over the last len("<finding") chars for a possible opener.
        span = len(_OPEN_TAG)
        tail_start = max(0, len(self._buffer) - span)
        for i in range(tail_start, len(self._buffer)):
            candidate = self._buffer[i:].lower()
            if _OPEN_TAG.startswith(candidate):
                return len(self._buffer) - i
        return 0

    @staticmethod
    def _parse_block(block: str) -> Optional[Finding]:
        try:
            import re

            m = re.match(
                r"<finding\b(?P<attrs>[^>]*)>(?P<body>.*?)</finding>",
                block,
                re.DOTALL | re.IGNORECASE,
            )
            if not m:
                return None
            finding = parse_finding(m.group("attrs"), m.group("body"))
            return finding if finding.body else None
        except Exception:
            return None


# ── rendering ───────────────────────────────────────────────────────────────

def render_finding_panel(
    finding: Finding,
    printer: Optional[Callable[[str], None]] = None,
) -> None:
    """Print one finding as a bordered panel (falls back to plain text)."""
    body = finding.body.strip()
    lines: List[str] = []
    if finding.tags:
        lines.append("[dim]tags:[/dim] " + " ".join(f"[cyan]#{t.lstrip('#')}[/cyan]" for t in finding.tags))
    if finding.importance is not None:
        lines.append(f"[dim]importance:[/dim] {finding.importance:.2f}")
    if lines:
        lines.append("")
    lines.append(body)
    content = "\n".join(lines)

    emit = printer or print

    # `ASCIIColors.panel()` renders to stdout as a side effect AND returns the
    # rendered string (same trap as `ASCIIColors.table`). Print it once: use a
    # pure renderer when available so the caller's `printer` decides where the
    # output goes (and so it is never emitted twice).
    panel_text: Optional[str] = None
    try:
        from ascii_colors import ASCIIColors
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()) as _capture:
            try:
                panel_text = ASCIIColors.panel(
                    content,
                    title=f"[bold magenta]{finding.title}[/bold magenta]",
                    border_style="magenta",
                )
            except TypeError:
                panel_text = ASCIIColors.panel(
                    content, title=finding.title, border_style="magenta"
                )
        # Some ascii_colors versions print *and* return — prefer the return.
        if not panel_text:
            panel_text = _capture.getvalue()
    except Exception:
        panel_text = None

    if panel_text:
        emit(panel_text.rstrip("\n"))
    else:
        emit(f"\n--- {finding.title} ---\n{body}\n")


def emit_segments(
    segments: List[Segment],
    emit_text: Callable[[str], None],
    emit_finding: Optional[Callable[[Finding], None]] = None,
) -> None:
    """Dispatch the segments returned by :class:`FindingStreamFilter`."""
    finder = emit_finding or (lambda f: render_finding_panel(f))
    for kind, payload in segments:
        if kind == "text":
            if payload:
                emit_text(payload)
        elif kind == "finding" and isinstance(payload, Finding):
            finder(payload)


__all__ = [
    "Finding",
    "FindingStreamFilter",
    "parse_finding",
    "render_finding_panel",
    "render_report_panel",
    "emit_segments",
]
