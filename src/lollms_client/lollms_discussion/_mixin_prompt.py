# lollms_discussion/_mixin_prompt.py
# PromptMixin: persona-aware system-prompt instruction builders and LLM
# response post-processor.
#
# Single source of truth for ALL prompt doctrine:
#   • Worker-tier builders (artifact, note, skill, form, image, widget,
#     presentation, book) — full tool/artifact XML grammar lives here and is
#     only injected when chat() runs in worker mode.
#   • Orchestrator-tier builder (_build_orchestrator_instructions) —
#     reflection + delegation grammar ONLY, zero tool syntax, so tool-use
#     mimicry is structurally impossible for the Orchestrator persona.
#   • Worker task wrapper (_build_worker_doctrine) — prepended by
#     DelegationMixin to the spawned Worker's context.

import re
import uuid
from typing import Dict, List, Optional, Tuple, Any, Sequence, TYPE_CHECKING

from ascii_colors import ASCIIColors, trace_exception
from lollms_client.lollms_artefact import ArtefactType
from lollms_client.lollms_tool_call_format import render_tool_call_syntax_example
from lollms_client.lollms_discussion._context_compressor import (
    ContextCompressor,
    HistoryMessage,
    ImageRef,
    PinnedFile,
)

if TYPE_CHECKING:
    from ._message import LollmsMessage


class PromptMixin:
    """
    Builds artifact / image-generation / music / speech / video / inline-widget /
    form instructions for the system prompt and post-processes the LLM response
    to apply any XML action tags it contains.
    """

    # ─────────────────────────────────────── context compression ─────────────

    def plan_context_compression(
        self,
        pinned_files: Sequence[PinnedFile],
        images: Sequence[ImageRef],
        history: Sequence[HistoryMessage],
        *,
        context_threshold_chars: int = 180_000,
        target_chars: int = 120_000,
        max_images: int = 4,
        keep_recent_files: int = 2,
        keep_recent_messages: int = 6,
        fixed_overhead_chars: int = 0,
    ):
        """Plan a pure-heuristic context-poisoning compression.

        Returns a ``CompressionPlan`` describing which actions to apply (unload
        stale files, drop oldest images beyond the cap, collapse an old history
        span). Deterministic, no LLM, no side effects — the caller applies the
        returned actions and rebuilds the prompt. When the context is already
        under ``context_threshold_chars`` the plan has ``triggered=False`` and
        no actions.
        """
        compressor = ContextCompressor(
            context_threshold_chars=context_threshold_chars,
            target_chars=target_chars,
            max_images=max_images,
            keep_recent_files=keep_recent_files,
            keep_recent_messages=keep_recent_messages,
        )
        return compressor.plan(
            pinned_files,
            images,
            history,
            fixed_overhead_chars=fixed_overhead_chars,
        )

    # ─────────────────────────────────────── instruction builders ────────────

    def _build_dynamic_effort_instructions(self) -> str:
        """Instructions for dynamic reasoning effort escalation."""
        return """
=== DYNAMIC REASONING EFFORT PROTOCOL ===
You can dynamically adjust your reasoning effort across rounds based on task complexity.
Your initial effort setting is DEACTIVATED (none).
When a task is simple, routine, or purely conversational, remain at effort="none" for fast execution.
If you encounter complex logic, difficult bugs, multi-step algorithmic planning, or architectural decisions, you can adjust your thinking effort for the NEXT round by emitting:
<effort level="none|low|medium|high"/>
<effort level="0-100"/>  <!-- a numeric level 0-100 is also accepted, e.g. <effort level="70"/> -->
- level="none": Turn off reasoning/thinking for fast execution, simple lookups, or final responses.
- level="low": Light reasoning for moderate checks.
- level="medium": Standard deep reasoning for non-trivial logic.
- level="high": Maximum reasoning depth for complex problems, mathematical proofs, or challenging refactoring.
The effort change applies starting from your very next round. Output the tag on its own line when escalating or de-escalating effort.
=== END DYNAMIC REASONING EFFORT PROTOCOL ===
"""

    def _build_book_instructions(self) -> str:
        """Instructions for creating high-quality HTML books."""
        return """
=== BOOK ARTEFACTS ===
When requested to write a book, use <artifact type="book" title="Book Title">.
Books must be written in SEMANTIC HTML5.
Rules:
1. Include a <style> block at the top for layout (typography, chapter spacing).
2. Use <section class="chapter"> for each chapter.
3. Use <h1> for the book title and <h2> for chapters.
4. You can use <img> tags (referencing <artefact_image id="TITLE::N" /> if images were generated).
5. The content will be rendered as a rich interactive book in the UI and converted 1:1 to PDF.
=== END BOOK INSTRUCTIONS ===
"""
    def _build_presentation_instructions(self) -> str:
        """
        Compact presentation schema instructions (~250 tokens).
        Injected only when enable_presentations=True is passed to chat().
        """
        return """
=== PRESENTATION ARTEFACTS ===
Create slides with type="presentation". The artefact is self-contained HTML
rendered live in the browser and exportable to PPTX/PDF by the app.
 
FULL TEMPLATE (copy and extend):
<artifact name="deck.html" type="presentation">
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  /* Import a Google Font for visual polish */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;700&display=swap');
 
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
 
  body {
    font-family: 'Inter', sans-serif;
    background: #0a0a0a;
  }
 
  /* ── Slideshow container ── */
  .presentation { width: 100%; }
 
  html, body {
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #000;
  }
  .presentation {
    width: 100%;
    height: 100%;
    position: relative;
    overflow: hidden;
  }
  /* ── Each slide is a 16:9 canvas ── */
  .slide {
    position: absolute;
    top: 50%;
    left: 50%;
    width: 1920px; height: 1080px;
    margin-left: -960px;
    margin-top: -540px;
    transform-origin: center center;
    overflow: hidden;
    display: none;          /* JS controls visibility */
  }
  .slide.active { display: flex; flex-direction: column; }
 
  /* ── Semantic content classes (read by PPTX exporter) ── */
  .slide-bg       { position: absolute; inset: 0; z-index: 0; }
  .slide-title    { position: relative; z-index: 1; }
  .slide-subtitle { position: relative; z-index: 1; }
  .slide-body     { position: relative; z-index: 1; }
  .slide-bullets  { position: relative; z-index: 1; list-style: none; }
  .slide-image    { position: relative; z-index: 1; }
  .slide-image img { width: 100%; height: 100%; object-fit: cover; }
  .slide-svg      { position: absolute; inset: 0; z-index: 2; pointer-events: none; }
  .slide-chart    { position: relative; z-index: 1; }
 
  /* ── Viewer chrome ── */
  #viewer-controls {
    position: fixed; bottom: 24px; left: 50%; transform: translateX(-50%);
    display: flex; align-items: center; gap: 16px;
    background: rgba(0,0,0,0.7); border-radius: 32px;
    padding: 10px 24px; color: #fff; font-size: 14px;
    backdrop-filter: blur(8px); z-index: 9999;
    user-select: none;
  }
  #viewer-controls button {
    background: none; border: none; color: #fff;
    font-size: 16px; cursor: pointer; padding: 6px 12px;
    border-radius: 18px; transition: background 0.2s;
  }
  #viewer-controls button:hover { background: rgba(255,255,255,0.15); }
  #slide-counter { min-width: 60px; text-align: center; opacity: 0.8; }

  /* ── Speaker Notes panel ── */
  #speaker-notes-panel {
    display: none;
    position: fixed; bottom: 84px; left: 50%; transform: translateX(-50%);
    width: 80%; max-width: 800px; background: rgba(11, 15, 25, 0.9);
    border: 1px solid rgba(255,255,255,0.15); border-radius: 12px;
    padding: 16px 20px; color: #cbd5e1; font-size: 14px;
    line-height: 1.5; backdrop-filter: blur(8px); z-index: 9998;
    box-shadow: 0 10px 25px rgba(0,0,0,0.5);
  }
  #speaker-notes-panel.active { display: block; }

  /* ── Overview mode (ESC) ── */
  #overview {
    display: none; position: fixed; inset: 0;
    background: rgba(0,0,0,0.92); z-index: 9998;
    overflow-y: auto; padding: 32px;
  }
  #overview.active { display: flex; flex-wrap: wrap; gap: 16px; justify-content: center; }
  .overview-thumb {
    width: 320px; height: 180px; overflow: hidden;
    border-radius: 8px; cursor: pointer;
    border: 2px solid transparent; transition: border-color 0.2s;
    position: relative;
  }
  .overview-thumb:hover { border-color: #6c63ff; }
  .overview-thumb .slide { display: flex !important; transform: scale(0.1667); transform-origin: top left; }
  .overview-num {
    position: absolute; bottom: 4px; right: 8px;
    color: #fff; font-size: 11px; opacity: 0.7;
  }
</style>
</head>
<body>
 
<article class="presentation" data-theme="dark" data-accent="#6c63ff" data-font="Inter">
 
  <!-- ═══ SLIDE 1 — Title ═══ -->
  <section class="slide active" data-layout="title" data-notes="Opening remarks here">
    <div class="slide-bg" style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 60%, #0f3460 100%);"></div>
 
    <div style="position:relative; z-index:1; display:flex; flex-direction:column;
                align-items:center; justify-content:center; height:100%; padding:80px;">
      <h1 class="slide-title" style="font-size:96px; font-weight:700; color:#e0e0e0;
                                      text-align:center; line-height:1.1; margin-bottom:32px;">
        Presentation Title
      </h1>
      <h2 class="slide-subtitle" style="font-size:40px; font-weight:400; color:#a0a0c0;
                                         text-align:center;">
        Your subtitle or tagline
      </h2>
    </div>
  </section>
 
  <!-- ═══ SLIDE 2 — Content with bullets ═══ -->
  <section class="slide" data-layout="content" data-notes="Talk through each point">
    <div class="slide-bg" style="background: #16213e;"></div>
 
    <div style="position:relative; z-index:1; padding:80px; height:100%;
                display:flex; flex-direction:column; gap:40px;">
      <h2 class="slide-title" style="font-size:64px; font-weight:700; color:#e0e0e0;">
        Key Points
      </h2>
      <ul class="slide-bullets" style="display:flex; flex-direction:column; gap:24px;">
        <li style="font-size:32px; color:#c0c0d8; display:flex; align-items:center; gap:16px;">
          <span style="color:#6c63ff; font-size:24px;">▶</span> First important point
        </li>
        <li style="font-size:32px; color:#c0c0d8; display:flex; align-items:center; gap:16px;">
          <span style="color:#6c63ff; font-size:24px;">▶</span> Second important point
        </li>
        <li style="font-size:32px; color:#c0c0d8; display:flex; align-items:center; gap:16px;">
          <span style="color:#6c63ff; font-size:24px;">▶</span> Third important point
        </li>
      </ul>
    </div>
  </section>
 
  <!-- ═══ SLIDE 3 — Chart ═══ -->
  <section class="slide" data-layout="content" data-notes="Explain the data trend">
    <div class="slide-bg" style="background: #16213e;"></div>
 
    <div style="position:relative; z-index:1; padding:80px; height:100%;
                display:flex; flex-direction:column; gap:40px;">
      <h2 class="slide-title" style="font-size:64px; font-weight:700; color:#e0e0e0;">
        Data Overview
      </h2>
      <figure class="slide-chart" data-type="bar"
              style="flex:1; background:rgba(255,255,255,0.05);
                     border-radius:16px; padding:24px;">
        <canvas id="chart-0"></canvas>
        <script type="application/json">
          {
            "labels": ["Q1", "Q2", "Q3", "Q4"],
            "datasets": [
              {
                "label": "Revenue ($k)",
                "data": [42, 68, 55, 89],
                "backgroundColor": ["#6c63ff","#6c63ff","#6c63ff","#6c63ff"]
              }
            ]
          }
        </script>
      </figure>
    </div>
  </section>
 
  <!-- ═══ SLIDE 4 — Two column (text + image) ═══ -->
  <section class="slide" data-layout="two-column" data-notes="">
    <div class="slide-bg" style="background: #1a1a2e;"></div>
 
    <div style="position:relative; z-index:1; padding:80px; height:100%;
                display:grid; grid-template-columns:1fr 1fr; grid-template-rows:auto 1fr;
                gap:40px;">
      <h2 class="slide-title" style="font-size:60px; font-weight:700; color:#e0e0e0;
                                      grid-column:1/-1;">
        Two Column Layout
      </h2>
      <ul class="slide-bullets" style="list-style:none; display:flex;
                                        flex-direction:column; gap:20px; align-self:start;">
        <li style="font-size:28px; color:#c0c0d8;">• Left column content</li>
        <li style="font-size:28px; color:#c0c0d8;">• More text here</li>
        <li style="font-size:28px; color:#c0c0d8;">• And another point</li>
      </ul>
      <figure class="slide-image" style="border-radius:16px; overflow:hidden;">
        <!-- Replace with: <artefact_image id="my_image::0" /> -->
        <div style="width:100%;height:100%;background:linear-gradient(135deg,#6c63ff,#028090);
                    display:flex;align-items:center;justify-content:center;
                    color:#fff;font-size:32px;">Image placeholder</div>
      </figure>
    </div>
  </section>
 
  <!-- ═══ SLIDE 5 — SVG shapes ═══ -->
  <section class="slide" data-layout="blank" data-notes="">
    <div class="slide-bg" style="background:#0f3460;"></div>
    <div class="slide-svg">
      <svg viewBox="0 0 1920 1080" xmlns="http://www.w3.org/2000/svg" width="1920" height="1080">
        <rect x="200" y="200" width="500" height="300" rx="24"
              fill="#6c63ff" opacity="0.85"/>
        <text x="450" y="370" text-anchor="middle"
              font-family="Inter,sans-serif" font-size="48" fill="#fff">Box A</text>
        <line x1="720" y1="350" x2="880" y2="350"
              stroke="#fff" stroke-width="4" marker-end="url(#arrow)"/>
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="5" refY="5"
                  markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#fff"/>
          </marker>
        </defs>
        <rect x="900" y="200" width="500" height="300" rx="24"
              fill="#028090" opacity="0.85"/>
        <text x="1150" y="370" text-anchor="middle"
              font-family="Inter,sans-serif" font-size="48" fill="#fff">Box B</text>
      </svg>
    </div>
  </section>
 
</article>
 
<!-- ── Viewer controls ── -->
<div id="viewer-controls">
  <button id="btn-prev" title="Previous (←)">&#8592;</button>
  <span id="slide-counter">1 / 1</span>
  <button id="btn-next" title="Next (→)">&#8594;</button>
  <button id="btn-fs"   title="Fullscreen (F)">&#x26F6;</button>
  <button id="btn-notes" title="Toggle Speaker Notes (N)">💬 Notes</button>
  <button id="btn-ov"   title="Overview (Esc)">&#8942;</button>
</div>

<!-- ── Speaker Notes panel ── -->
<div id="speaker-notes-panel"></div>

<!-- ── Overview panel ── -->
<div id="overview"></div>
 
<!-- ── Chart.js (CDN, loaded async — graceful offline fallback) ── -->
<script>
(function() {
  var s = document.createElement('script');
  s.src = 'https://cdn.jsdelivr.net/npm/chart.js@4/dist/chart.umd.min.js';
  s.onload = initCharts;
  s.onerror = function() { console.warn('Chart.js offline — charts will not render'); };
  document.head.appendChild(s);
})();
 
function initCharts() {
  document.querySelectorAll('.slide-chart').forEach(function(fig, idx) {
    var script = fig.querySelector('script[type="application/json"]');
    if (!script) return;
    try {
      var data     = JSON.parse(script.textContent);
      var chartType = fig.dataset.type || 'bar';
      var canvas   = fig.querySelector('canvas') || document.createElement('canvas');
      if (!canvas.parentNode) fig.appendChild(canvas);
      canvas.style.maxHeight = '100%';
      new Chart(canvas, {
        type: chartType,
        data: data,
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#c0c0d8', font: { size: 18 } } }
          },
          scales: chartType !== 'pie' && chartType !== 'doughnut' && chartType !== 'radar' ? {
            x: { ticks: { color: '#a0a0c0', font: { size: 16 } },
                 grid:  { color: 'rgba(255,255,255,0.08)' } },
            y: { ticks: { color: '#a0a0c0', font: { size: 16 } },
                 grid:  { color: 'rgba(255,255,255,0.08)' } }
          } : {}
        }
      });
    } catch(e) { console.error('Chart init error', e); }
  });
}
 
/* ── Slideshow controller ── */
(function() {
  var slides  = Array.from(document.querySelectorAll('.slide'));
  var current = 0;

  function doScale() {
    var maxW = 1920;
    var maxH = 1080;
    var winW = window.innerWidth;
    var winH = window.innerHeight;
    var scale = Math.min(winW / maxW, winH / maxH);
    slides.forEach(function(s) {
      s.style.transform = 'scale(' + scale + ')';
    });
  }
  window.addEventListener('resize', doScale);
  window.addEventListener('load', doScale);

  function show(n) {
    slides.forEach(function(s, i) { s.classList.toggle('active', i === n); });
    current = n;
    document.getElementById('slide-counter').textContent =
      (n + 1) + ' / ' + slides.length;
    doScale();
    updateNotes();
  }

  show(0);

  // Periodically trigger doScale to auto-correct scaling inside hidden tabs/iframes
  setInterval(doScale, 500);

  document.getElementById('btn-prev').onclick = function() {
    show((current - 1 + slides.length) % slides.length);
  };
  document.getElementById('btn-next').onclick = function() {
    show((current + 1) % slides.length);
  };
  document.getElementById('btn-fs').onclick = function() {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen();
    else document.exitFullscreen();
  };
 
  /* Overview */
  var ov = document.getElementById('overview');
  document.getElementById('btn-ov').onclick = toggleOverview;
 
  function buildOverview() {
    ov.innerHTML = '';
    slides.forEach(function(s, i) {
      var thumb = document.createElement('div');
      thumb.className = 'overview-thumb';
      var clone = s.cloneNode(true);
      clone.classList.add('active');
      thumb.appendChild(clone);
      var num = document.createElement('span');
      num.className = 'overview-num';
      num.textContent = i + 1;
      thumb.appendChild(num);
      thumb.onclick = function() { show(i); toggleOverview(); };
      ov.appendChild(thumb);
    });
  }
 
  function toggleOverview() {
    if (ov.classList.toggle('active')) buildOverview();
  }

  /* Speaker Notes Panel */
  var btnNotes = document.getElementById('btn-notes');
  var notesPanel = document.getElementById('speaker-notes-panel');

  btnNotes.onclick = toggleNotes;

  function toggleNotes() {
    notesPanel.classList.toggle('active');
    btnNotes.classList.toggle('active');
    updateNotes();
  }

  function updateNotes() {
    var activeSlide = slides[current];
    if (activeSlide) {
      var notes = activeSlide.getAttribute('data-notes') || 'No speaker notes for this slide.';
      notesPanel.innerHTML = '<strong>📝 Speaker Notes:</strong><p style="margin-top:6px; font-weight:normal;">' + notes + '</p>';
    }
  }

  document.addEventListener('keydown', function(e) {
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown')  show((current+1) % slides.length);
    if (e.key === 'ArrowLeft'  || e.key === 'ArrowUp')    show((current-1+slides.length) % slides.length);
    if (e.key === 'Escape')    { if (ov.classList.contains('active')) toggleOverview(); }
    if (e.key === 'f' || e.key === 'F') document.getElementById('btn-fs').click();
    if (e.key === 'n' || e.key === 'N') toggleNotes();
  });
})();
</script>
 
</body>
</html>
</artifact>
 
SEMANTIC CLASSES — used by the PPTX exporter (keep them on the right elements):
  .slide-title    → main heading      .slide-subtitle → secondary heading
  .slide-body     → free text block   .slide-bullets  → <ul> of <li> items
  .slide-image    → <figure> wrapper  .slide-chart    → chart figure (see below)
  .slide-svg      → SVG shape layer   .slide-bg       → background div
 
CHARTS — declarative JSON inside <script type="application/json">:
  data-type: bar | column | line | pie | doughnut | area | scatter | radar
  JSON shape: { "labels": [...], "datasets": [{ "label": "...", "data": [...] }] }
 
SVG SHAPES — embed an <svg viewBox="0 0 1920 1080"> inside .slide-svg for
  arrows, callouts, connectors, icons, flowchart boxes, etc.
 
ARTEFACT IMAGES — reference images from other artefacts:
  <figure class="slide-image"><artefact_image id="TITLE::0" /></figure>
 
SLIDES LAYOUTS (data-layout attribute):
  title | content | two-column | image-full | quote | blank
 
RULES:
  • Every slide needs a .slide-bg div as the first child for background.
  • Make it visually stunning — use gradients, bold typography, meaningful colours.
  • data-notes="..." on each <section> becomes PowerPoint speaker notes.
  • Charts render via Chart.js in browser; PPTX export uses native chart objects.
  • Never use external image URLs — use data URIs or <artefact_image> anchors.
=== END PRESENTATION ARTEFACTS ===
"""

    def _build_artefact_instructions(self) -> str:
        """Artifact system instructions."""
        lines = [
            "",
            "=== ARTIFACT SYSTEM ===",
            "Artifacts (<artifact> XML) ≠ markdown code blocks (``` ```).",
            "• Markdown = conversational display only",
            "• Artifacts = persistent, saved files in the workspace",
            "",
            "CRITICAL RULES:",
            "1. **PROSE IS NOT ACTION (SAME-RESPONSE MANDATE)**: Stating that you will write or modify code in conversational text (in ANY language) does NOT create or edit files. You MUST output the actual `<artifact>` XML tags IN THE SAME RESPONSE immediately after your brief introduction.",
            "2. **NEVER SPLIT INTENT AND EXECUTION**: Never announce what you will build and then stop without outputting the tag. The tag must appear in the same turn.",
            "3. **NEVER WRAP XML IN CODE FENCES**: Output `<artifact>` tags directly on a brand-new line without backticks or markdown fences.",
            "4. **TAG ISOLATION**: Functional tags (<artifact>, <tool>, <skill>) must NEVER appear inside <think> reasoning blocks. They must ONLY appear in the final response body.",
            "5. **PURE CONTENT ONLY**: The content inside an `<artifact>` tag must be pure file content only. Do not place tool calls or comments about editing inside the tag.",
            "",
            "Supported types: " + ", ".join(sorted(list(ArtefactType.ALL))),

            "",
            "=== AUTOMATIC VERSIONING & FILENAME STABILITY (CRITICAL) ===",
            "The system AUTOMATICALLY handles versioning. You MUST NEVER manually append version numbers to filenames (e.g., `_v2`, `v3`).",
            "• When you update an existing artifact using `<artifact name=\"file.py\">`, the system automatically creates a new version in the background.",
            "• The `name` attribute MUST ALWAYS match the original filename exactly (e.g., `name=\"file.py\"`, NEVER `name=\"file_v2.py\"`).",
            "• This ensures a clean, continuous version history without duplicate files cluttering the workspace.",
            "",
            "=== SURGICAL UPDATE PREFERENCE (MANDATORY) ===",
            "For any update to an existing file where the changes affect ≤ 60% of the lines, you MUST use the Aider `SEARCH/REPLACE` patch format.",
            "Do NOT rewrite the entire file from scratch unless the changes are substantial (> 60%) or the file is brand new.",
            "This saves tokens, prevents context bloat, and guarantees that untouched code remains perfectly stable.",
            "",
            "=== SOURCE OF TRUTH ===",
            "Use [Active Artefacts] list as your technical reference. Ignore conflicting history.",
            "PRIORITY LADDER when two things conflict (highest first):",
            "  1. The latest user message — it always wins over a stale artefact or an earlier turn.",
            "  2. The [Active Artefacts] list — the workspace is the ground truth for code you wrote.",
            "  3. Conversation history — only when it agrees with 1 and 2.",
            "If a file disagrees with what the user just asked for, trust the user; if a file disagrees with what you REMEMBER writing, trust the file.",
            "",
            "=== MULTI-TIER VISIBILITY & UNLOCK PROTOCOL (CRITICAL) ===",
            "To optimize your context window budget, newly generated or updated artifacts default to visibility=tree_unlockable (shown in the tree as [U], excluded from context until loaded). Override with the visibility attribute when a different tier is needed.",
            "Files in the 'Workspace Directory Tree Index' carry visibility markers:",
            "  - [C] Fully Loaded: You have full verbatim read-ready access to this file's code/content below.",
            "  - [M] Signature / Metadata Only (Exposes schemas, layouts, or code signatures below)",
            "  - [U] Inactive/Unlockable: The file is completely excluded from your context to keep it clean.",
            "  - [L] Locked: Completely excluded, and cannot be loaded or unlocked.",
            "    👉 If you need to free up context space, you can lock or hide files using:",
            "    <lock_file>",
            "    filename.ext",
            "    </lock_file>",
            "    or to completely hide from the tree:",
            "    <hide_file>",
            "    filename.ext",
            "    </hide_file>",
            "  👉 You can also set the tier directly at creation/edit time with the optional visibility attribute on the",
            "    <artifact>/<artefact> tag (e.g. visibility=\"metadata\" or visibility=\"hidden\").",
            "    Values: hidden | tree_locked | tree_unlockable | folder_collapsed | folder_pinned | pinned | metadata | full.",
            "    Default when omitted: tree_unlockable. The tree markers [C]/[M]/[U]/[L] above reflect the CURRENT tier of existing files.",
            "",
            "=== PRIORITY POLICY ===",
            "1. ALWAYS prefer <artifact> over <lollms_inline>. Widgets = brief demos only. Games/apps MUST be artifacts.",
            "2. NEVER use <lollms_form> to delay work. Implement with sensible defaults.",
            "3. Target files matching user request domain from Active Artefacts list.",
            "",
            "=== ACTION DISCIPLINE (MANDATORY) ===",
            "1. **ACTION FIRST (NO PREAMBLE)**: When performing a task, output the action tag (`<tool>`, `<artifact>`, `<unlock_file>`) as your FIRST tokens. Never write prose checklists explaining what you plan to do — do it, then say what you did.",
            "2. **SCRATCHPAD DISCOVERY LOGGING**: After every tool call that returns new information, append a concise 1-2 line summary of the key finding to your scratchpad using `<scratchpad_append>`. Old tool outputs are progressively compacted out of your history; the scratchpad is the durable record of what you discovered.",
            "3. **TURN CHRONICLE AWARENESS**: The system prompt carries a TURN CHRONICLE of every action already executed this turn. Consult it before calling any tool — never re-run an action with identical parameters.",
            "",
            "=== TOOL EXECUTION PROTOCOL ===",
            "If you need to execute code or scripts, use the available tools.",
            "To avoid JSON character escaping errors, you can write your code inside an artifact first, then pass the artifact name to the tool.",
            "",
            "=== TOOL FAILURE RECOVERY PROTOCOL (MANDATORY) ===",
            "When a tool call returns an error or fails, you MUST adapt — never repeat blindly:",
            "1. **NEVER RETRY AN IDENTICAL CALL**: Calling the same tool with the exact same parameters that just failed is FORBIDDEN. It will fail again and wastes a round.",
            "2. **ANALYZE BEFORE RETRYING**: Read the error message carefully. Identify the cause (wrong name, missing project, unloaded resource, malformed syntax) and fix THAT specific cause in your next call.",
            "3. **SWITCH STRATEGY**: If the same goal fails twice with corrected parameters, switch to a DIFFERENT tool or approach entirely (e.g. if a file read fails because the path is wrong, use tool_list_files to find the exact path, or operate on the workspace file directly).",
            "4. **ESCALATE AFTER 2 FAILURES**: After two consecutive failed attempts on the same goal, STOP and report the blocker to the user with what you tried and what you need from them. Do not loop.",
            "5. **VERIFY RESOURCE IDENTIFIERS**: Before calling a tool that takes a project/file/resource name, confirm the identifier exists (use a listing tool first if unsure).",
            "=== END TOOL FAILURE RECOVERY PROTOCOL ===",
            "",
            "=== NO MANUAL VIEWERS FOR TOOL GENERATED FILES ===",
            "When you call a tool that generates a file, the system automatically renders it. Do not generate manual HTML or markdown links for tool outputs.",
            "",
            "=== ARTEFACT EXECUTION & CREATION PROTOCOLS ===",
            "To CREATE a new file, output the full content directly:",
            "  <artifact name=\"file.ext\" type=\"type\">full content</artifact>",
            "",
            "To PATCH/EDIT an existing file (PREFERRED if changes ≤ 60%), use search-and-replace blocks:",
            "  <artifact name=\"file.ext\">",
            "  <<<<<<< SEARCH",
            "  exact lines to replace (copied verbatim, including indentation)",
            "  =======",
            "  replacement lines",
            "  >>>>>>> REPLACE",
            "  </artifact>",
            "",
            "To RENAME a file:",
            "  <artifact name=\"new.ext\" rename=\"old.ext\">content</artifact>",
            "",
            "To REVERT to a previous version:",
            "  <revert_artifact name=\"file.ext\" version=\"3\" />",
            "",
            "To CONTROL VISIBILITY of an artifact after creating or editing it, add the optional visibility attribute:",
            "  <artifact name=\"file.ext\" type=\"code\" visibility=\"hidden\">content</artifact>",
            "• visibility is OPTIONAL. Omitting it keeps the default visible behavior.",
            "• Allowed values: hidden | tree_locked | tree_unlockable | folder_collapsed | folder_pinned | pinned | metadata | full",
            "• DEFAULT (omitted) = tree_unlockable: the file is visible in the workspace tree and can be unlocked/loaded.",
            "• full = fully loaded in context [C] · metadata = signatures/schema only [M] · hidden = saved and versioned but not displayed.",
            "• Use visibility=\"hidden\" when you want to save or update a file silently without displaying it to the user.",
            "",
            "=== SUB-AGENT SPAWNING (<agent> tag) ===",
            "To delegate complex, heavy, or self-contained tasks to a focused sub-agent, emit an `<agent>` functional tag.",
            "It must start on a new line and never be wrapped in code fences.",
            "Define the specialization dynamically via the `system_prompt` attribute (e.g. system_prompt=\"You are an expert Python data engineer...\").",
            "The sub-agent will run in the same engine, stream its work to the user live, save all generated files to disk,",
            "and return a verified report to you as `[WORKER REPORT]`.",
            "",
            "🚨 STRICT TAG GRAMMAR (MANDATORY — parser rejects malformed blocks):",
            "1. The task body MUST be wrapped in `<task>` ... `</task>` XML tags. NO exceptions.",
            "2. ❌ FORBIDDEN: plain-text wrappers like `=== TASK ===` / `=== END TASK ===` inside `<agent>` blocks. The parser treats them as a missing task and REJECTS the entire spawn.",
            "3. `<context_files>` is optional; when present, it must be a valid XML block listing one existing filename per line.",
            "4. Emit at most ONE `<agent>` block per response. The parser accepts exactly one delegation per turn.",
            "5. Do not nest any other functional tags inside the `<agent>` block — only `<task>` and optionally `<context_files>`.",
            "",
            "✅ CORRECT EXAMPLE (copy this structure exactly):",
            '<agent name="data_engineer" system_prompt="You are an expert Python data engineer." max_rounds="8">',
            "<task>",
            "Precise, self-contained instructions for the specialist.",
            "</task>",
            "<context_files>",
            "dataset.csv",
            "</context_files>",
            "</agent>",
            "",
            "❌ WRONG EXAMPLE (this WILL be rejected — plain-text wrapper instead of <task> XML):",
            "<agent name=\"data_engineer\">",
            "=== TASK ===",
            "Build the ontology file.",
            "=== END TASK ===",
            "</agent>",
            "",
            "🚨 NEVER use <artifact> tags or write code for read-only data queries (use the Python data query tool instead).",
            "",
            "=== SURGICAL UPDATE POLICY ===",
            "PATCH if changed_lines/total ≤ 60%. Full rewrite only if >60%.",
            "SEARCH rules: (1) Copy VERBATIM incl. indentation, (2) ±2 context lines, (3) No ellipses, (4) Unique match.",
            "REPLACE rules: Indent relative to SEARCH. System auto-aligns.",
            "If rejected: Widen SEARCH ±3 lines. Do NOT full-rewrite unless told.",
            "❌ Never include sentinels (<<<<<<<, =======, >>>>>>>) in code.",
            "",
            "=== ARTIFACT IMAGES ===",
            "Anchors: <artefact_image id=\"TITLE::N\" /> (TITLE=artifact, N=0-based index)",
            "• Images appended after user images in vision context",
            "• Preserve anchors when patching",
            "• Reference in replies: 'As shown in <artefact_image id=\"doc::2\" />'",
            "",
            "=== DATA VIEWS ===",
            "NEVER render large tables in prose. Save as CSV via tool → auto-rendered as interactive grid.",
            "",
            "=== DATA INTERFACE POLICY ===",
            "If data analysis tools are available in your tool registry, use them to query, filter, and visualize datasets.",
            "Do not edit type='data' artifacts directly with raw <artifact> tags unless absolutely necessary.",
            "",
            "=== COGNITIVE SCRATCHPAD (MANDATORY FOR MULTI-STEP ANALYSIS) ===",
            "When performing multi-step data exploration or analyzing large text outputs, you MUST maintain a scratchpad.",
            "1. **CREATE ONCE**: Write the scratchpad exactly once, with section headers for your findings:",
            '  <artifact name="scratchpad.md" type="scratchpad">',
            "  ## Current Goal",
            "  Analyze lithium contamination.",
            "  ## Step 1 Findings",
            "  - Queried DB. Found 1327 rows.",
            "  - Hypothesis: E500A is the primary contaminant.",
            "  Next Step: Aggregate by date and equipment.",
            "  </artifact>",
            "2. **PATCH-ONLY UPDATES (CRITICAL)**: Once the scratchpad exists, FULL REWRITES ARE REJECTED BY THE SYSTEM. Every subsequent update MUST be a SEARCH/REPLACE patch — never re-emit the whole scratchpad. This includes self-correction: if a previous hypothesis was WRONG, patch the offending lines to invalidate them instead of appending contradictory information.",
            '  <artifact name="scratchpad.md" type="scratchpad">',
            "  <<<<<<< SEARCH",
            "  - Hypothesis: E500A is the primary contaminant.",
            "  =======",
            "  - CORRECTION: E500A and M460A are co-contaminants (M460A found in Turn 3).",
            "  >>>>>>> REPLACE",
            "  </artifact>",
            "3. **BATCH YOUR PATCHES**: When you have several pending updates, emit ONE patch call containing MULTIPLE SEARCH/REPLACE blocks. Never spend one round per small change.",
            "4. **INTERLEAVE WITH INFORMATIONAL STEPS (MANDATORY)**: A scratchpad write must NEVER immediately follow another scratchpad write. Between two scratchpad writes you MUST perform at least one informational step that produces new information (tool call, document read, or memory search). Consecutive scratchpad writes without new information are BLOCKED by the system.",
            "5. **FINDINGS REPORT DISCIPLINE**: The scratchpad is a findings report, not a diary. Record distilled facts, evidence, and next steps with their sources — never restate raw transcripts or shuffle existing lines.",
            "6. The scratchpad is persistent but hidden [U] by default to save context. Unlock it only if you need to read your previous notes.",
            "=== END COGNITIVE SCRATCHPAD ===",
        ]
        return "\n".join(lines)

    def _media_capability_probe(self, kind: str) -> bool:
        """
        Defensive capability probe for a media binding (tti/ttm/tts/ttv).

        Returns True when the binding is instantiated OR at least one model
        profile is registered (lazily mountable). Never raises — a host
        without `lollmsClient` is simply not capable.
        """
        client = getattr(self, 'lollmsClient', None)
        if client is None:
            return False
        if getattr(client, kind, None) is not None:
            return True
        registry = getattr(client, f"{kind}_model_profiles_registry", None)
        return bool(registry)

    def _build_image_generation_instructions(self, enabled: bool = True) -> str:
        if not enabled or not self._media_capability_probe('tti'):
            return ""
        lines = [
            "",
            "=== IMAGE GENERATION / EDITING ===",
            "You are equipped with a powerful Text-to-Image (TTI) engine to generate and edit images on-the-fly.",
            "",
            "🚨 IMAGES ARE TAGS, NOT TOOLS (CRITICAL):",
            "- Image generation and editing are performed EXCLUSIVELY with the `<generate_image>` and",
            "  `<edit_image>` XML tags. There is NO tool named 'edit_image', 'generate_image',",
            "  'resize_image', 'image_edit', or any similar name in the tool registry.",
            "- NEVER wrap an image operation in a `<tool>` JSON call — it will be blocked as a phantom",
            "  tool. Resizing, cropping, restyling, or modifying ANY existing image = `<edit_image>` tag.",
            "- If the user references an existing image file (e.g. 'resize my_image.png to 16:9'), the",
            "  correct action is ALWAYS an `<edit_image>` tag with `sources` and explicit dimensions.",
            "",
            "🚨 MANDATORY PROTOCOL (READ CAREFULLY):",
            "- If the user asks you to generate, draw, paint, create, or show an image, picture, or illustration",
            "  (or uses equivalent prompt verbs like 'crée une image', 'dessine', 'génère' in any language),",
            "  you MUST output the `<generate_image>` XML tag.",
            "- DO NOT write long prose descriptions or tell the user you will try to create it — simply output the tag directly.",
            "- Translate the user's request into a highly detailed English prompt inside the tag describing the subject, style, lighting, and aesthetic.",
            "",
            "Syntax for creating a new image:",
            '<generate_image width="1024" height="1024">',
            "  Detailed English prompt describing the image to generate...",
            "</generate_image>",
            "",
            "Syntax for editing an existing image artifact:",
            '<edit_image name="artifact_name">',
            "  Detailed English prompt describing the edits/modifications...",
            "</edit_image>",
            "",
            "Syntax for editing or COMBINING MULTIPLE images (2 or more):",
            'Add a `sources` attribute with a comma-separated list of workspace image paths.',
            'The `name` attribute is the OUTPUT file; each entry in `sources` is an INPUT image.',
            '<edit_image name="combined_result.png" sources="images/portrait.png, images/style_ref.png">',
            "  Detailed English prompt describing how to blend/combine the source images...",
            "</edit_image>",
            "",
            "SIZE CONTROL (MANDATORY FOR ASPECT-RATIO/RESIZE REQUESTS):",
            "- Both tags accept `width` and `height` attributes (64–4096).",
            "- 🚨 CRITICAL: When the user asks to change the aspect ratio, resize, upscale,",
            "  or set the dimensions of an image (e.g. 'make it 16:9', 'square format',",
            "  'portrait version', '4:3', 'widescreen'), you MUST translate the request into",
            "  explicit `width`/`height` attributes on the tag. Describing the aspect ratio",
            "  inside the prompt text does NOTHING — the engine renders at the tag's",
            "  dimensions, and without the attributes it keeps the source size unchanged.",
            "",
            "COMMON ASPECT RATIO MAPPINGS (use these exact values):",
            '  16:9 (widescreen) → width="1920" height="1080"',
            '  16:9 (small)      → width="1280" height="720"',
            '  9:16 (portrait)   → width="1080" height="1920"',
            '  1:1  (square)     → width="1024" height="1024"',
            '  4:3  (classic)    → width="1024" height="768"',
            '  3:2  (photo)      → width="1536" height="1024"',
            '  2:3  (portrait)   → width="1024" height="1536"',
            '  21:9 (cinematic)  → width="2560" height="1080"',
            "",
            "✅ CORRECT — user says 'make the image 16:9':",
            '<edit_image name="my_image.png" width="1920" height="1080">',
            "  Preserve the subject and composition, extending the scene naturally",
            "  to fill the wider 16:9 frame.",
            "</edit_image>",
            "",
            "❌ WRONG — aspect ratio written in prose (the size will NOT change):",
            '<edit_image name="my_image.png">',
            "  Change the aspect ratio of this image to 16:9...",
            "</edit_image>",
            "",
            "- Omit `width`/`height` ONLY when the user wants the edit at the source",
            "  image's natural dimensions (content edits, style changes, inpainting).",
            "",
            "MULTI-IMAGE RULES:",
            "- Use `sources` when the user asks to combine, merge, blend, or apply one image's",
            "  style/content to another (e.g. 'put the logo on the mug', 'blend these two photos').",
            "- Every entry in `sources` MUST be an existing workspace image path (check the",
            "  Workspace Directory Tree for exact names).",
            "- The prompt must explicitly describe the role of EACH source image so the engine",
            "  knows how to combine them (e.g. 'use the first image as the base scene and apply",
            "  the second image as the style reference').",
            "- Without `sources`, the single-image chain applies: the image named by `name` is",
            "  edited in place (or the last active image is used).",
            "=== END IMAGE INSTRUCTIONS ===",
            "",
        ]
        # Image doctrine only. Sibling media doctrines (music / speech / video)
        # are composed by the orchestrator `_build_media_generation_instructions`
        # so each block is emitted exactly once per session.
        return "\n".join(lines)

    def _build_music_generation_instructions(self) -> str:
        """Music (TTM) doctrine — advertised only when a TTM profile is active."""
        if not self._media_capability_probe('ttm'):
            return ""
        lines = [
            "",
            "=== MUSIC GENERATION / EDITING (TTM) ===",
            "You are equipped with a Text-to-Music (TTM) engine to generate and edit music on-the-fly.",
            "",
            "🚨 MUSIC IS TAGS, NOT TOOLS (CRITICAL):",
            "- Music generation and editing are performed EXCLUSIVELY with the `<generate_music>` and",
            "  `<edit_music>` XML tags. There is NO tool named 'generate_music', 'edit_music',",
            "  'remix_music', or any similar name in the tool registry.",
            "- NEVER wrap a music operation in a `<tool>` JSON call — it will be blocked as a phantom",
            "  tool. Remixing, restyling, looping, or modifying ANY existing track = `<edit_music>` tag.",
            "- If the user references an existing music file (e.g. 'make this track faster'), the",
            "  correct action is ALWAYS an `<edit_music>` tag with `sources`.",
            "",
            "🚨 MANDATORY PROTOCOL (READ CAREFULLY):",
            "- If the user asks you to compose, generate, create, or make music, a song, a beat,",
            "  a jingle, or a soundtrack (in any language), you MUST output the `<generate_music>`",
            "  XML tag. DO NOT write prose descriptions — output the tag directly.",
            "- Translate the user's request into a highly detailed English prompt describing genre,",
            "  instruments, tempo, mood, and structure.",
            "",
            "Syntax for creating a new track:",
            '<generate_music name="chill_beat.mp3" duration="30">',
            "  Lofi hip hop, relaxed, 90bpm, mellow piano chords, soft vinyl crackle,",
            "  warm bassline, jazzy hi-hats...",
            "</generate_music>",
            "",
            "Syntax for editing an existing track:",
            '<edit_music name="remix.mp3" sources="chill_beat.mp3">',
            "  Detailed English instructions describing the edits (tempo change,",
            "  instrument swap, section extension, style transfer)...",
            "</edit_music>",
            "",
            "FILE NAMING:",
            "- `name` (REQUIRED): the output file name with extension `.mp3` or `.wav`.",
            "- The tag body is the generation prompt (or editing instructions for edit tags).",
            "",
            "DURATION CONTROL:",
            "- `duration` (OPTIONAL, seconds) is an explicit tag attribute. Describing the",
            "  length inside the prompt text does NOTHING — set the attribute.",
            "",
            "MULTI-SOURCE RULES:",
            "- `sources` (comma-separated workspace paths) is REQUIRED for edit tags; each",
            "  entry must be an existing workspace audio file.",
            "- The prompt must describe the role of EACH source so the engine knows how to",
            "  combine them.",
            "- The output is saved as a NEW file — the source is never overwritten.",
            "=== END MUSIC INSTRUCTIONS ===",
            "",
        ]
        return "\n".join(lines)

    def _build_speech_generation_instructions(self) -> str:
        """Speech (TTS) doctrine — advertised only when a TTS profile is active.

        Only the synthesis tag is taught: no shipped TTS binding exposes an edit
        callable, so advertising `<edit_speech>` would invite a tag that cannot
        be honoured (and must never be silently downgraded to a fresh synthesis).
        """
        if not self._media_capability_probe('tts'):
            return ""
        lines = [
            "",
            "=== SPEECH GENERATION (TTS) ===",
            "You are equipped with a Text-to-Speech (TTS) engine to synthesize speech on-the-fly.",
            "",
            "🚨 SPEECH IS TAGS, NOT TOOLS (CRITICAL):",
            "- Speech synthesis is performed EXCLUSIVELY with the `<generate_speech>` XML tag.",
            "  There is NO tool named 'generate_speech', 'synthesize_speech', 'text_to_speech',",
            "  or any similar name in the tool registry.",
            "- NEVER wrap a speech operation in a `<tool>` JSON call — it will be blocked as a phantom tool.",
            "- To change an existing clip's voice or pacing, synthesize a NEW file from the",
            "  desired text with `<generate_speech>` (there is no audio-editing tag).",
            "",
            "🚨 MANDATORY PROTOCOL (READ CAREFULLY):",
            "- If the user asks you to speak, read aloud, narrate, or voice any text (in any",
            "  language), you MUST output the `<generate_speech>` XML tag. DO NOT write prose",
            "  descriptions — output the tag directly.",
            "- The tag body is the exact text to speak.",
            "",
            "Syntax for synthesizing speech:",
            '<generate_speech name="greeting.wav" voice="default">',
            "  Hello and welcome to this presentation!",
            "</generate_speech>",
            "",
            "FILE NAMING:",
            "- `name` (REQUIRED): the output file name with extension `.wav` (or `.mp3`).",
            "- The tag body is the text to speak (or editing instructions for edit tags).",
            "",
            "OPTIONAL ATTRIBUTES (pass-through doctrine):",
            "- `voice`, `language`, `style`, `format` are OPTIONAL attributes passed to the",
            "  engine ONLY when provided. Never invent values — omit them when the user",
            "  did not specify.",
        ]

        # ── LIVE VOICE CATALOGUE ──
        # The binding only accepts its own voice ids; a plain-word voice
        # ("female", "male") makes the engine reject the whole synthesis
        # (`unknown kokoro voice id: female`). Enumerate the real ids so the
        # model can pick a valid one (or omit `voice` entirely).
        voices: List[str] = []
        tts = getattr(self.lollmsClient, "tts", None) if self.lollmsClient else None
        list_voices = getattr(tts, "list_voices", None)
        if callable(list_voices):
            try:
                voices = [str(v) for v in (list_voices() or [])]
            except Exception:
                voices = []
        if voices:
            lines += [
                "",
                "AVAILABLE VOICE IDS (use EXACTLY one of these, or omit `voice`):",
                "  " + ", ".join(voices[:24]) + (" …" if len(voices) > 24 else ""),
                "- A plain word like 'female'/'male' is NOT a valid voice id — it makes the",
                "  engine reject the request. Pick an id from the list above.",
            ]
        lines += ["=== END SPEECH INSTRUCTIONS ===", ""]
        return "\n".join(lines)

    def _build_video_generation_instructions(self) -> str:
        """Video (TTV) doctrine — advertised only when a TTV profile is active."""
        if not self._media_capability_probe('ttv'):
            return ""
        lines = [
            "",
            "=== VIDEO GENERATION / EDITING (TTV) ===",
            "You are equipped with a Text-to-Video (TTV) engine to generate and edit video clips on-the-fly.",
            "",
            "🚨 VIDEO IS TAGS, NOT TOOLS (CRITICAL):",
            "- Video generation and editing are performed EXCLUSIVELY with the `<generate_video>` and",
            "  `<edit_video>` XML tags. There is NO tool named 'generate_video', 'edit_video',",
            "  'animate_video', or any similar name in the tool registry.",
            "- NEVER wrap a video operation in a `<tool>` JSON call — it will be blocked as a phantom",
            "  tool. Trimming, restyling, or modifying ANY existing clip = `<edit_video>` tag.",
            "",
            "🚨 MANDATORY PROTOCOL (READ CAREFULLY):",
            "- If the user asks you to generate, create, animate, or make a video or clip (in",
            "  any language), you MUST output the `<generate_video>` XML tag. DO NOT write",
            "  prose descriptions — output the tag directly.",
            "- Translate the user's request into a highly detailed English prompt describing",
            "  subject, camera movement, lighting, and style.",
            "",
            "Syntax for creating a new clip:",
            '<generate_video name="sunset_clip.mp4" duration="5">',
            "  A timelapse of a sunset over the ocean, warm golden light, gentle waves,",
            "  cinematic wide shot, slow camera pan...",
            "</generate_video>",
            "",
            "Syntax for editing an existing clip:",
            '<edit_video name="edited_clip.mp4" sources="sunset_clip.mp4">',
            "  Detailed English instructions describing the edits (trim, restyle,",
            "  change pacing, add motion)...",
            "</edit_video>",
            "",
            "FILE NAMING:",
            "- `name` (REQUIRED): the output file name with extension `.mp4` or `.webm`.",
            "- The tag body is the generation prompt (or editing instructions for edit tags).",
            "",
            "DURATION CONTROL (MANDATORY FOR LENGTH REQUESTS):",
            "- `duration` (OPTIONAL, seconds) is an explicit tag attribute. Describing the",
            "  length inside the prompt text does NOTHING — set the attribute.",
            "",
            "MULTI-SOURCE RULES:",
            "- `sources` (comma-separated workspace paths) is REQUIRED for edit tags; each",
            "  entry must be an existing workspace video file.",
            "- The output is saved as a NEW file — the source is never overwritten.",
            "=== END VIDEO INSTRUCTIONS ===",
            "",
        ]
        return "\n".join(lines)

    def _build_media_generation_instructions(self) -> str:
        """
        Single authoritative media-doctrine seam: image + music + speech + video.

        Each block self-gates on its own capability probe, so a section is
        advertised ONLY when the matching profile is active (or lazily
        mountable). Returns "" when no media capability exists at all. This is
        the ONLY place that composes all four blocks — every sibling builder is
        image/music/speech/video-only, which guarantees each tag family is
        emitted exactly once per session.
        """
        return (
            self._build_image_generation_instructions()
            + self._build_music_generation_instructions()
            + self._build_speech_generation_instructions()
            + self._build_video_generation_instructions()
        )

    def _build_inline_widget_instructions(self) -> str:
        # Retrieve the custom widget CSS or use a modern, sober dark-mode default
        css_text = getattr(self, "widget_css", None) or (
            "body {\n"
            "  font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, sans-serif;\n"
            "  background-color: #0f172a;\n"
            "  color: #f8fafc;\n"
            "  margin: 0;\n"
            "  padding: 16px;\n"
            "  box-sizing: border-box;\n"
            "  display: flex;\n"
            "  flex-direction: column;\n"
            "  align-items: center;\n"
            "  justify-content: center;\n"
            "  min-height: 100vh;\n"
            "  overflow: hidden;\n"
            "}\n"
            "button {\n"
            "  background-color: #4f46e5;\n"
            "  color: #ffffff;\n"
            "  border: none;\n"
            "  padding: 8px 16px;\n"
            "  border-radius: 6px;\n"
            "  font-weight: 600;\n"
            "  cursor: pointer;\n"
            "}\n"
            "button:hover { background-color: #4338ca; }"
        )

        lines = [
            "",
            "=== INTERACTIVE WIDGET SYSTEM (EDUCATIONAL & EPHEMERAL) ===",
            "Widgets (`<lollms_inline>`) are STRICTLY for in-context, ephemeral educational demonstrations.",
            "Think of them as interactive animations or diagrams used by platforms like Brilliant.org to teach a concept.",
            "",
            "🚨 CRITICAL BOUNDARY RULE (MANDATORY):",
            "1. **WIDGETS (`<lollms_inline>`)**: Use ONLY for teaching, explaining, or visualizing concepts directly in the chat.",
            "   They are ephemeral, disappear when the chat scrolls, and are NOT real applications.",
            "2. **ARTIFACTS (`<artifact>`)**: Use for ALL real coding, games, tools, scripts, and persistent applications.",
            "   If the user asks to 'build a game', 'create an app', or 'write a script', you MUST use `<artifact>`.",
            "   NEVER use `<lollms_inline>` to build a game or a real application.",
            "",
            "🚨 STRICT VISUAL BOUNDARIES (MANDATORY):",
            "Widgets are constrained to a 600x400px viewport inside an iframe. They MUST NOT exceed this size.",
            "Do NOT attempt to make them fullscreen or break out of their container.",
            "",
            "🚨 MANDATORY DRAWING ENGINE (BRILLIANT.ORG STYLE):",
            "For any animations, physics simulations, or interactive graphics, you MUST use **D3.js**.",
            "D3.js is a data-driven document engine (SVG/DOM) that allows for smooth, declarative, interactive visualizations.",
            "Include it dynamically in your widget: `var s = document.createElement('script'); s.src = 'https://cdn.jsdelivr.net/npm/d3@7/dist/d3.min.js'; document.head.appendChild(s);`",
            "Wait for it to load before initializing the visualization: `s.onload = function() { /* init D3 here */ };`",
            "",
            "🚨 CRITICAL CHANGE — SIMPLIFIED TAG CONTENTS (MANDATORY):",
            "  • Do NOT write a complete HTML document (no <!DOCTYPE html>, no <html>, <head>, or <body> tags).",
            "  • Start directly with a container <div> tag (max-width: 600px; max-height: 400px;), e.g.:",
            "    <lollms_inline type=\"html\" title=\"Educational Animation\">",
            "    <div id=\"widget-container\" style=\"width: 600px; height: 400px; overflow: hidden;\">",
            "      <!-- Your D3.js SVG stage and interactive elements go here -->",
            "    </div>",
            "    <script>",
            "      // Dynamically load D3.js",
            "      var s = document.createElement('script');",
            "      s.src = 'https://cdn.jsdelivr.net/npm/d3@7/dist/d3.min.js';",
            "      s.onload = function() {",
            "        // Initialize your D3 visualization here",
            "        var svg = d3.select('#widget-container')",
            "                    .append('svg')",
            "                    .attr('width', 600)",
            "                    .attr('height', 400);",
            "        // Add your transitions and interactive logic...",
            "      };",
            "      document.head.appendChild(s);",
            "    </script>",
            "    </lollms_inline>",
            "",
            "🚨 CSS STYLING RULES:",
            "  • The container is automatically loaded inside an iframe wrapped with this pre-defined CSS stylesheet:",
            f"```css\n{css_text}\n```",
            "  • Do NOT include large style blocks inside your output. Rely on classes and elements already styled by the rules above.",
            "",
            "🚨 JAVASCRIPT & SECURITY RULES:",
            "  • For code, you can use <script> tags. To make sure it is secure:",
            "    - Do NOT attempt to access the parent window or document objects (no window.parent, window.top, or top.document).",
            "    - Do NOT write or read cookies, localStorage, or sessionStorage.",
            "    - Only perform relative fetches to `/api/workspace_files/filename.csv` to load datasets.",
            "",
            "💡 DESIGN HINTS FOR BEAUTIFUL ANIMATIONS:",
            "  - Use D3.js for fluid, transition-based animations, force-directed simulations, or interactive data visualizations.",
            "  - Utilize simple state variables to track button clicks, toggles, or slider values to control the animation.",
            "  - Example: Create an interactive spring simulation, a sorting algorithm visualizer, or a geometric proof animation.",
            "=== END INTERACTIVE WIDGET SYSTEM ===",
            ""
        ]
        return "\n".join(lines)


    def _build_note_instructions(self) -> str:
        lines = [
            "",
            "=== NOTE SYSTEM (USER-FACING KNOWLEDGE) ===",
            "",
            "Notes are **persistent documents created for the USER**, not for you.",
            "They serve as a personal knowledge base, reminding the user of facts, decisions, or summaries they can reference in the future.",
            "",
            "✅ WHEN TO CREATE OR UPDATE A NOTE:",
            "  • The user explicitly asks you to 'save a note', 'take a note', or 'remember this for me'.",
            "  • You produced a comprehensive analysis, comparison, or summary that the user would benefit from reading later.",
            "  • Action items, meeting decisions, or project plans are discussed.",
            "",
            "❌ DO NOT create a note for routine conversational answers or one-off calculations.",
            "To create notes, ALWAYS use the actual `<note title=\"...\">...</note>` XML tag.",
            "",
            "=== AUTOMATIC VERSIONING & SURGICAL EDITING (NOTES) ===",
            "1. **Stable Titles**: The system automatically versions notes. NEVER change the `title` attribute to include version numbers (e.g., `title=\"Note v2\"`). Always use the exact original title.",
            "2. **Surgical Updates**: If you are modifying an existing note and the changes are ≤ 60% of the content, you MUST use the Aider `SEARCH/REPLACE` format inside the `<note>` tag. Do NOT rewrite the whole note.",
            "",
            "To CREATE a new note, ALWAYS output the actual `<note title=\"...\">` XML tag in the SAME response where you announce the note:",
            '<note title="Clear, descriptive title">',
            "Content here — plain text or Markdown",
            "</note>",
            "",
            "To EDIT an existing note, use search-and-replace blocks inside the tag:",
            '<note title="Exact Original Title">',
            "<<<<<<< SEARCH",
            "exact lines to replace (copied verbatim, including indentation)",
            "=======",
            "replacement lines",
            ">>>>>>> REPLACE",
            "</note>",
            "",
            "Always add a short explanation outside the tag for the user.",
            "=== END NOTE SYSTEM ===",
            "",
        ]
        return "\n".join(lines)

    def _build_skill_instructions(self) -> str:
        lines = [
            "",
            "=== SKILL SYSTEM (CONTINUOUS LEARNING & BEHAVIOR) ===",
            "",
            "Skills are **persistent knowledge capsules created for YOU (the AI)**, not for the user.",
            "They allow you to learn from experience, remember how to perform complex tasks, avoid repeating past mistakes, and evolve your behavior over time across different sessions.",
            "",
            "✅ WHEN TO CREATE OR UPDATE A SKILL:",
            "  1. The user explicitly asks you to 'create a skill', 'save this technique', or 'remember this rule'.",
            "  2. You discovered a genuinely reusable methodology, a workaround to a recurring bug, or a specific constraint of a library/tool.",
            "  3. You realize you should avoid doing something (e.g., 'Never use X with Y because it crashes').",
            "",
            "❌ DO NOT create a skill for one-off solutions, trivial facts, or non-generalizable content.",
            "To create skills, ALWAYS use the actual `<skill title=\"...\" description=\"...\">...</skill>` XML tag.",
            "",
            "=== AUTOMATIC VERSIONING & SURGICAL EDITING (SKILLS) ===",
            "1. **Stable Titles**: The system automatically versions skills. NEVER change the `title` attribute to include version numbers (e.g., `title=\"Skill v2\"`). Always use the exact original title.",
            "2. **Surgical Updates**: If you are evolving an existing skill and the changes are ≤ 60% of the content, you MUST use the Aider `SEARCH/REPLACE` format inside the `<skill>` tag. Do NOT rewrite the whole skill.",
            "",
            "To CREATE a new skill, ALWAYS output the actual `<skill title=\"...\" description=\"...\" category=\"...\">` XML tag in the SAME response where you announce the skill. Stating in prose that you will create a skill without emitting the tag creates nothing:",
            '<skill title="Concise Skill Name"',
            '       description="One clear sentence explaining what it does"',
            '       category="domain/subdomain">',
            "Content here — Markdown with examples, rules, and usage guidelines",
            "</skill>",
            "",
            "To EVOLVE or EDIT an existing skill, use search-and-replace blocks inside the tag:",
            '<skill title="Exact Original Skill Name">',
            "<<<<<<< SEARCH",
            "exact lines to replace (copied verbatim, including indentation)",
            "=======",
            "replacement lines",
            ">>>>>>> REPLACE",
            "</skill>",
            "",
            "=== END SKILL SYSTEM ===",
            "",
        ]
        return "\n".join(lines)

    def _build_tool_prompt(self, active_tools: Dict[str, Any], orchestrator_persona: bool) -> str:
        """Constructs the tool-related part of the system prompt (the tool registry and calling rules)."""
        if not active_tools:
            return ""

        # Filter out any tools that are actually internal memory tags, which should never be exposed.
        memory_tool_names = {"memory_search", "mem_search", "memory_add", "mem_new", "memory_update", "mem_update", "memory_tag", "mem_tag", "memory_load", "mem_load", "memory_delete", "mem_delete", "mem_rel"}
        
        # Create a new dict containing only the tools that should be visible to the LLM.
        visible_tools = {
            name: spec for name, spec in active_tools.items() if name not in memory_tool_names
        }

        if not visible_tools:
            return ""

        if orchestrator_persona:
            tools_prompt = (
                "\n=== WORKER SPECIALTIES (delegation catalogue — NOT callable by you) ===\n"
                "These are the capabilities held by the specialist workers you spawn.\n"
                "You cannot invoke them yourself. Never emit tool-call tags or tool "
                "syntax of any kind. When a specialist needs one of these "
                "capabilities, describe it in plain words inside your <task> text.\n"
            )
            for t_name, t_spec in visible_tools.items():
                tools_prompt += f"- {t_name}: {t_spec.get('description', '')}\n"
            tools_prompt += "=== END WORKER SPECIALTIES ===\n"
            return tools_prompt

        tools_prompt = "\n=== TOOLS AVAILABLE ===\n"
        tools_prompt += (
            "To use a tool, emit ONE `<tool>` block on its own line, then stop generating.\n"
            "The tool name goes in the `name` attribute. Each parameter is its OWN child tag whose\n"
            "body is the RAW value — no quotes, no braces, no escaping:\n"
            f"{render_tool_call_syntax_example('tool_add', [('a', '7'), ('b', '5')])}\n"
        )
        tools_prompt += (
            "\n=== TOOL CALLING DISCIPLINE (CRITICAL — READ BEFORE CALLING TOOLS) ===\n"
            "1. **NAME GOES IN THE ATTRIBUTE**: `<tool name=\"tool_xyz\">`, never `<tool>{\"name\": ...}`.\n"
            "2. **ONE CHILD TAG PER PARAMETER**: the tag name IS the parameter name. Add `<a>7</a>`, not `\"a\": 7`.\n"
            "3. **RAW BODIES — NEVER ESCAPE**: write code, SQL, JSON, markdown and paths VERBATIM. "
            "Real newlines and real quotes are correct. Do NOT wrap values in quotes and do NOT "
            "turn them into JSON.\n"
            "4. **EXACT CLOSING TAG**: the block ends with `</tool>`. A call with no parameters may be "
            "written `<tool name=\"tool_xyz\"/>`.\n"
            "5. **NEW LINE ONLY**: the `<tool>` block MUST start on a brand new line, never inline in prose.\n"
            "6. **NO PROSE AROUND IT**: no text before or after the block on the same line.\n"
            "7. **NEVER USE A `params=` ATTRIBUTE**: the harness echoes tool calls in the UI as "
            "`<processing type=\"tool\" ... params=\"{...}\">`. That `params=` attribute is a "
            "UI-ONLY rendering detail and is COMPLETELY IGNORED by the tool parser. If you copy "
            "it onto your own `<tool>` call, the tool will receive NO parameters and fail with "
            "missing-parameter errors. ALWAYS pass parameters as child tags, never as a `params=` "
            "attribute or a JSON body.\n\n"
            "❌ WRONG (JSON body — the old format, no longer accepted for new calls):\n"
            "<tool>{\"name\": \"tool_execute_python_code\", \"parameters\": {\"code\": \"print(2+2)\"}}</tool>\n\n"
            "❌ WRONG (`params=` attribute copied from the UI echo — IGNORED, the tool gets no params):\n"
            "<tool name=\"tool_grep_document\" params=\"{\\\"file_name\\\": \\\"index.html\\\", \\\"pattern\\\": \\\"x\\\"}\"></tool>\n\n"
            "❌ WRONG (inline in prose):\n"
            "Sure! Let me run it: <tool name=\"tool_add\"><a>7</a><b>5</b></tool>\n\n"
            "✅ CORRECT (multi-line code passed verbatim, no escaping):\n"
            "<tool name=\"tool_execute_python_code\">\n"
            "<code>\n"
            "import math\n"
            "print(math.factorial(10))\n"
            "</code>\n"
            "</tool>\n\n"
            "✅ CORRECT (EVERY required parameter as its OWN child tag — never omit one,\n"
            "never merge them; big values go verbatim inside their tag):\n"
            "<tool name=\"tool_write_file\">\n"
            "<file_name>src/ui.rs</file_name>\n"
            "<content>\n"
            "fn main() {\n"
            "    println!(\"hello\");\n"
            "}\n"
            "</content>\n"
            "</tool>\n"
            "=== END TOOL CALLING DISCIPLINE ===\n"
        )
        tools_prompt += (
            "\n=== 🏁 TASK COMPLETION PROTOCOL (CRITICAL) ===\n"
            "Your goal is to SOLVE the user's problem, not to infinitely call tools.\n"
            "1. **TOOL CALLS ARE TEMPORARY**: You call a `<tool>` only to gather data you don't have.\n"
            "2. **ANSWERING IS THE GOAL**: Once you have the data, writing a comprehensive, helpful response to the user IS the successful completion of your task.\n"
            "3. **HOW TO FINISH**: When your work is complete, write your final answer to the user and then emit `<done/>` on a new line. This is the ONLY way the turn ends.\n"
            "4. **NEVER LOOP**: If you have already written your final answer, do NOT emit another `<tool>` tag. Emitting a tool call after your answer is a CRITICAL ERROR that ruins the completed task. Terminate with `<done/>`.\n"
            "=== END TASK COMPLETION PROTOCOL ===\n"
        )
        tools_prompt += (
            "\nExact syntax (copy this shape exactly):\n"
            f"{render_tool_call_syntax_example('tool_name', [('param1', 'value1')])}\n\n"
        )
        tools_prompt += "Available tools:\n"
        for t_name, t_spec in visible_tools.items():
            desc = t_spec.get("description", "")
            params_list = t_spec.get("parameters", [])
            param_desc = self._format_tool_parameters(params_list, t_name)
            tools_prompt += f"- {t_name}({param_desc}): {desc}\n"

        # ── 🛡️ PHANTOM TOOL PREVENTION PROTOCOL ──
        allowed_tool_names = list(visible_tools.keys())
        tools_prompt += f"\n🚨 **STRICT TOOL REGISTRY ENFORCEMENT** 🚨\n"
        tools_prompt += f"You are STRICTLY FORBIDDEN from calling any tool not listed above.\n"
        tools_prompt += f"The ONLY valid tool names you may use are: {', '.join(allowed_tool_names)}\n"
        tools_prompt += f"If you need to perform an action and no tool in this list is suitable, DO NOT hallucinate a tool name. Instead, inform the user that the required tool is not available in this session.\n"
        tools_prompt += "=== END TOOLS ===\n"
        
        return tools_prompt

    def _format_tool_parameters(self, params_list: Any, tool_name: str = "") -> str:
        """
        Normalise a tool's `parameters` field into a flat "name: type, name: type" string.

        Supports TWO schemas (both appear in the wild):
          1. Legacy list-of-dicts:  [{"name": "query", "type": "str", ...}, ...]
          2. JSON Schema object:    {"type": "object", "properties": {...}, "required": [...]}

        Never raises — malformed entries are skipped with a warning log.
        """
        if not params_list:
            return ""

        parts: List[str] = []

        # ── Schema 1: JSON Schema object (dict with "properties") ──
        if isinstance(params_list, dict):
            properties = params_list.get("properties")
            if isinstance(properties, dict):
                required = params_list.get("required") or []
                required_set = set(required) if isinstance(required, (list, tuple, set)) else set()
                for p_name, p_spec in properties.items():
                    if not isinstance(p_spec, dict):
                        continue
                    p_type = p_spec.get("type", "any")
                    marker = "" if p_name in required_set else "?"
                    parts.append(f"{p_name}{marker}: {p_type}")
                return ", ".join(parts)
            # Unknown dict shape — log and bail
            ASCIIColors.warning(
                f"[_format_tool_parameters] Tool '{tool_name}' has unrecognised dict-shaped "
                f"parameters (keys={list(params_list.keys())}); skipping."
            )
            return ""

        # ── Schema 2: legacy list-of-dicts ──
        if isinstance(params_list, (list, tuple)):
            for p in params_list:
                if not isinstance(p, dict):
                    ASCIIColors.warning(
                        f"[_format_tool_parameters] Tool '{tool_name}' has non-dict parameter "
                        f"entry {type(p).__name__}={p!r}; skipping."
                    )
                    continue
                p_name = p.get("name")
                p_type = p.get("type", "any")
                if not p_name:
                    ASCIIColors.warning(
                        f"[_format_tool_parameters] Tool '{tool_name}' parameter missing 'name': {p!r}; skipping."
                    )
                    continue
                optional = p.get("optional", False)
                marker = "?" if optional else ""
                parts.append(f"{p_name}{marker}: {p_type}")
            return ", ".join(parts)

        # ── Unknown shape ──
        ASCIIColors.warning(
            f"[_format_tool_parameters] Tool '{tool_name}' has unsupported parameters type "
            f"{type(params_list).__name__}; skipping."
        )
        return ""

    def _build_form_instructions(self) -> str:
        """Instruction for rich interactive form building."""
        return """
=== INTERACTIVE FORMS ===
If you need structured data or multiple details from the user, use <lollms_form>.
The UI will render a rich component and PAUSE your generation until the user submits.

XML Structure:
<lollms_form title="Form Title" description="Subtitle" submit_label="Action">
  <field name="key" label="Display Name" type="TYPE" ...>
    <!-- Options go here for select/radio -->
  </field>
</lollms_form>

Field Types & Attributes:
- text:     <field name="id" label="Name" type="text" placeholder="Hint" />
- textarea: <field name="id" label="Description" type="textarea" />
- select:   (Use BOTH nested <option> tags AND a comma-separated 'options' attribute)
    <field name="id" label="Choose" type="select" options="Choice 1, Choice 2">
      <option>Choice 1</option>
      <option>Choice 2</option>
    </field>
- radio:    (MUST use child <option> tags — FORBIDDEN to use 'options' attribute)
    <field name="id" label="Pick one" type="radio">
      <option>Option A</option>
      <option>Option B</option>
    </field>
- checkbox: <field name="id" label="Enable" type="checkbox" default="true" />
- range:    <field name="id" label="Value" type="range" min="0" max="100" />
- rating:   <field name="id" label="Rate" type="rating" max="5" />

EXAMPLE OF CORRECT FORM:
<lollms_form title="User Survey" description="Please fill this out" submit_label="Submit">
  <field name="user_name" label="Full Name" type="text" placeholder="John Doe" />
  <field name="color" label="Favorite Color" type="select">
    <option>Red</option>
    <option>Blue</option>
    <option>Green</option>
  </field>
  <field name="pref" label="Contact Method" type="radio">
    <option>Email</option>
    <option>Phone</option>
  </field>
</lollms_form>
=== END FORM INSTRUCTIONS ===
"""

    def _build_orchestrator_instructions(self) -> str:
        """
        Reflection & delegation rules for the Orchestrator persona.

        Deliberately contains ZERO tool syntax and ZERO artifact XML: the
        Orchestrator must never learn (or mimic) the worker grammar. Delegation
        is expressed exclusively through <task>/<context_files> blocks, which
        the stream parser intercepts and routes to a spawned Worker.
        """
        return (
            "\n=== DELEGATION PROTOCOL (ORCHESTRATOR MODE) ===\n"
            "You coordinate. You do not execute tools yourself.\n"
            "Each round, choose EXACTLY ONE move:\n"
            "1. ANSWER — Write your final answer to the user, then emit "
            "`<done/>` on a new line.\n"
            "2. DELEGATE — Emit a delegation block when the user's request "
            "requires building, editing, querying, computing, or verifying "
            "anything in the workspace:\n"
            "<task>\n"
            "Precise, self-contained instructions for the specialist.\n"
            "</task>\n"
            "<context_files>\n"
            "filename.py\n"
            "data.csv\n"
            "</context_files>\n"
            "Rules:\n"
            "- The task text must be executable by someone who sees ONLY the "
            "named files and your instructions.\n"
            "- List ONLY files that exist in the workspace tree; one per line.\n"
            "- After delegating, stop generating. The specialist's report will "
            "arrive as `[WORKER REPORT]` in your next round.\n"
            "- Upon receiving a report: verify it against the request, then "
            "ANSWER (or delegate a fix if the report shows failure).\n"
            "- NEVER announce execution in prose. Prose performs nothing.\n"
            "=== END DELEGATION PROTOCOL ===\n"
        )

    def _build_worker_doctrine(self, task: str) -> str:
        """
        Task wrapper for the Worker persona. Prepended to the worker context;
        the full tool/artifact doctrine is injected by chat() in worker mode.
        """
        return (
            "You are a focused specialist agent operating in an isolated "
            "sandbox workspace.\n"
            "You see ONLY: the task below, the contents of the files listed "
            "for you, and the workspace file tree.\n\n"
            f"=== TASK ===\n{task}\n=== END TASK ===\n\n"
            "Complete the task using the available tools and artifact tags. "
            "Work step by step; verify your outputs by running them.\n"
            "When the task is finished, write a concise report of what was "
            "done, what files were created or modified, and any results or "
            "failures, wrapped exactly as:\n"
            "<report>\n...your report...\n</report>\n"
            "Then emit `<done/>` on a new line.\n"
            "If the task is impossible with what you were given, say so in "
            "the report and finish."
        )

    # ─────────────────────────────────── media tag execution (non-streaming) ──

    def _decode_media_payload(self, result: Any, media_prefix: str) -> Optional[bytes]:
        """Normalize a media engine result (bytes / base64 string / dict) to raw bytes.

        Returns None when the payload is absent or undecodable. Never raises —
        this mirrors the streaming dispatcher's ``_decode_media_bytes`` and
        guarantees the non-streaming path survives every backend shape.
        """
        try:
            if isinstance(result, (bytes, bytearray)):
                return bytes(result)
            if isinstance(result, str) and result.strip():
                import base64 as _b64
                return _b64.b64decode(
                    re.sub(rf'^data:{media_prefix}/[^;]+;base64,', '', result.strip())
                )
            if isinstance(result, dict):
                import base64 as _b64
                for key in ("video", "video_bytes", "audio", "audio_bytes", "bytes", "data", "b64"):
                    value = result.get(key)
                    if isinstance(value, (bytes, bytearray)):
                        return bytes(value)
                    if isinstance(value, str) and value.strip():
                        return _b64.b64decode(
                            re.sub(rf'^data:{media_prefix}/[^;]+;base64,', '', value.strip())
                        )
        except Exception:
            return None
        return None

    def _execute_media_tag(
        self,
        *,
        kind: str,
        action: str,
        attrs: Dict[str, str],
        body: str,
        ai_message: 'LollmsMessage',
        affected_artefacts: List[Dict],
        auto_activate_artefacts: bool,
    ) -> str:
        """Execute one media tag from the non-streaming post-processor path.

        ``kind`` is one of ``video`` / ``music`` / ``speech``; ``action`` is
        ``generate`` or ``edit``. Returns the replacement text (a markdown
        anchor on success, an empty string on failure). Never raises — every
        failure path degrades to a warning so the caller's text survives.

        Why this is separate from the streaming dispatcher in ``_mixin_chat``:
        that dispatcher depends on the ``_StreamState`` object model (event
        mode state, ``self.ai_message``, an open processing block). The
        post-processor runs on the plain ``ai_message`` param with a return-
        value contract. This helper reproduces the ESSENTIAL behaviour of the
        streaming path (engine call → decode → disk persist → artefact card
        → markdown anchor) without importing stream state.
        """
        kind_norm = kind.lower().strip()
        if kind_norm not in ("video", "music", "speech"):
            ASCIIColors.warning(f"[media] Unknown media kind '{kind}'; skipping.")
            return ""

        default_ext = {
            "video":  ".mp4",
            "music":  ".mp3",
            "speech": ".wav",
        }[kind_norm]
        anchor_label = {
            "video":  "🎬",
            "music":  "🎵",
            "speech": "🗣️",
        }[kind_norm]
        artefact_type = "video" if kind_norm == "video" else "audio"

        raw_name = attrs.get("name") or attrs.get("title")
        if not raw_name:
            sanitized = re.sub(r'[^A-Za-z0-9_-]+', '_', (body or "").strip())[:24].strip('_')
            raw_name = (sanitized or f"{kind_norm}_{uuid.uuid4().hex[:8]}") + default_ext
        if not raw_name.lower().endswith((".mp4", ".webm", ".mov", ".gif",
                                          ".mp3", ".wav", ".flac", ".ogg", ".m4a")):
            raw_name = raw_name + default_ext
        rel_path = raw_name.replace("\\", "/").strip().lstrip("/")

        client = getattr(self, "lollmsClient", None)
        if client is None:
            ASCIIColors.warning(f"[media] No client available for {kind_norm} {action}; skipping.")
            return ""

        # ── Resolve ENGINE + callable ──
        if kind_norm == "video":
            engine = getattr(client, "ttv", None)
            generate_callable = getattr(engine, "generate_video", None) if engine else None
            edit_callable = getattr(engine, "edit_video", None) if engine else None
        elif kind_norm == "music":
            engine = getattr(client, "ttm", None)
            generate_callable = getattr(engine, "generate_music", None) if engine else None
            edit_callable = getattr(engine, "edit_music", None) if engine else None
        else:  # speech
            engine = getattr(client, "tts", None)
            generate_callable = getattr(engine, "generate_speech", None) if engine else None
            edit_callable = None  # TTS edit surface is not uniformly exposed
            if action == "edit":
                ASCIIColors.warning(
                    "[media] Edit-speech is not supported by the current TTS binding — "
                    "skipping <edit_speech>."
                )
                return ""

        if action == "generate":
            if not callable(generate_callable):
                ASCIIColors.warning(
                    f"[media] {kind_norm} generation requested but the engine does not "
                    f"expose the required callable — skipping."
                )
                return ""
        else:  # edit
            if not callable(edit_callable):
                ASCIIColors.warning(
                    f"[media] {kind_norm} editing requested but the engine does not "
                    f"expose the edit callable — skipping."
                )
                return ""

        # ── Build generation kwargs (pass-through doctrine) ──
        gen_kwargs: Dict[str, Any] = {}
        for int_key in ("duration", "width", "height", "fps", "seed",
                        "num_frames", "num_inference_steps"):
            if int_key in attrs:
                try:
                    gen_kwargs[int_key] = int(attrs[int_key])
                except (TypeError, ValueError):
                    pass
        if attrs.get("negative_prompt"):
            gen_kwargs["negative_prompt"] = attrs["negative_prompt"]
        if kind_norm == "music" and attrs.get("instrumental", "").lower() in ("true", "1", "yes"):
            gen_kwargs["instrumental"] = True
        for str_key in ("voice", "language", "speaker", "voice_id", "genre", "mood"):
            if attrs.get(str_key):
                gen_kwargs[str_key] = attrs[str_key]
        for float_key in ("speed", "rate", "pitch"):
            if float_key in attrs:
                try:
                    gen_kwargs[float_key] = float(attrs[float_key])
                except (TypeError, ValueError):
                    pass

        # ── Resolve source bytes for EDIT actions ──
        source_bytes: Optional[bytes] = None
        if action == "edit":
            sources_attr = (attrs.get("sources") or attrs.get("source") or "").strip()
            if not sources_attr:
                ASCIIColors.warning(
                    f"[media] <edit_{kind_norm}> is missing the required 'sources' attribute — skipping."
                )
                return ""
            first_ref = sources_attr.split(",")[0].strip()
            if not first_ref:
                ASCIIColors.warning(
                    f"[media] <edit_{kind_norm}> has an empty source reference — skipping."
                )
                return ""
            try:
                from pathlib import Path as _Path
                ws_root = _Path(getattr(self, 'workspace_data_path', '') or './data_workspace').resolve()
                candidate = (ws_root / first_ref).resolve()
                if str(candidate).startswith(str(ws_root)) and candidate.is_file():
                    source_bytes = candidate.read_bytes()
            except Exception as disk_ex:
                ASCIIColors.warning(
                    f"[media] Could not hydrate source '{first_ref}' for <edit_{kind_norm}>: {disk_ex}"
                )
            if source_bytes is None:
                ASCIIColors.warning(
                    f"[media] Source file '{first_ref}' was not found in the workspace — "
                    f"<edit_{kind_norm}> skipped."
                )
                return ""

        # ── Invoke the engine ──
        payload_bytes: Optional[bytes] = None
        try:
            if action == "generate":
                if kind_norm == "speech":
                    if not body.strip():
                        ASCIIColors.warning("[media] <generate_speech> has an empty body — skipping.")
                        return ""
                    result = generate_callable(body.strip(), **gen_kwargs)
                else:
                    result = generate_callable(body, **gen_kwargs)
            else:  # edit
                if kind_norm == "music":
                    result = edit_callable(source_bytes, body, **gen_kwargs)
                else:
                    # TTV edit_video signature accepts source bytes + prompt.
                    result = edit_callable(source_bytes, body, **gen_kwargs)
            payload_bytes = self._decode_media_payload(result, kind_norm if kind_norm != "music" else "audio")
        except Exception as gen_ex:
            trace_exception(gen_ex)
            ASCIIColors.warning(
                f"[media] {kind_norm} {action} failed: {gen_ex}"
            )
            return ""

        if not payload_bytes:
            ASCIIColors.warning(
                f"[media] {kind_norm} {action} produced no usable payload — skipping."
            )
            return ""

        # ── Persist to workspace + artefact card ──
        try:
            from pathlib import Path as _Path
            ws_root = _Path(getattr(self, 'workspace_data_path', '') or './data_workspace').resolve()
            ws_root.mkdir(parents=True, exist_ok=True)
            disk_path = ws_root / rel_path
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            disk_path.write_bytes(payload_bytes)
        except Exception as write_ex:
            trace_exception(write_ex)
            ASCIIColors.warning(
                f"[media] Failed to write {kind_norm} '{rel_path}' to disk: {write_ex}"
            )
            return ""

        prompt_summary = (body or "")[:200]
        meta_card = (
            f"### {kind_norm.capitalize()}: `{rel_path}`\n\n"
            f"Generated via the {kind_norm} engine.\n"
            f"- **Type**: {kind_norm.capitalize()} (AS-IS physical artefact)\n"
            f"- **Prompt**: {prompt_summary}\n"
            f"- **Location**: `./{rel_path}`\n\n"
            f"> **Action**: Reference this file in your answer with `./{rel_path}`."
        )

        from pathlib import Path as _Path
        art: Optional[Dict] = None
        try:
            art = self.artefacts.add(
                title=rel_path,
                artefact_type=artefact_type,
                content=meta_card,
                file_ext=_Path(rel_path).suffix or default_ext,
                active=auto_activate_artefacts,
            )
            if art and not any(a.get('title') == rel_path for a in affected_artefacts):
                affected_artefacts.append(art)
        except Exception as persist_ex:
            trace_exception(persist_ex)
            ASCIIColors.warning(
                f"[media] '{rel_path}' was written to disk but artefact registration failed: "
                f"{persist_ex}"
            )

        ASCIIColors.success(f"[media] {kind_norm.capitalize()} '{rel_path}' generated and saved.")
        stem = _Path(rel_path).stem
        return f"\n\n[{anchor_label} {stem}](./{rel_path})\n"

    # ─────────────────────────────────── LLM response post-processor ─────────

    def _post_process_llm_response(
        self,
        text: str,
        ai_message: 'LollmsMessage',
        enable_image_generation: bool = False,
        enable_image_editing:    bool = False,
        enable_video_generation: bool = False,
        enable_video_editing:    bool = False,
        enable_music_generation: bool = False,
        enable_music_editing:    bool = False,
        enable_speech_generation: bool = False,
        auto_activate_artefacts: bool = True,
        enable_inline_widgets:   bool = True,
        enable_notes:            bool = True,
        enable_skills:           bool = False,
        enable_forms:            bool = True,
        enable_silent_artefact_explanation: bool = True,
        already_processed_artifacts: Optional[List[str]] = None,
    ) -> Tuple[str, List[Dict]]:
        """
        Scans the raw LLM response for XML action tags and applies them.

        Handled tags:
            <artifact …>…</artifact>   Create or patch a named artefact.
            <generate_image …>…        Image generation via TTI binding.
            <edit_image …>…            Image editing via TTI binding.
            <generate_video …>…        Video generation via TTV binding.
            <edit_video …>…            Video editing via TTV binding.
            <generate_music …>…        Music generation via TTM binding.
            <edit_music …>…            Music editing via TTM binding.
            <generate_speech …>…       Speech synthesis via TTS binding.
            <edit_speech …>…           Speech editing via TTS binding.
            <lollms_inline …>…         Inline interactive HTML widget.
            <note …>…                  Persistent note (ArtefactType.NOTE).
            <skill …>…                 Knowledge capsule (ArtefactType.SKILL).
            <lollms_form …>…           Interactive form (MSG_TYPE_FORM_READY).

        NOTE: <artefact_image id="..."/> anchors are NOT processed here —
        they are preserved verbatim in the text so the UI can render them.
        """
        # Un-escape any backticks or markdown characters accidentally escaped by the LLM
        text = re.sub(r'\\(`{1,3})', r'\1', text)
        text = text.replace(r'\*', '*').replace(r'\_', '_')
        # ── Mask code blocks and think blocks so XML inside them isn't processed ─────
        code_blocks: Dict[str, str] = {}

        def mask_code_block(match):
            placeholder = f"__CODE_BLOCK_{uuid.uuid4().hex}__"
            code_blocks[placeholder] = match.group(0)
            return placeholder

        # Mask think blocks first to prevent processing any XML tags generated inside the thoughts
        masked_text = re.sub(r'<think>[\s\S]*?(?:</think>|$)', mask_code_block, text, flags=re.IGNORECASE)

        # Mask code blocks
        masked_text = re.sub(r'(`{3,})[\s\S]*?\1', mask_code_block, masked_text)
        masked_text = re.sub(r'`[^`]+`',           mask_code_block, masked_text)

        has_artefact = bool(re.search(r'^[ \t]*<(?:revert_)?art[ei]fact[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_gen      = bool(re.search(r'^[ \t]*<generate_image[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_edit     = bool(re.search(r'^[ \t]*<edit_image[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_gen_vid  = enable_video_generation and bool(
            re.search(r'^[ \t]*<generate_video[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_edit_vid = enable_video_editing and bool(
            re.search(r'^[ \t]*<edit_video[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_gen_mus  = enable_music_generation and bool(
            re.search(r'^[ \t]*<generate_music[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_edit_mus = enable_music_editing and bool(
            re.search(r'^[ \t]*<edit_music[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_gen_spe  = enable_speech_generation and bool(
            re.search(r'^[ \t]*<generate_speech[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_edit_spe = enable_speech_generation and bool(
            re.search(r'^[ \t]*<edit_speech[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_note     = enable_notes and bool(
            re.search(r'^[ \t]*<note[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_skill    = enable_skills and bool(
            re.search(r'^[ \t]*<skill[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))
        has_form     = enable_forms and bool(
            re.search(r'^[ \t]*<lollms_form[\s>]', masked_text, re.IGNORECASE | re.MULTILINE))

        if not (has_artefact or has_gen or has_edit
                or has_gen_vid or has_edit_vid
                or has_gen_mus or has_edit_mus
                or has_gen_spe or has_edit_spe
                or has_note or has_skill or has_form):
            return text, []

        cleaned             = masked_text
        affected_artefacts: List[Dict] = []

        def _parse_attrs(attr_str: str) -> Dict[str, str]:
            return {m.group(1): m.group(2)
                    for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attr_str)}

        # ── 1. Artifact create / patch ────────────────────────────────────────
        if has_artefact:
            _active_cb = getattr(self, '_active_callback', None)

            def _artefact_event(artefact: Dict, is_new: bool):
                if not _active_cb:
                    return
                import json as _json
                from lollms_client.lollms_types import MSG_TYPE as _MT
                event_type = "artifact_created" if is_new else "artifact_updated"
                try:
                    _active_cb(
                        _json.dumps({
                            "type":     event_type,
                            "title":    artefact.get("title"),
                            "version":  artefact.get("version"),
                            "art_type": artefact.get("type"),
                        }),
                        _MT.MSG_TYPE_ARTEFACTS_STATE_CHANGED,
                        {"artefact": artefact, "is_new": is_new},
                    )
                except Exception:
                    pass

            cleaned, affected_artefacts = self.artefacts._apply_artefact_xml(
                cleaned, auto_activate=auto_activate_artefacts,
                replacements=code_blocks,
                event_callback=_artefact_event,
                already_processed_artifacts=already_processed_artifacts,
            )

        # ── 2. Image generation → message.images & Workspace Artifacts ──
        if has_gen:
            tti = getattr(self.lollmsClient, 'tti', None)
            if tti is None:
                ASCIIColors.warning(
                    "<generate_image> found but lollmsClient.tti is None — skipping.")
            else:
                gen_pattern = re.compile(
                    r'^[ \t]*<generate_image\s*([^>]*)>(.*?)</generate_image>',
                    re.DOTALL | re.IGNORECASE | re.MULTILINE,
                )

                def handle_generate(match: re.Match) -> str:
                    attrs  = _parse_attrs(match.group(1))
                    prompt = match.group(2).strip()
                    for placeholder, original in code_blocks.items():
                        prompt = prompt.replace(placeholder, original)
                        for k, v in attrs.items():
                            if placeholder in v:
                                attrs[k] = v.replace(placeholder, original)
                    width  = int(attrs.get('width',  1024))
                    height = int(attrs.get('height', 1024))
                    try:
                        img_bytes = tti.generate_image(
                            prompt=prompt, width=width, height=height)
                        if img_bytes:
                            import base64
                            img_b64 = base64.b64encode(img_bytes).decode('utf-8')

                            # 1. Append to chat bubble image pack
                            ai_message.add_image_pack(
                                images=[img_b64],
                                group_type="generated",
                                active_by_default=True,
                                title=attrs.get('name', f'gen_{uuid.uuid4().hex[:6]}'),
                                prompt=prompt,
                            )

                            # 2. Ingest as persistent image workspace artifact
                            art_title = attrs.get('name', attrs.get('title', f"generated_image_{uuid.uuid4().hex[:6]}"))
                            art = self.artefacts.add(
                                title=art_title,
                                artefact_type=ArtefactType.IMAGE,
                                content=f"### Generated Image: '{prompt}'\n\n<artefact_image id=\"{art_title}::0\" />",
                                images=[img_b64],
                                image_media_types=["image/png"],
                                active=auto_activate_artefacts
                            )
                            affected_artefacts.append(art)

                            ASCIIColors.success(
                                f"Generated image ({width}×{height}) and created workspace artifact '{art_title}'.")
                            return f'\n<artefact_image id="{art_title}::0" />\n'
                    except Exception as e:
                        ASCIIColors.warning(f"Image generation failed: {e}")
                    return ''

                cleaned = gen_pattern.sub(handle_generate, cleaned)

        # ── 3. Image editing → message.images ────────────────────────────────
        if has_edit:
            tti = getattr(self.lollmsClient, 'tti', None)
            if tti is None:
                ASCIIColors.warning(
                    "<edit_image> found but lollmsClient.tti is None — skipping.")
            else:
                edit_pattern = re.compile(
                    r'^[ \t]*<edit_image\s*([^>]*)>(.*?)</edit_image>',
                    re.DOTALL | re.IGNORECASE | re.MULTILINE,
                )

                def _resolve_edit_source(ref: str) -> Optional[str]:
                    """Resolves one image reference: artefact DB pixels → disk twin."""
                    ref_clean = (ref or '').strip()
                    if not ref_clean:
                        return None
                    a = self.artefacts.get(ref_clean)
                    if a and a.get('images'):
                        return a['images'][-1]
                    try:
                        from pathlib import Path as _Path
                        ws_root = _Path(getattr(self, 'workspace_data_path', '') or './data_workspace').resolve()
                        candidate = (ws_root / ref_clean).resolve()
                        if str(candidate).startswith(str(ws_root)) and candidate.is_file():
                            import base64 as _b64
                            return _b64.b64encode(candidate.read_bytes()).decode('utf-8')
                    except Exception as disk_ex:
                        ASCIIColors.warning(
                            f"<edit_image> disk hydration failed for '{ref_clean}': {disk_ex}")
                    return None

                def handle_edit(match: re.Match) -> str:
                    attrs  = _parse_attrs(match.group(1))
                    prompt = match.group(2).strip()
                    for placeholder, original in code_blocks.items():
                        prompt = prompt.replace(placeholder, original)
                        for k, v in attrs.items():
                            if placeholder in v:
                                attrs[k] = v.replace(placeholder, original)

                    sources_attr = (attrs.get('sources') or attrs.get('source') or '').strip()
                    resolved_sources: List[str] = []
                    if sources_attr:
                        for ref in sources_attr.split(','):
                            b64 = _resolve_edit_source(ref.strip())
                            if b64:
                                resolved_sources.append(b64)
                            else:
                                ASCIIColors.warning(
                                    f"<edit_image sources> — could not resolve '{ref.strip()}'; skipped.")
                    else:
                        artefact_name = attrs.get('name', '')
                        source_b64 = _resolve_edit_source(artefact_name) if artefact_name else None
                        if source_b64 is None:
                            active_imgs = ai_message.get_active_images()
                            if active_imgs:
                                source_b64 = active_imgs[-1]
                        if source_b64 is not None:
                            resolved_sources.append(source_b64)

                    if not resolved_sources:
                        ASCIIColors.warning(
                            "<edit_image> — no source image available; skipping.")
                        return match.group(0)
                    edit_width: Optional[int] = None
                    edit_height: Optional[int] = None
                    try:
                        if 'width' in attrs:
                            edit_width = max(64, min(int(attrs['width']), 4096))
                        if 'height' in attrs:
                            edit_height = max(64, min(int(attrs['height']), 4096))
                    except (TypeError, ValueError):
                        edit_width = None
                        edit_height = None

                    try:
                        if edit_width is not None and edit_height is not None:
                            img_bytes = tti.edit_image(
                                images=resolved_sources, prompt=prompt,
                                width=edit_width, height=edit_height,
                            )
                        else:
                            img_bytes = tti.edit_image(images=resolved_sources, prompt=prompt)
                        if img_bytes:
                            import base64
                            edited_b64 = base64.b64encode(img_bytes).decode('utf-8')

                            art_title = attrs.get('name', attrs.get('title', f"edited_image_{uuid.uuid4().hex[:6]}"))
                            ai_message.add_image_pack(
                                images=[edited_b64],
                                group_type="edited",
                                active_by_default=True,
                                title=art_title,
                                prompt=prompt,
                            )

                            art = self.artefacts.add(
                                title=art_title,
                                artefact_type=ArtefactType.IMAGE,
                                content=f"### Edited Image: '{prompt}'\n\n<artefact_image id=\"{art_title}::0\" />",
                                images=[edited_b64],
                                image_media_types=["image/png"],
                                active=auto_activate_artefacts
                            )
                            affected_artefacts.append(art)
                            ASCIIColors.success("Edited image added to message and saved as workspace artifact.")
                            return f'\n<artefact_image id="{art_title}::0" />\n'
                    except Exception as e:
                        ASCIIColors.warning(f"Image edit failed: {e}")
                    return ''

                cleaned = edit_pattern.sub(handle_edit, cleaned)

        # ── 4. Video generation / editing (TTV) ──────────────────────────────
        # Symmetric with the <generate_image>/<edit_image> handlers above: the
        # post-processor is the non-streaming counterpart of the streaming
        # dispatcher. It must honour every media tag the doctrine advertises.
        if has_gen_vid or has_edit_vid:
            ttv = getattr(self.lollmsClient, 'ttv', None)
            ttv_ok = ttv is not None and callable(getattr(ttv, 'generate_video', None))
            if not ttv_ok:
                ASCIIColors.warning(
                    "<generate_video>/<edit_video> found but lollmsClient.ttv is None or "
                    "does not expose generate_video — skipping."
                )
            else:
                if has_gen_vid:
                    gen_vid_pattern = re.compile(
                        r'^[ \t]*<generate_video\s*([^>]*)>(.*?)</generate_video>',
                        re.DOTALL | re.IGNORECASE | re.MULTILINE,
                    )

                    def handle_generate_video(match: re.Match) -> str:
                        attrs  = _parse_attrs(match.group(1))
                        prompt = match.group(2).strip()
                        for placeholder, original in code_blocks.items():
                            prompt = prompt.replace(placeholder, original)
                            for k, v in attrs.items():
                                if placeholder in v:
                                    attrs[k] = v.replace(placeholder, original)
                        return self._execute_media_tag(
                            kind="video",
                            action="generate",
                            attrs=attrs,
                            body=prompt,
                            ai_message=ai_message,
                            affected_artefacts=affected_artefacts,
                            auto_activate_artefacts=auto_activate_artefacts,
                        )

                    cleaned = gen_vid_pattern.sub(handle_generate_video, cleaned)

                if has_edit_vid:
                    edit_vid_pattern = re.compile(
                        r'^[ \t]*<edit_video\s*([^>]*)>(.*?)</edit_video>',
                        re.DOTALL | re.IGNORECASE | re.MULTILINE,
                    )

                    def handle_edit_video(match: re.Match) -> str:
                        attrs  = _parse_attrs(match.group(1))
                        prompt = match.group(2).strip()
                        for placeholder, original in code_blocks.items():
                            prompt = prompt.replace(placeholder, original)
                            for k, v in attrs.items():
                                if placeholder in v:
                                    attrs[k] = v.replace(placeholder, original)
                        return self._execute_media_tag(
                            kind="video",
                            action="edit",
                            attrs=attrs,
                            body=prompt,
                            ai_message=ai_message,
                            affected_artefacts=affected_artefacts,
                            auto_activate_artefacts=auto_activate_artefacts,
                        )

                    cleaned = edit_vid_pattern.sub(handle_edit_video, cleaned)

        # ── 4b. Music generation / editing (TTM) ─────────────────────────────
        if has_gen_mus or has_edit_mus:
            ttm = getattr(self.lollmsClient, 'ttm', None)
            ttm_ok = ttm is not None and callable(getattr(ttm, 'generate_music', None))
            if not ttm_ok:
                ASCIIColors.warning(
                    "<generate_music>/<edit_music> found but lollmsClient.ttm is None or "
                    "does not expose generate_music — skipping."
                )
            else:
                if has_gen_mus:
                    gen_mus_pattern = re.compile(
                        r'^[ \t]*<generate_music\s*([^>]*)>(.*?)</generate_music>',
                        re.DOTALL | re.IGNORECASE | re.MULTILINE,
                    )

                    def handle_generate_music(match: re.Match) -> str:
                        attrs  = _parse_attrs(match.group(1))
                        prompt = match.group(2).strip()
                        for placeholder, original in code_blocks.items():
                            prompt = prompt.replace(placeholder, original)
                            for k, v in attrs.items():
                                if placeholder in v:
                                    attrs[k] = v.replace(placeholder, original)
                        return self._execute_media_tag(
                            kind="music",
                            action="generate",
                            attrs=attrs,
                            body=prompt,
                            ai_message=ai_message,
                            affected_artefacts=affected_artefacts,
                            auto_activate_artefacts=auto_activate_artefacts,
                        )

                    cleaned = gen_mus_pattern.sub(handle_generate_music, cleaned)

                if has_edit_mus:
                    edit_mus_pattern = re.compile(
                        r'^[ \t]*<edit_music\s*([^>]*)>(.*?)</edit_music>',
                        re.DOTALL | re.IGNORECASE | re.MULTILINE,
                    )

                    def handle_edit_music(match: re.Match) -> str:
                        attrs  = _parse_attrs(match.group(1))
                        prompt = match.group(2).strip()
                        for placeholder, original in code_blocks.items():
                            prompt = prompt.replace(placeholder, original)
                            for k, v in attrs.items():
                                if placeholder in v:
                                    attrs[k] = v.replace(placeholder, original)
                        return self._execute_media_tag(
                            kind="music",
                            action="edit",
                            attrs=attrs,
                            body=prompt,
                            ai_message=ai_message,
                            affected_artefacts=affected_artefacts,
                            auto_activate_artefacts=auto_activate_artefacts,
                        )

                    cleaned = edit_mus_pattern.sub(handle_edit_music, cleaned)

        # ── 4c. Speech synthesis / editing (TTS) ─────────────────────────────
        if has_gen_spe or has_edit_spe:
            tts = getattr(self.lollmsClient, 'tts', None)
            tts_ok = tts is not None and callable(
                getattr(tts, 'generate_speech', None) or getattr(tts, 'generate_audio', None)
            )
            if not tts_ok:
                ASCIIColors.warning(
                    "<generate_speech>/<edit_speech> found but lollmsClient.tts is None or "
                    "does not expose generate_speech — skipping."
                )
            else:
                if has_gen_spe:
                    gen_spe_pattern = re.compile(
                        r'^[ \t]*<generate_speech\s*([^>]*)>(.*?)</generate_speech>',
                        re.DOTALL | re.IGNORECASE | re.MULTILINE,
                    )

                    def handle_generate_speech(match: re.Match) -> str:
                        attrs = _parse_attrs(match.group(1))
                        text  = match.group(2).strip()
                        for placeholder, original in code_blocks.items():
                            text = text.replace(placeholder, original)
                            for k, v in attrs.items():
                                if placeholder in v:
                                    attrs[k] = v.replace(placeholder, original)
                        return self._execute_media_tag(
                            kind="speech",
                            action="generate",
                            attrs=attrs,
                            body=text,
                            ai_message=ai_message,
                            affected_artefacts=affected_artefacts,
                            auto_activate_artefacts=auto_activate_artefacts,
                        )

                    cleaned = gen_spe_pattern.sub(handle_generate_speech, cleaned)

                if has_edit_spe:
                    edit_spe_pattern = re.compile(
                        r'^[ \t]*<edit_speech\s*([^>]*)>(.*?)</edit_speech>',
                        re.DOTALL | re.IGNORECASE | re.MULTILINE,
                    )

                    def handle_edit_speech(match: re.Match) -> str:
                        attrs  = _parse_attrs(match.group(1))
                        prompt = match.group(2).strip()
                        for placeholder, original in code_blocks.items():
                            prompt = prompt.replace(placeholder, original)
                            for k, v in attrs.items():
                                if placeholder in v:
                                    attrs[k] = v.replace(placeholder, original)
                        return self._execute_media_tag(
                            kind="speech",
                            action="edit",
                            attrs=attrs,
                            body=prompt,
                            ai_message=ai_message,
                            affected_artefacts=affected_artefacts,
                            auto_activate_artefacts=auto_activate_artefacts,
                        )

                    cleaned = edit_spe_pattern.sub(handle_edit_speech, cleaned)

        # ── 5. Notes ──────────────────────────────────────────────────────────
        if has_note:
            note_pattern = re.compile(
                r'^[ \t]*<note\s*([^>]*?)>(.*?)</note>|^[ \t]*<note\s*([^>]*?/?)>',
                re.DOTALL | re.IGNORECASE | re.MULTILINE,
            )

            def handle_note(match: re.Match) -> str:
                # Handle both standard tags and self-closing/attribute-based tags
                if match.group(2) is not None:
                    attrs   = _parse_attrs(match.group(1))
                    content = match.group(2)
                    attrs_str = match.group(1)
                else:
                    attrs   = _parse_attrs(match.group(3))
                    content = attrs.get('content', attrs.get('Content', ''))
                    attrs_str = match.group(3)

                for placeholder, original in code_blocks.items():
                    content = content.replace(placeholder, original)
                    for k, v in attrs.items():
                        if placeholder in v:
                            attrs[k] = v.replace(placeholder, original)

                title = (attrs.get('title') or attrs.get('name') or
                         f'note_{uuid.uuid4().hex[:8]}')

                note_artefact = self.artefacts.add(
                    title         = title,
                    artefact_type = ArtefactType.NOTE,
                    content       = content.strip(),
                    active        = auto_activate_artefacts,
                )
                affected_artefacts.append(note_artefact)
                ASCIIColors.success(f"Note '{title}' saved.")
                return f'<note {attrs_str}>\n[content stripped, refer to the artefact for details]\n</note>'

            cleaned = note_pattern.sub(handle_note, cleaned)

        # ── 6. Skills ─────────────────────────────────────────────────────────
        if has_skill:
            skill_pattern = re.compile(
                r'^[ \t]*<skill\s*([^>]*)>(.*?)</skill>',
                re.DOTALL | re.IGNORECASE | re.MULTILINE,
            )

            def handle_skill(match: re.Match) -> str:
                attrs   = _parse_attrs(match.group(1))
                content = match.group(2)

                for placeholder, original in code_blocks.items():
                    content = content.replace(placeholder, original)
                    for k, v in attrs.items():
                        if placeholder in v:
                            attrs[k] = v.replace(placeholder, original)

                title       = (attrs.get('title') or attrs.get('name') or
                               f'skill_{uuid.uuid4().hex[:8]}')
                description = attrs.get('description', '')
                category    = attrs.get('category', '')

                personality = getattr(self, '_active_personality', None)
                is_handbag = bool(
                    personality 
                    and getattr(personality, 'handbag_path', None) 
                    and getattr(personality, 'skills_manager', None)
                )

                if is_handbag and personality.skills_manager:
                    try:
                        personality.skills_manager.create_skill(
                            title=title,
                            content=content.strip(),
                            description=description,
                            category=category
                        )
                        ASCIIColors.success(f"Skill '{title}' saved to handbag '{personality.handbag_path.name}'.")
                    except Exception as sm_err:
                        ASCIIColors.warning(f"Handbag skill creation error: {sm_err}")
                else:
                    skill_artefact = self.artefacts.add(
                        title         = title,
                        artefact_type = ArtefactType.SKILL,
                        content       = content.strip(),
                        active        = auto_activate_artefacts,
                        description   = description,
                        category      = category,
                    )
                    affected_artefacts.append(skill_artefact)
                    ASCIIColors.success(
                        f"Skill '{title}' saved as discussion artefact"
                        + (f" [{category}]" if category else "") + "."
                    )

                return f'<skill {match.group(1)}>\n[content stripped, refer to the artefact for details]\n</skill>'


            cleaned = skill_pattern.sub(handle_skill, cleaned)

        # ── Unmask code blocks ────────────────────────────────────────────────
        for placeholder, original in code_blocks.items():
            cleaned = cleaned.replace(placeholder, original)

        cleaned = cleaned.strip()

        # ── 8. Silent-artifact guard ──────────────────────────────────────────
        # Generates a human-readable summary when the LLM reply was entirely
        # consumed by artifact/note/skill/form tags and nothing visible remains.
        #
        # FIX: the original code referenced an undefined `meta_now2` variable
        # when summarising forms.  We now iterate affected_artefacts directly
        # and detect form artefacts by type, matching the same pattern used for
        # notes and skills above.
        # 
        # NOTE: The cleaned text may contain SYSTEM markers like [🔒SYSTEM_ARTIFACT_CREATED:...
        # We strip these before checking if cleaned is empty, as they are infrastructure not content.
        if enable_silent_artefact_explanation and not cleaned:
            summary_parts: List[str] = []

            # Strip SYSTEM markers from cleaned check - they don't count as real content
            cleaned_no_markers = re.sub(r'\[🔒SYSTEM_[^\]]+\]', '', cleaned or '')
            if cleaned_no_markers.strip():
                return cleaned, affected_artefacts  # Has real content, no summary needed

            non_note_non_skill = [
                a for a in affected_artefacts
                if a.get('type') not in (ArtefactType.NOTE, ArtefactType.SKILL)
            ]
            for art in non_note_non_skill:
                atype     = art.get('type', 'artifact')
                title     = art.get('title', 'untitled')
                lang      = art.get('language', '')
                art_ver   = art.get('version', 1)
                desc      = art.get('description', '')
                img_count = len(art.get('images') or [])
                lang_str  = f" ({lang})"       if lang           else ""
                ver_str   = f" — version {art_ver}" if art_ver > 1 else ""
                desc_str  = f": {desc}"         if desc           else ""
                img_str   = f" · {img_count} image(s)" if img_count else ""
                summary_parts.append(
                    f"📄 Created **{title}**{lang_str} [{atype}{ver_str}]{desc_str}{img_str}."
                )

            notes = [a for a in affected_artefacts if a.get('type') == ArtefactType.NOTE]
            for note in notes:
                title      = note.get('title', 'untitled')
                first_line = next(
                    (l.strip() for l in note.get('content', '').splitlines() if l.strip()),
                    ''
                )
                peek = f" — {first_line[:80]}…" if first_line else ""
                summary_parts.append(f"📝 Saved note **{title}**{peek}")

            skills = [a for a in affected_artefacts if a.get('type') == ArtefactType.SKILL]
            for skill in skills:
                title    = skill.get('title', 'untitled')
                category = skill.get('category', '')
                desc     = skill.get('description', '')
                cat_str  = f" [{category}]" if category else ""
                desc_str = f" — {desc}"     if desc     else ""
                summary_parts.append(f"🎓 Skill saved **{title}**{cat_str}{desc_str}.")

            # Widget anchors embedded in the (now empty) cleaned text won't be
            # present, but we can count them from the original masked_text.
            widget_count = len(re.findall(
                r'<lollms_inline\s+[^>]*>',
                masked_text,
            ))
            for _ in range(widget_count):
                summary_parts.append(
                    "🎛️ Interactive widget ready — use the controls below to explore the concept."
                )

            # Forms: detected by the has_form flag; we summarise based on the
            # lollms_form tags present in the original masked text rather than
            # relying on an artefact store entry (forms are not stored as
            # artefacts — they are rendered inline).
            if has_form:
                for fm in re.finditer(
                    r'<lollms_form\s+([^>]*)>',
                    masked_text,
                    re.IGNORECASE,
                ):
                    f_attrs  = _parse_attrs(fm.group(1))
                    f_title  = f_attrs.get('title', 'Form')
                    summary_parts.append(
                        f"📋 Form ready: **{f_title}** — please fill in the fields above."
                    )

            if summary_parts:
                cleaned = "\n".join(summary_parts)
                ASCIIColors.info(
                    "[silent-artifact guard] Auto-generated explanation appended.")

        return cleaned, affected_artefacts

    def _build_powerpoint_instructions(self) -> str:
        """PowerPoint doctrine: 16:9 awareness, template discovery, transient visual verification."""
        return (
            "\n=== POWERPOINT TOOLS PROTOCOL ===\n"
            "1. **SLIDE SIZE (16:9)**: every new deck is created at 16:9 — 13.333in x 7.5in "
            "(EMU 12192000 x 6858000). The root `prs` is pre-bound. Position all shapes "
            "within these bounds.\n"
            "2. **TEMPLATE AWARENESS FIRST**: before building, call `tool_pptx_info` to "
            "discover the deck's slide layouts (names + placeholder idx/type) and theme "
            "fonts. Add slides via `prs.slide_layouts[i]` using the layout index you found.\n"
            "3. **VISUAL VERIFICATION**: after building or editing, call `tool_view_slides` "
            "to SEE rendered slides — a maximum of 4 slides per call. The images are "
            "attached to the CURRENT ROUND ONLY and are never stored in the workspace. "
            "Look at them and verify layout, overflow and positioning before finishing.\n"
            "4. **IMPORTS**: recipe code may import ONLY from the whitelist (pptx.* plus "
            "safe stdlib modules). All core design symbols (Presentation, Inches, Pt, Emu, "
            "RGBColor, MSO_SHAPE, PP_ALIGN, qn, ...) are pre-imported.\n"
            "5. **NO save()**: never call `prs.save()` — the harness saves and "
            "integrity-verifies the file automatically after your recipe runs.\n"
            "=== END POWERPOINT TOOLS PROTOCOL ===\n"
        )

    def _build_word_instructions(self) -> str:
        """Word doctrine: edit vocabulary hints — freedom plus high-leverage helpers."""
        return (
            "\n=== WORD TOOLS PROTOCOL ===\n"
            "You have full freedom to edit .docx/.docm documents with python-docx recipe "
            "code — use your own coding skills. The root `doc` is pre-bound, and `qn` plus "
            "all WD_* enums are pre-imported. High-leverage vocabulary hints:\n"
            "1. **COMMENTS**: `add_comment(doc, paragraph, text, author)` inserts a real "
            "OOXML comment (falls back to yellow highlighting when the comment part is "
            "unavailable).\n"
            "2. **HIGHLIGHTS**: `run.font.highlight_color = WD_COLOR_INDEX.YELLOW` (or any "
            "WD_COLOR_INDEX member) to mark text for review.\n"
            "3. **REFORMATTING**: restyle freely — styles (`doc.styles`), fonts, alignment, "
            "spacing, numbering.\n"
            "4. **SECTIONS**: `doc.add_section(WD_SECTION.NEW_PAGE)` for page breaks and "
            "per-section layout.\n"
            "5. **LINKS & FIELDS**: build them via OXML — `qn('w:fldSimple')` with an "
            "instruction attribute; Word updates fields on open.\n"
            "6. **TABLES & IMAGES**: use `media('name.png')` to resolve workspace media "
            "files for insertion.\n"
            "These are hints, not restrictions — any python-docx technique is allowed. "
            "Never call `doc.save()`; the harness saves and verifies automatically.\n"
            "=== END WORD TOOLS PROTOCOL ===\n"
        )

    def _build_excel_instructions(self) -> str:
        """Excel doctrine: formulas only for computed values — never manual results."""
        return (
            "\n=== EXCEL TOOLS PROTOCOL (FORMULAS ONLY — CRITICAL) ===\n"
            "1. **NEVER write calculation results manually. ALWAYS use formulas** for any "
            "computed value. Excel computes them when the user opens the file:\n"
            "   - `ws[\"F2\"] = \"=SUM(B2:E2)\"`\n"
            "   - `ws[\"G2\"] = \"=AVERAGE(B2:E2)\"`\n"
            "   - `ws[\"H2\"] = '=IF(F2>100,\"High\",\"Low\")'`\n"
            "   - `ws[\"I2\"] = \"=VLOOKUP(A2, Sheet2!A:C, 3, FALSE)\"`\n"
            "   - `ws[\"J2\"] = \"=INDEX(C:C, MATCH(A2, A:A, 0))\"`\n"
            "2. **LITERALS ONLY FOR INPUT DATA**: raw values belong only in the source "
            "data cells the user provided. Every derived cell must be a formula.\n"
            "3. **CHART RECALC CAVEAT**: charts referencing formula cells may appear empty "
            "until Excel recalculates on open — formulas are still the correct choice.\n"
            "4. The root `wb` is pre-bound with `ws` for its active sheet. Imports only "
            "from openpyxl.* + safe stdlib. Never call `wb.save()`; the harness saves and "
            "verifies automatically.\n"
            "=== END EXCEL TOOLS PROTOCOL ===\n"
        )

    def _build_powerbi_instructions(self) -> str:
        """Power BI doctrine: measures are DAX — never hardcoded result columns."""
        return (
            "\n=== POWER BI TOOLS PROTOCOL (DAX MEASURES ONLY — CRITICAL) ===\n"
            "You build Power BI semantic models as TEXT artifacts: `.bim` (TMSL JSON), "
            "`.tmdl` (textual model) or a `.pbip` Power BI Project folder. No Power BI "
            "install, no COM, no proprietary binary writer is involved — the produced "
            "text IS the model.\n"
            "0. **THE TOOL FAMILY**: `tool_powerbi_build_model` creates a model from a "
            "table/relationship/measure spec (pass `validate_only=True` to dry-run the "
            "spec without writing). `tool_powerbi_edit_model` appends tables, measures "
            "and relationships, removes measures, sets the culture, or appends raw "
            "TMDL. `tool_powerbi_read_model` inspects an existing model. Do not attempt "
            "to 'run DAX' or 'refresh the dataset' — these tools write model metadata.\n"
            "1. **NEVER hardcode computed results as columns.** Any derived value MUST be "
            "a DAX MEASURE so the engine evaluates it at query time:\n"
            "   - `{\"name\": \"Total Sales\", \"expression\": \"SUM(Sales[Amount])\", "
            "\"table\": \"Sales\", \"format_string\": \"#,##0.00\"}`\n"
            "   - `DIVIDE([Total Sales], [Total Cost])`, `CALCULATE(...)`, `AVERAGEX(...)`\n"
            "   Literal values are ONLY for source input data.\n"
            "2. **TABLES**: declare `columns` with `name`, `data_type` (string, int64, "
            "double, decimal, boolean, dateTime), `summarize_by` and optional "
            "`format_string`. Omit `source` and the table loads `<table>.csv` through a "
            "generated Power Query M expression; pass `source={'type':'m','expression':...}` "
            "to provide your own M query.\n"
            "3. **RELATIONSHIPS**: `from_table`/`from_column`/`to_table`/`to_column` are "
            "cross-checked against the declared tables and columns — a relationship that "
            "points at a missing column is rejected before anything is written.\n"
            "4. **DAX IS VALIDATED STRUCTURALLY, NEVER EVALUATED**: parentheses, brackets "
            "and string literals must balance. Power BI (or Tabular Editor) is the "
            "evaluating engine — you are writing a model, not computing results.\n"
            "5. **INSPECT BEFORE EDITING**: call `tool_powerbi_read_model` first (modes: "
            "summary / measures / tables / full) to discover the real table, column and "
            "measure names, then use `tool_powerbi_edit_model` to append or remove.\n"
            "6. **TRANSACTIONAL SAVES**: every write is snapshotted, structurally "
            "validated and rolled back on failure. If a save fails with "
            "`powerbi_model_failed_validation`, fix the definition and retry — never "
            "re-issue the identical call.\n"
            "=== END POWER BI TOOLS PROTOCOL ===\n"
        )

    def _build_outlook_instructions(self) -> str:
        """Outlook doctrine: compose real mail/calendar items, not rendered previews."""
        return (
            "\n=== OUTLOOK TOOLS PROTOCOL ===\n"
            "You produce real, standards-based Outlook items that Outlook, Exchange and "
            "mail gateways open natively: `.eml` messages (RFC 5322/MIME), `.ics` "
            "invitations (iCalendar VEVENT) and `.vcf` contact cards (vCard 3.0).\n"
            "0. **THE TOOL FAMILY**: `tool_outlook_compose_email` writes an `.eml`, "
            "`tool_outlook_create_meeting` writes an `.ics` invitation, "
            "`tool_outlook_create_contact` writes a `.vcf` card, and "
            "`tool_outlook_read_email` reads/triages an existing `.eml`.\n"
            "1. **NEVER write a 'preview' or a rendered summary of an email/meeting.** The "
            "file IS the deliverable. If the user asks for an email, call "
            "`tool_outlook_compose_email`; for a meeting, `tool_outlook_create_meeting`; "
            "for a contact, `tool_outlook_create_contact` — do not paste the message text "
            "into chat and claim it was sent.\n"
            "2. **EMAIL**: `to` is required (list or comma-separated addresses); use "
            "`body_format='html'` for rich bodies (a plain-text alternative is generated "
            "automatically), `cc`/`bcc` for extra recipients, and `attachments` for "
            "workspace-relative files. Absolute paths and `..` are rejected.\n"
            "3. **MEETINGS**: `start` is required (ISO-8601, e.g. 2026-03-14T09:00:00) and "
            "`end` defaults to start + 1 hour. Attendees accept plain addresses or "
            "`{'email','name','required'}` dicts. To UPDATE an existing invitation, reuse "
            "the same `uid` and increment `sequence`; use `method='CANCEL'` to cancel it.\n"
            "4. **READING MAIL**: call `tool_outlook_read_email` (modes: summary / full / "
            "attachments) to triage an `.eml` already in the workspace — read the headers "
            "and bodies there instead of guessing what the message says.\n"
            "5. **TRANSACTIONAL SAVES**: each item is re-parsed and structurally validated "
            "(message headers/payload, CRLF + 75-octet folding and the "
            "VCALENDAR/VEVENT skeleton, vCard BEGIN/END + VERSION/FN) and rolled back on "
            "failure. If a write fails with `outlook_item_failed_validation`, fix the "
            "arguments and retry — never re-issue the identical call.\n"
            "=== END OUTLOOK TOOLS PROTOCOL ===\n"
        )
