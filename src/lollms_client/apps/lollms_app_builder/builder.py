
"""Core of the lollms-backed app builder.

The builder is intentionally thin: it reads the skill library, selects the
reference files that answer the request, asks an LLM to write the app, and
writes the result to disk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from lollms_client import LollmsClient, SkillsManager

MASTER_SKILL_TITLE = "Lollms Client (Master Skill)"
MASTER_SKILL_SLUG = "lollms_client_skill"

# Fenced block: ```lang filename\n<content>\n```
_FILE_BLOCK_RE = re.compile(
    r"^```(?P<lang>[A-Za-z0-9_+-]*)[ \t]+(?P<path>[^\s`]+)[ \t]*\r?\n"
    r"(?P<body>.*?)"
    r"^```[ \t]*$",
    re.DOTALL | re.MULTILINE,
)

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")

_STOPWORDS = frozenset(
    """
    the and for with that this from into your you are can will not but have has
    use using used make build building create creating app application cli tool
    tools simple small one two how what when where which who why all any each
    its it's let lets need want should must also more most less than then them
    they there here about over under after before while need needs please
    """.split()
)

# Requests for which a particular reference is almost certainly relevant.
_HINT_KEYWORDS: Dict[str, Sequence[str]] = {
    "02-bindings-catalog.md": ("binding", "provider", "ollama", "openai", "model", "llm"),
    "03-discussion-and-chat.md": ("discussion", "chat", "history", "conversation", "branch"),
    "04-chat-flags.md": ("flag", "enable_", "artefact", "memory", "web_search"),
    "05-context-and-tokens.md": ("token", "context", "compress", "budget"),
    "06-streaming.md": ("stream", "streaming", "callback", "eventmode", "progress"),
    "07-artefacts-workspace.md": ("artefact", "artifact", "workspace", "file", "write"),
    "08-memory.md": ("memory", "remember", "episodic", "dream", "persist"),
    "09-personality-skills.md": ("personality", "handbag", "skill", "soul", "persona"),
    "10-tools-lcp-mcp.md": ("tool", "tools", "lcp", "mcp", "function call"),
    "11-agentic-and-workflows.md": ("agent", "agentic", "workflow", "sub-agent", "done"),
    "12-media-and-speech.md": ("image", "speech", "tts", "stt", "audio", "video", "music", "voice"),
    "13-sandbox-secrets-ops.md": ("sandbox", "secret", "timeout", "security", "vault", "key"),
    "14-apps-and-mesh.md": ("mesh", "drone", "lollms-code", "shell", "bot", "swarm"),
}


@dataclass
class GeneratedFile:
    """One file produced by a build."""

    path: str
    content: str
    language: str = ""

    @property
    def size(self) -> int:
        return len(self.content)


@dataclass
class AppBuildResult:
    """The outcome of one `AppBuilder.build()` call."""

    request: str
    out_dir: Path
    files: List[GeneratedFile] = field(default_factory=list)
    references_used: List[str] = field(default_factory=list)
    raw_response: str = ""
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.files)

    def summary(self) -> str:
        if self.error:
            return f"Build failed: {self.error}"
        refs = ", ".join(self.references_used) or "(none)"
        if not self.files:
            return f"Dry run — no files generated. References used: {refs}"
        names = ", ".join(f.path for f in self.files)
        return f"Generated {len(self.files)} file(s) into {self.out_dir}: {names}\nReferences used: {refs}"


class AppBuilder:
    """Builds a lollms_client application from a natural-language request."""

    def __init__(
        self,
        client: LollmsClient,
        skills_dir: "str | Path" = "skills",
        max_references: int = 4,
        max_reference_chars: int = 6000,
        max_tokens: int = 4096,
    ) -> None:
        self.client = client
        self.skills_dir = Path(skills_dir)
        self.max_references = max(1, max_references)
        self.max_reference_chars = max_reference_chars
        self.max_tokens = max_tokens

        self._skills = SkillsManager(
            skills_dirs=[self.skills_dir],
            mode="loadable",
            allow_llm_skill_writing=False,
        )
        self._skill_title, self._reference_paths = self._locate_master_skill()
        self._reference_cache: Dict[str, str] = {}

    # ── skill resolution ──────────────────────────────────────────────────

    def _locate_master_skill(self) -> "tuple[str, List[str]]":
        """Find the master skill and enumerate its references."""
        candidates = [MASTER_SKILL_TITLE, MASTER_SKILL_SLUG]
        for candidate in candidates:
            skill = self._skills.get_skill(candidate)
            if skill is not None:
                refs = self._skills.list_skill_references(skill.title)
                if refs:
                    return skill.title, [r["path"] for r in refs]
        raise ValueError(
            f"Master skill not found under '{self.skills_dir}'. "
            f"Expected a skill titled '{MASTER_SKILL_TITLE}' (slug '{MASTER_SKILL_SLUG}') "
            f"with a references/ folder."
        )

    def _read_reference(self, rel_path: str) -> str:
        cached = self._reference_cache.get(rel_path)
        if cached is not None:
            return cached
        ref = self._skills.read_skill_reference(self._skill_title, rel_path)
        if ref is None:
            return ""
        content = ref.get("content", "")
        self._reference_cache[rel_path] = content
        return content

    def _tokens(self, text: str) -> set:
        return {
            w.lower()
            for w in _WORD_RE.findall(text)
            if w.lower() not in _STOPWORDS
        }

    def select_references(self, request: str) -> List[str]:
        """Rank the master skill's references against `request`.

        The ranking is a simple, explainable keyword-overlap score plus explicit
        hints. It never reads a reference's content — it only scores the file
        name and the hint table, so selection is cheap.
        """
        request_tokens = self._tokens(request)
        lowered = request.lower()
        scored: List["tuple[float, str]"] = []

        for rel_path in self._reference_paths:
            if rel_path.lower().endswith("readme.md"):
                continue
            score = 0.0

            # explicit hint matches
            for keyword in _HINT_KEYWORDS.get(rel_path, ()):
                if keyword in lowered or keyword in request_tokens:
                    score += 2.0

            # file-name token overlap
            name_tokens = self._tokens(Path(rel_path).stem.replace("-", " "))
            score += float(len(name_tokens & request_tokens))

            # broader content-free signal: the reference's README row summary
            if score > 0 or not request_tokens:
                scored.append((score, rel_path))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [path for _, path in scored[: self.max_references]]

    # ── prompt construction ───────────────────────────────────────────────

    def build_prompt(self, request: str, references: Iterable[str]) -> str:
        parts = [
            "You are an expert lollms_client developer. Write a runnable "
            "application that satisfies the request, using ONLY the facts in the "
            "reference documentation below. Do not invent arguments or methods.",
            "",
            "=== MASTER SKILL INDEX ===",
            self._master_skill_index(),
            "",
            "=== SELECTED REFERENCES ===",
        ]
        for rel_path in references:
            content = self._read_reference(rel_path)
            if not content:
                continue
            if len(content) > self.max_reference_chars:
                content = content[: self.max_reference_chars] + "\n… [truncated]"
            parts.append(f"\n--- references/{rel_path} ---\n{content}")
        parts.extend(
            [
                "",
                "=== OUTPUT FORMAT ===",
                "Return each file as a fenced code block whose info string is the "
                "language and whose second word is the relative path:",
                "",
                "```python app.py",
                "# code here",
                "```",
                "",
                "Include at least: one runnable entry-point file, and a "
                "requirements file when third-party packages are needed. "
                "Paths must be relative and stay inside the app folder.",
                "",
                f"=== REQUEST ===\n{request}",
            ]
        )
        return "\n".join(parts)

    def _master_skill_index(self) -> str:
        """The master SKILL.md body is small and gives the routing table."""
        skill = self._skills.get_skill(self._skill_title)
        return skill.content if skill is not None else ""

    # ── generation ────────────────────────────────────────────────────────

    def parse_files(self, raw_response: str) -> List[GeneratedFile]:
        """Extract ` ```lang path ` fenced blocks from the model output."""
        files: List[GeneratedFile] = []
        for match in _FILE_BLOCK_RE.finditer(raw_response):
            rel_path = match.group("path").strip().strip("\"'")
            if not rel_path:
                continue
            files.append(
                GeneratedFile(
                    path=rel_path,
                    content=match.group("body"),
                    language=match.group("lang") or "",
                )
            )
        return files

    @staticmethod
    def _safe_target(out_dir: Path, rel_path: str) -> Optional[Path]:
        """Resolve a generated path inside `out_dir`, or `None` if it escapes."""
        root = out_dir.resolve()
        candidate = (root / rel_path).resolve()
        if candidate != root and root not in candidate.parents:
            return None
        return candidate

    def build(
        self,
        request: str,
        out_dir: "str | Path",
        dry_run: bool = False,
    ) -> AppBuildResult:
        """Run the full pipeline: select references → generate → write files."""
        out_path = Path(out_dir)
        references = self.select_references(request)
        result = AppBuildResult(request=request, out_dir=out_path, references_used=references)

        if dry_run:
            result.error = None
            return result

        prompt = self.build_prompt(request, references)
        try:
            raw = self.client.generate_text(prompt, n_predict=self.max_tokens)
        except Exception as exc:  # noqa: BLE001 - surface generation failure
            result.error = f"{type(exc).__name__}: {exc}"
            return result

        result.raw_response = raw if isinstance(raw, str) else str(raw)
        files = self.parse_files(result.raw_response)
        if not files:
            result.error = "The model did not return any fenced file blocks."
            return result

        out_path.mkdir(parents=True, exist_ok=True)
        for generated in files:
            target = self._safe_target(out_path, generated.path)
            if target is None:
                result.error = f"Rejected unsafe output path: {generated.path}"
                return result
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(generated.content, encoding="utf-8")
            result.files.append(generated)

        return result
