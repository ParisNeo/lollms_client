from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from ascii_colors import ASCIIColors

from .skill import Skill, parse_skill_md


class SkillsManager:
    """
    Manages SKILL.md files from external directories.

    Visibility tiers:
        - "visible":    full content injected into the system prompt.
        - "loadable":   name + description listed in the prompt; full content
                        retrieved on demand via `tool_load_skill`.
        - "searchable": hidden from the prompt; discovered via
                        `tool_search_skills` then loaded via `tool_load_skill`.
    """

    VALID_VISIBILITIES = ("visible", "loadable", "searchable")

    def __init__(
        self,
        skills_dirs: Optional[List[Union[str, Path]]] = None,
        mode: str = "loadable",
        max_visible_skills: int = 3,
        max_visible_tokens: int = 1200,
        allow_llm_skill_writing: bool = True,
        skills_output_path: Optional[Union[str, Path]] = None,
    ):
        self.mode = mode
        self.max_visible_skills = max_visible_skills
        self.max_visible_tokens = max_visible_tokens
        self.allow_llm_skill_writing = allow_llm_skill_writing
        self.active_tool_names: Optional[set] = None
        self.tool_availability_checker: Optional[Callable[[str], bool]] = None
        self.tool_loader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None

        # Explicit output path for newly created skills. When None, new skills are
        # written to the first registered skills directory (legacy behavior).
        self._skills_output_path: Optional[Path] = (
            Path(skills_output_path).resolve() if skills_output_path else None
        )

        self._skills_dirs: List[Path] = []
        if skills_dirs:
            for d in skills_dirs:
                p = Path(d)
                p.mkdir(parents=True, exist_ok=True)
                self._skills_dirs.append(p.resolve())
        else:
            default_p = Path("./skills").resolve()
            default_p.mkdir(parents=True, exist_ok=True)
            self._skills_dirs.append(default_p)

        self.skills: Dict[str, Skill] = {}
        self.reload()

    @property
    def skills_output_path(self) -> Optional[Path]:
        """Returns the configured output directory for newly created skills, if any."""
        return self._skills_output_path

    @skills_output_path.setter
    def skills_output_path(self, value: Optional[Union[str, Path]]) -> None:
        self._skills_output_path = Path(value).resolve() if value else None

    # ─────────────────────────────────────────────────────────── tier helpers

    def _resolve_visibility(self, skill: Skill) -> str:
        if self.mode == "loadable":
            return "loadable"
        if self.mode == "searchable":
            return "searchable"
        if self.mode == "visible":
            return "visible"
        if self.mode == "mixed":
            return skill.visibility
        if skill.visibility == "searchable":
            return "searchable"
        return "loadable"

    def get_unique_skills(self) -> List[Skill]:
        """Returns unique Skill instances, eliminating duplicates from dual-key title/slug indexing."""
        seen = set()
        unique = []
        for s in self.skills.values():
            key = str(s.file_path.resolve()) if s.file_path else s.title.lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(s)
        return unique

    def get_skills_by_visibility(self, tier: str) -> List[Skill]:
        if tier not in self.VALID_VISIBILITIES:
            raise ValueError(
                f"Invalid visibility tier '{tier}'. Must be one of {self.VALID_VISIBILITIES}."
            )
        return [s for s in self.get_unique_skills() if s.visibility == tier]

    def has_loadable_skills(self) -> bool:
        return any(s.visibility == "loadable" for s in self.get_unique_skills())

    def has_searchable_skills(self) -> bool:
        return any(s.visibility == "searchable" for s in self.get_unique_skills())

    def has_visible_skills(self) -> bool:
        return any(s.visibility == "visible" for s in self.get_unique_skills())

    # ─────────────────────────────────────────────────────────── skill references

    #: Hard ceiling on a single reference file read (chars). References can be
    #: long (spec sheets, tables…) so the cap is generous but bounded — reading a
    #: huge file must never silently blow the context window.
    MAX_REFERENCE_CHARS: int = 60_000

    def _skill_base_dir(self, skill: Skill) -> Optional[Path]:
        """Return the folder that owns ``skill`` (where its ``references/`` lives)."""
        if skill.source_dir:
            return Path(skill.source_dir)
        if skill.file_path:
            return Path(skill.file_path).parent
        return None

    def _references_root(self, skill: Skill) -> Optional[Path]:
        """The skill's ``references/`` folder, or ``None`` if it has none."""
        base = self._skill_base_dir(skill)
        if base is None:
            return None
        ref_root = (base / "references")
        return ref_root if ref_root.is_dir() else None

    def _resolve_skill_reference(self, skill: Skill, rel_path: str) -> Optional[Path]:
        """Resolve ``rel_path`` strictly inside the skill's ``references/`` folder.

        Returns the resolved ``Path`` or ``None`` when the target escapes the
        folder (``..``, absolute path, symlink pointing outside) or does not
        exist. Callers turn ``None`` into a friendly error.
        """
        ref_root = self._references_root(skill)
        if ref_root is None:
            return None
        try:
            root_resolved = ref_root.resolve()
            candidate = (root_resolved / str(rel_path)).resolve()
        except Exception:
            return None
        # Confinement: the candidate must be root itself or live under root.
        if candidate != root_resolved and root_resolved not in candidate.parents:
            return None
        return candidate if candidate.is_file() else None

    def _skill_has_references(self, skill: Skill) -> bool:
        root = self._references_root(skill)
        return bool(root is not None and any(p.is_file() for p in root.rglob("*")))

    def list_skill_references(self, title: str) -> List[Dict[str, Any]]:
        """Enumerate the files under a skill's ``references/`` subfolder.

        Returns a list of ``{"path": <relative>, "size": <bytes>}`` dicts (empty
        when the skill has no references folder). Relative paths are POSIX-style
        and are what ``read_skill_reference`` expects.
        """
        skill = self.get_skill(title)
        if not skill:
            return []
        root = self._references_root(skill)
        if root is None:
            return []
        out: List[Dict[str, Any]] = []
        for p in sorted(root.rglob("*")):
            if p.is_file():
                try:
                    rel = p.relative_to(root).as_posix()
                    size = p.stat().st_size
                except Exception:
                    continue
                out.append({"path": rel, "size": size})
        return out

    def read_skill_reference(self, title: str, path: str) -> Optional[Dict[str, Any]]:
        """Read one file from a skill's ``references/`` subfolder.

        Returns ``{"path": …, "content": …, "truncated": bool, "size": int}`` or
        ``None`` when the skill/reference cannot be resolved safely (unknown
        skill, no references folder, path outside the folder, missing file).
        Content is truncated to :attr:`MAX_REFERENCE_CHARS` with an explicit
        marker so the model always knows the tail was cut.
        """
        skill = self.get_skill(title)
        if not skill:
            return None
        target = self._resolve_skill_reference(skill, path)
        if target is None:
            return None
        try:
            raw = target.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return None
        truncated = len(raw) > self.MAX_REFERENCE_CHARS
        content = raw[: self.MAX_REFERENCE_CHARS]
        if truncated:
            content += (
                f"\n\n… [reference truncated at {self.MAX_REFERENCE_CHARS:,} chars — "
                f"pass a more specific reference path to read the rest]"
            )
        return {
            "path": str(path),
            "content": content,
            "truncated": truncated,
            "size": len(raw),
        }

    # ─────────────────────────────────────────────────────────── persistence

    def reload(self):
        self.skills.clear()
        seen_paths = set()
        for d in self._skills_dirs:
            self._scan_directory(d, seen_paths)

    def _scan_directory(self, directory: Path, seen_paths: set):
        if not directory.exists() or not directory.is_dir():
            return

        direct_skill = directory / "SKILL.md"
        if direct_skill.exists() and direct_skill.resolve() not in seen_paths:
            seen_paths.add(direct_skill.resolve())
            skill = parse_skill_md(direct_skill, default_visibility=self.mode)
            if skill:
                self._reconcile_skill_metadata(skill)
                skill.visibility = self._resolve_visibility(skill)
                self.skills[skill.title.lower()] = skill
            return

        for item in sorted(directory.iterdir()):
            if item.is_dir():
                skill_file = item / "SKILL.md"
                if skill_file.exists() and skill_file.resolve() not in seen_paths:
                    seen_paths.add(skill_file.resolve())
                    skill = parse_skill_md(skill_file, default_visibility=self.mode)
                    if skill:
                        self._reconcile_skill_metadata(skill)
                        skill.visibility = self._resolve_visibility(skill)
                        self.skills[skill.title.lower()] = skill
                        # Also index by directory slug name (e.g. "file_organization")
                        self.skills[item.name.lower()] = skill
            elif item.is_file() and item.suffix.lower() == ".md" and item.name != "README.md":
                if item.resolve() not in seen_paths:
                    seen_paths.add(item.resolve())
                    skill = parse_skill_md(item, default_visibility=self.mode)
                    if skill:
                        self._reconcile_skill_metadata(skill)
                        skill.visibility = self._resolve_visibility(skill)
                        self.skills[skill.title.lower()] = skill
                        self.skills[item.stem.lower()] = skill

    def _reconcile_skill_metadata(self, skill: Skill) -> None:
        """
        Ensures a freshly loaded skill's YAML frontmatter declares an explicit
        ``modifiable:`` key.

        Contract
        --------
        * A skill whose file **omitted** ``modifiable:`` is treated as
          **read-only** (``skill.modifiable = False``). To make that decision
          durable and stop re-migrating on every load, this helper injects a
          literal ``modifiable: false`` line into the frontmatter — a metadata
          normalisation that never touches the skill body.

        * A skill that already declares ``modifiable:`` (true or false) is left
          with its file untouched — the declared value is authoritative.

        * A skill with no frontmatter at all is skipped: it is a legacy free-form
          markdown skill with no YAML contract to reconcile.

        On any write failure the in-memory state remains correct (read-only),
        only the on-disk normalisation is skipped.
        """
        if skill.modifiable_field_present:
            return
        if not skill.has_metadata or skill.file_path is None:
            return

        try:
            raw = skill.file_path.read_text(encoding="utf-8")
        except Exception:
            return

        if not raw.startswith("---"):
            return

        fm_match = re.match(r'^---(\r?\n)(.*?)(\r?\n---)', raw, re.DOTALL)
        if not fm_match:
            return

        prefix, fm_body, suffix = fm_match.group(1), fm_match.group(2), fm_match.group(3)
        rest = raw[fm_match.end():]
        # Preserve original newline style for the injected line.
        newline = "\r\n" if "\r\n" in prefix else "\n"

        # Skip if a modifiable key is already present in the frontmatter block
        # (defensive: parse_skill_md should have caught this, but re-check).
        for line in fm_body.splitlines():
            if line.strip().lower().startswith("modifiable:"):
                skill.modifiable_field_present = True
                return

        new_fm_body = fm_body.rstrip("\r\n") + newline + "modifiable: false"
        new_raw = f"---{prefix}{new_fm_body}{suffix}{rest}"

        try:
            skill.file_path.write_text(new_raw, encoding="utf-8")
            skill.modifiable_field_present = True
            skill.modifiable = False
            ASCIIColors.info(
                f"[SkillsManager] Normalised '{skill.title}': added explicit "
                f"`modifiable: false` (absent flag ⇒ read-only)."
            )
        except Exception as ex:
            ASCIIColors.warning(
                f"[SkillsManager] Could not persist `modifiable: false` for "
                f"'{skill.title}' ({ex}). In-memory state stays read-only."
            )

    def _sanitize_title(self, title: str) -> str:
        safe_title = re.sub(r'[^\w\-]', '_', title).strip('_')
        return safe_title or "unnamed_skill"

    def _strip_functional_tags(self, content: str) -> str:
        functional_tags = [
            r'<tool\b[^>]*>.*?</tool\s*>',
            r'<art(?:ifact|efact)\b[^>]*>.*?</art(?:ifact|efact)>',
            r'<(?:unlock_file|lock_file|hide_file|pin_file|unpin_file|collapse_folder|uncollapse_folder|scratchpad_append|scratchpad_patch|scratchpad_clear|user_profile_update|user_profile_clear|mem_new|mem_update|effort|done|end|processing|tool_result|refactor_history)\b[^>]*/?>',
            r'</(?:unlock_file|lock_file|hide_file|pin_file|unpin_file|collapse_folder|uncollapse_folder|scratchpad_append|scratchpad_patch|scratchpad_clear|user_profile_update|user_profile_clear|mem_new|mem_update|effort|done|end|processing|tool_result|refactor_history)>',
        ]
        cleaned = content
        for pattern in functional_tags:
            cleaned = re.sub(pattern, '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        return cleaned.strip()

    def _validate_visibility(self, visibility: str) -> str:
        normalized = (visibility or "").strip().lower()
        if normalized not in self.VALID_VISIBILITIES:
            raise ValueError(
                f"Invalid visibility '{visibility}'. Must be one of {self.VALID_VISIBILITIES}."
            )
        return normalized

    def _ensure_writable_dir(self, output_path: Optional[Union[str, Path]] = None) -> Path:
        """
        Resolves the destination directory for a newly created skill.

        Priority:
            1. Explicit `output_path` argument (per-call override).
            2. `self._skills_output_path` (configured at construction time).
            3. First registered skills directory (legacy fallback).
        """
        if output_path is not None:
            target_dir = Path(output_path).resolve()
        elif self._skills_output_path is not None:
            target_dir = self._skills_output_path
        else:
            if not self._skills_dirs:
                default_p = Path("./skills").resolve()
                default_p.mkdir(parents=True, exist_ok=True)
                self._skills_dirs.append(default_p)
            target_dir = self._skills_dirs[0].resolve()

        target_dir.mkdir(parents=True, exist_ok=True)
        return target_dir

    def create_skill(
        self,
        title: str,
        content: str,
        description: str = "",
        category: str = "",
        tags: Optional[List[str]] = None,
        visibility: str = "loadable",
        output_path: Optional[Union[str, Path]] = None,
    ) -> Optional[Skill]:
        target_dir = self._ensure_writable_dir(output_path=output_path)
        safe_title = self._sanitize_title(title)

        skill_dir = target_dir / safe_title
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_path = skill_dir / "SKILL.md"

        tags_str = ", ".join(tags) if tags else ""

        # IMPORTANT: pass ``visibility`` through the tier resolver so the file
        # reflects the mode the skill was created in (loadable/searchable/etc.),
        # not a hardcoded "loadable".
        normalized_visibility = self._validate_visibility(visibility)

        frontmatter = "---\n"
        frontmatter += f"title: \"{title}\"\n"
        if description:
            frontmatter += f"description: \"{description}\"\n"
        if category:
            frontmatter += f"category: \"{category}\"\n"
        if tags_str:
            frontmatter += f"tags: [{tags_str}]\n"
        frontmatter += f"visibility: {normalized_visibility}\n"
        # Newly authored skills are agent-generated and MUST be overwritable in
        # place by ``update_skill`` / ``tool_update_skill`` — emit the flag
        # explicitly so the read/write contract survives every round-trip.
        frontmatter += "modifiable: true\n"
        frontmatter += "---\n\n"

        clean_content = self._strip_functional_tags(content)
        skill_path.write_text(frontmatter + clean_content.strip() + "\n", encoding="utf-8")

        self.reload()
        return self.skills.get(title.lower())

    def add_skill(
        self,
        title: str,
        content: str,
        description: str = "",
        category: str = "",
        tags: Optional[List[str]] = None,
        visibility: str = "loadable",
        overwrite: bool = False,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Skill:
        """
        Application-grade entry point for hosting apps to register a custom skill.

        Validates the visibility tier, sanitizes the title and content, persists
        the skill as a SKILL.md file inside the target directory (explicit
        `output_path` > `self.skills_output_path` > primary skills directory),
        and reloads the registry.

        Args:
            title: Human-readable skill name (sanitized for the filesystem).
            content: Markdown body of the skill.
            description: One-line summary shown in loadable lists.
            category: Optional grouping label.
            tags: Optional list of search keywords.
            visibility: One of "visible", "loadable", "searchable".
            overwrite: When False, raises if a skill with the same title exists.
            output_path: Optional per-call override for the destination folder.

        Returns:
            The persisted Skill object.

        Raises:
            ValueError: On invalid visibility or duplicate title (overwrite=False).
        """
        normalized_visibility = self._validate_visibility(visibility)

        if not title or not title.strip():
            raise ValueError("Skill title must not be empty.")
        title = title.strip()

        existing = self.skills.get(title.lower())
        if existing and not overwrite:
            raise ValueError(
                f"A skill titled '{title}' already exists. Pass overwrite=True to replace it."
            )

        return self.create_skill(
            title=title,
            content=content,
            description=description,
            category=category,
            tags=tags,
            visibility=normalized_visibility,
            output_path=output_path,
        )

    @staticmethod
    def _normalize_key(text: str) -> str:
        if not text:
            return ""
        t = text.lower().replace("_", " ").replace("-", " ")
        t = re.sub(r'[^\w\s]', '', t)
        return " ".join(t.split())

    def get_skill_file_path(self, title: str) -> Optional[Path]:
        """
        Returns the absolute source file path of a skill, if resolvable.
        Useful for host applications that need to display or edit the backing file.
        """
        skill = self.get_skill(title)
        return skill.file_path if skill else None

    def get_skill(self, title: str) -> Optional[Skill]:
        """Retrieves a skill by exact, slug, or fuzzy normalized title matching."""
        if not title:
            return None
        clean_title = title.strip().lower()
        if clean_title in self.skills:
            return self.skills[clean_title]

        norm_query = self._normalize_key(title)
        query_words = set(norm_query.split())

        best_match = None
        best_overlap = 0

        for s in self.get_unique_skills():
            norm_s_title = self._normalize_key(s.title)
            norm_s_slug = self._normalize_key(s.file_path.parent.name if s.file_path else "")
            norm_s_cat = self._normalize_key(s.category)

            # 1. Exact match on title, slug, or category
            if norm_query in (norm_s_title, norm_s_slug, norm_s_cat):
                return s

            # 2. Tag match (e.g. model calls tool_load_skill("file_organization"))
            if s.tags:
                for t in s.tags:
                    if norm_query == self._normalize_key(t):
                        return s

            # 3. Substring match
            if norm_query in norm_s_title or norm_s_title in norm_query:
                return s
            if norm_s_slug and (norm_query in norm_s_slug or norm_s_slug in norm_query):
                return s
            if norm_s_cat and (norm_query in norm_s_cat or norm_s_cat in norm_query):
                return s

            # 4. Word overlap match
            s_words = set(norm_s_title.split()) | (set(norm_s_slug.split()) if norm_s_slug else set()) | (set(norm_s_cat.split()) if norm_s_cat else set())
            overlap = len(query_words & s_words)
            if overlap > best_overlap and overlap >= max(1, len(query_words) - 1):
                best_overlap = overlap
                best_match = s

        if best_match:
            return best_match

        matches = self.search_skills(title)
        if matches:
            return matches[0]

        return None

    def set_skill_visibility(self, title: str, visibility: str) -> Skill:
        """
        Re-writes a skill's frontmatter with a new visibility tier and reloads.

        Raises:
            ValueError: If the skill is unknown, read-only, or the tier is invalid.
        """
        normalized_visibility = self._validate_visibility(visibility)
        skill = self.get_skill(title)
        if skill is None:
            raise ValueError(f"Skill '{title}' not found.")
        if not skill.modifiable:
            raise ValueError(f"Skill '{title}' is marked read-only and cannot be modified.")
        if skill.file_path is None:
            raise ValueError(f"Skill '{title}' has no backing file.")

        raw = skill.file_path.read_text(encoding="utf-8", errors="ignore")
        updated_raw, substitution_count = re.subn(
            r'(?m)^visibility:\s*\w+\s*$',
            f'visibility: {normalized_visibility}',
            raw,
        )
        if substitution_count == 0:
            raise ValueError(
                f"Skill '{title}' has no visibility field in its frontmatter to update."
            )

        skill.file_path.write_text(updated_raw, encoding="utf-8")
        self.reload()
        refreshed = self.get_skill(skill.title)
        if refreshed is None:
            raise ValueError(f"Skill '{title}' disappeared after visibility update.")
        return refreshed

    def update_skill(
        self,
        title: str,
        content: str,
        description: Optional[str] = None,
        category: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> Optional[Skill]:
        skill = self.skills.get(title.lower())
        if not skill or not skill.file_path:
            matches = self.search_skills(title)
            if matches:
                skill = matches[0]

        if not skill or not skill.file_path:
            return None

        # The read/write contract is driven by the ``modifiable:`` flag parsed
        # from the YAML frontmatter. Absent ⇒ read-only (safe default). A
        # read-only skill refuses every in-place content rewrite.
        if not skill.modifiable:
            return None

        # Rewrite the ACTUAL backing SKILL.md in place — wherever it lives
        # (handbag skills/, an app-supplied skills_dir, or an extra_skills_dirs
        # folder). Never clone into ``skills_output_path`` here: that folder is
        # the destination for *newly created* skills only.
        skill_path = skill.file_path
        skill_path.parent.mkdir(parents=True, exist_ok=True)

        tags_str = ", ".join(tags) if tags else (", ".join(skill.tags) if skill.tags else "")

        frontmatter = "---\n"
        frontmatter += f"title: \"{skill.title}\"\n"
        final_desc = description if description is not None else skill.description
        if final_desc:
            frontmatter += f"description: \"{final_desc}\"\n"
        final_cat = category if category is not None else skill.category
        if final_cat:
            frontmatter += f"category: \"{final_cat}\"\n"
        if tags_str:
            frontmatter += f"tags: [{tags_str}]\n"
        frontmatter += f"visibility: {skill.visibility}\n"
        # Preserve the declared read/write flag verbatim so a read-only skill
        # stays read-only and a generated skill stays overwritable.
        frontmatter += f"modifiable: {'true' if skill.modifiable else 'false'}\n"
        frontmatter += "---\n\n"

        clean_content = self._strip_functional_tags(content)
        skill_path.write_text(frontmatter + clean_content.strip() + "\n", encoding="utf-8")

        self.reload()
        return self.skills.get(skill.title.lower())

    def append_to_skill(
        self,
        title: str,
        content: str
    ) -> Optional[Skill]:
        skill = self.skills.get(title.lower())
        if not skill or not skill.file_path:
            matches = self.search_skills(title)
            if matches:
                skill = matches[0]

        if not skill or not skill.file_path:
            return None

        if not skill.modifiable:
            return None

        existing_content = skill.file_path.read_text(encoding="utf-8", errors="ignore")

        separator = "\n\n---\n\n"
        clean_content = self._strip_functional_tags(content)
        new_content = existing_content.rstrip() + separator + clean_content.strip() + "\n"
        skill.file_path.write_text(new_content, encoding="utf-8")

        self.reload()
        return self.skills.get(skill.title.lower())

    def remove_skill(self, title: str) -> bool:
        skill = self.skills.get(title.lower())
        if not skill or not skill.file_path:
            matches = self.search_skills(title)
            if matches:
                skill = matches[0]

        if not skill or not skill.file_path:
            return False

        if not skill.modifiable:
            return False

        skill_path = skill.file_path
        parent_dir = skill_path.parent

        try:
            skill_path.unlink()

            if parent_dir != self._skills_dirs[0] and not any(parent_dir.iterdir()):
                parent_dir.rmdir()
        except Exception:
            return False

        self.reload()
        return True

    def set_active_tools(self, tool_names: Optional[Any] = None) -> None:
        """Sets the active tool set used to condition skill availability."""
        if isinstance(tool_names, dict):
            self.active_tool_names = {str(k).lower().strip() for k in tool_names.keys()}
        elif isinstance(tool_names, (list, tuple, set)):
            self.active_tool_names = {str(k).lower().strip() for k in tool_names}
        else:
            self.active_tool_names = None

    # ─────────────────────────────────────────────────────────── prompt builders

    def find_relevant_skills(self, query: str, top_k: int = 2) -> List[Skill]:
        """Identifies loadable skills that have high relevance to the user's query."""
        if not query or len(query.strip()) < 3:
            return []
        matches = self.search_skills(query)
        eligible = [
            s for s in matches
            if s.visibility == "loadable" and s.is_available(self.active_tool_names)
        ]
        return eligible[:top_k]

    def build_context(self, active_tool_names: Optional[Any] = None, current_query: Optional[str] = None, round_count: int = 1) -> str:
        if active_tool_names is not None:
            self.set_active_tools(active_tool_names)

        parts = []

        # Filter out skills whose required_tools are neither active nor available to load
        eligible_skills = [
            s for s in self.get_unique_skills()
            if s.is_available(self.active_tool_names, self.tool_availability_checker)
        ]

        raw_visible = [s for s in eligible_skills if s.visibility == "visible"]
        active_visible = []
        overflow_loadable = []

        used_chars = 0
        max_chars = self.max_visible_tokens * 4

        for s in raw_visible:
            s_len = len(s.content)
            if len(active_visible) < self.max_visible_skills and (used_chars + s_len <= max_chars or not active_visible):
                active_visible.append(s)
                used_chars += s_len
            else:
                overflow_loadable.append(s)

        if active_visible:
            lines = ["=== ACTIVE SKILLS (Always Visible) ==="]
            for skill in active_visible:
                lines.append(f"\n--- Skill: {skill.title} ---")
                if skill.description:
                    lines.append(f"Description: {skill.description}")
                if not skill.modifiable:
                    lines.append("\n🚨 **READ-ONLY SKILL (UNMODIFIABLE)** 🚨")
                    lines.append("You are STRICTLY FORBIDDEN from updating, patching, or appending to this skill. Any `<skill>` tag attempting to modify it WILL BE BLOCKED by the system.\n")
                lines.append(f"\n{skill.content}")
                lines.append(f"--- End Skill: {skill.title} ---")
            lines.append("=== END ACTIVE SKILLS ===")
            parts.append("\n".join(lines))

        loadable = [s for s in eligible_skills if s.visibility == "loadable"] + overflow_loadable
        if loadable:
            lines = ["=== AVAILABLE SKILLS (Loadable on Demand) ==="]
            lines.append(f"There are {len(loadable)} loadable skills. Use the `tool_load_skill` tool to load the full content of any skill listed below.")
            lines.append("")
            for skill in loadable:
                desc = skill.description or (skill.content.splitlines()[0][:100] if skill.content else "No description")
                cat = f" [{skill.category}]" if skill.category else ""
                mod_str = " (Read-Only)" if not skill.modifiable else ""
                lines.append(f"- **{skill.title}**{cat}{mod_str}: {desc}")
            lines.append("=== END AVAILABLE SKILLS ===")
            parts.append("\n".join(lines))

        # Proactively highlight relevant skills that match the user's immediate prompt
        if current_query:
            relevant = self.find_relevant_skills(current_query, top_k=2)
            relevant = [r for r in relevant if r.visibility != "visible"]
            if relevant:
                if round_count <= 1:
                    rec_lines = [
                        "=== 🎯 RECOMMENDED SKILL FOR CURRENT TASK ===",
                        "The user's request matches the following specialized skill(s):"
                    ]
                    for r_skill in relevant:
                        rec_lines.append(
                            f"👉 `{r_skill.title}` — MANDATORY: Call `tool_load_skill(title=\"{r_skill.title}\")` in Round 1 "
                            f"to load its verified methodology before taking action!"
                        )
                    rec_lines.append("=== END RECOMMENDED SKILL ===")
                else:
                    # In Round 2+, switch to active execution directive so model never loops tool_load_skill
                    rec_lines = [
                        "=== 🎯 ACTIVE TASK SKILL (IN PROGRESS) ==="
                    ]
                    for r_skill in relevant:
                        rec_lines.append(
                            f"✅ Skill '{r_skill.title}' methodology is loaded. You have fulfilled the Skill-First mandate.\n"
                            f"DO NOT call `tool_load_skill` again! You MUST now execute the skill protocol (Phase 1: scan and emit artifacts)."
                        )
                    rec_lines.append("=== END ACTIVE TASK SKILL ===")
                parts.append("\n".join(rec_lines))

        searchable = [s for s in eligible_skills if s.visibility == "searchable"]
        if searchable:
            lines = ["=== SEARCHABLE SKILLS ==="]
            lines.append(f"There are {len(searchable)} hidden skills. Use `tool_search_skills` to find them by keyword.")
            lines.append("=== END SEARCHABLE SKILLS ===")
            parts.append("\n".join(lines))

        if not parts:
            return "\n=== SKILLS SYSTEM ===\nThere are currently 0 skills in the library.\n=== END SKILLS SYSTEM ==="

        return "\n\n".join(parts)

    def build_loadable_skills_prompt(self) -> str:
        """
        Compact prompt block listing immediately loadable skills (names only).

        Returns an empty string when there are no loadable skills, so callers
        can append it unconditionally.
        """
        loadable = [s for s in self.get_unique_skills() if s.visibility == "loadable"]
        if not loadable:
            return ""

        lines = ["=== IMMEDIATELY LOADABLE SKILLS ==="]
        lines.append(
            "The following skills are available and can be loaded on demand with the "
            "`tool_load_skill` tool (pass the exact skill title):"
        )
        lines.append("")
        for skill in loadable:
            lines.append(f"- {skill.title}")
        lines.append("=== END IMMEDIATELY LOADABLE SKILLS ===")
        return "\n".join(lines)

    def build_searchable_skills_prompt(self) -> str:
        """
        Compact prompt block announcing the existence of hidden, searchable skills.

        Returns an empty string when there are no searchable skills, so callers
        can append it unconditionally.
        """
        if not self.has_searchable_skills():
            return ""

        lines = ["=== HIDDEN SKILLS (SEARCHABLE) ==="]
        lines.append(
            f"There are {self._searchable_count()} hidden skills in the library. "
            "Use the `tool_search_skills` tool with a keyword to discover them, "
            "then `tool_load_skill` to load the full content."
        )
        lines.append("=== END HIDDEN SKILLS ===")
        return "\n".join(lines)

    def _searchable_count(self) -> int:
        return sum(1 for s in self.get_unique_skills() if s.visibility == "searchable")

    def search_skills(self, query: str) -> List[Skill]:
        query_lower = query.lower()
        results = []
        for skill in self.get_unique_skills():
            score = 0
            if query_lower in skill.title.lower():
                score += 3
            if query_lower in skill.description.lower():
                score += 2
            if any(query_lower in tag.lower() for tag in skill.tags):
                score += 2
            if query_lower in skill.content.lower():
                score += 1
            if score > 0:
                results.append((score, skill))
        results.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in results]

    def load_skill(self, title: str) -> Optional[str]:
        skill = self.skills.get(title.lower())
        if skill:
            mod_prefix = ""
            if not skill.modifiable:
                mod_prefix = "🚨 **READ-ONLY SKILL (UNMODIFIABLE)** 🚨\nYou are STRICTLY FORBIDDEN from updating, patching, or appending to this skill.\n\n"
            return f"--- Skill: {skill.title} ---\n{mod_prefix}{skill.content}\n--- End Skill: {skill.title} ---"
        matches = self.search_skills(title)
        if matches:
            skill = matches[0]
            mod_prefix = ""
            if not skill.modifiable:
                mod_prefix = "🚨 **READ-ONLY SKILL (UNMODIFIABLE)** 🚨\nYou are STRICTLY FORBIDDEN from updating, patching, or appending to this skill.\n\n"
            return f"--- Skill: {skill.title} ---\n{mod_prefix}{skill.content}\n--- End Skill: {skill.title} ---"
        return None

    def list_skills(self) -> List[Dict[str, Any]]:
        return [s.to_dict() for s in self.get_unique_skills()]

    # ─────────────────────────────────────────────────────────── source inventory

    def get_skills_by_source(
        self,
        builtin_dirs: Optional[List[Union[str, Path]]] = None,
        extra_dirs: Optional[List[Union[str, Path]]] = None,
    ) -> Dict[str, Dict[str, str]]:
        """
        Classifies every registered skill into two provenance buckets and returns
        a two-field dict of ``{title: skill_file_path}`` maps.

        Classification contract
        -----------------------
        * ``"builtin"`` — the skill lives under one of ``builtin_dirs`` (the
          personality's handbag-provided skills folders).
        * ``"extra"`` — the skill lives under one of ``extra_dirs`` (the app's
          caller-supplied ``skills_dir`` / ``extra_skills_dirs``), or falls
          outside both sets (custom/global skills).
        * A skill with **no physical backing file** — e.g. an in-memory skill
          created without a handbag, or one whose ``file_path`` is unresolvable
          — is stored with the literal sentinel string ``"internal"`` as its
          value, in whichever bucket it would otherwise fall into.

        Both keys are ALWAYS present so callers can iterate unconditionally:

            >>> skills_by_source = manager.get_skills_by_source(...)
            >>> skills_by_source["builtin"]  # {title: "/abs/path/SKILL.md" | "internal"}
            >>> skills_by_source["extra"]    # {title: "/abs/path/SKILL.md" | "internal"}

        Args:
            builtin_dirs: Directories considered "handbag builtin" provenance.
            extra_dirs:   Directories considered "app-supplied extra" provenance.

        Returns:
            ``{"builtin": {...}, "extra": {...}}`` — never ``None``, may be empty.
        """
        builtin_roots: List[Path] = []
        for d in builtin_dirs or []:
            try:
                builtin_roots.append(Path(d).resolve())
            except Exception:
                continue

        extra_roots: List[Path] = []
        for d in extra_dirs or []:
            try:
                extra_roots.append(Path(d).resolve())
            except Exception:
                continue

        def _is_under(path: Path, roots: List[Path]) -> bool:
            for root in roots:
                try:
                    path.relative_to(root)
                    return True
                except ValueError:
                    continue
            return False

        builtin: Dict[str, str] = {}
        extra: Dict[str, str] = {}

        for skill in self.get_unique_skills():
            title = skill.title
            fp = skill.file_path

            # Determine the sentinel / path value to store
            path_str: str
            resolved_fp: Optional[Path] = None
            try:
                if fp is not None and Path(fp).exists():
                    resolved_fp = Path(fp).resolve()
                    path_str = str(resolved_fp)
                else:
                    path_str = "internal"
            except Exception:
                path_str = "internal"

            # Decide bucket: builtin dirs take precedence over extra dirs,
            # and any skill outside both is classified as extra (the caller's
            # externally-provided bucket).
            if resolved_fp is not None and _is_under(resolved_fp, builtin_roots):
                builtin[title] = path_str
            else:
                extra[title] = path_str

        return {"builtin": builtin, "extra": extra}

    # ─────────────────────────────────────────────────────────── tool building

    def build_skill_tools(self) -> Dict[str, Dict[str, Any]]:
        """
        Conditionally builds tool specifications for skill management based on visibility tiers.

        Tool activation matrix:
            - `tool_list_skills`   → offered when the library is non-empty.
            - `tool_load_skill`    → offered when ≥1 loadable skill exists.
            - `tool_search_skills` → offered when ≥1 searchable skill exists.
            - CRUD tools           → offered when `allow_llm_skill_writing` is True.
        """
        tools: Dict[str, Dict[str, Any]] = {}

        raw_visible_count = sum(1 for s in self.get_unique_skills() if s.visibility == "visible")
        has_loadable = any(s.visibility == "loadable" for s in self.get_unique_skills()) or (raw_visible_count > self.max_visible_skills)
        has_searchable = self.has_searchable_skills()
        unique_skills_list = self.get_unique_skills()
        total_skills = len(unique_skills_list)

        if total_skills > 0:
            def tool_list_skills() -> dict:
                """
                Lists all available skills in the library, categorized by their visibility tier (visible, loadable, searchable).
                Use this to get an overview of what knowledge is available.
                """
                visible = [s.to_dict() for s in self.get_unique_skills() if s.visibility == "visible"]
                loadable = [s.to_dict() for s in self.get_unique_skills() if s.visibility == "loadable"]
                searchable = [s.to_dict() for s in self.get_unique_skills() if s.visibility == "searchable"]

                report = {
                    "visible_skills": visible,
                    "loadable_skills": loadable,
                    "searchable_skills": searchable,
                    "total_count": len(self.get_unique_skills())
                }
                return {"success": True, "output": report}

            tools["tool_list_skills"] = {
                "name": "tool_list_skills",
                "description": "Lists all available skills in the library, categorized by their visibility tier (visible, loadable, searchable).",
                "parameters": [],
                "callable": tool_list_skills,
            }

        if has_loadable or has_searchable:
            def tool_load_skill(title: str = "", name: str = "", skill_name: str = "", **kwargs) -> dict:
                """
                Load the full content of a skill by title. Use this to access detailed instructions.

                Args:
                    title (str, optional): The title of the skill to load.
                    name (str, optional): Alias for title.
                    skill_name (str, optional): Alias for title.
                """
                target_title = (title or name or skill_name or kwargs.get("skill") or "").strip()
                if not target_title:
                    # The schema declares `title` as a required parameter, but this
                    # callable declares defaults on everything (so the generic
                    # required-parameter safety net in LCP can't catch an empty
                    # payload). Fail with an actionable message that names the
                    # available skills, so a small model can retry correctly.
                    try:
                        _avail = [s.title for s in self.list_skills()][:15]
                    except Exception:
                        _avail = []
                    _hint = (f" Available skills: {', '.join(_avail)}." if _avail else "")
                    return {
                        "success": False,
                        "error": (
                            "Missing required parameter 'title'. Call "
                            "tool_load_skill(title=\"<skill title>\")." + _hint
                        ),
                    }

                skill = self.get_skill(target_title)
                if not skill:
                    return {"success": False, "error": f"Skill '{target_title}' not found."}

                # ── DYNAMIC TOOL LOADING ON SKILL MOUNT ──
                loaded_tools_now = []
                missing_tools = []

                if skill.required_tools:
                    available_set = set(self.active_tool_names or [])
                    for req in skill.required_tools:
                        clean_req = str(req).strip()
                        if not clean_req:
                            continue
                        if clean_req.lower() in available_set:
                            continue

                        # Attempt to dynamically load the tool
                        loaded_spec = None
                        if self.tool_loader:
                            try:
                                loaded_spec = self.tool_loader(clean_req)
                            except Exception as ex:
                                ASCIIColors.warning(f"[SkillsManager] Tool loader error for '{clean_req}': {ex}")

                        if loaded_spec:
                            loaded_tools_now.append(clean_req)
                            if self.active_tool_names is not None:
                                self.active_tool_names.add(clean_req.lower())
                            available_set.add(clean_req.lower())
                        else:
                            missing_tools.append(clean_req)

                if missing_tools:
                    return {
                        "success": False,
                        "error": f"Skill '{skill.title}' cannot be loaded: required tool(s) ({', '.join(missing_tools)}) are missing or unavailable. The skill requires these tools to operate safely and will not be loaded until they are installed or mounted."
                    }

                skill._loaded_in_session = True

                already_visible = skill.visibility == "visible"
                persistence_note = "session"
                if not already_visible:
                    try:
                        promoted = self.set_skill_visibility(skill.title, "visible")
                        skill = promoted
                        persistence_note = "persistent"
                    except ValueError:
                        skill.visibility = "visible"

                if self.active_tool_names is not None:
                    self.active_tool_names.add(skill.title.lower())

                content = skill.content or ""
                read_only_note = " (read-only)" if not skill.modifiable else ""
                tool_notice = ""
                if loaded_tools_now or skill.required_tools:
                    active_now = loaded_tools_now or skill.required_tools
                    tool_notice = (
                        f"\nRequired tool(s) ({', '.join(f'`{t}`' for t in active_now)}) "
                        f"were verified and activated in your session."
                    )
                references_notice = ""
                if self._skill_has_references(skill):
                    try:
                        ref_count = len(self.list_skill_references(skill.title))
                    except Exception:
                        ref_count = 0
                    if ref_count:
                        references_notice = (
                            f"\nThis skill also ships {ref_count} reference file(s) under its "
                            f"`references/` folder (not inlined to save context). Call "
                            f"`tool_list_skill_references` / `tool_read_skill_reference` to pull "
                            f"one in on demand."
                        )
                receipt = (
                    f"✅ Skill '{skill.title}'{read_only_note} is now ACTIVE and fully loaded in the "
                    f"'=== ACTIVE SKILLS (Always Visible) ===' section of your system prompt ({persistence_note}). "
                    f"Its complete content ({len(content):,} chars, {len(content.split()):,} words) is available there. "
                    f"Do NOT re-read it with file tools — consult the ACTIVE SKILLS section directly and follow its methodology now."
                    + tool_notice
                    + references_notice
                )
                return {
                    "success": True,
                    "output": receipt,
                    "skill_title": skill.title,
                    "visibility": skill.visibility,
                    "content_chars": len(content),
                    "loaded_tools": loaded_tools_now,
                }

            tools["tool_load_skill"] = {
                "name": "tool_load_skill",
                "description": (
                    "Activate a skill by title. The skill's full content is mounted in the "
                    "ACTIVE SKILLS section of the system prompt (never returned as raw text). "
                    "Skills contain reusable knowledge, instructions, and best practices."
                ),
                "parameters": [
                    {"name": "title", "type": "str", "description": "The title of the skill to activate."}
                ],
                "callable": tool_load_skill,
            }

        # ── Skill references: skills may carry sub-files under `references/` ──
        # Offered only when at least one ACTIVE (visible) skill actually has a
        # references folder, so we never advertise a tool that would no-op.
        if any(s.visibility == "visible" and self._skill_has_references(s) for s in unique_skills_list):
            def tool_list_skill_references(title: str = "", name: str = "", skill_name: str = "", **kwargs) -> dict:
                """
                List the reference sub-files shipped inside a skill's `references/` folder.
                Call this before reading a skill's deep documentation to discover the
                available files (they are not loaded automatically to save context).

                Args:
                    title (str, optional): The title of the skill.
                    name (str, optional): Alias for title.
                    skill_name (str, optional): Alias for title.
                """
                target_title = (title or name or skill_name or kwargs.get("skill") or "").strip()
                if not target_title:
                    return {"success": False, "error": "No skill title or name provided."}
                skill = self.get_skill(target_title)
                if not skill:
                    return {"success": False, "error": f"Skill '{target_title}' not found."}
                refs = self.list_skill_references(skill.title)
                if not refs:
                    return {
                        "success": True,
                        "output": f"Skill '{skill.title}' has no reference files in its references/ folder.",
                    }
                lines = [
                    f"Reference files available for skill '{skill.title}' "
                    f"(in the skill's references/ folder):"
                ]
                for r in refs:
                    lines.append(f"- {r['path']} ({r['size']:,} bytes)")
                lines.append("")
                lines.append(
                    "Use `tool_read_skill_reference` with the skill title and one of the "
                    "paths above to load a file's content on demand."
                )
                return {
                    "success": True,
                    "output": "\n".join(lines),
                    "references": refs,
                }

            tools["tool_list_skill_references"] = {
                "name": "tool_list_skill_references",
                "description": (
                    "List the reference sub-files inside a skill's `references/` folder. "
                    "Skills can ship deep documentation (specs, tables, long guides) as "
                    "separate files under references/; call this to see what is available, "
                    "then use tool_read_skill_reference to load a specific file."
                ),
                "parameters": [
                    {"name": "title", "type": "str", "description": "The title of the skill."}
                ],
                "callable": tool_list_skill_references,
            }

            def tool_read_skill_reference(
                title: str = "",
                path: str = "",
                file: str = "",
                reference: str = "",
                skill_name: str = "",
                **kwargs,
            ) -> dict:
                """
                Read one reference file from a skill's `references/` folder.

                Args:
                    title (str, optional): The title of the skill.
                    path (str, optional): Path of the reference file, relative to the
                        skill's references/ folder (as shown by tool_list_skill_references).
                    file (str, optional): Alias for path.
                    reference (str, optional): Alias for path.
                    skill_name (str, optional): Alias for title.
                """
                target_title = (title or skill_name or kwargs.get("skill") or "").strip()
                rel_path = (path or file or reference or "").strip()
                if not target_title:
                    return {"success": False, "error": "No skill title or name provided."}
                if not rel_path:
                    return {"success": False, "error": "No reference path provided."}
                skill = self.get_skill(target_title)
                if not skill:
                    return {"success": False, "error": f"Skill '{target_title}' not found."}
                if self._references_root(skill) is None:
                    return {
                        "success": False,
                        "error": (
                            f"Skill '{skill.title}' has no references/ folder "
                            f"(or it could not be located on disk)."
                        ),
                    }
                ref = self.read_skill_reference(skill.title, rel_path)
                if ref is None:
                    return {
                        "success": False,
                        "error": (
                            f"Reference file '{rel_path}' not found for skill "
                            f"'{skill.title}' or outside its references/ folder."
                        ),
                    }
                return {
                    "success": True,
                    "output": ref["content"],
                    "path": ref["path"],
                    "truncated": ref["truncated"],
                    "size": ref["size"],
                }

            tools["tool_read_skill_reference"] = {
                "name": "tool_read_skill_reference",
                "description": (
                    "Read one reference file from a skill's `references/` folder. "
                    "Use the path shown by tool_list_skill_references; the returned content "
                    "is the file's text (truncated with an explicit marker if very long)."
                ),
                "parameters": [
                    {"name": "title", "type": "str", "description": "The title of the skill."},
                    {"name": "path", "type": "str", "description": "Reference file path relative to the skill's references/ folder."},
                ],
                "callable": tool_read_skill_reference,
            }

            def tool_unload_skill(title: str = "", name: str = "", skill_name: str = "", **kwargs) -> dict:
                """
                Unload a previously loaded skill from context back to loadable state to free context tokens.

                Args:
                    title (str, optional): The title of the skill to unload.
                    name (str, optional): Alias for title.
                    skill_name (str, optional): Alias for title.
                """
                target_title = (title or name or skill_name or kwargs.get("skill") or "").strip()
                if not target_title:
                    return {"success": False, "error": "No skill title or name provided."}

                skill = self.get_skill(target_title)
                if not skill:
                    return {"success": False, "error": f"Skill '{target_title}' not found."}

                try:
                    demoted = self.set_skill_visibility(skill.title, "loadable")
                    skill = demoted
                except ValueError:
                    skill.visibility = "loadable"

                return {
                    "success": True,
                    "output": (
                        f"Skill '{skill.title}' has been unloaded from the ACTIVE SKILLS section "
                        f"and returned to the loadable list to free token space."
                    ),
                }

            tools["tool_unload_skill"] = {
                "name": "tool_unload_skill",
                "description": "Unload a skill from active context back to loadable state to free context tokens when it is no longer needed.",
                "parameters": [
                    {"name": "title", "type": "str", "description": "The title of the skill to unload."}
                ],
                "callable": tool_unload_skill,
            }

        if has_searchable:
            def tool_search_skills(query: str) -> dict:
                """
                Search for hidden skills by keyword. Use this to find hidden skills before loading them.

                Args:
                    query (str): The search keyword or phrase.
                """
                matches = self.search_skills(query)
                if not matches:
                    return {"success": True, "output": "No matching skills found."}

                lines = ["Matching skills:"]
                for skill in matches:
                    cat = f" [{skill.category}]" if skill.category else ""
                    lines.append(f"- **{skill.title}**{cat}: {skill.description or 'No description'}")
                return {"success": True, "output": "\n".join(lines)}

            tools["tool_search_skills"] = {
                "name": "tool_search_skills",
                "description": "Search for hidden skills by keyword. Use this to discover skills before loading them with tool_load_skill.",
                "parameters": [
                    {"name": "query", "type": "str", "description": "The search keyword or phrase."}
                ],
                "callable": tool_search_skills,
            }

        if not self.allow_llm_skill_writing:
            return tools

        def tool_create_skill(
            title: str,
            content: str,
            description: str = "",
            category: str = "",
            tags: str = "",
            visibility: str = "loadable",
            output_path: str = "",
        ) -> dict:
            """
            Create a new persistent skill (SKILL.md) that survives across sessions.
            Use this when you discover a reusable methodology, workaround, or best practice.

            Args:
                title (str): A concise, descriptive title for the skill.
                content (str): The full Markdown content of the skill.
                description (str, optional): A one-sentence summary. Defaults to "".
                category (str, optional): A category for grouping. Defaults to "".
                tags (str, optional): Comma-separated tags for searchability. Defaults to "".
                visibility (str, optional): "visible", "loadable", or "searchable". Defaults to "loadable".
                output_path (str, optional): Optional folder to write the skill into (overrides the default skills dir).
            """
            tags_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
            try:
                skill = self.add_skill(
                    title=title,
                    content=content,
                    description=description,
                    category=category,
                    tags=tags_list,
                    visibility=visibility,
                    overwrite=True,
                    output_path=output_path or None,
                )
                target = skill.file_path if skill else "?"
                return {
                    "success": True,
                    "output": f"Skill '{skill.title}' created successfully with visibility '{skill.visibility}' at {target}.",
                    "file_path": str(skill.file_path) if skill and skill.file_path else None,
                }
            except ValueError as ex:
                return {"success": False, "error": str(ex)}

        tools["tool_create_skill"] = {
            "name": "tool_create_skill",
            "description": "Create a new persistent skill (SKILL.md) to save reusable knowledge, methodologies, or workarounds.",
            "parameters": [
                {"name": "title", "type": "str", "description": "A concise, descriptive title for the skill."},
                {"name": "content", "type": "str", "description": "The full Markdown content of the skill."},
                {"name": "description", "type": "str", "description": "A one-sentence summary.", "optional": True},
                {"name": "category", "type": "str", "description": "A category for grouping.", "optional": True},
                {"name": "tags", "type": "str", "description": "Comma-separated tags for searchability.", "optional": True},
                {"name": "visibility", "type": "str", "description": "Visibility tier: 'visible', 'loadable', or 'searchable'.", "optional": True},
                {"name": "output_path", "type": "str", "description": "Optional folder to write the skill into (overrides the default skills directory).", "optional": True},
            ],
            "callable": tool_create_skill,
        }

        def tool_update_skill(
            title: str,
            content: str,
            description: str = "",
            category: str = "",
            tags: str = ""
        ) -> dict:
            """
            Update an existing skill with new content. Overwrites the existing content.

            Args:
                title (str): The exact title of the existing skill to update.
                content (str): The new full Markdown content.
                description (str, optional): New description. If empty, keeps existing.
                category (str, optional): New category. If empty, keeps existing.
                tags (str, optional): New comma-separated tags. If empty, keeps existing.
            """
            tags_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else None

            skill = self.skills.get(title.lower())
            if not skill:
                matches = self.search_skills(title)
                if matches:
                    skill = matches[0]

            if not skill:
                return {"success": False, "error": f"Skill '{title}' not found."}

            if not skill.modifiable:
                return {"success": False, "error": f"Skill '{title}' is marked as READ-ONLY (unmodifiable) and cannot be updated."}

            updated_skill = self.update_skill(
                title=title,
                content=content,
                description=description if description else None,
                category=category if category else None,
                tags=tags_list
            )
            if updated_skill:
                target = updated_skill.file_path if updated_skill else "?"
                return {
                    "success": True,
                    "output": f"Skill '{title}' updated successfully in-place at {target}.",
                    "file_path": str(updated_skill.file_path) if updated_skill and updated_skill.file_path else None,
                }
            return {"success": False, "error": "Failed to update skill."}

        tools["tool_update_skill"] = {
            "name": "tool_update_skill",
            "description": "Update an existing skill with new content. Overwrites the existing content. Will fail if the skill is marked as read-only.",
            "parameters": [
                {"name": "title", "type": "str", "description": "The exact title of the existing skill to update."},
                {"name": "content", "type": "str", "description": "The new full Markdown content."},
                {"name": "description", "type": "str", "description": "New description. If empty, keeps existing.", "optional": True},
                {"name": "category", "type": "str", "description": "New category. If empty, keeps existing.", "optional": True},
                {"name": "tags", "type": "str", "description": "New comma-separated tags. If empty, keeps existing.", "optional": True}
            ],
            "callable": tool_update_skill,
        }

        def tool_append_to_skill(title: str, content: str) -> dict:
            """
            Append new content to the end of an existing skill.

            Args:
                title (str): The exact title of the existing skill.
                content (str): The Markdown content to append.
            """
            skill = self.skills.get(title.lower())
            if not skill:
                matches = self.search_skills(title)
                if matches:
                    skill = matches[0]

            if not skill:
                return {"success": False, "error": f"Skill '{title}' not found."}

            if not skill.modifiable:
                return {"success": False, "error": f"Skill '{title}' is marked as READ-ONLY (unmodifiable) and cannot be appended to."}

            updated_skill = self.append_to_skill(title=title, content=content)
            if updated_skill:
                return {"success": True, "output": f"Content appended to skill '{title}' successfully."}
            return {"success": False, "error": "Failed to append to skill."}

        tools["tool_append_to_skill"] = {
            "name": "tool_append_to_skill",
            "description": "Append new content to the end of an existing skill. Will fail if the skill is marked as read-only.",
            "parameters": [
                {"name": "title", "type": "str", "description": "The exact title of the existing skill."},
                {"name": "content", "type": "str", "description": "The Markdown content to append."}
            ],
            "callable": tool_append_to_skill,
        }

        def tool_remove_skill(title: str) -> dict:
            """
            Permanently delete a skill from the library.

            Args:
                title (str): The exact title of the skill to delete.
            """
            skill = self.skills.get(title.lower())
            if not skill:
                matches = self.search_skills(title)
                if matches:
                    skill = matches[0]

            if not skill:
                return {"success": False, "error": f"Skill '{title}' not found."}

            if not skill.modifiable:
                return {"success": False, "error": f"Skill '{title}' is marked as READ-ONLY (unmodifiable) and cannot be removed."}

            success = self.remove_skill(title=title)
            if success:
                return {"success": True, "output": f"Skill '{title}' removed successfully."}
            return {"success": False, "error": "Failed to remove skill."}

        tools["tool_remove_skill"] = {
            "name": "tool_remove_skill",
            "description": "Permanently delete a skill from the library. Will fail if the skill is marked as read-only.",
            "parameters": [
                {"name": "title", "type": "str", "description": "The exact title of the skill to delete."}
            ],
            "callable": tool_remove_skill,
        }

        return tools