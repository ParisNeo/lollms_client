
"""skills_discovery.py — Canonical discovery of the lollms_client skill set.

Any agent (lollms-code CLI, GUI, harness workers, sub-agents, third-party apps)
must be able to *load* the skills shipped with lollms_client. This module is the
single source of truth for the default skill directories so the behaviour does
not depend on which entry point instantiated the agent.

`LollmsPersonality.__init__` calls `default_skill_dirs()` whenever the caller
passes neither a `skills_manager` nor `skills_dirs`, so a bare
`LollmsPersonality(...)` — the shape used by harness workers and sub-agents —
automatically gets the full lollms_client skill set (bundled + user + workspace).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Union


def _home_user_skills_dir() -> Path:
    return Path.home() / ".lollms_client" / "skills"


def _app_package_dir() -> Optional[Path]:
    try:
        import lollms_client.apps.lollms_code as app
        return Path(app.__file__).resolve().parent
    except Exception:
        return None


def _project_root() -> Optional[Path]:
    try:
        from lollms_client import __file__ as _pkg
        base = Path(_pkg).resolve().parent
        for parent in [base, *base.parents]:
            if (parent / "pyproject.toml").exists():
                return parent
    except Exception:
        pass
    return None


def bundled_skill_dirs() -> List[Path]:
    """Skill directories shipped with lollms_client (de-duplicated, existing only)."""
    candidates: List[Path] = []
    pkg = _app_package_dir()
    if pkg is not None:
        candidates.append(pkg / "skills")
    root = _project_root()
    if root is not None:
        candidates.append(root / "skills")
        candidates.append(root / "src" / "lollms_client" / "apps" / "lollms_code" / "skills")
    out: List[Path] = []
    seen = set()
    for c in candidates:
        try:
            r = c.resolve()
        except OSError:
            continue
        if r.is_dir() and str(r) not in seen:
            seen.add(str(r))
            out.append(r)
    return out


def default_skill_dirs(
    workspace_path: Optional[Union[str, Path]] = None,
    extra_dirs: Optional[Iterable[Union[str, Path]]] = None,
) -> List[Path]:
    """Default skill directories for *any* agent.

    Order (first match wins on name conflicts):
      1. the workspace-local ``.lollms/lollms_code/skills`` (project overrides)
      2. the user-global ``~/.lollms_client/skills`` (synced bundled skills)
      3. the bundled lollms_client skill directories
      4. any caller-supplied ``extra_dirs``
    """
    out: List[Path] = []
    seen = set()

    def _add(p: Union[str, Path]) -> None:
        try:
            r = Path(p).expanduser().resolve()
        except OSError:
            return
        if r.is_dir() and str(r) not in seen:
            seen.add(str(r))
            out.append(r)

    if workspace_path:
        ws = Path(workspace_path)
        _add(ws / ".lollms" / "lollms_code" / "skills")
        _add(ws / ".lollms_code" / "skills")

    _add(_home_user_skills_dir())
    for d in bundled_skill_dirs():
        _add(d)
    for d in (extra_dirs or []):
        _add(d)
    return out
