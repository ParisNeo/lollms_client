#!/usr/bin/env python3
"""
lollms_code — Autonomous CLI Coding Agent
==========================================

A production-grade CLI tool that turns a single prompt into a full autonomous
coding session. It uses the LollmsPersonality system and the Handbag architecture
to autonomously:
  1. Analyze the target codebase (workspace context injection)
  2. Plan the implementation strategy
  3. Write code, execute tests, and fix failures iteratively
  4. Create persistent Skills (SKILL.md) from lessons learned
  5. Save episodic memories for cross-session continuity
  6. Delegate sub-tasks to focused child agents when needed
  7. Switch models mid-task for optimal performance
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional
from pathlib import Path
from ascii_colors import ASCIIColors, trace_exception

from lollms_client.apps.drone_images import (
    AttachedImages,
    drop_warning_if_any,
    try_handle_paste,
)

# ── FIX: ASCII colours `table()` prints AND returns ──────────────────────────
# ``ASCIIColors.table(...)`` renders the table to stdout as a side effect *and*
# returns the rendered string. Every call site that then does
# ``ASCIIColors.rich_print(ASCIIColors.table(...))`` printed the table TWICE
# (the whole "Parameter │ Value" block was duplicated in the CLI transcript).
# Wrap ``table()`` once so it becomes a PURE renderer (no side-effect print) —
# callers keep printing the returned string exactly once.
def _install_pure_asciicolors_table() -> None:
    import contextlib as _ctxlib
    import io as _io

    current = getattr(ASCIIColors, "table", None)
    if current is None or getattr(current, "_lollms_pure", False):
        return
    _raw_table = current

    def _pure_table(*args, **kwargs):
        with _ctxlib.redirect_stdout(_io.StringIO()):
            return _raw_table(*args, **kwargs)

    _pure_table._lollms_pure = True
    ASCIIColors.table = staticmethod(_pure_table)


_install_pure_asciicolors_table()

def sync_default_skills_to_user_home() -> Path:
    """Copies default skills bundled with lollms_code into ~/.lollms_client/skills/ and ensures loadable visibility.

    Bundled source directories come from the shared ``skills_discovery`` helper so
    the CLI, the GUI and every agent agree on what "the lollms_client skill set"
    is (see ``lollms_personality.skills_discovery``).
    """
    user_skills_dir = (Path.home() / ".lollms_client" / "skills").resolve()
    user_skills_dir.mkdir(parents=True, exist_ok=True)

    try:
        from lollms_client.lollms_personality.skills_discovery import bundled_skill_dirs
        sources_to_sync = bundled_skill_dirs()
    except Exception:
        sources_to_sync = [
            (Path(__file__).resolve().parent / "skills").resolve(),
            PROJECT_ROOT / "skills",
        ]

    for source_dir in sources_to_sync:
        if source_dir.exists():
            for skill_dir in source_dir.iterdir():
                if skill_dir.is_dir() and (skill_dir / "SKILL.md").exists():
                    dest_dir = user_skills_dir / skill_dir.name
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    dest_file = dest_dir / "SKILL.md"
                    try:
                        src_file = skill_dir / "SKILL.md"
                        content = src_file.read_text(encoding="utf-8")
                        if "visibility: visible" in content or "always_visible: true" in content:
                            content = re.sub(r'visibility:\s*visible', 'visibility: loadable', content)
                            content = re.sub(r'always_visible:\s*true', 'always_visible: false', content)
                        dest_file.write_text(content, encoding="utf-8")
                    except Exception:
                        pass
    return user_skills_dir

def _find_project_root() -> Path:
    p = Path(__file__).resolve().parent
    for parent in [p] + list(p.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd().resolve()

PROJECT_ROOT = _find_project_root()
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ascii_colors import questionary
from ascii_colors.rich.console import Console
from ascii_colors.rich.table import Table

from lollms_client import LollmsClient
from lollms_client.lollms_personality import LollmsPersonality
from pathlib import Path
from lollms_client.lollms_personality.lollms_personality import CapabilityFlags
from lollms_client.lollms_personality.skills_manager import SkillsManager
from lollms_client.lollms_types import EventMode, MSG_TYPE
from lollms_client.apps.lollms_code.user_profile import (
    build_user_profile_context,
    seed_user_profile,
)


APP_NAME = "lollms_code"
APP_VERSION = "2.0.0"
APP_CONFIG_DIR = Path.home() / ".lollms" / "lollms_code"
APP_CONFIG_FILE = APP_CONFIG_DIR / "config.json"
APP_USER_PROFILE_FILE = Path.home() / ".lollms_client" / "user_profile.md"
APP_DEFAULT_WORKSPACE = Path.cwd()
APP_DEFAULT_SKILLS_DIR = APP_CONFIG_DIR / "skills"
APP_DEFAULT_TOOLS_DIR = APP_CONFIG_DIR / "tools"
APP_DEFAULT_MEMORY_DB = APP_CONFIG_DIR / "memory.db"
APP_DEFAULT_HANDBAG_DIR = APP_CONFIG_DIR / "handbags"

def get_workspace_sandbox_dir(workspace_path: str | Path) -> Path:
    ws = Path(workspace_path).resolve()
    # One-time, best-effort migration of a legacy `.lollms_code/` folder into `.lollms/lollms_code/`
    from lollms_client.drone_workspace import migrate_legacy_drone_dirs

    try:
        migrate_legacy_drone_dirs(ws)
    except Exception:
        pass
    return ws / ".lollms/lollms_code"

def get_workspace_conversation_file(workspace_path: str | Path) -> Path:
    return get_workspace_sandbox_dir(workspace_path) / "conversation_history.json"

def get_workspace_prompt_history_file(workspace_path: str | Path) -> Path:
    return get_workspace_sandbox_dir(workspace_path) / "prompt_history.json"

CODING_EXECUTION_HARNESS = """
=== WORKSPACE EXECUTION & PLANNING ===
- **Macro Planning**: For multi-step tasks, maintain progress checkpoints in `.lollms_code/CURRENT.md`.
- **Execution**: To run scripts, use `tool_execute_python_file` or `tool_execute_shell_command`. Verify outputs before finishing.
=== END WORKSPACE EXECUTION ===
"""

TTI_CAPABILITY_PROMPT = """
=== IMAGE GENERATION (ACTIVE) ===
To generate an image, emit: `<tool name="tool_generate_image"><prompt>...</prompt></tool>`.
=== END IMAGE GENERATION ===
"""

CODING_SYSTEM_PROMPT = """\
You are lollms_code, an elite autonomous software engineering agent.

## CORE OPERATIONAL DIRECTIVES
1. **SAME-RESPONSE ACTION EXECUTION**: Prose does NOT execute tools or create files. Emit functional tags (`<tool>`, `<artifact>`, `<unlock_file>`) in the exact same turn immediately.
2. **SKILL-FIRST MANDATE**: If a task matches a specialized skill (e.g. `file_organization`), call `tool_load_skill` in Round 1 before taking ad-hoc actions.
3. **PASSIVE MEMORY BOUNDARY**: Memories provide passive background facts and preferences only. Execute ONLY what the latest user message specifies. Greet politely on greetings and conclude with `<done/>`.
4. **FILE OPERATIONS**: Use `<unlock_file>` to inspect files into context [C], and `<lock_file>` to unload when done.
5. **ARTIFACTS & PATCHES**: Create files with `<artifact name="..." type="code">...content...</artifact>`. For updates (< 60% changes), use Aider SEARCH/REPLACE blocks.
6. **COMPLETION CONTRACT**: Summarize accomplishments and conclude every finished turn with `<done/>` on a new line.
"""


# ── CLI INTERACTIVE HELP MANUAL ─────────────────────────────────────────────
HELP_SECTIONS = {
    "1": {
        "title": "🚀 1. Quick Start & Core Concepts",
        "content": """\
[cyan]Welcome to lollms_code![/cyan]

lollms_code is an autonomous coding agent that operates directly in your terminal.
Unlike standard LLM wrappers, it executes a [bold]Plan -> Code -> Test -> Fix[/bold] loop automatically.

[bold yellow]Basic Usage:[/bold yellow]
  [green]lollms-code "Implement a user authentication system using JWT"[/green]
  [green]lollms-code -i[/green]  # Starts interactive REPL mode

[bold yellow]Core Concepts:[/bold yellow]
  1. [cyan]Workspace[/cyan]: The agent reads your local directory tree automatically.
  2. [cyan]Context Tree[/cyan]: Files are marked [C] (Loaded), [M] (Metadata), [U] (Unlockable).
  3. [cyan]Autonomy[/cyan]: It uses shell tools to run commands, tests, and fix bugs iteratively until it succeeds.
  4. [cyan]Memory[/cyan]: It remembers facts across sessions (e.g., your name, preferences).
  5. [cyan]Skills[/cyan]: It saves reusable coding patterns as SKILL.md files for future use.
"""
    },
    "2": {
        "title": "💻 2. Coding & Refactoring",
        "content": """\
[bold magenta]Use Case: Writing new features, fixing bugs, or refactoring.[/bold magenta]

The agent is designed to write production-ready code. It uses an [bold]Aider-style SEARCH/REPLACE protocol[/bold] for surgical edits to existing files.

[bold yellow]Examples:[/bold yellow]
  - "Add pagination to the `UserList` component in `src/components.py`. Use a limit of 20."
  - "Find the memory leak in `image_processor.py` and fix it."
  - "Write unit tests for all functions in `utils/math.py` using pytest. Run the tests and fix any failures."

[bold green]Pro-Tip:[/bold green]
If the task is large, ask it to plan first:
  "Plan the architecture for a REST API for a blog. Then implement the models and database connection."
The agent will outline the plan, then create the files using `<artifact>` tags.
"""
    },
    "3": {
        "title": "📚 3. Documentation & Content Organization",
        "content": """\
[bold magenta]Use Case: Generating docs, READMEs, or organizing markdown content.[/bold magenta]

The agent can read your entire codebase and extract structural information to write accurate documentation.

[bold yellow]Examples:[/bold yellow]
  - "Read all Python files in the `src/` directory and generate a comprehensive `README.md` with architecture diagrams."
  - "Add Google-style docstrings to all public classes and functions in `main.py`."
  - "Scan the `data/` folder, analyze the CSV headers, and create a `schema.md` file documenting the data structures."

[bold green]Pro-Tip:[/bold green]
For massive codebases, unlock specific files first in your prompt:
  "Read `src/api/router.py` and `src/api/auth.py`, then write an API reference document."
"""
    },
    "4": {
        "title": "🧠 4. Autonomous Learning & Skills",
        "content": """\
[bold magenta]Use Case: Building a persistent knowledge base of coding patterns.[/bold magenta]

lollms_code automatically creates [cyan]Skills[/cyan] (SKILL.md files) when it solves a non-trivial problem. In future sessions, it loads these skills to solve similar problems instantly.

[bold yellow]Examples:[/bold yellow]
  - "Figure out how to integrate Stripe payment webhooks into this Flask app."
  (After succeeding, the agent saves a "stripe_integration" skill).
  
  - "What skills do you know?"
  (In interactive mode, type `skills` to list all learned skills).

[bold green]Pro-Tip:[/bold green]
You can explicitly ask the agent to create a skill:
  "Create a skill named 'git_conflict_resolution' documenting the best way to resolve complex merge conflicts."
"""
    },
    "5": {
        "title": "🤖 5. Sub-Agent Delegation (Complex Tasks)",
        "content": """\
[bold magenta]Use Case: Breaking down massive tasks into parallel work streams.[/bold magenta]

If enabled, the agent can spawn "child" agents to handle independent parts of a task simultaneously.

[bold yellow]Examples:[/bold yellow]
  - "Build a full-stack weather app. Delegate the frontend (HTML/JS) to one sub-agent, and the backend (Python API) to another. Then integrate them."
  - "Translate the UI into Spanish, French, and German simultaneously using sub-agents."

[bold green]Pro-Tip:[/bold green]
Sub-agents share the same workspace but have isolated context windows. They are perfect for heavy, independent operations like data processing or file generation.
"""
    },
    "6": {
        "title": "⚙️ 6. Configuration & Memory",
        "content": """\
[bold magenta]Use Case: Customizing behavior and ensuring cross-session continuity.[/bold magenta]

[bold yellow]Interactive Commands:[/bold yellow]
  - [cyan]config[/cyan]: Runs the Lollms configuration wizard (changes models, bindings).
  - [cyan]forget[/cyan]: List memories and forget selected ones — '/forget', '/forget 1 3', or '/forget all' (with confirmation).
  - [cyan]skills[/cyan]: Lists all stored skills in your `~/.lollms_client/lollms_code/skills/` directory.
  - [cyan]workspace[/cyan]: Switches the active workspace to another directory.

[bold yellow]Memory Management:[/bold yellow]
The agent remembers facts about you. If you say "My name is Alex", it will save it.
Next session, you can ask "What is my name?" and it will know.

[bold green]Pro-Tip:[/bold green]
Use `--workspace ./path/to/project` to target a specific directory without changing your current terminal path.
"""
    },
    "7": {
        "title": "📂 7. Manual Context Management",
        "content": """\
[bold magenta]Use Case: Manually managing files and conversation state to optimize the agent's context window.[/bold magenta]

You can manually control the agent's context using these slash commands. 
This is highly recommended for large workspaces to save context tokens.

[bold yellow]Context Clearing Commands:[/bold yellow]
  - [cyan]/clear-history[/cyan]: Wipes the conversation history from the agent's memory.
  - [cyan]/clear-files[/cyan]: Unloads ALL currently loaded files from context (frees up maximum space).

[bold yellow]File Visibility Commands:[/bold yellow]
  - [cyan]/load <file1> [file2] ...[/cyan]: Manually loads files into the [C] (Fully Loaded) context.
    Example: `/load src/main.py src/utils.py`
    You can also use `all` to load all indexed files: `/load all`
  - [cyan]/unload <file1> ...[/cyan]: Removes specific files from context (changes [C] to [U]).
  - [cyan]/lock <file1> ...[/cyan]: Locks files in the tree (changes to [L], cannot be unlocked by agent).
  - [cyan]/hide <file1> ...[/cyan]: Completely hides files from the workspace tree.
  - [cyan]/unhide <file1> ...[/cyan]: Restores hidden files to the tree.
  - [cyan]/files[/cyan]: Lists all files currently loaded in the context [C].

[bold green]Pro-Tip:[/bold green]
If the agent is running out of context space, manually `/load` only the files relevant to your current task.

[bold yellow]Image Commands:[/bold yellow]
  - [cyan]/paste[/cyan]                Attach the image currently on the clipboard to your next prompt.
  - [cyan]/paste <path>[/cyan]         Attach an image file to your next prompt.
  - [cyan]/paste-clear[/cyan]          Drop the staged image(s).

[bold yellow]Attachment Commands:[/bold yellow]
  - [cyan]/attach <path>[/cyan]        Copy a local file into uploads/ and load it into context.
  - [cyan]/attach-text <text>[/cyan]   Write inline text as a timestamped note in uploads/ and load it.
  - [cyan]/upload[/cyan]               (GUI only) open the upload dialog.

[bold yellow]CLI flags:[/bold yellow]
  - [cyan]--attach PATH[/cyan]         Same as /attach (repeatable).
  - [cyan]--attach-text TEXT[/cyan]    Same as /attach-text (repeatable).
"""
    },
    "q": {
        "title": "Exit Help",
        "content": "Returning to the agent..."
    }
}

def show_interactive_help():
    """Displays the interactive, multi-page help manual."""
    current_page = "1"
    while True:
        section = HELP_SECTIONS[current_page]
        ASCIIColors.rule(f"[bold blue]{section['title']}[/bold blue]")
        ASCIIColors.rich_print(section["content"])
        
        ASCIIColors.rich_print("\n[bold]Navigation:[/bold]")
        ASCIIColors.rich_print("  [cyan]1-7[/cyan] - Jump to a specific section")
        ASCIIColors.rich_print("  [cyan]q[/cyan]   - Quit help and return to the agent")
        
        try:
            choice = input("\n  Choice> ").strip().lower()
            if choice in HELP_SECTIONS:
                current_page = choice
                if choice == "q":
                    break
            else:
                ASCIIColors.yellow("  Invalid choice. Please enter 1-6 or q.")
        except (EOFError, KeyboardInterrupt):
            break

class PersistentHistory:
    """Manages a persistent JSON-backed history of prompts for the REPL."""

    def __init__(self, history_file: Path, max_entries: int = 100, debug: bool = False):
        self.history_file = history_file
        self.max_entries = max_entries
        self.debug = debug
        self.entries: list[str] = []
        self._load()

    def _load(self):
        if self.history_file.exists():
            try:
                data = json.loads(self.history_file.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self.entries = [str(x) for x in data if isinstance(x, (str, int, float))]
            except (OSError, json.JSONDecodeError) as e:
                if self.debug:
                    ASCIIColors.warning(f"Failed to load history: {e}")
                self.entries = []

    def _save(self):
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            self.history_file.write_text(
                json.dumps(self.entries, indent=2, ensure_ascii=False), 
                encoding="utf-8"
            )
        except OSError as e:
            if self.debug:
                ASCIIColors.warning(f"Failed to save history: {e}")

    def add(self, prompt: str):
        prompt = prompt.strip()
        if not prompt:
            return
        if self.entries and self.entries[-1] == prompt:
            return
        self.entries.append(prompt)
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]
        self._save()


class CodeAgentConfig:
    """
    Configuration for lollms_code supporting the Universal Two-Tier Profile Architecture:
    - Connection Layer (*_binding_profiles): Server and backend engine connections.
    - Execution Layer (*_model_profiles): Specific models, routing, and context limits.
    """
    def __init__(self):
        # Two-Tier Profile Registries (Universal Modalities)
        self.llm_binding_profiles: dict[str, dict[str, Any]] = {}
        self.llm_model_profiles: dict[str, dict[str, Any]] = {}
        self.tti_binding_profiles: dict[str, dict[str, Any]] = {}
        self.tti_model_profiles: dict[str, dict[str, Any]] = {}
        self.tts_binding_profiles: dict[str, dict[str, Any]] = {}
        self.tts_model_profiles: dict[str, dict[str, Any]] = {}
        self.stt_binding_profiles: dict[str, dict[str, Any]] = {}
        self.stt_model_profiles: dict[str, dict[str, Any]] = {}
        self.ttv_binding_profiles: dict[str, dict[str, Any]] = {}
        self.ttv_model_profiles: dict[str, dict[str, Any]] = {}
        self.ttm_binding_profiles: dict[str, dict[str, Any]] = {}
        self.ttm_model_profiles: dict[str, dict[str, Any]] = {}

        self.active_profile: str | None = None
        self.wizard_completed: bool = False
        self.max_reasoning_steps: int = 100
        self.temperature: float = 0.3
        self.max_tokens_per_turn: int = 8192
        self.context_compaction_threshold: float = 0.85
        # COMPACT PROMPT: keep the system prompt small for 4B-class models.
        # Inlines neither the full workspace tree nor non-core tool descriptions.
        self.compact_system_prompt: bool = True
        self.reasoning_effort: Optional[str] = None
        self.dynamic_effort: bool = False
        self.enable_shell_execution: bool = True
        self.allow_computer_use: bool = False
        self.shell_autonomy_level: str = "safe"
        self.enable_sub_agents: bool = True
        self.enable_model_switching: bool = False
        self.enable_auto_model_selection: bool = True
        #: When True the agent gets a *personality selection* toolset so it can
        #: pick a more suitable handbag/persona for the task at hand.
        self.enable_auto_personality_select: bool = False
        #: Which shell executes commands: "auto" (cmd on Windows, sh elsewhere),
        #: "cmd" | "powershell" | "pwsh" | "bash" | "sh".
        self.shell_kind: str = "auto"
        self.enable_skill_creation: bool = True
        self.enable_skill_loading: bool = True
        self.enable_memory: bool = True
        self.skills_mode: str = "loadable"
        self.max_sub_agent_depth: int = 2
        self.max_sub_agents_per_turn: int = 3
        # --- Multi-Agent Collaboration Mode ---
        self.enable_multi_agent_mode: bool = False
        self.ma_harness_model: str = ""
        self.ma_orchestrator_model: str = ""
        self.ma_max_rounds: int = 12
        self.ma_worker_rounds: int = 6
        self.ma_max_agents: int = 6
        self.ma_max_total_rounds: int = 80
        self.ma_enable_findings_index: bool = True
        self.ma_enable_internet_enrichment: bool = False
        #: Mirror every multi-agent prompt/round/tool line to
        #: ``<workspace>/.lollms/logs/multi_agent_*.log`` (for verification).
        self.ma_log_to_file: bool = False
        #: Print each sub-agent's system prompt + task prompt in the CLI.
        self.ma_show_prompts: bool = False
        self.ma_ranking_config_path: str = ""
        self.workspace_path: str = str(Path.cwd().resolve())
        self.skills_dir: str = str(APP_DEFAULT_SKILLS_DIR)
        self.memory_db: str = f"sqlite:///{APP_DEFAULT_MEMORY_DB}"
        self.handbag_path: str = str(APP_DEFAULT_HANDBAG_DIR / "default_coder")
        self.auto_approve_python: bool = False
        self.show_tool_calls: bool = True
        self.show_workspace_changes: bool = True
        self.show_skills: bool = True
        self.show_progress: bool = True
        self.debug: bool = False
        self.attach_files: list[str] = []
        self.attach_texts: list[str] = []
        # Set when running in voice mode (--audio): the voice pipeline speaks
        # replies and transcribes the mic itself, so the LLM must NOT be offered
        # the TTS/STT tools (it used to call tool_text_to_speech every turn).
        self.voice_mode: bool = False

    @property
    def active_profile_alias(self) -> str:
        if self.active_profile and self.active_profile in self.llm_model_profiles:
            return self.active_profile
        for alias, prof in self.llm_model_profiles.items():
            if prof.get("is_default"):
                return alias
        if self.llm_model_profiles:
            return next(iter(self.llm_model_profiles))
        return "default"

    @property
    def global_default_profile_alias(self) -> str | None:
        """The GLOBAL wizard default — the profile flagged ``is_default`` in the
        canonical config (``~/.lollms/config.yaml``), shared by every lollms app.

        Returns ``None`` when no profile carries the flag. This is Layer 1 of
        the two-layer selection model; ``active_profile_alias`` (Layer 2, the
        lollms-code last-used override) resolves on top of it.
        """
        for alias, prof in self.llm_model_profiles.items():
            if isinstance(prof, dict) and prof.get("is_default"):
                return alias
        return None

    @property
    def active_model_name(self) -> str:
        alias = self.active_profile_alias
        prof = self.llm_model_profiles.get(alias, {})
        return prof.get("model_name") or "default"

    @property
    def active_binding_name(self) -> str:
        alias = self.active_profile_alias
        prof = self.llm_model_profiles.get(alias, {})
        b_alias = prof.get("binding_profile_name") or prof.get("binding_alias")
        b_data = self.llm_binding_profiles.get(b_alias, {}) if b_alias else {}
        return b_data.get("binding_name") or prof.get("binding_name") or "ollama"

    @property
    def default_handbag_path(self) -> Path:
        return Path(__file__).parent / "default_handbag"
    
    @classmethod
    def load(cls, cli_args: argparse.Namespace) -> "CodeAgentConfig":
        config = cls()
        APP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

        # Keys holding actual binding/model profile *data*. These must ALWAYS
        # come from the canonical YAML (never trusted from the stale JSON cache)
        # so edits made in the wizard are picked up immediately.
        #
        # 🎯 `active_profile` is deliberately NOT in this set: it is lollms-code's
        # own persisted "last used model" pointer, layered *on top of* the global
        # wizard default. This gives us the two-layer selection model the user
        # asked for:
        #
        #   Layer 1 — GLOBAL default : profile flagged `is_default` in
        #                              ~/.lollms/config.yaml. Shared by every
        #                              lollms app.
        #   Layer 2 — lollms-code last-used : `active_profile` in
        #                              ~/.lollms/lollms_code/config.json. Wins
        #                              *for this app only*, IF still valid.
        #
        # `active_profile_alias` implements the resolution (Layer 2 → Layer 1 →
        # first configured). `global_default_profile_alias` exposes Layer 1.
        PROFILE_DATA_KEYS = (
            "llm_binding_profiles", "llm_model_profiles",
            "tti_binding_profiles", "tti_model_profiles",
            "tts_binding_profiles", "tts_model_profiles",
            "stt_binding_profiles", "stt_model_profiles",
            "ttv_binding_profiles", "ttv_model_profiles",
            "ttm_binding_profiles", "ttm_model_profiles",
        )

        # 1. Load saved preferences from JSON (preferences + last-used model;
        #    NEVER profile data — that is resolved from the canonical YAML).
        if APP_CONFIG_FILE.exists():
            try:
                file_config = json.loads(APP_CONFIG_FILE.read_text(encoding="utf-8"))
                stale_profile_keys = [k for k in file_config if k in PROFILE_DATA_KEYS]
                if stale_profile_keys and config.debug:
                    ASCIIColors.warning(
                        "[CLI] Ignoring stale binding/model profile data found in config.json. "
                        "Profiles are resolved from ~/.lollms/config.yaml (or --config path)."
                    )
                for key, val in file_config.items():
                    if key in PROFILE_DATA_KEYS:
                        continue
                    if hasattr(config, key):
                        setattr(config, key, val)
                if config.debug and config.active_profile:
                    ASCIIColors.info(
                        f"[CLI] Restored lollms-code last-used LLM profile from config.json: "
                        f"'{config.active_profile}' (overrides the global wizard default when still valid)."
                    )
            except (OSError, json.JSONDecodeError) as e:
                if config.debug:
                    ASCIIColors.warning(f"Failed to read config file: {e}")

        # 2. Extract profiles from environment & config files
        #
        # 🎯 Delegate path resolution to the SAME canonical loader that the
        # wizard (`run_wizard_and_save`) and the runtime `LollmsClient`
        # (`get_client_from_env`) use: `_load_existing_env_to_map`. This honors
        # `$LOLLMS_CONFIG_FILE`, the project-local `./.lollms_code/config.yaml`,
        # and `LOLLMS_PROJECT_CONFIG`.
        #
        # The previous implementation hardcoded `~/.lollms_client/config.yaml`,
        # which diverges from the file the wizard actually writes to
        # (`~/.lollms/config.yaml`). The result was an empty profile registry,
        # silently falling back to `ollama`/`default`.
        from lollms_client.lollms_config_cli_env import (
            load_env_file,
            load_yaml_file,
            load_json_file,
            _descend_into_entry,
            _flatten_dict_to_env,
            _extract_bindings_from_env,
            _extract_profiles_from_env,
            _load_existing_env_to_map,
        )

        resolved_env = dict(os.environ)

        explicit_config = getattr(cli_args, "config_path", None)
        config_sources: list[Path] = []

        if explicit_config:
            p = Path(explicit_config).expanduser()
            if not p.exists():
                raise FileNotFoundError(
                    f"Configuration file not found: {p}. "
                    "Use --config with an existing .env, .json, or .yaml file."
                )
            config_sources.append(p)
            try:
                if p.suffix == ".env":
                    resolved_env.update(load_env_file(p))
                elif p.suffix == ".json":
                    data = _descend_into_entry(load_json_file(p), None)
                    resolved_env.update(_flatten_dict_to_env(data))
                elif p.suffix in (".yaml", ".yml"):
                    resolved_env.update(_flatten_dict_to_env(load_yaml_file(p)))
            except (OSError, ValueError) as e:
                if config.debug:
                    ASCIIColors.warning(f"Failed to parse explicit configuration source {p}: {e}")
        else:
            # Canonical layered resolution (global + project-local), identical
            # to what `get_client_from_env` mounts at runtime.
            canonical_map = _load_existing_env_to_map()
            resolved_env.update(canonical_map)

            # Populate config_sources purely for diagnostic logging.
            try:
                from lollms_client.lollms_config_cli_env import (
                    _get_default_config_file,
                    _get_project_config_file,
                )
                default_cfg = _get_default_config_file()
                project_cfg = _get_project_config_file()
                if default_cfg.exists():
                    config_sources.append(default_cfg)
                if project_cfg.exists():
                    config_sources.append(project_cfg)
            except Exception:
                pass

        # Extract profiles across all modalities
        _ssl_debug = os.getenv("LOLLMS_DEBUG_SSL", "").lower() in ("1", "true", "yes")
        for modality in ("llm", "tti", "tts", "stt", "ttv", "ttm", "connection", "rag"):
            prefix = modality.upper()
            bindings = _extract_bindings_from_env(prefix, resolved_env)
            profiles = _extract_profiles_from_env(prefix, bindings, resolved_env)
            if _ssl_debug and modality == "llm":
                ssl_keys = {k: v for k, v in resolved_env.items() if "VERIFY_SSL" in k.upper() or (k.upper().startswith("LLM_BINDINGS_") and k.upper().endswith("_HOST_ADDRESS"))}
                ASCIIColors.yellow(f"[Config.load][SSL-DEBUG] raw LLM SSL/host keys in resolved_env: {ssl_keys}")
                ASCIIColors.yellow(f"[Config.load][SSL-DEBUG] extracted llm_binding_profiles: {bindings}")
                ASCIIColors.yellow(f"[Config.load][SSL-DEBUG] extracted llm_model_profiles: {profiles}")
            setattr(config, f"{modality}_binding_profiles", bindings)
            setattr(config, f"{modality}_model_profiles", profiles)

        # 3. Handle CLI argument overrides.
        #    `--llm-profile` is an EXPLICIT per-invocation selection: it wins
        #    over the persisted last-used pointer for this session AND becomes
        #    the new last-used on exit (because `main()` calls `config.save()`),
        #    matching the "last used model persists across sessions" contract.
        #    Only `/switch_model` and this flag ever move the pointer — never the
        #    global wizard default, which other apps rely on.
        explicit_profile = (
            getattr(cli_args, "llm_profile", None)
            or getattr(cli_args, "profile", None)
        )
        if explicit_profile:
            selected_alias = str(explicit_profile).strip()
            if selected_alias and selected_alias not in config.llm_model_profiles:
                # Case-insensitive fallback so `--llm-profile MY_MODEL` works.
                lowered = selected_alias.lower()
                for known in config.llm_model_profiles:
                    if known.lower() == lowered:
                        selected_alias = known
                        break
            if selected_alias in config.llm_model_profiles:
                config.active_profile = selected_alias
                if config.debug:
                    ASCIIColors.info(
                        f"[CLI] --llm-profile override: activating '{selected_alias}' for this session."
                    )
            else:
                ASCIIColors.warning(
                    f"[CLI] --llm-profile '{explicit_profile}' is not a configured profile. "
                    f"Available: {list(config.llm_model_profiles.keys())}"
                )

        # Apply specific CLI overrides to the active profile
        if cli_args.llm_binding or cli_args.model or cli_args.host or cli_args.api_key or cli_args.context_size:
            # Locate active binding & model profile to update or create
            curr_alias = config.active_profile_alias
            if curr_alias not in config.llm_model_profiles:
                config.llm_binding_profiles["default"] = {
                    "binding_name": cli_args.llm_binding or "ollama",
                    "binding_config": {
                        "host_address": cli_args.host or "http://localhost:11434",
                        "service_key": cli_args.api_key or "",
                        "verify_ssl_certificate": False,
                    },
                    "is_default": True
                }
                config.llm_model_profiles["default"] = {
                    "binding_profile_name": "default",
                    "model_name": cli_args.model or "qwen3:32b",
                    "is_default": True,
                    "forced_context_size": cli_args.context_size or 8192
                }
            else:
                m_prof = config.llm_model_profiles[curr_alias]
                b_alias = m_prof.get("binding_profile_name") or m_prof.get("binding_alias") or "default"
                if b_alias not in config.llm_binding_profiles:
                    config.llm_binding_profiles[b_alias] = {
                        "binding_name": cli_args.llm_binding or "ollama",
                        "binding_config": {},
                        "is_default": True
                    }
                b_prof = config.llm_binding_profiles[b_alias]

                if cli_args.llm_binding:
                    b_prof["binding_name"] = cli_args.llm_binding
                if cli_args.model:
                    m_prof["model_name"] = cli_args.model
                if cli_args.host:
                    b_prof.setdefault("binding_config", {})["host_address"] = cli_args.host
                if cli_args.api_key:
                    b_prof.setdefault("binding_config", {})["service_key"] = cli_args.api_key
                if cli_args.context_size:
                    m_prof["forced_context_size"] = cli_args.context_size

        # Fallback: only scaffold what is genuinely missing, never overwrite extracted data
        if os.getenv("LLM_CONFIG_DEBUG", "").lower() in ("1", "true", "yes"):
            ASCIIColors.yellow(f"[Config.load][DEBUG] config sources: {[str(s) for s in config_sources]}")
            for modality in ("llm", "tti", "tts", "stt", "ttv", "ttm"):
                ASCIIColors.yellow(
                    f"[Config.load][DEBUG] {modality}: bindings={list(getattr(config, f'{modality}_binding_profiles').keys())} "
                    f"models={list(getattr(config, f'{modality}_model_profiles').keys())}"
                )

        if not config.llm_binding_profiles:
            if config.debug:
                ASCIIColors.warning(
                    "[Config.load] No LLM bindings resolved from configuration files. "
                    "Scaffolding fallback 'ollama' binding — check ~/.lollms_client/config.yaml."
                )
            config.llm_binding_profiles["default"] = {
                "binding_name": "ollama",
                "binding_config": {"host_address": "http://localhost:11434"},
                "is_default": True
            }
        if not config.llm_model_profiles:
            if config.debug:
                ASCIIColors.warning(
                    "[Config.load] No LLM model profiles resolved from configuration files. "
                    "Scaffolding fallback profile — check ~/.lollms_client/config.yaml."
                )
            fallback_binding_alias = next(iter(config.llm_binding_profiles))
            config.llm_model_profiles["default"] = {
                "binding_profile_name": fallback_binding_alias,
                "binding_alias": fallback_binding_alias,
                "is_default": True,
                "forced_context_size": 8192
            }

        if getattr(cli_args, "auto_approve_python", False):
            config.auto_approve_python = True

        if cli_args.workspace:
            config.workspace_path = str(Path(cli_args.workspace).resolve())
        else:
            config.workspace_path = str(Path.cwd().resolve())

        if cli_args.max_steps:
            config.max_reasoning_steps = cli_args.max_steps
        if cli_args.temperature is not None:
            config.temperature = cli_args.temperature
        if cli_args.max_tokens:
            config.max_tokens_per_turn = cli_args.max_tokens

        if getattr(cli_args, "reasoning_effort", None):
            config.reasoning_effort = cli_args.reasoning_effort
        elif getattr(cli_args, "effort", None):
            config.reasoning_effort = cli_args.effort
        if getattr(cli_args, "dynamic_effort", False):
            config.dynamic_effort = True
        if cli_args.debug is not None:
            config.debug = cli_args.debug
        else:
            config.debug = False
        if cli_args.enable_model_switching:
            config.enable_model_switching = True
        if cli_args.no_shell_execution:
            config.enable_shell_execution = False
        if getattr(cli_args, "allow_computer_use", False):
            config.allow_computer_use = True
        if cli_args.shell_autonomy:
            config.shell_autonomy_level = cli_args.shell_autonomy
        if getattr(cli_args, "shell_kind", None):
            config.shell_kind = cli_args.shell_kind
        if cli_args.no_sub_agents:
            config.enable_sub_agents = False
        if cli_args.no_memory:
            config.enable_memory = False
        if cli_args.skills_dir:
            config.skills_dir = str(Path(cli_args.skills_dir).resolve())
        if cli_args.handbag_path:
            config.handbag_path = str(Path(cli_args.handbag_path).resolve())
        if getattr(cli_args, "attach_files", None):
            config.attach_files = list(cli_args.attach_files)
        if getattr(cli_args, "attach_texts", None):
            config.attach_texts = list(cli_args.attach_texts)

        # ── Multi-Agent Collaboration: single-agent is the DEFAULT ──────────
        # The dataclass default is False; a persisted config.json may still
        # carry `enable_multi_agent_mode: true` from an earlier session, so the
        # CLI exposes an explicit opt-in/out and an env kill-switch.
        _ma_override = getattr(cli_args, "multi_agent", None)
        if _ma_override is not None:
            config.enable_multi_agent_mode = bool(_ma_override)
        elif str(os.environ.get("LOLLMS_CODE_SINGLE_AGENT", "")).strip().lower() in ("1", "true", "yes", "on"):
            config.enable_multi_agent_mode = False
        return config

    def save(self):
        APP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        PROFILE_KEYS = (
            "llm_binding_profiles", "llm_model_profiles",
            "tti_binding_profiles", "tti_model_profiles",
            "tts_binding_profiles", "tts_model_profiles",
            "stt_binding_profiles", "stt_model_profiles",
            "ttv_binding_profiles", "ttv_model_profiles",
            "ttm_binding_profiles", "ttm_model_profiles",
        )
        data = {
            k: v for k, v in self.__dict__.items()
            if not k.startswith("_")
            and k not in PROFILE_KEYS
            and k not in ("workspace_path", "wizard_completed", "voice_mode")
        }
        try:
            APP_CONFIG_FILE.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        except OSError as e:
            ASCIIColors.warning(f"Failed to save config: {e}")


    def _resolve_env_map(self, config_path: str | None = None) -> dict[str, str]:
        """Reads ALL universal configuration sources into one flattened env map.

        Delegates to `lollms_config_cli_env._load_existing_env_to_map`, the
        canonical resolver used by the wizard and by `get_client_from_env`. This
        honors `$LOLLMS_CONFIG_FILE`, the project-local `./.lollms_code/config.yaml`,
        and `LOLLMS_PROJECT_CONFIG` — ensuring `is_configured()`,
        `_resolve_modality_from_env()`, and `CodeAgentConfig.load()` all see the
        exact same files the wizard persists to.

        An explicit `config_path` still wins for that specific invocation.
        """
        from lollms_client.lollms_config_cli_env import (
            load_env_file,
            load_yaml_file,
            _flatten_dict_to_env,
            _load_existing_env_to_map,
        )

        if config_path:
            p = Path(config_path).expanduser()
            env_data: dict[str, str] = {}
            if p.exists():
                try:
                    if p.suffix in (".yaml", ".yml"):
                        env_data.update(_flatten_dict_to_env(load_yaml_file(p)))
                    else:
                        env_data.update(load_env_file(p))
                except (OSError, ValueError) as e:
                    ASCIIColors.warning(f"Failed to read configuration source {p}: {e}")
            return env_data

        return _load_existing_env_to_map()

    def _has_modality_configured(self, env_data: dict[str, str], modality: str) -> bool:
        """Checks if at least one binding and one profile exist for the given modality (e.g., 'llm', 'tti')."""
        mod_upper = modality.upper()
        has_binding = any(k.upper().startswith(f"{mod_upper}_BINDINGS_") and k.upper().endswith("_BINDING_NAME") and v for k, v in env_data.items())
        has_profile = any(k.upper().startswith(f"{mod_upper}_PROFILES_") and k.upper().endswith("_BINDING_ALIAS") and v for k, v in env_data.items())
        return has_binding and has_profile

    def is_configured(self, require_llm: bool = True, require_tti: bool = False, require_tts: bool = False, require_stt: bool = False, require_ttm: bool = False, require_ttv: bool = False) -> bool:
        """Validates configuration based on required modalities using the Two-Tier Profile System."""
        env_data = self._resolve_env_map()

        required_modalities = {
            "llm": require_llm,
            "tti": require_tti,
            "tts": require_tts,
            "stt": require_stt,
            "ttm": require_ttm,
            "ttv": require_ttv
        }

        for modality, required in required_modalities.items():
            if required and not self._has_modality_configured(env_data, modality):
                return False

        return True
    

def _resolve_modality_from_env(modality: str) -> dict[str, Any] | None:
    """
    Resolves a modality (tti, tts, stt, etc.) binding+profile from:
    1. ~/.lollms-client/.env
    2. ~/.lollms_client/.env
    3. ~/.lollms_client/config.yaml
    Accepts keys configured under either the Binding or Profile layer.
    """
    prefix = modality.upper()

    config_obj = CodeAgentConfig()
    env_map: dict[str, str] = config_obj._resolve_env_map()

    default_alias = None
    for k, v in env_map.items():
        if k.startswith(f"{prefix}_PROFILES_") and k.endswith("_IS_DEFAULT") and v.lower() in ("true", "1", "yes"):
            default_alias = k[len(f"{prefix}_PROFILES_"):-len("_IS_DEFAULT")]
            break

    if not default_alias:
        profile_aliases = [k[len(f"{prefix}_PROFILES_"):-len("_BINDING_ALIAS")] for k in env_map if k.startswith(f"{prefix}_PROFILES_") and k.endswith("_BINDING_ALIAS")]
        if profile_aliases:
            default_alias = profile_aliases[0]

    if default_alias:
        binding_alias = env_map.get(f"{prefix}_PROFILES_{default_alias}_BINDING_ALIAS", default_alias)
        binding_name = env_map.get(f"{prefix}_BINDINGS_{binding_alias}_BINDING_NAME") or env_map.get(f"{prefix}_PROFILES_{default_alias}_BINDING_NAME")
        if binding_name:
            service_key = (
                env_map.get(f"{prefix}_BINDINGS_{binding_alias}_SERVICE_KEY")
                or env_map.get(f"{prefix}_BINDINGS_{binding_alias}_API_KEY")
                or env_map.get(f"{prefix}_PROFILES_{default_alias}_SERVICE_KEY")
                or env_map.get(f"{prefix}_PROFILES_{default_alias}_API_KEY")
                or env_map.get(f"{prefix}_SERVICE_KEY")
                or env_map.get(f"{prefix}_API_KEY")
                or ""
            )

            host_addr = (
                env_map.get(f"{prefix}_BINDINGS_{binding_alias}_HOST_ADDRESS")
                or env_map.get(f"{prefix}_PROFILES_{default_alias}_HOST_ADDRESS")
                or env_map.get(f"{prefix}_HOST_ADDRESS")
                or "http://localhost:9642"
            )

            return {
                "binding_name": binding_name,
                "model_name": env_map.get(f"{prefix}_PROFILES_{default_alias}_MODEL_NAME", ""),
                "host_address": host_addr,
                "api_key": service_key,
                "verify_ssl": env_map.get(f"{prefix}_BINDINGS_{binding_alias}_VERIFY_SSL_CERTIFICATE", "false").lower() in ("true", "1", "yes"),
            }

    return None


def _resolve_modality_from_config(config: CodeAgentConfig, modality: str) -> dict[str, Any] | None:
    """
    Resolves a modality (tti, tts, stt, etc.) binding+profile from the already-loaded
    CodeAgentConfig two-tier profile registries.
    Accepts keys configured under either the Binding or Profile layer.
    """
    binding_profiles = getattr(config, f"{modality}_binding_profiles", {})
    model_profiles = getattr(config, f"{modality}_model_profiles", {})

    if not binding_profiles and not model_profiles:
        return None

    default_model_alias = None
    for alias, prof in model_profiles.items():
        if prof.get("is_default"):
            default_model_alias = alias
            break

    if not default_model_alias:
        default_model_alias = next(iter(model_profiles), None)

    model_profile = model_profiles.get(default_model_alias, {}) if default_model_alias else {}
    binding_alias = model_profile.get("binding_profile_name") or model_profile.get("binding_alias") or default_model_alias or "master"

    binding_profile = binding_profiles.get(binding_alias, {})
    binding_name = binding_profile.get("binding_name") or model_profile.get("binding_name")
    if not binding_name:
        return None

    b_cfg = binding_profile.get("binding_config", {})
    m_cfg = model_profile.get("binding_config", {})

    service_key = (
        b_cfg.get("service_key")
        or b_cfg.get("api_key")
        or m_cfg.get("service_key")
        or m_cfg.get("api_key")
        or model_profile.get("service_key")
        or model_profile.get("api_key")
        or ""
    )

    host_address = (
        b_cfg.get("host_address")
        or m_cfg.get("host_address")
        or model_profile.get("host_address")
        or "http://localhost:9642"
    )

    # Per-profile voice selection (audio_cpp / TTS bindings declare a `voice_id`
    # or `voice` model_input_parameter). It is stored in the profile's
    # ``binding_config`` (or, for some legacy shapes, at the profile top level).
    # Forward it so the mounted TTS binding is initialized with the selected
    # voice — otherwise voice mode falls back to the binding default.
    voice = None
    for _src in (m_cfg, model_profile):
        if not isinstance(_src, dict):
            continue
        for _k in ("voice_id", "voice", "voice_name"):
            _v = _src.get(_k)
            if isinstance(_v, str) and _v.strip():
                voice = _v.strip()
                break
        if voice:
            break

    resolved: dict[str, Any] = {
        "binding_name": binding_name,
        "model_name": model_profile.get("model_name", ""),
        "host_address": host_address,
        "api_key": service_key,
        "verify_ssl": b_cfg.get("verify_ssl_certificate", False) or m_cfg.get("verify_ssl_certificate", False),
    }
    if voice:
        resolved["voice_id"] = voice
    return resolved


def make_cli_confirm_handler(config: CodeAgentConfig) -> Callable:
    """Creates a terminal confirmation callback for LCP tool execution in safe mode."""
    def _handler(*args, **kwargs) -> tuple[str, str]:
        if getattr(config, "auto_approve_python", False):
            return "allow", ""

        source = ""
        script_label = "script.py"
        argv = None

        if len(args) == 1 and isinstance(args[0], dict):
            req = args[0]
            source = req.get("source") or req.get("content") or ""
            script_label = req.get("script_label") or req.get("label") or "script.py"
            argv = req.get("argv") or req.get("metadata", {}).get("argv")
        elif len(args) >= 2:
            source = str(args[0])
            script_label = str(args[1])
            if len(args) > 2:
                argv = args[2]
        elif kwargs:
            source = kwargs.get("source") or kwargs.get("content") or ""
            script_label = kwargs.get("script_label") or kwargs.get("label") or "script.py"
            argv = kwargs.get("argv")

        # If the environment is non-interactive (no TTY / no user interaction), assume refusal and don't block
        if not sys.stdin or not hasattr(sys.stdin, "isatty") or not sys.stdin.isatty():
            return "reject", "Non-interactive environment: user interaction is unavailable, assuming refusal in safe mode."

        source_lines = source.splitlines()
        total_lines = len(source_lines)
        max_preview = 25

        preview_lines = []
        for i, line in enumerate(source_lines[:max_preview], 1):
            preview_lines.append(f"[dim]{i:3d} |[/dim] {line}")
        if total_lines > max_preview:
            preview_lines.append(f"[dim]    ... [{total_lines - max_preview} more lines — enter 'v' to view all][/dim]")

        panel_parts = [
            f"[bold cyan]Script / Target:[/bold cyan] [yellow]{script_label}[/yellow]",
            f"[bold cyan]Autonomy Mode:[/bold cyan] [green]SAFE[/green] (Protected Sandbox)",
        ]
        if argv and len(argv) > 1:
            panel_parts.append(f"[bold cyan]Arguments:[/bold cyan] {argv[1:]}")

        panel_parts.append(f"\n[bold cyan]Code Preview ({total_lines} lines):[/bold cyan]")
        panel_parts.extend(preview_lines)
        panel_parts.append(
            "\n[bold yellow]⚠️  The LLM agent wants to execute this code in your workspace.[/bold yellow]"
        )

        ASCIIColors.panel(
            "\n".join(panel_parts),
            title="[bold yellow]🛡️ Execution Authorization (Safe Mode)[/bold yellow]",
            border_style="yellow"
        )

        while True:
            try:
                choice = input("  Authorize execution? [y]es / [n]o / [a]lways for session / [v]iew full code (default: y): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return "reject", "Execution cancelled by user."

            if choice in ("", "y", "yes"):
                return "allow", ""
            elif choice in ("a", "always"):
                config.auto_approve_python = True
                ASCIIColors.success("[CLI] 🔓 Auto-approval enabled for this session.")
                return "always", ""
            elif choice in ("n", "no"):
                try:
                    reason = input("  Reason / feedback for the LLM (optional, press Enter to skip): ").strip()
                except (EOFError, KeyboardInterrupt):
                    reason = ""
                return "reject", reason or "User declined execution."
            elif choice in ("v", "view"):
                print("\n" + "=" * 80)
                print(f"📄 FULL SOURCE CODE: {script_label} ({total_lines} lines)")
                print("=" * 80)
                for i, line in enumerate(source_lines, 1):
                    print(f"{i:4d} | {line}")
                print("=" * 80 + "\n")
            else:
                ASCIIColors.yellow("  Invalid choice. Please enter 'y', 'n', 'a', or 'v'.")

    return _handler


def cli_user_interaction_handler(request: Optional[dict]) -> Optional[str]:
    """Terminal user-interaction callback for LCP tools (text, secret, select)."""
    if not isinstance(request, dict):
        return None

    kind = request.get("type", "text")
    title = request.get("title", "Input required")
    prompt = request.get("prompt", "")
    options = [str(o) for o in request.get("options", [])]
    default = request.get("default")

    if not sys.stdin or not hasattr(sys.stdin, "isatty") or not sys.stdin.isatty():
        return default if kind != "secret" else None

    panel_body = prompt or "(no prompt provided)"
    if default:
        panel_body += f"\n[dim]Default: {default}[/dim]"
    ASCIIColors.panel(panel_body, title=f"[bold cyan]🙋 {title}[/bold cyan]", border_style="cyan")

    try:
        if kind == "select" and options:
            for i, opt in enumerate(options, start=1):
                ASCIIColors.rich_print(f"  [cyan]{i}.[/cyan] {opt}")
            while True:
                raw = input("  Choice> ").strip()
                if raw.isdigit() and 1 <= int(raw) <= len(options):
                    return options[int(raw) - 1]
                if raw in options:
                    return raw
                ASCIIColors.yellow("  Invalid selection.")

        if kind == "secret":
            import getpass
            value = getpass.getpass("  Secret> ")
        else:
            value = input("  > ")

        value = value.strip()
        if value:
            return value
        return default if kind != "secret" else None
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def create_client(config: CodeAgentConfig) -> LollmsClient:
    """Creates a LollmsClient instance from the CodeAgentConfig using the Two-Tier Profile System."""

    active_model_alias = config.active_profile_alias
    active_model_profile = config.llm_model_profiles.get(active_model_alias, {})

    binding_alias = active_model_profile.get("binding_profile_name") or active_model_profile.get("binding_alias")
    if not binding_alias or binding_alias not in config.llm_binding_profiles:
        for prof in config.llm_model_profiles.values():
            if prof.get("is_default"):
                binding_alias = prof.get("binding_profile_name") or prof.get("binding_alias")
                break

    if not binding_alias or binding_alias not in config.llm_binding_profiles:
        if config.llm_binding_profiles:
            binding_alias = next(iter(config.llm_binding_profiles))

    binding_profile = config.llm_binding_profiles.get(binding_alias, {}) if binding_alias else {}
    binding_config = binding_profile.get("binding_config", {}).copy()

    active_model_name = active_model_profile.get("model_name") or config.active_model_name
    active_binding_name = binding_profile.get("binding_name") or config.active_binding_name

    llm_config: dict[str, Any] = {
        "model_name": active_model_name,
        "host_address": binding_config.get("host_address", "http://localhost:11434"),
        "verify_ssl_certificate": binding_config.get("verify_ssl_certificate", False),
    }

    if binding_config.get("service_key"):
        llm_config["service_key"] = binding_config["service_key"]

    if active_binding_name == "llama_cpp_server":
        if active_model_profile.get("forced_context_size"):
            llm_config["ctx_size"] = active_model_profile["forced_context_size"]
        if binding_config.get("n_gpu_layers"):
            llm_config["n_gpu_layers"] = binding_config["n_gpu_layers"]
        if binding_config.get("models_path"):
            llm_config["models_path"] = binding_config["models_path"]
        if binding_config.get("binaries_path"):
            llm_config["binaries_path"] = binding_config["binaries_path"]

    import lollms_client
    package_root = Path(lollms_client.__file__).resolve().parent
    default_tools_path = package_root / "tools_bindings" / "lcp" / "default_tools"

    tools_folders = [str(default_tools_path)] if default_tools_path.exists() else []

    # ── Zoo & Custom Tools Directories (Global & Project Scope) ──
    global_tools_dir = APP_CONFIG_DIR / "tools"
    if global_tools_dir.exists():
        tools_folders.append(str(global_tools_dir.resolve()))

    ws_tools_dir = Path(config.workspace_path) / ".lollms/lollms_code" / "tools"
    if ws_tools_dir.exists():
        tools_folders.append(str(ws_tools_dir.resolve()))

    cli_confirm_handler = make_cli_confirm_handler(config)
    lollms_system_dir = (Path.home() / ".lollms_client").resolve()
    lollms_system_dir.mkdir(parents=True, exist_ok=True)

    host_tool_configs = {
        "system_shell": {
            "autonomy_level": config.shell_autonomy_level,
            "shell": getattr(config, "shell_kind", "auto"),
            "confirm_handler": cli_confirm_handler
        },
        "execute_python": {
            "autonomy_level": config.shell_autonomy_level,
            "auto_approve": getattr(config, "auto_approve_python", False),
            "confirm_handler": cli_confirm_handler
        }
    }
    client_kwargs = {
        "tools_binding_name": "lcp",
        "tools_binding_config": {
            "tools_folders": tools_folders,
            "host_tool_configs": host_tool_configs,
            "enable_auto_model_selection": config.enable_auto_model_selection,
            "enable_auto_personality_select": config.enable_auto_personality_select,
            "confirm_handler": cli_confirm_handler,
            "user_interaction_handler": cli_user_interaction_handler,
            "system_dir": str(lollms_system_dir),
            "cwd": str(lollms_system_dir)
        },
        "system_dir": str(lollms_system_dir),
        "debug": config.debug,
    }

    if config.llm_binding_profiles and config.llm_model_profiles:
        client_kwargs["llm_binding_profiles"] = config.llm_binding_profiles
        client_kwargs["llm_model_profiles"] = config.llm_model_profiles
    else:
        client_kwargs["llm_binding_name"] = active_binding_name
        client_kwargs["llm_binding_config"] = llm_config

    for modality in ("tti", "tts", "stt"):
        try:
            resolved = _resolve_modality_from_config(config, modality)
            if not resolved:
                resolved = _resolve_modality_from_env(modality)

            if resolved:
                modality_config: dict[str, Any] = {
                    "host_address": resolved["host_address"],
                    "model_name": resolved["model_name"],
                    "verify_ssl_certificate": resolved["verify_ssl"],
                    "system_dir": str(lollms_system_dir),
                    "cwd": str(lollms_system_dir),
                }
                if resolved["api_key"]:
                    modality_config["service_key"] = resolved["api_key"]
                if resolved.get("voice_id"):
                    modality_config["voice_id"] = resolved["voice_id"]
                client_kwargs[f"{modality}_binding_name"] = resolved["binding_name"]
                client_kwargs[f"{modality}_binding_config"] = modality_config
                modality_label = {"tti": "Image Generation", "tts": "Speech Synthesis", "stt": "Transcription"}[modality]
                ASCIIColors.success(f"[CLI] ✅ {modality.upper()} Binding '{resolved['binding_name']}' mounted for {modality_label}.")
            elif modality == "tti":
                ASCIIColors.info("[CLI] No TTI binding configured. Image generation tools will not be available.")
        except (KeyError, ValueError, OSError) as e:
            ASCIIColors.warning(f"[CLI] Failed to configure {modality.upper()} binding: {e}")

    client = LollmsClient(**client_kwargs)

    # ⚡ Enable fast token estimation (heuristic, no server round-trips)
    client.enable_fast_token_estimate()
    if client.use_fast_token_estimate:
        ASCIIColors.success(
            "[CLI] ⚡ Fast token estimation active "
            f"(coefficient: {client._fast_token_coefficient})."
        )

    if config.enable_shell_execution and client.tools:
        try:
            if hasattr(client.tools, 'mount_tool_library_if_absent'):
                client.tools.mount_tool_library_if_absent('system_shell')
            else:
                client.tools.mount_tool_library('system_shell')
            if config.debug:
                ASCIIColors.success("[CLI] ✅ System Shell library mounted.")
        except (AttributeError, OSError, RuntimeError) as e:
            if config.debug:
                ASCIIColors.warning(f"Failed to pre-mount system_shell library: {e}")

    if client.tools:
        try:
            if hasattr(client.tools, 'set_confirm_handler'):
                client.tools.set_confirm_handler(cli_confirm_handler)
            if hasattr(client.tools, 'mount_tool_library_if_absent'):
                client.tools.mount_tool_library_if_absent('execute_python')
            else:
                client.tools.mount_tool_library('execute_python')
            if config.debug:
                ASCIIColors.success("[CLI] ✅ Execute Python library mounted.")
        except (AttributeError, OSError, RuntimeError) as e:
            if config.debug:
                ASCIIColors.warning(f"Failed to pre-mount execute_python library: {e}")

    if client.tools:
        try:
            if hasattr(client.tools, 'mount_tool_library_if_absent'):
                client.tools.mount_tool_library_if_absent('git_manager')
            else:
                client.tools.mount_tool_library('git_manager')
            if config.debug:
                ASCIIColors.success("[CLI] ✅ Git Manager library mounted.")
        except (AttributeError, OSError, RuntimeError) as e:
            if config.debug:
                ASCIIColors.warning(f"Failed to pre-mount git_manager library: {e}")

    if client.tools:
        try:
            if config.enable_auto_model_selection:
                if hasattr(client.tools, 'mount_tool_library_if_absent'):
                    client.tools.mount_tool_library_if_absent('models_tools')
                else:
                    client.tools.mount_tool_library('models_tools')
                ASCIIColors.success(
                    "[CLI] ✅ Models Switcher (models_tools) active: model listing, "
                    "switching, and child-agent tools are directly available."
                )
            else:
                ASCIIColors.info(
                    "[CLI] Models Switcher (models_tools) disabled "
                    "(enable_auto_model_selection=False)."
                )
        except (AttributeError, OSError, RuntimeError) as e:
            ASCIIColors.warning(f"Failed to pre-mount models_tools library: {e}")

    if client.tools and getattr(config, "enable_auto_personality_select", False):
        try:
            if hasattr(client.tools, 'mount_tool_library_if_absent'):
                client.tools.mount_tool_library_if_absent('personality_tools')
            else:
                client.tools.mount_tool_library('personality_tools')
            ASCIIColors.success(
                "[CLI] ✅ Personality Selector (personality_tools) active: the agent "
                "can list and switch to a more suitable personality."
            )
        except (AttributeError, OSError, RuntimeError) as e:
            ASCIIColors.warning(f"Failed to pre-mount personality_tools library: {e}")

    return client


def ensure_handbag_structure(config: CodeAgentConfig):
    """Ensures that the handbag directory exists. Only writes default coder SOUL.md if using default handbag."""
    handbag_path = Path(config.handbag_path).resolve()
    default_handbag_path = (APP_DEFAULT_HANDBAG_DIR / "default_coder").resolve()
    is_default = (handbag_path == default_handbag_path)

    handbag_path.mkdir(parents=True, exist_ok=True)
    soul_path = handbag_path / "SOUL.md"

    if is_default:
        metadata = {
            "name": "lollms_code",
            "author": "ParisNeo",
            "category": "software_engineering",
            "description": "An elite autonomous software engineering agent that writes, tests, and fixes code iteratively.",
        }
        yaml_lines = [f"{k}: {v}" for k, v in metadata.items()]
        soul_content = f"---\n{chr(10).join(yaml_lines)}\n---\n\n{CODING_SYSTEM_PROMPT}"

        if not soul_path.exists() or soul_path.read_text(encoding="utf-8") != soul_content:
            soul_path.write_text(soul_content, encoding="utf-8")
            ASCIIColors.info("[CLI] Default SOUL.md updated to latest system prompt standard.")
    else:
        if not soul_path.exists():
            ASCIIColors.warning(f"[CLI] Custom handbag at {handbag_path} does not contain SOUL.md. Creating a baseline SOUL.md.")
            name = handbag_path.name.replace("_", " ").title()
            template_content = f"""---
name: "{name}"
author: "User"
category: "custom"
description: "Custom personality for {name}."
---

You are {name}, a specialized engineering agent.
"""
            soul_path.write_text(template_content, encoding="utf-8")
        else:
            ASCIIColors.info(f"[CLI] Using custom handbag personality from: {soul_path}")

    (handbag_path / "coworkers").mkdir(exist_ok=True)
    (handbag_path / "tools").mkdir(exist_ok=True)
    hb_skills_dir = handbag_path / "skills"
    hb_skills_dir.mkdir(exist_ok=True)
    (handbag_path / "memory").mkdir(exist_ok=True)
    (handbag_path / "workspace").mkdir(exist_ok=True)

    # Seed modular skills into the handbag if missing
    project_skills_root = PROJECT_ROOT / "skills"
    if project_skills_root.exists():
        for skill_dir in project_skills_root.iterdir():
            if skill_dir.is_dir() and (skill_dir / "SKILL.md").exists():
                dest_dir = hb_skills_dir / skill_dir.name
                dest_dir.mkdir(exist_ok=True)
                dest_skill = dest_dir / "SKILL.md"
                if not dest_skill.exists():
                    try:
                        dest_skill.write_text((skill_dir / "SKILL.md").read_text(encoding="utf-8"), encoding="utf-8")
                    except Exception:
                        pass


def ensure_sandbox_structure(config: CodeAgentConfig):
    """Ensures the .lollms_code sandbox exists and cleans transient scripts."""
    sandbox_dir = Path(config.workspace_path) / ".lollms/lollms_code"
    scripts_dir = sandbox_dir / "scripts"
    scratchpad = sandbox_dir / "scratchpad.md"
    current_plan = sandbox_dir / "CURRENT.md"
    memory_dir = sandbox_dir / "memory"
    sub_ws_dir = sandbox_dir / "sub_workspace"
    ws_tools_dir = sandbox_dir / "tools"
    ws_skills_dir = sandbox_dir / "skills"
    ws_handbags_dir = sandbox_dir / "handbags"

    sandbox_dir.mkdir(parents=True, exist_ok=True)
    memory_dir.mkdir(parents=True, exist_ok=True)
    sub_ws_dir.mkdir(parents=True, exist_ok=True)
    ws_tools_dir.mkdir(parents=True, exist_ok=True)
    ws_skills_dir.mkdir(parents=True, exist_ok=True)
    ws_handbags_dir.mkdir(parents=True, exist_ok=True)

    scripts_dir.mkdir(parents=True, exist_ok=True)

    # Scratchpad is ephemeral per session: reset on startup unless explicitly continuing
    if not getattr(config, "continue_session", False) or not scratchpad.exists():
        scratchpad.write_text("# Scratchpad\n\n(Empty - session notes only)\n", encoding="utf-8")

    if not current_plan.exists():
        current_plan.write_text("# Current Task\n\nNo active task plan defined yet. Initialize your macro steps plan here at the start of a task.\n", encoding="utf-8")

    seed_user_profile(config.workspace_path)


def build_environment_context(config: CodeAgentConfig) -> str:
    """Builds a compact dynamic system prompt block describing the execution environment."""
    is_windows = platform.system() == "Windows"
    os_name = platform.system()
    python_version = platform.python_version()
    workspace_root = Path(config.workspace_path).resolve()
    # Name the ACTIVE shell (resolved from the operator's configured shell_kind)
    # so the agent emits syntax for the shell that will really execute it.
    _sk = str(getattr(config, "shell_kind", "auto") or "auto").strip().lower()
    if _sk == "auto":
        _sk = "cmd" if is_windows else "sh"
    _shell_disp = {
        "cmd": "cmd.exe", "powershell": "powershell.exe", "pwsh": "pwsh",
        "bash": "bash", "sh": "/bin/sh",
    }.get(_sk, _sk)
    shell_cmd = _shell_disp
    path_sep = "\\" if is_windows else "/"
    _shell_rule = {
        "cmd": "cmd.exe syntax: use `dir`, `del`, `type`, `rmdir /s /q` — NOT ls/rm/cat.",
        "powershell": "PowerShell syntax: use `Get-ChildItem`, `Get-Content`, `Remove-Item`, `Test-Path`, `$env:PATH` — NOT cmd built-ins or bash.",
        "pwsh": "PowerShell 7 syntax: use `Get-ChildItem`, `Get-Content`, `Remove-Item`, `Test-Path`, `&&` chaining, `$env:PATH`.",
        "bash": "bash syntax: use `ls`, `cat`, `rm -rf`, `test -f`, `a && b`, `$VAR`.",
        "sh": "POSIX /bin/sh syntax: use `ls`, `cat`, `rm -rf`, `test -f`, `a && b`, `$VAR`.",
    }.get(_sk, "")

    git_branch_info = ""
    git_dir = workspace_root / ".git"
    if git_dir.exists():
        try:
            result = subprocess.run(
                ["git", "branch", "--show-current"],
                cwd=str(workspace_root),
                capture_output=True, text=True, encoding="utf-8", errors="ignore",
                check=False, timeout=1.5
            )
            if result.returncode == 0 and result.stdout.strip():
                git_branch_info = f" | Git Branch: `{result.stdout.strip()}`"
        except Exception:
            pass

    # Current local date/time so the model never guesses "now".
    from datetime import datetime as _datetime
    _now = _datetime.now()
    _tz = _now.astimezone().tzname() or "local"
    _date_str = _now.strftime("%Y-%m-%d")
    _time_str = _now.strftime("%H:%M:%S")
    _weekday = _now.strftime("%A")
    _date_time_info = f"{_date_str} {_time_str} ({_weekday}, {_tz})"

    try:
        import getpass as _getpass
        _user = _getpass.getuser()
    except Exception:
        _user = "unknown"
    try:
        import socket as _socket
        _host = _socket.gethostname()
    except Exception:
        _host = "unknown"

    return f"""
=== ENVIRONMENT CONTEXT ===
- Current Date/Time: {_date_time_info}
- OS: {os_name} | Python: {python_version} | Shell: `{shell_cmd}` | Separator: `{path_sep}`{git_branch_info}
- Active shell syntax: {_shell_rule}
- User: `{_user}` | Host: `{_host}` | Working Dir: `{workspace_root}`
- Execution: Use `python script.py` to run scripts. All relative paths resolve from workspace root '.'.
- Transient Scripts: Place temporary experiments in `.lollms_code{path_sep}scripts{path_sep}`.
- YOU ARE ALREADY INSIDE THIS WORKSPACE. You have direct file tools — NEVER ask the user to
  paste/upload code or to tell you what the project contains. Scout it yourself with
  `tool_list_files`, `tool_find_files`, `tool_grep_files`, `tool_read_file` / `tool_show_file`
  (and `tool_show_workspace_tree` for an overview) BEFORE answering any question about the code.
- SCOUTING IS THE DEFAULT ACTION: a vague request like "what is this code about?" or
  "explain the project" means: call `tool_show_workspace_tree(folder='', depth=2)` FIRST, then
  read `README.md` / `pyproject.toml` / the main package, then answer from what you read.
  Do NOT reply "please provide the code" — you are inside the code, go read it.
- IF A TOOL CALL FAILS (wrong parameter / bad path): read the error, fix the argument, retry.
  Never abandon scouting and ask the user because one tool call errored.
=== END ENVIRONMENT CONTEXT ===
"""

def _ensure_active_profile_mounted(config: CodeAgentConfig, client: LollmsClient) -> None:
    """Aligns the runtime with the *resolved active* profile before the session begins.

    Two-layer selection model recap:

      * Layer 1 — GLOBAL default  : profile flagged ``is_default`` in the
                                     canonical wizard config (shared by all
                                     lollms apps). ``LollmsClient`` mounts this
                                     one at construction time.
      * Layer 2 — lollms-code last-used : ``config.active_profile`` in
                                     ``~/.lollms/lollms_code/config.json``.
                                     ``config.active_profile_alias`` resolves
                                     Layer 2 over Layer 1.

    ``create_client()`` passes the full two-tier registry to ``LollmsClient``,
    which (correctly) mounts the global-default profile at construction time.
    But when a lollms-code last-used override exists AND differs from the
    global default, the runtime ends up mounting the WRONG model for this
    session — visible as ``Model: X (⚠ mounted ≠ profile 'Y')`` in the header.

    This helper performs the missing alignment step: when the mounted model
    does not match the resolved active profile, it explicitly calls
    ``client.switch_model(active_alias)`` so the header, the personality, and
    every subsequent turn run on the model the user last selected. If the
    switch cannot succeed (e.g. binding server unreachable), it leaves the
    client untouched and emits a single actionable warning — never blocks the
    session.

    Called from ``main()`` *after* ``create_client()`` and *before*
    ``create_coding_personality()`` so the welcome HUD reflects reality.
    """
    try:
        mounted_before = getattr(getattr(client, "llm", None), "model_name", None) or ""
    except Exception:
        mounted_before = ""

    expected_alias = config.active_profile_alias
    expected_model = config.active_model_name or ""

    # Fast path: already mounted on the profile the resolver picked.
    if not expected_model or not mounted_before or mounted_before == expected_model:
        return

    # Is the active alias even a configured profile the client can switch into?
    if expected_alias not in config.llm_model_profiles:
        # Resolver already fell back to the global default — nothing to switch.
        return

    switch_fn = getattr(client, "switch_model", None)
    if not callable(switch_fn):
        # Some bindings/paths don't expose switch_model; surface it once.
        ASCIIColors.warning(
            f"[CLI] ⚠️  Session expected model '{expected_model}' "
            f"(profile '{expected_alias}') but mounted '{mounted_before}'. "
            f"This client does not expose switch_model(); continuing on the "
            f"mounted model."
        )
        return

    is_override = (
        config.active_profile
        and config.active_profile in config.llm_model_profiles
    )
    origin = "last-used override" if is_override else "resolved profile"
    ASCIIColors.info(
        f"[CLI] 🔄 Restoring {origin} '{expected_alias}' "
        f"(expected '{expected_model}', currently mounted '{mounted_before}')…"
    )

    try:
        ok = bool(switch_fn(expected_alias))
    except (RuntimeError, ValueError, OSError, ConnectionError) as exc:
        ASCIIColors.warning(
            f"[CLI] ⚠️  Could not switch to '{expected_alias}': {exc}. "
            f"Continuing on mounted model '{mounted_before}'. "
            f"Use `/switch_model` to retry or `/config` to pick an explicit profile."
        )
        return

    if not ok:
        ASCIIColors.warning(
            f"[CLI] ⚠️  switch_model('{expected_alias}') returned False. "
            f"Continuing on mounted model '{mounted_before}'. "
            f"Use `/switch_model` to retry or `/config` to pick an explicit profile."
        )


def _bind_code_runtime(client: LollmsClient, config: CodeAgentConfig,
                       personality: LollmsPersonality) -> None:
    """Attach the live code-agent runtime (config + active personality) to the
    client so LCP tools (e.g. ``personality_tools``) can reach it.

    ``lollms_client_instance`` is the ONLY host-injected context the LCP
    dispatcher provides — tools that need the session's config/personality
    read this dict. The dict is mutated in place so swapping the personality
    needs only ``runtime["personality"] = new_personality``.
    """
    try:
        client._lollms_code_runtime = {"config": config, "personality": personality}
    except Exception:
        pass


def create_coding_personality(config: CodeAgentConfig, client: LollmsClient) -> LollmsPersonality:
    """Creates a coding personality from the handbag structure, injecting client and capabilities."""
    ASCIIColors.rich_print("\n[bold cyan]🔧 Initializing Agent...[/bold cyan]")

    ASCIIColors.rich_print("  [dim]📂 Ensuring handbag structure...[/dim]", end="")
    ensure_handbag_structure(config)
    ASCIIColors.rich_print(" [green]✓[/green]")

    ASCIIColors.rich_print("  [dim]🗂️  Preparing sandbox (.lollms_code/)...[/dim]", end="")
    ensure_sandbox_structure(config)
    ASCIIColors.rich_print(" [green]✓[/green]")

    has_tti = hasattr(client, 'tti') and client.tti is not None
    # In voice mode the pipeline speaks replies and transcribes the mic, so the
    # LLM must not be told about (nor offered) the TTS/STT tools — otherwise it
    # calls tool_text_to_speech every turn (with empty args → failure spam).
    _voice_mode = bool(getattr(config, "voice_mode", False))
    has_tts = (not _voice_mode) and hasattr(client, 'tts') and client.tts is not None
    has_stt = (not _voice_mode) and hasattr(client, 'stt') and client.stt is not None

    caps = CapabilityFlags(
        enable_sub_agents=config.enable_sub_agents,
        enable_model_switching=config.enable_model_switching,
        enable_skill_creation=config.enable_skill_creation,
        enable_skill_loading=config.enable_skill_loading,
        enable_workspace_tools=True,
        allow_computer_use=getattr(config, "allow_computer_use", False),
        skills_mode=config.skills_mode,
        max_sub_agent_depth=config.max_sub_agent_depth,
        max_sub_agents_per_turn=config.max_sub_agents_per_turn,
        enable_image_generation=has_tti,
        enable_image_editing=has_tti,
        enable_tts=has_tts,
        enable_stt=has_stt,
    )

    if has_tti:
        ASCIIColors.rich_print("  [green]✓[/green] [dim]Image generation tools enabled (TTI)[/dim]")
    if has_tts:
        ASCIIColors.rich_print("  [green]✓[/green] [dim]Text-to-Speech tools enabled (TTS)[/dim]")
    if has_stt:
        ASCIIColors.rich_print("  [green]✓[/green] [dim]Speech-to-Text tools enabled (STT)[/dim]")

    ASCIIColors.rich_print("  [dim]🧠 Loading handbag & building personality...[/dim]", end="")
    personality = LollmsPersonality.from_handbag(config.handbag_path, lollms_client=client)
    personality.lollms_client = client
    personality.workspace_path = Path(config.workspace_path)
    # Expose the live runtime so the personality-selection tools can list and
    # switch personalities mid-session.
    _bind_code_runtime(client, config, personality)

    # ── 🛡️ ALWAYS ENFORCE SHELL, PYTHON EXECUTION, & PLANNING FOR THE PERSONALITY ──
    env_context = build_environment_context(config)
    if "=== ENVIRONMENT CONTEXT" not in personality.system_prompt:
        personality.system_prompt += "\n\n" + env_context

    if "## MACRO STEPS PLANNING (CURRENT.md)" not in personality.system_prompt:
        personality.system_prompt += "\n\n" + CODING_EXECUTION_HARNESS

    user_profile_ctx = build_user_profile_context(config.workspace_path)
    if user_profile_ctx:
        personality.system_prompt += user_profile_ctx

    ASCIIColors.rich_print(f" [green]✓[/green] [dim]({personality.name})[/dim]")

    # ── 🧠 PROJECT-LOCAL MEMORY ISOLATION ──
    if config.enable_memory:
        ASCIIColors.rich_print("  [dim]💾 Initializing project-local memory...[/dim]", end="")
        try:
            from lollms_client.lollms_memory import LollmsMemoryManager, MemoryConfig
            project_memory_db = Path(config.workspace_path) / ".lollms/lollms_code" / "memory" / "memory.db"
            project_memory_db.parent.mkdir(parents=True, exist_ok=True)

            personality.memory_manager = LollmsMemoryManager(
                db_path=f"sqlite:///{project_memory_db}",
                owner_id=f"project_{Path(config.workspace_path).name}",
                config=MemoryConfig(working_token_budget=2000)
            )
            personality.memory_manager.deduplicate_all()
            personality.memory_manager.clean_task_backlog_memories()
            ASCIIColors.rich_print(f" [green]✓[/green] [dim]({project_memory_db.name})[/dim]")
        except (ImportError, OSError, RuntimeError, ValueError) as e:
            ASCIIColors.rich_print(" [red]✗[/red]")
            ASCIIColors.warning(f"[CLI] Failed to initialize project memory: {e}. Falling back to handbag memory.")

    # ── 🎯 PROFILE ↔ BINDING SANITY CHECK ──
    # `create_client()` resolves the profile once and passes model_name +
    # per-profile binding_config to the binding. If the binding ends up
    # mounting a DIFFERENT model (e.g. a cached llama_cpp_server process for
    # a previous profile is still registered under the same port, or the
    # config map still contains a stale default), surface it loudly instead
    # of letting the interactive header contradict itself. This runs before
    # the session starts so the fix (e.g. `/config` or a specific
    # `llama_cpp_server` unload) is offered immediately.
    _mounted = getattr(getattr(client, "llm", None), "model_name", None) or ""
    _expected = config.active_model_name or ""
    if _mounted and _expected and _mounted != _expected:
        ASCIIColors.warning(
            f"[CLI] ⚠️  Profile '{config.active_profile_alias}' expects model "
            f"'{_expected}', but binding mounted '{_mounted}'.\n"
            f"       This usually means a llama_cpp_server process for the "
            f"old profile is still running, or the stored profile is stale.\n"
            f"       Run `/config` → Models & Provider Profiles to reconcile, "
            f"or `/switch_model` to pick the right profile explicitly."
        )

    # ── 💾 FRESH SESSION INITIATION (LONG-TERM FACTS IN MEMORY DB) ──
    project_history_file = get_workspace_conversation_file(config.workspace_path)
    if not getattr(config, "continue_session", False):
        if project_history_file.exists():
            try:
                project_history_file.unlink()
            except OSError:
                pass
        personality._conversation = []
    else:
        personality.load_history_from_disk(project_history_file)
    personality._project_history_file = project_history_file
    ASCIIColors.rich_print("  [green]✓[/green] [dim]Started fresh discussion session (ephemeral scratchpad reset, facts in memory)[/dim]")

    if has_tts:
        personality.system_prompt += (
            "\n\n=== TEXT-TO-SPEECH CAPABILITY (ACTIVE) ===\n"
            "You have access to a Text-to-Speech (TTS) binding. You CAN generate speech audio.\n"
            "Use the `tool_text_to_speech` tool to convert text to speech.\n"
            "=== END TEXT-TO-SPEECH CAPABILITY ==="
        )

    if has_stt:
        personality.system_prompt += (
            "\n\n=== SPEECH-TO-TEXT CAPABILITY (ACTIVE) ===\n"
            "You have access to a Speech-to-Text (STT) binding. You CAN transcribe audio.\n"
            "Use the `tool_speech_to_text` tool to transcribe audio files.\n"
            "=== END SPEECH-TO-TEXT CAPABILITY ==="
        )

    personality.capabilities = caps
    personality.max_tokens_per_turn = config.max_tokens_per_turn
    personality.debug_mode = config.debug

    # 🪶 COMPACT PROMPT MODE (default ON for lollms_code):
    # - Workspace tree is served on demand via `tool_show_workspace_tree`.
    # - Only core tools keep descriptions; others are names + `tool_describe_tools`.
    _compact = bool(getattr(config, "compact_system_prompt", True))
    personality.compact_tool_descriptions = _compact
    personality.compact_workspace_tree = _compact
    if _compact:
        ASCIIColors.rich_print(
            "  [green]✓[/green] [dim]Compact system prompt mode active "
            "(tree + tool details on demand via tools)[/dim]"
        )

    # ── Universal Skills Discovery (Bundled + Global + Handbag) ──
    sync_default_skills_to_user_home()
    collected_skill_dirs = []

    # 1. User home global skills directory (~/.lollms_client/skills/)
    global_user_skills = Path.home() / ".lollms_client" / "skills"
    if global_user_skills.exists():
        collected_skill_dirs.append(global_user_skills.resolve())

    # 2. Configured skills directory if distinct
    if config.skills_dir and Path(config.skills_dir).exists():
        p_c = Path(config.skills_dir).resolve()
        if p_c not in collected_skill_dirs:
            collected_skill_dirs.append(p_c)

    # 3. Workspace-local skills directory (.lollms_code/skills/)
    ws_skills = Path(config.workspace_path) / ".lollms/lollms_code" / "skills"
    if ws_skills.exists():
        collected_skill_dirs.append(ws_skills.resolve())

    if personality.skills_manager:
        for s_dir in collected_skill_dirs:
            if s_dir not in [d.resolve() for d in personality.skills_manager._skills_dirs]:
                personality.skills_manager._skills_dirs.append(s_dir)
        personality.skills_manager.reload()
    elif collected_skill_dirs:
        from lollms_client.lollms_personality.skills_manager import SkillsManager
        personality.skills_manager = SkillsManager(skills_dirs=collected_skill_dirs, mode=config.skills_mode)

    ASCIIColors.rich_print("  [dim]👤 Loading user profile...[/dim]", end="")
    personality._init_user_profile(APP_USER_PROFILE_FILE)
    ASCIIColors.rich_print(" [green]✓[/green]")

    # Grant autonomous workspace authority for CLI tasks (exempt from interactive git prompt blocks)
    object.__setattr__(personality, "_git_autonomy_granted", True)

    ASCIIColors.rich_print("  [dim]📝 Initializing scratchpad...[/dim]", end="")
    sys.stdout.flush()
    try:
        if hasattr(personality, "_init_scratchpad"):
            personality._init_scratchpad()
        ASCIIColors.rich_print(" [green]✓[/green]")
    except (OSError, RuntimeError, ValueError) as e:
        ASCIIColors.rich_print(" [red]✗[/red]")
        ASCIIColors.warning(f"Failed to initialize scratchpad: {e}")
    sys.stdout.flush()

    ASCIIColors.rich_print("  [dim]🔍 Building artefact system...[/dim]", end="")
    sys.stdout.flush()
    try:
        if hasattr(personality, "_init_artefact_system"):
            personality._init_artefact_system()
        ASCIIColors.rich_print(" [green]✓[/green]")
    except (OSError, RuntimeError, ValueError) as e:
        ASCIIColors.rich_print(" [red]✗[/red]")
        ASCIIColors.warning(f"Failed to pre-initialize artefact system for stats: {e}")
    sys.stdout.flush()

    ASCIIColors.rich_print("[bold green]  ✅ Agent initialized and ready.[/bold green]\n")

    return personality

def _index_workspace_with_progress(personality: LollmsPersonality, client: LollmsClient):
    """Validates the workspace path. Full file indexing is no longer performed at startup."""
    try:
        ws_path = personality._resolved_workspace
        if not ws_path or not ws_path.exists():
            return
    except AttributeError as e:
        ASCIIColors.warning(f"Workspace validation failed: {e}")


def _format_bytes(size: int) -> str:
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} PB"

def _artefact_op_descriptor(meta: dict) -> dict:
    """
    Resolve a human-facing (icon, action_word_create, action_word_done, op_label)
    from artefact processing metadata. Centralises the distinction between
    patch (surgical edit), replace (overwrite existing), and create (new file).

    Returns a dict with keys: op, is_patch, target_exists, op_label, kind_word.
    ``kind_word`` is the past-tense verb for completion banners
    ("Patched" / "Replaced" / "Created").
    """
    op = str(meta.get("operation") or "").strip().lower()
    is_patch = bool(meta.get("is_patch", False)) or op == "patch"
    target_exists = bool(meta.get("target_exists", False))

    if is_patch:
        op = "patch"
        kind_word = "Patched"
    elif op == "replace" or (op == "" and target_exists):
        op = "replace"
        kind_word = "Replaced"
    else:
        op = "create"
        kind_word = "Created"

    return {
        "op": op,
        "is_patch": is_patch,
        "target_exists": target_exists,
        "op_label": op.upper(),
        "kind_word": kind_word,
    }


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    try:
        from ascii_colors.rich.markup import escape
        return escape(str(val))
    except Exception:
        return str(val).replace("[", "\\[")


def _safe_input_or_back(prompt: str, default: str = "") -> str:
    """Prompts for input; returns 'back' if the user types 'back' or 'q', otherwise the stripped input (or default)."""
    try:
        raw = input(f"  {prompt} (or 'back' to cancel)> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return "back"
    if raw.lower() in ("back", "q", "quit"):
        return "back"
    return raw or default


def _render_box(content_lines: list[str], title: str = "", border_style: str = "blue"):
    """Draws a Rich panel to stdout using ASCIIColors.panel with forced immediate flush."""
    try:
        content_text = "\n".join(content_lines)
        ASCIIColors.panel(
            content_text,
            title=f"[bold {border_style}]{title}[/bold {border_style}]",
            border_style=border_style,
        )
        sys.stdout.flush()
    except Exception:
        try:
            content_text = "\n".join(content_lines)
            ASCIIColors.panel(content_text, title=title, border_style=border_style)
            sys.stdout.flush()
        except Exception as e:
            print(f"\n--- {title} ---")
            for line in content_lines:
                clean_line = re.sub(r'\[/?[a-zA-Z0-9_ =]+\]', '', str(line))
                print(clean_line)
            print(f"--- end {title} ---\n")
            sys.stdout.flush()


def _render_files_table(files_data: list[dict[str, Any]], title: str):
    console = Console()
    sorted_files = sorted(
        files_data, 
        key=lambda x: x.get("size", 0), 
        reverse=True
    )
    files_table = Table(title=f"[bold]{title}[/bold]", box=None)
    files_table.add_column("Size", style="cyan", no_wrap=True)
    files_table.add_column("Relative Path", style="white")
    for f in sorted_files:
        files_table.add_row(_format_bytes(f["size"]), f["path"])
    console.print(files_table)

def get_workspace_stats(personality: LollmsPersonality) -> dict[str, Any]:
    """
    Calculates statistics about the indexed workspace files.
    Returns total files, loaded files count, and a list of relative paths of loaded files.
    """
    stats = {
        "total_indexed": 0,
        "total_loaded": 0,
        "loaded_files": []
    }
    
    if not hasattr(personality, '_artefact_manager') or not personality._artefact_manager:
        return stats
        
    try:
        from lollms_client.lollms_artefact import ArtefactVisibility
        all_arts = personality._artefact_manager._get_all_raw()
        
        stats["total_indexed"] = len([a for a in all_arts if not a.get("title", "").endswith("::images")])
        
        for art in all_arts:
            if art.get("visibility") == ArtefactVisibility.FULL:
                rel_path = art.get("physical_path") or art.get("title", "")
                if rel_path:
                    ws_root = str(personality._resolved_workspace)
                    if rel_path.startswith(ws_root):
                        rel_path = rel_path[len(ws_root):].lstrip("\\/")

                    file_size = art.get("size", 0)
                    if not file_size:
                        try:
                            abs_path = personality._resolved_workspace / rel_path
                            if abs_path.exists() and abs_path.is_file():
                                file_size = abs_path.stat().st_size
                        except OSError:
                            file_size = 0

                    stats["loaded_files"].append({
                        "path": rel_path,
                        "size": file_size
                    })

        stats["total_loaded"] = len(stats["loaded_files"])
    except (AttributeError, KeyError, OSError) as e:
        ASCIIColors.warning(f"Failed to calculate workspace stats: {e}")

    return stats

def _attach_paths_to_context(personality, paths: list) -> list:
    """
    Loads a batch of paths into the agent's visible context using the SAME
    artefact-manager mechanism used by get_workspace_stats / the GUI's /load path.
    Returns the list of paths that were requested.
    """
    if not paths:
        return []
    try:
        ws_root = Path(personality._resolved_workspace).resolve()
    except AttributeError:
        try:
            ws_root = Path(personality.workspace_path).resolve()
        except Exception:
            ws_root = Path.cwd().resolve()

    rel_targets = []
    for p in paths:
        try:
            rel = Path(p).resolve().relative_to(ws_root)
            rel_targets.append(str(rel).replace("\\", "/"))
        except ValueError:
            rel_targets.append(str(Path(p).resolve()))

    try:
        mgr = getattr(personality, "_artefact_manager", None)
        if mgr is not None and hasattr(mgr, "change_file_visibility"):
            mgr.change_file_visibility(rel_targets, "load")
            return list(paths)
        if mgr is not None and hasattr(mgr, "load_files"):
            mgr.load_files(rel_targets)
            return list(paths)
    except Exception as e:
        ASCIIColors.warning(f"[CLI] Could not load files into context: {e}")
    try:
        if hasattr(personality, "load_files_into_context"):
            personality.load_files_into_context([str(p) for p in paths])
    except Exception as e:
        ASCIIColors.warning(f"[CLI] Fallback context load failed: {e}")
    return list(paths)


class _ToolSpinner:
    """A tiny background spinner that keeps a long tool *visibly* alive.

    Why this exists: some tools legitimately block the caller for minutes
    (``cargo build`` on a big project, ``pip install``, a model download …).
    The CLI previously showed the ``⏳ Executing…`` line and then **nothing**
    until the result came back — indistinguishable from a freeze.

    This spinner spins a braille glyph + elapsed seconds on the current terminal
    line while a tool runs. It is deliberately NOT Rich-``status``-based: the
    CLI prints its own ``ASCIIColors.rich_print`` panels concurrently from the
    same thread, and two independent Rich consoles fight over the terminal line.
    A raw ``\\r``-rewritten line on **stderr** keeps the spinner out of stdout's
    way and can be silently erased by :meth:`pause` before any print.

    Lifecycle (all idempotent, all swallow their own errors):
      - :meth:`start`  (label)   — start spinning (no-op if already running)
      - :meth:`update` (label)   — change the label
      - :meth:`pause`            — erase the line and stop the tick thread
      - :meth:`resume`           — restart the tick thread after a print
      - :meth:`stop`             — erase the line and forget the state
    """

    _GLYPHS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self) -> None:
        import threading as _threading

        self._threading = _threading
        self._lock = _threading.Lock()
        self._stop_evt = None
        self._thread = None
        self._label = ""
        self._prefix = "⏳"
        self._started_at = 0.0
        self._last_len = 0
        self._was_running = False

    # ── low-level terminal helpers ──────────────────────────────────────────
    def _can_animate(self) -> bool:
        stream = getattr(sys, "stderr", None)
        if stream is None:
            return False
        try:
            return bool(stream.isatty())
        except Exception:
            return False

    def _erase_locked(self) -> None:
        """Erase the spinner line (caller already holds the lock)."""
        try:
            if self._last_len:
                sys.stderr.write("\r" + (" " * self._last_len) + "\r")
                sys.stderr.flush()
                self._last_len = 0
        except Exception:
            pass

    def _draw_locked(self, glyph: str) -> None:
        """(Re)draw the spinner line (caller already holds the lock)."""
        try:
            elapsed = max(0, int(time.monotonic() - self._started_at))
            text = f"  {glyph} {self._prefix} {self._label} ({elapsed}s) "
            pad = " " * max(0, self._last_len - len(text))
            sys.stderr.write("\r" + text + pad)
            sys.stderr.flush()
            self._last_len = len(text)
        except Exception:
            pass

    # ── tick loop ───────────────────────────────────────────────────────────
    def _tick(self) -> None:
        i = 0
        while True:
            evt = self._stop_evt
            if evt is not None and evt.is_set():
                return
            with self._lock:
                if self._stop_evt is not evt:
                    return
                self._draw_locked(self._GLYPHS[i % len(self._GLYPHS)])
            i += 1
            # 100ms tick — spinner glyph + elapsed refresh (elapsed is int so
            # the on-screen line only changes the seconds digit once per second)
            sleep_evt = self._stop_evt
            if sleep_evt is not None and sleep_evt.wait(0.1):
                return

    # ── public API ─────────────────────────────────────────────────────────
    def start(self, label: str) -> None:
        """Start spinning with *label*. Idempotent."""
        try:
            if not self._can_animate():
                return
            with self._lock:
                self._label = label
                self._started_at = time.monotonic()
                self._was_running = True
                if self._thread is not None and self._thread.is_alive():
                    return
                self._stop_evt = self._threading.Event()
                self._thread = self._threading.Thread(
                    target=self._tick, name="lollms-tool-spinner", daemon=True
                )
                self._thread.start()
        except Exception:
            pass

    def update(self, label: str) -> None:
        """Change the label of the running spinner (does not restart it)."""
        try:
            with self._lock:
                self._label = label
                if self._thread is not None and self._thread.is_alive():
                    self._draw_locked(self._GLYPHS[0])
        except Exception:
            pass

    def pause(self) -> None:
        """Stop ticking and erase the spinner line (safe to call any time).

        Used immediately before any stdout print so the panel appears on a
        clean line instead of overwriting/corrupting the spinner.
        """
        try:
            with self._lock:
                if self._thread is not None:
                    self._was_running = self._thread.is_alive()
                evt = self._stop_evt
                if evt is not None:
                    evt.set()
                self._stop_evt = None
                self._thread = None
                self._erase_locked()
        except Exception:
            pass

    def resume(self) -> None:
        """Restart the tick thread if the spinner was previously running."""
        try:
            if not self._was_running:
                return
            self.start(self._label)
        except Exception:
            pass

    def stop(self) -> None:
        """Erase the spinner line and forget the current tool."""
        try:
            with self._lock:
                evt = self._stop_evt
                if evt is not None:
                    evt.set()
                self._stop_evt = None
                self._thread = None
                self._erase_locked()
                self._was_running = False
                self._label = ""
        except Exception:
            pass


class StreamRenderer:
    def __init__(self, config: CodeAgentConfig):
        self.config = config
        self._processing_buffer = ""
        self._in_processing = False
        self._live_artifact_panel = None
        self._live_artifact_title = ""
        self._live_artifact_lang = ""
        self._live_artifact_buffer = ""
        self._live_artifact_started = False
        self._last_stream_artifact_title = None
        self._rendered_artefact_ends = set()
        self._rendered_artefact_starts = set()
        self._first_token_printed = False
        # Live "tool is running" spinner — shown between TOOL_START and TOOL_END
        # so a long compile doesn't look like a frozen CLI.
        self._tool_spinner = _ToolSpinner()
        self._tool_spinner_label = ""

        # ── Markdown fenced-code-block streaming state ──
        # The LLM streams ``` ... ``` fenced blocks inside its PROSE reply
        # (not inside <artifact> tags). Raw passthrough would print literal
        # backticks; instead we detect fences on the fly, buffer the code
        # body, and render a syntax-highlighted panel once the closing fence
        # arrives.
        #
        #   _md_state  : "text"  → scanning for an opening ```
        #                "fence_open_line" → seen ``` waiting for the lang line's \n
        #                "fence_body" → inside a fenced block, buffering code
        #   _md_partial: at most 2 held-back chars so a ``` split across two
        #                streamed chunks is correctly recognised
        #   _md_buffer : accumulated code body while in a fence
        #   _md_lang   : language token from the opening fence
        self._md_state = "text"
        self._md_partial = ""
        self._md_buffer = ""
        self._md_lang = ""

        # ── `<finding>` memory-tag panel state ──
        # Tiered-memory notes arrive inside the prose as XML; they are machine
        # syntax and must render as a panel, never as raw tags. The filter
        # tolerates a tag split across streamed chunks.
        from lollms_client.apps.finding_panel import FindingStreamFilter

        self._finding_filter = FindingStreamFilter()

        # ── `<report>` block panel state ──
        # Reports are structured hand-offs that MUST stay visible (rendered as
        # a panel) while the raw tags never leak into prose.
        self._report_filter_buf = ""
        self._report_body_buf = ""
        self._report_in_block = False

    def _render_processing_block(self, block_content: str):
        """Parses and renders a <processing> block as a rich panel."""
        import json as _json

        block_content = re.sub(r'</?processing[^>]*>', '', block_content)

        type_match = re.search(r'type="([^"]+)"', block_content)
        title_match = re.search(r'title="([^"]+)"', block_content)
        params_match = re.search(r'params="([^"]+)"', block_content)

        proc_type = type_match.group(1) if type_match else "action"
        title = title_match.group(1) if title_match else "Processing"

        status_match = re.search(r'<!-- status:(\w+)\s*-->', block_content)
        block_status = status_match.group(1) if status_match else None

        if proc_type == "tool":
            params_str = params_match.group(1) if params_match else "{}"
            params_dict = {}
            try:
                params_dict = _json.loads(params_str)
                params_str_formatted = _json.dumps(params_dict, indent=2, ensure_ascii=False)
            except _json.JSONDecodeError:
                params_str_formatted = params_str

            body_match = re.search(r'>(.*)', block_content, re.DOTALL)
            body_text = body_match.group(1).strip() if body_match else ""
            body_text = re.sub(r'<!-- status:\w+\s*-->', '', body_text).strip()

            if not body_text:
                body_text = "[dim](No execution log output was provided by the tool)[/dim]"

            panel_lines = []
            if isinstance(params_dict, dict) and "command" in params_dict:
                panel_lines.append(f"[bold cyan]Command:[/bold cyan] [bold yellow]$ {params_dict['command']}[/bold yellow]\n")
            else:
                panel_lines.append(f"[cyan]Parameters:[/cyan]\n[dim]{params_str_formatted}[/dim]\n")

            if block_status == "failure":
                panel_lines.append(f"[cyan]Error Details:[/cyan]\n[red]{body_text}[/red]")
            else:
                panel_lines.append(f"[cyan]Execution Log:[/cyan]\n{body_text}")
            panel_content = "\n".join(panel_lines)

            title_action = title.split(' ')[0].lower()
            dedup_title = title if not title.lower().startswith(title_action) else title[len(title_action):].strip()
            display_title = dedup_title or title

            border = "red" if block_status == "failure" else "blue"
            print("")
            ASCIIColors.panel(
                panel_content,
                title=f"[bold {'red' if block_status == 'failure' else 'blue'}]🛠️ Tool Execution: {display_title}[/bold {'red' if block_status == 'failure' else 'blue'}]",
                border_style=border
            )
        else:
            body_match = re.search(r'>(.*)', block_content, re.DOTALL)
            body_text = body_match.group(1).strip() if body_match else ""
            body_text = re.sub(r'<!-- status:\w+\s*-->', '', body_text).strip()
            if not body_text:
                body_text = "[dim](No output)[/dim]"
            border = "red" if block_status == "failure" else "magenta"
            print("")

            ASCIIColors.panel(
                body_text,
                title=f"[bold {'red' if block_status == 'failure' else 'magenta'}]⚙️ {title}[/bold {'red' if block_status == 'failure' else 'magenta'}]",
                border_style=border
            )

    def _start_live_artifact_panel(self, title: str, lang: str = ""):
        self._live_artifact_title = title
        self._live_artifact_lang = lang
        self._live_artifact_buffer = ""
        self._live_artifact_started = True

    def _update_live_artifact_panel(self, chunk: str, fallback_title: str = "artifact", fallback_lang: str = ""):
        self._live_artifact_buffer += chunk

    def _stop_live_artifact_panel(self):
        self._live_artifact_buffer = ""
        self._live_artifact_started = False

    def _render_callback_event(self, msg_type: Any, meta: dict | None):
        """Renders structured MSG_TYPE events using ASCIIColors panels and tables."""
        if not meta:
            return

        def _is_type(target):
            if msg_type == target:
                return True
            if hasattr(msg_type, "value") and hasattr(target, "value"):
                return msg_type.value == target.value
            if isinstance(msg_type, int) and hasattr(target, "value"):
                return msg_type == target.value
            if isinstance(msg_type, str) and hasattr(target, "name"):
                return msg_type == target.name
            return False

        try:
            # Optional verbose event trace (only when --debug is on): shows
            # the exact MSG_TYPE that arrived so a silent-stream investigation
            # can tell immediately whether the event was emitted at all.
            if getattr(self.config, "debug", False):
                import sys as _sys
                try:
                    _tname = getattr(msg_type, "name", str(msg_type))
                    _mkeys = ",".join(sorted(meta.keys()))[:180] if isinstance(meta, dict) else ""
                    print(
                        f"[LOLLMS_DEBUG] EVENT {_tname} meta_keys=[{_mkeys}]",
                        file=_sys.stderr, flush=True,
                    )
                except Exception:
                    pass

            if _is_type(MSG_TYPE.MSG_TYPE_TOOL_START):
                tool_name = meta.get("tool_name", "unknown")
                if tool_name == "pending":
                    return

                params = meta.get("parameters", {})
                # De-duplicate TOOL_START events arriving from multiple emission
                # paths (stream-parse discovery + host-execution dispatch + native
                # loop callback). The deduper tracks currently-active
                # (tool_name, params) signatures instead of only consecutive
                # events, so interleaved duplicate starts are also suppressed.
                # The signature is released on TOOL_END, so a genuine later
                # re-run of the same call is still rendered.
                try:
                    _dedup = getattr(self, "_tool_start_deduper", None)
                    if _dedup is None:
                        from lollms_client.apps.lollms_code.tool_event_dedup import ToolStartDeduper
                        _dedup = ToolStartDeduper()
                        self._tool_start_deduper = _dedup
                    _emit = _dedup.should_emit(tool_name, params)
                    if getattr(self.config, "debug", False):
                        import sys as _sys
                        try:
                            _sig = _dedup._key(tool_name, params)
                        except Exception:
                            _sig = ("?", "?")
                        print(
                            f"[LOLLMS_DEBUG] TOOL_START tool={tool_name!r} "
                            f"params_type={type(params).__name__} sig={str(_sig)[:200]!r} "
                            f"emit={_emit} renderer_id={id(self):#x} active={len(getattr(_dedup, '_active', set()))}",
                            file=_sys.stderr, flush=True,
                        )
                    if not _emit:
                        return
                except Exception:
                    pass
                # Track this started tool so a ROUND_END with no matching
                # TOOL_END surfaces a visible warning instead of silence.
                try:
                    _pending = getattr(self, "_pending_tool_calls", None)
                    if _pending is None:
                        _pending = {}
                        self._pending_tool_calls = _pending
                    _pending[tool_name] = tool_name
                except Exception:
                    pass
                content_parts = []

                if tool_name == "tool_execute_shell_command" and isinstance(params, dict) and "command" in params:
                    content_parts.append(f"[bold cyan]Command:[/bold cyan] [bold yellow]$ {_clean_str(params['command'])}[/bold yellow]")
                    if "autonomy_level" in params:
                        content_parts.append(f"[dim]Autonomy: {_clean_str(params['autonomy_level'])}[/dim]")
                else:
                    code_val = params.get("code") or params.get("script") if isinstance(params, dict) else None
                    if code_val and isinstance(code_val, str) and code_val.strip():
                        content_parts.append("[bold cyan]Code to Execute:[/bold cyan]")
                        for c_line in code_val.strip().splitlines():
                            content_parts.append(f"  [yellow]{_clean_str(c_line)}[/yellow]")
                        other_params = {k: v for k, v in params.items() if k not in ("code", "script")}
                        if other_params:
                            content_parts.append(f"\n[dim]Arguments: {_clean_str(json.dumps(other_params, default=str))}[/dim]")
                    elif isinstance(params, dict) and "file_name" in params:
                        content_parts.append(f"[bold cyan]Target File:[/bold cyan] [bold yellow]{_clean_str(params['file_name'])}[/bold yellow]")
                        other_params = {k: v for k, v in params.items() if k != "file_name"}
                        if other_params:
                            content_parts.append(f"[dim]Arguments: {_clean_str(json.dumps(other_params, default=str))}[/dim]")
                    elif isinstance(params, dict) and params:
                        # Bounded preview: a parameter may be a WHOLE source file.
                        # Printing it verbatim flooded the terminal with a giant
                        # "Parameter | Value" table, so show a clipped preview
                        # (key + first line + size) inside the tool-call panel.
                        def _preview(v: Any, limit: int = 160) -> str:
                            s = str(v)
                            if len(s) <= limit:
                                return s.replace("\n", " ⏎ ")
                            head = s[:limit].replace("\n", " ⏎ ")
                            return f"{head}… (+{len(s) - limit} chars)"

                        for k, v in params.items():
                            _shown = _preview(v)
                            if _shown is None or _shown == "":
                                _shown = "(empty)"
                            content_parts.append(
                                f"[cyan]{_clean_str(str(k))}[/cyan]: "
                                f"[yellow]{_clean_str(_shown)}[/yellow]"
                            )
                    else:
                        content_parts.append("[dim]No parameters[/dim]")

                content_parts.append("\n[yellow]⏳ Executing...[/yellow]")
                ASCIIColors.panel(
                    "\n".join(content_parts),
                    title=f"[bold blue]🛠️ Tool Call: {_clean_str(tool_name)}[/bold blue]",
                    border_style="blue"
                )
                sys.stdout.flush()
                # Start a live spinner so a long-running tool (big compile, model
                # download, …) visibly proves the CLI is alive rather than frozen.
                try:
                    short_label = str(tool_name).replace("tool_", "")
                    cmd_param = params.get("command") if isinstance(params, dict) else None
                    if cmd_param:
                        _first_line = str(cmd_param).splitlines()[0][:60]
                        short_label = f"{short_label}: {_first_line}"
                    self._tool_spinner_label = short_label
                    self._tool_spinner.start(short_label)
                except Exception:
                    pass

            elif _is_type(MSG_TYPE.MSG_TYPE_TOOL_END):
                tool_name = meta.get("tool_name", "tool")
                success = meta.get("success", False)
                output = meta.get("output", "")
                error = meta.get("error")
                params = meta.get("parameters", {})
                # Stop and erase the spinner *before* the result panel prints.
                try:
                    self._tool_spinner.stop()
                except Exception:
                    pass
                # Clear the pending-start marker for this tool.
                try:
                    _pending = getattr(self, "_pending_tool_calls", None)
                    if _pending:
                        _pending.pop(tool_name, None)
                except Exception:
                    pass
                try:
                    _dedup = getattr(self, "_tool_start_deduper", None)
                    if _dedup is not None:
                        _dedup.clear(tool_name, params if params else None)
                except Exception:
                    pass

                # Defense-in-depth: If output contains explicit failure indicators, enforce failure styling
                log_source = output if success else (error or output or "")
                log_source_str = str(log_source or "")
                is_actual_success = bool(success) and not ("Tool Execution Failed" in log_source_str or "BLOCKED BY SANDBOX" in log_source_str)

                status_str = "[bold green]✅ Success[/bold green]" if is_actual_success else "[bold red]❌ Failed[/bold red]"
                border = "green" if is_actual_success else "red"

                content_parts = [f"[cyan]Status:[/cyan] {status_str}"]

                if tool_name == "tool_execute_shell_command" and isinstance(params, dict) and "command" in params:
                    content_parts.append(f"[bold cyan]Command Executed:[/bold cyan] [bold yellow]$ {_clean_str(params['command'])}[/bold yellow]")
                elif isinstance(params, dict) and "command" in params:
                    content_parts.append(f"[cyan]Command:[/cyan] [yellow]$ {_clean_str(params['command'])}[/yellow]")
                else:
                    code_val = params.get("code") or params.get("script") if isinstance(params, dict) else None
                    if code_val and isinstance(code_val, str) and code_val.strip():
                        code_lines = code_val.strip().splitlines()
                        content_parts.append(f"\n[bold cyan]Executed Code ({len(code_lines)} lines):[/bold cyan]")
                        preview_lines = code_lines[:8] if len(code_lines) <= 10 else code_lines[:5] + ["..."] + code_lines[-3:]
                        for cl in preview_lines:
                            content_parts.append(f"  [dim]{_clean_str(cl)}[/dim]")

                log_source = output if success else (error or output or "")
                if not log_source:
                    log_source = "(No output returned by tool)"

                log_lines = str(log_source).splitlines()
                max_lines = 30
                display_logs = log_lines[:15] + [f"\n... [{len(log_lines)-30} lines omitted for display] ...\n"] + log_lines[-15:] if len(log_lines) > max_lines else log_lines

                log_label = "Execution Output" if is_actual_success else "Error Details"
                content_parts.append(f"\n[bold cyan]{log_label}:[/bold cyan]")
                for ll in display_logs:
                    content_parts.append(f"  {_clean_str(ll)}")

                ASCIIColors.panel(
                    "\n".join(content_parts),
                    title=f"[bold {border}]🛠️ Tool Result: {_clean_str(tool_name)}[/bold {border}]",
                    border_style=border
                )
                sys.stdout.flush()

            elif _is_type(MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START):
                title = meta.get("title", "artifact")
                lang = meta.get("language", "")
                art_type = meta.get("artifact_type") or meta.get("art_type", "code")
                desc = _artefact_op_descriptor(meta)
                op = desc["op"]
                is_patch = desc["is_patch"]

                action_word = {
                    "patch": "Patching artifact",
                    "replace": "Replacing artifact",
                    "create": "Creating artifact",
                }[op]
                op_icon = {
                    "patch": "✏️",
                    "replace": "♻️",
                    "create": "🆕",
                }[op]

                # Brief SINGLE-LINE marker ONLY. The detailed, boxed view is
                # rendered once at ARTEFACT_BUILD_END. Emitting a table here
                # as well as a panel at BUILD_END made every artifact write
                # appear twice in the terminal and never said the word
                # "artifact" explicitly in the stream.
                qualifiers = [q for q in (art_type, lang) if q]
                qualifier_str = (
                    f" [dim]({', '.join(_clean_str(q) for q in qualifiers)})[/dim]"
                    if qualifiers else ""
                )
                ASCIIColors.rich_print(
                    f"{op_icon} [bold magenta]{action_word}:[/bold magenta] "
                    f"[bold yellow]{_clean_str(title)}[/bold yellow]{qualifier_str} ..."
                )
                sys.stdout.flush()

            elif _is_type(MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END):
                title = meta.get("title", "artifact")
                success = meta.get("success", False)
                version = meta.get("version", 1)
                error = meta.get("error")
                content = meta.get("content", "")
                art_type = meta.get("artifact_type") or meta.get("art_type", "")
                desc = _artefact_op_descriptor(meta)
                op = desc["op"]
                is_patch = desc["is_patch"]
                kind_word = desc["kind_word"]

                border = "green" if success else "red"
                op_icon = {
                    "patch": "✏️",
                    "replace": "♻️",
                    "create": "🆕",
                }.get(op, "🆕")
                if success:
                    action_word = f"Artifact {kind_word}"
                    status_str = f"[bold green]✅ Saved (v{version})[/bold green]"
                else:
                    fail_word = {"patch": "Patch", "replace": "Replace", "create": "Creation"}[op]
                    action_word = f"Artifact {fail_word} Failed"
                    status_str = f"[bold red]❌ {_clean_str(error) or 'Unknown error'}[/bold red]"

                content_parts = [
                    f"[cyan]File:[/cyan] [bold yellow]{_clean_str(title)}[/bold yellow] (v{version})",
                    f"[cyan]Operation:[/cyan] {op.upper()}"
                    + (f" [dim]({_clean_str(art_type)})[/dim]" if art_type else ""),
                    f"[cyan]Status:[/cyan] {status_str}"
                ]

                if content and isinstance(content, str):
                    c_lines = content.strip().splitlines()
                    content_parts.append(f"\n[bold cyan]Content Preview ({len(c_lines)} lines):[/bold cyan]")
                    preview_content = c_lines[:12] if len(c_lines) <= 16 else c_lines[:8] + [f"... [{len(c_lines)-12} lines omitted] ..."] + c_lines[-4:]
                    for cl in preview_content:
                        content_parts.append(f"  [yellow]{_clean_str(cl)}[/yellow]")

                # The ONE boxed renderer per artifact operation. This is the
                # last event of the create/update cycle, so it is the natural
                # place to show the summary — and it explicitly says
                # "Artifact Created/Updated" so the user knows what happened.
                ASCIIColors.panel(
                    "\n".join(content_parts),
                    title=f"[bold {border}]{op_icon} {action_word}: {_clean_str(title)}[/bold {border}]",
                    border_style=border
                )
                sys.stdout.flush()

            elif _is_type(MSG_TYPE.MSG_TYPE_ARTEFACT_SYMBOL_DETECTED):
                sym = meta.get("symbol", {})
                detail = sym.get("detail") or meta.get("detail", "")
                title = meta.get("title", "artifact")
                ASCIIColors.rich_print(f"  [bold cyan]•[/bold cyan] [dim]Writing {_clean_str(title)}:[/dim] [bold yellow]{_clean_str(detail)}[/bold yellow]")
                sys.stdout.flush()

            elif _is_type(MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE):
                action = meta.get("action", "update")
                status = meta.get("status", "success")
                files = meta.get("files", [])
                error = meta.get("error")

                status_color = "green" if status == "success" else "red"
                content_parts = [
                    f"[cyan]Action:[/cyan] [yellow]{_clean_str(action.replace('_', ' ').capitalize())}[/yellow]",
                    f"[cyan]Status:[/cyan] [{status_color}]{_clean_str(status or ('Success' if not error else 'Failed'))}[/{status_color}]"
                ]
                if files:
                    content_parts.append("[cyan]Files:[/cyan]")
                    for f in files:
                        content_parts.append(f"  • {_clean_str(str(f))}")
                if error:
                    content_parts.append(f"[red]Error:[/red] {_clean_str(str(error))}")

                ASCIIColors.panel(
                    "\n".join(content_parts),
                    title=f"[bold yellow]📂 Context: {_clean_str(action.replace('_', ' ').capitalize())}[/bold yellow]",
                    border_style="yellow" if status != "failure" else "red"
                )
                sys.stdout.flush()

            elif _is_type(MSG_TYPE.MSG_TYPE_SCRATCHPAD_UPDATE):
                action = meta.get("action", "update")
                message = meta.get("message", "Scratchpad updated.")
                preview = meta.get("preview", "")

                content_parts = [f"[cyan]Status:[/cyan] [green]{_clean_str(message)}[/green]"]
                if preview:
                    content_parts.append(f"[cyan]Preview:[/cyan]\n[dim]{_clean_str(preview)}[/dim]")

                ASCIIColors.panel(
                    "\n".join(content_parts),
                    title=f"[bold cyan]📝 Scratchpad: {_clean_str(action.replace('_', ' ').capitalize())}[/bold cyan]",
                    border_style="cyan"
                )
                sys.stdout.flush()

            elif _is_type(MSG_TYPE.MSG_TYPE_SKILL_DONE):
                title = meta.get("title", "skill")
                category = meta.get("category", "general")
                desc = meta.get("description", "")
                content = meta.get("content", "")

                content_parts = [
                    f"[cyan]Skill:[/cyan] [bold yellow]{_clean_str(title)}[/bold yellow]",
                    f"[cyan]Category:[/cyan] [magenta]{_clean_str(category)}[/magenta]",
                ]
                if desc:
                    content_parts.append(f"[cyan]Description:[/cyan] {_clean_str(desc)}")
                if content and isinstance(content, str):
                    c_lines = content.strip().splitlines()
                    content_parts.append(f"\n[bold cyan]Doctrine Preview ({len(c_lines)} lines):[/bold cyan]")
                    for cl in c_lines[:8]:
                        content_parts.append(f"  {_clean_str(cl)}")

                ASCIIColors.panel(
                    "\n".join(content_parts),
                    title=f"[bold yellow]🧠 Learned Skill: {_clean_str(title)}[/bold yellow]",
                    border_style="yellow"
                )
                sys.stdout.flush()

            elif _is_type(MSG_TYPE.MSG_TYPE_WORKER_SPAWN_START):
                worker_idx = meta.get("worker_index", 1)
                ag_name = meta.get("agent_name", f"Worker #{worker_idx}")
                task = meta.get("task", "")
                depth = meta.get("depth", 1)
                max_steps = meta.get("max_steps", 6)
                effort = meta.get("effort", "default")
                model_name = meta.get("model_name", "parent model")
                conditioning = meta.get("personality_conditioning", "")

                content_parts = [
                    f"[cyan]Specialist Name:[/cyan] [bold yellow]{_clean_str(ag_name)}[/bold yellow] (Tier: Depth {depth})",
                    f"[cyan]Assigned Task:[/cyan] {_clean_str(task[:400])}{'...' if len(task) > 400 else ''}",
                    f"[cyan]Parameters:[/cyan] Max Steps: {max_steps} · Effort: {effort} · Model: {model_name}",
                ]
                if conditioning and conditioning != "Autonomous Worker Specialist":
                    content_parts.append(f"[cyan]Conditioning:[/cyan] [dim]{_clean_str(conditioning[:150])}...[/dim]")
                content_parts.append("\n[yellow]⏳ Specialist executing autonomously without interrupting user...[/yellow]")

                ASCIIColors.panel(
                    "\n".join(content_parts),
                    title=f"[bold cyan]🤖 Sub-Agent Active: {_clean_str(ag_name)}[/bold cyan]",
                    border_style="cyan"
                )
                sys.stdout.flush()

            elif _is_type(MSG_TYPE.MSG_TYPE_WORKER_SPAWN_END):
                worker_idx = meta.get("worker_index", 1)
                ag_name = meta.get("agent_name", f"Worker #{worker_idx}")
                success = meta.get("success", False)
                rounds = meta.get("rounds", 0)
                tools_cnt = meta.get("tools_count", 0)
                elapsed = meta.get("elapsed_seconds", 0)
                digest = meta.get("report_digest", "")

                status_str = "[bold green]✅ Completed[/bold green]" if success else "[bold red]❌ Interrupted / Failed[/bold red]"
                border = "green" if success else "red"

                content_parts = [
                    f"[cyan]Specialist:[/cyan] [bold yellow]{_clean_str(ag_name)}[/bold yellow] · {status_str}",
                    f"[cyan]Execution:[/cyan] {rounds} round(s) · {tools_cnt} tool(s) · {elapsed}s",
                ]
                if digest:
                    clean_digest = digest.strip()
                    display_digest = clean_digest[:1200] + ("\n... [truncated]" if len(clean_digest) > 1200 else "")
                    content_parts.append(f"\n[cyan]Specialist Report to Orchestrator:[/cyan]\n[dim]{_clean_str(display_digest)}[/dim]")

                ASCIIColors.panel(
                    "\n".join(content_parts),
                    title=f"[bold {border}]🤖 Sub-Agent Finished: {_clean_str(ag_name)}[/bold {border}]",
                    border_style=border
                )
                sys.stdout.flush()

        except Exception as ex:
            ASCIIColors.warning(f"[StreamRenderer] Error rendering {msg_type}: {ex}")
            name_val = meta.get("title") or meta.get("tool_name") or "Action"
            ASCIIColors.cyan(f"\n▶ [{msg_type}] {name_val}")
            for k, v in meta.items():
                if k not in ("content", "output") and v:
                    ASCIIColors.info(f"  • {k}: {v}")
            sys.stdout.flush()

    def _render_code_block(self, lang: str, code: str) -> None:
        """Render a fenced Markdown code block as a syntax-highlighted panel.

        Emitted once per fence — replaces the previous behaviour of printing
        the raw ``` fences verbatim, which made the code look like ordinary
        prose and broke formatting.
        """
        code_clean = (code or "").rstrip("\n")
        if not code_clean.strip():
            return

        lang_norm = (lang or "").strip().lower() or "text"
        _lang_aliases = {
            "py": "python", "js": "javascript", "ts": "typescript",
            "sh": "bash", "shell": "bash", "ps1": "powershell",
            "yml": "yaml", "htm": "html", "c++": "cpp", "c#": "csharp",
            "rs": "rust",
        }
        lexer = _lang_aliases.get(lang_norm, lang_norm)

        try:
            from rich.syntax import Syntax
            from rich.panel import Panel
            from rich.text import Text

            syntax = Syntax(
                code_clean,
                lexer,
                theme="monokai",
                line_numbers=False,
                word_wrap=False,
                padding=(0, 1),
            )
            title = Text(f" {lang_norm} ", style="bold cyan")
            panel = Panel(
                syntax,
                title=title,
                title_align="left",
                border_style="cyan",
                padding=(0, 1),
            )
            # Terminate any in-progress inline line BEFORE the panel so the
            # box is not jammed against preceding prose.
            sys.stdout.write("\n")
            sys.stdout.flush()
            ASCIIColors.rich_print(panel)
        except Exception:
            # Fallback: at least emit the code — never silently swallow it.
            ASCIIColors.rich_print(code_clean)
        sys.stdout.flush()

    def _flush_markdown(self) -> None:
        """Flush any buffered Markdown state at end-of-stream.

        - Held-back partial fence chars are emitted as plain text.
        - An UNCLOSED fence is CLOSED and rendered — so a truncated stream
          never swallows code the model already wrote.
        - A fence whose language line never finished is emitted verbatim.
        """
        if self._md_partial:
            ASCIIColors.rich_print(self._md_partial, end="")
            sys.stdout.flush()
            self._md_partial = ""

        if self._md_state == "fence_open_line":
            # Opening ``` seen but language line never terminated. Emit raw.
            ASCIIColors.rich_print("```" + self._md_buffer, end="")
            sys.stdout.flush()
            self._md_buffer = ""
            self._md_lang = ""
            self._md_state = "text"
            return

        if self._md_state == "fence_body":
            # Unclosed fence — render the accumulated body as a code panel.
            self._render_code_block(self._md_lang, self._md_buffer)
            self._md_buffer = ""
            self._md_lang = ""
            self._md_state = "text"

    def _route_report_blocks(self, text: str) -> str:
        """Render streamed ``<report>…</report>`` blocks as a panel.

        The worker's structured report is machine hand-off, NOT prose — but it
        must still be VISIBLE to the user (it used to be swallowed silently by
        the tool-block filter). Chunk-split-safe: a block spanning several
        chunks is buffered until its closer arrives, then rendered once as a
        panel and removed from the prose stream.
        """
        if not text:
            return text

        from lollms_client.apps.finding_panel import render_report_panel

        buf = self._report_filter_buf + text
        self._report_filter_buf = ""
        visible: list[str] = []

        while buf:
            if self._report_in_block:
                idx = buf.lower().find("</report>")
                if idx == -1:
                    # Hold back only a tail that could be a split `</report>`
                    # closer; everything before it is settled report body.
                    closer = "</report>"
                    hold = 0
                    for i in range(len(buf)):
                        if closer.startswith(buf[i:].lower()):
                            hold = len(buf) - i
                            break
                    if hold:
                        self._report_body_buf += buf[:-hold]
                        self._report_filter_buf = buf[-hold:]
                    else:
                        self._report_body_buf += buf
                    break
                self._report_body_buf += buf[:idx]
                buf = buf[idx + len("</report>"):]
                self._report_in_block = False
                body = self._report_body_buf.strip()
                self._report_body_buf = ""
                if body:
                    self._flush_markdown()
                    print("")
                    render_report_panel(body)
                    sys.stdout.flush()
                continue

            idx = buf.lower().find("<report")
            if idx == -1:
                # Hold back ONLY a tail that could be the start of a split
                # `<report` opener (a suffix that is a true prefix of the tag).
                # Blindly keeping N chars would swallow and later re-order
                # legitimate prose (that scrambled post-report text).
                opener = "<report"
                hold = 0
                for i in range(len(buf)):
                    suffix = buf[i:].lower()
                    if opener.startswith(suffix):
                        hold = len(buf) - i
                        break
                if hold:
                    if len(buf) > hold:
                        visible.append(buf[:-hold])
                    self._report_filter_buf = buf[-hold:]
                else:
                    visible.append(buf)
                break
            visible.append(buf[:idx])
            buf = buf[idx:]
            gt = buf.find(">")
            if gt == -1:
                self._report_filter_buf = buf
                break
            buf = buf[gt + 1:]
            self._report_in_block = True
            self._report_body_buf = ""

        return "".join(visible)

    def _flush_report_blocks(self) -> None:
        """Release a dangling/unclosed report buffer at end-of-round."""
        from lollms_client.apps.finding_panel import render_report_panel

        tail = self._report_filter_buf
        self._report_filter_buf = ""
        if self._report_in_block:
            body = (self._report_body_buf + tail).strip()
            self._report_body_buf = ""
            self._report_in_block = False
            if body:
                self._flush_markdown()
                print("")
                render_report_panel(body)
                sys.stdout.flush()
            return
        if tail:
            # ordinary prose that merely looked like a tag start
            self._emit_prose_with_findings(tail)

    def _filter_tool_blocks(self, text: str) -> str:
        """Chunk-safe suppression of raw ``<tool …>…</tool>`` XML in the stream.

        Tool calls are rendered as their own panel; any residual XML that
        reaches the prose path (odd opener shape, parser short-circuit, mixed
        event mode) must never be printed — it can be an entire file payload.
        """
        if not text:
            return text
        flt = getattr(self, "_tool_block_filter", None)
        if flt is None:
            from lollms_client.lollms_agentic.harness import ReportStreamFilter
            flt = ReportStreamFilter()
            self._tool_block_filter = flt
        # ReportStreamFilter swallows both <tool>…</tool> and <report>…</report>.
        return flt.feed(text)

    def _flush_tool_block_filter(self) -> None:
        """Release any lookahead tail held by the tool-block filter.

        ``ReportStreamFilter.feed`` keeps the last ``len("<report")-1``
        characters of the stream in its buffer while it checks whether a
        tag is starting. At end-of-round nothing else will arrive, so those
        characters must be pushed through the normal prose path (they are
        ordinary text — no opener matched, or the filter would have consumed
        it).
        """
        flt = getattr(self, "_tool_block_filter", None)
        if flt is None:
            return
        try:
            tail = flt.flush()
        except Exception:
            tail = ""
        if not tail:
            return
        # The tail is plain prose (a real <tool>/<report> block would have
        # been consumed by the filter before we got here).
        self._emit_prose_with_findings(tail)

    def _emit_prose_with_findings(self, text: str) -> None:
        """Route streamed prose through the `<finding>` filter first.

        Closed ``<finding>`` blocks render as memory panels; the surrounding
        prose falls through to the Markdown fenced-code detector unchanged.
        """
        from lollms_client.apps.finding_panel import emit_segments

        segments = self._finding_filter.feed(text)
        emit_segments(
            segments,
            emit_text=lambda t: self._emit_markdown_chunk(t),
            emit_finding=self._render_finding,
        )

    def _flush_findings(self) -> None:
        """Release any half-written finding tag as plain text at end-of-round."""
        from lollms_client.apps.finding_panel import emit_segments

        segments = self._finding_filter.flush()
        emit_segments(
            segments,
            emit_text=lambda t: self._emit_markdown_chunk(t),
            emit_finding=self._render_finding,
        )

    def _render_finding(self, finding) -> None:
        """Print one parsed `<finding>` block as a panel."""
        from lollms_client.apps.finding_panel import render_finding_panel

        self._flush_markdown()
        print("")
        render_finding_panel(finding)
        sys.stdout.flush()

    def _emit_markdown_chunk(self, text: str) -> None:
        """Emit a streamed Markdown chunk, detecting ``` fenced code blocks.

        Prose outside fences streams chunk-by-chunk for instant feedback.
        Fences buffer their body and render as a ``rich.syntax.Syntax``
        panel when the closing ``` arrives.

        Handles a fence delimiter split across two chunks (`` ` `` + `` `` ``)
        by holding back up to two trailing chars until the sequence resolves.
        """
        if not text:
            return
        buffer = self._md_partial + text
        self._md_partial = ""

        i = 0
        n = len(buffer)
        while i < n:
            # ── Inside a fenced code block ──
            if self._md_state == "fence_body":
                idx = buffer.find("```", i)
                if idx == -1:
                    tail = buffer[i:]
                    if tail.endswith("``"):
                        self._md_buffer += tail[:-2]
                        self._md_partial = tail[-2:]
                    elif tail.endswith("`"):
                        self._md_buffer += tail[:-1]
                        self._md_partial = tail[-1:]
                    else:
                        self._md_buffer += tail
                    return
                self._md_buffer += buffer[i:idx]
                self._render_code_block(self._md_lang, self._md_buffer)
                self._md_buffer = ""
                self._md_lang = ""
                self._md_state = "text"
                i = idx + 3
                continue

            # ── Waiting for the opening fence's language line (first newline) ──
            if self._md_state == "fence_open_line":
                nl = buffer.find("\n", i)
                if nl == -1:
                    self._md_buffer += buffer[i:]
                    return
                self._md_lang = (self._md_buffer + buffer[i:nl]).strip()
                self._md_buffer = ""
                self._md_state = "fence_body"
                i = nl + 1
                continue

            # ── Normal prose: scan for an opening fence ──
            idx = buffer.find("```", i)
            if idx == -1:
                tail = buffer[i:]
                if tail.endswith("``"):
                    if tail[:-2]:
                        ASCIIColors.rich_print(tail[:-2], end="")
                        sys.stdout.flush()
                    self._md_partial = tail[-2:]
                elif tail.endswith("`"):
                    if tail[:-1]:
                        ASCIIColors.rich_print(tail[:-1], end="")
                        sys.stdout.flush()
                    self._md_partial = tail[-1:]
                elif tail:
                    ASCIIColors.rich_print(tail, end="")
                    sys.stdout.flush()
                return

            before = buffer[i:idx]
            if before:
                ASCIIColors.rich_print(before, end="")
                sys.stdout.flush()
            self._md_state = "fence_open_line"
            self._md_buffer = ""
            self._md_lang = ""
            i = idx + 3

    def flush(self):
        """Flushes any pending buffers, rendering unclosed tags as raw text.

        Any pending Markdown fence state is finalised first so an unclosed
        fenced code block is still shown to the user (rather than silently
        dropped or left as raw backticks).
        """
        self._stop_live_artifact_panel()
        # Flush the report + tool-block lookahead filters BEFORE the
        # markdown/finding flushes: they hold back trailing characters while
        # waiting to see whether a tag is starting. Without this flush the last
        # few characters of EVERY round were silently dropped (e.g. "Let me
        # create the icon module fi").
        self._flush_report_blocks()
        self._flush_tool_block_filter()
        self._flush_markdown()
        self._flush_findings()
        self._first_token_printed = False
        if self._in_processing and self._processing_buffer:
            ASCIIColors.rich_print(self._processing_buffer, end="")
            self._processing_buffer = ""
            self._in_processing = False

    def __call__(self, chunk: str, msg_type: Any = None, meta: dict | None = None) -> bool:
        if msg_type is None:
            msg_type = MSG_TYPE.MSG_TYPE_CHUNK

        if msg_type == MSG_TYPE.MSG_TYPE_NEW_MESSAGE:
            ASCIIColors.rich_print("\n[bold green]🤖 Generating...[/bold green]")
            sys.stdout.flush()
            return True

        if msg_type == MSG_TYPE.MSG_TYPE_ROUND_START:
            round_id = meta.get("round_id", 1) if meta else 1
            max_r = meta.get("max_rounds", self.config.max_reasoning_steps) if meta else self.config.max_reasoning_steps
            # Finalise any Markdown fence state AND release the report/tool
            # lookahead tails from the previous round, so nothing is silently
            # swallowed at a round boundary.
            self._flush_report_blocks()
            self._flush_tool_block_filter()
            self._flush_markdown()
            self._flush_findings()
            self._md_state = "text"
            self._md_partial = ""
            self._md_buffer = ""
            self._md_lang = ""
            agent_name = meta.get("agent_name", "") if meta else ""
            agent_role = meta.get("agent_role", "") if meta else ""
            model_name = meta.get("model_name", "") if meta else ""
            if agent_name or model_name:
                _who_parts = []
                if agent_role:
                    _who_parts.append(agent_role)
                if agent_name:
                    _who_parts.append(agent_name)
                _who = " · ".join(_who_parts)
                _model = f" · model `{model_name}`" if model_name else ""
                ASCIIColors.rich_print(
                    f"\n[dim]── Round {round_id}/{max_r} · {_who}{_model} ──[/dim]"
                )
            else:
                ASCIIColors.rich_print(f"\n[dim]── Round {round_id}/{max_r} ──[/dim]")
            sys.stdout.flush()
            self._rendered_artefact_ends.clear()
            self._rendered_artefact_starts.clear()
            try:
                if getattr(self, "_tool_start_deduper", None) is not None:
                    self._tool_start_deduper.reset()
            except Exception:
                pass
            return True

        if msg_type == MSG_TYPE.MSG_TYPE_ROUND_END:
            # Make sure no spinner is left behind if the round ended abruptly
            # (a tool that never emitted TOOL_END still has the spinner up).
            try:
                self._tool_spinner.stop()
            except Exception:
                pass
            # Surface a clear warning if a tool started but never emitted its
            # TOOL_END — the user otherwise stares at silence (the acrobat_clone
            # cargo-build case: progress lines printed, then nothing).
            try:
                _pending = getattr(self, "_pending_tool_calls", None)
                if _pending:
                    _still = ", ".join(sorted(set(_pending.values())))
                    ASCIIColors.warning(
                        f"[LCP] Round ended with no result for started tool(s): "
                        f"{_still}. The tool may have been backgrounded/timed out; "
                        f"re-run it or check the background job."
                    )
                    _pending.clear()
            except Exception:
                pass
            # Close any dangling fenced block / report buffer before the round ends.
            self._flush_report_blocks()
            self._flush_markdown()
            return True

        if msg_type in [
            MSG_TYPE.MSG_TYPE_TOOL_START,
            MSG_TYPE.MSG_TYPE_TOOL_END,
            MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START,
            MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END,
            MSG_TYPE.MSG_TYPE_ARTEFACT_SYMBOL_DETECTED,
            MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE,
            MSG_TYPE.MSG_TYPE_SCRATCHPAD_UPDATE,
            MSG_TYPE.MSG_TYPE_SKILL_DONE,
            MSG_TYPE.MSG_TYPE_WORKER_SPAWN_START,
            MSG_TYPE.MSG_TYPE_WORKER_SPAWN_END,
        ]:
            if meta and meta.get("tool_name") == "pending":
                return True
            if meta and meta.get("status") == "streaming" and not meta.get("files"):
                return True
            if msg_type == MSG_TYPE.MSG_TYPE_TOOL_END and meta and meta.get("stream_complete") and "success" not in meta:
                return True
            if msg_type == MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START and meta:
                title_val = meta.get("title")
                start_key = title_val or "artifact"
                if start_key in self._rendered_artefact_starts:
                    return True
                self._rendered_artefact_starts.add(start_key)
            if msg_type == MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END and meta:
                title_val = meta.get("title")
                is_patch_val = meta.get("is_patch")
                end_key = (title_val, is_patch_val)
                if end_key in self._rendered_artefact_ends:
                    return True
                self._rendered_artefact_ends.add(end_key)

            self._processing_buffer = ""
            self._in_processing = False
            self._render_callback_event(msg_type, meta)
            return True

        if msg_type == MSG_TYPE.MSG_TYPE_CHUNK:
            if meta and meta.get("tool_progress"):
                stream_name = meta.get("stream", "stdout")
                prefix_color = "dim" if stream_name == "stdout" else "red"
                # Erase spinner → print the progress line → resume spinner
                # (keeps the user informed without line corruption).
                try:
                    self._tool_spinner.pause()
                except Exception:
                    pass
                ASCIIColors.rich_print(f"  [{prefix_color}]│[/{prefix_color}] {_clean_str(chunk)}")
                sys.stdout.flush()
                try:
                    self._tool_spinner.resume()
                except Exception:
                    pass
                return True
            elif meta and meta.get("was_processed"):
                # In callback mode, structured events handle UI panels; discard raw processing chunks
                return True
            elif meta and meta.get("live_tool_chunk"):
                return True
            elif meta and meta.get("live_artifact_chunk"):
                art_title = "artifact"
                art_lang = ""
                if isinstance(meta, dict):
                    art_title = meta.get("artifact_title", art_title)
                    art_lang = meta.get("artifact_lang", art_lang)

                clean_chunk = chunk
                if "<<<<<<< SEARCH" in clean_chunk:
                    clean_chunk = clean_chunk.replace("<<<<<<< SEARCH", "[🔍 SEARCH]")
                if "=======" in clean_chunk:
                    clean_chunk = clean_chunk.replace("=======", "[✏️ REPLACE]")
                if ">>>>>>> REPLACE" in clean_chunk:
                    clean_chunk = clean_chunk.replace(">>>>>>> REPLACE", "[✅ END REPLACE]")

                self._update_live_artifact_panel(clean_chunk, fallback_title=art_title, fallback_lang=art_lang)
                return True
            else:
                # NEVER drop the whole chunk just because it carries a control
                # tag: the LLM routinely emits prose and a closing `<end/>` (or
                # `<done/>`) in the SAME streamed chunk. Dropping the chunk
                # truncated the model's sentence mid-word. Strip ONLY the tag
                # itself and forward the surrounding bare text untouched.
                clean_chunk = re.sub(
                    r'<\s*/?\s*(?:done|end)\b[^>]*?/?\s*>',
                    '',
                    chunk,
                    flags=re.IGNORECASE,
                )

                # Strip stray processing tags/comments (the body still flows as
                # ordinary prose; only the machine syntax disappears).
                clean_chunk = re.sub(r'</?processing[^>]*>', '', clean_chunk, flags=re.IGNORECASE)
                clean_chunk = re.sub(r'<!--\s*status:[^>]*-->', '', clean_chunk, flags=re.IGNORECASE)

                # Blocks rendered with their own panel vs. blocks only hidden:
                #   <report>…</report>  → Report panel (visible hand-off)
                #   <tool …>…</tool>     → hidden (its panel is emitted elsewhere)
                clean_chunk = self._route_report_blocks(clean_chunk)
                clean_chunk = self._filter_tool_blocks(clean_chunk)

                if not clean_chunk:
                    return True

                if not getattr(self, '_first_token_printed', False):
                    self._first_token_printed = True
                # Tiered-memory `<finding>` tags become a panel; the remaining
                # prose goes to the fenced-code-block detector so ```lang…```
                # renders as a syntax-highlighted panel instead of raw text.
                self._emit_prose_with_findings(clean_chunk)
        elif msg_type == MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK:
            ASCIIColors.rich_print(f"[dim]{chunk}[/dim]", end="")
            sys.stdout.flush()
        elif msg_type == MSG_TYPE.MSG_TYPE_INFO:
            if meta and meta.get("voice_user_transcript"):
                # Voice mode: show the user's transcription in the stream.
                ASCIIColors.rich_print(
                    f"[bold cyan]🎤 You:[/bold cyan] {chunk}"
                )
                sys.stdout.flush()
                return True
            if meta and meta.get("tool_progress"):
                stream_name = meta.get("stream", "stdout")
                prefix_color = "dim" if stream_name == "stdout" else "red"
                try:
                    self._tool_spinner.pause()
                except Exception:
                    pass
                ASCIIColors.rich_print(f"  [{prefix_color}]│[/{prefix_color}] {chunk}")
                sys.stdout.flush()
                try:
                    self._tool_spinner.resume()
                except Exception:
                    pass
                return True
            elif meta and meta.get("done_intercepted"):
                self._stop_live_artifact_panel()
                # Finalise any open fenced code block BEFORE drawing the
                # completion rule so the rendered panel is not overwritten.
                self._flush_markdown()
                print()
                ASCIIColors.rule("[bold green]✅ Task Completed (<done/>)[/bold green]")
                sys.stdout.flush()
                return True
            elif meta and meta.get("type") == "effort_change":
                lvl = meta.get("level", "")
                ASCIIColors.rich_print(f"\n[cyan]⚡ Dynamic effort scaled to: [bold yellow]{lvl.upper()}[/bold yellow][/cyan]")
                sys.stdout.flush()
                return True
            elif meta and meta.get("type") == "project_memory_updated":
                facts = meta.get("facts") or []
                ASCIIColors.rich_print(
                    f"\n[bold cyan]🧠 Project memory updated ({len(facts)}):[/bold cyan]"
                )
                for f in facts:
                    ASCIIColors.rich_print(f"  [cyan]•[/cyan] {f}")
                sys.stdout.flush()
                return True
            else:
                ASCIIColors.rich_print(f"\n[blue][INFO] {chunk}[/blue]")
                sys.stdout.flush()
                return True
    

def _display_context_status(personality: LollmsPersonality, client: LollmsClient):
    """Calculates and displays the current context fill status as a Rich panel."""
    ctx_status = get_context_fill_status(personality, client)
    if ctx_status:
        used = ctx_status["used_tokens"]
        max_t = ctx_status["max_tokens"]
        pct = ctx_status["fill_percentage"]

        status_color = "green"
        if pct > 85.0:
            status_color = "red"
        elif pct > 65.0:
            status_color = "yellow"

        status_content = (
            f"[cyan]Used Tokens:[/cyan] {used:,} / {max_t:,}\n"
            f"[cyan]Context Fill:[/cyan] [{status_color}]{pct:.1f}%[/{status_color}]"
        )
        ASCIIColors.panel(status_content, title="[bold blue]📊 Context Status[/bold blue]", border_style="blue")
    else:
        ASCIIColors.yellow("  Context status unavailable.")


def display_result(result: dict[str, Any], config: CodeAgentConfig, elapsed: float):
    ASCIIColors.rule("[bold cyan]📊 SESSION REPORT[/bold cyan]")

    summary_rows = [
        ["Total rounds", str(result.get('rounds', 0))],
        ["Tool calls", str(len(result.get('tool_calls', [])))],
        ["Was cancelled", str(result.get('was_cancelled', False))],
        ["Elapsed time", f"{elapsed:.1f}s"],
        ["Temperature", str(config.temperature)],
        ["Effort", 'Dynamic (auto)' if config.dynamic_effort else (config.reasoning_effort or 'default')]
    ]

    # ── Multi-agent artefacts: attachments, worker reports, findings ─────────
    _ma_attachments = result.get("attachments") or []
    if _ma_attachments:
        ASCIIColors.rule("[bold cyan]📎 Attachments (referenced by id)[/bold cyan]")
        att_table = ASCIIColors.table(
            "Id", "Label", "Size", "Path",
            rows=[[a.get("id", "?"), a.get("label", ""),
                   f"{a.get('size_bytes', 0):,} B", str(a.get("path", ""))[:70]]
                  for a in _ma_attachments],
            title="[bold cyan]📎 Attachments[/bold cyan]", box="round",
        )
        ASCIIColors.rich_print(att_table)

    _ma_workers = result.get("workers") or []
    if _ma_workers:
        ASCIIColors.rule("[bold cyan]🧑‍🔧 Workers[/bold cyan]")
        wk_table = ASCIIColors.table(
            "Worker", "Role", "Model", "Rounds", "Status", "Report",
            rows=[[w.get("name", "?"), w.get("role", ""), w.get("model", "") or "default",
                   f"{w.get('rounds', 0)}/{w.get('budget', 0)}",
                   "✅" if w.get("success") else "❌",
                   str(w.get("report_digest", ""))[:60].replace("\n", " ")]
                  for w in _ma_workers],
            title="[bold cyan]🧑‍🔧 Workers[/bold cyan]", box="round",
        )
        ASCIIColors.rich_print(wk_table)

    _ma_findings = result.get("findings_detail") or []
    if _ma_findings:
        ASCIIColors.rule("[bold cyan]🔎 Findings Index[/bold cyan]")
        for f in _ma_findings:
            ASCIIColors.rich_print(
                f"[bold cyan]{f.get('id', '?')}[/bold cyan] "
                f"[bold]{f.get('title', '')}[/bold]"
                f"  [dim]({f.get('source', '')})[/dim]"
            )
            body = str(f.get("content", "")).strip()
            if body:
                preview = body if len(body) <= 1200 else body[:1200] + "\n… [truncated]"
                ASCIIColors.rich_print(preview)

    # Multi-agent turns auto-gate unsafe actions (the orchestrator validates
    # instead of interrupting the human) — surface the audit trail.
    audit = result.get("audit")
    if isinstance(audit, dict) and audit.get("total"):
        audit_rows = []
        for e in audit.get("entries", [])[:40]:
            verdict = "ALLOW" if e.get("decision") == "allow" else "REJECT"
            audit_rows.append([verdict, str(e.get("actor", "")),
                               str(e.get("target", ""))[:70], str(e.get("reason", ""))[:60]])
        audit_table = ASCIIColors.table(
            "Verdict", "Actor", "Action", "Reason",
            rows=audit_rows,
            title="[bold cyan]🛡 Security Audit (auto-gated actions)[/bold cyan]",
            box="round",
        )
        ASCIIColors.rich_print(audit_table)
        ASCIIColors.info(
            f"  {audit.get('allowed', 0)} allowed, {audit.get('rejected', 0)} rejected "
            f"by the orchestrator (no human prompt was issued)."
        )

    ctx_health = result.get("context_health")
    if ctx_health and ctx_health.get("max_tokens", 0) > 0:
        used = ctx_health.get("used_tokens", 0)
        max_t = ctx_health.get("max_tokens", 0)
        pct = ctx_health.get("fill_percentage", 0.0)
        summary_rows.append(["Context used", f"{used:,} / {max_t:,} tokens"])
        summary_rows.append(["Context fill", f"{pct:.1f}%"])

    summary_table = ASCIIColors.table(
        "Metric", "Value",
        rows=summary_rows,
        title="[bold]Execution Summary[/bold]",
        box="round"
    )
    ASCIIColors.rich_print(summary_table)

    if config.show_workspace_changes and result.get("workspace_changes"):
        changes_table = ASCIIColors.table(
            "Action", "Path", "Size",
            rows=[[c.get("action", "?"), c.get("path", "?"), f"{c.get('size', 0):,} bytes"] for c in result["workspace_changes"]],
            title="[bold green]📁 Workspace Changes[/bold green]",
            box="round"
        )
        ASCIIColors.rich_print(changes_table)

    if config.show_skills and (result.get("skills_created") or result.get("skills_updated")):
        skills_table = ASCIIColors.table(
            "Action", "Skill",
            rows=([["Created", s] for s in result.get("skills_created", [])] + 
                  [["Updated", s] for s in result.get("skills_updated", [])]),
            title="[bold yellow]🎓 Skills Activity[/bold yellow]",
            box="round"
        )
        ASCIIColors.rich_print(skills_table)

    if result.get("sub_agents_spawned", 0) > 0:
        ASCIIColors.magenta(f"\n  🧠 Sub-agents spawned: {result['sub_agents_spawned']}")

    if result.get("model_switches"):
        ASCIIColors.blue(f"  🔄 Model switches: {result['model_switches']}")


def run_noninteractive(personality: LollmsPersonality, client: LollmsClient, task: str, config: CodeAgentConfig, output: Optional[str] = None, print_: bool = False) -> int:
    """
    Runs a single non-interactive agentic turn for the `run` subcommand.

    Mirrors run_single_prompt's personality.chat(...) call but with a silent
    streaming callback (clean stdout). Captures the final AI text and writes it
    to `output` and/or prints it if `print_` is set. Returns 0 on success,
    130 if cancelled, 1 on fatal error.
    """
    cli_confirm_handler = make_cli_confirm_handler(config)

    def _silent_stream(*a, **k) -> bool:
        return True

    try:
        result = _run_cli_turn(
            personality, client, config, task, _silent_stream,
            {
                "max_reasoning_steps": config.max_reasoning_steps,
                "temperature": config.temperature,
                "n_predict": config.max_tokens_per_turn,
                "context_compaction_threshold": config.context_compaction_threshold,
                "enable_artefacts": True,
                "use_internal_history": False,
                "enable_shell": config.enable_shell_execution,
                "enable_python_exec": True,
                "enable_workspace_tools": True,
                "event_mode": EventMode.FULL_CALLBACK_MODE,
                "enforce_end_tag": True,
                "shell_autonomy_level": config.shell_autonomy_level,
                "python_autonomy_level": config.shell_autonomy_level,
                "auto_approve_python": getattr(config, "auto_approve_python", False),
                "confirm_handler": cli_confirm_handler,
                "debug": config.debug,
                "debug_export": config.debug,
                "reasoning_effort": config.reasoning_effort,
                "dynamic_effort": config.dynamic_effort,
            },
        )
    except KeyboardInterrupt:
        if hasattr(client, "cancel"):
            client.cancel()
        ASCIIColors.yellow("\n\n⚠️  Generation cancelled by user.")
        return 130
    except (RuntimeError, ValueError, OSError, ConnectionError) as e:
        if config.debug:
            trace_exception(e)
        ASCIIColors.red(f"\n\n💥 Fatal error: {e}")
        return 1

    response = result.get("response", "")

    if output:
        try:
            out_path = Path(output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(response, encoding="utf-8")
            ASCIIColors.green(f"📄 Final output saved to: {out_path}")
        except OSError as e:
            ASCIIColors.red(f"Failed to write output file '{output}': {e}")
            return 1

    if print_:
        print(response)

    return 0 if not result.get("was_cancelled") else 130


def _handle_instances_command(args) -> int:
    """
    Dispatches the `instances` subcommand to the InstanceManager.

    NOTE: The CLI `instances` command runs in a single process, so its
    in-memory registry is per-invocation. For cross-process orchestration,
    use the `lollms-code-instances` console script or the InstanceManager class
    in-process (see docs/LOLLMS_CODE_SHELL_USAGE.md §5).
    """
    from lollms_client.apps.lollms_code.instance_manager import InstanceManager

    mgr = InstanceManager()
    action = getattr(args, "action", None)

    if action == "spawn":
        task = getattr(args, "task", None)
        if not task:
            ASCIIColors.red("spawn requires a task argument.")
            return 2
        try:
            inst = mgr.spawn(
                task=task,
                config=getattr(args, "config", None),
                output=getattr(args, "output", None),
                workspace=getattr(args, "workspace", None),
                llm_profile=getattr(args, "llm_profile", None),
            )
        except (ValueError, RuntimeError) as e:
            ASCIIColors.red(f"Failed to spawn instance: {e}")
            return 1
        ASCIIColors.green(f"✅ Spawned instance {inst.id} (pid {inst.pid}) for task: {task[:60]}")
        if getattr(args, "wait", False):
            try:
                code = mgr.wait(inst.id)
            except subprocess.TimeoutExpired:
                ASCIIColors.yellow("Instance did not finish within the timeout.")
                return 124
            ASCIIColors.green(f"Instance {inst.id} finished with code {code}.")
            return int(code or 0)
        return 0

    if action == "list":
        import json
        print(json.dumps(mgr.status(), indent=2))
        return 0

    if action == "kill":
        target = getattr(args, "instance_id", None)
        if target in (None, "", "all"):
            killed = mgr.kill_all()
            ASCIIColors.green(f"Killed {killed} instance(s).")
        else:
            ok = mgr.kill(target)
            if ok:
                ASCIIColors.green(f"Killed instance {target}.")
            else:
                ASCIIColors.yellow(f"Instance {target} was not alive or not found.")
        return 0

    if action == "wait":
        target = getattr(args, "instance_id", None)
        if not target:
            targets = [i.id for i in mgr.all_instances]
        else:
            targets = [target]
        codes = []
        for t in targets:
            try:
                codes.append(mgr.wait(t))
            except (KeyError, subprocess.TimeoutExpired) as e:
                ASCIIColors.yellow(f"Could not wait for {t}: {e}")
                codes.append(None)
        done = [c for c in codes if c is not None]
        return 0 if done and all(c == 0 for c in done) else 1

    ASCIIColors.red(f"Unknown instances action: {action}")
    return 2


def run_single_prompt(personality: LollmsPersonality, client: LollmsClient, prompt: str, config: CodeAgentConfig) -> int:
    _index_workspace_with_progress(personality, client)

    if config.debug:
        dump_startup_context(personality, client)

    # Use project-local prompt history for REPL tracking
    prompt_history_file = get_workspace_prompt_history_file(config.workspace_path)
    history = PersistentHistory(prompt_history_file, debug=config.debug)
    history.add(prompt)

    renderer = StreamRenderer(config)

    steps_disp = "∞ (Infinite ⚠️)" if config.max_reasoning_steps <= 0 else str(config.max_reasoning_steps)
    effort_disp = 'Dynamic (auto)' if config.dynamic_effort else (config.reasoning_effort or 'default')
    # Same profile ↔ mounted-model consistency contract as the REPL header:
    # show what the binding actually mounted, and flag divergence from the
    # profile's declared model so the user never sees a contradictory panel.
    _mounted_single = getattr(getattr(client, "llm", None), "model_name", None) or ""
    _expected_single = config.active_model_name or ""
    if _mounted_single and _expected_single and _mounted_single != _expected_single:
        _model_line = (
            f"{_mounted_single}  [bold red](⚠ mounted ≠ profile '{_expected_single}')[/bold red]"
        )
    else:
        _model_line = _mounted_single or _expected_single
    config_panel_content = (
        f"[cyan]Workspace:[/cyan] {config.workspace_path}\n"
        f"[cyan]Handbag:[/cyan]   {personality.name} ({Path(config.handbag_path).name})\n"
        f"[cyan]Profile:[/cyan]    {config.active_profile_alias}\n"
        f"[cyan]Model:[/cyan]      {_model_line}\n"
        f"[cyan]Binding:[/cyan]    {config.active_binding_name}\n"
        f"[cyan]Max steps:[/cyan]  {steps_disp}\n"
        f"[cyan]Temperature:[/cyan]{config.temperature}\n"
        f"[cyan]Effort:[/cyan]     {effort_disp}\n"
        f"[cyan]Memory:[/cyan]     {'enabled' if config.enable_memory else 'disabled'}\n"
        f"[cyan]Skills:[/cyan]     {config.skills_mode}\n"
        f"[cyan]Sub-agents:[/cyan] {'enabled' if config.enable_sub_agents else 'disabled'}"
    )
    ASCIIColors.panel(config_panel_content, title=f"[bold green]🚀 lollms_code v{APP_VERSION}[/bold green]", border_style="green")
    
    ASCIIColors.panel(f"[magenta]{prompt[:200]}{'...' if len(prompt) > 200 else ''}[/magenta]", title="[bold]📝 Task[/bold]", border_style="magenta")
    
    # ── 📂 WORKSPACE STATS ──
    ws_stats = get_workspace_stats(personality)
    if ws_stats["total_indexed"] > 0:
        stats_content = (
            f"[cyan]Indexed Files:[/cyan] {ws_stats['total_indexed']}\n"
            f"[cyan]Loaded in Context:[/cyan] {ws_stats['total_loaded']}"
        )
        ASCIIColors.panel(stats_content, title="[bold blue]📂 Workspace Telemetry[/bold blue]", border_style="blue")
        
        if ws_stats["loaded_files"]:
            _render_files_table(ws_stats["loaded_files"], "Pre-loaded Context Files [C]")

        if config.max_reasoning_steps <= 0:
            ASCIIColors.panel(
                "[bold yellow]⚠️ WARNING: Infinite reasoning steps active (max_steps <= 0)![/bold yellow]\n"
                "[dim]The agent will run indefinitely until <done/> is emitted or interrupted.\n"
                "Monitor API usage and token consumption closely.[/dim]",
                title="[bold red]⚠️ Unbounded Execution Mode[/bold red]",
                border_style="yellow"
            )

    ASCIIColors.rule("[bold]🤖 Agent output[/bold]")

    start_time = time.time()
    ASCIIColors.rich_print("") # Ensure output starts on a new line

    renderer._first_token_printed = False

    def _signal_handler(sig, frame):
        ASCIIColors.yellow("\n\n⚠️  Interrupt received. Cancelling generation...")
        if hasattr(client, 'cancel'):
            client.cancel()

    signal.signal(signal.SIGINT, _signal_handler)

    cli_confirm_handler = make_cli_confirm_handler(config)
    try:
        result = _run_cli_turn(
            personality, client, config, prompt, renderer,
            {
                "max_reasoning_steps": config.max_reasoning_steps,
                "temperature": config.temperature,
                "n_predict": config.max_tokens_per_turn,
                "context_compaction_threshold": config.context_compaction_threshold,
                "enable_artefacts": True,
                "use_internal_history": False,
                "enable_shell": config.enable_shell_execution,
                "enable_python_exec": True,
                "enable_workspace_tools": True,
                "event_mode": EventMode.FULL_CALLBACK_MODE,
                "enforce_end_tag": True,
                "shell_autonomy_level": config.shell_autonomy_level,
                "python_autonomy_level": config.shell_autonomy_level,
                "auto_approve_python": getattr(config, "auto_approve_python", False),
                "confirm_handler": cli_confirm_handler,
                "debug": config.debug,
                "debug_export": config.debug,
                "reasoning_effort": config.reasoning_effort,
                "dynamic_effort": config.dynamic_effort,
            },
        )
    except KeyboardInterrupt:
        if hasattr(client, 'cancel'):
            client.cancel()
        ASCIIColors.yellow("\n\n⚠️  Generation cancelled by user.")
        return 130
    except (RuntimeError, ValueError, OSError, ConnectionError) as e:
        if config.debug:
            trace_exception(e)
        ASCIIColors.red(f"\n\n💥 Fatal error: {e}")
        return 1

    # Flush the renderer to ensure any unclosed tags are printed
    renderer.flush()

    # Save the updated conversation history to the project directory
    if hasattr(personality, "_project_history_file"):
        personality.save_history_to_disk(personality._project_history_file)

    elapsed = time.time() - start_time
    display_result(result, config, elapsed)

    ASCIIColors.panel(result.get("response", ""), title="[bold cyan]📝 FINAL OUTPUT[/bold cyan]", border_style="cyan")

    return 0 if not result.get("was_cancelled") else 130


def get_context_fill_status(personality: LollmsPersonality, client: LollmsClient) -> dict[str, Any] | None:
    """Safely calculates the full context fill status, including memories and loaded files."""
    try:
        max_ctx = client.get_ctx_size() or 0
        if max_ctx <= 0:
            return None

        breakdown = {
            "system_prompt": 0,
            "workspace_tree": 0,
            "loaded_files": 0,
            "scratchpad": 0,
            "active_memories": 0
        }

        active_tools = personality._discover_tools(None, [])
        full_system_prompt = personality._build_system_prompt(active_tools)
        breakdown["system_prompt"] = client.count_tokens(full_system_prompt) or 0

        ws_ctx = personality._build_workspace_context_block()
        if ws_ctx:
            breakdown["workspace_tree"] = client.count_tokens(ws_ctx) or 0

        scratchpad_ctx = personality._build_scratchpad_context()
        if scratchpad_ctx:
            breakdown["scratchpad"] = client.count_tokens(scratchpad_ctx) or 0

        if hasattr(personality, "_artefact_manager") and personality._artefact_manager:
            from lollms_client.lollms_artefact import ArtefactVisibility
            all_arts = personality._artefact_manager._get_all_raw()
            loaded_files_tokens = 0
            for art in all_arts:
                if art.get("visibility") == ArtefactVisibility.FULL:
                    content = art.get("content", "")
                    if content and not art.get("title", "").endswith("::images"):
                        loaded_files_tokens += client.count_tokens(content) or 0
            breakdown["loaded_files"] = loaded_files_tokens

        if hasattr(personality, "memory_manager") and personality.memory_manager:
            try:
                mem_zone = personality.memory_manager.build_working_zone()
                if mem_zone:
                    breakdown["active_memories"] = client.count_tokens(mem_zone) or 0
            except (AttributeError, RuntimeError, ValueError) as e:
                ASCIIColors.warning(f"Failed to compute memory token count: {e}")

        try:
            from lollms_client.apps.lollms_code.sub_workspace import SubWorkspaceManager
            sub_ws = SubWorkspaceManager(personality._resolved_workspace)
            if sub_ws.has_files():
                block = sub_ws.build_context_block()
                if block:
                    breakdown["sub_workspace"] = client.count_tokens(block) or 0
        except Exception:
            pass

        used_tokens = sum(breakdown.values())
        fill_pct = round((used_tokens / max_ctx) * 100, 1)

        return {
            "used_tokens": used_tokens,
            "max_tokens": max_ctx,
            "fill_percentage": fill_pct,
            "breakdown": breakdown
        }
    except (AttributeError, RuntimeError, ValueError, OSError) as e:
        ASCIIColors.warning(f"Failed to compute context fill status: {e}")
        return None
    
def dump_startup_context(personality: LollmsPersonality, client: LollmsClient):
    """
    🐛 DEBUG INSTRUMENTATION: Writes the initial system prompt and active tools
    to a debug log BEFORE the agentic loop begins. This captures the "Zero State"
    for diagnosing initialization hangs or context bloat.
    """
    if not getattr(personality, 'debug_mode', False):
        return

    try:
        ws_path = personality._resolved_workspace
        if not ws_path:
            return

        debug_dir = ws_path / ".lollms/lollms_code" / "_debug_dumps"
        debug_dir.mkdir(parents=True, exist_ok=True)

        for item in debug_dir.iterdir():
            if item.is_file():
                try:
                    item.unlink()
                except OSError as e:
                    ASCIIColors.warning(f"Failed to remove debug file {item.name}: {e}")
            elif item.is_dir():
                try:
                    shutil.rmtree(str(item))
                except OSError as e:
                    ASCIIColors.warning(f"Failed to remove debug directory {item.name}: {e}")

        debug_log_path = debug_dir / "startup_context.log"

        active_tools = personality._discover_tools(None, [])
        full_system_prompt = personality._build_system_prompt(active_tools)

        # Capture Memory and Scratchpad context if they exist
        mem_ctx = ""
        if hasattr(personality, '_build_user_profile_context'):
            mem_ctx += personality._build_user_profile_context()
        if hasattr(personality, '_build_scratchpad_context'):
            mem_ctx += personality._build_scratchpad_context()

        with open(debug_log_path, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("🐛 [DEBUG] STARTUP CONTEXT DUMP (ZERO-STATE)\n")
            f.write("=" * 80 + "\n\n")

            f.write("--- ACTIVE TOOLS ---\n")
            f.write("\n".join(
                f"- {t_name}: {t_spec.get('description', '')[:100]}"
                for t_name, t_spec in active_tools.items()
            ))
            f.write("\n\n")

            f.write("--- FULL SYSTEM PROMPT (STABLE PREFIX) ---\n")
            f.write(full_system_prompt + "\n\n")

            if mem_ctx.strip():
                f.write("--- MEMORY & SCRATCHPAD CONTEXT ---\n")
                f.write(mem_ctx + "\n\n")

            f.write("--- WORKSPACE CONTEXT SNAPSHOT ---\n")
            ws_ctx = personality._build_workspace_context_block()
            f.write(ws_ctx + "\n\n")

            f.write("=" * 80 + "\n")
            f.write("📊 CONTEXT STATS\n")
            f.write("=" * 80 + "\n")
            ctx_stats = get_context_fill_status(personality, client)
            if ctx_stats:
                f.write(f"Used Tokens: {ctx_stats['used_tokens']:,}\n")
                f.write(f"Max Tokens:  {ctx_stats['max_tokens']:,}\n")
                f.write(f"Fill %:      {ctx_stats['fill_percentage']}%\n")
            else:
                f.write("Context stats unavailable.\n")

        ASCIIColors.info(f"[CLI] 🐛 Startup context dumped to: {debug_log_path}")
    except (AttributeError, OSError, RuntimeError, ValueError) as e:
        ASCIIColors.warning(f"[CLI] Failed to dump startup context: {e}")

#: Memory tiers exposed by /forget (label, key, description).
_FORGET_TIERS = (
    ("U", "user", "USER memory — global, cross-project (about you)"),
    ("P", "personality", "PERSONALITY memory — this persona's own experience"),
    ("J", "project", "PROJECT memory — this workspace/project"),
)


def _confirm_wipe_all(personality) -> None:
    """Ask for the explicit CONFIRM WIPE and wipe every memory area."""
    ASCIIColors.red("\n  ⚠️  WARNING: You are about to PERMANENTLY DELETE ALL agent memories.")
    ASCIIColors.red("  This includes user preferences, learned facts, and episodic history.")
    ASCIIColors.yellow("  Type 'CONFIRM WIPE' to proceed, or anything else to abort.")
    try:
        confirm = input("  ❓ Confirmation> ").strip()
    except (EOFError, KeyboardInterrupt):
        ASCIIColors.yellow("\n  ❌ Wipe aborted.")
        return
    if confirm == "CONFIRM WIPE":
        if hasattr(personality, "wipe_all_memories") and personality.wipe_all_memories():
            ASCIIColors.red("  🧠 All episodic and associative memories have been permanently wiped.")
        else:
            ASCIIColors.yellow("  Memory manager not initialized or failed to wipe.")
    else:
        ASCIIColors.green("  ✅ Wipe aborted. Memories are safe.")


def _pick_forget_tier(arg: str) -> str | None:
    """Step 1 of /forget — ask WHICH memory tier, or parse it from the argument.

    Returns one of "user" | "personality" | "project" | "all", or None (cancel).
    """
    if arg:
        first = arg.split()[0].lower()
        alias = {
            "u": "user", "user": "user", "global": "user",
            "p": "personality", "pers": "personality", "personality": "personality",
            "j": "project", "project": "project", "proj": "project",
            "all": "all",
        }
        if first in alias:
            return alias[first]

    ASCIIColors.cyan("\n  🧠 Which memory tier do you want to forget from?")
    for tag, key, desc in _FORGET_TIERS:
        ASCIIColors.rich_print(f"    [bold cyan]{tag}[/bold cyan] — {desc}")
    ASCIIColors.rich_print("    [bold red]A[/bold red] — ALL memory tiers (wipes everything)")
    ASCIIColors.yellow("  Enter U / P / J / A, or 'cancel'.")
    try:
        choice = input("  ❓ Tier> ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        ASCIIColors.yellow("\n  ❌ Forget aborted.")
        return None
    mapping = {
        "u": "user", "user": "user", "global": "user",
        "p": "personality", "pers": "personality", "personality": "personality",
        "j": "project", "project": "project", "proj": "project",
        "a": "all", "all": "all",
    }
    return mapping.get(choice)


def _handle_forget_command(personality, user_input: str) -> None:
    """Selective memory deletion — two steps: pick the tier, then pick entries.

    Usage:
      /forget              → ask the tier, list it, then pick indices (or 'all')
      /forget user         → skip step 1 for that tier
      /forget 2 5          → delete entries 2 and 5 (from the current listing)
      /forget all          → wipe every memory (requires CONFIRM WIPE)
    """
    if personality is None or not hasattr(personality, "list_memories"):
        ASCIIColors.yellow("  Personality does not support memory management.")
        return

    arg = user_input.strip()[len("/forget"):].strip()

    # ── /forget all → explicit wipe of every tier ──────────────────────
    if arg.lower() in ("all", "a"):
        _confirm_wipe_all(personality)
        return

    # ── direct indices ("/forget 2 5") → delete from all listed memories ──
    if arg and all(tok.isdigit() for tok in arg.replace(",", " ").split()):
        entries = personality.list_memories()
        if not entries:
            ASCIIColors.info("  🧠 No memories to forget.")
            return
        wanted = {int(tok) for tok in arg.replace(",", " ").split()}
        by_index = {e["index"]: e for e in entries}
        selected = [by_index[i] for i in sorted(wanted) if i in by_index]
        if not selected:
            ASCIIColors.yellow("  None of those indices matched a memory. Nothing forgotten.")
            return
        deleted = personality.forget_memories(selected)
        for e in selected:
            snippet = str(e.get("content", "")).replace("\n", " ")[:90]
            ASCIIColors.red(f"  🗑️  Forgot: {snippet}")
        ASCIIColors.success(f"  ✅ {deleted} memory(ies) forgotten.")
        return

    # ── STEP 1: which tier? ───────────────────────────────────────────
    tier = _pick_forget_tier(arg)
    if not tier:
        ASCIIColors.green("  ✅ Nothing forgotten.")
        return
    if tier == "all":
        _confirm_wipe_all(personality)
        return

    # ── STEP 2: list that tier only ───────────────────────────────────
    all_entries = personality.list_memories()
    entries = [e for e in all_entries if e.get("source") == tier]
    if not entries:
        ASCIIColors.info(f"  🧠 No memories in the '{tier}' tier.")
        return

    tag = {"user": "U", "personality": "P", "project": "J"}.get(tier, "?")
    ASCIIColors.cyan(f"\n  🧠 {len(entries)} memories in the '{tier}' tier:")
    for e in entries:
        imp = float(e.get("importance") or 0.0)
        content = str(e.get("content", "")).replace("\n", " ")
        if len(content) > 100:
            content = content[:97] + "…"
        ASCIIColors.rich_print(f"  [bold cyan]{e['index']:>3}.[/bold cyan] [{tag}] [dim]({imp:.0%})[/dim] {content}")
    ASCIIColors.yellow(
        "\n  Enter the numbers to forget (e.g. '1 3' or '1,3'), 'all' to forget this whole tier, or 'cancel'."
    )
    try:
        choice = input("  ❓ Forget> ").strip()
    except (EOFError, KeyboardInterrupt):
        ASCIIColors.yellow("\n  ❌ Forget aborted.")
        return

    if not choice or choice.lower() in ("cancel", "abort", "none", "n"):
        ASCIIColors.green("  ✅ Nothing forgotten.")
        return
    if choice.lower() in ("all", "a"):
        deleted = personality.forget_memories(entries)
        for e in entries:
            snippet = str(e.get("content", "")).replace("\n", " ")[:90]
            ASCIIColors.red(f"  🗑️  Forgot: {snippet}")
        ASCIIColors.success(f"  ✅ {deleted} memory(ies) forgotten from the '{tier}' tier.")
        return

    wanted: set[int] = set()
    for tok in choice.replace(",", " ").split():
        if tok.isdigit():
            wanted.add(int(tok))
    if not wanted:
        ASCIIColors.yellow("  No valid memory numbers selected. Nothing forgotten.")
        return

    by_index = {e["index"]: e for e in entries}
    selected = [by_index[i] for i in sorted(wanted) if i in by_index]
    if not selected:
        ASCIIColors.yellow("  None of those indices matched a memory in this tier. Nothing forgotten.")
        return

    deleted = personality.forget_memories(selected)
    for e in selected:
        snippet = str(e.get("content", "")).replace("\n", " ")[:90]
        ASCIIColors.red(f"  🗑️  Forgot: {snippet}")
    ASCIIColors.success(f"  ✅ {deleted} memory(ies) forgotten.")


def _advanced_prompt(
    history: PersistentHistory,
    commands: list[str],
    badge: str = "",
) -> str | None:
    """
    Cross-platform raw key-capture prompt with Ghost-Text Autocomplete and Multi-line support.
    - Submit: Press Enter to submit the prompt.
    - Multi-line: Press Shift+Enter (Windows) or Alt+Enter (cross-platform) to insert a newline.
    - Type '/': shows '/exit' in gray.
    - Type 'f': shows '/files' in gray.
    - Press Tab or Right Arrow: accepts the gray suggestion.
    - Press Up/Down: cycles through matching commands (or history if no match).
    """
    import sys
    import unicodedata

    # The prompt carries a wide emoji (👤 = 2 cells) and may carry a badge.
    # `len()` counts CODEPOINTS, so any cursor arithmetic based on it lands on
    # the wrong column and the redraw smears the previous line (orphan wrapped
    # tails, repeated prompt lines). Measure DISPLAY WIDTH instead.
    def _char_width(ch: str) -> int:
        if unicodedata.combining(ch):
            return 0
        if ch in ("\t",):
            return 4
        return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1

    def _display_width(text: str) -> int:
        # Ignore ANSI escapes and rich-markup bracket tags that don't render.
        out = 0
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch == "\x1b":
                # Skip CSI sequence ESC [ ... final(letter)
                j = i + 1
                if j < n and text[j] == "[":
                    j += 1
                    while j < n and not ("@" <= text[j] <= "~"):
                        j += 1
                    i = j + 1
                    continue
                i = j
                continue
            out += _char_width(ch)
            i += 1
        return out

    PROMPT_TEXT = f"{badge}👤 You> " if badge else "👤 You> "
    PROMPT_LEN = _display_width(PROMPT_TEXT)
    CONT_PROMPT_TEXT = "... "
    CONT_PROMPT_LEN = _display_width(CONT_PROMPT_TEXT)

    # Geometry of the last frame we painted, so the next repaint can erase the
    # whole previous block (not just the current row) and then reposition to
    # the right column. Without this, shrinking a buffer or editing a wrapped
    # line leaves stale characters behind.
    def _terminal_columns() -> int:
        """Best-effort terminal width across platforms (Windows lacks
        ``sys.stdout.columns``). Floored so the arithmetic never divides by 0."""
        try:
            import shutil as _shutil
            cols = _shutil.get_terminal_size(fallback=(80, 24)).columns
        except Exception:
            cols = getattr(sys.stdout, "columns", None) or 80
        return max(20, int(cols))

    # Geometry of the last painted frame. ``cursor_row`` is the 0-based row
    # WITHIN the frame where the caret currently sits — the erase must step
    # up exactly that many rows, NOT ``rows - 1`` (the caret is usually not on
    # the frame's last row, so stepping up by rows-1 overshot into the
    # previously printed transcript and ate those lines).
    _last_state = {"rows": 0, "logical_lines": 0, "cursor_row": 0}

    def _erase_previous_frame() -> None:
        rows = _last_state.get("rows", 0)
        if rows <= 0:
            sys.stdout.write("\r\033[K")
            return
        # The caret sits on ``cursor_row`` inside the frame. Move up to the
        # frame's FIRST row (cursor_row steps), then clear everything below.
        steps_up = _last_state.get("cursor_row", rows - 1)
        if steps_up > 0:
            sys.stdout.write(f"\033[{steps_up}A")
        sys.stdout.write("\r")
        sys.stdout.write("\033[J")

    def _draw_line(buffer: str, cursor_pos: int, ghost: str = "", line_index: int = 0):
        _erase_previous_frame()

        lines = buffer.split("\n")
        # Compose every logical line with its prefix + optional ghost text.
        rendered: list[str] = []
        for i, line in enumerate(lines):
            prefix = PROMPT_TEXT if i == 0 else CONT_PROMPT_TEXT
            if i == line_index and ghost:
                rendered.append(f"{prefix}{line}\033[90m{ghost}\033[0m")
            else:
                rendered.append(f"{prefix}{line}")

        sys.stdout.write("\n".join(rendered))

        # Count how many rows the frame visually occupies (a long logical line
        # wraps onto several terminal rows — must be accounted for when we move
        # the cursor back up).
        columns = _terminal_columns()

        total_rows = 0
        widths: list[int] = []
        for entry in rendered:
            w = _display_width(entry)
            widths.append(w)
            total_rows += max(1, (w + columns - 1) // columns)

        # Position the cursor at the requested offset.
        lines_before = buffer[:cursor_pos].count("\n")
        if lines_before == 0:
            col_in_line = cursor_pos
        else:
            col_in_line = cursor_pos - buffer.rfind("\n", 0, cursor_pos) - 1
        prefix_width = PROMPT_LEN if lines_before == 0 else CONT_PROMPT_LEN

        # Width of the target logical line up to the cursor (display cells).
        target_line_text = lines[lines_before] if lines_before < len(lines) else ""
        col_display = prefix_width + _display_width(target_line_text[:col_in_line])

        # Rows occupied ABOVE the target line.
        rows_above = sum(max(1, (widths[k] + columns - 1) // columns) for k in range(lines_before))

        cursor_row = rows_above + col_display // columns
        cursor_col = col_display % columns

        # We are currently at the last row of the frame; move back up.
        rows_up = max(0, (total_rows - 1) - cursor_row)
        if rows_up:
            sys.stdout.write(f"\033[{rows_up}A")
        sys.stdout.write("\r")
        if cursor_col:
            sys.stdout.write(f"\033[{cursor_col + 1}G")
        else:
            sys.stdout.write("\r")

        _last_state["rows"] = total_rows
        _last_state["logical_lines"] = len(lines)
        _last_state["cursor_row"] = cursor_row
        sys.stdout.flush()

    def _native_prompt_unix() -> str | None:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        buffer = ""
        cursor_pos = 0
        history_idx = len(history.entries)
        current_input = ""
        active_suggestion_idx = -1

        def get_suggestions():
            lines = buffer.split('\n')
            current_line = lines[-1]
            if not current_line.startswith("/"):
                return []
            return [c for c in commands if c.startswith(current_line)]

        def get_line_index():
            if '\n' not in buffer:
                return 0
            return buffer[:cursor_pos].count('\n')

        try:
            tty.setraw(fd)
            # Paint the initial prompt through the width-aware painter so the
            # frame geometry is registered (first repaint then erases correctly)
            # and the cursor lands after the wide emoji prefix.
            _draw_line("", 0)

            while True:
                ch = sys.stdin.read(1)
                sugg = get_suggestions()
                ghost_text = ""

                if ch == '\r':
                    if buffer:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                        if not buffer.strip().startswith("/"):
                            history.add(buffer)
                    return buffer
                elif ch == '\x1b':
                    ch2 = sys.stdin.read(1)
                    if ch2 == '\r':
                        buffer = buffer[:cursor_pos] + '\n' + buffer[cursor_pos:]
                        cursor_pos += 1
                        active_suggestion_idx = -1
                        _draw_line(buffer, cursor_pos, "", line_index=get_line_index())
                    else:
                        ch3 = sys.stdin.read(1)
                        if ch2 == '[':
                            if ch3 == 'A':
                                if sugg:
                                    active_suggestion_idx = (active_suggestion_idx - 1) % len(sugg)
                                    lines = buffer.split('\n')
                                    lines[-1] = sugg[active_suggestion_idx]
                                    buffer = '\n'.join(lines)
                                    cursor_pos = len(buffer)
                                    _draw_line(buffer, cursor_pos, line_index=get_line_index())
                                elif history.entries:
                                    if history_idx == len(history.entries):
                                        current_input = buffer
                                    history_idx = max(0, history_idx - 1)
                                    buffer = history.entries[history_idx]
                                    cursor_pos = len(buffer)
                                    _draw_line(buffer, cursor_pos, line_index=get_line_index())
                            elif ch3 == 'B':
                                if sugg:
                                    active_suggestion_idx = (active_suggestion_idx + 1) % len(sugg)
                                    lines = buffer.split('\n')
                                    lines[-1] = sugg[active_suggestion_idx]
                                    buffer = '\n'.join(lines)
                                    cursor_pos = len(buffer)
                                    _draw_line(buffer, cursor_pos, line_index=get_line_index())
                                elif history_idx < len(history.entries):
                                    history_idx += 1
                                    if history_idx == len(history.entries):
                                        buffer = current_input
                                    else:
                                        buffer = history.entries[history_idx]
                                    cursor_pos = len(buffer)
                                    _draw_line(buffer, cursor_pos, line_index=get_line_index())
                            elif ch3 == 'C':
                                if sugg and cursor_pos == len(buffer):
                                    lines = buffer.split('\n')
                                    lines[-1] = sugg[0]
                                    buffer = '\n'.join(lines)
                                    cursor_pos = len(buffer)
                                    active_suggestion_idx = -1
                                    _draw_line(buffer, cursor_pos, line_index=get_line_index())
                                elif cursor_pos < len(buffer):
                                    cursor_pos += 1
                                    _draw_line(buffer, cursor_pos, ghost_text, line_index=get_line_index())
                            elif ch3 == 'D':
                                if cursor_pos > 0:
                                    cursor_pos -= 1
                                    _draw_line(buffer, cursor_pos, ghost_text, line_index=get_line_index())
                elif ch in ('\x7f', '\b'):
                    if cursor_pos > 0:
                        buffer = buffer[:cursor_pos-1] + buffer[cursor_pos:]
                        cursor_pos -= 1
                        active_suggestion_idx = -1
                        sugg = get_suggestions()
                        current_line = buffer.split('\n')[-1]
                        ghost_text = sugg[0][len(current_line):] if sugg and sugg[0].startswith(current_line) else ""
                        _draw_line(buffer, cursor_pos, ghost_text, line_index=get_line_index())
                elif ch == '\t':
                    if sugg:
                        lines = buffer.split('\n')
                        lines[-1] = sugg[0]
                        buffer = '\n'.join(lines)
                        cursor_pos = len(buffer)
                        active_suggestion_idx = -1
                        _draw_line(buffer, cursor_pos, line_index=get_line_index())
                elif len(ch) == 1 and ch.isprintable():
                    buffer = buffer[:cursor_pos] + ch + buffer[cursor_pos:]
                    cursor_pos += 1
                    active_suggestion_idx = -1
                    sugg = get_suggestions()
                    current_line = buffer.split('\n')[-1]
                    ghost_text = sugg[0][len(current_line):] if sugg and sugg[0].startswith(current_line) else ""
                    _draw_line(buffer, cursor_pos, ghost_text, line_index=get_line_index())
        except Exception:
            return None
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    def _native_prompt_windows() -> str | None:
        import msvcrt
        import ctypes

        VK_LSHIFT = 0xA0
        VK_RSHIFT = 0xA1

        def _is_shift_pressed() -> bool:
            """Checks if either Shift key is currently held down using the Windows API."""
            try:
                return bool(
                    ctypes.windll.user32.GetAsyncKeyState(VK_LSHIFT) & 0x8000
                    or ctypes.windll.user32.GetAsyncKeyState(VK_RSHIFT) & 0x8000
                )
            except (AttributeError, OSError):
                return False

        buffer = ""
        cursor_pos = 0
        history_idx = len(history.entries)
        current_input = ""
        active_suggestion_idx = -1

        def get_suggestions():
            lines = buffer.split('\n')
            current_line = lines[-1]
            if not current_line.startswith("/"):
                return []
            return [c for c in commands if c.startswith(current_line)]

        def get_line_index():
            if '\n' not in buffer:
                return 0
            return buffer[:cursor_pos].count('\n')

        # Paint the initial prompt through the width-aware painter (registers
        # frame geometry + positions cursor after the wide emoji prefix).
        _draw_line("", 0)

        while True:
            if not msvcrt.kbhit():
                continue

            ch = msvcrt.getwch()
            sugg = get_suggestions()
            ghost_text = ""

            if ch == '\r':
                if _is_shift_pressed():
                    buffer = buffer[:cursor_pos] + '\n' + buffer[cursor_pos:]
                    cursor_pos += 1
                    active_suggestion_idx = -1
                    _draw_line(buffer, cursor_pos, "", line_index=get_line_index())
                else:
                    if buffer:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                        if not buffer.strip().startswith("/"):
                            history.add(buffer)
                    return buffer
            elif ch == '\x00' or ch == '\xe0':
                ch2 = msvcrt.getwch()
                if ch2 == '\r':
                    if _is_shift_pressed():
                        buffer = buffer[:cursor_pos] + '\n' + buffer[cursor_pos:]
                        cursor_pos += 1
                        active_suggestion_idx = -1
                        _draw_line(buffer, cursor_pos, "", line_index=get_line_index())
                    else:
                        if buffer:
                            sys.stdout.write("\n")
                            sys.stdout.flush()
                            if not buffer.strip().startswith("/"):
                                history.add(buffer)
                        return buffer
                elif ch2 == 'H':
                    if sugg:
                        active_suggestion_idx = (active_suggestion_idx - 1) % len(sugg)
                        lines = buffer.split('\n')
                        lines[-1] = sugg[active_suggestion_idx]
                        buffer = '\n'.join(lines)
                        cursor_pos = len(buffer)
                        _draw_line(buffer, cursor_pos, line_index=get_line_index())
                    elif history.entries:
                        if history_idx == len(history.entries): current_input = buffer
                        history_idx = max(0, history_idx - 1)
                        buffer = history.entries[history_idx]
                        cursor_pos = len(buffer)
                        _draw_line(buffer, cursor_pos, line_index=get_line_index())
                elif ch2 == 'P':
                    if sugg:
                        active_suggestion_idx = (active_suggestion_idx + 1) % len(sugg)
                        lines = buffer.split('\n')
                        lines[-1] = sugg[active_suggestion_idx]
                        buffer = '\n'.join(lines)
                        cursor_pos = len(buffer)
                        _draw_line(buffer, cursor_pos, line_index=get_line_index())
                    elif history_idx < len(history.entries):
                        history_idx += 1
                        buffer = current_input if history_idx == len(history.entries) else history.entries[history_idx]
                        cursor_pos = len(buffer)
                        _draw_line(buffer, cursor_pos, line_index=get_line_index())
                elif ch2 == 'M':
                    if sugg and cursor_pos == len(buffer):
                        lines = buffer.split('\n')
                        lines[-1] = sugg[0]
                        buffer = '\n'.join(lines)
                        cursor_pos = len(buffer)
                        active_suggestion_idx = -1
                        _draw_line(buffer, cursor_pos, line_index=get_line_index())
                    elif cursor_pos < len(buffer):
                        cursor_pos += 1
                        _draw_line(buffer, cursor_pos, ghost_text, line_index=get_line_index())
                elif ch2 == 'K':
                    if cursor_pos > 0:
                        cursor_pos -= 1
                        _draw_line(buffer, cursor_pos, ghost_text, line_index=get_line_index())
            elif ch in ('\x08', '\x7f'):
                if cursor_pos > 0:
                    buffer = buffer[:cursor_pos-1] + buffer[cursor_pos:]
                    cursor_pos -= 1
                    active_suggestion_idx = -1
                    sugg = get_suggestions()
                    current_line = buffer.split('\n')[-1]
                    ghost_text = sugg[0][len(current_line):] if sugg and sugg[0].startswith(current_line) else ""
                    _draw_line(buffer, cursor_pos, ghost_text, line_index=get_line_index())
            elif ch == '\t':
                if sugg:
                    lines = buffer.split('\n')
                    lines[-1] = sugg[0]
                    buffer = '\n'.join(lines)
                    cursor_pos = len(buffer)
                    active_suggestion_idx = -1
                    _draw_line(buffer, cursor_pos, line_index=get_line_index())
            elif ch.isprintable():
                buffer = buffer[:cursor_pos] + ch + buffer[cursor_pos:]
                cursor_pos += 1
                active_suggestion_idx = -1
                sugg = get_suggestions()
                current_line = buffer.split('\n')[-1]
                ghost_text = sugg[0][len(current_line):] if sugg and sugg[0].startswith(current_line) else ""
                _draw_line(buffer, cursor_pos, ghost_text, line_index=get_line_index())

    try:
        if sys.platform == 'win32':
            return _native_prompt_windows()
        else:
            return _native_prompt_unix()
    except (OSError, ImportError, RuntimeError):
        try:
            return input(PROMPT_TEXT)
        except (EOFError, KeyboardInterrupt):
            sys.stdout.write("\n")
            return None


def _switch_workspace_interactive(config: CodeAgentConfig, client: LollmsClient) -> LollmsPersonality | None:
    """Handles the interactive workspace switching process."""
    try:
        ASCIIColors.rule("[bold cyan]📂 Switch Workspace[/bold cyan]")
        ASCIIColors.info(f"Current workspace: [yellow]{config.workspace_path}[/yellow]")
        ASCIIColors.info("Select a new workspace directory or type a path manually.")
        
        default_path = Path(config.workspace_path).resolve()
        
        try:
            selected_path = questionary.path(
                "Enter new workspace path:",
                default=str(default_path),
                only_directories=True
            ).ask()
        except (ImportError, RuntimeError, OSError):
            selected_path = input("Enter new workspace path manually: ").strip()
            
        if not selected_path:
            ASCIIColors.yellow("Workspace switch cancelled.")
            return None
            
        new_path = Path(selected_path).resolve()
        
        if not new_path.exists():
            ASCIIColors.red(f"Directory does not exist: {new_path}")
            return None
            
        if not new_path.is_dir():
            ASCIIColors.red(f"Path is not a directory: {new_path}")
            return None
            
        if str(new_path) == config.workspace_path:
            ASCIIColors.yellow("Already in this workspace.")
            return None
            
        config.workspace_path = str(new_path)
        config.save()
        
        ASCIIColors.success(f"✅ Workspace switched to: {new_path}")
        
        personality = create_coding_personality(config, client)
        
        if config.debug:
            dump_startup_context(personality, client)
            
        return personality
        
    except KeyboardInterrupt:
        ASCIIColors.yellow("\nWorkspace switch cancelled.")
        return None
    except (OSError, RuntimeError, ValueError) as e:
        ASCIIColors.red(f"Failed to switch workspace: {e}")
        return None

def run_noninteractive(
    personality: LollmsPersonality,
    client: LollmsClient,
    task: str,
    config: CodeAgentConfig,
    output: Optional[str] = None,
    print_: bool = False,
) -> int:
    """Run a single non-interactive task and return the final output."""
    cli_confirm_handler = make_cli_confirm_handler(config)
    
    def no_op_streaming_callback(chunk: str, msg_type=None, meta=None) -> bool:
        return True

    try:
        result = _run_cli_turn(
            personality, client, config, task, no_op_streaming_callback,
            {
                "max_reasoning_steps": config.max_reasoning_steps,
                "temperature": config.temperature,
                "n_predict": config.max_tokens_per_turn,
                "context_compaction_threshold": config.context_compaction_threshold,
                "enable_artefacts": True,
                "use_internal_history": False,
                "enable_shell": config.enable_shell_execution,
                "enable_python_exec": True,
                "enable_workspace_tools": True,
                "event_mode": EventMode.FULL_CALLBACK_MODE,
                "enforce_end_tag": True,
                "shell_autonomy_level": config.shell_autonomy_level,
                "python_autonomy_level": config.shell_autonomy_level,
                "auto_approve_python": getattr(config, "auto_approve_python", False),
                "confirm_handler": cli_confirm_handler,
                "debug": config.debug,
                "debug_export": config.debug,
                "reasoning_effort": config.reasoning_effort,
                "dynamic_effort": config.dynamic_effort,
            },
        )
    except KeyboardInterrupt:
        if hasattr(client, 'cancel'):
            client.cancel()
        ASCIIColors.yellow("\n\n⚠️  Generation cancelled by user.")
        return 130
    except (RuntimeError, ValueError, OSError, ConnectionError) as e:
        if config.debug:
            trace_exception(e)
        ASCIIColors.red(f"\n\n💥 Fatal error: {e}")
        return 1

    response = result.get("response", "")
    
    if output:
        try:
            Path(output).write_text(response, encoding="utf-8")
            ASCIIColors.green(f"✅ Output saved to: {output}")
        except OSError as e:
            ASCIIColors.red(f"Failed to save output to {output}: {e}")
            return 1

    if print_:
        print(response)

    return 0 if not result.get("was_cancelled") else 130

def _handle_instances_command(args) -> int:
    """Handle the 'instances' subcommand."""
    from lollms_client.apps.lollms_code.instance_manager import InstanceManager
    
    mgr = InstanceManager()
    action = args.action

    if action == "spawn":
        if not args.task:
            ASCIIColors.red("Error: 'task' is required for spawn.")
            return 1
        inst = mgr.spawn(
            task=args.task,
            config_path=getattr(args, "config", None),
            output=getattr(args, "output", None),
            workspace=getattr(args, "workspace", None),
            llm_profile=getattr(args, "llm_profile", None),
        )
        ASCIIColors.green(f"✅ Instance {inst.id} (PID {inst.pid}) spawned.")
        if getattr(args, "wait", False):
            returncode = mgr.wait(inst.id)
            ASCIIColors.info(f"Instance finished with code {returncode}")
            return returncode
        return 0

    elif action == "list":
        status = mgr.status()
        if not status:
            ASCIIColors.yellow("No active instances.")
        else:
            for s in status:
                print(s)
        return 0

    elif action == "kill":
        target = args.instance_id
        if target == "all":
            mgr.kill_all()
            ASCIIColors.green("All instances killed.")
        else:
            if not target:
                ASCIIColors.red("Error: instance_id required.")
                return 1
            mgr.kill(target)
            ASCIIColors.green(f"Instance {target} killed.")
        return 0

    elif action == "wait":
        target = args.instance_id
        if not target:
            ASCIIColors.red("Error: instance_id required.")
            return 1
        returncode = mgr.wait(target)
        return returncode

    else:
        ASCIIColors.red(f"Unknown action: {action}")
        return 1

def _switch_active_model_profile(config: CodeAgentConfig, client: LollmsClient) -> bool:
    """Interactive REPL helper for the ``/switch_model`` command.

    lollms-code uses a TWO-LAYER model selection model:

      * **Layer 1 — GLOBAL default**: the profile flagged ``is_default`` in the
        canonical wizard config (``~/.lollms/config.yaml``). Shared by every
        lollms app (lollms-code, lollms-bot, …).

      * **Layer 2 — lollms-code LAST-USED override**: persisted in
        ``~/.lollms/lollms_code/config.json`` (``active_profile``). It wins
        *for this app only* when the alias still exists in the current profile
        registry, WITHOUT touching the global wizard default.

    This command lists every LLM model profile, marks which one is the global
    default and which one lollms-code last-used, then lets the user pick one
    by index or alias. Selecting a profile sets ``config.active_profile`` and
    persists it via ``config.save()`` so it survives restarts.

    Entering ``default`` (or ``reset``/``global``) clears the override so
    lollms-code falls back to the global wizard default again.

    Returns:
        ``True`` when the selection changed (switch or reset succeeded),
        ``False`` on cancel, invalid selection, an unchanged pick, or failure.
    """
    profiles: dict[str, Any] = dict(config.llm_model_profiles or {})
    if not profiles:
        ASCIIColors.yellow(
            "  No LLM model profiles configured. "
            "Run `/config` → 'Models & Provider Profiles' to add one first."
        )
        return False

    aliases: list[str] = list(profiles.keys())
    current_alias = config.active_profile_alias
    global_default_alias = config.global_default_profile_alias
    override_alias = (
        config.active_profile
        if config.active_profile and config.active_profile in profiles
        else None
    )

    ASCIIColors.rule("[bold cyan]🔄 Switch Active Model Profile[/bold cyan]")
    ASCIIColors.rich_print(
        f"[dim]Global wizard default: [bold]{global_default_alias or '(none)'}[/bold]  ·  "
        f"lollms-code last-used: [bold]{override_alias or '(follows global default)'}[/bold][/dim]"
    )

    rows: list[list[str]] = []
    for idx, alias in enumerate(aliases, 1):
        prof = profiles.get(alias) if isinstance(profiles.get(alias), dict) else {}
        model_name = (prof or {}).get("model_name") or "(server default)"
        binding_alias = (
            (prof or {}).get("binding_profile_name")
            or (prof or {}).get("binding_alias")
            or "-"
        )
        badges: list[str] = []
        if alias == global_default_alias:
            badges.append("[yellow]⭐ global default[/yellow]")
        if alias == override_alias:
            badges.append("[bold green]← last used[/bold green]")
        if not badges and alias == current_alias:
            badges.append("[bold green]← active[/bold green]")
        rows.append([str(idx), alias, str(model_name), str(binding_alias), "  ".join(badges)])

    table = ASCIIColors.table(
        "#", "Alias", "Model", "Binding", "Status",
        rows=rows,
        title="[bold]Available LLM Model Profiles[/bold]",
        box="round",
    )
    ASCIIColors.rich_print(table)
    ASCIIColors.rich_print(
        "[dim]Tip: enter 'default' to clear the lollms-code override "
        "and follow the global wizard default again.[/dim]"
    )

    try:
        raw = input("  Enter profile # / alias ('default' to reset, 'back' to cancel)> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        ASCIIColors.yellow("  Switch cancelled.")
        return False

    if not raw or raw.lower() in ("back", "cancel", "q", "quit"):
        ASCIIColors.yellow("  Switch cancelled.")
        return False

    # ── Reset: clear the lollms-code last-used override ────────────────────
    if raw.lower() in ("default", "reset", "global", "follow-default", "follow_default"):
        if override_alias is None:
            ASCIIColors.info(
                "  ℹ️ No lollms-code override is set — already following the global wizard default."
            )
            return False

        target_fallback = global_default_alias or current_alias
        ASCIIColors.info(
            f"  ⏳ Clearing lollms-code override → following global default '{target_fallback}'..."
        )

        switch_fn = getattr(client, "switch_model", None)
        if target_fallback and callable(switch_fn) and target_fallback != current_alias:
            try:
                if not switch_fn(target_fallback):
                    ASCIIColors.error(
                        f"  ❌ Could not mount global default '{target_fallback}'. "
                        "The override will still be cleared; run /config to fix the default."
                    )
            except (RuntimeError, ValueError, OSError, ConnectionError) as exc:
                ASCIIColors.error(f"  ❌ Model switch failed: {exc}")

        config.active_profile = None
        try:
            config.save()
        except OSError as conv_err:
            if config.debug:
                ASCIIColors.warning(f"[CLI] Could not persist cleared active_profile: {conv_err}")

        ASCIIColors.panel(
            f"Action:    [bold]Cleared lollms-code last-used model[/bold]\n"
            f"Following: [bold cyan]{config.active_profile_alias}[/bold cyan] "
            f"[dim](global wizard default)[/dim]",
            title="[bold green]✅ Reset to Global Default[/bold green]",
            border_style="green",
        )
        return True

    target_alias: Optional[str] = None
    if raw.isdigit():
        pick_idx = int(raw)
        if 1 <= pick_idx <= len(aliases):
            target_alias = aliases[pick_idx - 1]
    else:
        lowered = raw.lower()
        for candidate in aliases:
            if candidate.lower() == lowered:
                target_alias = candidate
                break

    if not target_alias:
        ASCIIColors.red(f"  ❌ Invalid selection: '{raw}'")
        return False

    # Only skip when the pick is already the *persisted override* — selecting
    # the global default to make it explicit must remain possible.
    if target_alias == current_alias and override_alias == target_alias:
        ASCIIColors.info(
            f"  ℹ️ Profile '{target_alias}' is already the active last-used profile."
        )
        return False

    target_prof = profiles.get(target_alias) if isinstance(profiles.get(target_alias), dict) else {}
    target_model = (target_prof or {}).get("model_name") or "(server default)"
    ASCIIColors.info(
        f"  ⏳ Switching to profile '{target_alias}' (model: {target_model})..."
    )

    switch_fn = getattr(client, "switch_model", None)
    if not callable(switch_fn):
        ASCIIColors.error("  ❌ This LollmsClient instance does not support switch_model().")
        return False

    try:
        ok = bool(switch_fn(target_alias))
    except (RuntimeError, ValueError, OSError, ConnectionError) as exc:
        ASCIIColors.error(f"  ❌ Model switch failed: {exc}")
        return False

    if not ok:
        ASCIIColors.error(
            f"  ❌ Failed to switch to '{target_alias}'. "
            "Verify the binding server is reachable and the model exists."
        )
        return False

    # Persist the LOLLMS-CODE-ONLY last-used override. The global wizard
    # default in ~/.lollms/config.yaml is intentionally left untouched so
    # other lollms apps keep using their shared default.
    config.active_profile = target_alias
    try:
        config.save()
    except OSError as conv_err:
        if config.debug:
            ASCIIColors.warning(f"[CLI] Could not persist active_profile: {conv_err}")

    new_model_name = getattr(getattr(client, "llm", None), "model_name", None) or target_model
    ASCIIColors.panel(
        f"Profile:   [bold cyan]{target_alias}[/bold cyan]\n"
        f"Model:     [bold yellow]{new_model_name}[/bold yellow]\n"
        f"Binding:   [green]{config.active_binding_name}[/green]\n"
        f"Persisted: [dim]~/.lollms/lollms_code/config.json "
        f"(lollms-code only — the global wizard default is unchanged)[/dim]",
        title="[bold green]✅ Active Model Switched[/bold green]",
        border_style="green",
    )
    return True


def run_interactive(personality: LollmsPersonality, client: LollmsClient, config: CodeAgentConfig) -> int:
    _index_workspace_with_progress(personality, client)

    if not getattr(config, "continue_session", False):
        personality._conversation = []

    if config.debug:
        dump_startup_context(personality, client)

    renderer = StreamRenderer(config)

    # Use project-local prompt history for autocomplete (up-arrow) and persist it
    prompt_history_file = get_workspace_prompt_history_file(config.workspace_path)
    history = PersistentHistory(prompt_history_file, debug=config.debug)

    slash_commands = [
        "/exit", "/quit", "/help", "/plan", "/current", "/scratchpad", "/config",
        "/shell", "/forget", "/skills", "/tools", "/clear-history", "/clear-files",
        "/clear-scratchpad", "/models", "/switch_model", "/files", "/workspace", "/load", "/unload",
        "/lock", "/hide", "/unhide", "/subws", "/reference", "/zoo", "/handbag", "/persona",
        "/effort",
        "/paste", "/paste-clear",
    ]
    # Stage pasted images INSIDE the agent's workspace (`.lollms_code/attachments`)
    # so that the python sandbox / shell / VLM tools can read them without
    # tripping the workspace scoped-access gate. The clipboard cache lives in
    # the user's home (`~/.lollms/.lollms_shell_clipboard`), which the sandbox
    # refuses by design.
    _attach_stage = Path(config.workspace_path) / ".lollms_code" / "attachments"
    try:
        _attach_stage.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    attached_images = AttachedImages(stage_dir=_attach_stage)
    
    # Display a safe, truncated workspace path to the user
    ws_path_display = Path(config.workspace_path).resolve()
    try:
        # Attempt to show a relative path if it's under the home directory
        ws_path_display = ws_path_display.relative_to(Path.home())
        ws_path_display = f"~/{ws_path_display}"
    except ValueError:
        pass # Keep absolute if outside home directory

    active_alias = config.active_profile_alias
    # Use the ACTUAL mounted model as ground truth, but always render the
    # resolved profile's model next to it so any divergence is explicit
    # rather than silently masked behind a stale header label.
    mounted_model = getattr(getattr(client, "llm", None), "model_name", None) or ""
    profile_model = config.active_model_name  # model_name of active_profile_alias
    if mounted_model and profile_model and mounted_model != profile_model:
        # Real divergence: warn AND surface both values so the user sees the
        # mismatch immediately. Common cause: a cached llama_cpp_server process
        # from a previous profile is still registered against the same port.
        active_model = f"{mounted_model}  [bold red](⚠ mounted ≠ profile '{profile_model}')[/bold red]"
    else:
        active_model = mounted_model or profile_model

    # Two-layer selection origin badge so the user always knows WHY this model
    # is active: lollms-code last-used override vs global wizard default.
    _origin_badge = ""
    _global_default = config.global_default_profile_alias
    _override = config.active_profile if config.active_profile in config.llm_model_profiles else None
    if _override:
        if _override == _global_default:
            _origin_badge = " [dim](last used = global default)[/dim]"
        else:
            _origin_badge = f" [dim](last used; global default is '{_global_default}')[/dim]" if _global_default else " [dim](last used)[/dim]"
    elif _global_default:
        _origin_badge = " [dim](global default)[/dim]"

    steps_banner = "∞ (Infinite ⚠️)" if config.max_reasoning_steps <= 0 else str(config.max_reasoning_steps)
    effort_disp = 'Dynamic (auto)' if config.dynamic_effort else (config.reasoning_effort or 'default')
    header_lines = [
        f"[cyan]Workspace:[/cyan] {ws_path_display}",
        f"[cyan]Handbag:[/cyan]   {personality.name} [dim]({Path(config.handbag_path).name})[/dim]",
        f"[cyan]Profile:[/cyan]    {active_alias}{_origin_badge}",
        f"[cyan]Model:[/cyan]      {active_model}",
        f"[cyan]Binding:[/cyan]    {config.active_binding_name}",
        f"[cyan]Max Steps:[/cyan]  {steps_banner}",
        f"[cyan]Temperature:[/cyan]{config.temperature}",
        f"[cyan]Effort:[/cyan]     {effort_disp}",
        f"[dim]Commands: 'exit', 'help', 'effort', 'switch_model', 'config', 'shell', 'forget', 'skills', 'handbag', 'clear-history', 'clear-files', 'clear-scratchpad', 'workspace', 'files', 'load', 'unload', 'lock', 'hide'[/dim]"
    ]

    ctx_status = get_context_fill_status(personality, client)
    if ctx_status:
        used = ctx_status["used_tokens"]
        max_t = ctx_status["max_tokens"]
        pct = ctx_status["fill_percentage"]
        header_lines.append(f"[cyan]Context:[/cyan]    {used:,} / {max_t:,} tokens ({pct:.1f}%)")

    ASCIIColors.panel(
        "\n".join(header_lines),
        title=f"[bold green]🚀 lollms_code v{APP_VERSION} — Interactive Mode[/bold green]",
        border_style="green"
    )

    # ── 📂 WORKSPACE TELEMETRY ──
    ws_stats = get_workspace_stats(personality)
    if ws_stats["total_indexed"] > 0:
        stats_content = (
            f"[cyan]Indexed Files:[/cyan] {ws_stats['total_indexed']}\n"
            f"[cyan]Loaded in Context:[/cyan] {ws_stats['total_loaded']}"
        )
        ASCIIColors.panel(stats_content, title="[bold blue]📂 Workspace Telemetry[/bold blue]", border_style="blue")
        
        if ws_stats["loaded_files"]:
            _render_files_table(ws_stats["loaded_files"], "Pre-loaded Context Files [C]")

    while True:
        try:
            user_input = _advanced_prompt(
                history, slash_commands, badge=attached_images.describe()
            )
        except (EOFError, KeyboardInterrupt):
            ASCIIColors.cyan("\n👋 Goodbye!")
            return 0

        if not user_input:
            continue
        if try_handle_paste(user_input, attached_images):
            continue
        if user_input.lower() in ("/exit", "/quit"):
            ASCIIColors.cyan("👋 Goodbye!")
            return 0

        if user_input.lower() == "/help":
            show_interactive_help()
            continue

        if user_input.lower() == "/forget" or user_input.lower().startswith("/forget "):
            _handle_forget_command(personality, user_input)
            continue

        if user_input.lower() in ("/plan", "/current"):
            plan_file = Path(config.workspace_path) / ".lollms/lollms_code" / "CURRENT.md"
            if plan_file.exists():
                content = plan_file.read_text(encoding="utf-8", errors="ignore")
                ASCIIColors.panel(
                    content.strip() or "(CURRENT.md is empty)",
                    title="[bold blue]📋 Current Task Plan (.lollms_code/CURRENT.md)[/bold blue]",
                    border_style="blue"
                )
            else:
                ASCIIColors.yellow("  No CURRENT.md plan file found in this workspace (.lollms_code/CURRENT.md).")
            continue

        if user_input.lower() in ("/scratchpad", "/scratch"):
            scratch_file = Path(config.workspace_path) / ".lollms/lollms_code" / "scratchpad.md"
            if scratch_file.exists():
                content = scratch_file.read_text(encoding="utf-8", errors="ignore")
                ASCIIColors.panel(
                    content.strip() or "(Scratchpad is empty)",
                    title="[bold cyan]📝 Agent Scratchpad (.lollms_code/scratchpad.md)[/bold cyan]",
                    border_style="cyan"
                )
            else:
                ASCIIColors.yellow("  No scratchpad.md file found in this workspace (.lollms_code/scratchpad.md).")
            continue

        if user_input.lower().startswith(("/handbag", "/persona")):
            parts = user_input.strip().split(maxsplit=1)
            target_alias = parts[1].strip() if len(parts) > 1 else ""
            if not target_alias:
                ASCIIColors.rule("[bold cyan]👜 Active Handbag & Persona[/bold cyan]")
                ASCIIColors.rich_print(f"Handbag Path: [yellow]{config.handbag_path}[/yellow]")
                ASCIIColors.rich_print(f"Persona Name: [green]{personality.name}[/green]")
                ASCIIColors.rich_print(f"Category:     {personality.category}")
                ASCIIColors.rich_print(f"Description:  {personality.description or '(none)'}")

                from lollms_client.apps.lollms_code.zoo import ZooManager
                zm = ZooManager(config.workspace_path)
                installed_personas = zm.list_installed_items("personalities")
                if installed_personas:
                    ASCIIColors.rich_print("\n[bold]Available Installed Personas:[/bold]")
                    for p_item in installed_personas:
                        badge = "[green][Project][/green]" if p_item["scope"] == "project" else "[cyan][Global][/cyan]"
                        ASCIIColors.rich_print(f"  • {badge} [bold]{p_item['name']}[/bold] (Switch via `/persona {p_item['name']}`)")
                continue

            from lollms_client.apps.lollms_code.zoo import ZooManager
            zm = ZooManager(config.workspace_path)
            ok, msg, new_pers = zm.activate_persona_in_session(target_alias, config, personality, client)
            if ok:
                ASCIIColors.success(f"  ✓ {msg}")
                personality = new_pers
                _bind_code_runtime(client, config, personality)
            else:
                ASCIIColors.error(f"  ✗ {msg}")
            continue

        if user_input.lower() in ("/zoo", "/zoos"):
            from lollms_client.apps.lollms_code.zoo import run_cli_zoo_navigator
            new_pers = run_cli_zoo_navigator(config, client=client, personality=personality)
            if new_pers:
                personality = new_pers
                _bind_code_runtime(client, config, personality)
            continue

        if user_input.lower() == "/skills":
            if personality.skills_manager:
                structured_skills = personality.list_skills_structured() if hasattr(personality, "list_skills_structured") else []
                if not structured_skills:
                    ASCIIColors.yellow("  No skills learned yet.")
                else:
                    h_skills = [s for s in structured_skills if s.get("is_handbag")]
                    p_skills = [s for s in structured_skills if s.get("source") == "workspace"]
                    other_skills = [s for s in structured_skills if not s.get("is_handbag") and s.get("source") != "workspace"]

                    ASCIIColors.rule("[bold yellow]📚 Active Session Skills[/bold yellow]")
                    if h_skills:
                        h_table = ASCIIColors.table(
                            "Handbag Skill", "Category", "Description", "Tier",
                            rows=[[s['title'], s.get('category', ''), s.get('description', '')[:60], s.get('visibility', '')] for s in h_skills],
                            title="[bold magenta]👜 Handbag Native Skills[/bold magenta]",
                            box="round"
                        )
                        ASCIIColors.rich_print(h_table)

                    if p_skills:
                        p_table = ASCIIColors.table(
                            "Project Skill", "Category", "Description", "Tier",
                            rows=[[s['title'], s.get('category', ''), s.get('description', '')[:60], s.get('visibility', '')] for s in p_skills],
                            title="[bold green]📁 Project Extra Skills (.lollms_code/skills)[/bold green]",
                            box="round"
                        )
                        ASCIIColors.rich_print(p_table)

                    if other_skills:
                        o_table = ASCIIColors.table(
                            "Skill", "Source", "Description", "Tier",
                            rows=[[s['title'], s.get('source', ''), s.get('description', '')[:60], s.get('visibility', '')] for s in other_skills],
                            title="[bold cyan]🌐 Global / Bundled Skills[/bold cyan]",
                            box="round"
                        )
                        ASCIIColors.rich_print(o_table)
            else:
                ASCIIColors.yellow("  Skills manager not initialized.")
            continue

        if user_input.lower() == "/tools":
            active_tools = personality.list_tools_structured() if hasattr(personality, "list_tools_structured") else []
            if not active_tools:
                ASCIIColors.yellow("  No tools mounted in active session.")
            else:
                h_tools = [t for t in active_tools if t.get("is_handbag")]
                p_tools = [t for t in active_tools if t.get("source_file") and ".lollms/lollms_code" in t["source_file"]]
                b_tools = [t for t in active_tools if t not in h_tools and t not in p_tools]

                ASCIIColors.rule("[bold cyan]🛠️ Active Session Tools[/bold cyan]")
                if h_tools:
                    h_table = ASCIIColors.table(
                        "Tool Name", "Category", "Description",
                        rows=[[t['name'], t.get('category', ''), t.get('description', '')[:70]] for t in h_tools],
                        title="[bold magenta]👜 Handbag Native Tools[/bold magenta]",
                        box="round"
                    )
                    ASCIIColors.rich_print(h_table)

                if p_tools:
                    p_table = ASCIIColors.table(
                        "Project Tool", "Category", "Description",
                        rows=[[t['name'], t.get('category', ''), t.get('description', '')[:70]] for t in p_tools],
                        title="[bold green]📁 Project Extra Tools (.lollms_code/tools)[/bold green]",
                        box="round"
                    )
                    ASCIIColors.rich_print(p_table)

                if b_tools:
                    b_table = ASCIIColors.table(
                        "System Tool", "Category", "Description",
                        rows=[[t['name'], t.get('category', ''), t.get('description', '')[:70]] for t in b_tools],
                        title="[bold blue]⚙️ Built-in / System Tools[/bold blue]",
                        box="round"
                    )
                    ASCIIColors.rich_print(b_table)
            continue

        if user_input.lower() in ("/clear-history", "/clear"):
            personality._conversation = []
            # Clear the project-local conversation file from disk
            conv_file = get_workspace_conversation_file(config.workspace_path)
            if conv_file.exists():
                try:
                    conv_file.unlink()
                except OSError as e:
                    ASCIIColors.warning(f"Failed to remove conversation file: {e}")
            # Clear the project-local prompt history as well
            prompt_file = get_workspace_prompt_history_file(config.workspace_path)
            if prompt_file.exists():
                try:
                    prompt_file.unlink()
                except OSError as e:
                    ASCIIColors.warning(f"Failed to remove prompt history file: {e}")
            history.entries = []
            history._save()
            ASCIIColors.green("  Workspace conversation and prompt history cleared.")
            continue

        if user_input.lower() == "/clear-scratchpad":
            if hasattr(personality, "_execute_scratchpad_clear"):
                result_msg = personality._execute_scratchpad_clear()
                if "✅" in result_msg:
                    ASCIIColors.green(f"  {result_msg}")
                else:
                    ASCIIColors.red(f"  {result_msg}")
            else:
                ASCIIColors.yellow("  Scratchpad is not initialized for this workspace.")
            continue

        if user_input.lower() in ("/clear-files", "/unload-all"):
            if not hasattr(personality, '_artefact_manager') or not personality._artefact_manager:
                ASCIIColors.yellow("  Artefact system not initialized.")
                continue

            try:
                from lollms_client.lollms_artefact import ArtefactVisibility
                all_arts = personality._artefact_manager._get_all_raw()
                loaded_files = [
                    a.get("title", "") for a in all_arts
                    if a.get("visibility") == ArtefactVisibility.FULL
                    and not a.get("title", "").endswith("::images")
                ]

                if not loaded_files:
                    ASCIIColors.yellow("  No files are currently loaded in context [C].")
                    continue

                result = personality.change_file_visibility(loaded_files, "unload")
                status_str = result.get("status_str", "Action completed.")

                object.__setattr__(personality, '_last_ws_sync_time', 0.0)

                if "❌" in status_str:
                    ASCIIColors.red(f"\n  {status_str}")
                else:
                    ASCIIColors.green(f"\n  ✅ All files unloaded successfully.")

                ws_stats = get_workspace_stats(personality)
                if ws_stats["loaded_files"]:
                    ASCIIColors.rich_print("")
                    _render_files_table(ws_stats["loaded_files"], "Remaining Loaded Context Files [C]")
                else:
                    ASCIIColors.yellow("\n  📂 No files are currently loaded in context.")
            except (AttributeError, KeyError, OSError, RuntimeError, ValueError) as e:
                ASCIIColors.red(f"\n  ❌ Error unloading files: {e}")
            continue

        if user_input.lower().startswith(("/subws", "/reference", "/ref")):
            from lollms_client.apps.lollms_code.sub_workspace import SubWorkspaceManager
            sub_ws = SubWorkspaceManager(config.workspace_path)
            parts = user_input.strip().split(maxsplit=2)
            subcmd = parts[1].lower() if len(parts) > 1 else "list"
            arg = parts[2].strip() if len(parts) > 2 else ""

            if subcmd in ("help", "-h", "--help"):
                ASCIIColors.rule("[bold cyan]📚 Sub-Workspace Reference Commands[/bold cyan]")
                ASCIIColors.rich_print("  [cyan]/subws[/cyan] or [cyan]/subws list[/cyan]       - List all files in sub-workspace with [C]/[U] status")
                ASCIIColors.rich_print("  [cyan]/subws add <file_or_dir>[/cyan]   - Import file or directory into .lollms_code/sub_workspace")
                ASCIIColors.rich_print("  [cyan]/subws peek <file>[/cyan]         - Peek at content of a reference file")
                ASCIIColors.rich_print("  [cyan]/subws load <file...>[/cyan]      - Load reference file(s) into LLM context [C]")
                ASCIIColors.rich_print("  [cyan]/subws unload <file...>[/cyan]    - Unload reference file(s) to [U]")
                ASCIIColors.rich_print("  [cyan]/subws clear[/cyan]               - Unload all reference files from context")
                ASCIIColors.rich_print("  [cyan]/subws remove <file>[/cyan]       - Delete a file/folder from sub-workspace")
                continue

            if subcmd in ("list", "files", "status"):
                files = sub_ws.list_files()
                if not files:
                    ASCIIColors.yellow("  Sub-workspace is currently empty (.lollms_code/sub_workspace/). Use '/subws add <path>' to import reference files.")
                else:
                    ASCIIColors.rule(f"[bold cyan]📚 Sub-Workspace ({len(files)} files)[/bold cyan]")
                    loaded_count = sum(1 for f in files if f["is_loaded"])
                    ASCIIColors.info(f"  Directory: [yellow]{sub_ws.sub_ws_dir}[/yellow] | Loaded: [green]{loaded_count}[/green] / {len(files)}")
                    rows = []
                    for f in files:
                        marker = "[bold green][C] LOADED[/bold green]" if f["is_loaded"] else "[dim][U] UNLOADED[/dim]"
                        size_str = f"{f['size'] / 1024:.1f} KB"
                        rows.append([marker, f["rel_path"], size_str])
                    table = ASCIIColors.table("Status", "Relative Path", "Size", rows=rows, box="round")
                    ASCIIColors.rich_print(table)
                continue

            if subcmd == "add":
                if not arg:
                    arg = _safe_input_or_back("Enter file or folder path to import", "")
                if not arg:
                    ASCIIColors.yellow("  Import cancelled.")
                    continue
                target_p = Path(arg).expanduser().resolve()
                if not target_p.exists():
                    ASCIIColors.red(f"  Path does not exist: {target_p}")
                    continue
                try:
                    if target_p.is_dir():
                        imported = sub_ws.import_folder(target_p)
                        ASCIIColors.success(f"  ✓ Imported folder with {len(imported)} file(s) into sub-workspace.")
                    else:
                        dest = sub_ws.import_file(target_p)
                        ASCIIColors.success(f"  ✓ Imported file: {dest.name} into sub-workspace.")
                except Exception as ex:
                    ASCIIColors.red(f"  Import failed: {ex}")
                continue

            if subcmd == "peek":
                if not arg:
                    arg = _safe_input_or_back("Enter reference file to peek at", "")
                if not arg:
                    continue
                content = sub_ws.peek_file(arg)
                ASCIIColors.panel(content, title=f"[bold cyan]👁️ Peek: {arg}[/bold cyan]", border_style="cyan")
                continue

            if subcmd in ("load", "unlock"):
                if not arg:
                    ASCIIColors.red("  Usage: /subws load <file1> [file2]...")
                    continue
                targets = [t.strip() for t in arg.replace(",", " ").split() if t.strip()]
                for t in targets:
                    if sub_ws.load_file(t):
                        ASCIIColors.green(f"  ✓ Loaded into context [C]: sub_workspace/{t}")
                    else:
                        ASCIIColors.red(f"  ✗ File not found in sub-workspace: {t}")
                continue

            if subcmd in ("unload", "lock"):
                if not arg:
                    ASCIIColors.red("  Usage: /subws unload <file1> [file2]...")
                    continue
                targets = [t.strip() for t in arg.replace(",", " ").split() if t.strip()]
                for t in targets:
                    if sub_ws.unload_file(t):
                        ASCIIColors.green(f"  ✓ Unloaded to [U]: sub_workspace/{t}")
                    else:
                        ASCIIColors.yellow(f"  File was not loaded: {t}")
                continue

            if subcmd in ("clear", "unload-all"):
                cnt = sub_ws.unload_all()
                ASCIIColors.green(f"  ✓ Unloaded all {cnt} reference file(s) from context.")
                continue

            if subcmd in ("remove", "delete", "rm"):
                if not arg:
                    arg = _safe_input_or_back("Enter file to remove from sub-workspace", "")
                if not arg:
                    continue
                if sub_ws.remove_path(arg):
                    ASCIIColors.green(f"  ✓ Removed: {arg}")
                else:
                    ASCIIColors.red(f"  Failed to remove '{arg}'. Verify path.")
                continue

            ASCIIColors.yellow(f"  Unknown subcommand: {subcmd}. Use '/subws help' for commands.")
            continue

        if user_input.lower() in ("/inspect", "/context", "/prompt"):
            ASCIIColors.rule("[bold cyan]🔍 Active Context & Parameter Inspector[/bold cyan]")
            try:
                active_tools = personality._discover_tools(
                    enable_data_tools=True,
                    enable_workspace_tools=True,
                    enable_shell=config.enable_shell_execution,
                    enable_python_exec=True,
                    enable_web_tools=True,
                    auto_load_document_editor=True,
                )
                full_sys = personality._build_system_prompt(active_tools, dynamic_effort=config.dynamic_effort)
                ws_ctx = personality._build_workspace_context_block()
                tok_sys = client.count_tokens(full_sys) if hasattr(client, "count_tokens") else len(full_sys) // 4
                max_ctx = getattr(client, "get_ctx_size", lambda: 8192)() or 8192
                pct = round((tok_sys / max_ctx) * 100, 1)

                info_lines = [
                    f"[bold]Model:[/bold]        {config.active_model_name} ({config.active_binding_name})",
                    f"[bold]Host Address:[/bold] {config.llm_binding_profiles.get(config.active_profile_alias, {}).get('binding_config', {}).get('host_address', 'default')}",
                    f"[bold]Temperature:[/bold]  {config.temperature}",
                    f"[bold]Max Tokens:[/bold]   {config.max_tokens_per_turn}",
                    f"[bold]Effort:[/bold]       {'Dynamic (auto)' if config.dynamic_effort else (config.reasoning_effort or 'default')}",
                    f"[bold]Memory:[/bold]       {'ENABLED' if config.enable_memory and personality.memory_manager else 'DISABLED'} (DB: {getattr(getattr(personality, 'memory_manager', None), 'resolved_disk_path', 'None')})",
                    f"[bold]Context Size:[/bold] {tok_sys:,} / {max_ctx:,} tokens ({pct}%)",
                    f"[bold]Tools:[/bold]        {len(active_tools)} available ({', '.join(sorted(list(active_tools.keys()))[:8])}...)"
                ]
                ASCIIColors.panel("\n".join(info_lines), title="[bold green]Parameters[/bold green]", border_style="green")

                if personality.memory_manager:
                    try:
                        w_zone = personality.memory_manager.build_working_zone() or "(No active Level 1 memories)"
                        h_zone = personality.memory_manager.build_handles_zone() or "(No Level 2 deep memory handles)"
                        ASCIIColors.panel(f"[bold cyan]Working Memory (L1):[/bold cyan]\n{w_zone}\n\n[bold yellow]Deep Memory Handles (L2):[/bold yellow]\n{h_zone}", title="[bold purple]Memory State[/bold purple]", border_style="purple")
                    except Exception as ex:
                        ASCIIColors.warning(f"Failed to read memory zones: {ex}")

                dump_p = Path(config.workspace_path) / ".lollms/lollms_code" / "_debug_dumps" / "last_context_preview.log"
                dump_p.parent.mkdir(parents=True, exist_ok=True)
                dump_p.write_text(full_sys + "\n\n" + (ws_ctx or ""), encoding="utf-8")
                ASCIIColors.info(f"Full system prompt & context dumped to: {dump_p}")
            except Exception as ex:
                ASCIIColors.error(f"Failed to generate context preview: {ex}")
            continue

        if user_input.lower().startswith(("/effort", "/reasoning-effort")):
            parts = user_input.strip().split(maxsplit=1)
            arg = parts[1].strip() if len(parts) > 1 else ""
            if not arg:
                curr = "Dynamic (auto)" if config.dynamic_effort else (config.reasoning_effort or "default")
                ASCIIColors.info(f"  Current reasoning effort: [yellow]{curr}[/yellow]")
                ASCIIColors.info("  Usage: /effort <none|low|medium|high|max|dynamic|default>")
            else:
                arg_clean = arg.lower().strip()
                if arg_clean == "dynamic":
                    config.dynamic_effort = True
                    config.reasoning_effort = None
                    config.save()
                    ASCIIColors.green("  ✓ Reasoning effort set to Dynamic (auto-adjusts via <effort> tags).")
                elif arg_clean == "default":
                    config.dynamic_effort = False
                    config.reasoning_effort = None
                    config.save()
                    ASCIIColors.green("  ✓ Reasoning effort reset to model default.")
                elif arg_clean in ("none", "low", "medium", "high", "max"):
                    config.dynamic_effort = False
                    config.reasoning_effort = arg_clean
                    config.save()
                    ASCIIColors.green(f"  ✓ Reasoning effort set to '{arg_clean.capitalize()}'.")
                else:
                    ASCIIColors.yellow(f"  Unknown effort level: '{arg}'. Choose from: none, low, medium, high, max, dynamic, default.")
            continue

        if user_input.lower() in ("/switch_model", "/switch-model", "/model", "/models"):
            _switch_active_model_profile(config, client)
            continue

        if user_input.lower() == "/config":
            saved = run_lollms_code_config_menu(config, client=client, personality=personality)
            if saved:
                try:
                    old_conv = getattr(personality, "_conversation", [])
                    client = create_client(config)
                    personality = create_coding_personality(config, client)
                    personality._conversation = old_conv
                    ASCIIColors.success("  🔄 LollmsClient and personality recreated with updated settings.")
                except Exception as ex:
                    ASCIIColors.error(f"  ❌ Failed to recreate client: {ex}")
            continue

        if user_input.lower() == "/shell":
            ASCIIColors.rule("[bold cyan]⚙️ Shell Autonomy Configuration[/bold cyan]")
            current_mode = config.shell_autonomy_level
            mode_color = "red" if current_mode == "full_access" else "green"
            ASCIIColors.info(f"Current shell autonomy level: [{mode_color}]{current_mode}[/{mode_color}]")

            if current_mode == "safe":
                ASCIIColors.red("\n  ⚠️  WARNING: Switching to 'full_access' mode grants the agent UNRESTRICTED access to your system shell.")
                ASCIIColors.red("  This means it can potentially execute destructive commands (e.g., `rm -rf`, `format`), modify system files, or install software without asking.")
                ASCIIColors.yellow("  Only enable this if you trust the agent and the task requires elevated privileges.")

                try:
                    confirm = input("\n  ❓ Type 'ENABLE FULL ACCESS' to proceed, or anything else to abort: ").strip()
                except (EOFError, KeyboardInterrupt):
                    ASCIIColors.yellow("\n  ❌ Aborted. Shell remains in 'safe' mode.")
                    continue

                if confirm == "ENABLE FULL ACCESS":
                    config.shell_autonomy_level = "full_access"
                    config.save()

                    if hasattr(client, 'tools') and hasattr(client.tools, 'mounted_libraries'):
                        if 'system_shell' in client.tools.mounted_libraries:
                            lib = client.tools.mounted_libraries['system_shell']
                            if hasattr(lib, 'init_tools_library'):
                                lib.init_tools_library({"autonomy_level": "full_access"})
                                ASCIIColors.red("\n  🔓 Shell autonomy set to 'full_access'. The agent now has unrestricted shell access.")
                            else:
                                ASCIIColors.yellow("\n  ⚠️ Config saved, but the active tool library does not support hot-reloading. Please restart lollms-code.")
                        else:
                            try:
                                client.tools.mount_tool_library('system_shell')
                                lib = client.tools.mounted_libraries['system_shell']
                                if hasattr(lib, 'init_tools_library'):
                                    lib.init_tools_library({"autonomy_level": "full_access"})
                                    ASCIIColors.red("\n  🔓 Shell library mounted and autonomy set to 'full_access'.")
                                else:
                                    ASCIIColors.yellow("\n  ⚠️ Config saved, but the active tool library does not support hot-reloading. Please restart lollms-code.")
                            except Exception as e:
                                ASCIIColors.yellow(f"\n  ⚠️ Failed to mount system_shell library: {e}. Please restart lollms-code.")
                    else:
                        ASCIIColors.yellow("\n  ⚠️ Config saved, but client tool binding is unavailable for hot-reload. Please restart lollms-code.")
                else:
                    ASCIIColors.green("\n  ✅ Aborted. Shell remains in 'safe' mode.")
            else:
                ASCIIColors.green("\n  Shell is currently in 'full_access' mode.")
                try:
                    confirm = input("\n  ❓ Switch back to 'safe' mode? (y/n): ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    ASCIIColors.yellow("\n  ❌ Aborted.")
                    continue

                if confirm in ("y", "yes"):
                    config.shell_autonomy_level = "safe"
                    config.save()

                    if hasattr(client, 'tools') and hasattr(client.tools, 'mounted_libraries'):
                        if 'system_shell' in client.tools.mounted_libraries:
                            lib = client.tools.mounted_libraries['system_shell']
                            if hasattr(lib, 'init_tools_library'):
                                lib.init_tools_library({"autonomy_level": "safe"})
                                ASCIIColors.green("\n  🛡️ Shell autonomy set back to 'safe'.")
                            else:
                                ASCIIColors.yellow("\n  ⚠️ Config saved, but the active tool library does not support hot-reloading. Please restart lollms-code.")
                        else:
                            ASCIIColors.yellow("\n  ⚠️ Config saved, but the 'system_shell' library is not mounted. Please restart lollms-code.")
                    else:
                        ASCIIColors.yellow("\n  ⚠️ Config saved, but client tool binding is unavailable for hot-reload. Please restart lollms-code.")
                else:
                    ASCIIColors.yellow("\n  ❌ Aborted. Shell remains in 'full_access' mode.")

            ASCIIColors.rule()
            continue        
        if user_input.lower() == "/shell":
            ASCIIColors.rule("[bold cyan]⚙️ Shell & Execution Autonomy Configuration[/bold cyan]")
            current_mode = config.shell_autonomy_level
            mode_color = "red" if current_mode == "full_access" else ("yellow" if current_mode == "strict" else "green")
            ASCIIColors.info(f"Current execution autonomy level: [{mode_color}]{current_mode.upper()}[/{mode_color}]")

            print("\n  Available Autonomy Levels:")
            print("    [1] STRICT      — Ask for permission on EVERY code run and shell command.")
            print("    [2] SAFE        — Auto-run benign code, plots, docx/pdf/pptx; prompt ONLY on process spawning & shell escapes.")
            print("    [3] FULL ACCESS — Unrestricted shell & code execution without prompts.")

            try:
                choice = input("\n  Select level [1/2/3] (press Enter to keep current): ").strip()
            except (EOFError, KeyboardInterrupt):
                ASCIIColors.yellow("\n  Aborted.")
                continue

            level_map = {"1": "strict", "2": "safe", "3": "full_access"}
            new_level = level_map.get(choice)
            if new_level and new_level != config.shell_autonomy_level:
                config.shell_autonomy_level = new_level
                config.save()

                if hasattr(client, 'tools') and hasattr(client.tools, 'mounted_libraries'):
                    for tool_lib in ("system_shell", "execute_python"):
                        if tool_lib in client.tools.mounted_libraries:
                            lib = client.tools.mounted_libraries[tool_lib]
                            if hasattr(lib, 'init_tools_library'):
                                lib.init_tools_library({
                                    "autonomy_level": new_level,
                                    "auto_approve": config.auto_approve_python if new_level != "full_access" else True
                                })
                ASCIIColors.green(f"  ✓ Execution autonomy updated to '{new_level.upper()}'.")
            else:
                ASCIIColors.info(f"  Autonomy level remains '{config.shell_autonomy_level.upper()}'.")

            ASCIIColors.rule()
            continue

        if user_input.lower() == "/files":
            ws_stats = get_workspace_stats(personality)
            if not ws_stats["loaded_files"]:
                ASCIIColors.yellow("  No files are currently loaded in context [C].")
            else:
                _render_files_table(ws_stats["loaded_files"], "Loaded Context Files [C]")
            continue
            
        cmd_parts = user_input.split(maxsplit=1)
        cmd = cmd_parts[0].lower()
        if cmd in ("/load", "/unload", "/lock", "/hide", "/unhide"):
            if len(cmd_parts) < 2 or not cmd_parts[1].strip():
                ASCIIColors.red(f"  Usage: {cmd} <file1> [file2] ... or {cmd} all")
                continue

            action = cmd[1:]
            targets = [t.strip() for t in cmd_parts[1].replace(",", " ").split() if t.strip()]

            try:
                result = personality.change_file_visibility(targets, action)
                status_str = result.get("status_str", "Action completed.")

                if "🛑 BLOCKED" in status_str or "❌" in status_str:
                    ASCIIColors.red(f"\n  {status_str}")
                else:
                    ASCIIColors.green(f"\n  {status_str}")

                object.__setattr__(personality, '_last_ws_sync_time', 0.0)

                ws_stats = get_workspace_stats(personality)
                if ws_stats["loaded_files"]:
                    ASCIIColors.rich_print("")
                    _render_files_table(ws_stats["loaded_files"], "Remaining Loaded Context Files [C]")
                else:
                    ASCIIColors.yellow("\n  📂 No files are currently loaded in context.")
                
                _display_context_status(personality, client)
            except (AttributeError, KeyError, OSError, RuntimeError, ValueError) as e:
                ASCIIColors.red(f"\n  ❌ Error unloading files: {e}")
            continue

        if user_input.lower() == "/workspace":
            new_personality = _switch_workspace_interactive(config, client)
            if new_personality:
                personality = new_personality
                # Reload prompt history for the newly active workspace
                prompt_history_file = get_workspace_prompt_history_file(config.workspace_path)
                history = PersistentHistory(prompt_history_file)
                # Retarget image staging to the new workspace sandbox so the
                # next /paste lands where the tools are actually allowed to read.
                try:
                    _new_stage = Path(config.workspace_path) / ".lollms_code" / "attachments"
                    _new_stage.mkdir(parents=True, exist_ok=True)
                    attached_images.set_stage_dir(_new_stage)
                except OSError:
                    pass

                _index_workspace_with_progress(personality, client)
                ws_path_display = Path(config.workspace_path).resolve()
                try:
                    ws_path_display = ws_path_display.relative_to(Path.home())
                    ws_path_display = f"~/{ws_path_display}"
                except ValueError:
                    pass

                ASCIIColors.panel(
                    f"[cyan]New Workspace:[/cyan] {ws_path_display}",
                    title="[bold green]📂 Workspace Switched[/bold green]",
                    border_style="green"
                )

                ws_stats = get_workspace_stats(personality)
                if ws_stats["total_indexed"] > 0:
                    stats_content = (
                        f"[cyan]Indexed Files:[/cyan] {ws_stats['total_indexed']}\n"
                        f"[cyan]Loaded in Context:[/cyan] {ws_stats['total_loaded']}"
                    )
                    ASCIIColors.panel(stats_content, title="[bold blue]📂 Workspace Telemetry[/bold blue]", border_style="blue")

                    if ws_stats["loaded_files"]:
                        _render_files_table(ws_stats["loaded_files"], "Pre-loaded Context Files [C]")
            continue
        
        history.add(user_input)
        ASCIIColors.rule("[bold green]🤖 Agent[/bold green]")
        ASCIIColors.rich_print("") # Ensure output starts on a new line

        renderer._first_token_printed = False

        start_time = time.time()
        cli_confirm_handler = make_cli_confirm_handler(config)
        staged_images = attached_images.paths()
        if staged_images:
            ASCIIColors.info(f"  📎 Sending {len(staged_images)} staged image(s) with this prompt.")
        try:
            _interactive_kwargs = {
                "max_reasoning_steps": config.max_reasoning_steps,
                "temperature": config.temperature,
                "n_predict": config.max_tokens_per_turn,
                "enable_artefacts": True,
                "use_internal_history": True,
                "enable_shell": config.enable_shell_execution,
                "enable_python_exec": True,
                "enable_workspace_tools": True,
                "allow_computer_use": getattr(config, "allow_computer_use", False),
                "event_mode": EventMode.FULL_CALLBACK_MODE,
                "enforce_end_tag": True,
                "shell_autonomy_level": config.shell_autonomy_level,
                "python_autonomy_level": config.shell_autonomy_level,
                "auto_approve_python": getattr(config, "auto_approve_python", False),
                "confirm_handler": cli_confirm_handler,
                "debug": config.debug,
                "debug_export": config.debug,
                "reasoning_effort": config.reasoning_effort,
                "dynamic_effort": config.dynamic_effort,
            }
            if staged_images:
                _interactive_kwargs["images"] = staged_images
            result = _run_cli_turn(
                personality, client, config, user_input, renderer, _interactive_kwargs,
            )
        except KeyboardInterrupt:
            attached_images.clear()
            if hasattr(client, 'cancel'):
                client.cancel()
            ASCIIColors.yellow("\n\n⚠️  Cancelled.")
            continue
        except (RuntimeError, ValueError, OSError, ConnectionError) as e:
            if config.debug:
                trace_exception(e)
            ASCIIColors.red(f"\n💥 Error: {e}")
            continue

        drop_warning_if_any(bool(staged_images), result if isinstance(result, dict) else {})
        attached_images.clear()

        # Flush the renderer to ensure any unclosed tags are printed
        renderer.flush()

        # Save the updated conversation history to the project directory
        if hasattr(personality, "_project_history_file"):
            personality.save_history_to_disk(personality._project_history_file)

        if hasattr(client, 'llm') and hasattr(client.llm, 'flush_stream'):
            try:
                client.llm.flush_stream()
            except (RuntimeError, OSError) as e:
                ASCIIColors.warning(f"Failed to flush LLM stream: {e}")

        elapsed = time.time() - start_time
        ctx_h = result.get("context_health", {})
        ctx_str = ""
        if ctx_h and ctx_h.get("max_tokens", 0) > 0:
            ctx_str = f" | Ctx: {ctx_h.get('fill_percentage', 0.0):.1f}%"
        
        effort_disp = 'Dynamic' if config.dynamic_effort else (config.reasoning_effort or 'default')
        ASCIIColors.rich_print(f"\n[dim]⏱️  {elapsed:.1f}s | Rounds: {result.get('rounds', 0)} | Tools: {len(result.get('tool_calls', []))} | Temp: {config.temperature} | Effort: {effort_disp}{ctx_str}[/dim]")


# ── HIERARCHICAL CONFIGURATION SYSTEM ─────────────────────────────────────────

def _launch_lollms_client_wizard_submenu(
    shared_config_map: dict[str, str],
    cli_env_path: Optional[str] = None
):
    """
    Embeds the low-level LollmsClient provider & model wizard as a non-standalone sub-menu.
    The host application (lollms_code) owns the persistence and save lifecycle.
    """
    from lollms_client.lollms_config_cli_env import (
        build_wizard_menu,
        _is_back_choice,
    )
    wizard_menu, wizard_state = build_wizard_menu(
        config_map=shared_config_map,
        title="🧠 Models & Provider Profiles (Lollms Client Submenu)",
        exit_text="↩ Back to Agent Config",
        exit_behavior="discard",
        standalone=False,
        cli_env_path=cli_env_path,
    )
    while True:
        selection = wizard_menu.run()
        if _is_back_choice(selection):
            break
        if callable(selection):
            res = selection()
            if _is_back_choice(res):
                break
        if wizard_state.get("exited"):
            break


def _configure_shell_autonomy_menu(config: CodeAgentConfig, client=None):
    """Sub-menu for configuring system shell and Python code execution policies."""
    from ascii_colors import Menu
    from lollms_client.lollms_config_cli_env import _is_back_choice, _safe_select, _BACK_VALUE

    while True:
        mode_labels = {
            "strict": "STRICT (Prompt for all code/shell actions)",
            "safe": "SAFE (Auto-run benign code, plots, pptx/pdf/docx; prompt on process spawning)",
            "full_access": "FULL ACCESS (Unrestricted execution)"
        }
        mode_label = mode_labels.get(config.shell_autonomy_level, config.shell_autonomy_level.upper())
        approve_label = "YES (Skip confirmation entirely)" if config.auto_approve_python else "NO (Prompt when required)"
        shell_exec_label = "ENABLED" if config.enable_shell_execution else "DISABLED"

        menu = Menu("🛡️ Shell & Code Execution Policies", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro("Configure execution privileges and human-in-the-loop security boundaries.")
        menu.add_choice(f"🔒 Autonomy Level: [{config.shell_autonomy_level.upper()}]", value="select_autonomy")
        menu.add_choice(f"🐚 Shell Kind: [{config.shell_kind}]", value="select_shell")
        menu.add_choice(f"⚡ Global Python Auto-Approve: [{approve_label}]", value="toggle_auto_approve")
        menu.add_choice(f"💻 Shell Tool Execution: [{shell_exec_label}]", value="toggle_shell")
        menu.add_choice("↩ Back", value=_BACK_VALUE)

        selection = menu.run()
        if _is_back_choice(selection):
            break

        if selection == "select_autonomy":
            chosen = _safe_select("Select autonomy tier:", ["safe", "strict", "full_access"])
            if chosen:
                config.shell_autonomy_level = chosen
                ASCIIColors.green(f"  ✓ Autonomy set to '{chosen.upper()}'.")
        elif selection == "select_shell":
            chosen = _safe_select("Select shell kind:", ["auto", "cmd", "powershell", "pwsh", "bash", "sh"])
            if chosen:
                config.shell_kind = chosen
                ASCIIColors.green(f"  ✓ Shell kind set to '{chosen}'.")
        elif selection == "toggle_auto_approve":
            config.auto_approve_python = not config.auto_approve_python
            status = "enabled (runs will not prompt)" if config.auto_approve_python else "disabled (runs will prompt based on autonomy level)"
            ASCIIColors.cyan(f"  ℹ️ Python auto-approval {status}.")
        elif selection == "toggle_shell":
            config.enable_shell_execution = not config.enable_shell_execution
            status = "enabled" if config.enable_shell_execution else "disabled"
            ASCIIColors.cyan(f"  ℹ️ Shell execution tool {status}.")

        # Hot-reload active tool libraries if client is connected
        if client and hasattr(client, "tools") and hasattr(client.tools, "mounted_libraries"):
            for tool_lib in ("system_shell", "execute_python"):
                if tool_lib in client.tools.mounted_libraries:
                    lib = client.tools.mounted_libraries[tool_lib]
                    if hasattr(lib, "init_tools_library"):
                        lib.init_tools_library({
                            "autonomy_level": config.shell_autonomy_level,
                            "shell": getattr(config, "shell_kind", "auto"),
                            "auto_approve": config.auto_approve_python,
                        })


def _configure_reasoning_menu(config: CodeAgentConfig, personality=None):
    """Sub-menu for configuring sampling parameters and token budgets."""
    from ascii_colors import Menu
    from lollms_client.lollms_config_cli_env import _is_back_choice, _safe_input, _safe_select, _BACK_VALUE

    while True:
        effort_label = "Dynamic (auto)" if config.dynamic_effort else (config.reasoning_effort or "default")
        dyn_label = "ENABLED" if config.dynamic_effort else "DISABLED"

        steps_display = "∞ (Infinite ⚠️)" if config.max_reasoning_steps <= 0 else str(config.max_reasoning_steps)

        menu = Menu("🎛️ Agent Reasoning & Budgets", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro("Tune sampling temperature, max reasoning steps, token ceilings, and thinking effort.")
        menu.add_choice(f"🌡️  Temperature: [{config.temperature}]", value="temp")
        menu.add_choice(f"🔄 Max Reasoning Steps: [{steps_display}]", value="steps")
        menu.add_choice(f"📊 Max Tokens / Turn: [{config.max_tokens_per_turn}]", value="tokens")
        menu.add_choice(f"🧠 Reasoning Effort: [{effort_label}]", value="effort")
        menu.add_choice(f"⚡ Dynamic Effort Scaling: [{dyn_label}]", value="dynamic_effort")
        menu.add_choice("↩ Back", value=_BACK_VALUE)

        selection = menu.run()
        if _is_back_choice(selection):
            break

        if selection == "temp":
            raw = _safe_input("Enter sampling temperature (0.0 - 1.2)", str(config.temperature))
            try:
                config.temperature = max(0.0, min(1.5, float(raw)))
                ASCIIColors.green(f"  ✓ Temperature set to {config.temperature}")
            except ValueError:
                ASCIIColors.warning("  Invalid number.")
        elif selection == "steps":
            raw = _safe_input("Enter maximum reasoning rounds (0 or -1 for infinite ⚠️)", str(config.max_reasoning_steps))
            try:
                val = int(raw)
                if val <= 0:
                    config.max_reasoning_steps = 0
                    ASCIIColors.warning("\n  ⚠️ WARNING: Infinite reasoning steps selected (0).")
                    ASCIIColors.warning("     The agent will run indefinitely until <done/> is emitted or manually cancelled.")
                    ASCIIColors.warning("     Monitor token consumption and tool execution carefully.\n")
                else:
                    config.max_reasoning_steps = val
                    ASCIIColors.green(f"  ✓ Max steps set to {config.max_reasoning_steps}")
            except ValueError:
                ASCIIColors.warning("  Invalid integer.")
        elif selection == "tokens":
            raw = _safe_input("Enter max tokens generated per turn", str(config.max_tokens_per_turn))
            try:
                config.max_tokens_per_turn = max(256, int(raw))
                if personality:
                    personality.max_tokens_per_turn = config.max_tokens_per_turn
                ASCIIColors.green(f"  ✓ Max tokens per turn set to {config.max_tokens_per_turn}")
            except ValueError:
                ASCIIColors.warning("  Invalid integer.")
        elif selection == "effort":
            chosen = _safe_select("Select base reasoning effort level:", ["default", "none", "low", "medium", "high", "max"])
            if chosen:
                if chosen == "default":
                    config.reasoning_effort = None
                    ASCIIColors.green("  ✓ Reasoning effort set to model default.")
                else:
                    config.reasoning_effort = chosen
                    ASCIIColors.green(f"  ✓ Reasoning effort set to '{chosen}'.")
        elif selection == "dynamic_effort":
            config.dynamic_effort = not config.dynamic_effort
            ASCIIColors.cyan(f"  ℹ️ Dynamic reasoning effort scaling {'enabled' if config.dynamic_effort else 'disabled'}.")


def _run_cli_turn(
    personality: LollmsPersonality,
    client: LollmsClient,
    config: CodeAgentConfig,
    prompt: str,
    streaming_callback,
    base_kwargs: dict,
):
    """Run one CLI turn, routing through the Multi-Agent harness when enabled.

    ``base_kwargs`` are the standard ``personality.chat(...)`` arguments, used
    verbatim for the direct-answer path and as the worker/orchestrator chat
    kwargs. When the mode is off (or anything fails) this is a pure passthrough
    to ``personality.chat``.
    """
    if getattr(config, "enable_multi_agent_mode", False):
        try:
            from lollms_client.lollms_agentic.harness import build_harness
            from lollms_client.lollms_agentic.model_ranking import build_ranking_config, load_config, save_config

            ranking_path = (config.ma_ranking_config_path or None) \
                if getattr(config, "ma_ranking_config_path", "") else None
            ranking = load_config(ranking_path)
            # Reconcile the saved ranking with the LIVE model profiles before
            # the harness draws from it: the JSON is a snapshot and goes stale
            # when a profile is added/removed/rebound (e.g. a model moved from a
            # local llama_cpp binding to a remote lollms one). Keeps alias,
            # binding and enabled state in sync with the real config.
            if ranking.models and getattr(config, "llm_model_profiles", None):
                try:
                    from lollms_client.lollms_agentic.model_ranking import sync_config_with_profiles
                    ranking, _synced = sync_config_with_profiles(
                        ranking, config.llm_model_profiles
                    )
                    if _synced and ranking.is_active:
                        save_config(ranking, ranking_path)
                except Exception as _sync_err:
                    if getattr(config, "debug", False):
                        trace_exception(_sync_err)
            if not ranking.models and getattr(config, "llm_model_profiles", None):
                # First use: stage a ranking from the configured LLM profiles.
                ranking = build_ranking_config(
                    config.llm_model_profiles,
                    binding_resolver=lambda alias: config.binding_name_for_alias(alias) if hasattr(config, "binding_name_for_alias") else "",
                    limits={
                        "max_orchestrator_rounds": config.ma_max_rounds,
                        "max_worker_rounds": config.ma_worker_rounds,
                        "max_agents_per_turn": config.ma_max_agents,
                        "max_total_rounds": config.ma_max_total_rounds,
                    },
                )
                if getattr(config, "ma_harness_model", ""):
                    ranking.harness_model = config.ma_harness_model
                if getattr(config, "ma_orchestrator_model", ""):
                    ranking.orchestrator_model = config.ma_orchestrator_model
                if ranking.is_active:
                    save_config(ranking, ranking_path)
                    ASCIIColors.info(
                        f"[CLI] Multi-agent ranking staged automatically ({len(ranking.models)} model profile(s)). "
                        "Run /config → Multi-Agent Collaboration to inspect it."
                    )

            # Build the harness. Both the direct-answer path and worker/orchestrator
            # turns reuse the CLI chat kwargs. Strip the keys the harness passes
            # itself (passing both would raise "multiple values for keyword arg").
            # `images` are handed to the harness as *references* (A1, A2, …) so
            # the orchestrator/workers never re-embed the bytes.
            _base = dict(base_kwargs)
            _staged_images = list(_base.get("images") or [])
            _ma_kwargs = {k: v for k, v in _base.items()
                          if k not in ("prompt", "lollms_client", "streaming_callback",
                                       "enforce_end_tag", "max_nb_rounds",
                                       "max_reasoning_steps", "max_steps", "images")}
            object.__setattr__(config, "_ma_chat_kwargs", dict(_ma_kwargs))
            object.__setattr__(config, "_ma_worker_chat_kwargs", dict(_ma_kwargs))
            harness = build_harness(
                personality, client, config,
                callback=streaming_callback,
                ranking_path=ranking_path,
            )
            if harness is not None and harness.ranking.is_active:
                _lg_started = False
                if getattr(config, "ma_log_to_file", False):
                    try:
                        from lollms_client.lollms_agentic.session_log import start_session_log
                        _ws = getattr(config, "workspace_path", None) or None
                        _lg = start_session_log(_ws)
                        _lg.log("SESSION", f"USER PROMPT: {prompt}")
                        _lg.log("SESSION", f"harness model={getattr(harness, 'harness_model', '')} "
                                           f"ranking={harness.ranking.mode} "
                                           f"models={[m.alias for m in harness.ranking.active_models()]}")
                        _lg_started = True
                        if _lg.path:
                            ASCIIColors.cyan(f"  📝 Logging this multi-agent session to {_lg.path}")
                    except Exception as _log_err:
                        ASCIIColors.warning(f"  Could not start session log: {_log_err}")
                try:
                    return harness.run(prompt, images=_staged_images)
                finally:
                    if _lg_started:
                        try:
                            from lollms_client.lollms_agentic.session_log import stop_session_log
                            stop_session_log()
                        except Exception:
                            pass
            if harness is not None:
                _r = harness.ranking
                if not _r.models:
                    _why = "no model ranking has been staged yet"
                elif _r.mode != "active":
                    _why = "the ranking is REVOKED"
                else:
                    _why = "every ranked model is EXCLUDED"
                ASCIIColors.warning(
                    f"[CLI] Multi-agent mode is enabled but {_why} — using the standard "
                    "agent loop. Run /config → Multi-Agent Collaboration to stage / "
                    "re-activate the ranking."
                )
        except Exception as _ma_err:
            if getattr(config, "debug", False):
                trace_exception(_ma_err)
            ASCIIColors.warning(
                f"[CLI] Multi-agent harness failed ({_ma_err}) — falling back to the standard agent loop."
            )

    return personality.chat(prompt=prompt, lollms_client=client,
                            streaming_callback=streaming_callback, **base_kwargs)


def _configure_multi_agent_menu(config: CodeAgentConfig, client=None):
    """Sub-menu for the Multi-Agent Collaboration mode (ranking + harness)."""
    from ascii_colors import Menu
    from lollms_client.lollms_config_cli_env import _safe_input, _is_back_choice, _BACK_VALUE
    from lollms_client.lollms_agentic.model_ranking import (
        build_ranking_config, reprocess_config, save_config, load_config,
        export_config, import_config, summarize_config, sync_config_with_profiles,
    )

    def _path():
        raw = str(getattr(config, "ma_ranking_config_path", "") or "").strip()
        return Path(raw).expanduser() if raw else None

    def _llm_call():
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

    while True:
        cfg = load_config(_path())
        # Reconcile with the live model profiles so a newly added/renamed/removed
        # model is reflected without a manual reprocess (the saved ranking is a
        # snapshot and otherwise stays stale).
        try:
            _live_profiles = getattr(config, "llm_model_profiles", None) or {}
            cfg, _synced = sync_config_with_profiles(cfg, _live_profiles)
            if _synced:
                save_config(cfg, _path())
                ASCIIColors.cyan("  🔄 Ranking refreshed to match your current model profiles.")
        except Exception:
            pass
        mode_badge = "ENABLED" if getattr(config, "enable_multi_agent_mode", False) else "DISABLED"
        state_badge = "ACTIVE" if cfg.is_active else ("REVOKED" if cfg.models else "EMPTY")
        active_models = cfg.active_models() if cfg.models else []
        top = active_models[0].alias if active_models else "-"

        menu = Menu("🤝 Multi-Agent Collaboration", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro(
            f"Mode: [bold]{mode_badge}[/bold] | Ranking: [bold]{state_badge}[/bold] | "
            f"Models: {len(active_models)}/{len(cfg.models)} active | Top: {top} | "
            f"Harness: {cfg.harness_model or '-'}"
        )
        menu.add_choice(f"🔌 Multi-Agent Mode: [{mode_badge}]", value="toggle_mode")
        menu.add_choice("🔍 Spawn / Reprocess Model Ranking", value="spawn")
        menu.add_choice("⛔ Revoke / Re-activate Ranking", value="revoke")
        menu.add_choice(
            f"🎯 Active Models: [{len(active_models)}/{len(cfg.models)} enabled]",
            value="active_models",
        )
        _pinned = sum(1 for m in cfg.models if getattr(m, "manual_rank", None))
        menu.add_choice(
            f"🎚️ Manually Rank Models: [{_pinned} pinned]",
            value="manual_rank",
        )
        menu.add_choice(f"🧭 Harness Agent Model: [{cfg.harness_model or 'auto'}]", value="harness")
        menu.add_choice(f"🎼 Orchestrator Model: [{cfg.orchestrator_model or 'auto'}]", value="orchestrator")
        menu.add_choice(
            f"📏 Budgets (orch={config.ma_max_rounds}, worker={config.ma_worker_rounds}, "
            f"agents={config.ma_max_agents}, total={config.ma_max_total_rounds})",
            value="budgets",
        )
        menu.add_choice(
            f"🌐 Internet Enrichment: [{'ON' if getattr(config, 'ma_enable_internet_enrichment', False) else 'OFF'}]",
            value="internet",
        )
        menu.add_choice(
            f"📝 Log all to file: [{'ON' if getattr(config, 'ma_log_to_file', False) else 'OFF'}]",
            value="log_file",
        )
        menu.add_choice(
            f"🔍 Show sub-agent prompts: [{'ON' if getattr(config, 'ma_show_prompts', False) else 'OFF'}]",
            value="show_prompts",
        )
        menu.add_choice("📊 Show Ranked Models", value="show")
        menu.add_choice("📤 Export Ranking", value="export")
        menu.add_choice("📥 Import Ranking", value="import")
        menu.add_choice("↩ Back", value=_BACK_VALUE)

        selection = menu.run()
        if _is_back_choice(selection):
            config.save()
            break

        if selection == "toggle_mode":
            config.enable_multi_agent_mode = not getattr(config, "enable_multi_agent_mode", False)
            ASCIIColors.cyan(
                f"  ℹ️ Multi-Agent Collaboration mode "
                f"{'enabled' if config.enable_multi_agent_mode else 'disabled'}."
            )
        elif selection == "log_file":
            config.ma_log_to_file = not getattr(config, "ma_log_to_file", False)
            if config.ma_log_to_file:
                ASCIIColors.cyan(
                    "  ℹ️ File logging enabled — multi-agent logs are written to "
                    "<workspace>/.lollms/logs/."
                )
            else:
                ASCIIColors.cyan("  ℹ️ File logging disabled.")
        elif selection == "show_prompts":
            config.ma_show_prompts = not getattr(config, "ma_show_prompts", False)
            ASCIIColors.cyan(
                f"  ℹ️ Sub-agent prompt display "
                f"{'enabled' if config.ma_show_prompts else 'disabled'}."
            )
        elif selection in ("spawn", "revoke"):
            if selection == "revoke":
                if not cfg.models:
                    ASCIIColors.warning("  No ranking to revoke — spawn one first.")
                else:
                    if cfg.is_active:
                        cfg.revoke()
                    else:
                        cfg.activate()
                    save_config(cfg, _path())
                    ASCIIColors.green(
                        "  ✓ Ranking revoked (kept but ignored)." if not cfg.is_active
                        else "  ✓ Ranking re-activated."
                    )
            else:
                profiles = getattr(config, "llm_model_profiles", None) or {}
                if not profiles:
                    ASCIIColors.warning("  No LLM model profiles configured — add some in the Models wizard first.")
                else:
                    use_internet = bool(getattr(config, "ma_enable_internet_enrichment", False))
                    llm_call = _llm_call() if use_internet else None
                    if use_internet and llm_call is None:
                        ASCIIColors.warning("  No reachable LLM client for internet enrichment — using profile heuristics.")
                    elif use_internet:
                        _model_hint = ""
                        try:
                            _model_hint = (
                                getattr(getattr(client, "llm", None), "model_name", "") or ""
                            )
                        except Exception:
                            _model_hint = ""
                        ASCIIColors.cyan(
                            f"  🌐 Internet enrichment enabled — probing capabilities of "
                            f"{len(profiles)} profile(s) via a one-shot LLM call"
                            + (f" (model: {_model_hint})" if _model_hint else "")
                            + "…"
                        )
                    cfg = reprocess_config(
                        cfg, model_profiles=profiles,
                        llm_call=llm_call, enable_internet=use_internet and llm_call is not None,
                    ) if cfg.models else build_ranking_config(
                        profiles, llm_call=llm_call,
                        enable_internet=use_internet and llm_call is not None,
                        limits={
                            "max_orchestrator_rounds": config.ma_max_rounds,
                            "max_worker_rounds": config.ma_worker_rounds,
                            "max_agents_per_turn": config.ma_max_agents,
                            "max_total_rounds": config.ma_max_total_rounds,
                        },
                    )
                    if getattr(config, "ma_harness_model", ""):
                        cfg.harness_model = config.ma_harness_model
                    if getattr(config, "ma_orchestrator_model", ""):
                        cfg.orchestrator_model = config.ma_orchestrator_model
                    save_config(cfg, _path())
                    ASCIIColors.green(f"  ✓ Ranking staged: {summarize_config(cfg)}")
        elif selection == "active_models":
            ranked = cfg.ranked()
            if not ranked:
                ASCIIColors.warning("  No ranked models yet — spawn a ranking first.")
                continue
            # Surface profiles that exist in the config but not in the ranking —
            # they can't be selected until the ranking is (re)spawned.
            try:
                known_profiles = set((getattr(config, "llm_model_profiles", None) or {}).keys())
                ranked_aliases = {m.alias for m in ranked}
                missing = sorted(known_profiles - ranked_aliases)
                if missing:
                    ASCIIColors.warning(
                        f"  ⚠️ {len(missing)} configured model profile(s) are not in the "
                        f"ranking yet: {', '.join(missing)}. "
                        "Run '🔍 Spawn / Reprocess Model Ranking' to include them."
                    )
            except Exception:
                pass
            pick = Menu("🎯 Select active models (space toggles, enter confirms)",
                        mode=Menu.MODE_CHECKBOX, enable_filtering=True,
                        exit_text="↩ Back")
            pick.set_intro(
                f"{len(active_models)}/{len(ranked)} model(s) currently active — "
                "only checked models may be drawn by the harness."
            )
            for m in ranked:
                flags = []
                if m.is_vlm:
                    flags.append("vlm")
                if m.supports_tools:
                    flags.append("tools")
                flags.append(f"ctx={m.ctx_size}")
                pick.add_checkbox(
                    f"#{m.rank} {m.alias}  [{m.binding_name or '?'}]  pert={m.pertinence:.2f}  "
                    f"({', '.join(flags)})",
                    value=m.alias,
                    checked=bool(m.enabled),
                )
            chosen = pick.run()
            if _is_back_choice(chosen) or chosen is None:
                continue
            chosen_set = {str(a) for a in (chosen if isinstance(chosen, (list, tuple, set)) else [chosen])}
            for m in cfg.models:
                cfg.edit_model(m.alias, enabled=m.alias in chosen_set)
            save_config(cfg, _path())
            if not cfg.active_models():
                ASCIIColors.warning(
                    "  ⚠️ No model is active — the harness will fall back to the default model."
                )
            else:
                ASCIIColors.green(
                    f"  ✓ Active models set — {len(cfg.active_models())}/{len(cfg.models)} enabled."
                )
        elif selection in ("harness", "orchestrator"):
            # Only ENABLED models are selectable — an excluded model must never
            # be pinned as harness / orchestrator.
            ranked = cfg.active_models()
            if not ranked:
                ASCIIColors.warning(
                    "  No active models — enable some via 'Active Models' or spawn a ranking first."
                )
                continue
            field = "ma_harness_model" if selection == "harness" else "ma_orchestrator_model"
            cur = getattr(config, field, "") or (cfg.harness_model if selection == "harness" else cfg.orchestrator_model)

            # Selectable list instead of a free-text alias prompt (easy to typo).
            pick = Menu(f"🧭 Select the {selection} model",
                        mode=Menu.MODE_RETURN, exit_text="↩ Back")
            pick.set_intro(f"{len(ranked)} active model(s) — current: {cur or 'auto (top-ranked planner)'}")
            pick.add_choice("✨ auto (top-ranked planner)", value="__AUTO__")
            for m in ranked:
                flags = []
                if m.is_vlm:
                    flags.append("vlm")
                if m.supports_tools:
                    flags.append("tools")
                flags.append(f"ctx={m.ctx_size}")
                if m.is_local:
                    flags.append("local")
                marker = "  ◀ current" if m.alias == cur else ""
                pick.add_choice(
                    f"#{m.rank} {m.alias}  [{m.binding_name or '?'}]  "
                    f"pert={m.pertinence:.2f}  ({', '.join(flags)}){marker}",
                    value=m.alias,
                )
            pick.add_choice("↩ Cancel", value=_BACK_VALUE)

            chosen = pick.run()
            if _is_back_choice(chosen):
                continue
            raw = "" if chosen == "__AUTO__" else str(chosen)
            setattr(config, field, raw)
            if selection == "harness":
                cfg.harness_model = raw
            else:
                cfg.orchestrator_model = raw
            save_config(cfg, _path())
            ASCIIColors.green(f"  ✓ {selection.title()} model set to '{raw or 'auto (top-ranked planner)'}'.")
        elif selection == "budgets":
            try:
                raw = _safe_input("Orchestrator rounds", str(config.ma_max_rounds))
                config.ma_max_rounds = max(1, min(60, int(raw)))
                raw = _safe_input("Default worker rounds", str(config.ma_worker_rounds))
                config.ma_worker_rounds = max(1, min(30, int(raw)))
                raw = _safe_input("Max agents per turn", str(config.ma_max_agents))
                config.ma_max_agents = max(1, min(24, int(raw)))
                raw = _safe_input("Global round budget", str(config.ma_max_total_rounds))
                config.ma_max_total_rounds = max(5, min(400, int(raw)))
                ASCIIColors.green("  ✓ Budgets updated.")
            except ValueError:
                ASCIIColors.warning("  Invalid integer — budgets unchanged.")
        elif selection == "internet":
            config.ma_enable_internet_enrichment = not getattr(config, "ma_enable_internet_enrichment", False)
            ASCIIColors.cyan(
                f"  ℹ️ Internet enrichment {'enabled' if config.ma_enable_internet_enrichment else 'disabled'}."
            )
        elif selection == "manual_rank":
            ranked = cfg.ranked()
            if not ranked:
                ASCIIColors.warning("  No ranked models yet — spawn a ranking first.")
                continue
            _mr_menu = Menu("🎚️ Manually rank models", mode=Menu.MODE_RETURN, exit_text="↩ Back")
            _mr_menu.set_intro(
                "Pick a model, then move it up/down or pin it to a position. "
                "A pinned model always precedes the auto-ranked ones."
            )
            for m in ranked:
                _pin = "📌 " if getattr(m, "manual_rank", None) else ""
                _mr_menu.add_choice(
                    f"{_pin}#{m.rank} {m.alias}  (pert={m.pertinence:.2f})",
                    value=m.alias,
                )
            _mr_menu.add_choice("🧹 Clear all manual pins", value="__CLEAR_ALL__")
            _mr_menu.add_choice("↩ Back", value=_BACK_VALUE)
            _picked = _mr_menu.run()
            if _is_back_choice(_picked) or _picked is None:
                continue
            if _picked == "__CLEAR_ALL__":
                cfg.clear_manual_ranks()
                save_config(cfg, _path())
                ASCIIColors.green("  ✓ Cleared all manual rank pins.")
                continue
            _alias = str(_picked)
            _act = Menu(f"🎚️ Rank '{_alias}'", mode=Menu.MODE_RETURN, exit_text="↩ Back")
            _act.add_choice("⬆️ Move up one", value="up")
            _act.add_choice("⬇️ Move down one", value="down")
            _act.add_choice("📌 Pin to top (rank 1)", value="top")
            _act.add_choice("🔢 Pin to a specific position…", value="pos")
            _act.add_choice("🚫 Clear pin (auto rank)", value="clear")
            _act.add_choice("🎯 Edit purposes (intelligence / speed / cost / coding / text / security / scouting)", value="purposes")
            _act.add_choice("↩ Back", value=_BACK_VALUE)
            _choice = _act.run()
            if _is_back_choice(_choice) or _choice is None:
                continue
            if _choice == "purposes":
                from lollms_client.lollms_agentic.model_ranking import (
                    PURPOSE_KEYS, PURPOSE_LABELS,
                )
                from lollms_client.lollms_config_cli_env import _safe_input
                _cap = cfg.by_alias().get(_alias)
                while True:
                    _pm = Menu(f"🎯 Purposes of '{_alias}'", mode=Menu.MODE_RETURN, exit_text="↩ Back")
                    _pm.set_intro(
                        "Each axis is 0-100% (default 50%). An explicitly set value "
                        "is LOCKED (manual); leave a field empty to return it to auto."
                    )
                    for _pk in PURPOSE_KEYS:
                        _val = _cap.purpose(_pk) if _cap else 0.5
                        _lock = "🔒" if (_cap and _cap.is_purpose_locked(_pk)) else "  "
                        _pm.add_choice(
                            f"{_lock} {PURPOSE_LABELS.get(_pk, _pk)}: {_val*100:.0f}%",
                            value=_pk,
                        )
                    _pm.add_choice("↩ Back", value=_BACK_VALUE)
                    _pk_sel = _pm.run()
                    if _is_back_choice(_pk_sel) or _pk_sel is None:
                        break
                    _cur = f"{( _cap.purpose(_pk_sel)*100 if _cap else 50):.0f}"
                    _raw = _safe_input(
                        f"Enter {PURPOSE_LABELS.get(_pk_sel, _pk_sel)} % (0-100, empty = auto)",
                        _cur,
                    )
                    if _raw is None:
                        continue
                    if str(_raw).strip() == "":
                        cfg.set_purpose(_alias, _pk_sel, None)
                    else:
                        try:
                            _pct = float(str(_raw).strip().rstrip("%"))
                            cfg.set_purpose(_alias, _pk_sel, max(0.0, min(100.0, _pct)) / 100.0)
                        except ValueError:
                            ASCIIColors.warning("  Not a valid number.")
                            continue
                    save_config(cfg, _path())
                continue
            if _choice == "up":
                cfg.move_manual(_alias, -1)
            elif _choice == "down":
                cfg.move_manual(_alias, +1)
            elif _choice == "top":
                cfg.set_manual_rank(_alias, 1)
            elif _choice == "clear":
                cfg.set_manual_rank(_alias, None)
            elif _choice == "pos":
                from lollms_client.lollms_config_cli_env import _safe_input
                _raw = _safe_input("Position (1 = top)", "1")
                try:
                    _pos = int(str(_raw).strip())
                    if _pos >= 1:
                        cfg.set_manual_rank(_alias, _pos)
                    else:
                        ASCIIColors.warning("  Position must be >= 1.")
                        continue
                except (TypeError, ValueError):
                    ASCIIColors.warning("  Not a valid number.")
                    continue
            save_config(cfg, _path())
            ASCIIColors.green(
                f"  ✓ Manual ranking updated — order now: "
                + ", ".join(f"{m.alias}" for m in cfg.ranked()[:8])
            )
        elif selection == "show":
            if not cfg.models:
                ASCIIColors.warning("  No ranked models — spawn a ranking first.")
            else:
                ASCIIColors.info(f"  {summarize_config(cfg)}")
                for m in cfg.ranked():
                    flags = []
                    if m.is_vlm:
                        flags.append("vlm")
                    if m.supports_video:
                        flags.append("video")
                    if m.supports_tools:
                        flags.append("tools")
                    flags.append(f"ctx={m.ctx_size}")
                    flags.append(f"reason={m.reasoning_class}")
                    flags.append(f"cost=${m.cost_per_1m:g}/1M")
                    flags.append(
                        f"intel={getattr(m, 'intelligence', 0):.2f} "
                        f"speed={getattr(m, 'speed', 0):.2f} "
                        f"cost={getattr(m, 'cost_score', 0):.2f}"
                    )
                    status = "active" if m.enabled else "EXCLUDED"
                    _pin_mark = (
                        f"📌manual#{m.manual_rank} "
                        if getattr(m, "manual_rank", None) else ""
                    )
                    line = (
                        f"  #{m.rank:2d} {_pin_mark}{m.alias:16s} [{status}] "
                        f"pertinence={m.pertinence:.2f} [{', '.join(flags)}]"
                    )
                    _purp_line = ""
                    try:
                        from lollms_client.lollms_agentic.model_ranking import (
                            PURPOSE_KEYS, PURPOSE_LABELS,
                        )
                        _parts = []
                        for _k in PURPOSE_KEYS:
                            _lock = "🔒" if m.is_purpose_locked(_k) else ""
                            _parts.append(f"{_lock}{_k}={m.purpose(_k)*100:.0f}%")
                        _purp_line = f"       🎯 {', '.join(_parts)}"
                    except Exception:
                        _purp_line = ""
                    if m.enabled:
                        ASCIIColors.cyan(line)
                        if _purp_line:
                            ASCIIColors.gray(_purp_line)
                    else:
                        ASCIIColors.gray(line)
        elif selection == "export":
            try:
                out_path = Path.home() / "multi_agent_ranking_export.json"
                export_config(cfg, out_path)
                ASCIIColors.green(f"  ✓ Exported to {out_path}")
            except Exception as ex:
                ASCIIColors.warning(f"  Export failed: {ex}")
        elif selection == "import":
            try:
                in_path = Path.home() / "multi_agent_ranking_export.json"
                if not in_path.is_file():
                    ASCIIColors.warning(f"  No export found at {in_path}.")
                    continue
                cfg = import_config(in_path)
                save_config(cfg, _path())
                if cfg.harness_model:
                    config.ma_harness_model = cfg.harness_model
                if cfg.orchestrator_model:
                    config.ma_orchestrator_model = cfg.orchestrator_model
                ASCIIColors.green("  ✓ Ranking imported.")
            except Exception as ex:
                ASCIIColors.warning(f"  Import failed: {ex}")


def _configure_subagents_menu(config: CodeAgentConfig):
    """Sub-menu for configuring sub-agent delegation and depth."""
    from ascii_colors import Menu
    from lollms_client.lollms_config_cli_env import _is_back_choice, _safe_input, _BACK_VALUE

    while True:
        sa_status = "ENABLED" if config.enable_sub_agents else "DISABLED"
        ms_status = "ENABLED" if config.enable_model_switching else "DISABLED"
        ps_status = "ENABLED" if getattr(config, "enable_auto_personality_select", False) else "DISABLED"

        menu = Menu("🤖 Sub-Agent Delegation", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro("Configure specialist worker delegation limits.")
        menu.add_choice(f"👥 Sub-Agent Spawning: [{sa_status}]", value="toggle_sa")
        menu.add_choice(f"🌳 Max Recursion Depth: [{config.max_sub_agent_depth}]", value="depth")
        menu.add_choice(f"🔢 Max Sub-Agents / Turn: [{config.max_sub_agents_per_turn}]", value="max_per_turn")
        menu.add_choice(f"🔄 Mid-Task Model Switching: [{ms_status}]", value="toggle_ms")
        menu.add_choice(
            f"🎭 Auto Personality Select: [{ps_status}]",
            value="toggle_ps"
        )
        menu.add_choice("↩ Back", value=_BACK_VALUE)

        selection = menu.run()
        if _is_back_choice(selection):
            break

        if selection == "toggle_sa":
            config.enable_sub_agents = not config.enable_sub_agents
            ASCIIColors.cyan(f"  ℹ️ Sub-agent delegation {'enabled' if config.enable_sub_agents else 'disabled'}.")
        elif selection == "depth":
            raw = _safe_input("Enter max recursion depth (1-5)", str(config.max_sub_agent_depth))
            try:
                config.max_sub_agent_depth = max(1, min(5, int(raw)))
                ASCIIColors.green(f"  ✓ Max depth set to {config.max_sub_agent_depth}")
            except ValueError:
                ASCIIColors.warning("  Invalid integer.")
        elif selection == "max_per_turn":
            raw = _safe_input("Enter max sub-agents spawned per turn (1-10)", str(config.max_sub_agents_per_turn))
            try:
                config.max_sub_agents_per_turn = max(1, min(10, int(raw)))
                ASCIIColors.green(f"  ✓ Max sub-agents per turn set to {config.max_sub_agents_per_turn}")
            except ValueError:
                ASCIIColors.warning("  Invalid integer.")
        elif selection == "toggle_ms":
            config.enable_model_switching = not config.enable_model_switching
            ASCIIColors.cyan(f"  ℹ️ Mid-task model switching {'enabled' if config.enable_model_switching else 'disabled'}.")
        elif selection == "toggle_ps":
            config.enable_auto_personality_select = not getattr(
                config, "enable_auto_personality_select", False
            )
            ASCIIColors.cyan(
                f"  ℹ️ Auto personality select {'enabled — the agent gets the personality ' + 'selector tools' if config.enable_auto_personality_select else 'disabled'}."
            )


def _configure_skills_memory_menu(config: CodeAgentConfig):
    """Sub-menu for configuring skills visibility tiers and cognitive memory."""
    from ascii_colors import Menu
    from lollms_client.lollms_config_cli_env import _is_back_choice, _safe_select, _safe_input, _BACK_VALUE

    while True:
        mem_status = "ENABLED" if config.enable_memory else "DISABLED"
        sc_status = "ENABLED" if config.enable_skill_creation else "DISABLED"
        sl_status = "ENABLED" if config.enable_skill_loading else "DISABLED"

        menu = Menu("🎓 Skills & Memory Systems", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro("Configure persistent memory and reusable SKILL.md libraries.")
        menu.add_choice(f"💾 Persistent Cognitive Memory: [{mem_status}]", value="toggle_mem")
        menu.add_choice(f"📚 Skills Mode: [{config.skills_mode}]", value="mode")
        menu.add_choice(f"✍️  Skill Creation: [{sc_status}]", value="toggle_sc")
        menu.add_choice(f"📖 Skill Loading: [{sl_status}]", value="toggle_sl")
        menu.add_choice(f"📂 Skills Directory: [{Path(config.skills_dir).name}]", value="dir")
        menu.add_choice("↩ Back", value=_BACK_VALUE)

        selection = menu.run()
        if _is_back_choice(selection):
            break

        if selection == "toggle_mem":
            config.enable_memory = not config.enable_memory
            ASCIIColors.cyan(f"  ℹ️ Persistent memory {'enabled' if config.enable_memory else 'disabled'}.")
        elif selection == "mode":
            chosen = _safe_select("Select skills mode:", ["mixed", "loadable", "always_on", "off"])
            if chosen:
                config.skills_mode = chosen
                ASCIIColors.green(f"  ✓ Skills mode set to '{chosen}'.")
        elif selection == "toggle_sc":
            config.enable_skill_creation = not config.enable_skill_creation
            ASCIIColors.cyan(f"  ℹ️ Skill creation {'enabled' if config.enable_skill_creation else 'disabled'}.")
        elif selection == "toggle_sl":
            config.enable_skill_loading = not config.enable_skill_loading
            ASCIIColors.cyan(f"  ℹ️ Skill loading {'enabled' if config.enable_skill_loading else 'disabled'}.")
        elif selection == "dir":
            raw = _safe_input("Enter directory path for SKILL.md files", config.skills_dir)
            if raw.strip():
                config.skills_dir = str(Path(raw).resolve())
                ASCIIColors.green(f"  ✓ Skills directory set to: {config.skills_dir}")


def _configure_paths_menu(config: CodeAgentConfig):
    """Sub-menu for inspecting and updating paths."""
    from ascii_colors import Menu
    from lollms_client.lollms_config_cli_env import _is_back_choice, _safe_input, _BACK_VALUE

    while True:
        menu = Menu("📂 Workspace & System Paths", mode=Menu.MODE_RETURN, exit_text="↩ Back")
        menu.set_intro("Inspect and modify workspace, handbag, and database paths.")
        menu.add_choice(f"📁 Workspace: [{Path(config.workspace_path).name}]", value="ws")
        menu.add_choice(f"👜 Handbag:   [{Path(config.handbag_path).name}]", value="hb")
        menu.add_choice(f"💾 Memory DB: [{Path(config.memory_db.replace('sqlite:///', '')).name}]", value="db")
        menu.add_choice("↩ Back", value=_BACK_VALUE)

        selection = menu.run()
        if _is_back_choice(selection):
            break

        if selection == "ws":
            raw = _safe_input("Enter workspace root directory", config.workspace_path)
            if raw.strip():
                config.workspace_path = str(Path(raw).resolve())
                ASCIIColors.green(f"  ✓ Workspace set to: {config.workspace_path}")
        elif selection == "hb":
            raw = _safe_input("Enter handbag directory path", config.handbag_path)
            if raw.strip():
                config.handbag_path = str(Path(raw).resolve())
                ASCIIColors.green(f"  ✓ Handbag path set to: {config.handbag_path}")
        elif selection == "db":
            raw = _safe_input("Enter SQLite database URL", config.memory_db)
            if raw.strip():
                config.memory_db = raw.strip()
                ASCIIColors.green(f"  ✓ Memory DB set to: {config.memory_db}")


def run_lollms_code_config_menu(
    config: CodeAgentConfig,
    client=None,
    personality=None,
    cli_env_path: Optional[str] = None
):
    """
    Main Hierarchical Configuration Menu for lollms_code.
    Hosts the Lollms Client Wizard as a non-standalone sub-menu.
    The host application owns the persistence lifecycle across all configurations.
    """
    from ascii_colors import Menu
    from lollms_client.lollms_config_cli_env import (
        _load_existing_env_to_map,
        _extract_bindings_from_env,
        _extract_profiles_from_env,
        _save_and_validate,
        _safe_confirm,
        _is_back_choice,
        _BACK_VALUE,
    )

    shared_config_map = _load_existing_env_to_map(cli_env_path)

    while True:
        autonomy_badge = "SAFE" if config.shell_autonomy_level == "safe" else "FULL ACCESS"
        active_model = config.active_model_name

        menu = Menu("⚙️  lollms_code Configuration Menu", mode=Menu.MODE_RETURN, exit_text="↩ Back / Exit")
        menu.set_intro(
            f"Active Model: [bold cyan]{active_model}[/bold cyan] | "
            f"Autonomy: [bold {'green' if config.shell_autonomy_level == 'safe' else 'red'}]{autonomy_badge}[/bold {'green' if config.shell_autonomy_level == 'safe' else 'red'}] | "
            f"Temp: {config.temperature}"
        )

        menu.add_choice("🧠 Models & Provider Profiles (Lollms Client Wizard)", value="client_wizard")
        menu.add_choice(f"🛡️ Shell & Python Execution (Autonomy: {autonomy_badge})", value="shell_menu")
        menu.add_choice(f"🎛️ Reasoning & Token Budgets (Temp: {config.temperature}, Steps: {config.max_reasoning_steps})", value="reasoning_menu")
        menu.add_choice("🤖 Sub-Agents & Delegation", value="subagents_menu")
        _ma_badge = "ON" if getattr(config, "enable_multi_agent_mode", False) else "OFF"
        menu.add_choice(f"🤝 Multi-Agent Collaboration (Mode: {_ma_badge})", value="multi_agent_menu")
        menu.add_choice(f"🎓 Skills & Memory (Skills: {config.skills_mode})", value="skills_menu")
        menu.add_choice("🦁 Zoos Hub (Tools, Skills, Personas)", value="zoo_menu")
        menu.add_choice("📂 Workspace & System Paths", value="paths_menu")
        menu.add_choice("💾 Save & Apply All Settings", value="save")
        menu.add_choice("↩ Back / Exit", value=_BACK_VALUE)

        selection = menu.run()
        if _is_back_choice(selection):
            # Prompt or auto-save before exiting config menu
            ASCIIColors.cyan("\n  💾 Saving configuration changes...")
            
            # 1. Save Agent Config (CodeAgentConfig -> config.json)
            config.save()
            
            # 2. Save LLM/Binding Profiles (shared_config_map -> .env/config.yaml)
            # This ensures changes made in the Client Wizard are persisted
            _save_and_validate(shared_config_map, test_connection=False, cli_env_path=cli_env_path)
            
            ASCIIColors.green("  ✅ Configuration saved successfully.")
            break

        if selection == "client_wizard":
            _launch_lollms_client_wizard_submenu(shared_config_map, cli_env_path)
            # Update in-memory profiles from the edited shared_config_map so the host app menu reflects changes
            for modality in ("llm", "tti", "tts", "stt", "ttv", "ttm"):
                b = _extract_bindings_from_env(modality.upper(), shared_config_map)
                p = _extract_profiles_from_env(modality.upper(), b, shared_config_map)
                setattr(config, f"{modality}_binding_profiles", b)
                setattr(config, f"{modality}_model_profiles", p)

            # Auto-promote default profile alias if available
            for p_name, p_data in config.llm_model_profiles.items():
                if p_data.get("is_default"):
                    config.active_profile = p_name
                    break

        elif selection == "shell_menu":
            _configure_shell_autonomy_menu(config, client=client)
        elif selection == "reasoning_menu":
            _configure_reasoning_menu(config, personality=personality)
        elif selection == "subagents_menu":
            _configure_subagents_menu(config)
        elif selection == "multi_agent_menu":
            _configure_multi_agent_menu(config, client=client)
        elif selection == "skills_menu":
            _configure_skills_memory_menu(config)
        elif selection == "zoo_menu":
            from lollms_client.apps.lollms_code.zoo import run_cli_zoo_navigator
            new_pers = run_cli_zoo_navigator(config, client=client, personality=personality)
            if new_pers and personality:
                personality = new_pers
                _bind_code_runtime(client, config, personality)
        elif selection == "paths_menu":
            _configure_paths_menu(config)
        elif selection == "save":
            for modality in ("llm", "tti", "tts", "stt", "ttv", "ttm", "connection", "rag"):
                b = _extract_bindings_from_env(modality.upper(), shared_config_map)
                p = _extract_profiles_from_env(modality.upper(), b, shared_config_map)
                setattr(config, f"{modality}_binding_profiles", b)
                setattr(config, f"{modality}_model_profiles", p)

            for p_name, p_data in config.llm_model_profiles.items():
                if p_data.get("is_default"):
                    config.active_profile = p_name
                    break

            # The host application executes the unified save for both client profiles and agent parameters
            _save_and_validate(shared_config_map, test_connection=False, cli_env_path=cli_env_path)
            config.save()
            ASCIIColors.green("  ✅ All configurations (Profiles & Agent Settings) saved successfully.")
            if client and hasattr(client, "tools") and hasattr(client.tools, "mounted_libraries"):
                for tool_lib in ("system_shell", "execute_python"):
                    if tool_lib in client.tools.mounted_libraries:
                        lib = client.tools.mounted_libraries[tool_lib]
                        if hasattr(lib, "init_tools_library"):
                            lib.init_tools_library({
                                "autonomy_level": config.shell_autonomy_level,
                                "auto_approve": config.auto_approve_python,
                            })
                ASCIIColors.info("  ℹ️ Live session tool policies updated.")
            return True


def list_skills(config: CodeAgentConfig):
    skills_dir = Path(config.skills_dir)
    if not skills_dir.exists():
        ASCIIColors.yellow("No skills directory found. Run a task first to generate skills.")
        return

    mgr = SkillsManager(skills_dirs=[str(skills_dir)], mode="loadable")
    skills = mgr.list_skills()
    if not skills:
        ASCIIColors.yellow("No skills learned yet.")
        return

    skills_table = ASCIIColors.table(
        "Title", "Category", "Description",
        rows=[[s['title'], s.get('category', ''), s.get('description', '')] for s in skills],
        title="[bold yellow]📚 Learned Skills[/bold yellow]",
        box="round"
    )
    ASCIIColors.rich_print(skills_table)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"lollms_code v{APP_VERSION} — Autonomous CLI Coding Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  lollms-code "Implement a REST API client with retry logic"
  lollms-code -i
  lollms-code --workspace ./myproject "add unit tests"
  lollms-code --model qwen3:32b "refactor the database layer"
  lollms-code --enable-model-switching "build a CLI tool"
  lollms-code --list-skills
""",
    )

    parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="Optional prompt to execute in single mode"
    )

    parser.add_argument("-i", "--interactive", action="store_true", help="Start in interactive REPL mode.")
    parser.add_argument(
        "--play", dest="play", action="store_true", default=True,
        help="Play the assistant's spoken reply in voice mode (default: on).",
    )
    parser.add_argument(
        "--no-play", dest="play", action="store_false",
        help="Do NOT play TTS audio in voice mode (still synthesizes + saves WAVs).",
    )
    parser.add_argument(
        "--audio", nargs="?", const="__MIC__", default=None, metavar="FILE",
        help=(
            "Voice mode: talk to the agent (STT → LLM → TTS). Requires both an STT and a TTS "
            "binding to be configured. Speak after the 🎤 prompt (VAD auto-stops on pause). "
            "Optionally pass an audio FILE to transcribe a single clip instead of the microphone."
        ),
    )
    parser.add_argument("--workspace", type=str, default=None, help="Path to the workspace directory. Defaults to current working directory.")
    parser.add_argument(
        "--attach", action="append", dest="attach_files", metavar="PATH", default=[],
        help="Copy a local file into <workspace>/uploads/ and load it into the agent's context (repeatable).",
    )
    parser.add_argument(
        "--attach-text", action="append", dest="attach_texts", metavar="TEXT", default=[],
        help="Write inline TEXT as a timestamped note in <workspace>/uploads/ and load it into context (repeatable).",
    )    
    parser.add_argument("-hb", "--handbag", "--handbag-path", dest="handbag_path", type=str, default=None, help="Path to a custom Handbag folder containing agent resources (SOUL.md, tools, skills, memory).")
    parser.add_argument("--model", type=str, default=None, help="Model name to use.")
    parser.add_argument("--llm-binding", type=str, default=None, help="LLM binding name.")
    parser.add_argument("--host", type=str, default=None, help="Host address for remote bindings.")
    parser.add_argument("--api-key", type=str, default=None, help="API key for gated services.")
    parser.add_argument("--context-size", type=int, default=None, help="Context window size for local models.")
    parser.add_argument("--max-steps", type=int, default=None, help="Maximum reasoning steps (0 or -1 for infinite rounds with warning).")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Maximum tokens per generation turn.")
    parser.add_argument("--context-compaction-threshold", type=float, default=0.85, help="Context fill threshold (default 0.85 for 85%%) to run autonomous file locking and history compaction.")
    parser.add_argument("--effort", "--reasoning-effort", dest="reasoning_effort", type=str, default=None, choices=["none", "low", "medium", "high", "max"], help="Reasoning effort level for thinking models (none, low, medium, high, max).")
    parser.add_argument("--dynamic-effort", action="store_true", help="Enable dynamic reasoning effort adjustment across rounds via <effort level='...'/>.")
    parser.add_argument("--skills-dir", type=str, default=None, help="Directory for SKILL.md files.")
    parser.add_argument("--enable-model-switching", action="store_true", help="Allow the agent to switch models.")
    parser.add_argument("--no-shell-execution", action="store_true", help="Disable autonomous shell command execution.")
    parser.add_argument("--allow-computer-use", "--enable-computer-use", dest="allow_computer_use", action="store_true", help="Allow desktop automation and computer use tools if model supports vision.")
    parser.add_argument("--shell-autonomy", type=str, default="safe", choices=["strict", "safe", "full_access"], help="Autonomy level for shell and Python execution (strict, safe, full_access).")
    parser.add_argument("--shell", dest="shell_kind", type=str, default=None, choices=["auto", "cmd", "powershell", "pwsh", "bash", "sh"], help="Shell interpreter the shell tool uses (auto = cmd on Windows, sh elsewhere).")
    parser.add_argument("--auto-approve-python", action="store_true", help="Auto-approve Python execution in safe mode without confirmation prompts.")
    parser.add_argument("--no-sub-agents", action="store_true", help="Disable sub-agent delegation.")
    # Multi-Agent Collaboration is OFF by default (single-agent). These two
    # switches make the choice explicit: `--multi-agent` opts in for the
    # session, `--single-agent` forces the default even when a persisted
    # config left the mode enabled.
    ma_group = parser.add_mutually_exclusive_group()
    ma_group.add_argument(
        "--multi-agent", dest="multi_agent", action="store_true", default=None,
        help="Opt into Multi-Agent Collaboration for this session (default: single agent).",
    )
    ma_group.add_argument(
        "--single-agent", dest="multi_agent", action="store_false",
        help="Force single-agent mode (the default), ignoring any persisted flag.",
    )
    parser.add_argument("--no-memory", action="store_true", help="Disable persistent memory.")
    parser.add_argument("--list-skills", action="store_true", help="List all learned skills and exit.")
    parser.add_argument("--clear-history", action="store_true", help="Clear conversation history and exit.")
    parser.add_argument("--config", action="store_true", help="Run configuration wizard and exit.")
    parser.add_argument("--zoo", action="store_true", help="Launch interactive Zoo Package Hub Navigator (tools, skills, personas).")
    parser.add_argument("--config-path", type=str, default=None, dest="config_path", help="Path to a specific configuration file (.env, .json or .yaml) used by both the client and the wizard.")
    parser.add_argument("--llm-profile", type=str, default=None, help="LLM model profile alias to activate for this session (selects a specific model from the available profiles).")
    parser.add_argument("--export-config", type=str, default=None, metavar="PATH", help="Save the current configuration (Two-Tier profiles) to a YAML file and exit.")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging.")
    parser.add_argument("--full-prompt", action="store_true", help="Use the FULL verbose system prompt (inline workspace tree + all tool descriptions). Default is COMPACT mode optimized for small models.")
    parser.add_argument("--version", action="version", version=f"lollms_code v{APP_VERSION}")
    subparsers = parser.add_subparsers(dest="command", help="Additional commands")
    subparsers.add_parser("gui", help="Launch the lollms_code GUI (NiceGUI native window).")

    p_run = subparsers.add_parser("run", help="Run a single non-interactive task and return the final output (ideal for shell / multi-agent use).")
    p_run.add_argument("task", help="The task prompt for the autonomous agent.")
    p_run.add_argument("--config", type=str, default=None, dest="config_path", help="Path to a config file (.env, .json or .yaml) to use instead of the global configuration.")
    p_run.add_argument("--output", type=str, default=None, help="Write the final AI response to this file.")
    p_run.add_argument("--print", action="store_true", dest="print_output", help="Print the final AI response to stdout.")
    p_run.add_argument("--workspace", type=str, default=None, help="Path to the workspace directory.")
    p_run.add_argument("--llm-profile", type=str, default=None, help="LLM model profile alias to activate (select a specific model).")
    p_run.add_argument("--max-steps", type=int, default=None, help="Maximum reasoning steps.")
    p_run.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    p_run.add_argument("--max-tokens", type=int, default=None, help="Maximum tokens per generation turn.")
    p_run.add_argument("--effort", "--reasoning-effort", dest="reasoning_effort", type=str, default=None, choices=["none", "low", "medium", "high", "max"], help="Reasoning effort level.")
    p_run.add_argument("--shell-autonomy", type=str, default="safe", choices=["strict", "safe", "full_access"], help="Autonomy level for shell/Python execution.")
    p_run.add_argument("--no-shell-execution", action="store_true", help="Disable autonomous shell command execution.")

    p_inst = subparsers.add_parser("instances", help="Spawn and manage multiple lollms-code instances.")
    p_inst.add_argument("action", choices=["spawn", "list", "kill", "wait"], help="Operation to perform.")
    p_inst.add_argument("task", nargs="?", default=None, help="Task prompt (for 'spawn').")
    p_inst.add_argument("instance_id", nargs="?", default=None, help="Instance id (for 'kill'/'wait'; 'all' for kill).")
    p_inst.add_argument("--config", type=str, default=None, help="Config file path (for 'spawn').")
    p_inst.add_argument("--llm-profile", type=str, default=None, help="LLM model profile alias (for 'spawn').")
    p_inst.add_argument("--workspace", type=str, default=None, help="Workspace directory (for 'spawn').")
    p_inst.add_argument("--output", type=str, default=None, help="Output file path (for 'spawn').")
    p_inst.add_argument("--wait", action="store_true", help="Block until the spawned instance finishes (for 'spawn').")
    return parser


def main():
    if sys.platform == "win32":
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
        if hasattr(sys.stderr, "reconfigure"):
            try:
                sys.stderr.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    # Auto-promote a bare first argument into the `run` subcommand so that
    # `lollms-code "write a poem"` behaves like `lollms-code run "write a poem"`.
    # This keeps the natural "just pass a task" UX while still supporting the
    # explicit `run`/`instances`/`gui` subcommands and all `-`/`--` flags.
    _KNOWN_SUBCOMMANDS = {"gui", "run", "instances"}
    if len(sys.argv) > 1:
        _first = sys.argv[1]
        if not _first.startswith("-") and _first not in _KNOWN_SUBCOMMANDS:
            sys.argv.insert(1, "run")

    parser = build_arg_parser()
    
    # Pre-parse: Promote bare task to 'run' subcommand
    if len(sys.argv) > 1:
        _first_arg = sys.argv[1]
        if not _first_arg.startswith("-") and _first_arg not in ("gui", "run", "instances"):
            sys.argv.insert(1, "run")
    
    args = parser.parse_args()

    if getattr(args, "command", None) == "gui":
        try:
            from lollms_client.apps.lollms_code.gui.main import main as gui_main
            gui_main()
            return 0
        except ImportError as e:
            ASCIIColors.red(f"Failed to import GUI dependencies: {e}")
            ASCIIColors.yellow("Please install the GUI requirements: pip install nicegui pywebview")
            return 1
        except Exception as e:
            # Handle benign desktop window closure during Uvicorn server teardown
            err_msg = str(e)
            if "CloseConnection" in err_msg or "ConnectionState.CLOSED" in err_msg or "LocalProtocolError" in type(e).__name__:
                return 0
            trace_exception(e)
            ASCIIColors.red(f"GUI crashed: {e}")
            return 1

    if getattr(args, "command", None) == "run":
        config = CodeAgentConfig.load(args)
        try:
            client = create_client(config)
            # Same profile ↔ mounted-model alignment as the interactive path:
            # `run` is often spawned from `instances spawn` or from a script
            # that expects a specific model from the last interactive session.
            _ensure_active_profile_mounted(config, client)
            personality = create_coding_personality(config, client)
            return run_noninteractive(personality, client, args.task, config)
        except (ImportError, RuntimeError, ValueError) as e:
            trace_exception(e)
            ASCIIColors.red(f"Failed to initialize agent: {e}")
            return 1

    if getattr(args, "command", None) == "instances":
        return _handle_instances_command(args)

    config = CodeAgentConfig.load(args)
    # Voice mode flag: set BEFORE create_coding_personality() so the personality
    # does not expose the TTS/STT tools to the LLM (the voice pipeline owns them).
    if getattr(args, "audio", None) is not None:
        config.voice_mode = True

    # First-time configuration gate.
    #
    # Delegates to ``lollms_config_simple.ensure_configured()``, which offers
    # the guided simple wizard first (downloads llama.cpp + a curated GGUF,
    # optionally sd.cpp) AND lets a power user pick the expert wizard from the
    # same prompt. This is the biggest UX win for non-experts: they land on a
    # working local setup in one pass without ever seeing a binding list.
    if not config.is_configured(require_llm=True):
        ASCIIColors.yellow("⚠️ No LLM configured yet. Opening the setup wizard...")
        configured_ok = False
        try:
            from lollms_client.lollms_config_simple import ensure_configured
            configured_ok = bool(ensure_configured())
        except ImportError:
            # Older installations may not ship the simple module — fall back.
            from lollms_client.lollms_config_cli_env import run_wizard_and_save
            run_wizard_and_save(cli_env_path=args.config_path)
            configured_ok = True  # legacy wizard raises on hard failure
        config = CodeAgentConfig.load(args)
        # Honor the wizard's failure signal. Launching the client on an empty
        # config produces the misleading "[CLI] No TTI binding configured…"
        # cascade instead of telling the user setup was not completed.
        if not configured_ok and not config.is_configured(require_llm=True):
            ASCIIColors.red(
                "\n❌ Setup did not complete — no LLM is configured.\n"
                "   Run `lollms-config` (default: guided simple wizard) or\n"
                "   `lollms-config --expert` to finish configuration, then retry."
            )
            return 1

    if args.config:
        run_lollms_code_config_menu(config, cli_env_path=args.config_path)
        ASCIIColors.green("\n✅ Configuration saved successfully!")
        return 0

    if args.list_skills:
        list_skills(config)
        return 0

    if getattr(args, "zoo", False):
        from lollms_client.apps.lollms_code.zoo import run_cli_zoo_navigator
        run_cli_zoo_navigator(config)
        return 0

    if args.clear_history:
        conv_file = get_workspace_conversation_file(config.workspace_path)
        prompt_file = get_workspace_prompt_history_file(config.workspace_path)
        cleared_any = False
        if conv_file.exists():
            try:
                conv_file.unlink()
                cleared_any = True
            except OSError as e:
                ASCIIColors.warning(f"Failed to remove conversation file: {e}")
        if prompt_file.exists():
            try:
                prompt_file.unlink()
                cleared_any = True
            except OSError as e:
                ASCIIColors.warning(f"Failed to remove prompt history file: {e}")
        if cleared_any:
            ASCIIColors.green(f"Conversation and prompt history cleared for workspace: {config.workspace_path}")
        else:
            ASCIIColors.yellow(f"No conversation history found in workspace: {config.workspace_path}")
        return 0

    prompt_value = getattr(args, "prompt", None)
    if prompt_value:
        mode = "single"
    else:
        mode = "interactive"

    try:
        client = create_client(config)
    except (ImportError, RuntimeError, ValueError, OSError, ConnectionError) as e:
        trace_exception(e)
        ASCIIColors.red(f"Failed to create LollmsClient: {e}")
        return 1

    # Align the runtime with the *resolved active* profile BEFORE the welcome
    # HUD is rendered. `create_client()` mounts the global-default profile in
    # the two-tier registry; a lollms-code last-used override (`config.active_profile`)
    # must win for this session, otherwise the header shows the mismatch the
    # user reported (`Model: X (⚠ mounted ≠ profile 'Y')`). This is a no-op
    # when the resolver already landed on the expected model.
    _ensure_active_profile_mounted(config, client)

    personality = create_coding_personality(config, client)
    if getattr(config, "attach_files", None) or getattr(config, "attach_texts", None):
        from cli_attachments import materialize_attachments

        _n_att = materialize_attachments(
            workspace=config.workspace_path,
            attach_files=config.attach_files,
            attach_texts=config.attach_texts,
            load_into_context=lambda _p: _attach_paths_to_context(personality, _p),
        )
        if _n_att:
            ASCIIColors.green(f"📎 {_n_att} attachment(s) loaded into context.")
    config.save()

    if getattr(args, "audio", None) is not None:
        # ── Voice mode: STT → chat() → TTS.
        # Both modalities are mandatory; fail fast with an actionable message
        # instead of silently degrading to a text REPL.
        if not config.is_configured(require_llm=True, require_tts=True, require_stt=True):
            ASCIIColors.red(
                "\n❌ --audio (voice mode) needs a TTS binding AND an STT binding.\n"
                "   Run  lollms-config  to add both, then retry with --audio."
            )
            return 1
        from lollms_client.apps.lollms_code.cli_voice import run_voice_interactive

        audio_file = None if args.audio == "__MIC__" else args.audio
        return run_voice_interactive(
            personality, client, config,
            audio_file=audio_file,
            play=getattr(args, "play", True),
        )

    if mode == "single":
        return run_single_prompt(personality, client, args.prompt, config)
    else:
        return run_interactive(personality, client, config)


if __name__ == "__main__":
    sys.exit(main())