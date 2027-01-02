
"""
settings_multi_agent.py — Settings section for the Multi-Agent Collaboration mode.

Renders and drives:
  • spawning a model ranking (probe all model profiles → capabilities → rank),
  • selecting the subset of active models the harness may draw from (interactive
    checkbox Menu via ascii_colors) plus per-model capability overrides,
  • revoking / re-processing the strategy,
  • exporting / importing the strategy as a portable JSON file,
  • the mode switch + per-agent round budgets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from nicegui import ui

try:
    from lollms_client.lollms_agentic.model_ranking import (
        ModelRankingConfig,
        build_ranking_config,
        export_config,
        import_config,
        load_config,
        reprocess_config,
        save_config,
        summarize_config,
        sync_config_with_profiles,
    )
    _RANKING_IMPORT_ERROR: Optional[str] = None
except Exception as _ex:  # pragma: no cover - defensive (package not importable)
    _RANKING_IMPORT_ERROR = f"{type(_ex).__name__}: {_ex}"

    class ModelRankingConfig:  # type: ignore
        """Fallback stub when lollms_agentic is unavailable."""

        def __init__(self) -> None:
            self.mode = "revoked"
            self.models = []
            self.harness_model = ""
            self.orchestrator_model = ""
            self.limits = {}

        @property
        def is_active(self) -> bool:
            return False

        def ranked(self):
            return []

    def _unavailable(*_a, **_k):
        raise RuntimeError(f"lollms_agentic.model_ranking unavailable: {_RANKING_IMPORT_ERROR}")

    build_ranking_config = export_config = import_config = reprocess_config = _unavailable  # type: ignore
    load_config = lambda *_a, **_k: ModelRankingConfig()  # type: ignore
    save_config = lambda *_a, **_k: Path()  # type: ignore
    summarize_config = lambda *_a, **_k: "unavailable"  # type: ignore


NEW_BADGE = "rounded dense"
ROLE_CHOICES = ("planner", "coder", "reasoner", "vision", "tool", "summarizer")


def _ranking_path(prefs: Any) -> Optional[Path]:
    raw = str(getattr(prefs, "ma_ranking_config_path", "") or "").strip()
    return Path(raw).expanduser() if raw else None


def _model_profiles(env: Any) -> Dict[str, Any]:
    """Read the configured LLM model profiles from the EnvStore."""
    try:
        return env.get_model_profiles("llm") or {}
    except Exception:
        return {}


def _binding_resolver(env: Any) -> Optional[Callable[[str], str]]:
    fn = getattr(env, "binding_name_for_alias", None)
    if not callable(fn):
        return None

    def _resolve(alias: str) -> str:
        try:
            return fn("llm", alias) or ""
        except Exception:
            return ""

    return _resolve


def _one_shot_llm_call(env: Any) -> Optional[Callable[[str], str]]:
    """Best-effort one-shot LLM hook for internet enrichment (optional)."""
    getter = getattr(env, "get_client_from_env", None)
    if not callable(getter):
        try:
            from lollms_client.apps.lollms_code.gui.env_config import get_client_from_env as getter  # type: ignore
        except Exception:
            return None

    def _call(prompt: str) -> str:
        client = getter(env)
        if client is None:
            raise RuntimeError("no client available")
        fn = getattr(client, "generate_from_messages", None)
        if callable(fn):
            res = fn(messages=[{"role": "user", "content": prompt}], stream=False)
            if isinstance(res, dict):
                return str(res.get("response") or res.get("text") or res.get("content") or "")
            return str(res or "")
        llm = getattr(client, "llm", None)
        gen = getattr(llm, "generate_text", None) if llm is not None else None
        if callable(gen):
            return str(gen(prompt) or "")
        raise RuntimeError("client exposes no one-shot generation API")

    return _call


def _select_active_models_dialog(cfg: ModelRankingConfig) -> Optional[list]:
    """Open an ascii_colors checkbox Menu to pick the active model subset.

    Returns the list of selected aliases, or ``None`` when the user aborts
    (Esc / no result). Kept tiny and side-effect-free so it can be unit-tested.
    """
    from ascii_colors import Menu

    ranked = cfg.ranked()
    if not ranked:
        return None
    menu = Menu(
        "Select active models (space toggles, enter confirms)",
        mode="checkbox",
        enable_filtering=True,
        clear_screen_on_run=False,
        show_help=True,
    )
    for cap in ranked:
        label = f"#{cap.rank} {cap.alias} ({cap.model_name})"
        menu.add_checkbox(label, value=cap.alias, checked=bool(cap.enabled))
    try:
        selected = menu.run()
    except (KeyboardInterrupt, EOFError):
        return None
    if selected is None:
        return None
    if isinstance(selected, (list, tuple, set)):
        return [str(s) for s in selected]
    return [str(selected)]


def _apply_active_model_selection(cfg: ModelRankingConfig, selected: list) -> None:
    """Enable exactly the selected aliases, disable every other model."""
    chosen = set(selected or ())
    for cap in cfg.models:
        cfg.edit_model(cap.alias, enabled=cap.alias in chosen)


def _render_ranking_table(cfg: ModelRankingConfig, prefs: Any, redraw: Callable[[], None]) -> None:
    """Render the ranked model table with per-model capability editing."""
    if not cfg.models:
        ui.label("No models ranked yet — press “Spawn models ranking”.").classes(
            "text-xs text-slate-500 dark:text-slate-400"
        )
        return

    for cap in cfg.ranked():
        dimmed = "" if cap.enabled else " opacity-50"
        with ui.card().classes(
            "w-full p-3 rounded-lg border border-slate-200 dark:border-slate-800 "
            f"bg-slate-50 dark:bg-slate-950/60 gap-2{dimmed}"
        ):
            with ui.row().classes("w-full items-center gap-2 no-wrap"):
                ui.badge(f"#{cap.rank}", color="primary").props(NEW_BADGE)
                if getattr(cap, "manual_rank", None):
                    ui.badge(f"📌 manual {cap.manual_rank}", color="amber").props(NEW_BADGE)
                ui.label(cap.alias).classes("text-xs font-bold font-mono text-slate-800 dark:text-slate-200")
                ui.label(f"({cap.model_name})").classes("text-[11px] text-slate-500 truncate flex-1")
                ui.badge(f"pertinence {cap.pertinence:.2f}", color="grey").props(NEW_BADGE)
                if not cap.enabled:
                    ui.badge("EXCLUDED", color="red").props(NEW_BADGE)
                if cap.source != "profile":
                    ui.badge(cap.source, color="deep-purple").props(NEW_BADGE)

            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                ui.label(f"ctx {cap.ctx_size:,}").classes("text-[11px] font-mono text-slate-500")
                ui.label(f"reasoning: {cap.reasoning_class}").classes("text-[11px] font-mono text-slate-500")
                ui.label("VLM" if cap.is_vlm else "text-only").classes("text-[11px] font-mono text-slate-500")
                if cap.supports_video:
                    ui.label("video").classes("text-[11px] font-mono text-purple-500")
                ui.label("tools" if cap.supports_tools else "no-tools").classes("text-[11px] font-mono text-slate-500")
                ui.label("local" if cap.is_local else f"${cap.cost_per_1m:g}/1M").classes(
                    "text-[11px] font-mono text-slate-500"
                )
                ui.label(
                    f"intel {getattr(cap, 'intelligence', 0):.2f} · "
                    f"speed {getattr(cap, 'speed', 0):.2f} · "
                    f"cost {getattr(cap, 'cost_score', 0):.2f}"
                ).classes("text-[11px] font-mono text-indigo-600 dark:text-indigo-400")
                roles = " ".join(
                    f"{r}={cap.role_scores.get(r, 0):.2f}"
                    for r in ROLE_CHOICES if cap.role_scores.get(r, 0) >= 0.6
                )
                if roles:
                    ui.label(roles).classes("text-[11px] font-mono text-emerald-600 dark:text-emerald-400")

            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                include_sw = ui.switch("Include", value=bool(cap.enabled)).props("dense")
                ctx_in = ui.number("ctx_size", value=int(cap.ctx_size), min=1024, step=1024).classes(
                    "w-32"
                ).props("outlined dense")
                reason_sel = ui.select(
                    ["minimal", "standard", "strong", "frontier"],
                    value=cap.reasoning_class, label="reasoning",
                ).classes("w-40").props("outlined dense")
                vlm_sw = ui.switch("VLM", value=bool(cap.is_vlm)).props("dense")
                video_sw = ui.switch("video", value=bool(cap.supports_video)).props("dense")
                tools_sw = ui.switch("tools", value=bool(cap.supports_tools)).props("dense")
                manual_in = ui.number(
                    "manual rank", value=(int(cap.manual_rank) if getattr(cap, "manual_rank", None) else 0),
                    min=0, step=1,
                ).classes("w-32").props("outlined dense")

                def _on_manual_change(_e=None, _alias=cap.alias, _in=manual_in):
                    try:
                        _val = int(_in.value or 0)
                    except (TypeError, ValueError):
                        _val = 0
                    cfg.set_manual_rank(_alias, _val if _val > 0 else None)
                    try:
                        save_config(cfg, _ranking_path(prefs))
                    except Exception as ex:
                        ui.notify(f"Could not save ranking: {ex}", type="negative")
                        return
                    redraw()

                def _move(_alias, _delta):
                    if cfg.move_manual(_alias, _delta):
                        save_config(cfg, _ranking_path(prefs))
                        redraw()

                ui.button(icon="arrow_upward", on_click=lambda _e, _a=cap.alias: _move(_a, -1)).props(
                    "flat dense round no-caps"
                )
                ui.button(icon="arrow_downward", on_click=lambda _e, _a=cap.alias: _move(_a, +1)).props(
                    "flat dense round no-caps"
                )
                manual_in.on_value_change(_on_manual_change)

            # 🎯 Purpose axes (0-100%) — the operator-facing scoring surface.
            # Every axis defaults to 50%; setting one LOCKS it (auto will not
            # overwrite it); clearing returns it to auto.
            try:
                from lollms_client.lollms_agentic.model_ranking import (
                    PURPOSE_KEYS, PURPOSE_LABELS,
                )
            except Exception:
                PURPOSE_KEYS, PURPOSE_LABELS = (), {}

            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                for _pk in PURPOSE_KEYS:
                    _locked = cap.is_purpose_locked(_pk)
                    _pct = int(round(cap.purpose(_pk) * 100))
                    _lbl = f"{'🔒' if _locked else ''}{PURPOSE_LABELS.get(_pk, _pk)}"
                    _sl = ui.number(_lbl, value=_pct, min=0, max=100, step=5).classes(
                        "w-32"
                    ).props("outlined dense")

                    def _on_purpose_change(_e=None, _alias=cap.alias, _key=_pk, _w=_sl):
                        try:
                            _v = float(_w.value if _w.value is not None else 50)
                        except (TypeError, ValueError):
                            return
                        cfg.set_purpose(_alias, _key, max(0.0, min(100.0, _v)) / 100.0)
                        try:
                            save_config(cfg, _ranking_path(prefs))
                        except Exception as ex:
                            ui.notify(f"Could not save ranking: {ex}", type="negative")
                            return
                        redraw()

                    _sl.on_value_change(_on_purpose_change)

                if PURPOSE_KEYS:
                    ui.button(
                        "♻️ Auto purposes",
                        on_click=lambda _e, _a=cap.alias: (
                            [cfg.set_purpose(_a, k, None) for k in PURPOSE_KEYS],
                            save_config(cfg, _ranking_path(prefs)), redraw(),
                        ),
                    ).props("flat dense no-caps")

            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                def _save_override(_e=None, _alias=cap.alias, _ctx=ctx_in, _rsn=reason_sel,
                                   _vlm=vlm_sw, _vid=video_sw, _tools=tools_sw):
                    cfg.edit_model(
                        _alias,
                        ctx_size=int(_ctx.value or cap.ctx_size),
                        reasoning_class=_rsn.value or cap.reasoning_class,
                        is_vlm=bool(_vlm.value),
                        supports_video=bool(_vid.value),
                        supports_tools=bool(_tools.value),
                    )
                    try:
                        save_config(cfg, _ranking_path(prefs))
                    except Exception as ex:
                        ui.notify(f"Could not save ranking: {ex}", type="negative")

                def _on_include_change(_e=None, _alias=cap.alias, _sw=include_sw):
                    cfg.edit_model(_alias, enabled=bool(_sw.value))
                    try:
                        save_config(cfg, _ranking_path(prefs))
                    except Exception as ex:
                        ui.notify(f"Could not save ranking: {ex}", type="negative")
                        return
                    # Redraw so the "X/Y enabled" counter + dimmed state update.
                    redraw()

                include_sw.on_value_change(_on_include_change)
                for widget in (ctx_in, reason_sel):
                    widget.on_value_change(_save_override)
                for widget in (vlm_sw, video_sw, tools_sw):
                    widget.on_value_change(_save_override)


def _render_multi_agent_section(env: Any, prefs: Any) -> None:
    """Render the Multi-Agent Collaboration settings section."""
    CARD_BG = "bg-slate-100 dark:bg-slate-900"
    BORDER = "border-slate-300 dark:border-slate-800"
    cfg = load_config(_ranking_path(prefs))

    with ui.card().classes(f"w-full p-4 border {BORDER} {CARD_BG} rounded-xl shadow-sm gap-1").props(
        ':dark="Quasar.Dark.isActive"'
    ):
        with ui.row().classes("items-center gap-2"):
            ui.icon("hub", size="24px").classes("text-primary")
            ui.label("Multi-Agent Collaboration").classes(
                "text-base font-bold text-slate-900 dark:text-slate-100"
            )
        ui.label(
            "A harness agent routes every prompt: it answers directly, dispatches one "
            "specialized worker, or spawns an orchestrator that delegates atomic tasks to "
            "ranked models, indexes findings by id and validates the result."
        ).classes("text-xs text-slate-500 dark:text-slate-400")

    # ── Card: mode switch + budgets ──────────────────────────────────────
    with ui.card().classes(f"w-full p-5 border {BORDER} {CARD_BG} rounded-xl shadow-sm gap-3").props(
        ':dark="Quasar.Dark.isActive"'
    ):
        ui.label("Mode & Round Budgets").classes("text-sm font-bold text-slate-800 dark:text-slate-200")

        mode_sw = ui.switch(
            "Enable Multi-Agent Collaboration Mode (default: OFF — single agent)",
            value=bool(getattr(prefs, "enable_multi_agent_mode", False)),
        ).props("dense")
        mode_sw.on_value_change(lambda e: setattr(prefs, "enable_multi_agent_mode", e.value))
        ui.label(
            "Single-agent is the default. Turn this on only when you want an "
            "orchestrator delegating to worker models from the ranked pool."
        ).classes("text-[11px] text-slate-500 dark:text-slate-400")

        with ui.row().classes("w-full gap-3 flex-wrap"):
            orch_in = ui.number(
                "Orchestrator rounds", value=int(getattr(prefs, "ma_max_rounds", 12)), min=1, max=60
            ).classes("w-40").props("outlined dense")
            work_in = ui.number(
                "Worker rounds", value=int(getattr(prefs, "ma_worker_rounds", 6)), min=1, max=30
            ).classes("w-36").props("outlined dense")
            agents_in = ui.number(
                "Max agents / turn", value=int(getattr(prefs, "ma_max_agents", 6)), min=1, max=24
            ).classes("w-40").props("outlined dense")
            total_in = ui.number(
                "Global round budget", value=int(getattr(prefs, "ma_max_total_rounds", 80)), min=5, max=400
            ).classes("w-40").props("outlined dense")

        orch_in.on_value_change(lambda e: setattr(prefs, "ma_max_rounds", int(e.value or 12)))
        work_in.on_value_change(lambda e: setattr(prefs, "ma_worker_rounds", int(e.value or 6)))
        agents_in.on_value_change(lambda e: setattr(prefs, "ma_max_agents", int(e.value or 6)))
        total_in.on_value_change(lambda e: setattr(prefs, "ma_max_total_rounds", int(e.value or 80)))

        findings_sw = ui.switch(
            "Index findings by id (workers reference findings instead of rewriting them)",
            value=bool(getattr(prefs, "ma_enable_findings_index", True)),
        ).props("dense")
        findings_sw.on_value_change(lambda e: setattr(prefs, "ma_enable_findings_index", e.value))

        internet_sw = ui.switch(
            "Enrich the ranking from internet sources (uses one LLM call)",
            value=bool(getattr(prefs, "ma_enable_internet_enrichment", False)),
        ).props("dense").tooltip(
            "Ask the configured LLM to complete ctx size, vision/video support, tool "
            "calling and relative cost for every profiled model. Requires a live model."
        )
        internet_sw.on_value_change(lambda e: setattr(prefs, "ma_enable_internet_enrichment", e.value))

    # ── Card: ranking strategy ───────────────────────────────────────────
    ranking_card = ui.card().classes(
        f"w-full p-5 border {BORDER} {CARD_BG} rounded-xl shadow-sm gap-3"
    ).props(':dark="Quasar.Dark.isActive"')
    with ranking_card:
        pass

    def _redraw_ranking() -> None:
        nonlocal cfg
        ranking_card.clear()
        cfg = load_config(_ranking_path(prefs))
        # Reconcile the snapshot with the live model profiles so additions /
        # renames / removals show up without a manual reprocess.
        try:
            cfg, _synced = sync_config_with_profiles(cfg, _model_profiles(env))
            if _synced:
                save_config(cfg, _ranking_path(prefs))
        except Exception:
            pass
        with ranking_card:
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Model Ranking Strategy").classes(
                    "text-sm font-bold text-slate-800 dark:text-slate-200"
                )
                state_txt = "ACTIVE" if cfg.is_active else "REVOKED / EMPTY"
                ui.badge(state_txt, color="emerald" if cfg.is_active else "amber").props(NEW_BADGE)

            ui.label(summarize_config(cfg)).classes("text-[11px] font-mono text-slate-500")

            profiles = _model_profiles(env)
            ui.label(
                f"{len(profiles)} LLM model profile(s) configured in Settings → LLM."
            ).classes("text-[11px] text-slate-500")
            # Profiles present in the config but missing from the saved ranking
            # cannot be selected until the ranking is (re)spawned.
            _ranked_aliases = {m.alias for m in cfg.models}
            _missing = sorted(set(profiles.keys()) - _ranked_aliases)
            if cfg.models and _missing:
                ui.label(
                    f"⚠️ {len(_missing)} configured profile(s) not in the ranking yet: "
                    f"{', '.join(_missing)} — press “Spawn models ranking” or “Reprocess” "
                    "to include them."
                ).classes("text-[11px] text-amber-600 dark:text-amber-400")

            status_label = ui.label("").classes("text-[11px] font-mono text-slate-500")

            def _spawn_ranking() -> None:
                nonlocal cfg
                try:
                    profiles_now = _model_profiles(env)
                    if not profiles_now:
                        ui.notify(
                            "No LLM model profile configured. Add one in Settings → LLM first.",
                            type="warning",
                        )
                        return
                    llm_call = _one_shot_llm_call(env) if internet_sw.value else None
                    if internet_sw.value and llm_call is None:
                        ui.notify(
                            "Internet enrichment needs a reachable LLM client — falling back to profile heuristics.",
                            type="warning",
                        )
                    status_label.set_text(
                        "⏳ Probing models + internet enrichment…"
                        if internet_sw.value else "⏳ Probing model profiles and ranking…"
                    )
                    previous_enabled = {m.alias: m.enabled for m in cfg.models}
                    cfg = build_ranking_config(
                        profiles_now,
                        binding_resolver=_binding_resolver(env),
                        llm_call=llm_call,
                        enable_internet=bool(internet_sw.value),
                        limits={
                            "max_orchestrator_rounds": int(orch_in.value or 12),
                            "max_worker_rounds": int(work_in.value or 6),
                            "max_agents_per_turn": int(agents_in.value or 6),
                            "max_total_rounds": int(total_in.value or 80),
                        },
                    )
                    # Preserve the operator's include/exclude choice across a
                    # re-spawn (a fresh ranking must not silently re-enable an
                    # excluded model).
                    for m in cfg.models:
                        if m.alias in previous_enabled:
                            m.enabled = previous_enabled[m.alias]
                    if getattr(prefs, "ma_harness_model", ""):
                        cfg.harness_model = prefs.ma_harness_model
                    if getattr(prefs, "ma_orchestrator_model", ""):
                        cfg.orchestrator_model = prefs.ma_orchestrator_model
                    save_config(cfg, _ranking_path(prefs))
                    status_label.set_text(f"✅ Ranking staged — {summarize_config(cfg)}")
                    _net = cfg.internet or {}
                    if _net.get("enabled"):
                        if _net.get("error"):
                            ui.notify(
                                f"Ranking staged, but internet enrichment failed: {_net['error']}",
                                type="warning", timeout=6000,
                            )
                        else:
                            ui.notify(
                                f"Ranking staged — internet enrichment updated "
                                f"{_net.get('updated', 0)}/{_net.get('asked', 0)} model(s).",
                                type="positive",
                            )
                    else:
                        ui.notify("Model ranking staged and saved.", type="positive")
                    _redraw_ranking()
                except Exception as ex:
                    status_label.set_text(f"❌ Ranking failed: {ex}")
                    ui.notify(f"Ranking failed: {ex}", type="negative", timeout=6000)

            def _reprocess() -> None:
                nonlocal cfg
                try:
                    llm_call = _one_shot_llm_call(env) if internet_sw.value else None
                    cfg = reprocess_config(
                        cfg,
                        model_profiles=_model_profiles(env) or None,
                        binding_resolver=_binding_resolver(env),
                        llm_call=llm_call,
                        enable_internet=bool(internet_sw.value),
                    )
                    save_config(cfg, _ranking_path(prefs))
                    _net = cfg.internet or {}
                    if _net.get("enabled"):
                        if _net.get("error"):
                            ui.notify(
                                f"Ranking reprocessed, but internet enrichment failed: {_net['error']}",
                                type="warning", timeout=6000,
                            )
                        else:
                            ui.notify(
                                f"Ranking reprocessed — internet enrichment updated "
                                f"{_net.get('updated', 0)}/{_net.get('asked', 0)} model(s).",
                                type="positive",
                            )
                    else:
                        ui.notify("Ranking reprocessed (manual overrides kept).", type="positive")
                    _redraw_ranking()
                except Exception as ex:
                    ui.notify(f"Reprocess failed: {ex}", type="negative", timeout=6000)

            def _toggle_revoke() -> None:
                nonlocal cfg
                if cfg.is_active:
                    cfg.revoke()
                else:
                    cfg.activate()
                save_config(cfg, _ranking_path(prefs))
                ui.notify(
                    "Ranking revoked — the harness will not delegate."
                    if not cfg.is_active else "Ranking re-activated.",
                    type="info",
                )
                _redraw_ranking()

            def _export() -> None:
                try:
                    out_path = Path.home() / "multi_agent_ranking_export.json"
                    export_config(cfg, out_path)
                    ui.notify(f"Exported to {out_path}", type="positive", timeout=5000)
                except Exception as ex:
                    ui.notify(f"Export failed: {ex}", type="negative")

            def _import() -> None:
                nonlocal cfg
                try:
                    in_path = Path.home() / "multi_agent_ranking_export.json"
                    if not in_path.is_file():
                        ui.notify(
                            f"No export found at {in_path}. Place the exported JSON there first.",
                            type="warning", timeout=6000,
                        )
                        return
                    cfg = import_config(in_path)
                    save_config(cfg, _ranking_path(prefs))
                    if cfg.harness_model:
                        prefs.ma_harness_model = cfg.harness_model
                    if cfg.orchestrator_model:
                        prefs.ma_orchestrator_model = cfg.orchestrator_model
                    ui.notify("Ranking strategy imported.", type="positive")
                    _redraw_ranking()
                except Exception as ex:
                    ui.notify(f"Import failed: {ex}", type="negative")

            with ui.row().classes("w-full gap-2 flex-wrap"):
                ui.button("Spawn models ranking", icon="insights", on_click=_spawn_ranking).props(
                    "unelevated color=primary dense no-caps"
                )
                ui.button("Reprocess", icon="refresh", on_click=_reprocess).props(
                    "outline dense no-caps"
                )
                ui.button(
                    "Revoke" if cfg.is_active else "Activate",
                    icon="block" if cfg.is_active else "check_circle",
                    on_click=_toggle_revoke,
                ).props("outline dense no-caps")
                ui.button("Export", icon="upload_file", on_click=_export).props("outline dense no-caps")
                ui.button("Import", icon="download", on_click=_import).props("outline dense no-caps")

            ui.separator().classes(f"my-1 {BORDER}")

            # Only ENABLED models are selectable as harness / orchestrator.
            aliases = [""] + [m.alias for m in cfg.active_models()]
            with ui.row().classes("w-full gap-3 flex-wrap"):
                harness_sel = ui.select(
                    aliases, value=getattr(prefs, "ma_harness_model", "") or cfg.harness_model,
                    label="Harness agent model",
                ).classes("flex-1 min-w-55").props("outlined dense")
                orch_sel = ui.select(
                    aliases, value=getattr(prefs, "ma_orchestrator_model", "") or cfg.orchestrator_model,
                    label="Orchestrator model",
                ).classes("flex-1 min-w-55").props("outlined dense")

            def _on_harness_change(e):
                prefs.ma_harness_model = e.value or ""
                cfg.harness_model = e.value or ""
                try:
                    save_config(cfg, _ranking_path(prefs))
                except Exception:
                    pass

            def _on_orch_change(e):
                prefs.ma_orchestrator_model = e.value or ""
                cfg.orchestrator_model = e.value or ""
                try:
                    save_config(cfg, _ranking_path(prefs))
                except Exception:
                    pass

            harness_sel.on_value_change(_on_harness_change)
            orch_sel.on_value_change(_on_orch_change)

            ui.separator().classes(f"my-1 {BORDER}")
            enabled_n = len(cfg.active_models())
            total_n = len(cfg.models)
            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                ui.label(
                    "Ranked models (edit any capability — overrides survive reprocessing)"
                ).classes("text-xs font-semibold text-slate-700 dark:text-slate-300")
                ui.label(f"{enabled_n}/{total_n} model(s) enabled for delegation").classes(
                    "text-[11px] font-mono text-slate-500"
                )

            def _set_all_enabled(value: bool) -> None:
                nonlocal cfg
                for m in cfg.models:
                    cfg.edit_model(m.alias, enabled=value)
                try:
                    save_config(cfg, _ranking_path(prefs))
                except Exception as ex:
                    ui.notify(f"Could not save ranking: {ex}", type="negative")
                    return
                _redraw_ranking()

            def _select_active_models() -> None:
                nonlocal cfg
                if not cfg.models:
                    ui.notify("No models ranked yet.", type="warning")
                    return
                selected = _select_active_models_dialog(cfg)
                if selected is None:
                    return
                _apply_active_model_selection(cfg, selected)
                try:
                    save_config(cfg, _ranking_path(prefs))
                except Exception as ex:
                    ui.notify(f"Could not save ranking: {ex}", type="negative")
                    return
                ui.notify(
                    f"Active models set — {len(selected)} of {len(cfg.models)} enabled.",
                    type="positive",
                )
                _redraw_ranking()

            with ui.row().classes("w-full gap-2 flex-wrap"):
                ui.button(
                    "Select active models", icon="checklist",
                    on_click=_select_active_models,
                ).props("unelevated color=primary dense no-caps")
                ui.button(
                    "Enable all", icon="check_circle",
                    on_click=lambda: _set_all_enabled(True),
                ).props("outline dense no-caps")
                ui.button(
                    "Exclude all", icon="block",
                    on_click=lambda: _set_all_enabled(False),
                ).props("outline dense no-caps")

            _render_ranking_table(cfg, prefs, _redraw_ranking)

    _redraw_ranking()
