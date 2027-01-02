"""
lollms_code GUI — NiceGUI native-window front end for the lollms_code agent.
Starts full-screen at the Projects Deck (Workspace Hub) for project selection and CRUD.
"""
from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

# Guarantee this file's own folder is importable regardless of launch working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Configure persistent GUI diagnostic logger
LOG_DIR = Path.home() / ".lollms_client" / "lollms_code"
LOG_DIR.mkdir(parents=True, exist_ok=True)
GUI_LOG_FILE = LOG_DIR / "gui.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(GUI_LOG_FILE), encoding="utf-8", mode="a"),
    ],
)
logger = logging.getLogger("lollms_code.gui")
logger.info("Starting lollms_code GUI session...")

import pipmaster as pm
pm.ensure_packages(["click", "nicegui", "pywebview"])
from nicegui import ui, app as nicegui_app
from ascii_colors import ASCIIColors, trace_exception

from gui_prefs import GuiPrefs
from env_config import EnvStore
try:
    from deck_page import build_deck_page
    from chat_page import build_chat_page, ChatSession
    from settings_page import build_settings_page
except ImportError:
    from lollms_client.apps.lollms_code.gui.deck_page import build_deck_page
    from lollms_client.apps.lollms_code.gui.chat_page import build_chat_page, ChatSession
    from lollms_client.apps.lollms_code.gui.settings_page import build_settings_page

state = {"env": EnvStore(), "prefs": GuiPrefs.load(), "sessions": {}}

def get_or_create_session(env: EnvStore, prefs: GuiPrefs) -> ChatSession:
    """Preserves and reattaches to the active session per workspace instead of recreating it."""
    ws = str(Path(prefs.workspace_path).resolve())
    if ws in state["sessions"]:
        s = state["sessions"][ws]
        # Update references in case preferences were modified
        s.env = env
        s.prefs = prefs
        return s
    s = ChatSession(env, prefs)
    state["sessions"][ws] = s
    return s

# Register global application exception listener to prevent silent drops
@nicegui_app.on_exception
def handle_app_exception(exception: Exception):
    err_msg = f"Unhandled GUI Exception: {exception}\n{traceback.format_exc()}"
    logger.error(err_msg)
    ASCIIColors.error(f"[GUI Error] {exception}")
    try:
        ui.notify(f"Application Error: {exception}", type="negative", timeout=8000)
    except Exception:
        pass

# ── CLIENT-SIDE HEAD INJECTIONS (ROBUST THEME & NOTIFICATION INTERCEPTOR) ──
CLIENT_HEAD_HTML = """
<style>
/* True Dark Theme Palette and High-Contrast Overrides */
html.dark, body.dark, body.body--dark {
    background-color: #0b0f19 !important;
    color: #f1f5f9 !important;
}

body.body--dark .q-card,
html.dark .q-card,
body.dark .q-card,
.q-card.q-card--dark,
html.dark .q-card.bg-white,
body.dark .q-card.bg-white,
body.body--dark .q-card.bg-white {
    background: #0f172a !important;
    background-color: #0f172a !important;
    border-color: #1e293b !important;
    color: #f1f5f9 !important;
}

html.dark .bg-white,
body.dark .bg-white,
body.body--dark .bg-white {
    background: #0f172a !important;
    background-color: #0f172a !important;
}

html:not(.dark) body:not(.body--dark) .q-card:not(.q-card--dark) {
    background: #f8fafc !important;
    background-color: #f8fafc !important;
    border-color: #e2e8f0 !important;
    color: #0f172a !important;
}

body.body--dark .q-field__control,
html.dark .q-field__control {
    background: #020617 !important;
    background-color: #020617 !important;
    color: #f1f5f9 !important;
}

html:not(.dark) body:not(.body--dark) .q-field__control {
    background: #ffffff !important;
    background-color: #ffffff !important;
    color: #0f172a !important;
}

/* Light theme: field text must never inherit a white-on-white color from colored parents
   (.hdr-field excluded — those live on the primary header and keep white text) */
html:not(.dark) body:not(.body--dark) .q-field:not(.hdr-field) .q-field__native,
html:not(.dark) body:not(.body--dark) .q-field:not(.hdr-field) .q-field__input,
html:not(.dark) body:not(.body--dark) .q-field:not(.hdr-field) .q-field__label {
    color: #0f172a !important;
}

/* ── Fields embedded in the colored top header bar: keep them legible on primary ──
   Specificity raised to beat the themed .q-field__control rules in BOTH themes. */
html body .hdr-field.q-field .q-field__control,
html body .hdr-field.q-field .q-field__control:before,
html body .hdr-field.q-field .q-field__control:after {
    background-color: rgba(255, 255, 255, 0.14) !important;
    background: rgba(255, 255, 255, 0.14) !important;
    border-color: rgba(255, 255, 255, 0.45) !important;
    color: #ffffff !important;
}
html body .hdr-field.q-field .q-field__native,
html body .hdr-field.q-field .q-field__input,
html body .hdr-field.q-field .q-field__label,
html body .hdr-field.q-field .q-field__prefix,
html body .hdr-field.q-field .q-field__suffix,
html body .hdr-field.q-field .q-icon,
html body .hdr-field.q-field .q-select__dropdown-icon {
    color: #ffffff !important;
}
html body .hdr-field.q-field .q-field__native::placeholder,
html body .hdr-field.q-field .q-field__input::placeholder {
    color: rgba(255, 255, 255, 0.75) !important;
}
html body .hdr-field.q-field .q-field__control:hover:before {
    border-color: rgba(255, 255, 255, 0.8) !important;
}

body.body--dark .q-expansion-item,
html.dark .q-expansion-item,
body.body--dark .q-expansion-item__container,
html.dark .q-expansion-item__container {
    background-color: #0f172a !important;
    color: #f1f5f9 !important;
}

body.body--dark .q-expansion-item__content,
html.dark .q-expansion-item__content {
    background-color: #0b0f19 !important;
    color: #f1f5f9 !important;
}

body.body--dark pre,
html.dark pre,
body.body--dark code,
html.dark code {
    background-color: #020617 !important;
    color: #f1f5f9 !important;
    border-color: #1e293b !important;
}

body.body--dark .q-scrollarea__content {
    color: #f1f5f9;
}

body.body--dark .q-field__control,
html.dark .q-field__control {
    background-color: #0f172a !important;
    color: #f1f5f9 !important;
}

body.body--dark .q-field__native,
body.body--dark .q-field__input,
html.dark .q-field__native,
html.dark .q-field__input {
    color: #f1f5f9 !important;
}

body.body--dark .q-field--outlined .q-field__control:before,
html.dark .q-field--outlined .q-field__control:before {
    border-color: #334155 !important;
}

body.body--dark ::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
body.body--dark ::-webkit-scrollbar-track {
    background: #0f172a;
}
body.body--dark ::-webkit-scrollbar-thumb {
    background: #334155;
    border-radius: 4px;
}
body.body--dark ::-webkit-scrollbar-thumb:hover {
    background: #475569;
}

/* ══════════════════════════════════════════════════════════════════════
   lollms-vscoder discussion skin — rounded cards, soft shadows, pills.
   Additive: only affects elements carrying the `lv-` classes below, so
   the existing slate Tailwind palette keeps working in both themes.
   ══════════════════════════════════════════════════════════════════════ */
.lv-discussion-scroll {
    border-radius: 14px;
    background: #ffffff;
    box-shadow: 0 1px 2px rgba(15, 23, 42, .06), 0 8px 24px rgba(15, 23, 42, .06);
    border: 1px solid rgba(148, 163, 184, .28);
    margin: 10px 12px 0 12px;
}
html.dark .lv-discussion-scroll,
body.body--dark .lv-discussion-scroll {
    background: #0b1220;
    border-color: rgba(51, 65, 85, .7);
    box-shadow: 0 1px 2px rgba(0, 0, 0, .4), 0 10px 30px rgba(0, 0, 0, .45);
}
.lv-discussion-scroll .q-scrollarea__content { padding: 6px 4px; }

/* Composer card — the vscoder-style big rounded input with a pill toolbar */
.lv-composer-card {
    border-radius: 16px;
    background: #ffffff;
    border: 1px solid rgba(148, 163, 184, .32);
    box-shadow: 0 2px 6px rgba(15, 23, 42, .07), 0 12px 34px rgba(15, 23, 42, .08);
    margin: 8px 12px 12px 12px;
    padding: 10px 12px 8px 12px;
}
html.dark .lv-composer-card,
body.body--dark .lv-composer-card {
    background: #0f172a;
    border-color: rgba(51, 65, 85, .8);
    box-shadow: 0 2px 6px rgba(0, 0, 0, .45), 0 14px 38px rgba(0, 0, 0, .5);
}

/* Pill buttons (Context / Sources / Plan / Python / Code / Insert Tag) */
.lv-pill {
    border-radius: 9999px;
    border: 1px solid rgba(148, 163, 184, .35);
    background: rgba(148, 163, 184, .10);
    color: #334155;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 10px;
    line-height: 1.5;
    text-transform: none;
    letter-spacing: .01em;
}
.lv-pill:hover { background: rgba(99, 102, 241, .14); border-color: rgba(99, 102, 241, .45); }
html.dark .lv-pill,
body.body--dark .lv-pill {
    background: rgba(148, 163, 184, .12);
    border-color: rgba(100, 116, 139, .55);
    color: #cbd5e1;
}

/* Message card shell (assistant / user bubbles get the vscoder card look) */
.lv-msg-card {
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, .28);
    background: #ffffff;
    box-shadow: 0 1px 2px rgba(15, 23, 42, .05);
    padding: 10px 12px;
}
html.dark .lv-msg-card,
body.body--dark .lv-msg-card {
    background: #0f172a;
    border-color: rgba(51, 65, 85, .7);
    box-shadow: 0 1px 2px rgba(0, 0, 0, .4);
}
.lv-msg-head {
    display: flex; align-items: center; gap: 8px;
    font-size: 11px; font-weight: 700; letter-spacing: .04em;
    text-transform: uppercase; color: #64748b;
}
html.dark .lv-msg-head, body.body--dark .lv-msg-head { color: #94a3b8; }

/* Turn-control / progress strip */
.lv-turn-bar {
    display: flex; align-items: center; gap: 10px;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, .3);
    background: rgba(148, 163, 184, .07);
    padding: 6px 10px;
    margin: 4px 12px;
}
html.dark .lv-turn-bar, body.body--dark .lv-turn-bar {
    background: rgba(30, 41, 59, .6);
    border-color: rgba(51, 65, 85, .8);
}
.lv-turn-bar .q-linear-progress { height: 5px; border-radius: 4px; }
</style>
<script>
// Configure Tailwind CDN runtime for class-based dark mode
window.tailwind = window.tailwind || {};
window.tailwind.config = window.tailwind.config || {};
window.tailwind.config.darkMode = 'class';
if (typeof tailwind !== 'undefined' && tailwind.config) {
    tailwind.config.darkMode = 'class';
}

(() => {
    // Global client diagnostic listener
    window.addEventListener('error', (e) => {
        console.error('[GUI Client Error]', e.message, e.filename, e.lineno);
    });

    // 1. Event-driven theme synchronizer (no polling).
    //    Previous implementation polled every 500ms and rewrote the `dark`
    //    class on <html> and <body>. Each imperative class write mutated the
    //    DOM, which made the Tailwind CDN runtime re-scan and re-compile styles
    //    for the whole chat page — a freeze whenever the theme flipped.
    //    Now we only sync on demand: once at boot, after Quasar module init,
    //    when the user toggles (via Quasar.Dark.set wrapper) and from Python
    //    (window.__lollmsSyncDark()). Tailwind class-mode keys off <html>.
    function syncTailwindDark() {
        try {
            const isDark = (window.Quasar && window.Quasar.Dark)
                ? !!window.Quasar.Dark.isActive
                : document.documentElement.classList.contains('dark');
            const root = document.documentElement;
            if (isDark) {
                if (!root.classList.contains('dark')) root.classList.add('dark');
            } else if (root.classList.contains('dark')) {
                root.classList.remove('dark');
            }
        } catch (err) {
            console.warn('[Theme Sync]', err);
        }
    }
    window.__lollmsSyncDark = syncTailwindDark;

    // Wrap Quasar.Dark.set once it exists, so any dark-mode change made by
    // NiceGUI's ui.dark_mode() (prop update) or by our own toggle also keeps
    // Tailwind's `.dark` class in step — without a polling timer.
    function installDarkWatcher(attempt) {
        try {
            if (window.Quasar && window.Quasar.Dark && window.Quasar.Dark.set) {
                if (window.Quasar.Dark._lollms_wrapped) return;
                window.Quasar.Dark._lollms_wrapped = true;
                const origSet = window.Quasar.Dark.set.bind(window.Quasar.Dark);
                window.Quasar.Dark.set = function(state) {
                    const r = origSet(state);
                    requestAnimationFrame(syncTailwindDark);
                    return r;
                };
                syncTailwindDark();
                return;
            }
        } catch (err) {
            console.warn('[Theme Sync]', err);
        }
        if ((attempt || 0) < 40) {
            setTimeout(() => installDarkWatcher((attempt || 0) + 1), 100);
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', () => {
            syncTailwindDark();
            installDarkWatcher(0);
        });
    } else {
        syncTailwindDark();
        installDarkWatcher(0);
    }

    // 2. Notification copy-to-clipboard interceptor
    function setupNotifyCopy() {
        try {
            if (!window.Quasar || !window.Quasar.Notify || !window.Quasar.Notify.create) {
                setTimeout(setupNotifyCopy, 100);
                return;
            }
            if (window.Quasar.Notify._copy_intercepted) return;
            window.Quasar.Notify._copy_intercepted = true;

            const origCreate = window.Quasar.Notify.create;
            window.Quasar.Notify.create = function(opts) {
                let options = typeof opts === 'string' ? { message: opts } : Object.assign({}, opts);
                if (!options.actions) {
                    options.actions = [];
                }
                const hasCopy = options.actions.some(a => a.icon === 'content_copy');
                if (!hasCopy) {
                    options.actions.push({
                        icon: 'content_copy',
                        color: 'white',
                        dense: true,
                        round: true,
                        attrs: { title: 'Copy notification to clipboard' },
                        handler: () => {
                            const text = options.message || '';
                            if (navigator.clipboard && navigator.clipboard.writeText) {
                                navigator.clipboard.writeText(text);
                            }
                        }
                    });
                }
                return origCreate.call(this, options);
            };
        } catch (e) {
            console.warn('[Notify Interceptor]', e);
        }
    }
    setupNotifyCopy();
})();
</script>
"""

ui.add_head_html(CLIENT_HEAD_HTML, shared=True)


def apply_theme(prefs: GuiPrefs):
    is_dark = prefs.is_dark()
    prefs.dark_mode = is_dark
    ui.dark_mode(is_dark)
    try:
        ui.run_javascript("window.__lollmsSyncDark && window.__lollmsSyncDark()")
    except Exception:
        pass
    ui.colors(primary=prefs.accent_color)
    ui.query("body").style(f"font-family: {prefs.font_family}")


def toggle_dark(prefs: GuiPrefs):
    modes = ["auto", "light", "dark"]
    curr = getattr(prefs, "theme_mode", "auto")
    next_mode = modes[(modes.index(curr) + 1) % len(modes)] if curr in modes else "dark"
    prefs.theme_mode = next_mode
    apply_theme(prefs)
    prefs.save()
    ui.notify(f"Theme: {next_mode.capitalize()} ({'Dark' if prefs.is_dark() else 'Light'})", type="info", timeout=1200)


def toggle_fullscreen():
    """Toggles native pywebview fullscreen or browser HTML5 fullscreen."""
    try:
        import webview
        if webview.windows and len(webview.windows) > 0:
            webview.windows[0].toggle_fullscreen()
            return
    except Exception:
        pass
    ui.run_javascript(
        "if (!document.fullscreenElement) { document.documentElement.requestFullscreen(); } "
        "else { if (document.exitFullscreen) { document.exitFullscreen(); } }"
    )


def exit_app():
    """Cleanly terminates native pywebview window and NiceGUI server."""
    try:
        import webview
        if webview.windows and len(webview.windows) > 0:
            webview.windows[0].destroy()
    except Exception:
        pass
    nicegui_app.shutdown()


def confirm_exit_dialog():
    """Modal confirmation dialog to prevent accidental app closure."""
    dialog = ui.dialog().props("persistent")
    with dialog, ui.card().classes(
        "w-[420px] max-w-[95vw] p-5 gap-3 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 "
        "rounded-xl shadow-2xl border border-red-300 dark:border-red-900/60"
    ):
        with ui.row().classes("items-center gap-2.5"):
            ui.icon("power_settings_new", size="26px").classes("text-red-500")
            ui.label("Exit lollms_code?").classes("text-base font-bold")
        ui.label("Are you sure you want to exit and close the application?").classes(
            "text-xs text-slate-500 dark:text-slate-400"
        )
        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat dense no-caps")
            ui.button("Exit Application", icon="logout", on_click=exit_app).props("unelevated dense color=red no-caps")
    dialog.open()


def main():
    p = state["prefs"]
    # Configure native window for maximized startup instead of fullscreen
    try:
        nicegui_app.native.window_args["maximized"] = getattr(p, "start_maximized", True)
        nicegui_app.native.window_args["fullscreen"] = False
    except Exception:
        pass

    try:
        ui.run(
            title="lollms_code",
            native=True,
            window_size=(p.window_width, p.window_height),
            fullscreen=False,
            reload=False,
            dark=p.is_dark(),
        )
    except Exception as e:
        # Absorb benign desktop window close race condition in wsproto/uvicorn shutdown
        err_msg = str(e)
        if "CloseConnection" in err_msg or "ConnectionState.CLOSED" in err_msg or "LocalProtocolError" in type(e).__name__:
            return
        raise


# ── ROUTE 1: PROJECTS DECK (DEFAULT HOME) ────────────────────────────────────

@ui.page("/")
def deck_page_route():
    try:
        env = state["env"]
        env.load()
        prefs = state["prefs"]
        apply_theme(prefs)

        if not env.is_configured():
            def on_first_save(e: EnvStore, pr: GuiPrefs):
                e.save()
                state["env"].load()
                state["prefs"] = pr
                for ws, s in state.get("sessions", {}).items():
                    s.env = state["env"]
                    s.prefs = state["prefs"]
                    s.reset_client()
                apply_theme(pr)
                ui.navigate.to("/")
            with ui.column().classes("w-full h-screen max-h-screen p-0 m-0 gap-0 flex flex-col overflow-hidden bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100"):
                build_settings_page(
                    env, prefs,
                    on_saved=on_first_save,
                )
            return

        ui.query(".nicegui-content").classes("h-full max-h-full p-0 gap-0 flex flex-col overflow-hidden")

        # Global keyboard shortcuts: Ctrl+, opens Settings; F11 toggles fullscreen
        ui.keyboard(
            on_key=lambda e: ui.navigate.to("/settings")
            if e.action.keydown and e.modifiers.ctrl and e.key == ","
            else toggle_fullscreen() if e.action.keydown and e.key == "F11" else None,
            ignore=[]
        )

        with ui.column().classes("w-full h-screen max-h-screen p-0 m-0 gap-0 flex flex-col overflow-hidden bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100"):
            build_deck_page(env, prefs)

    except Exception as e:
        err_msg = f"Crash rendering Projects Deck: {e}\n{traceback.format_exc()}"
        logger.error(err_msg)
        ASCIIColors.error(f"[Deck Render Crash] {e}")
        with ui.column().classes("w-full h-screen p-8 bg-slate-950 text-white items-center justify-center gap-4"):
            ui.icon("error", size="48px").classes("text-red-500")
            ui.label("Error Rendering Projects Deck").classes("text-xl font-bold text-red-400")
            ui.code(traceback.format_exc()).classes("w-full max-w-4xl p-4 bg-slate-900 rounded text-xs text-red-200 overflow-auto max-h-96")
            with ui.row().classes("gap-2"):
                ui.button("Retry", icon="refresh", on_click=lambda: ui.navigate.to("/")).props("unelevated color=primary")
                ui.button("Go to Chat", icon="chat", on_click=lambda: ui.navigate.to("/chat")).props("outline")
                ui.button("Settings", icon="settings", on_click=lambda: ui.navigate.to("/settings")).props("outline")


# ── ROUTE 2: ACTIVE WORKSPACE CHAT & TREE ───────────────────────────────────

@ui.page("/chat")
def chat_page_route():
    import time as _t
    _route_t0 = _t.time()
    logger.info("[LOLLMS_DEBUG] /chat route render START")
    try:
        env = state["env"]
        env.load()
        prefs = state["prefs"]
        apply_theme(prefs)
        logger.info(f"[LOLLMS_DEBUG] /chat env.load+theme took {_t.time()-_route_t0:.2f}s")

        if not env.is_configured():
            ui.navigate.to("/")
            return

        ui.query(".nicegui-content").classes("h-full max-h-full p-0 gap-0 flex flex-col overflow-hidden")
        ui.keyboard(
            on_key=lambda e: ui.navigate.to("/settings")
            if e.action.keydown and e.modifiers.ctrl and e.key == ","
            else toggle_fullscreen() if e.action.keydown and e.key == "F11" else None,
            ignore=[]
        )

        _sess_t0 = _t.time()
        session = get_or_create_session(env, prefs)
        logger.info(f"[LOLLMS_DEBUG] /chat get_or_create_session took {_t.time()-_sess_t0:.2f}s")

        # Collect configured LLM model profiles for the header selector
        llm_profiles = env.get_model_profiles("llm") if hasattr(env, "get_model_profiles") else {}
        model_options = {}
        active_alias = None

        for p_alias, p_data in llm_profiles.items():
            b_name = p_data.get("binding_name") or p_data.get("binding_profile_name") or "llm"
            m_name = p_data.get("model_name") or p_alias
            model_options[p_alias] = f"{b_name} / {m_name}"
            if p_data.get("is_default"):
                active_alias = p_alias

        if not active_alias and model_options:
            active_alias = next(iter(model_options))

        if not model_options:
            resolved = env.resolve_default_connection("llm") or {}
            fallback_label = f"{resolved.get('binding_name') or '?'} / {resolved.get('model_name') or '?'}"
            model_options["default"] = fallback_label
            active_alias = "default"

        with ui.column().classes("w-full h-screen max-h-screen p-0 m-0 gap-0 flex flex-col overflow-hidden bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100"):
            # The former top header bar was removed — its only unique widget (the
            # model selector) is now placed inside the chat page toolbar; the rest
            # (Projects, Settings, theme, workspace path) already live there.
            def on_header_model_select(e):
                new_alias = e.value
                if not new_alias:
                    return
                env.set_default_profile("llm", new_alias)
                if session:
                    session.reset_client()
                ui.notify(f"Default model set to: {model_options.get(new_alias, new_alias)}", type="positive")

            with ui.element("div").classes("w-full flex-1 min-h-0 flex flex-col overflow-hidden"):
                _bcp_t0 = _t.time()
                build_chat_page(
                    env, prefs, session=session,
                    header_model_options=model_options,
                    header_active_model=active_alias,
                    header_on_model_change=on_header_model_select,
                )
                logger.info(f"[LOLLMS_DEBUG] /chat build_chat_page SYNCHRONOUS render took {_t.time()-_bcp_t0:.2f}s (route total {_t.time()-_route_t0:.2f}s)")

    except Exception as e:
        err_msg = f"Crash rendering Chat Page: {e}\n{traceback.format_exc()}"
        logger.error(err_msg)
        ASCIIColors.error(f"[Chat Render Crash] {e}")
        with ui.column().classes("w-full h-screen p-8 bg-slate-950 text-white items-center justify-center gap-4"):
            ui.icon("error", size="48px").classes("text-red-500")
            ui.label("Error Rendering Chat Interface").classes("text-xl font-bold text-red-400")
            ui.code(traceback.format_exc()).classes("w-full max-w-4xl p-4 bg-slate-900 rounded text-xs text-red-200 overflow-auto max-h-96")
            with ui.row().classes("gap-2"):
                ui.button("Reload Chat", icon="refresh", on_click=lambda: ui.navigate.to("/chat")).props("unelevated color=primary")
                ui.button("Back to Workspaces", icon="view_carousel", on_click=lambda: ui.navigate.to("/")).props("outline")
                ui.button("Settings", icon="settings", on_click=lambda: ui.navigate.to("/settings")).props("outline")


# ── ROUTE 3: SETTINGS ────────────────────────────────────────────────────────

@ui.page("/settings")
def settings_page_route():
    env = state["env"]
    env.load()
    prefs = state["prefs"]
    dark_mode = ui.dark_mode(value=prefs.is_dark())
    apply_theme(prefs)

    def on_saved(e: EnvStore, p: GuiPrefs):
        e.save()
        state["env"].load()
        state["prefs"] = p
        for ws, s in state.get("sessions", {}).items():
            s.env = state["env"]
            s.prefs = state["prefs"]
            s.reset_client()
        dark_mode.set_value(p.is_dark())
        apply_theme(p)
        ui.notify("Settings saved. LLM client updated.", type="positive")
        ui.navigate.to("/chat")

    with ui.column().classes("w-full h-screen max-h-screen p-0 m-0 gap-0 flex flex-col overflow-hidden bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100"):
        build_settings_page(
            env, prefs,
            on_saved=on_saved,
            on_back=lambda: ui.navigate.to("/chat"),
        )


if __name__ in {"__main__", "__mp_main__"}:
    main()