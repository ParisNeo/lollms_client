
"""
Global pytest configuration and cross-test isolation guards.

The lollms_client test-suite exercises many subsystems that legitimately hold
process-wide state (cwd-sensitive sandbox guards, module-level model/profile
registries, artefact bulk-sync caches, LLM-binding monkeypatches, sys.modules
attributes written by mock clients, background threads and IPC servers).

When every file is run in isolation this state is fresh and tests pass. In a
single long session it leaks from one test into the next, producing a cascade
of apparent failures that are not real regressions.

This conftest makes the suite robust to that leakage by snapshotting and
restoring the mutable process state around EVERY test, so each test starts
from a clean baseline regardless of what ran before it.
"""
from __future__ import annotations

import os
import sys
import gc
import threading

import pytest


# Attributes mock clients are known to stash on sys.modules['__main__'].
_MAIN_MODULE_LEAK_ATTRS = (
    "_test_token_calls",
)


def _snapshot_main_module() -> dict:
    main = sys.modules.get("__main__")
    if main is None:
        return {}
    return {name: getattr(main, name) for name in _MAIN_MODULE_LEAK_ATTRS if hasattr(main, name)}


def _restore_main_module(snapshot: dict) -> None:
    main = sys.modules.get("__main__")
    if main is None:
        return
    for name in _MAIN_MODULE_LEAK_ATTRS:
        if name in snapshot:
            setattr(main, name, snapshot[name])
        elif hasattr(main, name):
            try:
                delattr(main, name)
            except Exception:
                pass


@pytest.fixture(autouse=True)
def _isolate_process_state():
    """Reset mutable process-wide state around every test.

    Guarantees that a test begins with the same cwd, sys.modules['__main__']
    attributes, and (best-effort) artefact bulk-sync flags it would have if it
    were the only test in the process.
    """
    original_cwd = os.getcwd()
    main_snapshot = _snapshot_main_module()

    yield

    # 1. cwd restoration — tests that chdir into temp sandboxes and crash leave
    #    the whole session anchored to a deleted directory, breaking every
    #    later relative-path resolution and sandbox escape check.
    try:
        if os.getcwd() != original_cwd and os.path.isdir(original_cwd):
            os.chdir(original_cwd)
    except (FileNotFoundError, OSError):
        try:
            os.chdir(original_cwd)
        except Exception:
            pass

    # 2. sys.modules['__main__'] attribute restoration — mock clients write
    #    scratch counters onto the pytest main module.
    _restore_main_module(main_snapshot)

    # 3. Best-effort artefact bulk-sync flag reset. If a prior test aborted a
    #    workspace enumeration mid-pass, `_bulk_sync_active` / `_bulk_raw_cache`
    #    could linger on a surviving ArtefactManager instance and serve stale
    #    content to subsequent tests. We cannot enumerate every manager cheaply,
    #    so we drop the process-level cache objects we know about via gc.
    for obj in gc.get_objects():
        try:
            if type(obj).__name__ == "ArtefactManager":
                if getattr(obj, "_bulk_sync_active", False):
                    object.__setattr__(obj, "_bulk_sync_active", False)
                if getattr(obj, "_bulk_raw_cache", None) is not None:
                    object.__setattr__(obj, "_bulk_raw_cache", None)
        except Exception:
            continue

    # 4. Reset lingering agentic-mode / cancellation flags on every live
    #    discussion & LLM binding. A discussion that ran an agentic-mode test
    #    leaves ``disable_artefact_versioning=True`` (or False, depending on
    #    which mode it was set to) — the NEXT test constructs a fresh
    #    discussion but may share global state that also controls versioning.
    #    A stale ``_cancelled`` flag / cancel event (see
    #    test_cognitive_interrupt_and_cancel) makes the NEXT test see
    #    "generation was cancelled" on its very first round. Reset both
    #    defensively (attribute-gated, so absent attributes are a no-op).
    for obj in gc.get_objects():
        try:
            _cls = type(obj).__name__
            if _cls in ("LollmsLLMBinding", "LollmsDiscussion"):
                if hasattr(obj, "reset_cancel_state"):
                    try:
                        obj.reset_cancel_state()
                    except Exception:
                        pass
                if hasattr(obj, "_cancelled") and getattr(obj, "_cancelled"):
                    object.__setattr__(obj, "_cancelled", False)
                ev = getattr(obj, "_cancel_event", None)
                if ev is not None and hasattr(ev, "clear"):
                    try:
                        ev.clear()
                    except Exception:
                        pass
            # ── sys.modules '__main__' pollution gate ──
            # A mocked LollmsClient built at module import time by an earlier
            # test can leak ``mock`` objects into ``sys.modules``; if the same
            # test file is imported again quickly its module-level state may
            # be stale. Clear the well-known leak attributes we manage.
            if _cls == "module" and getattr(obj, "__name__", "") == "__main__":
                for name in _MAIN_MODULE_LEAK_ATTRS:
                    if hasattr(obj, name):
                        try:
                            delattr(obj, name)
                        except Exception:
                            pass
            # ── versioning-flag consistency check on ArtefactManagers ──
            # An ArtefactManager created under agentic mode carries
            # ``_bulk_sync_active`` / ``_bulk_raw_cache`` if its owning test
            # crashed mid-enumeration; clear them (mirror of block 3 above,
            # scoped here so the versioning-flag test that flips
            # ``disable_artefact_versioning`` on a live discussion still works).
            if _cls == "ArtefactManager":
                for attr, default in (
                    ("_bulk_sync_active", False),
                    ("_bulk_raw_cache", None),
                ):
                    if getattr(obj, attr, default) != default:
                        try:
                            object.__setattr__(obj, attr, default)
                        except Exception:
                            pass
        except Exception:
            continue


@pytest.fixture(autouse=True)
def _restore_cwd_after_test():
    """Dedicated cwd guard (belt-and-suspenders alongside _isolate_process_state)."""
    cwd = os.getcwd()
    yield
    try:
        if os.getcwd() != cwd and os.path.isdir(cwd):
            os.chdir(cwd)
    except (FileNotFoundError, OSError):
        pass


def pytest_collection_modifyitems(config, items):
    """No-op hook placeholder kept intentionally minimal."""
    return None
