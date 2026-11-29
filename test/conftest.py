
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

    # 4. Reset lingering generation-cancellation state on every live LLM
    #    binding and discussion. A test that cancels a streamed generation
    #    (test_cognitive_interrupt_and_cancel) sets a ``_cancelled`` flag /
    #    cancel event that is meant to be cleared by the producer. When the
    #    test aborts the producer thread mid-flight, the flag survives on the
    #    shared binding/discussion and makes the NEXT test see "generation was
    #    cancelled" on its very first round — the exact reason
    #    ``test_no_done_continuation_mandate`` and ``test_truncated_artifact_recovery``
    #    pass alone but fail after the interrupt test. Reset it defensively
    #    (attribute-gated, so it is a no-op when absent).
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
