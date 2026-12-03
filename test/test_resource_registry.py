
"""
Unit tests for the cross-process, file-backed resource registry.

The registry is what lets several worker processes (e.g. a FastAPI WebUI run
with ``uvicorn --workers 4``) see and reclaim each other's resident models. It
is exercised here against a real temp directory and a real ``FileLock`` — no
daemons, no torch, no network — so the file-locking and atomic-write behaviour
is genuinely tested, not mocked away.

Covered:

* ``publish`` / ``read_all`` round-trip, ``touch``, ``remove`` ownership guard,
  atomic write integrity.
* Dead-owner pruning (a record whose PID no longer exists is dropped).
* ``request_unload`` HTTP-triggered eviction (``requests.post`` patched).
* The ``ResourceManager`` second-stage ``_reclaim_cross_process`` integration:
  a peer entry owned by another PID, on a different port, is reclaimed by
  POSTing its unload endpoint — while the critical LLM tier stays protected.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lollms_client.lollms_resource_registry import (
    CrossProcessResourceRegistry,
    RegistryEntry,
    _REGISTRY_FILENAME,
)
from lollms_client.lollms_resource_manager import (
    ResourceManager,
    PRIORITY_CRITICAL,
    PRIORITY_NORMAL,
    PRIORITY_LOW,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def registry(tmp_path):
    """A registry bound to an isolated temp data folder."""
    return CrossProcessResourceRegistry(tmp_path)


def _make_entry(
    name: str,
    *,
    pid: int | None = None,
    priority: int = PRIORITY_NORMAL,
    port: int | None = 9000,
    loaded: bool = True,
    unload_endpoint: str | None = "/unload",
    last_used: float | None = None,
) -> RegistryEntry:
    entry = RegistryEntry(
        name=name,
        pid=pid if pid is not None else os.getpid(),
        priority=priority,
        port=port,
        loaded=loaded,
        unload_endpoint=unload_endpoint,
    )
    if last_used is not None:
        entry.last_used = last_used
    return entry


# ── publish / read_all ───────────────────────────────────────────────────────


def test_publish_then_read_round_trip(registry):
    registry.publish(_make_entry("whisper", port=9633, loaded=True))

    entries = registry.read_all()
    assert len(entries) == 1
    entry = entries[0]
    assert entry.name == "whisper"
    assert entry.port == 9633
    assert entry.priority == PRIORITY_NORMAL
    assert entry.loaded is True
    assert entry.pid == os.getpid()


def test_publish_overwrites_same_name(registry):
    registry.publish(_make_entry("tts", port=1111, priority=PRIORITY_LOW))
    registry.publish(_make_entry("tts", port=2222, priority=PRIORITY_NORMAL))

    entries = registry.read_all()
    assert len(entries) == 1
    assert entries[0].port == 2222
    assert entries[0].priority == PRIORITY_NORMAL


def test_publish_multiple_distinct_names(registry):
    registry.publish(_make_entry("whisper", port=9001))
    registry.publish(_make_entry("bark", port=9002))
    registry.publish(_make_entry("diffusers", port=9003))

    names = {e.name for e in registry.read_all()}
    assert names == {"whisper", "bark", "diffusers"}


def test_registry_file_is_valid_json(registry):
    registry.publish(_make_entry("whisper"))
    payload = (registry.data_folder / _REGISTRY_FILENAME).read_text(encoding="utf-8")
    assert '"entries"' in payload
    assert "whisper" in payload


def test_read_all_on_missing_file_returns_empty(registry):
    assert registry.read_all() == []


def test_read_all_tolerates_corrupt_file(registry):
    (registry.data_folder / _REGISTRY_FILENAME).write_text(
        "{not valid json", encoding="utf-8"
    )
    # Must degrade to empty, never raise.
    assert registry.read_all() == []


# ── touch ────────────────────────────────────────────────────────────────────


def test_touch_refreshes_last_used(registry):
    old = 1_000_000.0
    registry.publish(_make_entry("whisper", last_used=old))
    before = registry.read_all()[0].last_used
    assert before == old

    registry.touch("whisper")
    after = registry.read_all()[0].last_used
    assert after > before


def test_touch_absent_name_is_noop(registry):
    registry.touch("does_not_exist")
    assert registry.read_all() == []


def test_touch_ignores_entry_owned_by_other_pid(registry):
    """A worker must not refresh a peer process's idle timer."""
    registry.publish(_make_entry("whisper", last_used=5.0), pid=999_999)
    registry.touch("whisper")  # our PID != 999_999
    # The peer entry keeps its original timestamp.
    entries = registry.read_all(prune_dead=False)
    assert entries[0].last_used == 5.0


# ── remove ───────────────────────────────────────────────────────────────────


def test_remove_own_entry(registry):
    registry.publish(_make_entry("whisper"))
    registry.remove("whisper")
    assert registry.read_all() == []


def test_remove_ignores_entry_owned_by_other_pid(registry):
    registry.publish(_make_entry("whisper"), pid=999_999)
    registry.remove("whisper")  # our PID != 999_999 → no-op
    assert len(registry.read_all(prune_dead=False)) == 1


# ── dead-owner pruning ───────────────────────────────────────────────────────


def test_read_all_prunes_dead_owner(registry):
    registry.publish(_make_entry("ghost"), pid=999_999)
    # prune_dead=True (default) drops the dead entry.
    assert registry.read_all() == []


def test_read_all_keeps_dead_owner_when_not_pruning(registry):
    registry.publish(_make_entry("ghost"), pid=999_999)
    assert len(registry.read_all(prune_dead=False)) == 1


def test_pruned_dead_entry_is_removed_from_disk(registry):
    registry.publish(_make_entry("alive", pid=os.getpid()))
    registry.publish(_make_entry("ghost"), pid=999_999)
    registry.read_all()  # triggers prune + rewrite
    # Second read must only see the live entry (ghost persisted-removed).
    survivors = {e.name for e in registry.read_all(prune_dead=False)}
    assert survivors == {"alive"}


# ── request_unload (HTTP-triggered eviction) ─────────────────────────────────


def test_request_unload_posts_to_entry_port(registry):
    registry.publish(
        _make_entry("whisper", port=9633, unload_endpoint="/unload")
    )

    with patch("requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        assert registry.request_unload("whisper") is True

    mock_post.assert_called_once()
    url = mock_post.call_args.args[0]
    assert url == "http://127.0.0.1:9633/unload"


def test_request_unload_returns_false_on_non_200(registry):
    registry.publish(_make_entry("whisper", port=9633))
    with patch("requests.post") as mock_post:
        mock_post.return_value.status_code = 500
        assert registry.request_unload("whisper") is False


def test_request_unload_unknown_name_returns_false(registry):
    with patch("requests.post") as mock_post:
        assert registry.request_unload("nobody") is False
        mock_post.assert_not_called()


def test_request_unload_entry_without_port_returns_false(registry):
    registry.publish(_make_entry("inprocess", port=None))
    with patch("requests.post") as mock_post:
        assert registry.request_unload("inprocess") is False
        mock_post.assert_not_called()


def test_request_unload_defaults_endpoint_to_unload(registry):
    registry.publish(_make_entry("x", port=8123, unload_endpoint=None))
    with patch("requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        registry.request_unload("x")
    assert mock_post.call_args.args[0] == "http://127.0.0.1:8123/unload"


def test_request_unload_swallows_connection_error(registry):
    registry.publish(_make_entry("whisper", port=9633))
    with patch("requests.post", side_effect=ConnectionError("refused")):
        assert registry.request_unload("whisper") is False


# ── ResourceManager cross-process integration ────────────────────────────────


@pytest.fixture
def fresh_manager(monkeypatch, tmp_path):
    """A clean ResourceManager singleton bound to an isolated registry folder."""
    manager = ResourceManager()
    manager.bind_shared_folder(tmp_path)
    monkeypatch.setattr(ResourceManager, "_instance", manager)
    yield manager
    monkeypatch.setattr(ResourceManager, "_instance", ResourceManager())


def _publish_peer(registry_root: Path, **kwargs) -> None:
    """Publishes an entry owned by a DIFFERENT, ALIVE pid (simulating a peer).

    The default pid is ``os.getppid()`` — guaranteed to exist during a test run
    (it is the pytest process) and guaranteed to differ from ``os.getpid()``.
    Using a fabricated pid would be pruned as a dead owner, which is the correct
    production behaviour but not what these tests exercise.
    """
    reg = CrossProcessResourceRegistry(registry_root)
    peer_pid = kwargs.pop("pid", os.getppid())
    entry = _make_entry(kwargs.pop("name", "peer"), **kwargs)
    reg.publish(entry, pid=peer_pid)


def test_manager_reclaims_peer_owned_by_other_process(fresh_manager, tmp_path):
    _publish_peer(tmp_path, name="bark", priority=PRIORITY_NORMAL, port=9636)

    with patch("requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        released = fresh_manager._reclaim_cross_process(
            "whisper", idle_grace_s=0.0, allow_llm_release=False
        )

    assert released is True
    assert mock_post.call_args.args[0] == "http://127.0.0.1:9636/unload"


def test_manager_never_reclaims_own_process_entries(fresh_manager, tmp_path):
    """Cross-process stage must skip entries owned by the current PID."""
    reg = CrossProcessResourceRegistry(tmp_path)
    reg.publish(_make_entry("self_holder", port=9999))  # stamped with our PID

    with patch("requests.post") as mock_post:
        released = fresh_manager._reclaim_cross_process(
            "requester", idle_grace_s=0.0, allow_llm_release=False
        )

    assert released is False
    mock_post.assert_not_called()


def test_manager_protects_critical_peer_llm(fresh_manager, tmp_path):
    _publish_peer(tmp_path, name="big_llm", priority=PRIORITY_CRITICAL, port=8080)

    with patch("requests.post") as mock_post:
        released = fresh_manager._reclaim_cross_process(
            "whisper", idle_grace_s=0.0, allow_llm_release=False
        )

    assert released is False
    mock_post.assert_not_called()


def test_manager_reclaims_critical_peer_when_allowed(fresh_manager, tmp_path):
    _publish_peer(tmp_path, name="big_llm", priority=PRIORITY_CRITICAL, port=8080)

    with patch("requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        released = fresh_manager._reclaim_cross_process(
            "requester", idle_grace_s=0.0, allow_llm_release=True
        )

    assert released is True


def test_manager_respects_idle_grace_cross_process(fresh_manager, tmp_path):
    import time
    _publish_peer(
        tmp_path, name="recent_peer", priority=PRIORITY_NORMAL,
        port=9636, last_used=time.time(),
    )

    with patch("requests.post") as mock_post:
        released = fresh_manager._reclaim_cross_process(
            "whisper", idle_grace_s=60.0, allow_llm_release=False
        )

    assert released is False
    mock_post.assert_not_called()


def test_manager_skips_unloaded_peer(fresh_manager, tmp_path):
    _publish_peer(
        tmp_path, name="idle_peer", priority=PRIORITY_NORMAL,
        port=9636, loaded=False,
    )

    with patch("requests.post") as mock_post:
        released = fresh_manager._reclaim_cross_process(
            "whisper", idle_grace_s=0.0, allow_llm_release=False
        )

    assert released is False
    mock_post.assert_not_called()


def test_manager_reclaims_low_priority_peer_before_normal(fresh_manager, tmp_path):
    """Ascending priority: the LOW peer is reclaimed first."""
    import time
    old = time.time() - 1000
    _publish_peer(tmp_path, name="normal_peer", priority=PRIORITY_NORMAL, port=9001, last_used=old)
    _publish_peer(tmp_path, name="low_peer", priority=PRIORITY_LOW, port=9002, last_used=old)

    calls: list[str] = []
    with patch("requests.post") as mock_post:
        def _capture(url, *a, **k):
            calls.append(url)
            m = type("R", (), {"status_code": 200})()
            return m
        mock_post.side_effect = _capture
        fresh_manager._reclaim_cross_process(
            "requester", idle_grace_s=0.0, allow_llm_release=False
        )

    assert calls[0] == "http://127.0.0.1:9002/unload"   # LOW first
    assert calls[1] == "http://127.0.0.1:9001/unload"   # then NORMAL
