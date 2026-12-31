
"""Tests for the multi-engine, secrets-backed websearch toolset."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_WS_TOOLS_PATH = (
    Path(__file__).resolve().parents[1]
    / "src" / "lollms_client" / "tools_bindings" / "lcp"
    / "default_tools" / "websearch" / "TOOLS.py"
)


def _load_ws():
    spec = importlib.util.spec_from_file_location("websearch_tools_test", _WS_TOOLS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeSecretsBinding:
    """In-memory secret backend keyed by SecretRef.key."""

    def __init__(self, store):
        self._store = store

    def get_secret(self, ref, *, tenant=None):
        return self._store.get(ref.key)


class _FakeClient:
    """Minimal client shim exposing the secrets binding."""

    def __init__(self, store):
        self._binding = _FakeSecretsBinding(store)

    def get_modality_binding(self, modality):
        return self._binding if modality == "secrets" else None


def test_engine_registry_lists_all_supported_engines():
    m = _load_ws()
    assert set(m._SEARCH_ENGINES) == {"duckduckgo", "searxng", "brave", "serper", "tavily"}


def test_available_engines_reflects_configured_secrets():
    m = _load_ws()
    # No client -> only the keyless default is usable.
    assert m._available_engines(None) == ["duckduckgo"]

    store = {"websearch:brave:api_key": "BRV-KEY"}
    client = _FakeClient(store)
    avail = m._available_engines(client)
    assert "brave" in avail
    assert "duckduckgo" in avail
    assert "serper" not in avail


def test_unconfigured_keyed_engine_returns_actionable_error():
    m = _load_ws()
    client = _FakeClient({})  # no brave key
    res = m.tool_web_search("hello world", engine="brave", lollms_client_instance=client)
    assert res["success"] is False
    assert "websearch:brave:api_key" in res["error"]
    assert res["engine"] == "brave"


def test_serper_engine_dispatches_with_secret_key(monkeypatch):
    m = _load_ws()
    captured = {}

    def fake_http_fetch(url, data=None, headers=None, timeout=12):
        captured["url"] = url
        captured["headers"] = headers or {}
        return '{"organic": [{"title": "T", "link": "https://e.com", "snippet": "S"}]}'

    monkeypatch.setattr(m, "_http_fetch", fake_http_fetch)
    client = _FakeClient({"websearch:serper:api_key": "SERPER-KEY"})

    res = m.tool_web_search("lollms", engine="serper", lollms_client_instance=client)
    assert res["success"] is True
    assert res["engine"] == "serper"
    assert res["results"][0]["url"] == "https://e.com"
    assert captured["url"].startswith("https://google.serper.dev/search")
    assert captured["headers"].get("X-API-KEY") == "SERPER-KEY"


def test_brave_engine_uses_subscription_token_header(monkeypatch):
    m = _load_ws()
    captured = {}

    def fake_http_fetch(url, data=None, headers=None, timeout=12):
        captured["headers"] = headers or {}
        return '{"web": {"results": [{"title": "B", "url": "https://b.com", "description": "D"}]}}'

    monkeypatch.setattr(m, "_http_fetch", fake_http_fetch)
    client = _FakeClient({"websearch:brave:api_key": "BRAVE-KEY"})

    res = m.tool_web_search("x", engine="brave", lollms_client_instance=client)
    assert res["success"] is True
    assert captured["headers"].get("X-Subscription-Token") == "BRAVE-KEY"


def test_searxng_requires_base_url_secret(monkeypatch):
    m = _load_ws()
    # No base_url -> actionable error.
    client = _FakeClient({})
    res = m.tool_web_search("x", engine="searxng", lollms_client_instance=client)
    assert res["success"] is False
    assert "websearch:searxng:base_url" in res["error"]

    # With base_url -> JSON endpoint is called.
    def fake_http_fetch(url, data=None, headers=None, timeout=12):
        assert "/search" in url
        return '{"results": [{"title": "S", "url": "https://s.com", "content": "C"}]}'

    monkeypatch.setattr(m, "_http_fetch", fake_http_fetch)
    client2 = _FakeClient({"websearch:searxng:base_url": "https://searx.example.org"})
    res2 = m.tool_web_search("x", engine="searxng", lollms_client_instance=client2)
    assert res2["success"] is True
    assert res2["engine"] == "searxng"


def test_auto_engine_prefers_a_configured_engine_over_default():
    m = _load_ws()
    client = _FakeClient({"websearch:tavily:api_key": "TVLY-KEY"})
    # `_resolve_requested_engine` picks the first configured non-default engine.
    assert m._resolve_requested_engine("auto", client) == "tavily"
    # With no configured engines it falls back to duckduckgo.
    assert m._resolve_requested_engine("auto", _FakeClient({})) == "duckduckgo"
