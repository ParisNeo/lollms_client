
"""The internet enrichment must narrate its progress (verbose=True) and still
apply the capability updates it parses from the LLM reply."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_agentic.model_ranking import (
    build_capabilities,
    enrich_with_internet,
)


def _caps():
    return build_capabilities({
        "deepseek": {"model_name": "DeepSeekV4.1Flash", "binding_name": "lollms"},
        "gemma": {"model_name": "gemma-e2b.gguf", "binding_name": "llama_cpp_server"},
    })


def test_enrichment_applies_updates_and_reports_counts():
    reply = json.dumps({
        "DeepSeekV4.1Flash": {"ctx_size": 131072, "reasoning_class": "strong",
                              "supports_tools": True, "notes": "remote"},
        "gemma-e2b.gguf": {"ctx_size": 8192},
    })
    caps, meta = enrich_with_internet(_caps(), lambda p: reply, verbose=False)
    assert meta["asked"] == 2
    assert meta["updated"] == 2
    assert meta["error"] is None
    by_alias = {c.alias: c for c in caps}
    assert by_alias["deepseek"].ctx_size == 131072
    assert by_alias["deepseek"].source == "internet"


def test_enrichment_verbose_narrates_without_raising():
    reply = json.dumps({"DeepSeekV4.1Flash": {"ctx_size": 65536}})
    lines = []
    caps, meta = enrich_with_internet(
        _caps(), lambda p: reply, verbose=False,
        on_log=lambda kind, msg: lines.append((kind, msg)),
    )
    joined = "\n".join(m for _, m in lines)
    assert "Internet ranking" in joined
    assert "deepseek" in joined
    assert "ctx 32768→65536" in joined
    assert any(k == "success" for k, _ in lines)
    assert meta["updated"] == 1


def test_enrichment_reports_unparseable_reply():
    caps, meta = enrich_with_internet(_caps(), lambda p: "not json at all", verbose=False)
    assert meta["error"] and "JSON" in meta["error"]
    assert meta["updated"] == 0


def test_enrichment_reports_llm_failure():
    def boom(_):
        raise RuntimeError("no client")
    caps, meta = enrich_with_internet(_caps(), boom, verbose=False)
    assert "RuntimeError" in (meta["error"] or "")
