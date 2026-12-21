
"""Pumped memories, hashtag structure, graph crossing and SPARQL-subset recall."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_tiered_memory import (
    PUMP_BOOST,
    TieredMemory,
    extract_hashtags,
    is_pumped,
    normalize_tag,
    normalize_tags,
)


def _tm(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    return TieredMemory(workspace_path=ws, data_dir=tmp_path / "data")


def test_hashtag_normalisation_and_extraction():
    assert normalize_tag("Coding Style") == "#coding_style"
    assert normalize_tag("#USER-NAME") == "#user_name"
    assert normalize_tags(["Build", "#build", "b"]) == ["#build", "#b"]
    assert extract_hashtags("Prefers tabs #coding_style and #preference") == ["#coding_style", "#preference"]


def test_pumped_memory_wins_ranking(tmp_path):
    tm = _tm(tmp_path)
    tm.remember("The user's name is Saif", scope="global", tags=["user_name"], pump=True)
    tm.remember("An ordinary fact about the user", scope="global", importance=0.6)
    assert is_pumped(["#user_name"]) and is_pumped(["#pinned"])
    hits = tm.search("user", scope="global", top_k=5)
    assert hits and "Saif" in hits[0]["content"], "pumped memory should rank first"
    # return object exposes the #pinned / #user_name hashtags
    assert "#pinned" in (hits[0].get("tags") or "")


def test_pump_and_unpump(tmp_path):
    tm = _tm(tmp_path)
    mid = tm.remember("Build uses make", scope="project")
    assert tm.pump(mid, scope="project") is True
    rec = tm.get_store("project").get(mid)
    assert "#pinned" in (rec.get("tags") or "")
    assert tm.unpump(mid, scope="project") is True
    rec = tm.get_store("project").get(mid)
    assert "#pinned" not in (rec.get("tags") or "")


def test_graph_link_and_crossing_search(tmp_path):
    tm = _tm(tmp_path)
    a = tm.remember("Router lives in src/api/router.py", scope="project")
    b = tm.remember("Router handlers live in src/api/handlers.py", scope="project")
    assert tm.link(a, b, relationship_type="PART_OF", scope="project") is True
    related = tm.related(a, depth=2, scope="project")
    assert any(n.get("id") == b for n in related)
    hits = tm.search_graph("router", scope="project", top_k=5, hops=1)
    ids = {h.get("id") for h in hits}
    assert a in ids or b in ids
    assert all("_depth" in h and "_score" in h for h in hits)


def test_sparql_subset_recall(tmp_path):
    tm = _tm(tmp_path)
    tm.remember("Router lives in src/api/router.py", scope="project")
    rows = tm.sparql(
        'SELECT ?s ?p ?o WHERE { ?s RELATED_TO ?o . FILTER(CONTAINS(?o, "router")) } LIMIT 5',
        scope="project",
    )
    assert rows, "sparql should return the matching triple"
    assert any("router" in str(r.get("content", "")).lower() or "router" in str(r.get("o", "")).lower() for r in rows)
    # LIMIT is honoured
    assert len(rows) <= 5
