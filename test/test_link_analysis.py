"""Tests for PageRank, HITS, link-graph builders/persistence, and BM25 link rankers.

Everything runs offline using tiny in-memory graphs, an in-memory Index, and pytest's
tmp_path fixture—no database, network, or saved data/index/ / data/raw/ artifacts needed.
"""
import math

import numpy as np
import pytest

from product_search_analysis.ranking import retrieve as retrieve_module
from product_search_analysis.ranking.link_analysis import (
    BM25HitsRanker,
    BM25PageRankRanker,
    build_base_subgraph,
    build_catalog_graph,
    build_notebookcheck_graph,
    hits,
    load_link_graph,
    min_max_normalize,
    pagerank,
    reverse_graph,
    save_link_graph,
)
from product_search_analysis.ranking.rankers import BM25Ranker
from product_search_analysis.ranking.retrieve import Retriever, available_methods, retrieve
from product_search_analysis.search.index import Index


def _l2_norm(scores: dict[str, float]) -> float:
    return math.sqrt(sum(v * v for v in scores.values()))


def _ids(results: list[tuple[str, float]]) -> list[str]:
    return [doc_id for doc_id, _ in results]


def _make_tied_speaker_index() -> Index:
    """Two products with identical text so BM25 scores tie exactly."""
    idx = Index()
    idx.add("p1", "Portable Bluetooth Speaker", "compact waterproof speaker", [], category="speaker")
    idx.add("p2", "Portable Bluetooth Speaker", "compact waterproof speaker", [], category="speaker")
    idx.add("p3", "USB-C Wall Charger", "fast laptop power adapter", [], category="charger")
    return idx


# ---------- PageRank ----------

def test_pagerank_three_node_worked_example():
    # A -> B, A -> C, B -> C, C -> A with d = 0.85
    # Exact stationary solution:
    #   a = (1 - d) / 3 + d * c
    #   b = (1 - d) / 3 + d * a / 2
    #   c = (1 - d) / 3 + d * (a / 2 + b)
    # Solving yields a ≈ 0.387790, b ≈ 0.214811, c ≈ 0.397400.
    graph = {"A": ["B", "C"], "B": ["C"], "C": ["A"]}
    d = 0.85
    pr = pagerank(graph, damping=d, tol=1e-10, max_iter=500)

    assert set(pr) == {"A", "B", "C"}
    assert sum(pr.values()) == pytest.approx(1.0)
    assert pr["C"] > pr["A"] > pr["B"]

    # Closed-form verification
    expected_a = 0.128625 / 0.3316875
    expected_b = 0.05 + 0.425 * expected_a
    expected_c = 0.0925 + 0.78625 * expected_a
    assert pr["A"] == pytest.approx(expected_a, abs=1e-4)
    assert pr["B"] == pytest.approx(expected_b, abs=1e-4)
    assert pr["C"] == pytest.approx(expected_c, abs=1e-4)


def test_pagerank_dangling_nodes_preserve_mass():
    # Dangling sink node C (no out-links)
    sink_graph = {"A": ["B"], "B": ["C"], "C": []}
    pr_sink = pagerank(sink_graph, damping=0.85)
    assert set(pr_sink) == {"A", "B", "C"}
    assert sum(pr_sink.values()) == pytest.approx(1.0)
    assert pr_sink["C"] > pr_sink["B"] > pr_sink["A"]

    # Isolated node D alongside a 2-cycle
    isolated_graph = {"A": ["B"], "B": ["A"], "D": []}
    pr_iso = pagerank(isolated_graph, damping=0.85)
    assert set(pr_iso) == {"A", "B", "D"}
    assert sum(pr_iso.values()) == pytest.approx(1.0)
    assert pr_iso["D"] > 0.0

    # Empty graph
    assert pagerank({}) == {}


# ---------- HITS ----------

def test_hits_five_node_worked_example():
    # Directed graph: A->C, B->C, D->C, A->B, B->D, C->E, D->E
    graph = {
        "A": ["B", "C"],
        "B": ["C", "D"],
        "C": ["E"],
        "D": ["C", "E"],
        "E": [],
    }

    # Iteration 1: in-degrees are C=3, E=2, B=1, D=1, A=0
    auth1, hub1 = hits(graph, max_iter=1)
    assert _l2_norm(auth1) == pytest.approx(1.0)
    assert _l2_norm(hub1) == pytest.approx(1.0)
    assert auth1["C"] == max(auth1.values())
    assert auth1["C"] > auth1["E"] > auth1["B"] > auth1["A"]
    assert auth1["B"] == pytest.approx(auth1["D"])
    assert auth1["C"] == pytest.approx(3.0 / math.sqrt(15.0))
    assert auth1["A"] == pytest.approx(0.0)
    assert hub1["E"] == pytest.approx(0.0)

    # Convergence
    auth, hub = hits(graph)
    assert set(auth) == set(hub) == {"A", "B", "C", "D", "E"}
    assert _l2_norm(auth) == pytest.approx(1.0)
    assert _l2_norm(hub) == pytest.approx(1.0)
    assert all(v >= 0.0 for v in auth.values())
    assert all(v >= 0.0 for v in hub.values())

    # Edge-less graph returns zeros without ZeroDivisionError
    edgeless_auth, edgeless_hub = hits({"A": [], "B": [], "C": []})
    assert edgeless_auth == {"A": 0.0, "B": 0.0, "C": 0.0}
    assert edgeless_hub == {"A": 0.0, "B": 0.0, "C": 0.0}

    # Empty graph
    assert hits({}) == ({}, {})


# ---------- min_max_normalize ----------

def test_min_max_normalize_edge_cases():
    assert min_max_normalize({}) == {}
    assert min_max_normalize({"a": 0.0, "b": 0.0}) == {"a": 0.0, "b": 0.0}
    assert min_max_normalize({"a": 5.0, "b": 5.0}) == {"a": 1.0, "b": 1.0}

    norm = min_max_normalize({"a": 2.0, "b": 4.0, "c": 6.0})
    assert norm == {"a": pytest.approx(0.0), "b": pytest.approx(0.5), "c": pytest.approx(1.0)}


# ---------- reverse_graph & build_base_subgraph ----------

def test_build_base_subgraph_expands_and_caps():
    graph = {
        "r1": ["out1", "out2", "out3"],
        "in1": ["r1", "outside"],
        "in2": ["r1"],
        "in3": ["r1"],
        "out1": ["in1", "outside"],
        "out2": [],
        "out3": [],
        "outside": ["other"],
        "other": [],
    }
    in_graph = reverse_graph(graph)
    assert in_graph["r1"] == ["in1", "in2", "in3"]
    assert in_graph["outside"] == ["in1", "out1"]

    # Expands both in-neighbors and out-neighbors, respecting max_in/max_out
    sub = build_base_subgraph(["r1"], graph, in_graph=in_graph, max_in=2, max_out=2)
    assert set(sub) == {"r1", "out1", "out2", "in1", "in2"}
    # Induced subgraph: edges to nodes outside base set are dropped
    for targets in sub.values():
        assert set(targets) <= set(sub)
    assert sub["r1"] == ["out1", "out2"]
    assert sub["in1"] == ["r1"]
    assert sub["out1"] == ["in1"]

    # max_base_size caps total base set size while keeping roots
    capped = build_base_subgraph(["r1"], graph, max_in=3, max_out=3, max_base_size=3)
    assert "r1" in capped
    assert len(capped) == 3
    for targets in capped.values():
        assert set(targets) <= set(capped)

    # Works when in_graph is omitted (computed automatically) and deduplicates roots
    auto_sub = build_base_subgraph(["r1", "r1"], graph, max_in=1, max_out=1)
    assert set(auto_sub) == {"r1", "out1", "in1"}


# ---------- build_notebookcheck_graph ----------

def test_build_notebookcheck_graph_parses_cached_html(tmp_path):
    (tmp_path / "1001.html").write_text(
        """
        <html><body>
          <a href="https://www.notebookcheck.net/Foo-Review.1002.0.html">full internal</a>
          <a href="/Bar-Review.1003.0.html">relative internal</a>
          <a href="https://www.notebookcheck.net/Self-Review.1001.0.html">self link</a>
          <a href="https://www.notebookcheck.net/Foo-Preview.1004.0.html">preview</a>
          <a href="https://www.notebookcheck.net/News-Story.1005.0.html">non-review</a>
          <a href="https://example.com/Other-review.1002.0.html">external domain</a>
          <a href="https://www.notebookcheck.net/Uncached-Review.1099.0.html">uncached review</a>
        </body></html>
        """,
        encoding="utf-8",
    )
    (tmp_path / "1002.html").write_text(
        '<a href="https://www.notebookcheck.net/First-Review.1001.0.html">back</a>',
        encoding="utf-8",
    )
    (tmp_path / "1003.html").write_text("<html><body>No links</body></html>", encoding="utf-8")

    # internal_only=True keeps only cached review IDs
    internal = build_notebookcheck_graph(cache_dir=tmp_path, internal_only=True)
    assert internal == {
        "notebookcheck:1001": ["notebookcheck:1002", "notebookcheck:1003"],
        "notebookcheck:1002": ["notebookcheck:1001"],
        "notebookcheck:1003": [],
    }

    # known_ids restricts destinations to that exact set
    restricted = build_notebookcheck_graph(
        cache_dir=tmp_path,
        known_ids={"notebookcheck:1001", "notebookcheck:1002"},
    )
    assert restricted["notebookcheck:1001"] == ["notebookcheck:1002"]

    # internal_only=False keeps valid uncached notebookcheck review links
    external_allowed = build_notebookcheck_graph(cache_dir=tmp_path, internal_only=False)
    assert external_allowed["notebookcheck:1001"] == [
        "notebookcheck:1002",
        "notebookcheck:1003",
        "notebookcheck:1099",
    ]

    # Missing directory -> {}
    assert build_notebookcheck_graph(cache_dir=tmp_path / "does_not_exist") == {}


# ---------- build_catalog_graph & persistence ----------

def test_build_catalog_graph_and_persistence_roundtrip(tmp_path):
    ids = ["a", "b", "c", "d"]
    # a and b are close (cos = 0.96), c is moderate to a (cos = 0.6), d is orthogonal to all
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.96, 0.28, 0.0],
            [0.6, 0.8, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    graph = build_catalog_graph(ids, vectors, top_k=10, min_sim=0.55)
    assert set(graph) == set(ids)
    # No self-loops
    for node, targets in graph.items():
        assert node not in targets
    assert graph["a"] == ["b", "c"]
    assert graph["d"] == []

    # Respects top_k cap (highest similarity first)
    capped = build_catalog_graph(ids, vectors, top_k=1, min_sim=0.55)
    assert capped["a"] == ["b"]
    assert capped["b"] == ["a"]

    # Higher min_sim filters out weaker edges (a-c: 0.60, b-c: 0.80), keeping only a-b (0.96)
    strict = build_catalog_graph(ids, vectors, top_k=10, min_sim=0.85)
    assert strict["a"] == ["b"]
    assert strict["c"] == []

    # Save / load round-trip
    cat_pr = pagerank(graph)
    nb_graph = {"notebookcheck:1": ["notebookcheck:2"], "notebookcheck:2": []}
    nb_pr = pagerank(nb_graph)
    out_file = tmp_path / "link_graph.json"

    save_link_graph(
        graph,
        cat_pr,
        notebookcheck_graph=nb_graph,
        notebookcheck_pagerank=nb_pr,
        path=out_file,
        metadata={"note": "unit-test"},
    )
    loaded = load_link_graph(path=out_file)

    assert set(loaded) == {"metadata", "catalog", "notebookcheck"}
    assert loaded["metadata"]["note"] == "unit-test"
    assert loaded["metadata"]["catalog_nodes"] == 4
    assert loaded["metadata"]["notebookcheck_nodes"] == 2
    assert loaded["catalog"]["graph"] == graph
    assert loaded["catalog"]["pagerank"] == pytest.approx(cat_pr)
    assert loaded["notebookcheck"]["graph"] == nb_graph
    assert loaded["notebookcheck"]["pagerank"] == pytest.approx(nb_pr)

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_link_graph(path=tmp_path / "missing.json")


# ---------- BM25PageRankRanker ----------

def test_bm25_pagerank_ranker_breaks_bm25_ties():
    idx = _make_tied_speaker_index()
    bm25 = BM25Ranker(idx)
    # p2 has higher PageRank, overriding lexicographic tie-break (p1 < p2)
    ranker = BM25PageRankRanker(bm25, {"p1": 0.1, "p2": 0.9, "p3": 0.0}, lam=0.85)

    results = ranker.search("speaker", top_k=10)
    assert _ids(results) == ["p2", "p1"]
    assert results[0][1] > results[1][1]

    assert len(ranker.search("speaker", top_k=1)) == 1
    assert ranker.search("   ", top_k=10) == []
    assert ranker.search("xyzzy", top_k=10) == []


# ---------- BM25HitsRanker ----------

def test_bm25_hits_ranker_breaks_bm25_ties():
    idx = _make_tied_speaker_index()
    bm25 = BM25Ranker(idx)
    # External hub nodes point only into p2, so base-set expansion + HITS boosts p2
    graph = {
        "p1": [],
        "p2": [],
        "p3": [],
        "h1": ["p2"],
        "h2": ["p2"],
        "h3": ["p2"],
    }
    ranker = BM25HitsRanker(bm25, graph, lam=0.85, root_size=10, max_in=10, max_out=10)

    results = ranker.search("speaker", top_k=10)
    assert _ids(results) == ["p2", "p1"]
    assert results[0][1] > results[1][1]

    assert ranker.search("   ", top_k=10) == []
    assert ranker.search("xyzzy", top_k=10) == []


# ---------- retrieve() integration ----------

def test_retrieve_bm25_pagerank_and_bm25_hits_end_to_end(tmp_path, monkeypatch):
    methods = available_methods()
    assert "bm25_pagerank" in methods
    assert "bm25_hits" in methods
    assert "pagerank" not in methods

    idx = _make_tied_speaker_index()
    cat_graph = {
        "p1": [],
        "p2": [],
        "p3": [],
        "h1": ["p2"],
        "h2": ["p2"],
        "h3": ["p2"],
    }
    cat_pr = pagerank(cat_graph)
    graph_file = tmp_path / "link_graph.json"
    save_link_graph(cat_graph, cat_pr, path=graph_file)

    monkeypatch.setattr(retrieve_module, "load_link_graph", lambda: load_link_graph(graph_file))
    monkeypatch.setattr(retrieve_module, "_default", Retriever(idx))

    for method in ("bm25_pagerank", "bm25_hits"):
        results = retrieve("speaker", method=method, top_k=2)
        assert [r["rank"] for r in results] == [1, 2]
        assert [r["product_id"] for r in results] == ["p2", "p1"]
        assert results[0]["score"] > results[1]["score"]
        assert results[0]["title"] == "Portable Bluetooth Speaker"
        assert results[0]["category"] == "speaker"
