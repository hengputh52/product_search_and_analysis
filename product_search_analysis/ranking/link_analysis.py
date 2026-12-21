"""Link analysis over product graphs: PageRank and HITS (Hubs & Authorities).

Supports two directed graphs:
  1. Catalog nearest-neighbor graph: directed edges from each product to its top-k
     most similar products (cosine similarity >= min_sim) from dense embeddings.
  2. Notebookcheck review citation graph: directed edges between cached HTML reviews.

Build and save both graphs + PageRank scores:
    python -m product_search_analysis.ranking.link_analysis
"""
import json
import logging
import math
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urljoin

import numpy as np

from product_search_analysis.config import (
    EMBEDDINGS_FILE,
    HITS_LAMBDA,
    HYBRID_CANDIDATES,
    INDEX_FILE,
    LINK_GRAPH_FILE,
    LINK_GRAPH_MIN_SIM,
    LINK_GRAPH_TOP_K,
    NOTEBOOKCHECK_CACHE_DIR,
    PAGERANK_DAMPING,
    PAGERANK_LAMBDA,
    PAGERANK_MAX_ITER,
    PAGERANK_TOL,
)
from product_search_analysis.ranking.dense import load_embeddings, product_vectors
from product_search_analysis.ranking.rankers import Ranker, top_scores

log = logging.getLogger(__name__)


def _all_nodes(graph: dict[str, Iterable[str]]) -> list[str]:
    """Sorted union of all source and destination node IDs in `graph`."""
    return sorted(set(graph.keys()) | {dst for targets in graph.values() for dst in targets})


def pagerank(
    graph: dict[str, Iterable[str]],
    damping: float = PAGERANK_DAMPING,
    tol: float = PAGERANK_TOL,
    max_iter: int = PAGERANK_MAX_ITER,
) -> dict[str, float]:
    """Compute PageRank scores via power iteration with dangling-node redistribution.

    Returns a mapping node_id -> score summing to 1.0 (or {} for an empty graph).
    """
    nodes = _all_nodes(graph)
    if not nodes:
        return {}

    n = len(nodes)
    out_links = {u: set(graph.get(u, ())) for u in nodes}
    dangling = [u for u in nodes if not out_links[u]]
    pr = {u: 1.0 / n for u in nodes}

    for _ in range(max_iter):
        dangling_mass = sum(pr[v] for v in dangling)
        base = (1.0 - damping) / n + damping * (dangling_mass / n)
        new_pr = {u: base for u in nodes}
        for q, targets in out_links.items():
            if targets:
                share = damping * pr[q] / len(targets)
                for p in targets:
                    new_pr[p] += share
        diff = sum(abs(new_pr[u] - pr[u]) for u in nodes)
        pr = new_pr
        if diff < tol:
            break

    return pr


def reverse_graph(graph: dict[str, Iterable[str]]) -> dict[str, list[str]]:
    """Return the reversed adjacency list mapping each node to its sorted in-neighbors."""
    nodes = _all_nodes(graph)
    in_links: dict[str, set[str]] = {u: set() for u in nodes}
    for src, targets in graph.items():
        for dst in targets:
            in_links[dst].add(src)
    return {u: sorted(in_links[u]) for u in nodes}


def build_base_subgraph(
    root_set: Iterable[str],
    graph: dict[str, Iterable[str]],
    in_graph: dict[str, Iterable[str]] | None = None,
    max_in: int = 50,
    max_out: int = 50,
    max_base_size: int | None = None,
) -> dict[str, list[str]]:
    """Expand `root_set` by in/out neighbors and return the induced directed subgraph."""
    roots = list(dict.fromkeys(root_set))
    base_order = list(roots)
    base = set(roots)

    if in_graph is None:
        in_graph = reverse_graph(graph)

    for u in roots:
        for dst in sorted(set(graph.get(u, ())))[:max_out]:
            if dst not in base:
                base.add(dst)
                base_order.append(dst)
        for src in sorted(set(in_graph.get(u, ())))[:max_in]:
            if src not in base:
                base.add(src)
                base_order.append(src)

    if max_base_size is not None and len(base) > max_base_size:
        keep_count = max(len(roots), max_base_size)
        base_order = base_order[:keep_count]
        base = set(base_order)

    return {
        u: sorted(v for v in set(graph.get(u, ())) if v in base)
        for u in sorted(base)
    }


def hits(
    graph: dict[str, Iterable[str]],
    max_iter: int = 50,
    tol: float = 1e-6,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute HITS (authority, hub) scores with L2 normalization at each iteration."""
    nodes = _all_nodes(graph)
    if not nodes:
        return {}, {}

    out_links = {u: set(graph.get(u, ())) for u in nodes}
    in_links: dict[str, set[str]] = {u: set() for u in nodes}
    for src, targets in out_links.items():
        for dst in targets:
            in_links[dst].add(src)

    hub = {u: 1.0 for u in nodes}
    auth = {u: 0.0 for u in nodes}

    for _ in range(max_iter):
        new_auth = {p: sum(hub[q] for q in in_links[p]) for p in nodes}
        auth_norm = math.sqrt(sum(v * v for v in new_auth.values()))
        if auth_norm == 0.0:
            return {u: 0.0 for u in nodes}, {u: 0.0 for u in nodes}
        new_auth = {p: v / auth_norm for p, v in new_auth.items()}

        new_hub = {p: sum(new_auth[q] for q in out_links[p]) for p in nodes}
        hub_norm = math.sqrt(sum(v * v for v in new_hub.values()))
        if hub_norm > 0.0:
            new_hub = {p: v / hub_norm for p, v in new_hub.items()}

        diff = (
            sum(abs(new_auth[p] - auth[p]) for p in nodes)
            + sum(abs(new_hub[p] - hub[p]) for p in nodes)
        )
        auth, hub = new_auth, new_hub
        if diff < tol:
            break

    return auth, hub


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    """Scale scores to [0, 1]. Constant positive scores map to 1.0; non-positive to 0.0."""
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        fill = 1.0 if hi > 0 else 0.0
        return {k: fill for k in scores}
    span = hi - lo
    return {k: (v - lo) / span for k, v in scores.items()}


def build_notebookcheck_graph(
    cache_dir: Path = NOTEBOOKCHECK_CACHE_DIR,
    known_ids: set[str] | None = None,
    internal_only: bool = True,
) -> dict[str, list[str]]:
    """Build a directed citation graph from cached Notebookcheck HTML review pages."""
    if not cache_dir.exists():
        return {}

    html_files = sorted(cache_dir.glob("*.html"))
    if not html_files:
        return {}

    from bs4 import BeautifulSoup

    from product_search_analysis.scraping.notebookcheck.parser import REVIEW_URL_RE, review_id

    cached_ids = {f"notebookcheck:{p.stem}" for p in html_files}
    allowed = known_ids if known_ids is not None else (cached_ids if internal_only else None)

    graph: dict[str, list[str]] = {}
    for path in html_files:
        src_id = f"notebookcheck:{path.stem}"
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        targets: set[str] = set()
        for a in soup.find_all("a", href=True):
            full_url = urljoin("https://www.notebookcheck.net/", a["href"].strip())
            if REVIEW_URL_RE.match(full_url):
                dst_id = f"notebookcheck:{review_id(full_url)}"
                if dst_id != src_id and (allowed is None or dst_id in allowed):
                    targets.add(dst_id)
        graph[src_id] = sorted(targets)

    return graph


def build_catalog_graph(
    ids: list[str],
    vectors: np.ndarray,
    top_k: int = LINK_GRAPH_TOP_K,
    min_sim: float = LINK_GRAPH_MIN_SIM,
) -> dict[str, list[str]]:
    """Build a directed top-k cosine nearest-neighbor graph from product embeddings."""
    if not ids:
        return {}

    if top_k <= 0:
        return {doc_id: [] for doc_id in ids}

    mat = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0, norms, 1.0)
    mat = mat / safe_norms

    n = len(ids)
    graph: dict[str, list[str]] = {}
    batch_size = 512
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = mat[start:end] @ mat.T
        for offset in range(end - start):
            i = start + offset
            row = sims[offset]
            row[i] = -np.inf
            hits_idx = np.flatnonzero(row >= min_sim)
            if hits_idx.size:
                neighbors = sorted(
                    hits_idx.tolist(),
                    key=lambda j: (-float(row[j]), ids[j]),
                )[:top_k]
                graph[ids[i]] = [ids[j] for j in neighbors]
            else:
                graph[ids[i]] = []

    return graph


def save_link_graph(
    catalog_graph: dict[str, list[str]],
    catalog_pagerank: dict[str, float],
    notebookcheck_graph: dict[str, list[str]] | None = None,
    notebookcheck_pagerank: dict[str, float] | None = None,
    path: Path = LINK_GRAPH_FILE,
    metadata: dict | None = None,
) -> None:
    """Persist catalog and Notebookcheck link graphs and PageRank scores as JSON."""
    nb_graph = notebookcheck_graph if notebookcheck_graph is not None else {}
    nb_pr = notebookcheck_pagerank if notebookcheck_pagerank is not None else {}

    meta = {
        "damping": PAGERANK_DAMPING,
        "top_k": LINK_GRAPH_TOP_K,
        "min_sim": LINK_GRAPH_MIN_SIM,
        "catalog_nodes": len(catalog_graph),
        "catalog_edges": sum(len(targets) for targets in catalog_graph.values()),
        "notebookcheck_nodes": len(nb_graph),
        "notebookcheck_edges": sum(len(targets) for targets in nb_graph.values()),
    }
    if metadata:
        meta.update(metadata)

    payload = {
        "metadata": meta,
        "catalog": {
            "graph": catalog_graph,
            "pagerank": catalog_pagerank,
        },
        "notebookcheck": {
            "graph": nb_graph,
            "pagerank": nb_pr,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_link_graph(path: Path = LINK_GRAPH_FILE) -> dict:
    """Load saved link graphs and PageRank scores from JSON."""
    if not path.exists():
        raise FileNotFoundError(
            f"No link graph at {path}. Build it first: "
            "python -m product_search_analysis.ranking.link_analysis"
        )
    return json.loads(path.read_text(encoding="utf-8"))


class BM25PageRankRanker:
    """Fuse min-max normalized BM25 scores with precomputed PageRank scores."""

    def __init__(
        self,
        bm25: Ranker,
        pagerank_scores: dict[str, float],
        lam: float = PAGERANK_LAMBDA,
        candidates: int = HYBRID_CANDIDATES,
    ):
        self.bm25 = bm25
        self.pagerank = pagerank_scores
        self.lam = lam
        self.candidates = candidates

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        raw = self.bm25.search(query, max(self.candidates, top_k))
        if not raw:
            return []
        bm25_scores = dict(raw)
        pr_scores = {d: self.pagerank.get(d, 0.0) for d in bm25_scores}
        bm25_norm = min_max_normalize(bm25_scores)
        pr_norm = min_max_normalize(pr_scores)
        blended = {
            d: self.lam * bm25_norm[d] + (1.0 - self.lam) * pr_norm[d]
            for d in bm25_scores
        }
        return top_scores(blended, top_k)


class BM25HitsRanker:
    """Fuse min-max normalized BM25 scores with query-time HITS authority scores."""

    def __init__(
        self,
        bm25: Ranker,
        graph: dict[str, Iterable[str]],
        lam: float = HITS_LAMBDA,
        root_size: int = 50,
        max_in: int = 10,
        max_out: int = 10,
        max_iter: int = 50,
        tol: float = 1e-6,
    ):
        self.bm25 = bm25
        self.graph = {u: sorted(set(targets)) for u, targets in graph.items()}
        self.in_graph = reverse_graph(self.graph)
        self.lam = lam
        self.root_size = root_size
        self.max_in = max_in
        self.max_out = max_out
        self.max_iter = max_iter
        self.tol = tol

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        raw = self.bm25.search(query, max(self.root_size, top_k))
        if not raw:
            return []
        bm25_scores = dict(raw)
        root_ids = [d for d, _ in raw]
        subgraph = build_base_subgraph(
            root_ids,
            self.graph,
            self.in_graph,
            max_in=self.max_in,
            max_out=self.max_out,
        )
        authorities, _ = hits(subgraph, max_iter=self.max_iter, tol=self.tol)
        auth_scores = {d: authorities.get(d, 0.0) for d in bm25_scores}
        bm25_norm = min_max_normalize(bm25_scores)
        auth_norm = min_max_normalize(auth_scores)
        blended = {
            d: self.lam * bm25_norm[d] + (1.0 - self.lam) * auth_norm[d]
            for d in bm25_scores
        }
        return top_scores(blended, top_k)


def _load_product_metadata() -> dict[str, dict]:
    if INDEX_FILE.exists():
        from product_search_analysis.search.index import load_index

        return load_index().docs
    from product_search_analysis.rag.details import load_details

    return load_details()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            f"No embeddings at {EMBEDDINGS_FILE}. Build them first: "
            "python -m product_search_analysis.ranking.dense"
        )

    # one vector per product, even when the embeddings hold several passages per product
    data = load_embeddings(EMBEDDINGS_FILE)
    ids, vectors = product_vectors(data["ids"], data["vectors"])

    catalog_graph = build_catalog_graph(ids, vectors)
    catalog_pr = pagerank(catalog_graph)

    nb_graph = build_notebookcheck_graph()
    if nb_graph:
        nb_pr = pagerank(nb_graph)
    else:
        nb_pr = {}
        log.info("No cached HTML found in %s; Notebookcheck citation graph is empty.", NOTEBOOKCHECK_CACHE_DIR)

    save_link_graph(
        catalog_graph=catalog_graph,
        catalog_pagerank=catalog_pr,
        notebookcheck_graph=nb_graph,
        notebookcheck_pagerank=nb_pr,
    )

    catalog_edges = sum(len(targets) for targets in catalog_graph.values())
    nb_edges = sum(len(targets) for targets in nb_graph.values())
    print(f"Saved link graphs -> {LINK_GRAPH_FILE}")
    print(f"  Catalog graph:       {len(catalog_graph)} nodes, {catalog_edges} edges")
    print(f"  Notebookcheck graph: {len(nb_graph)} nodes, {nb_edges} edges")

    meta = _load_product_metadata()

    print("\nTop 10 products by PageRank (catalog):")
    for rank, (doc_id, score) in enumerate(top_scores(catalog_pr, 10), start=1):
        info = meta.get(doc_id, {})
        print(
            f"{rank:>3}. {score:.6f}  [{info.get('category', '?')}] "
            f"{info.get('title', doc_id)}  ({info.get('source', '?')}, {doc_id})"
        )

    print("\nTop 10 Notebookcheck reviews:")
    if nb_graph:
        nb_in = reverse_graph(nb_graph)
        for rank, (doc_id, score) in enumerate(top_scores(nb_pr, 10), start=1):
            info = meta.get(doc_id, {})
            in_deg = len(nb_in.get(doc_id, ()))
            print(
                f"{rank:>3}. {score:.6f}  (in={in_deg}) [{info.get('category', '?')}] "
                f"{info.get('title', doc_id)}  ({doc_id})"
            )
    else:
        print(f"  (Note: {NOTEBOOKCHECK_CACHE_DIR} has no cached HTML; showing top 10 notebookcheck products from catalog PageRank)")
        nb_catalog_pr = {
            doc_id: score
            for doc_id, score in catalog_pr.items()
            if doc_id.startswith("notebookcheck:") or meta.get(doc_id, {}).get("source") == "notebookcheck"
        }
        for rank, (doc_id, score) in enumerate(top_scores(nb_catalog_pr, 10), start=1):
            info = meta.get(doc_id, {})
            print(
                f"{rank:>3}. {score:.6f}  [{info.get('category', '?')}] "
                f"{info.get('title', doc_id)}  ({doc_id})"
            )


if __name__ == "__main__":
    main()
