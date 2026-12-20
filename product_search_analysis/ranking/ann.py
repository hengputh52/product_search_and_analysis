"""Vector indexes for dense retrieval: exact search and approximate nearest neighbours (ANN).

Every index has the same small interface, so DenseRanker can use any of them:

    index = make_vector_index(vectors, "hnsw")       # vectors: (n, dim), unit length
    rows, scores = index.search(query_vec, top_k)    # best rows first, cosine similarity

Backends:
    "exact"  NumPy dot product with every vector. Always available, always correct, and at
             our size (~12k vectors) already about a millisecond, so it is the default.
    "ivf"    FAISS inverted file: vectors are grouped into clusters and only the `nprobe`
             clusters nearest the query are searched. Needs: pip install faiss-cpu
    "hnsw"   FAISS HNSW graph: a walk through a layered nearest-neighbour graph.
             Needs: pip install faiss-cpu

ANN pays off with millions of vectors; benchmark_ann() measures what it costs here
(recall against exact search, build time, query time, memory).
"""
import time

import numpy as np

FAISS_HINT = "FAISS is not installed. Install it with: pip install faiss-cpu"


def _faiss():
    try:
        import faiss
    except ImportError as error:
        raise ImportError(f"{FAISS_HINT} (needed for the 'ivf' and 'hnsw' vector indexes)") from error
    return faiss


def faiss_available() -> bool:
    try:
        _faiss()
        return True
    except ImportError:
        return False


def _as_matrix(vectors) -> np.ndarray:
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"vectors must be a 2-D array (n, dim), got shape {matrix.shape}")
    return matrix


class ExactVectorIndex:
    """Brute force: score every vector. Equal scores keep row order."""
    name = "exact"

    def __init__(self, vectors):
        self.vectors = _as_matrix(vectors)

    def search(self, query_vec, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = self.vectors @ np.asarray(query_vec, dtype=np.float32)
        top_k = min(top_k, len(scores))
        if top_k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        best = np.argsort(-scores, kind="stable")[:top_k]
        return best, scores[best]

    @property
    def memory_mb(self) -> float:
        return self.vectors.nbytes / 2 ** 20


class _FaissIndex:
    """Shared search code: FAISS returns row -1 when it finds fewer than top_k vectors."""
    name = "faiss"
    index = None

    def search(self, query_vec, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        top_k = min(top_k, self.index.ntotal)
        if top_k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        query = np.ascontiguousarray(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))
        scores, rows = self.index.search(query, top_k)
        found = rows[0] >= 0
        return rows[0][found].astype(np.int64), scores[0][found]

    @property
    def memory_mb(self) -> float:
        return _faiss().serialize_index(self.index).nbytes / 2 ** 20


class IVFVectorIndex(_FaissIndex):
    """FAISS IndexIVFFlat (inner product = cosine for unit vectors).

    nlist:  number of clusters; default sqrt(n), capped so every cluster gets ~39 training vectors
    nprobe: clusters searched per query; more = better recall, slower. On our 11,955 passage
            vectors and the benchmark queries: recall@10 0.93 at 8, 0.97 at 16, 0.97 at 32
    """
    name = "ivf"

    def __init__(self, vectors, nlist: int | None = None, nprobe: int = 16):
        faiss = _faiss()
        matrix = _as_matrix(vectors)
        n, dim = matrix.shape
        self.nlist = nlist or max(1, min(int(np.sqrt(n)), n // 39))
        quantizer = faiss.IndexFlatIP(dim)
        self.index = faiss.IndexIVFFlat(quantizer, dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
        self.index.train(matrix)
        self.index.add(matrix)
        self.index.nprobe = min(nprobe, self.nlist)
        self._quantizer = quantizer            # FAISS doesn't own it: keep it alive


class HNSWVectorIndex(_FaissIndex):
    """FAISS IndexHNSWFlat (inner product).

    m:               graph neighbours per vector; more = better recall, more memory
    ef_search:       candidates kept during a search; more = better recall, slower
    ef_construction: candidates kept while building; more = better graph, slower build
    Real queries sit far from every passage vector, which makes the graph walk harder: on the
    benchmark queries recall@10 was 0.80 with ef_construction 80 / ef_search 64, 1.0 with 200 / 128.
    """
    name = "hnsw"

    def __init__(self, vectors, m: int = 32, ef_search: int = 128, ef_construction: int = 200):
        faiss = _faiss()
        matrix = _as_matrix(vectors)
        self.index = faiss.IndexHNSWFlat(matrix.shape[1], m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.add(matrix)
        self.index.hnsw.efSearch = ef_search


BACKENDS = {"exact": ExactVectorIndex, "ivf": IVFVectorIndex, "hnsw": HNSWVectorIndex}


def make_vector_index(vectors, backend: str = "exact", **options):
    """Build the index named `backend` ("exact", "ivf" or "hnsw") over `vectors`."""
    if backend not in BACKENDS:
        raise ValueError(f"Unknown vector index {backend!r}; choose one of {', '.join(BACKENDS)}")
    return BACKENDS[backend](vectors, **options)


def benchmark_ann(vectors, queries, top_k: int = 10, backends=None) -> list[dict]:
    """Compare backends on the same query vectors. One dict per backend:
    {"backend", f"recall@{top_k}" (overlap with exact search's top k), "build_ms",
     "query_ms" (per query), "memory_mb"}. FAISS backends are skipped if FAISS is missing."""
    queries = _as_matrix(queries)
    if backends is None:
        backends = ["exact", "ivf", "hnsw"] if faiss_available() else ["exact"]
    exact = ExactVectorIndex(vectors)
    truth = [set(exact.search(q, top_k)[0].tolist()) for q in queries]
    rows = []
    for backend in backends:
        started = time.perf_counter()
        index = make_vector_index(vectors, backend)
        build_ms = (time.perf_counter() - started) * 1000
        if len(queries):
            index.search(queries[0], top_k)       # untimed: FAISS starts its threads on the first search
        started = time.perf_counter()
        found = [index.search(q, top_k)[0] for q in queries]
        query_ms = (time.perf_counter() - started) * 1000 / max(len(queries), 1)
        recall = np.mean([len(truth_q & set(f.tolist())) / max(len(truth_q), 1)
                          for truth_q, f in zip(truth, found)]) if len(queries) else 0.0
        rows.append({"backend": backend, f"recall@{top_k}": float(recall), "build_ms": build_ms,
                     "query_ms": query_ms, "memory_mb": index.memory_mb})
    return rows
