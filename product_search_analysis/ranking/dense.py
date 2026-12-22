"""Dense (semantic) retrieval with sentence-transformers.

Product text is turned into vectors ("embeddings") by a pretrained model; a query is
turned into a vector the same way, and products are ranked by cosine similarity. Unlike
TF-IDF/BM25 this can match meaning without shared words: "something to listen to music
while running" can find "wireless sport earbuds".

Passages: the model reads only its first ~256 tokens, and 40% of the products are longer
than that, so their end was silently cut off. Each product is now split into overlapping
passages (build_passages) and every passage gets its own vector. A product scores as its
best-matching passage ("MaxP"), and that passage is kept so results can show why they matched.

Build the embeddings and save them to disk (a few minutes on CPU; the first run downloads
the model):
    python -m product_search_analysis.ranking.dense                # from the database
    python -m product_search_analysis.ranking.dense --from-jsonl   # from data/products_*.jsonl, offline
"""
import argparse
import importlib.util
import json
import logging
import os
import re
import time
from pathlib import Path

import numpy as np

from product_search_analysis.config import (
    DATA_DIR,
    DENSE_BATCH_SIZE,
    DENSE_DOCUMENT_PREFIX,
    DENSE_MODEL_NAME,
    DENSE_PASSAGE_MAX_WORDS,
    DENSE_PASSAGE_OVERLAP,
    DENSE_QUERY_PREFIX,
    DENSE_VECTOR_INDEX,
    EMBEDDINGS_FILE,
)

log = logging.getLogger(__name__)

PRODUCTS_SQL = ("SELECT product_id, title, brand, description, features, specs "
                "FROM products ORDER BY product_id")

# Specs that repeat the price or say nothing about the product (same list as rag/prompt.py).
# "category" is left out too: the benchmark judges relevance by category, so letting the
# model read the label would make dense retrieval look better than it is.
_SKIPPED_SPECS = {"price (as shown)", "old price", "category"}


def product_text(title, description, features) -> str:
    """One text per product: the same fields the inverted index uses. Kept for code that
    wants a single string; the embeddings themselves are built from build_passages()."""
    parts = [title or "", description or "", *(features or [])]
    return ". ".join(p.strip() for p in parts if p and p.strip())


def _clean(text) -> str:
    return " ".join(str(text or "").split())


def _product_body(product: dict) -> str:
    """Description, then features and specs that the description doesn't already say.
    Many shops repeat the features (and specs) inside the description word for word."""
    description = _clean(product.get("description"))
    parts = [description] if description else []
    seen = description.lower()

    def add(text: str) -> None:
        nonlocal seen
        if text and text.lower() not in seen:
            parts.append(text)
            seen += " " + text.lower()

    for feature in product.get("features") or []:
        add(_clean(feature))
    specs = product.get("specs") or {}
    if isinstance(specs, str):               # JSON text, e.g. from a CSV export
        specs = json.loads(specs) if specs.strip() else {}
    for key, value in specs.items():
        if value in (None, "") or str(key).strip().lower() in _SKIPPED_SPECS:
            continue
        add(f"{_clean(key)}: {_clean(value)}")
    return ". ".join(parts)


def build_passages(product: dict, max_words: int = 160, overlap: int = 30) -> list[str]:
    """Split one product into passages of at most `max_words` words, `overlap` words shared
    between neighbours. Every passage starts with "{title} ({brand}): " so it still says
    which product it is about. Uses title, brand, description, features and specs; never
    the category (see _SKIPPED_SPECS)."""
    if max_words <= 0 or not 0 <= overlap < max_words:
        raise ValueError(f"need max_words > 0 and 0 <= overlap < max_words, got {max_words}, {overlap}")
    title, brand = _clean(product.get("title")), _clean(product.get("brand"))
    name = f"{title} ({brand})" if title and brand else title or brand
    words = _product_body(product).split()
    if not words:
        return [name] if name else []
    prefix = f"{name}: " if name else ""
    # the title counts towards max_words, but a very long title still leaves room for text
    window = max(max_words - len(prefix.split()), max_words // 2, overlap + 1)
    step = window - overlap
    passages = []
    start = 0
    while True:
        passages.append(prefix + " ".join(words[start:start + window]))
        if start + window >= len(words):
            return passages
        start += step


class _FastEmbedModel:
    """Lightweight ONNX Runtime wrapper matching SentenceTransformer.encode() without PyTorch."""

    def __init__(self, name: str = DENSE_MODEL_NAME, threads: int = 1):
        from fastembed import TextEmbedding
        self.model_name = name
        self._model = TextEmbedding(model_name=name, threads=max(1, threads))

    def encode(
        self,
        texts: list[str],
        batch_size: int = DENSE_BATCH_SIZE,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        _ = (show_progress_bar, convert_to_numpy)
        raw = list(self._model.embed(texts, batch_size=batch_size))
        if not raw:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = np.asarray(raw, dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1.0, norms)
        return vectors.astype(np.float32)


def has_dense_backend() -> bool:
    """True when either fastembed (ONNX) or sentence-transformers (PyTorch) is available."""
    return (
        importlib.util.find_spec("fastembed") is not None
        or importlib.util.find_spec("sentence_transformers") is not None
    )


def load_model(name: str = DENSE_MODEL_NAME):
    """Load the query/document embedding model.

    In default `auto` mode, prefers lightweight ONNX (`fastembed`) when installed
    and falls back to `sentence_transformers` if the model is unsupported by fastembed.
    """
    backend = os.getenv("DENSE_BACKEND", "auto").strip().lower()
    threads = max(1, int(os.getenv("ONNX_THREADS", "1")))
    has_fe = importlib.util.find_spec("fastembed") is not None
    has_st = importlib.util.find_spec("sentence_transformers") is not None

    if backend == "fastembed":
        return _FastEmbedModel(name=name, threads=threads)

    if backend in ("sentence_transformers", "st", "torch"):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(name)

    if has_fe:
        try:
            return _FastEmbedModel(name=name, threads=threads)
        except Exception as exc:
            if not has_st:
                raise
            log.warning(
                "fastembed could not load %s (%s); falling back to sentence-transformers.",
                name,
                exc,
            )

    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def encode(model, texts: list[str], show_progress: bool = False) -> np.ndarray:
    """Texts -> unit-length float32 vectors, so cosine similarity is a plain dot product."""
    vectors = model.encode(texts, batch_size=DENSE_BATCH_SIZE, show_progress_bar=show_progress,
                           normalize_embeddings=True, convert_to_numpy=True)
    return vectors.astype(np.float32)


_KHMER = re.compile(r"[\u1780-\u17FF\u19E0-\u19FF]")
_LATIN = re.compile(r"[A-Za-z]")


def _script(text: str) -> str:
    """"khmer", "latin" or "mixed" (both, e.g. "Galaxy A05s ធានា១ឆ្នាំ")."""
    khmer, latin = bool(_KHMER.search(text)), bool(_LATIN.search(text))
    return "mixed" if khmer and latin else "khmer" if khmer else "latin"


def check_tokenizer_coverage(model, sample_texts: list[str], max_tokens: int | None = None) -> list[dict]:
    """How well a model's tokenizer reads each text: one dict per text with
    {"text", "script" ("khmer" / "latin" / "mixed"), "tokens", "unk_tokens", "unk_rate", "over_limit"}.

    `model` is a SentenceTransformer or a Hugging Face tokenizer. A high unk_rate means the
    model sees "[UNK] [UNK] ..." and cannot tell those texts apart, e.g. all-MiniLM-L6-v2 on
    Khmer. `tokens` counts the special tokens too, and over_limit compares it with the model's
    max_seq_length (or `max_tokens`): longer texts are cut off when embedded."""
    tokenizer = getattr(model, "tokenizer", model)
    limit = max_tokens or getattr(model, "max_seq_length", None) or getattr(tokenizer, "model_max_length", None)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    # special tokens ([CLS], [SEP]) are never unknown, so the rate is over the text's own tokens
    special = tokenizer.num_special_tokens_to_add() if hasattr(tokenizer, "num_special_tokens_to_add") else 0
    report = []
    for text in sample_texts:
        token_ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        unknown = sum(1 for t in token_ids if t == unk_id) if unk_id is not None else 0
        own = max(len(token_ids) - special, 0)
        report.append({"text": text, "script": _script(text),
                       "tokens": len(token_ids), "unk_tokens": unknown,
                       "unk_rate": unknown / own if own else 0.0,
                       "over_limit": limit is not None and len(token_ids) > limit})
    return report


class DenseRanker:
    """Ranks products by cosine similarity between the query and their best passage (MaxP).

    ids:          product_id of each row of `vectors`. One row per product (embeddings saved
                  before passages existed) or several rows per product (one per passage).
    vectors:      (n_rows, dim) array of unit-length embeddings
    encode_query: function text -> unit-length vector (the model; a fake one in tests)
    passages:     optional text of each row, for best_passage() and matched_passage
    vector_index: optional ann.py index over `vectors` (e.g. HNSW). None = exact search over
                  every row; with an ANN index only its best rows are merged into products.
    """

    ANN_CANDIDATES_PER_RESULT = 8   # ANN rows fetched per wanted product (products have several passages)

    def __init__(self, ids: list[str], vectors: np.ndarray, encode_query, passages=None, vector_index=None):
        self.ids = [str(i) for i in ids]
        self.vectors = vectors
        self.encode_query = encode_query
        self.passages = list(passages) if passages is not None else None
        if len(self.ids) != len(vectors) or (self.passages is not None and len(self.passages) != len(self.ids)):
            raise ValueError(f"{len(self.ids)} ids, {len(vectors)} vectors and "
                             f"{len(self.passages or [])} passages: need one of each per row")
        # products in product_id order, so equal scores are returned in a stable order
        self.product_ids = sorted(set(self.ids))
        position = {doc_id: p for p, doc_id in enumerate(self.product_ids)}
        self._row_product = np.array([position[doc_id] for doc_id in self.ids], dtype=np.int64)
        self._rows_of: dict[str, list[int]] = {}
        for row, doc_id in enumerate(self.ids):
            self._rows_of.setdefault(doc_id, []).append(row)
        self._last_query: tuple[str, np.ndarray] | None = None
        self.vector_index = None if getattr(vector_index, "name", "exact") == "exact" else vector_index

    def query_vector(self, query: str) -> np.ndarray:
        """The query's vector, remembered for the last query: Retriever asks again for passages."""
        if self._last_query is None or self._last_query[0] != query:
            self._last_query = (query, np.asarray(self.encode_query(query), dtype=np.float32))
        return self._last_query[1]

    def _best_rows(self, query: str, top_k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(products, their best score, the row it came from), products as positions in
        self.product_ids. Exact search returns every product; ANN only those it found."""
        if self.vector_index is not None:
            return self._best_rows_ann(query, top_k)
        scores = self.vectors @ self.query_vector(query)          # cosine similarity with every row
        if len(self.product_ids) == len(self.ids):                # one row per product: nothing to merge
            best_row = np.empty(len(self.ids), dtype=np.int64)
            best_row[self._row_product] = np.arange(len(self.ids))
        else:
            # sort rows by product, then best score first: the first row of each product wins
            order = np.lexsort((-scores, self._row_product))
            firsts = np.r_[0, np.flatnonzero(np.diff(self._row_product[order])) + 1]
            best_row = order[firsts]
        return np.arange(len(self.product_ids)), scores[best_row], best_row

    def _best_rows_ann(self, query: str, top_k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows, scores = self.vector_index.search(self.query_vector(query), top_k * self.ANN_CANDIDATES_PER_RESULT)
        best: dict[int, tuple[float, int]] = {}
        for row, score in zip(rows.tolist(), scores.tolist()):        # best rows first
            best.setdefault(int(self._row_product[row]), (score, row))
        products = np.array(list(best), dtype=np.int64)
        return (products, np.array([v[0] for v in best.values()], dtype=np.float32),
                np.array([v[1] for v in best.values()], dtype=np.int64))

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        return [(hit["product_id"], hit["dense_score"]) for hit in self.search_with_passages(query, top_k)]

    def search_with_passages(self, query: str, top_k: int) -> list[dict]:
        """Like search(), with the passage that matched best:
        [{"product_id", "dense_score", "matched_passage"}] (matched_passage None without passages)."""
        if not self.ids or top_k <= 0:
            return []
        products, best_scores, best_row = self._best_rows(query, top_k)
        # stable sort on (-score, product_id): equal scores keep product_id order
        top = np.lexsort((products, -best_scores))[:top_k]
        return [{"product_id": self.product_ids[products[i]], "dense_score": float(best_scores[i]),
                 "matched_passage": self.passages[best_row[i]] if self.passages is not None else None}
                for i in top]

    def best_passages(self, query: str, product_ids) -> dict[str, tuple[str | None, float]]:
        """product_id -> (best passage, its score) for the given products only (unknown ids skipped)."""
        vector = self.query_vector(query)
        found = {}
        for doc_id in product_ids:
            rows = self._rows_of.get(doc_id)
            if rows:
                scores = self.vectors[rows] @ vector
                best = int(np.argmax(scores))
                passage = self.passages[rows[best]] if self.passages is not None else None
                found[doc_id] = (passage, float(scores[best]))
        return found

    def best_passage(self, product_id: str, query: str) -> str | None:
        """The passage of `product_id` closest to `query` (None without passages or unknown id)."""
        return self.best_passages(query, [product_id]).get(product_id, (None, 0.0))[0]


# ---------- reading products ----------

def read_products(conn) -> list[dict]:
    """Every product from the database, in product_id order."""
    cursor = conn.execute(PRODUCTS_SQL)
    names = [column.name for column in cursor.description]
    return [dict(zip(names, values)) for values in cursor]


# products_<filters>_2026-11-14_115023.jsonl -> "2026-11-14_115023" (the export time)
_STAMP = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{6})\.jsonl$")


def read_products_jsonl(data_dir: Path = DATA_DIR) -> list[dict]:
    """Every product from the exported data/products_*.jsonl files, in product_id order.
    A product in several exports is taken from the newest one."""
    files = sorted((p for p in Path(data_dir).glob("products_*.jsonl") if _STAMP.search(p.name)),
                   key=lambda p: _STAMP.search(p.name).group(1))
    if not files:
        raise FileNotFoundError(f"No products_*.jsonl in {data_dir}. Export them first: "
                                "python -m product_search_analysis.export")
    products = {}
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    product = json.loads(line)
                    products[product["product_id"]] = product
    return [products[doc_id] for doc_id in sorted(products)]


# ---------- building and saving ----------

def embed_products(products: list[dict], model, max_words: int = DENSE_PASSAGE_MAX_WORDS,
                   overlap: int = DENSE_PASSAGE_OVERLAP,
                   show_progress: bool = True) -> tuple[list[str], np.ndarray, list[str]]:
    """Split every product into passages and embed them -> (row ids, vectors, passages)."""
    ids, passages = [], []
    for product in products:
        for passage in build_passages(product, max_words, overlap):
            ids.append(str(product["product_id"]))
            passages.append(passage)
    vectors = encode(model, [DENSE_DOCUMENT_PREFIX + p for p in passages], show_progress=show_progress)
    return ids, vectors, passages


def build_embeddings(conn, model) -> tuple[list[str], np.ndarray, list[str]]:
    """Read every product from the database and embed its passages."""
    return embed_products(read_products(conn), model)


def build_embeddings_from_jsonl(model, data_dir: Path = DATA_DIR) -> tuple[list[str], np.ndarray, list[str]]:
    """Same as build_embeddings, from the exported JSONL files (no database needed)."""
    return embed_products(read_products_jsonl(data_dir), model)


def save_embeddings(ids: list[str], vectors: np.ndarray, path=EMBEDDINGS_FILE, passages=None,
                    build_seconds: float | None = None, model_name: str = DENSE_MODEL_NAME) -> None:
    """Save one row per passage: ids (product_id of each row), vectors, passages, model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # the model name is saved too: vectors from different models can't be compared
    arrays = {"ids": np.array(ids), "vectors": vectors, "model": np.array(model_name)}
    if passages is not None:
        arrays["passages"] = np.array(passages)       # plain unicode array: loads without pickle
    if build_seconds is not None:
        arrays["build_seconds"] = np.array(build_seconds)
    np.savez_compressed(path, **arrays)


def load_embeddings(path=EMBEDDINGS_FILE) -> dict:
    """The saved arrays: {"ids", "vectors", "passages" (None in old files), "model"}."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No embeddings at {path}. Build them first: "
            "python -m product_search_analysis.ranking.dense"
        )
    with np.load(path) as data:             # only plain arrays inside, no pickle needed
        return {"ids": [str(i) for i in data["ids"]],
                "vectors": data["vectors"],
                "passages": [str(p) for p in data["passages"]] if "passages" in data.files else None,
                "model": str(data["model"]),
                "build_seconds": float(data["build_seconds"]) if "build_seconds" in data.files else None}


def product_vectors(ids: list[str], vectors: np.ndarray) -> tuple[list[str], np.ndarray]:
    """One unit-length vector per product (the mean of its passage vectors), in product_id
    order. For code that needs a single vector per product, like the link-analysis graph."""
    products = sorted(set(ids))
    position = {doc_id: p for p, doc_id in enumerate(products)}
    rows = np.array([position[doc_id] for doc_id in ids], dtype=np.int64)
    summed = np.zeros((len(products), vectors.shape[1]), dtype=np.float64)
    np.add.at(summed, rows, vectors)
    norms = np.linalg.norm(summed, axis=1, keepdims=True)
    return products, (summed / np.where(norms == 0, 1.0, norms)).astype(np.float32)


def load_dense_ranker(path=EMBEDDINGS_FILE, model=None, vector_index: str = DENSE_VECTOR_INDEX) -> DenseRanker:
    """Load saved embeddings + the model that encodes queries. `vector_index`: "exact" (default),
    or "ivf" / "hnsw" for approximate search with FAISS (see ann.py)."""
    data = load_embeddings(path)
    if data["model"] != DENSE_MODEL_NAME:
        raise ValueError(f"{path} was built with {data['model']}, but config.DENSE_MODEL_NAME is "
                         f"{DENSE_MODEL_NAME}. Rebuild: python -m product_search_analysis.ranking.dense")
    model = model or load_model()
    index = None
    if vector_index != "exact":
        from product_search_analysis.ranking.ann import make_vector_index
        index = make_vector_index(data["vectors"], vector_index)
    return DenseRanker(data["ids"], data["vectors"],
                       lambda query: encode(model, [DENSE_QUERY_PREFIX + query])[0],
                       passages=data["passages"], vector_index=index)


def dense_index_stats(path=EMBEDDINGS_FILE, model=None) -> dict:
    """What the dense index costs, for comparing models and settings fairly:
    {"model", "products", "vectors", "dim", "dtype", "vectors_ram_mb", "disk_mb",
     "build_seconds" (None for files saved without it), "model_parameters", "model_ram_mb"
     (both None unless the loaded `model` is given)}. Sizes in MiB."""
    data = load_embeddings(path)
    vectors = data["vectors"]
    stats = {"model": data["model"], "products": len(set(data["ids"])), "vectors": int(vectors.shape[0]),
             "dim": int(vectors.shape[1]), "dtype": str(vectors.dtype),
             "vectors_ram_mb": vectors.nbytes / 2 ** 20, "disk_mb": Path(path).stat().st_size / 2 ** 20,
             "passages": data["passages"] is not None, "build_seconds": data["build_seconds"],
             "model_parameters": None, "model_ram_mb": None}
    if model is not None and hasattr(model, "parameters"):
        parameters = list(model.parameters())
        stats["model_parameters"] = int(sum(p.numel() for p in parameters))
        stats["model_ram_mb"] = sum(p.numel() * p.element_size() for p in parameters) / 2 ** 20
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed every product's passages for dense retrieval.")
    parser.add_argument("--from-jsonl", action="store_true",
                        help="read data/products_*.jsonl instead of the database (works offline)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # hide one log line per model-file request

    model = load_model()
    started = time.perf_counter()
    if args.from_jsonl:
        ids, vectors, passages = build_embeddings_from_jsonl(model)
    else:
        from product_search_analysis import db
        with db.connect() as conn:
            ids, vectors, passages = build_embeddings(conn, model)
    seconds = time.perf_counter() - started
    save_embeddings(ids, vectors, passages=passages, build_seconds=seconds)
    print(f"Embedded {len(set(ids))} products as {len(ids)} passages with {DENSE_MODEL_NAME} "
          f"({vectors.shape[1]} dimensions, {seconds:.0f} s) -> {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    main()
