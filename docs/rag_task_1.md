Implement the Embeddings & Dense Retrieval upgrades (Person A's scope) in `product_search_analysis/ranking/` while keeping `DenseRanker`, `Retriever`, `HybridRanker`, and all existing tests 100% backward-compatible. Do NOT modify files in `product_search_analysis/rag/` (owned by Person B).

## Context & Current Files
- `product_search_analysis/ranking/dense.py` — `product_text`, `load_model`, `encode`, `DenseRanker`, `build_embeddings`, `save_embeddings`, `load_dense_ranker`
- `product_search_analysis/ranking/retrieve.py` — `Retriever`, `register_method`
- `product_search_analysis/ranking/benchmark.py` & `benchmark_queries.json`
- `product_search_analysis/config.py` — `# --- ranking & retrieval (ranking/) ---` section only

## Required Upgrades

### 1. Passage Chunking & Richer Product Embeddings (`ranking/dense.py`)
- Currently 40.3% of catalog products (1,695 / 4,207) exceed `all-MiniLM-L6-v2`'s 256-token limit and are silently truncated, and `brand`/`specs` are excluded from `product_text()`.
- Add `build_passages(product: dict, max_words: int = 160, overlap: int = 30) -> list[str]`:
  - Include `title`, `brand`, `description`, `features`, and formatted `specs` (skipping `_SKIPPED_SPECS` and keeping `category` OUT so `benchmark.py` stays unbiased).
  - Split long products into overlapping passages, prefixing each chunk with `"{title} ({brand}): "` so every passage retains product identity.
  - Keep `product_text(title, description, features)` unchanged for backward compatibility.
- Upgrade `save_embeddings()` and `load_dense_ranker()` to store chunk-level arrays (`ids` = `product_id` per chunk, `vectors`, `passages`, `model`) while staying backward-compatible with existing 1-vector-per-product `embeddings.npz` files (where `passages` is absent).
- Upgrade `DenseRanker.search(query, top_k)` to aggregate chunk scores to unique products via **MaxP** (highest-scoring chunk per `product_id`, tie-broken stably by `product_id`), and expose `DenseRanker.best_passage(product_id, query)` (or `search_with_passages(query, top_k)`) so downstream `Retriever` / RAG can attach optional `matched_passage` and `dense_score` fields.
- Add `build_embeddings_from_jsonl(model, data_dir=config.DATA_DIR)` and a CLI flag `--from-jsonl` in `python -m product_search_analysis.ranking.dense --from-jsonl` so embeddings can be rebuilt offline from `data/products_*.jsonl` without live PostgreSQL.

### 2. Multilingual / Khmer Encoder Support (`config.py`, `ranking/dense.py`, `benchmark_queries.json`)
- Current `all-MiniLM-L6-v2` maps Khmer text to 100% `[UNK]`.
- Add clean preset model profiles in `config.py` (driven by env var `DENSE_MODEL_PROFILE` or `DENSE_MODEL_NAME`, defaulting to current MiniLM so existing saved `embeddings.npz` keeps working until rebuilt):
  - `"minilm"`: `sentence-transformers/all-MiniLM-L6-v2` (no prefixes)
  - `"e5-multilingual"`: `intfloat/multilingual-e5-small` (`DENSE_QUERY_PREFIX = "query: "`, `DENSE_DOCUMENT_PREFIX = "passage: "`)
  - `"bge-m3"`: `BAAI/bge-m3` (no prefixes)
- Add a helper `check_tokenizer_coverage(model, sample_texts) -> list[dict]` that reports token count and `[UNK]` rate on Khmer and English samples.
- Add 8–10 Khmer / cross-lingual test queries (`"group": "khmer"`) to `product_search_analysis/ranking/benchmark_queries.json` targeting valid existing `config.CATEGORIES` (e.g., smartphones, earbuds, powerbanks, laptops, TVs).

### 3. Approximate Nearest Neighbors (ANN) & Resource Cost Reporting (`ranking/ann.py`, `ranking/dense.py`)
- Create `product_search_analysis/ranking/ann.py` wrapping exact and ANN vector search cleanly behind a small interface (`search(query_vec, top_k) -> (indices, scores)`):
  - `ExactVectorIndex` (NumPy dot product — always available, default)
  - Optional FAISS backends (`IVFVectorIndex`, `HNSWVectorIndex`) when `faiss` is installed, with a clear `ImportError` hint (`pip install faiss-cpu`) if selected without FAISS.
  - Include a `benchmark_ann(vectors, queries, top_k=10)` helper returning `recall@k` vs. exact search, build time (ms), query time (ms/query), and index memory size (MB).
- Add a lightweight resource-cost summary helper (`dense_index_stats()` reporting index build time, disk size in MB, vector shape/RAM MB, and model name/parameter footprint) to support fair cost-vs-quality comparison.

## Constraints
- Keep `product_search_analysis/rag/` untouched (Person B owns it).
- All existing 113 tests in `test/` must continue passing offline without downloading models.

## Verification
1. Create `test/test_dense_retrieval.py` (using a lightweight fake encoder — fast and offline) testing:
   - `build_passages()` chunking, overlap, title prefixing, `brand` + `specs` inclusion, and `category` exclusion
   - `DenseRanker` MaxP deduplication across multiple chunks of the same product + `best_passage()`
   - Backward-compatible loading of legacy `embeddings.npz` (without `passages`) and new chunked `.npz`
   - `build_embeddings_from_jsonl()` on `tmp_path` JSONL files
   - `ExactVectorIndex` (and FAISS ANN tests skipped cleanly via `pytest.importorskip("faiss")` if not installed)
   - `benchmark_queries.json` validity including the new `"khmer"` group
2. Run `pytest` and confirm all tests pass.
3. Add small visualization cells to `notebooks/03_ranking.ipynb` showing:
   - Before vs. after truncation coverage (% of products exceeding 256 tokens vs. chunk coverage)
   - Khmer tokenizer `[UNK]` audit
   - Exact vs. ANN recall/latency & index disk/memory footprint table.