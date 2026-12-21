Implement the Stage 3 (Information Retrieval Evaluation & Ranking) upgrades in `product_search_analysis/ranking/` while preserving full backward compatibility for existing rankers (`tfidf`, `bm25`, `dense`, `hybrid`), `Retriever`, `ShopBot`, `app.py`, and all existing tests in `test/test_search_ranking.py`.

## Context & Current Files
- `product_search_analysis/ranking/benchmark.py` — `is_relevant`, `precision_at`, `reciprocal_rank`, `ndcg_at`, `METRICS`, `run_benchmark`, `markdown_report`, CLI
- `product_search_analysis/ranking/benchmark_queries.json` — 28 test queries (`keyword`, `brand`, `natural_language`)
- `product_search_analysis/ranking/rankers.py` — `Ranker`, `TfidfRanker`, `BM25Ranker`, `top_scores`
- `product_search_analysis/ranking/hybrid.py` — `reciprocal_rank_fusion`, `HybridRanker`
- `product_search_analysis/ranking/retrieve.py` — `Retriever`, `register_method`, `available_methods`, `retrieve`
- `product_search_analysis/config.py` — `BM25_K1`, `BM25_B`, `RRF_K`, `HYBRID_METHODS`, `HYBRID_WEIGHTS`, `BENCHMARK_DIR`
- `test/test_search_ranking.py` and `notebooks/03_ranking.ipynb`

## Required Upgrades

### 1. Complete IR Evaluation Metrics (`ranking/benchmark.py`)
- Add pure, unit-tested metric functions:
  - `recall_at(relevant: list[bool | int], k: int, total_relevant: int) -> float` (`relevant_in_top_k / total_relevant`; `0.0` if `total_relevant == 0`).
  - `f1_at(relevant: list[bool | int], k: int, total_relevant: int) -> float` (harmonic mean of `P@k` and `R@k`; `0.0` if both are `0`).
  - `average_precision(relevant: list[bool | int], k: int, total_relevant: int) -> float` (`AP@k = (1 / min(k, total_relevant)) * sum(P@i * rel(i))` or standard `1 / total_relevant` when full-pool evaluated — document clearly and match slide formula `(1 / R) * sum_{i=1}^k P(i) * rel(i)`), averaged across queries as `MAP`.
  - Upgrade `ndcg_at(relevance, k, ideal)` to support **graded relevance (0–3)** using exponential gain `(2**r - 1) / math.log2(rank + 1)` normalized by graded `IDCG@k`, while remaining **100% backward-compatible** with existing binary calls `ndcg_at([True, False], k, total_relevant=2)` (note: for binary `0/1`, `2**1 - 1 == 1` and `2**0 - 1 == 0`, so it generalizes cleanly!).
- Report comprehensive metrics in `METRICS` and `run_benchmark()`:
  - `P@1`, `P@3`, `P@5`, `P@{k}`, `R@5`, `R@{k}`, `F1@{k}`, `MAP@{k}`, `MRR`, `nDCG@5`, `nDCG@{k}`, and `ms/query`.
  - Include a **multi-cutoff summary** (`k = 1, 3, 5, 10`) in the benchmark output JSON and Markdown report so precision/recall trade-offs across cutoffs are visible (including `k = 5` matching `config.RAG_TOP_K`).

### 2. Human Graded `qrels` Pooling, Loading & Inter-Annotator Agreement (`ranking/qrels.py` + `benchmark.py`)
- Create `product_search_analysis/ranking/qrels.py` with three clean capabilities (usable both as Python API and CLI `python -m product_search_analysis.ranking.qrels ...`):
  1. **Pooling (`pool`)**: Run available rankers (`tfidf`, `bm25`, `dense`, `hybrid`) on `benchmark_queries.json`, pool and deduplicate the top-10 candidates per query in **blinded/shuffled order** (hiding rank and method name), and export an annotation CSV/JSON (`data/benchmark/qrels_pool.csv`) containing `query`, `group`, `product_id`, `title`, `category`, `price`, `source`, `source_url`, `grade` (blank for annotator), and `notes`, plus a header/README rubric defining the 0–3 scale (`0=Not relevant`, `1=Somewhat relevant`, `2=Useful`, `3=Highly relevant`).
  2. **Loading (`load_qrels(path)`)**: Parse annotated CSV/JSON into `{query: {product_id: int_grade}}` (validating grades in `0..3`), and wire `--qrels <path>` into `benchmark.py` so evaluation uses human graded `qrels` when provided and falls back to the automatic `is_relevant()` heuristic otherwise.
  3. **Annotator Agreement (`agreement <file_a> <file_b>`)**: Compute exact agreement %, adjacent agreement (`|a - b| <= 1`), Cohen's kappa (unweighted and quadratic-weighted), and print borderline disagreement cases (`a != b`) for team resolution before locking `qrels`.

### 3. Statistical Significance & Before-vs-After Comparison (`ranking/benchmark.py`)
- Add pairwise method comparison (`paired_comparison(per_query, method_a, method_b, metric)`) using `scipy.stats` (already installed):
  - Report mean delta, query-level **Win / Tie / Loss** counts, paired t-test p-value, and Wilcoxon signed-rank p-value (handling all-zero diffs cleanly).
  - Include a concise pairwise significance table in `markdown_report()` (e.g., `bm25 vs tfidf`, `dense vs bm25`, `hybrid vs bm25`, `hybrid vs dense`) so non-significant score gaps are explicitly flagged.
- Add `--compare <baseline_benchmark.json>` CLI flag to `benchmark.py` to print a before-vs-after diff table per method and per query group (comparing a new run against a previous saved benchmark JSON).

### 4. Reproducible Hyperparameter Tuning (`ranking/tune.py`)
- Create `product_search_analysis/ranking/tune.py` (Python API + CLI) to systematically evaluate parameter grids without mutating `config.py`:
  - BM25 sweep over `k1` (e.g. `[0.5, 0.9, 1.2, 1.5, 2.0]`) × `b` (e.g. `[0.0, 0.3, 0.5, 0.75, 0.9, 1.0]`).
  - Hybrid RRF sweep over `RRF_K` (e.g. `[20, 40, 60, 100]`) and `weights` (e.g. `[[1, 1], [1, 1.5], [1, 2], [1.5, 1]]`).
  - Print the ranked leaderboard (`nDCG@10`, `MAP@10`, `P@5`, `R@5`) and delta + p-value vs. current `config.py` defaults.
- Optionally add a field-aware ranker (e.g., title-boosted BM25) registered via `register_method()` (keeping default `bm25` unchanged) so it can be benchmarked cleanly side by side.

## Constraints
- Keep all reusable Python/API code inside `product_search_analysis/ranking/`; do not break any existing function signatures (`ndcg_at`, `precision_at`, `reciprocal_rank`, `run_benchmark`, `retrieve`, etc.).
- Keep all existing tests in `test/` passing without weakening existing assertions.

## Verification & Notebook Updates
1. Add unit tests in `test/test_search_ranking.py` verifying:
   - Exact slide worked examples:
     - `P@3 = 2/3`, `R@3 = 1.0`, `F1@3 = 0.80` for `[True, True, False]` with `total_relevant = 2`
     - `AP = (1.0 + 2/3) / 2 = 0.8333...` for `[True, False, True]` with `total_relevant = 2`
     - Graded `DCG@3 = 5.43`, `IDCG@3 = 7.63`, `NDCG@3 = 0.71` for grades `[1, 3, 0]` vs. ideal `[3, 1, 0]`
   - Graded `qrels` loading, blinded pooling deduplication, and Cohen's kappa agreement computation
   - Pairwise significance / Win-Tie-Loss helper and `--compare` diff helper
   - BM25/Hybrid tuning helper on the tiny in-memory test index (offline, fast)
2. Run `pytest` and verify all tests pass.
3. Run `python -m product_search_analysis.ranking.benchmark` and `python -m product_search_analysis.ranking.tune --methods bm25` to verify end-to-end reports on the real 4,207-product index.
4. Update and re-execute `notebooks/03_ranking.ipynb` (keeping cells small and optimized) to add visualizations for:
   - Cutoff curves (`P@k`, `R@k`, `F1@k` for `k = 1..10`)
   - `MAP@10` vs. `nDCG@10` and pairwise Win/Tie/Loss + p-value summary
   - BM25 `(k1, b)` tuning heatmap