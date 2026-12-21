# Stage 2 upgrade comparison — 2026-12-20

The upgraded pipeline adds technical-token and Khmer support, brand/spec search,
correct phrase offsets and field isolation, sorted Boolean merges, and an offline
index builder. These functional improvements **do not improve overall lexical
ranking quality on the existing benchmark**: both methods have lower nDCG@10.

## Method

- Same 4,207 products from local JSONL exports, newest snapshot per product ID.
- Same 28 queries and approximate category/title-word relevance judgments.
- Baseline: unmodified implementation from commit `4503252`, copied before edits,
  indexed in sorted product-ID order from those exports. Its quality scores
  reproduce the pre-existing 2026-12-20 benchmark.
- After: `python -m product_search_analysis.search.index --from-jsonl`, then
  `python -m product_search_analysis.ranking.benchmark --methods tfidf bm25`.
- Default Snowball stemming; optional Khmer and WordNet libraries absent, so
  the documented fallback behavior was used. Category remains outside indexed text.
- Both measurements use Python 3.12.10, snowballstemmer 3.2.1, and NumPy 2.5.5.
- Timings are single-run averages after each method's warm-up. Background activity
  and timing noise make these unsuitable for speedup claims.

## Results

| Method | Version | P@5 | P@10 | MRR | nDCG@10 | ms/query |
|---|---|---:|---:|---:|---:|---:|
| TF-IDF | Before | 0.586 | 0.568 | 0.725 | 0.585 | 0.695 |
| TF-IDF | After | 0.579 | 0.575 | 0.630 | 0.569 | 2.466 |
| BM25 | Before | 0.764 | 0.736 | 0.884 | 0.758 | 1.872 |
| BM25 | After | 0.714 | 0.704 | 0.727 | 0.704 | 0.768 |

Vocabulary increased from **15,471 to 25,565** terms. The expanded index contains
946,023 retained term occurrences. Khmer occurs in 101 products' searchable fields.

Examples of BM25 nDCG@10 changes:

| Query | Before | After |
|---|---:|---:|
| bluetooth speaker | 0.78 | 0.84 |
| usb c fast charger | 0.83 | 0.86 |
| gaming monitor | 0.22 | 0.36 |
| gaming laptop | 0.72 | 0.58 |
| mini pc | 0.94 | 0.64 |
| graphics card | 0.25 | 0.00 |

Adding brand/spec fields changes term frequencies, document frequencies and
document lengths; technical-token normalization also changes matches. This combined
experiment does not isolate each change's contribution. For example, specifications
can mention graphics cards in products whose category is not relevant to the query.
Field weighting and manually judged queries are potential follow-up experiments;
ranker formulas and relevance rules were left unchanged in this task.

## Artifacts and verification

- [Baseline report](stage2_before/benchmark_2026-12-20_172354.md)
  and [baseline raw results](stage2_before/benchmark_2026-12-20_172354.json).
- [Upgraded report](benchmark_2026-12-20_172437.md)
  and [upgraded raw results](benchmark_2026-12-20_172437.json).
- [Executed Stage 2 notebook](../../notebooks/02_preprocessing_and_indexing.ipynb):
  13 code cells, six charts, normalization-mode vocabulary comparison, Khmer
  coverage, sorted-posting checks, and boundary/proximity diagnostics.
- Rebuilt `data/index/inverted_index.pkl` locally (ignored by Git).
- Full validation: `python -m pytest -q` — **157 passed**; `git diff --check` clean.
- Existing ranking/RAG tests remain part of the full pytest run. New tests cover
  compounds, decimals, Khmer fallback and optional-library integration, positional
  gaps, field boundaries, brand/specs, validation, proximity, sorted merges,
  shortest-first AND, offline snapshots, database construction and legacy loading.

The new phrase semantics require rebuilding older indexes; loading an old pickle
remains supported, but it cannot recover positions or fields never stored in it.
Khmer fallback preserves runs without dictionary segmentation. Lemma mode uses a
small irregular/plural fallback when WordNet is unavailable. These are documented
limitations, not full linguistic segmentation or lemmatization.
