# ShopBot — Product Search & Analysis

Collects consumer-electronics products, cleans them, and stores them in a PostgreSQL (Neon) database. The data is then exported to CSV and JSONL files so collaborators can use it without database access.

**Sources**

- **Amazon Reviews 2023** (McAuley Lab, via Hugging Face): laptops, smartphones, tablets, headphones, TVs
- **notebookcheck.net** (scraped review pages): the categories above plus smartwatches, wearables, audio, mini PCs, desktops, monitors, cameras, gaming handhelds and e-readers

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash (macOS/Linux: .venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env               # then fill in DATABASE_URL
```

| `.env` variable | Purpose |
|---|---|
| `DATABASE_URL` | Neon / PostgreSQL connection string |
| `PRODUCTS_PER_CATEGORY` | Max products to collect per category (default `150`) |
| `LOG_LEVEL` | Logging level (default `INFO`) |
| `LLM_PROVIDER` | RAG LLM backend: `auto` (default: OpenAI if key is set, else Ollama), `openai`, or `ollama` |
| `OPENAI_API_KEY` | OpenAI API key for RAG (`OPEN_AI_KEY` is also accepted); no Ollama needed when set |
| `OPENAI_MODEL` | OpenAI model name (default `gpt-4o-mini`) |
| `OPENAI_BASE_URL` | Optional OpenAI-compatible base URL (default `https://api.openai.com/v1`) |
| `OLLAMA_URL` | Local Ollama server URL (default `http://127.0.0.1:11434`) |
| `LLM_MODEL` | Ollama model name (default `qwen2.5:7b-instruct`) |

## Usage

```bash
# Collect: download → clean → save to the database
python -m product_search_analysis.collect --source amazon
python -m product_search_analysis.collect --source notebookcheck --per-category 50
python -m product_search_analysis.collect --source amazon_web --per-category 20   # live amazon.com scraping
python -m product_search_analysis.collect --source alibaba --per-category 20      # alibaba.com (needs Playwright)
python -m product_search_analysis.collect --source ptc_computer --per-category 500 # ptc-computer.com.kh
python -m product_search_analysis.collect --source angkor_meas --per-category 500  # angkormeas.com
python -m product_search_analysis.collect --source sunsimexco --per-category 500   # sunsimexco.com.kh
python -m product_search_analysis.collect --dry-run          # download + clean only, no DB writes

# Export the database to data/products_<date_time>.csv and .jsonl (new files every run)
python -m product_search_analysis.export
python -m product_search_analysis.export --source amazon_web # only one source

# Recalculate USD prices in the database after changing a rate in config.py (USD_PER_EUR, KHR_PER_USD)
python -m product_search_analysis.convert_prices --dry-run   # drop --dry-run to apply

# Run the tests
pytest
```

The `products` table is created automatically from [db/schema.sql](db/schema.sql) on the first collection run.

## Project layout

```
product_search_analysis/
├── config.py          settings, categories, source URLs
├── collect.py         pipeline entry point (fetch → clean → save)
├── cleaning.py        text normalization, validation, de-duplication
├── db.py              PostgreSQL connection and inserts
├── export.py          database → timestamped CSV/JSONL in data/
├── search/            tokenizer, inverted index, Boolean queries
├── ranking/           TF-IDF, BM25, PageRank/HITS link analysis, dense, hybrid + benchmark
├── rag/               question → retrieve → prompt → LLM (OpenAI / Ollama) → answer
├── api/               IR-only FastAPI backend (search, compare, RAG SSE chat, conversation history, analytics)
└── scraping/
    ├── amazon/        Amazon Reviews 2023 reader (amazon.py) + amazon.com scraper (amazon_scraping.py)
    └── notebookcheck/ crawler (polite, cached) + HTML parser
db/schema.sql          products table definition
data/                  exported datasets (see data/README.md)
notebooks/             step-by-step visualization notebooks (import from product_search_analysis/)
├── 01_data_collection.ipynb            sources, cleaning trace, catalog audit, price/quality charts
├── 02_preprocessing_and_indexing.ipynb tokenization, inverted index, Zipf/Heaps laws, Boolean AST
├── 03_ranking.ipynb                    TF-IDF/BM25/Dense/Hybrid, PCA space, RRF, benchmark charts
└── 04_rag.ipynb                        enrichment, prompt budget, latency & citation grounding
test/                  pytest tests (cleaning, scrapers, search, ranking)
app.py                 search web app: every method + RAG in the browser (streamlit run app.py)
frontend/              React + Vite + Tailwind UI (Chatbot + Recommended Products, History, Analysis)
run_search.py          try Boolean search (edit the settings, then run it)
run_ranking.py         try ranked retrieval: tfidf, bm25, bm25_pagerank, bm25_hits, dense, hybrid
run_rag.py             try the RAG chatbot (OpenAI via .env or local Ollama)
EVALUATION.md          benchmark results explained: method comparison, weak queries
```

## Notebooks (`notebooks/`)

Each pipeline stage has a dedicated visualization notebook divided into small, focused cells that import directly from `product_search_analysis/` (keeping all reusable Python API code inside the package):

| Notebook | Stage | Key Visualizations |
|---|---|---|
| [01_data_collection.ipynb](notebooks/01_data_collection.ipynb) | Data collection & cleaning | Source share, source × category coverage, metadata completeness heatmap, USD price & rating distributions |
| [02_preprocessing_and_indexing.ipynb](notebooks/02_preprocessing_and_indexing.ipynb) | Preprocessing, indexing & Boolean search | Stemming compression, doc-length distribution, top DF/TF terms, Zipf's Law, Heaps' Law, Boolean selectivity funnel |
| [03_ranking.ipynb](notebooks/03_ranking.ipynb) | Ranked retrieval & benchmark | BM25 saturation/IDF curves, 2D PCA embedding map, category similarity matrix, RRF fusion breakdown, benchmark quality vs. latency & per-query heatmap |
| [04_rag.ipynb](notebooks/04_rag.ipynb) | Retrieval-Augmented Generation | Enrichment coverage, prompt token budget scaling, retrieval context overlap, end-to-end latency breakdown, citation grounding matrix |

## Web App & IR API (`product_search_analysis/api/` + `frontend/`)

Full-stack IR-only web interface styled after the minimalist studio UI:
- **Assistant (`/`)**: Streaming RAG chatbot with ranked recommended products below each reply (inline specs + source links), selectable IR rankers (`Hybrid`, `BM25`, `Dense`, `TF-IDF`, `PageRank`), and persistent conversation history (create, switch, rename, delete).
- **Retrieval Analysis (`/analysis`)**: Live index & link-graph statistics, offline IR benchmark comparisons (`P@k`, `R@k`, `F1`, `MAP`, `MRR`, `nDCG@k`, query groups, paired significance), live IR query telemetry, and an interactive side-by-side method comparator with overlap matrix.

```bash
# Terminal 1 — Start the IR-only FastAPI backend (http://127.0.0.1:8000)
python -m product_search_analysis.api

# Terminal 2 — Start the React frontend (http://localhost:5173)
cd frontend
npm install
npm run dev
```

## Search app: `app.py`

A web page for the demo: type a query, pick a method in the sidebar, and see ranked products with
their image, price, score and a link to the source page.

```bash
python -m product_search_analysis.search.index              # once: the search index (needs DATABASE_URL)
python -m product_search_analysis.ranking.dense             # once: embeddings for Dense / Hybrid / RAG
python -m product_search_analysis.ranking.link_analysis     # once: link graph for BM25 + PageRank / BM25 + HITS
streamlit run app.py                                        # opens http://localhost:8501
```

| Method | What you see |
|---|---|
| Hybrid, BM25, TF-IDF + cosine, Dense | Top results best first, with score and search time |
| BM25 + PageRank, BM25 + HITS | Okapi BM25 blended with global PageRank or query-dependent HITS authority from the product link graph |
| Boolean (AND / OR / NOT) | Every match (not ranked) and the match count; invalid queries show the error |
| Compare all | Every available ranked method side by side, plus how many top results each pair shares |
| Ask ShopBot (RAG) | The LLM's answer as it is written, with `[1]`, `[2]` linking to the source pages, then the products it used. Uses OpenAI (`.env` key) or local Ollama — selectable in the sidebar |

Speed: the embedding model loads in the background when the app starts (importing PyTorch can
take ~45 s on Windows), so BM25 / TF-IDF / Boolean work straight away. When Ollama is selected in
Ask ShopBot, the local model loads into the GPU in the background so the first answer doesn't wait for it.

## Search and ranking

Searching works on an index built from the database. Build it once, and again after collecting new products:

```bash
python -m product_search_analysis.search.index      # -> data/index/inverted_index.pkl (git-ignored)
python -m product_search_analysis.search.index --from-jsonl  # offline alternative using local exports
```

### Stage 2 preprocessing and positional search

Lexical search indexes **title, brand, description, each feature and informative specs**.
Category is excluded from indexed text; it remains available for benchmark judgments.
`Old price`, `Price (as shown)` and empty specs are skipped. Dense embeddings retain
their existing title/description/features input.

- Technical forms such as `USB-A` / `usb a` / `usba` share one token. Decimals and
  units such as `15.6`, `3.5mm` and `802.11` remain intact. Other hyphenated tokens
  compact into a single token, e.g. `WH-1000XM5` becomes `wh1000xm5`.
- `tokenize(text, mode="stem")` supports `stem`, `lemma` and `none`. Lemma uses
  optional NLTK WordNet with an irregular/plural fallback and no automatic downloads.
  The default index and ranking pipeline use `stem`.
- Khmer uses optional [khmer-nltk](https://pypi.org/project/khmer-nltk/) (`pip install khmer-nltk`).
  Without it, the fallback preserves Khmer runs split at whitespace, zero-width
  spaces or punctuation; it does not segment unspaced sentences into dictionary words.
  Rebuild the index after changing tokenizer dependencies so queries and documents agree.
- `tokenize_with_positions("case for the phone")` yields `[("case", 0), ("phone", 3)]`.
  Thus `"case phone"` cannot match it. Removed stop words themselves are not verified:
  a phrase checks the retained terms and their offsets, not literal original text.
- Field position gaps and explicit boundaries prevent phrases from crossing fields,
  even with large proximity values. `"power bank"~2` allows up to **two extra positions
  in total**, in order, within one field; `~0` is an exact positional phrase.
- Boolean operations use sorted two-pointer merges and intersect the shortest
  lists first for AND chains. Unclosed quotes and malformed expressions raise `ValueError`.

`build_index_from_jsonl()` uses the newest local snapshot for each product ID and
requires no database connection. Rebuild existing indexes to apply these changes.
See [Stage 2 benchmark comparison](data/benchmark/stage2_comparison.md) and
[the executed notebook](notebooks/02_preprocessing_and_indexing.ipynb) for results.

### Boolean search: `run_search.py`

Exact matching with `AND`, `OR`, `NOT`, `"exact phrase"` and `( )`, e.g. `(speaker OR headphones) AND bluetooth NOT sony`.
Results are not ranked; they come in product-id order. Open [run_search.py](run_search.py), edit the settings at the top
and run it (VS Code ▶ or `python run_search.py`):

```python
QUERIES = ["bluetooth speaker", '"power bank" NOT case']
MAX_RESULTS = 10
REBUILD_INDEX = False   # True = rebuild the index from the database first
```

### Ranked retrieval: `run_ranking.py`

Results come best first, with a score. Queries are plain text. Open [run_ranking.py](run_ranking.py), edit the settings
and run it (VS Code ▶ or `python run_ranking.py`):

```python
QUERIES = ["bluetooth speaker", "wireless earbuds for running"]
METHOD = "bm25"         # "tfidf" | "bm25" | "bm25_pagerank" | "bm25_hits" | "dense" | "hybrid" | "compare"
MAX_RESULTS = 10
REBUILD_INDEX = False
```

| `METHOD` | What it does |
|---|---|
| `tfidf`, `bm25` | Ranked by matching words. |
| `bm25_pagerank`, `bm25_hits` | Okapi BM25 combined with link-analysis authority (global PageRank or query-dependent HITS). Needs the one-time link-graph setup below. |
| `dense`, `hybrid` | Ranked by meaning (sentence embeddings), so questions like "something to listen to music while running" work. `hybrid` fuses BM25 and dense. Needs the one-time setup below. |
| `compare` | Runs every available method side by side for each query. |

Example (`METHOD = "bm25"`):

```
Query: bluetooth speaker
  bm25:
    1.   7.5970  [speaker] ANCOON Speakers Bluetooth Wireless: 80W(Peak) Loud Speaker w  (no price)
    2.   7.3601  [computer-accessories] Speaker Razer Leviathan Mini Bluetooth Speaker - NASA Packag  ($44.00)
```

### Dense and hybrid setup (once)

```bash
pip install sentence-transformers                   # large: installs PyTorch
python -m product_search_analysis.ranking.dense     # -> data/index/embeddings.npz; first run downloads the model
python -m product_search_analysis.ranking.dense --from-jsonl   # same, from data/products_*.jsonl (no database)
```

Rebuild the embeddings whenever you rebuild the index, so both cover the same products.
Then rebuild the link graph too: it is made from the embeddings.

The model reads only the first 256 tokens of a text, and 40% of the products are longer, so
each product is split into overlapping passages (title, brand, description, features and specs;
never the category, which the benchmark uses as its answer key). A product scores as its best
passage (MaxP), and `dense` / `hybrid` results include that passage as `matched_passage`.
Embeddings built before passages existed still load and work as before.

**Other models (Khmer).** all-MiniLM-L6-v2 reads only English: Khmer text becomes `[UNK]`
tokens. Pick a multilingual preset in `.env`, then rebuild the embeddings and the link graph:

```bash
DENSE_MODEL_PROFILE=e5-multilingual   # intfloat/multilingual-e5-small; or bge-m3 (large, slow on CPU)
```

`dense.check_tokenizer_coverage(model, texts)` shows a model's `[UNK]` rate on any texts, and
the benchmark's `khmer` query group measures the effect.

**Approximate search (optional).** `DENSE_VECTOR_INDEX=hnsw` or `ivf` in `.env` searches the
vectors with FAISS (`pip install faiss-cpu`) instead of comparing the query with every vector.
`ann.benchmark_ann()` reports recall against exact search, build time, query time and memory;
`dense.dense_index_stats()` reports the index's size and the model's parameter count.

### Link analysis setup (once)

```bash
python -m product_search_analysis.ranking.link_analysis   # -> data/index/link_graph.json
```

Builds and saves two directed product graphs into `data/index/link_graph.json`:

- **`notebookcheck`** — real review-to-review hyperlink graph parsed from cached HTML pages in `data/raw/notebookcheck/`.
- **`catalog`** — k-NN cosine-similarity graph built from `data/index/embeddings.npz` covering all products in the catalog.

These graphs power two ranked retrieval methods (no `sentence-transformers` needed at query time):

- **`bm25_pagerank`** — blends normalized Okapi BM25 scores with precomputed global PageRank scores.
- **`bm25_hits`** — expands the top BM25 root set with in/out-neighbors and blends normalized BM25 scores with query-dependent HITS authority scores.

### Command line and benchmark

```bash
# one query, one method
python -m product_search_analysis.ranking.retrieve "bluetooth speaker" --method bm25 --top-k 5

# score every method on the 38 test queries in product_search_analysis/ranking/benchmark_queries.json
python -m product_search_analysis.ranking.benchmark                      # all methods (needs dense)
python -m product_search_analysis.ranking.benchmark --methods tfidf bm25
```

The benchmark prints P@5, P@10, Recall@10, F1@10, MAP@10, MRR and nDCG@10 per method (0 to 1, higher is better)
and saves the report to
`data/benchmark/benchmark_<date_time>.md` and `.json`. Relevance is judged automatically from each product's
category (plus required title words for some queries), so use the numbers to compare methods, not as exact quality.
Recall@10 is low for every method by design: most categories hold 100+ products, and only 10 fit in the top 10.
To add a test query, add an entry to `benchmark_queries.json`.
[EVALUATION.md](EVALUATION.md) discusses the results: TF-IDF vs BM25, the weak queries and why they fail.

## RAG chatbot: `run_rag.py`

Answers shopping questions in plain language from our products: it retrieves the top products
(`hybrid` by default), gives their details to an LLM, and the LLM answers citing them as `[1]`, `[2]`.

Two LLM backends are supported:

1. **OpenAI API via `.env` (no Ollama needed)** — add `OPENAI_API_KEY` (or `OPEN_AI_KEY`) to `.env`:
   ```env
   OPENAI_API_KEY=sk-...
   # optional:
   OPENAI_MODEL=gpt-4o-mini
   ```
2. **Local Ollama** — free and offline on your GPU through [Ollama](https://ollama.com):
   ```bash
   ollama pull qwen2.5:7b-instruct      # once, ~4.7 GB (fits an 8 GB GPU); the Ollama app must be running
   ```

By default (`LLM_PROVIDER=auto`), ShopBot uses **OpenAI** whenever `OPENAI_API_KEY` / `OPEN_AI_KEY` is set in `.env`, and **Ollama** otherwise. You can also force either backend with `LLM_PROVIDER=openai` / `LLM_PROVIDER=ollama` in `.env`, `PROVIDER` at the top of `run_rag.py`, `ShopBot(provider="openai" | "ollama")`, or the **LLM provider** picker in `app.py`.

```bash
python run_rag.py                    # edit QUESTIONS / METHOD / TOP_K / PROVIDER / MODEL at the top first
```

```
You: which phone has the best camera?
ShopBot: [5] Motorola Moto G Plus (5th Generation) ... has a 12 MP camera, which is the highest
resolution among the listed options. ... [5] $61.74
  time: search 0.01s | first word 0.06s | full answer 2.50s
```

Product details come from the exported `data/products_*.jsonl`, so re-export after collecting new products.
From code: `ShopBot().answer(question)` or `ShopBot().stream(question)`; see [rag/__init__.py](product_search_analysis/rag/__init__.py).
Settings (model, number of products, answer length) are in the RAG section of [config.py](product_search_analysis/config.py).

See [data/README.md](data/README.md) for the export's column definitions and [BUILD_GUIDE.md](BUILD_GUIDE.md) for a step-by-step build walkthrough.

## Data & license notes

- Amazon Reviews 2023 is licensed for **research use only**. Keep this repo private and don't redistribute the data.
- The notebookcheck crawler waits 2 seconds between requests and identifies itself with a research user agent. Downloaded pages are cached in `data/raw/`, which is git-ignored.
