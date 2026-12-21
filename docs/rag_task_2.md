Implement the RAG pipeline & evaluation upgrades (Person B's scope) in `product_search_analysis/rag/` while keeping `ShopBot`, `Answer`, `build_messages`, `create_llm`, `app.py`, and all existing tests 100% backward-compatible. Do NOT modify `product_search_analysis/ranking/dense.py` or `ranking/ann.py` (owned by Person A).

## Context & Current Files
- `product_search_analysis/rag/bot.py` — `ShopBot`, `Answer`, `NO_RESULTS`
- `product_search_analysis/rag/prompt.py` — `SYSTEM_PROMPT`, `format_product`, `format_context`, `build_messages`
- `product_search_analysis/rag/details.py` — `export_files`, `load_details`
- `product_search_analysis/rag/llm.py` — `OpenAILLM`, `OllamaLLM`, `create_llm`, `LLMError`
- `product_search_analysis/config.py` — `# --- RAG: answer questions with an LLM (rag/) ---` section only
- `test/test_rag.py` and `notebooks/04_rag.ipynb`

## Shared Contract with Person A
- Retrieved product dicts may optionally contain `matched_passage` (`str`) and `dense_score` (`float`) once Person A's branch merges. Always access them via `.get(...)` with clean fallbacks so your code works independently right now.

## Required Upgrades

### 1. Off-Topic Confidence Gating (`rag/bot.py`, `config.py`)
- Currently `DenseRanker` / `HybridRanker` always return `top_k=5` products even for off-topic queries (`"buy a car"`, `"how to cook fried rice"`), so `ShopBot`'s `if not products:` guard never fires and wastes an LLM call on irrelevant items.
- Add `RAG_MIN_DENSE_SCORE = 0.30` in `config.py` (configurable via `ShopBot(..., min_score=...)`, set `None` to disable).
- In `ShopBot.find_products(question)`:
  - When the active method is `"dense"` (uses `hit["score"]`) or `"hybrid"` (checks `hit.get("dense_score")`, or queries `self.retriever.ranker("dense")` safely if available, skipping gracefully for fake retrievers in unit tests), filter out candidates below `min_score`.
  - If no candidate passes the confidence gate, return `[]` so `ShopBot.answer()` and `ShopBot.stream()` immediately return `NO_RESULTS` without calling the LLM.

### 2. Query-Aware Spec Selection & Matched-Passage Context (`rag/prompt.py`)
- Currently 46.8% of descriptions are cut at 300 chars and 45.2% of products drop specs past the first 8 dictionary keys regardless of the user's question.
- Upgrade `format_product(number, product, question: str | None = None)` and `format_context(products, question: str | None = None)` (keeping `question=None` default so all existing calls/tests work unchanged):
  - When `question` is provided, score each `(spec_key, spec_val)` pair by token overlap with `question` (plus domain keyword hints like `battery`/`mah`, `camera`/`mp`, `screen`/`display`/`hz`, `ram`/`storage`/`cpu`, `watt`/`charging`) so the top `RAG_MAX_SPECS` kept in the prompt are the **most relevant specs** for the question, preserving original order on ties.
  - If `product.get("matched_passage")` is present (from Person A's chunked dense retrieval), format it alongside/instead of blindly cutting the first `RAG_MAX_DESCRIPTION_CHARS` of `description`.

### 3. Structured Price / Brand Constraint Extraction & Filtering (`rag/filters.py`, `rag/bot.py`)
- Create `product_search_analysis/rag/filters.py` with pure, unit-tested functions:
  - `parse_constraints(question: str) -> dict` extracting explicit numeric price constraints (`under $500`, `below 100`, `less than $200`, `over $300`, `between $100 and $300`, `budget` / `cheap` soft hint) and optional explicit known brand mentions.
  - `apply_constraints(products: list[dict], constraints: dict) -> list[dict]` filtering candidates that violate hard price bounds (while keeping fallback behavior if strict filtering would empty all results, tagging a note or keeping unpriced items only as fallback).
- Wire into `ShopBot.find_products()`: when hard constraints are detected, over-fetch candidates (`top_k * 4`), apply constraints, and keep the top `top_k`.

### 4. Multi-Turn Conversation Support (`rag/bot.py`, `rag/prompt.py`)
- Add optional `history: list[dict] | None = None` (`[{"role": "user"|"assistant", "content": "..."}]`) to `ShopBot.answer()` and `ShopBot.stream()` (default `None` so all existing callers stay unchanged).
- Add a clean helper `contextualize_query(question: str, history: list[dict] | None) -> str` that combines short follow-up questions (e.g., `"which one is cheaper?"`, `"what about battery?"`) with the previous user topic for retrieval, and passes the last 2–4 conversation turns into `build_messages()`.

### 5. Automated RAG Evaluation Suite (`rag/evaluate.py`)
- Create `product_search_analysis/rag/evaluate.py` (Python API + CLI `python -m product_search_analysis.rag.evaluate`) that evaluates a list of test cases (including in-domain shopping questions, price-constrained questions, and off-topic abstention questions):
  - **Citation validity**: all `[n]` references are within `1..len(products)` and at least 1 citation is present for answered questions.
  - **Price grounding**: every `$X` price mentioned in the answer matches a retrieved product's price (within `$1` rounding tolerance).
  - **Rule compliance**: answer word count `<= 150` words and at most 3 products recommended.
  - **Abstention accuracy**: off-topic questions correctly trigger `NO_RESULTS` (or honest refusal) without hallucinating products.
  - **Latency metrics**: mean & p95 `retrieval`, `first_token`, and `total` seconds.
- Support both live LLM runs and deterministic offline testing (injectable fake LLM).

## Constraints
- Keep `product_search_analysis/ranking/dense.py` and `ranking/ann.py` untouched (Person A owns them).
- Keep all existing tests in `test/` passing without weakening existing assertions.

## Verification
1. Expand `test/test_rag.py` with fast offline unit tests covering:
   - Confidence gating (`min_score` rejects low-scoring off-topic hits and skips LLM; passes strong hits)
   - Query-aware spec ranking (e.g., `"big battery"` pulls `"Battery": "6000mAh"` from spec #12 into the top `RAG_MAX_SPECS`) and `matched_passage` preference
   - `parse_constraints()` & `apply_constraints()` for `under $X`, `over $X`, `between $X and $Y`
   - Multi-turn `contextualize_query()` + `ShopBot.answer(..., history=...)`
   - `rag/evaluate.py` citation validity, price-grounding verifier, word-count check, and off-topic abstention score
2. Run `pytest` and verify all tests pass.
3. Update and re-execute `notebooks/04_rag.ipynb` (keeping cells small and optimized) to visualize:
   - Confidence-gating score distribution (in-domain vs. off-topic queries)
   - Query-aware spec selection before vs. after example
   - RAG evaluation scorecard (citation validity, price grounding, abstention accuracy, latency breakdown).