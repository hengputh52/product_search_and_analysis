"""IR-only FastAPI application for ShopBot Assistant & Retrieval Analysis.

Endpoints (all under /api/v1):
  - GET  /health
  - GET/POST /conversations, GET/PATCH/DELETE /conversations/{id}
  - POST /search, POST /search/compare
  - POST /chat, POST /chat/stream (SSE)
  - GET  /analytics
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import gc
import importlib.util
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Iterator

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from product_search_analysis.api.analytics import IRAnalyticsService
from product_search_analysis.api.schemas import (
    ChatHistoryTurn,
    ChatRequest,
    ChatResponse,
    CompareMethodRun,
    CompareRequest,
    CompareResponse,
    ConversationCreateRequest,
    ConversationDetail,
    ConversationSummary,
    ConversationUpdateRequest,
    HealthResponse,
    ProductResult,
    SearchRequest,
    SearchResponse,
)
from product_search_analysis.api.store import APIStore, auto_title_from_query
from product_search_analysis.config import (
    API_DB_PATH,
    BENCHMARK_DIR,
    CORS_ORIGINS,
    CORS_ORIGIN_REGEX,
    EMBEDDINGS_FILE,
    INDEX_FILE,
    IR_DENSE,
    LINK_GRAPH_FILE,
    LLM_MODEL,
    OPENAI_MODEL,
)
from product_search_analysis.rag.bot import NO_RESULTS
from product_search_analysis.rag.details import load_details
from product_search_analysis.rag.filters import (
    apply_constraints,
    has_hard_constraints,
    parse_constraints,
)
from product_search_analysis.rag.guardrails import (
    ScopeCheck,
    align_products_with_answer,
    check_query_intent,
    filter_and_gate_products,
    localize_scope_check,
    verify_answer,
)
from product_search_analysis.rag.khmer import (
    KHMER_NO_RESULTS,
    has_khmer,
    translate_khmer_query,
)
from product_search_analysis.rag.llm import LLMError, create_llm, has_openai_api_key, resolve_provider
from product_search_analysis.rag.prompt import build_messages
from product_search_analysis.ranking.dense import has_dense_backend
from product_search_analysis.ranking.retrieve import Retriever, available_methods as registered_methods
from product_search_analysis.search.boolean import search_boolean
from product_search_analysis.search.index import load_index
from product_search_analysis.search.spelling import (
    SpellCorrector,
    correct_query,
    format_spelling_notice,
)

log = logging.getLogger(__name__)

_NEEDS_DENSE = {"dense", "hybrid"}
_NEEDS_LINK_GRAPH = {"bm25_pagerank", "bm25_hits"}
_SKIPPED_SPECS = {"price (as shown)", "old price"}
_FOLLOWUP_HINTS = re.compile(
    r"("
    r"\b(it|its|them|they|their|those|these|one|ones|first|second|third|cheapest|cheaper|"
    r"more\s+expensive|better|best\s+one|which\s+one|compare|comparison|difference|versus|vs|"
    r"another|other\s+options|more\s+options|alternatives?)\b|"
    r"^\s*(what\s+about|how\s+about|and\s+under|under\s+\$?\d+|with\s+longer|with\s+better)"
    r")",
    re.IGNORECASE,
)


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clean_specs(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    cleaned = {
        str(k): v
        for k, v in raw.items()
        if str(k).strip().lower() not in _SKIPPED_SPECS and v not in (None, "", [], {})
    }
    return cleaned or None


def _build_grounded_fallback(query: str, products: list[dict[str, Any]]) -> str:
    """Deterministic, strictly grounded summary when the external LLM is unavailable."""
    is_khmer = has_khmer(query)
    if not products:
        return KHMER_NO_RESULTS if is_khmer else NO_RESULTS
    opening = (
        f'ផ្អែកតាមបញ្ជីផលិតផល ilectronic សម្រាប់សំណួររបស់អ្នក ("{query}") ខាងក្រោមនេះជាជម្រើសដែលសមស្របបំផុត៖'
        if is_khmer
        else f'Based on the ilectronic catalog for your question ("{query}"), here are the most relevant options to consider:'
    )
    lines = [opening, ""]
    for idx, product in enumerate(products[:5], start=1):
        title = product.get("title") or product.get("product_id") or "Untitled product"
        price = product.get("price")
        price_str = f"**${price:,.2f}**" if isinstance(price, (int, float)) else "price not listed"
        brand = product.get("brand")
        rating = product.get("rating")
        meta_parts = [p for p in [brand, product.get("category")] if p]
        meta = f" ({' · '.join(meta_parts)})" if meta_parts else ""
        rating_str = f" · rated {rating:.1f}/5" if isinstance(rating, (int, float)) else ""
        desc = " ".join(str(product.get("description") or "").split())
        snippet = ""
        if desc:
            snippet = f" — {desc[:120].rsplit(' ', 1)[0]}…" if len(desc) > 120 else f" — {desc}"
        lines.append(f"- [{idx}] **{title}**{meta} — {price_str}{rating_str}{snippet}")
    lines.append("")
    lines.append(
        "សូមប្រៀបធៀបលក្ខណៈបច្ចេកទេស ម៉ាក និងតម្លៃ ដើម្បីជ្រើសរើសផលិតផលដែលសមស្របបំផុតសម្រាប់អ្នក។"
        if is_khmer
        else "Compare their specifications, brand, and price to pick the best fit for your needs."
    )
    return "\n".join(lines)


def _expand_followup_query(
    query: str,
    history: list[ChatHistoryTurn],
    *,
    translate_fn: Callable[[str], str] | None = None,
) -> str:
    """Augment explicit follow-up questions with the latest prior user query for retrieval.

    Only expands when the current message actually references the prior turn (e.g.
    "which one is cheapest?", "compare them", "under $100") so switching to a new
    topic or an off-topic message never inherits unrelated products from history.
    """
    cleaned = (query or "").strip()
    if not history or not _FOLLOWUP_HINTS.search(cleaned):
        return cleaned
    for turn in reversed(history):
        if turn.role == "user" and turn.content.strip():
            prev = turn.content.strip()
            if translate_fn is not None and has_khmer(prev):
                prev = translate_fn(prev)
            if prev.lower() != cleaned.lower():
                return f"{prev} {cleaned}"
            break
    return cleaned


def _build_chat_messages(
    query: str,
    products: list[dict[str, Any]],
    history: list[ChatHistoryTurn],
    *,
    spec_query: str | None = None,
) -> list[dict[str, str]]:
    trimmed_history = [
        {"role": turn.role, "content": " ".join((turn.content or "").split())[:500]}
        for turn in history[-4:]
        if (turn.content or "").strip()
    ]
    return build_messages(query, products, history=trimmed_history or None, spec_query=spec_query)


class IREngine:
    """Coordinates index, rankers, product details, and LLM streaming."""

    def __init__(
        self,
        *,
        retriever: Retriever | None = None,
        details: dict[str, dict[str, Any]] | None = None,
        llm_factory: Callable[[str | None], Any] | None = None,
        embeddings_file: Path = EMBEDDINGS_FILE,
        link_graph_file: Path = LINK_GRAPH_FILE,
        warm_dense_on_startup: bool = True,
    ):
        self._retriever = retriever
        self._details = details
        self._llm_factory = llm_factory or (lambda provider: create_llm(provider=provider))
        self._embeddings_file = Path(embeddings_file)
        self._link_graph_file = Path(link_graph_file)
        self._warm_dense_on_startup = warm_dense_on_startup
        self._dense_thread: threading.Thread | None = None
        self._dense_lock = threading.Lock()
        self._llms: dict[str, Any] = {}

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(load_index())
        return self._retriever

    @property
    def details(self) -> dict[str, dict[str, Any]]:
        if self._details is None:
            raw = load_details()
            # Compact details in RAM: avoid duplicating title/brand/price/specs already in index.docs
            # and clip long descriptions to keep memory well inside 512 MB containers.
            compact: dict[str, dict[str, Any]] = {}
            for pid, item in raw.items():
                entry: dict[str, Any] = {}
                if item.get("image_url"):
                    entry["image_url"] = item["image_url"]
                desc = item.get("description")
                if isinstance(desc, str) and desc.strip():
                    clean_desc = " ".join(desc.split())
                    entry["description"] = clean_desc[:600] + ("…" if len(clean_desc) > 600 else "")
                feats = item.get("features")
                if isinstance(feats, list) and feats:
                    entry["features"] = [str(f)[:160] for f in feats[:8] if f]
                compact[pid] = entry
            del raw
            self._details = compact
            gc.collect()
        return self._details

    def dense_ready(self) -> bool:
        if self._retriever is not None and "dense" in self._retriever._rankers:
            return True
        if not IR_DENSE:
            return False
        return self._embeddings_file.exists() and has_dense_backend()

    def link_graph_ready(self) -> bool:
        if self._retriever is not None and (
            "bm25_pagerank" in self._retriever._rankers or "bm25_hits" in self._retriever._rankers
        ):
            return True
        return self._link_graph_file.exists()

    def dense_loading(self) -> bool:
        return bool(self._dense_thread is not None and self._dense_thread.is_alive())

    def available_ranked_methods(self) -> list[str]:
        has_dense = self.dense_ready()
        has_lg = self.link_graph_ready()
        return [
            m
            for m in registered_methods()
            if (m not in _NEEDS_DENSE or has_dense)
            and (m not in _NEEDS_LINK_GRAPH or has_lg)
        ]

    def default_method(self) -> str:
        methods = self.available_ranked_methods()
        if "hybrid" in methods:
            return "hybrid"
        if "bm25" in methods:
            return "bm25"
        return methods[0] if methods else "bm25"

    def startup(self) -> None:
        # Load index, details, spell vocabulary, and fast lexical rankers immediately (< 1s).
        ret = self.retriever
        _ = self.details
        SpellCorrector.from_index(ret.index)
        for method in ("tfidf", "bm25"):
            try:
                ret.ranker(method)
            except Exception as exc:
                log.warning("Could not warm up %s ranker: %s", method, exc)
        if self.link_graph_ready():
            try:
                ret.ranker("bm25_pagerank")
            except Exception as exc:
                log.warning("Could not warm up bm25_pagerank: %s", exc)
        if self._warm_dense_on_startup and self.dense_ready():
            self._start_dense_warmup()
        elif IR_DENSE and self._embeddings_file.exists() and not has_dense_backend():
            log.warning(
                "Embeddings exist at %s, but neither 'fastembed' nor 'sentence_transformers' is installed. "
                "Dense and Hybrid will be disabled. Install fastembed or run with your project .venv.",
                self._embeddings_file,
            )
        gc.collect()

    def _start_dense_warmup(self) -> None:
        with self._dense_lock:
            if "dense" in self.retriever._rankers:
                return
            if self._dense_thread is not None and self._dense_thread.is_alive():
                return

            def _load() -> None:
                try:
                    self.retriever.ranker("dense")
                    self.retriever.ranker("hybrid")
                    gc.collect()
                    log.info("Dense and Hybrid rankers warmed up.")
                except Exception as exc:
                    log.warning("Background dense ranker warm-up failed: %s", exc)

            self._dense_thread = threading.Thread(target=_load, daemon=True, name="dense-warmup")
            self._dense_thread.start()

    def _ensure_method_ready(self, method: str) -> None:
        if method == "boolean":
            return
        if method not in registered_methods():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown retrieval method '{method}'. Available: {', '.join([*self.available_ranked_methods(), 'boolean'])}",
            )
        if method in _NEEDS_DENSE:
            if not self.dense_ready():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Dense embeddings are not built yet. Use 'bm25' or 'tfidf' instead.",
                )
            if self._dense_thread is not None and self._dense_thread.is_alive():
                self._dense_thread.join()
        if method in _NEEDS_LINK_GRAPH and not self.link_graph_ready():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Link graph is not built yet. Run product_search_analysis.ranking.link_analysis first.",
            )

    def enrich_product(self, hit: dict[str, Any]) -> dict[str, Any]:
        pid = str(hit.get("product_id") or "")
        detail = self.details.get(pid, {})
        merged = {**detail, **hit}
        features_raw = merged.get("features")
        features = [str(f) for f in features_raw if f] if isinstance(features_raw, list) else None
        score_raw = merged.get("score")
        score = round(float(score_raw), 6) if isinstance(score_raw, (int, float)) else None
        return {
            "rank": merged.get("rank"),
            "score": score,
            "product_id": pid,
            "title": merged.get("title"),
            "brand": merged.get("brand"),
            "category": merged.get("category"),
            "price": _to_float(merged.get("price")),
            "rating": _to_float(merged.get("rating")),
            "source": merged.get("source"),
            "source_url": merged.get("source_url"),
            "image_url": merged.get("image_url"),
            "description": merged.get("description"),
            "features": features,
            "specs": _clean_specs(merged.get("specs")),
        }

    def search(
        self,
        query: str,
        *,
        method: str | None = None,
        top_k: int = 10,
        category: str | None = None,
        max_price: float | None = None,
    ) -> tuple[str, list[dict[str, Any]], int, float]:
        chosen_method = (method or self.default_method()).strip().lower()
        self._ensure_method_ready(chosen_method)
        cat_filter = (category or "").strip().lower() or None

        start = time.perf_counter()
        if chosen_method == "boolean":
            try:
                raw_hits = search_boolean(query, self.retriever.index)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid Boolean query: {exc}",
                ) from exc
            filtered = []
            for hit in raw_hits:
                if cat_filter and str(hit.get("category") or "").lower() != cat_filter:
                    continue
                price_val = _to_float(hit.get("price"))
                if max_price is not None and (price_val is None or price_val > max_price):
                    continue
                filtered.append(hit)
            total = len(filtered)
            enriched = [
                self.enrich_product({**hit, "rank": idx, "score": None})
                for idx, hit in enumerate(filtered[:top_k], start=1)
            ]
        else:
            fetch_k = min(max(top_k * 5, 50), 200) if (cat_filter or max_price is not None) else top_k
            raw_hits = self.retriever.retrieve(query, chosen_method, fetch_k)
            filtered = []
            for hit in raw_hits:
                if cat_filter and str(hit.get("category") or "").lower() != cat_filter:
                    continue
                price_val = _to_float(hit.get("price"))
                if max_price is not None and (price_val is None or price_val > max_price):
                    continue
                filtered.append(hit)
            total = len(filtered)
            enriched = [
                self.enrich_product({**hit, "rank": idx})
                for idx, hit in enumerate(filtered[:top_k], start=1)
            ]
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return chosen_method, enriched, total, latency_ms

    def get_llm(self, provider: str | None = None):
        chosen = resolve_provider(provider)
        if chosen not in self._llms:
            self._llms[chosen] = self._llm_factory(chosen)
        return self._llms[chosen]

    def llm_info(self) -> tuple[str, str, bool]:
        provider = resolve_provider()
        if provider == "openai":
            return "openai", OPENAI_MODEL, has_openai_api_key()
        return "ollama", LLM_MODEL, True


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    *,
    db_path: Path | str = API_DB_PATH,
    retriever: Retriever | None = None,
    details: dict[str, dict[str, Any]] | None = None,
    llm_factory: Callable[[str | None], Any] | None = None,
    index_file: Path = INDEX_FILE,
    embeddings_file: Path = EMBEDDINGS_FILE,
    link_graph_file: Path = LINK_GRAPH_FILE,
    benchmark_dir: Path = BENCHMARK_DIR,
    warm_dense_on_startup: bool = True,
) -> FastAPI:
    engine = IREngine(
        retriever=retriever,
        details=details,
        llm_factory=llm_factory,
        embeddings_file=embeddings_file,
        link_graph_file=link_graph_file,
        warm_dense_on_startup=warm_dense_on_startup,
    )
    analytics_service = IRAnalyticsService(
        index_file=index_file,
        embeddings_file=embeddings_file,
        link_graph_file=link_graph_file,
        benchmark_dir=benchmark_dir,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.store = APIStore(db_path)
        application.state.engine = engine
        application.state.analytics = analytics_service
        engine.startup()
        try:
            yield
        finally:
            application.state.store.close()

    application = FastAPI(
        title="ShopBot IR API",
        description="Information Retrieval Search, RAG Assistant, Conversation History & Analytics API (IR-only).",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_origin_regex=CORS_ORIGIN_REGEX,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---------- Health ----------

    @application.get("/api/v1/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        eng: IREngine = request.app.state.engine
        idx = eng.retriever.index
        llm_provider, llm_model, llm_configured = eng.llm_info()
        return HealthResponse(
            status="ok",
            index_loaded=True,
            total_products=len(idx.docs),
            unique_terms=len(idx.postings),
            dense_ready=eng.dense_ready(),
            dense_loading=eng.dense_loading(),
            link_graph_ready=eng.link_graph_ready(),
            available_methods=[*eng.available_ranked_methods(), "boolean"],
            default_method=eng.default_method(),
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_configured=llm_configured,
        )

    # ---------- Conversations ----------

    @application.get("/api/v1/conversations", response_model=list[ConversationSummary], tags=["conversations"])
    def list_conversations(
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[ConversationSummary]:
        store: APIStore = request.app.state.store
        return [ConversationSummary(**item) for item in store.list_conversations(limit=limit)]

    @application.post(
        "/api/v1/conversations",
        response_model=ConversationSummary,
        status_code=status.HTTP_201_CREATED,
        tags=["conversations"],
    )
    def create_conversation(
        payload: ConversationCreateRequest,
        request: Request,
    ) -> ConversationSummary:
        store: APIStore = request.app.state.store
        eng: IREngine = request.app.state.engine
        method = payload.method if payload.method in eng.available_ranked_methods() else eng.default_method()
        created = store.create_conversation(title=payload.title, method=method)
        return ConversationSummary(**created)

    @application.get(
        "/api/v1/conversations/{conversation_id}",
        response_model=ConversationDetail,
        tags=["conversations"],
    )
    def get_conversation(
        conversation_id: str,
        request: Request,
    ) -> ConversationDetail:
        store: APIStore = request.app.state.store
        conv = store.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
        return ConversationDetail(**conv)

    @application.patch(
        "/api/v1/conversations/{conversation_id}",
        response_model=ConversationSummary,
        tags=["conversations"],
    )
    def rename_conversation(
        conversation_id: str,
        payload: ConversationUpdateRequest,
        request: Request,
    ) -> ConversationSummary:
        store: APIStore = request.app.state.store
        try:
            updated = store.update_conversation_title(conversation_id, payload.title)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
        return ConversationSummary(**updated)

    @application.delete(
        "/api/v1/conversations/{conversation_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["conversations"],
    )
    def delete_conversation(
        conversation_id: str,
        request: Request,
    ) -> None:
        store: APIStore = request.app.state.store
        if not store.delete_conversation(conversation_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

    # ---------- Search & Compare ----------

    @application.post("/api/v1/search", response_model=SearchResponse, tags=["search"])
    def search_products(
        payload: SearchRequest,
        request: Request,
    ) -> SearchResponse:
        eng: IREngine = request.app.state.engine
        store: APIStore = request.app.state.store
        method, results, total, latency_ms = eng.search(
            payload.query,
            method=payload.method,
            top_k=payload.top_k,
            category=payload.category,
            max_price=payload.max_price,
        )
        store.log_ir_query(
            query=payload.query,
            endpoint="search",
            method=method,
            result_count=len(results),
            latency_ms=latency_ms,
        )
        return SearchResponse(
            query=payload.query,
            method=method,
            total=total,
            latency_ms=latency_ms,
            results=[ProductResult(**r) for r in results],
        )

    @application.post("/api/v1/search/compare", response_model=CompareResponse, tags=["search"])
    def compare_methods(
        payload: CompareRequest,
        request: Request,
    ) -> CompareResponse:
        eng: IREngine = request.app.state.engine
        store: APIStore = request.app.state.store
        methods = payload.methods or eng.available_ranked_methods()
        methods = list(dict.fromkeys(m.strip().lower() for m in methods if m.strip()))
        if not methods:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Select at least one method.")

        total_start = time.perf_counter()
        runs: dict[str, CompareMethodRun] = {}
        id_sets: dict[str, set[str]] = {}
        for m in methods:
            if m == "boolean":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Method comparison supports ranked retrieval methods only.",
                )
            chosen_m, results, _, ms = eng.search(payload.query, method=m, top_k=payload.top_k)
            runs[chosen_m] = CompareMethodRun(
                method=chosen_m,
                latency_ms=ms,
                results=[ProductResult(**r) for r in results],
            )
            id_sets[chosen_m] = {r["product_id"] for r in results}

        overlap = {
            a: {b: len(id_sets[a] & id_sets[b]) for b in methods}
            for a in methods
        }
        total_ms = round((time.perf_counter() - total_start) * 1000, 2)
        store.log_ir_query(
            query=payload.query,
            endpoint="compare",
            method="+".join(methods),
            result_count=max((len(v) for v in id_sets.values()), default=0),
            latency_ms=total_ms,
        )
        return CompareResponse(
            query=payload.query,
            top_k=payload.top_k,
            methods=methods,
            runs=runs,
            overlap_matrix=overlap,
            total_latency_ms=total_ms,
        )

    # ---------- Chat (RAG Assistant + Recommended Products) ----------

    def _resolve_chat_conversation(
        store: APIStore,
        conversation_id: str | None,
        query: str,
        method: str,
    ) -> str:
        if conversation_id:
            if not store.conversation_exists(conversation_id):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
            return conversation_id
        created = store.create_conversation(title=auto_title_from_query(query), method=method)
        return str(created["id"])

    def _prepare_chat_retrieval(
        eng: IREngine,
        payload: ChatRequest,
        *,
        llm: Any = None,
    ) -> tuple[str, list[dict[str, Any]], float, ScopeCheck, str, str, dict[str, str]]:
        requested_method = payload.method or eng.default_method()
        if requested_method == "boolean":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Chatbot recommendations require a ranked retrieval method.",
            )

        is_khmer = has_khmer(payload.query)
        raw_query = (payload.query or "").strip()

        # 1. Pre-retrieval intent & domain check (greetings, prompt injection, obvious off-topic)
        intent = localize_scope_check(check_query_intent(raw_query), is_khmer=is_khmer)
        if not intent.allowed:
            return requested_method, [], 0.0, intent, raw_query, raw_query, {}

        # 1b. Translate Khmer (or mixed Khmer-English) queries into English for IR retrieval
        translate_ms = 0.0
        search_query = raw_query
        if is_khmer:
            t0 = time.perf_counter()
            search_query = translate_khmer_query(raw_query, llm=llm)
            translate_ms = (time.perf_counter() - t0) * 1000
            if search_query != raw_query:
                translated_intent = localize_scope_check(check_query_intent(search_query), is_khmer=True)
                if not translated_intent.allowed:
                    return (
                        requested_method,
                        [],
                        round(translate_ms, 2),
                        translated_intent,
                        search_query,
                        search_query,
                        {},
                    )

        # 1c. Lightweight IR spelling correction against catalog vocabulary (e.g. "iphoine" -> "iphone")
        search_query, raw_spelling_changes = correct_query(search_query, index=eng.retriever.index)
        # Only report spelling guidance for words the user actually typed (not translated Khmer text)
        raw_lower = raw_query.lower()
        spelling_changes = {
            wrong: right
            for wrong, right in raw_spelling_changes.items()
            if wrong.lower() in raw_lower
        }

        # 2. Parse structured price/brand constraints & retrieve a wide candidate pool
        retrieval_query = _expand_followup_query(
            search_query,
            payload.history,
            translate_fn=(lambda q: translate_khmer_query(q, llm=llm)),
        )
        used_history = retrieval_query != search_query
        constraints = parse_constraints(retrieval_query)
        has_constraints = has_hard_constraints(constraints)
        candidate_k = (
            min(max(payload.top_k * 6, 30), 60)
            if has_constraints
            else min(max(payload.top_k * 3, 15), 25)
        )
        method, products, _, search_ms = eng.search(
            retrieval_query,
            method=requested_method,
            top_k=candidate_k,
        )
        retrieval_ms = round(search_ms + translate_ms, 2)

        # 3. Post-retrieval IR relevance threshold + per-product category/accessory/score-cliff pruning
        scope, gated_products = filter_and_gate_products(
            retrieval_query,
            products,
            method=method,
            retriever=eng.retriever,
            has_history=used_history,
            max_results=None if has_constraints else payload.top_k,
        )
        if not scope.allowed or not gated_products:
            return (
                method,
                [],
                retrieval_ms,
                localize_scope_check(scope, is_khmer=is_khmer),
                search_query,
                retrieval_query,
                spelling_changes,
            )

        # 4. Apply structured price/brand constraints (tiered, with fallback note if relaxed)
        if has_constraints:
            gated_products = apply_constraints(gated_products, constraints)[: payload.top_k]
            gated_products = [{**p, "rank": idx} for idx, p in enumerate(gated_products, start=1)]

        return method, gated_products, retrieval_ms, scope, search_query, retrieval_query, spelling_changes

    @application.post("/api/v1/chat", response_model=ChatResponse, tags=["chat"])
    def chat_sync(
        payload: ChatRequest,
        request: Request,
    ) -> ChatResponse:
        eng: IREngine = request.app.state.engine
        store: APIStore = request.app.state.store
        llm = eng.get_llm(payload.provider)
        llm_provider = getattr(llm, "provider", resolve_provider(payload.provider))
        llm_model = getattr(llm, "model", OPENAI_MODEL if llm_provider == "openai" else LLM_MODEL)
        is_khmer = has_khmer(payload.query)
        no_results_msg = KHMER_NO_RESULTS if is_khmer else NO_RESULTS

        method, products, retrieval_ms, scope, corrected_query, retrieval_query, spelling_changes = _prepare_chat_retrieval(
            eng, payload, llm=llm
        )
        corrected_display = corrected_query if (spelling_changes and not is_khmer) else None
        spelling_notice = (
            format_spelling_notice(
                corrected_display or retrieval_query,
                spelling_changes,
                is_khmer=is_khmer,
            )
            if spelling_changes
            else ""
        )
        answer_prefix = f"{spelling_notice}\n\n" if spelling_notice else ""
        llm_question = corrected_display or payload.query

        conv_id = _resolve_chat_conversation(store, payload.conversation_id, payload.query, method)
        if conv_id:
            store.add_message(
                conv_id,
                "user",
                payload.query,
                method=method,
                update_title_if_default=auto_title_from_query(payload.query),
            )

        start = time.perf_counter()

        used_fallback = False
        fallback_reason: str | None = None
        first_token_ms: float | None = None
        verification_status = "refused"
        verification_warnings: list[str] = []
        cited_indices: list[int] = []

        if not scope.allowed or not products:
            base_refusal = scope.refusal_message or no_results_msg
            answer = f"{answer_prefix}{base_refusal}" if (answer_prefix and scope.reason == "low_relevance") else base_refusal
            grounded = False
            products = []
        else:
            messages = _build_chat_messages(
                llm_question,
                products,
                payload.history,
                spec_query=retrieval_query if retrieval_query != llm_question.strip() else None,
            )
            chunks: list[str] = []
            try:
                for piece in llm.stream(messages):
                    if not chunks:
                        first_token_ms = round((time.perf_counter() - start) * 1000 + retrieval_ms, 2)
                    chunks.append(piece)
                body_answer = "".join(chunks).strip()
                if not body_answer:
                    used_fallback = True
                    fallback_reason = "Empty response from LLM"
                    body_answer = _build_grounded_fallback(llm_question, products)
            except LLMError as exc:
                used_fallback = True
                fallback_reason = str(exc)
                body_answer = _build_grounded_fallback(llm_question, products)

            answer = f"{answer_prefix}{body_answer}" if answer_prefix else body_answer
            verify_q = f"{payload.query} {retrieval_query}" if (is_khmer or spelling_changes) else payload.query
            verification = verify_answer(answer, products, query=verify_q)
            aligned_answer, aligned_products, aligned_cited = align_products_with_answer(
                verification.sanitized_answer, products
            )
            answer = aligned_answer
            products = aligned_products
            cited_indices = aligned_cited
            if not products:
                grounded = False
                verification_status = "refused"
                verification_warnings = []
            else:
                grounded = verification.grounded
                verification_status = verification.status
                verification_warnings = verification.warnings

        total_ms = round((time.perf_counter() - start) * 1000 + retrieval_ms, 2)
        timings = {
            "retrieval_ms": retrieval_ms,
            "first_token_ms": first_token_ms or total_ms,
            "total_ms": total_ms,
        }

        if conv_id:
            store.add_message(
                conv_id,
                "assistant",
                answer,
                retrieved_products=products,
                method=method,
                grounded=grounded,
                verification_status=verification_status,
                verification_warnings=verification_warnings,
                scope_reason=scope.reason,
                used_fallback=used_fallback,
                latency_ms=total_ms,
            )

        store.log_ir_query(
            query=payload.query,
            endpoint="chat",
            method=method,
            result_count=len(products),
            latency_ms=retrieval_ms,
        )

        return ChatResponse(
            query=payload.query,
            corrected_query=corrected_display,
            spelling_corrections=spelling_changes,
            answer=answer,
            grounded=grounded,
            verification_status=verification_status,
            verification_warnings=verification_warnings,
            cited_indices=cited_indices,
            scope_reason=scope.reason,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            method=method,
            llm_provider=llm_provider,
            llm_model=llm_model,
            conversation_id=conv_id,
            timings=timings,
            retrieved_products=[ProductResult(**p) for p in products],
        )

    @application.post("/api/v1/chat/stream", tags=["chat"])
    def chat_stream(
        payload: ChatRequest,
        request: Request,
    ) -> StreamingResponse:
        eng: IREngine = request.app.state.engine
        store: APIStore = request.app.state.store
        llm = eng.get_llm(payload.provider)
        llm_provider = getattr(llm, "provider", resolve_provider(payload.provider))
        llm_model = getattr(llm, "model", OPENAI_MODEL if llm_provider == "openai" else LLM_MODEL)
        is_khmer = has_khmer(payload.query)
        no_results_msg = KHMER_NO_RESULTS if is_khmer else NO_RESULTS

        method, products, retrieval_ms, scope, corrected_query, retrieval_query, spelling_changes = _prepare_chat_retrieval(
            eng, payload, llm=llm
        )
        corrected_display = corrected_query if (spelling_changes and not is_khmer) else None
        spelling_notice = (
            format_spelling_notice(
                corrected_display or retrieval_query,
                spelling_changes,
                is_khmer=is_khmer,
            )
            if spelling_changes
            else ""
        )
        answer_prefix = f"{spelling_notice}\n\n" if spelling_notice else ""
        llm_question = corrected_display or payload.query

        conv_id = _resolve_chat_conversation(store, payload.conversation_id, payload.query, method)
        if conv_id:
            store.add_message(
                conv_id,
                "user",
                payload.query,
                method=method,
                update_title_if_default=auto_title_from_query(payload.query),
            )

        def event_stream() -> Iterator[str]:
            final_products = list(products)
            yield _sse_event(
                "sources",
                {
                    "conversation_id": conv_id,
                    "method": method,
                    "retrieval_ms": retrieval_ms,
                    "llm_provider": llm_provider,
                    "llm_model": llm_model,
                    "scope_reason": scope.reason,
                    "corrected_query": corrected_display,
                    "spelling_corrections": spelling_changes,
                    "retrieved_products": final_products,
                },
            )

            gen_start = time.perf_counter()
            first_token_ms: float | None = None
            used_fallback = False
            fallback_reason: str | None = None
            verification_status = "refused"
            verification_warnings: list[str] = []
            cited_indices: list[int] = []
            llm_chunks: list[str] = []

            if not scope.allowed or not final_products:
                grounded = False
                final_products = []
                base_refusal = scope.refusal_message or no_results_msg
                answer = f"{answer_prefix}{base_refusal}" if (answer_prefix and scope.reason == "low_relevance") else base_refusal
                yield _sse_event("token", {"token": answer})
            else:
                if answer_prefix:
                    first_token_ms = round((time.perf_counter() - gen_start) * 1000 + retrieval_ms, 2)
                    yield _sse_event("token", {"token": answer_prefix})
                messages = _build_chat_messages(
                    llm_question,
                    final_products,
                    payload.history,
                    spec_query=retrieval_query if retrieval_query != llm_question.strip() else None,
                )
                try:
                    for piece in llm.stream(messages):
                        if first_token_ms is None:
                            first_token_ms = round((time.perf_counter() - gen_start) * 1000 + retrieval_ms, 2)
                        llm_chunks.append(piece)
                        yield _sse_event("token", {"token": piece})
                    body_answer = "".join(llm_chunks).strip()
                    if not body_answer:
                        used_fallback = True
                        fallback_reason = "Empty response from LLM"
                        body_answer = _build_grounded_fallback(llm_question, final_products)
                        yield _sse_event("token", {"token": body_answer})
                except LLMError as exc:
                    used_fallback = True
                    fallback_reason = str(exc)
                    body_answer = _build_grounded_fallback(llm_question, final_products)
                    if not llm_chunks:
                        yield _sse_event("token", {"token": body_answer})
                except Exception as exc:
                    log.exception("Unexpected error during chat stream")
                    yield _sse_event("error", {"detail": str(exc)})
                    return

                answer = f"{answer_prefix}{body_answer}" if answer_prefix else body_answer
                verify_q = f"{payload.query} {retrieval_query}" if (is_khmer or spelling_changes) else payload.query
                verification = verify_answer(answer, final_products, query=verify_q)
                aligned_answer, aligned_products, aligned_cited = align_products_with_answer(
                    verification.sanitized_answer, final_products
                )
                answer = aligned_answer
                final_products = aligned_products
                cited_indices = aligned_cited
                if not final_products:
                    grounded = False
                    verification_status = "refused"
                    verification_warnings = []
                else:
                    grounded = verification.grounded
                    verification_status = verification.status
                    verification_warnings = verification.warnings

            total_ms = round((time.perf_counter() - gen_start) * 1000 + retrieval_ms, 2)
            timings = {
                "retrieval_ms": retrieval_ms,
                "first_token_ms": first_token_ms or total_ms,
                "total_ms": total_ms,
            }

            if conv_id:
                store.add_message(
                    conv_id,
                    "assistant",
                    answer,
                    retrieved_products=final_products,
                    method=method,
                    grounded=grounded,
                    verification_status=verification_status,
                    verification_warnings=verification_warnings,
                    scope_reason=scope.reason,
                    used_fallback=used_fallback,
                    latency_ms=total_ms,
                )

            store.log_ir_query(
                query=payload.query,
                endpoint="chat_stream",
                method=method,
                result_count=len(final_products),
                latency_ms=retrieval_ms,
            )

            yield _sse_event(
                "done",
                {
                    "query": payload.query,
                    "corrected_query": corrected_display,
                    "spelling_corrections": spelling_changes,
                    "answer": answer,
                    "grounded": grounded,
                    "verification_status": verification_status,
                    "verification_warnings": verification_warnings,
                    "cited_indices": cited_indices,
                    "scope_reason": scope.reason,
                    "used_fallback": used_fallback,
                    "fallback_reason": fallback_reason,
                    "method": method,
                    "llm_provider": llm_provider,
                    "llm_model": llm_model,
                    "conversation_id": conv_id,
                    "timings": timings,
                    "retrieved_products": final_products,
                },
            )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ---------- Retrieval Performance & Analytics ----------

    @application.get("/api/v1/analytics", tags=["analytics"])
    def get_analytics(
        request: Request,
        report: str | None = Query(default=None, description="Optional saved benchmark filename"),
    ) -> dict[str, Any]:
        eng: IREngine = request.app.state.engine
        store: APIStore = request.app.state.store
        service: IRAnalyticsService = request.app.state.analytics
        return service.build_analytics(
            index=eng.retriever.index,
            available_methods=[*eng.available_ranked_methods(), "boolean"],
            default_method=eng.default_method(),
            dense_loading=eng.dense_loading(),
            telemetry=store.summarize_ir_logs(),
            report_name=report,
        )

    return application


app = create_app()
