"""Pydantic schemas for the IR-only FastAPI backend."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------- Products & Search ----------

class ProductResult(BaseModel):
    rank: int | None = None
    score: float | None = None
    product_id: str
    title: str | None = None
    brand: str | None = None
    category: str | None = None
    price: float | None = None
    rating: float | None = None
    source: str | None = None
    source_url: str | None = None
    image_url: str | None = None
    description: str | None = None
    features: list[str] | None = None
    specs: dict[str, Any] | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    method: str = Field(default="hybrid")
    top_k: int = Field(default=10, ge=1, le=50)
    category: str | None = None
    max_price: float | None = Field(default=None, gt=0)


class SearchResponse(BaseModel):
    query: str
    method: str
    total: int
    latency_ms: float
    results: list[ProductResult]


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    methods: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class CompareMethodRun(BaseModel):
    method: str
    latency_ms: float
    results: list[ProductResult]


class CompareResponse(BaseModel):
    query: str
    top_k: int
    methods: list[str]
    runs: dict[str, CompareMethodRun]
    overlap_matrix: dict[str, dict[str, int]]
    total_latency_ms: float


# ---------- Chat & Conversations ----------

class ChatHistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    history: list[ChatHistoryTurn] = Field(default_factory=list)
    conversation_id: str | None = None
    method: str | None = None
    top_k: int = Field(default=5, ge=1, le=12)
    provider: Literal["auto", "openai", "ollama"] | None = None


class ChatResponse(BaseModel):
    query: str
    corrected_query: str | None = None
    spelling_corrections: dict[str, str] = Field(default_factory=dict)
    answer: str
    grounded: bool
    verification_status: str = "verified"
    verification_warnings: list[str] = Field(default_factory=list)
    cited_indices: list[int] = Field(default_factory=list)
    scope_reason: str = "ok"
    used_fallback: bool = False
    fallback_reason: str | None = None
    method: str
    llm_provider: str
    llm_model: str
    conversation_id: str | None = None
    timings: dict[str, float]
    retrieved_products: list[ProductResult]


class ConversationCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    method: str = Field(default="hybrid")


class ConversationUpdateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class ConversationSummary(BaseModel):
    id: str
    title: str
    method: str
    message_count: int
    last_message_preview: str | None = None
    created_at: str
    updated_at: str


class ConversationMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    retrieved_products: list[ProductResult] | None = None
    method: str | None = None
    grounded: bool | None = None
    verification_status: str | None = None
    verification_warnings: list[str] = Field(default_factory=list)
    scope_reason: str | None = None
    used_fallback: bool = False
    latency_ms: float | None = None
    created_at: str


class ConversationDetail(BaseModel):
    id: str
    title: str
    method: str
    message_count: int
    created_at: str
    updated_at: str
    messages: list[ConversationMessage]


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    total_products: int
    unique_terms: int
    dense_ready: bool
    dense_loading: bool
    link_graph_ready: bool
    available_methods: list[str]
    default_method: str
    llm_provider: str
    llm_model: str
    llm_configured: bool
