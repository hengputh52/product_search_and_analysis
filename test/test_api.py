"""Tests for the IR-only FastAPI backend (conversations, search, compare, chat SSE, analytics)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from product_search_analysis.api.app import create_app
from product_search_analysis.rag.llm import LLMError
from product_search_analysis.ranking.retrieve import Retriever
from product_search_analysis.search.index import Index


class FakeDenseRanker:
    """Fast deterministic dense ranker stub for API tests."""

    def __init__(self, index: Index, details: dict[str, dict] | None = None):
        self.ids = list(index.docs.keys())
        self.index = index
        self.details = details or {}

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        q = query.lower()
        scored = []
        for pid, doc in self.index.docs.items():
            desc = self.details.get(pid, {}).get("description", "")
            haystack = f"{doc.get('title', '')} {doc.get('brand', '')} {doc.get('category', '')} {desc}".lower()
            score = 0.25
            for token in q.split():
                if token in haystack:
                    score += 0.25
            scored.append((pid, round(min(score, 0.99), 4)))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]


class FakeLLM:
    provider = "openai"
    model = "fake-gpt-4o-mini"

    def __init__(self, chunks: list[str] | None = None, fail: bool = False):
        self.chunks = chunks or ["We recommend **[1] Sony WH-1000XM5** ($349.99) for noise cancelling."]
        self.fail = fail
        self.last_messages: list[dict] | None = None

    def stream(self, messages: list[dict]):
        self.last_messages = messages
        if self.fail:
            raise LLMError("Simulated offline LLM")
        for chunk in self.chunks:
            yield chunk


def _build_fixture_index() -> tuple[Index, dict[str, dict]]:
    index = Index()
    catalog = [
        {
            "product_id": "p1",
            "title": "Sony WH-1000XM5 Wireless Noise Cancelling Headphones",
            "brand": "Sony",
            "category": "headphones",
            "price": 349.99,
            "rating": 4.8,
            "source": "amazon",
            "source_url": "https://example.com/p1",
            "image_url": "https://example.com/p1.jpg",
            "description": "Industry leading active noise cancelling wireless headphones with 30 hour battery life.",
            "features": ["30h battery", "ANC", "USB-C fast charge"],
            "specs": {"Battery": "30 hours", "Weight": "250g", "Old Price": "$399"},
        },
        {
            "product_id": "p2",
            "title": "Anker Soundcore Q45 Bluetooth Headphones",
            "brand": "Anker",
            "category": "headphones",
            "price": 129.99,
            "rating": 4.6,
            "source": "angkor_meas",
            "source_url": "https://example.com/p2",
            "image_url": "https://example.com/p2.jpg",
            "description": "Affordable wireless bluetooth headphones with adaptive noise cancelling and 50 hour playtime.",
            "features": ["50h playtime", "LDAC", "Bluetooth 5.3"],
            "specs": {"Battery": "50 hours", "Bluetooth": "5.3"},
        },
        {
            "product_id": "p3",
            "title": "ASUS ROG Zephyrus G14 Gaming Laptop",
            "brand": "ASUS",
            "category": "laptop",
            "price": 1499.00,
            "rating": 4.7,
            "source": "ptc_computer",
            "source_url": "https://example.com/p3",
            "image_url": "https://example.com/p3.jpg",
            "description": "Compact 14 inch gaming laptop with RTX 4060 GPU and Ryzen 9 processor.",
            "features": ["RTX 4060", "16GB RAM", "1TB SSD"],
            "specs": {"GPU": "RTX 4060", "RAM": "16GB"},
        },
        {
            "product_id": "p4",
            "title": "JBL Charge 5 Portable Bluetooth Speaker",
            "brand": "JBL",
            "category": "speaker",
            "price": 179.95,
            "rating": 4.8,
            "source": "sunsimexco",
            "source_url": "https://example.com/p4",
            "image_url": "https://example.com/p4.jpg",
            "description": "Waterproof portable bluetooth speaker with built-in powerbank and deep bass.",
            "features": ["IP67 waterproof", "20h playtime"],
            "specs": {"Waterproof": "IP67"},
        },
    ]
    details = {}
    for item in catalog:
        index.add(
            item["product_id"],
            item["title"],
            item["description"],
            item["features"],
            source_url=item["source_url"],
            brand=item["brand"],
            category=item["category"],
            price=item["price"],
            rating=item["rating"],
            source=item["source"],
            specs=item["specs"],
        )
        details[item["product_id"]] = item
    index.finalize()
    return index, details


def _write_fake_benchmark(benchmark_dir: Path) -> None:
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "top_k": 10,
        "queries": [
            {"query": "wireless headphones", "categories": ["headphones"], "group": "keyword"},
            {"query": "gaming laptop", "categories": ["laptop"], "group": "keyword"},
        ],
        "summary": {
            "tfidf": {"P@5": 0.5, "P@10": 0.5, "MRR": 0.65, "nDCG@10": 0.60, "ms/query": 1.2},
            "bm25": {"P@5": 0.7, "P@10": 0.7, "MRR": 0.85, "nDCG@10": 0.78, "ms/query": 0.8},
            "hybrid": {"P@5": 0.9, "P@10": 0.85, "MRR": 0.95, "nDCG@10": 0.91, "ms/query": 4.2},
        },
        "by_group": {
            "keyword": {
                "tfidf": {"nDCG@10": 0.60},
                "bm25": {"nDCG@10": 0.78},
                "hybrid": {"nDCG@10": 0.91},
            }
        },
        "cutoffs": {
            "1": {"bm25": {"P@1": 0.8, "R@1": 0.1, "F1@1": 0.18, "MAP@1": 0.1, "nDCG@1": 0.8}},
            "10": {"bm25": {"P@10": 0.7, "R@10": 0.4, "F1@10": 0.51, "MAP@10": 0.35, "nDCG@10": 0.78}},
        },
        "per_query": [
            {"method": "tfidf", "query": "wireless headphones", "group": "keyword", "nDCG@10": 0.55},
            {"method": "bm25", "query": "wireless headphones", "group": "keyword", "nDCG@10": 0.75},
            {"method": "hybrid", "query": "wireless headphones", "group": "keyword", "nDCG@10": 0.90},
            {"method": "tfidf", "query": "gaming laptop", "group": "keyword", "nDCG@10": 0.65},
            {"method": "bm25", "query": "gaming laptop", "group": "keyword", "nDCG@10": 0.81},
            {"method": "hybrid", "query": "gaming laptop", "group": "keyword", "nDCG@10": 0.92},
        ],
    }
    (benchmark_dir / "benchmark_2026-12-21_120000.json").write_text(json.dumps(report), encoding="utf-8")


@pytest.fixture()
def api_client(tmp_path: Path):
    index, details = _build_fixture_index()
    fake_dense = FakeDenseRanker(index, details)
    retriever = Retriever(index, rankers={"dense": fake_dense})
    fake_llm = FakeLLM(chunks=["Pick **[1] Sony WH-1000XM5** ($349.99) ", "or **[2] Anker Soundcore Q45** ($129.99)."])
    bench_dir = tmp_path / "benchmark"
    _write_fake_benchmark(bench_dir)

    app = create_app(
        db_path=tmp_path / "test_api.db",
        retriever=retriever,
        details=details,
        llm_factory=lambda _provider: fake_llm,
        index_file=tmp_path / "missing_index.pkl",
        embeddings_file=tmp_path / "missing_embeddings.npz",
        link_graph_file=tmp_path / "missing_graph.json",
        benchmark_dir=bench_dir,
        warm_dense_on_startup=False,
    )
    with TestClient(app) as client:
        yield client, fake_llm


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_health_reports_index_and_methods(api_client):
    client, _ = api_client
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["total_products"] == 4
    assert body["dense_ready"] is True
    assert "hybrid" in body["available_methods"]
    assert "bm25" in body["available_methods"]
    assert "boolean" in body["available_methods"]


def test_auth_endpoints_are_removed(api_client):
    client, _ = api_client
    assert client.post("/api/v1/auth/login", json={"email": "a@b.com", "password": "secret"}).status_code == 404
    assert client.post("/api/v1/auth/signup", json={"email": "a@b.com", "password": "secret"}).status_code == 404
    assert client.get("/api/v1/auth/me").status_code == 404


def test_search_ranked_boolean_filters_and_compare(api_client):
    client, _ = api_client

    # Ranked BM25 with price filter
    res = client.post(
        "/api/v1/search",
        json={"query": "wireless headphones", "method": "bm25", "top_k": 5, "max_price": 200},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["method"] == "bm25"
    assert len(data["results"]) == 1
    assert data["results"][0]["product_id"] == "p2"
    assert data["results"][0]["image_url"] == "https://example.com/p2.jpg"
    assert data["results"][0]["specs"] == {"Battery": "50 hours", "Bluetooth": "5.3"}

    # Boolean search
    bool_res = client.post(
        "/api/v1/search",
        json={"query": "bluetooth NOT speaker", "method": "boolean", "top_k": 10},
    )
    assert bool_res.status_code == 200
    assert [r["product_id"] for r in bool_res.json()["results"]] == ["p2"]

    # Invalid boolean query -> 400
    bad_bool = client.post("/api/v1/search", json={"query": "(bluetooth", "method": "boolean"})
    assert bad_bool.status_code == 400

    # Side-by-side compare
    cmp_res = client.post(
        "/api/v1/search/compare",
        json={"query": "bluetooth headphones", "methods": ["bm25", "tfidf", "hybrid"], "top_k": 3},
    )
    assert cmp_res.status_code == 200
    cmp_body = cmp_res.json()
    assert cmp_body["methods"] == ["bm25", "tfidf", "hybrid"]
    assert set(cmp_body["runs"].keys()) == {"bm25", "tfidf", "hybrid"}
    assert cmp_body["overlap_matrix"]["bm25"]["bm25"] == len(cmp_body["runs"]["bm25"]["results"])


def test_chat_streaming_and_conversation_history(api_client):
    client, _ = api_client

    # Stream chat directly (no auth required; auto-creates saved conversation)
    stream_res = client.post(
        "/api/v1/chat/stream",
        json={"query": "best noise cancelling headphones", "method": "hybrid", "top_k": 3},
    )
    assert stream_res.status_code == 200
    events = _parse_sse(stream_res.text)
    names = [e[0] for e in events]
    assert names[0] == "sources"
    assert "token" in names
    assert names[-1] == "done"

    done_payload = events[-1][1]
    conv_id = done_payload["conversation_id"]
    assert conv_id is not None
    assert done_payload["grounded"] is True
    assert done_payload["used_fallback"] is False
    assert len(done_payload["retrieved_products"]) >= 1
    assert "Sony WH-1000XM5" in done_payload["answer"]

    # List & inspect conversation
    convs = client.get("/api/v1/conversations").json()
    assert len(convs) == 1
    assert convs[0]["id"] == conv_id
    assert convs[0]["message_count"] == 2

    detail = client.get(f"/api/v1/conversations/{conv_id}").json()
    assert len(detail["messages"]) == 2
    assert detail["messages"][0]["role"] == "user"
    assert detail["messages"][1]["role"] == "assistant"
    assert len(detail["messages"][1]["retrieved_products"]) >= 1

    # Rename conversation
    renamed = client.patch(
        f"/api/v1/conversations/{conv_id}",
        json={"title": "Headphones shortlist"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Headphones shortlist"

    # Missing conversation returns 404
    assert client.get("/api/v1/conversations/does-not-exist").status_code == 404

    # Delete conversation
    assert client.delete(f"/api/v1/conversations/{conv_id}").status_code == 204
    assert client.get("/api/v1/conversations").json() == []


def test_chat_graceful_fallback_when_llm_offline(api_client):
    client, fake_llm = api_client
    fake_llm.fail = True

    res = client.post(
        "/api/v1/chat",
        json={"query": "portable bluetooth speaker", "method": "bm25", "top_k": 3},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is True
    assert body["used_fallback"] is True
    assert "Simulated offline LLM" in body["fallback_reason"]
    assert "JBL Charge 5" in body["answer"]
    assert len(body["retrieved_products"]) >= 1


def test_analytics_returns_index_benchmark_and_live_telemetry(api_client):
    client, _ = api_client

    # Run a search and a chat to populate live telemetry
    client.post("/api/v1/search", json={"query": "gaming laptop", "method": "bm25", "top_k": 3})
    client.post("/api/v1/chat", json={"query": "bluetooth speaker", "method": "hybrid", "top_k": 3})

    res = client.get("/api/v1/analytics")
    assert res.status_code == 200
    body = res.json()
    assert body["index"]["total_products"] == 4
    assert body["index"]["unique_terms"] > 10
    assert body["benchmark"]["available"] is True
    assert body["benchmark"]["best_method"] == "hybrid"
    assert body["benchmark"]["summary"]["hybrid"]["nDCG@10"] == 0.91
    assert len(body["benchmark"]["pairwise_significance"]) >= 2
    assert body["telemetry"]["total_queries"] == 2
    assert body["telemetry"]["method_distribution"]["bm25"] == 1
    assert body["telemetry"]["method_distribution"]["hybrid"] == 1


def test_chat_guardrails_refuse_off_topic_and_flag_hallucinations(api_client):
    client, fake_llm = api_client

    # 1. Off-topic non-electronics query -> refused, zero product cards, LLM skipped
    off_res = client.post(
        "/api/v1/chat",
        json={"query": "how do I bake a chocolate cake?", "method": "hybrid", "top_k": 3},
    )
    assert off_res.status_code == 200
    off_body = off_res.json()
    assert off_body["grounded"] is False
    assert off_body["verification_status"] == "refused"
    assert off_body["scope_reason"] == "off_topic"
    assert off_body["retrieved_products"] == []
    assert fake_llm.last_messages is None

    # 2. Semantic off-topic query not matching regex -> blocked by IR dense similarity threshold (0.25 < 0.36)
    sem_res = client.post(
        "/api/v1/chat",
        json={"query": "medieval castle architecture", "method": "hybrid", "top_k": 3},
    )
    assert sem_res.status_code == 200
    sem_body = sem_res.json()
    assert sem_body["verification_status"] == "refused"
    assert sem_body["retrieved_products"] == []
    assert fake_llm.last_messages is None

    # 3. Hallucinated citation [8] and invented price $999 -> sanitized & flagged as warning
    fake_llm.chunks = ["Get [1] Sony WH-1000XM5 for $999 or [8] Phantom Audio."]
    hal_res = client.post(
        "/api/v1/chat",
        json={"query": "noise cancelling headphones", "method": "hybrid", "top_k": 3},
    )
    assert hal_res.status_code == 200
    hal_body = hal_res.json()
    assert hal_body["verification_status"] == "warning"
    assert hal_body["grounded"] is False
    assert "[8]" not in hal_body["answer"]
    assert any("$999" in w for w in hal_body["verification_warnings"])
    assert any("[8]" in w for w in hal_body["verification_warnings"])
    # Recommended products align 1-to-1 with the single cited product [1]
    assert len(hal_body["retrieved_products"]) == 1
    assert hal_body["retrieved_products"][0]["product_id"] == "p1"


def test_chat_stream_aligns_subset_citations_and_cards(api_client):
    client, fake_llm = api_client
    # Two matching headphones retrieved (p1, p2); LLM only recommends [2] -> remaps to [1] and returns 1 card
    fake_llm.chunks = ["Best budget pick: **[2] Anker Soundcore Q45** ($129.99)."]

    stream_res = client.post(
        "/api/v1/chat/stream",
        json={"query": "wireless noise cancelling headphones", "method": "hybrid", "top_k": 5},
    )
    assert stream_res.status_code == 200
    events = _parse_sse(stream_res.text)
    done_payload = events[-1][1]

    assert done_payload["verification_status"] == "verified"
    assert "[1] Anker Soundcore Q45" in done_payload["answer"]
    assert "[2]" not in done_payload["answer"]
    assert [p["product_id"] for p in done_payload["retrieved_products"]] == ["p2"]
    assert [p["rank"] for p in done_payload["retrieved_products"]] == [1]

    # Persisted conversation message also stores only the aligned 1 product
    conv = client.get(f"/api/v1/conversations/{done_payload['conversation_id']}").json()
    assert len(conv["messages"][-1]["retrieved_products"]) == 1
    assert conv["messages"][-1]["retrieved_products"][0]["product_id"] == "p2"


def test_off_topic_after_electronics_history_does_not_leak_products(api_client):
    client, fake_llm = api_client
    fake_llm.last_messages = None

    # Even with prior electronics conversation history, an unrelated topic ("avenger doomdays")
    # must NOT inherit the previous query and must return zero recommended products.
    res = client.post(
        "/api/v1/chat",
        json={
            "query": "avenger doomdays",
            "history": [{"role": "user", "content": "best noise cancelling headphones"}],
            "method": "hybrid",
            "top_k": 5,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["verification_status"] == "refused"
    assert body["retrieved_products"] == []
    assert fake_llm.last_messages is None

    # Even if the LLM itself refuses on an electronics query, zero cards are shown below.
    fake_llm.chunks = [
        "I'm sorry, but I can't help with that. I only assist with consumer electronics shopping questions."
    ]
    ref_res = client.post(
        "/api/v1/chat",
        json={"query": "wireless headphones", "method": "hybrid", "top_k": 5},
    )
    assert ref_res.status_code == 200
    ref_body = ref_res.json()
    assert ref_body["verification_status"] == "refused"
    assert ref_body["retrieved_products"] == []


def test_chat_applies_structured_price_constraints_and_query_aware_specs(api_client):
    client, fake_llm = api_client
    fake_llm.chunks = [
        "Based on the ilectronic catalog, pick **[1] Anker Soundcore Q45** ($129.99) with 50 hours battery."
    ]

    # Sony WH-1000XM5 is $349.99, Anker Soundcore Q45 is $129.99 -> "under $200" filters strictly to Anker
    res = client.post(
        "/api/v1/chat",
        json={"query": "wireless headphones with long battery under $200", "method": "hybrid", "top_k": 5},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["verification_status"] == "verified"
    assert [p["product_id"] for p in body["retrieved_products"]] == ["p2"]
    # Verify query-aware spec selection ran and included Battery first in Specs line
    prompt_text = fake_llm.last_messages[-1]["content"]
    assert "Specs: Battery: 50 hours" in prompt_text


def test_khmer_translation_helpers_and_glossary():
    from product_search_analysis.rag.khmer import (
        clear_translation_cache,
        glossary_translate_khmer,
        has_khmer,
        is_khmer_greeting,
        normalize_khmer_digits,
        translate_khmer_query,
    )

    clear_translation_cache()
    assert has_khmer("ទូរស័ព្ទដៃ") is True
    assert has_khmer("wireless earbuds") is False
    assert normalize_khmer_digits("ក្រោម ២០០ ដុល្លារ") == "ក្រោម 200 ដុល្លារ"

    # Greetings vs greeting + shopping intent
    assert is_khmer_greeting("សួស្តី") is True
    assert is_khmer_greeting("សួស្ដី!") is True
    assert is_khmer_greeting("ជំរាបសួរ") is True
    assert is_khmer_greeting("សួស្តី ខ្ញុំចង់ទិញទូរស័ព្ទ") is False

    # Benchmark Khmer queries + price constraints
    assert "smartphone" in glossary_translate_khmer("ទូរស័ព្ទដៃ")
    assert "wireless earbuds" in glossary_translate_khmer("កាសស្តាប់ត្រចៀកឥតខ្សែ")
    assert "power bank" in glossary_translate_khmer("ថ្មសាកបម្រុង")
    assert "laptop" in glossary_translate_khmer("កុំព្យូទ័រយួរដៃ")
    assert "bluetooth speaker" in glossary_translate_khmer("ឧបករណ៍បំពងសំឡេងប៊្លូធូស")
    assert "laptop" in glossary_translate_khmer("laptop សម្រាប់លេងហ្គេម")
    assert "gaming" in glossary_translate_khmer("laptop សម្រាប់លេងហ្គេម")
    translated_price = glossary_translate_khmer("កាសប៊្លូធូសក្រោម ២០០ ដុល្លារ")
    assert "under $200" in translated_price
    assert "bluetooth" in translated_price

    # Off-topic pure Khmer without electronics terms stays untouched
    assert glossary_translate_khmer("របៀបធ្វើម្ហូបសម្លកកូរ") == "របៀបធ្វើម្ហូបសម្លកកូរ"

    # LLM translation + cache
    calls = []

    class TranslatorLLM:
        def stream(self, messages):
            calls.append(messages[-1]["content"])
            yield "wireless headphones under $200"

    llm = TranslatorLLM()
    assert translate_khmer_query("ខ្ញុំចង់ទិញកាសឥតខ្សែក្រោម $200", llm=llm) == "wireless headphones under $200"
    assert translate_khmer_query("ខ្ញុំចង់ទិញកាសឥតខ្សែក្រោម $200", llm=llm) == "wireless headphones under $200"
    assert len(calls) == 1  # second call hit cache

    # Offline LLM falls back cleanly to glossary
    clear_translation_cache()
    assert "bluetooth speaker" in translate_khmer_query(
        "ឧបករណ៍បំពងសំឡេងប៊្លូធូស",
        llm=FakeLLM(fail=True),
    )


def test_chat_khmer_greeting_product_followup_off_topic_and_fallback(api_client):
    from product_search_analysis.rag.khmer import clear_translation_cache

    clear_translation_cache()
    client, fake_llm = api_client
    fake_llm.last_messages = None

    # 1. Pure Khmer greeting -> Khmer reply, 0 products, no LLM call
    greet_res = client.post("/api/v1/chat", json={"query": "សួស្តី", "method": "hybrid"})
    assert greet_res.status_code == 200
    greet_body = greet_res.json()
    assert greet_body["scope_reason"] == "greeting"
    assert greet_body["retrieved_products"] == []
    assert "ShopBot" in greet_body["answer"]
    assert "សួស្តី" in greet_body["answer"]
    assert fake_llm.last_messages is None

    # 2. Khmer product query with price constraint (via smart translator + Khmer answer LLM)
    def smart_stream(messages):
        fake_llm.last_messages = messages
        sys_prompt = messages[0]["content"]
        user_content = messages[-1]["content"]
        if "translate Khmer" in sys_prompt:
            if "ម្ហូប" in user_content:
                yield "how to cook samlor korko recipe"
            elif "មួយណាថោកជាងគេ" in user_content:
                yield "which one is cheapest?"
            elif "កាស" in user_content and "200" in user_content:
                yield "bluetooth headphones under $200"
            elif "កាស" in user_content:
                yield "wireless headphones"
            else:
                yield "gaming laptop"
            return
        yield (
            'ផ្អែកតាមបញ្ជីផលិតផល ilectronic សម្រាប់សំណួររបស់អ្នក ខាងក្រោមនេះជាជម្រើសល្អបំផុត៖\n\n'
            '- [1] **Anker Soundcore Q45 Bluetooth Headphones** ($129.99) — កាសប៊្លូធូសថ្មកាន់បាន 50 ម៉ោង។'
        )

    fake_llm.stream = smart_stream

    kh_res = client.post(
        "/api/v1/chat",
        json={"query": "ខ្ញុំចង់ទិញកាសប៊្លូធូសក្រោម ២០០ ដុល្លារ", "method": "hybrid", "top_k": 5},
    )
    assert kh_res.status_code == 200
    kh_body = kh_res.json()
    assert kh_body["scope_reason"] == "ok"
    assert kh_body["verification_status"] == "verified"
    assert [p["product_id"] for p in kh_body["retrieved_products"]] == ["p2"]
    assert "Anker Soundcore Q45" in kh_body["answer"]
    assert "ផ្អែកតាម" in kh_body["answer"]
    # Original Khmer question was passed to the answering LLM
    assert "Question: ខ្ញុំចង់ទិញកាសប៊្លូធូសក្រោម ២០០ ដុល្លារ" in fake_llm.last_messages[-1]["content"]

    # 3. Khmer follow-up referencing prior Khmer turn
    followup_res = client.post(
        "/api/v1/chat/stream",
        json={
            "query": "មួយណាថោកជាងគេ?",
            "history": [{"role": "user", "content": "កាសស្តាប់ត្រចៀកឥតខ្សែ"}],
            "method": "hybrid",
            "top_k": 5,
        },
    )
    assert followup_res.status_code == 200
    events = _parse_sse(followup_res.text)
    done_payload = events[-1][1]
    assert done_payload["scope_reason"] == "ok"
    assert len(done_payload["retrieved_products"]) >= 1

    # 4. Khmer off-topic query -> refused in Khmer with 0 product cards
    off_res = client.post(
        "/api/v1/chat",
        json={"query": "របៀបធ្វើម្ហូបសម្លកកូរ", "method": "hybrid", "top_k": 5},
    )
    assert off_res.status_code == 200
    off_body = off_res.json()
    assert off_body["scope_reason"] == "off_topic"
    assert off_body["retrieved_products"] == []
    assert "ផលិតផលអេឡិចត្រូនិក" in off_body["answer"]

    # 5. Offline LLM -> glossary translates Khmer query + returns Khmer grounded fallback
    clear_translation_cache()
    offline_llm = FakeLLM(fail=True)
    fake_llm.stream = offline_llm.stream
    fb_res = client.post(
        "/api/v1/chat",
        json={"query": "ឧបករណ៍បំពងសំឡេងប៊្លូធូស", "method": "bm25", "top_k": 5},
    )
    assert fb_res.status_code == 200
    fb_body = fb_res.json()
    assert fb_body["used_fallback"] is True
    assert [p["product_id"] for p in fb_body["retrieved_products"]] == ["p4"]
    assert "ផ្អែកតាមបញ្ជីផលិតផល" in fb_body["answer"]


def test_spelling_corrector_fixes_typos_and_preserves_off_topic_and_models():
    from product_search_analysis.search.spelling import correct_query, damerau_levenshtein

    assert damerau_levenshtein("ipohne", "iphone") == 1
    assert damerau_levenshtein("iphoine", "iphone") == 1
    assert damerau_levenshtein("iphon", "iphone") == 1
    assert damerau_levenshtein("headphne", "headphone") == 1

    index, _ = _build_fixture_index()

    # Common typos are fixed cleanly
    for raw, expected_sub in (
        ("iphoine x", "iphone x"),
        ("iphon 15", "iphone 15"),
        ("headphne sony", "headphone sony"),
        ("wirless earbdus", "wireless earbuds"),
        ("blutooth speker", "bluetooth speaker"),
        ("samsng laptp", "samsung laptop"),
        ("snoy ipda", "sony ipad"),
    ):
        fixed, changes = correct_query(raw, index=index)
        assert fixed == expected_sub, f"{raw!r} -> {fixed!r} (expected {expected_sub!r})"
        assert changes

    # Model codes, prices, and off-topic words (including 4-letter traps like cake/cook) are never corrupted
    for clean in (
        "Sony WH-1000XM5",
        "usb-c charger under $50",
        "avenger doomdays",
        "minecraft",
        "chocolate cake",
        "cook rice",
    ):
        fixed, changes = correct_query(clean, index=index)
        assert fixed == clean, f"Unexpected modification: {clean!r} -> {fixed!r} ({changes})"
        assert changes == {}


def test_chat_handles_misspelled_product_queries(api_client):
    client, fake_llm = api_client
    fake_llm.chunks = [
        "Pick **[1] Sony WH-1000XM5 Wireless Noise Cancelling Headphones** ($349.99) "
        "or **[2] Anker Soundcore Q45 Bluetooth Headphones** ($129.99)."
    ]

    # Typo in both words ("wirless headphne") still retrieves headphones, guides user, & verifies
    res = client.post(
        "/api/v1/chat",
        json={"query": "wirless headphne", "method": "bm25", "top_k": 5},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["scope_reason"] == "ok"
    assert body["verification_status"] == "verified"
    assert body["corrected_query"] == "wireless headphone"
    assert body["spelling_corrections"] == {"wirless": "wireless", "headphne": "headphone"}
    assert "Did you mean **wireless headphone**?" in body["answer"]
    assert "`wirless`" in body["answer"] and "`headphne`" in body["answer"]
    assert set(p["product_id"] for p in body["retrieved_products"]) == {"p1", "p2"}

    # Streaming endpoint also streams the spelling guidance and emits metadata in sources & done
    stream_res = client.post(
        "/api/v1/chat/stream",
        json={"query": "headphne sony", "method": "bm25", "top_k": 5},
    )
    assert stream_res.status_code == 200
    events = _parse_sse(stream_res.text)
    sources_payload = events[0][1]
    done_payload = events[-1][1]
    assert sources_payload["corrected_query"] == "headphone sony"
    assert sources_payload["spelling_corrections"] == {"headphne": "headphone"}
    assert done_payload["corrected_query"] == "headphone sony"
    assert done_payload["answer"].startswith("Did you mean **headphone sony**? Showing results for **headphone** instead of `headphne`.")

    # Correctly spelled query has NO spelling guidance banner
    clean_res = client.post(
        "/api/v1/chat",
        json={"query": "wireless headphones", "method": "bm25", "top_k": 5},
    )
    assert clean_res.status_code == 200
    clean_body = clean_res.json()
    assert clean_body["corrected_query"] is None
    assert clean_body["spelling_corrections"] == {}
    assert "Did you mean" not in clean_body["answer"]


