"""Tests for the RAG pipeline: product details, prompt building, the Ollama client and ShopBot.

The search and the LLM are replaced by fakes, so no index, GPU or Ollama is needed.
"""
import json

import httpx
import pytest

from product_search_analysis.rag.bot import NO_RESULTS, ShopBot
from product_search_analysis.rag.details import export_files, load_details
from product_search_analysis.rag.llm import LLMError, OllamaLLM
from product_search_analysis.rag.prompt import build_messages, format_product


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def retrieve(self, query, method, top_k):
        self.calls.append((query, method, top_k))
        return self.hits[:top_k]


class FakeLLM:
    def __init__(self, pieces=("The ", "Galaxy A15 [1]", " fits.")):
        self.pieces = pieces
        self.messages = None

    def stream(self, messages):
        self.messages = messages
        yield from self.pieces


HITS = [
    {"rank": 1, "score": 0.9, "product_id": "p1", "title": "Samsung Galaxy A15", "price": 149.0},
    {"rank": 2, "score": 0.5, "product_id": "p2", "title": "Anker Power Bank", "price": None},
]
DETAILS = {
    "p1": {"product_id": "p1", "title": "old title", "description": "5000mAh battery, 6.5 inch screen",
           "specs": {"Battery": "5000 mAh", "Price (as shown)": "$ 149"}, "brand": "Samsung"},
}


# ---------- details.py ----------

def write_jsonl(path, products):
    path.write_text("\n".join(json.dumps(p) for p in products) + "\n", encoding="utf-8")


def test_load_details_newest_export_wins(tmp_path):
    write_jsonl(tmp_path / "products_amazon_2026-11-14_115023.jsonl", [{"product_id": "a", "price": 1}])
    write_jsonl(tmp_path / "products_2026-11-20_090000.jsonl", [{"product_id": "a", "price": 2}])
    write_jsonl(tmp_path / "products_ptc_computer_2026-11-01_000000.jsonl", [{"product_id": "b", "price": 3}])
    (tmp_path / "products_notes.jsonl").write_text("not an export", encoding="utf-8")

    assert [p.name for p in export_files(tmp_path)][-1] == "products_2026-11-20_090000.jsonl"
    details = load_details(tmp_path)
    assert details["a"]["price"] == 2 and details["b"]["price"] == 3


def test_load_details_without_exports_is_empty(tmp_path):
    assert load_details(tmp_path) == {}


# ---------- prompt.py ----------

def test_format_product_shows_details_and_skips_price_spec():
    text = format_product(1, {**DETAILS["p1"], **HITS[0]})
    assert text.startswith("[1] Samsung Galaxy A15")
    assert "Price: $149.00" in text and "Battery: 5000 mAh" in text and "5000mAh battery" in text
    assert "Price (as shown)" not in text


def test_format_product_handles_missing_fields_and_long_text():
    text = format_product(2, {"title": "X", "price": None, "description": "word " * 500})
    assert "Price: not listed" in text and "Brand: not listed" in text
    assert len(text.splitlines()[-1]) < 330 and text.endswith("…")


def test_format_product_falls_back_to_features():
    assert "Description: fast charging; 20000mAh" in format_product(
        1, {"title": "X", "features": ["fast charging", "20000mAh"]})


def test_build_messages_numbers_products_and_includes_question():
    system, user = build_messages("big battery?", [HITS[0], HITS[1]])
    assert system["role"] == "system" and "ONLY" in system["content"]
    assert "[1] Samsung Galaxy A15" in user["content"] and "[2] Anker Power Bank" in user["content"]
    assert user["content"].endswith("Question: big battery?")


# ---------- llm.py ----------

def ollama_client(lines, status=200):
    """An httpx client whose 'Ollama server' answers with the given JSON lines."""
    def handler(request):
        handler.payload = json.loads(request.content)
        return httpx.Response(status, text="\n".join(json.dumps(line) for line in lines))
    return httpx.Client(transport=httpx.MockTransport(handler)), handler


def test_ollama_streams_pieces_and_sends_speed_options():
    client, server = ollama_client([
        {"message": {"content": "Hello"}, "done": False},
        {"message": {"content": " there"}, "done": False},
        {"message": {"content": ""}, "done": True},
    ])
    llm = OllamaLLM(model="m", client=client)
    assert list(llm.stream([{"role": "user", "content": "hi"}], max_tokens=7)) == ["Hello", " there"]
    assert server.payload["model"] == "m" and server.payload["stream"] is True
    assert server.payload["options"]["num_predict"] == 7 and server.payload["keep_alive"]


def test_ollama_missing_model_explains_how_to_pull():
    client, _ = ollama_client([{"error": "model 'm' not found"}], status=404)
    with pytest.raises(LLMError, match="ollama pull m"):
        list(OllamaLLM(model="m", client=client).stream([]))


def test_ollama_not_running_gives_clear_error():
    def refuse(request):
        raise httpx.ConnectError("refused")
    llm = OllamaLLM(client=httpx.Client(transport=httpx.MockTransport(refuse)))
    with pytest.raises(LLMError, match="Is it running"):
        list(llm.stream([]))


# ---------- bot.py ----------

def test_answer_retrieves_adds_details_and_streams():
    retriever, llm, seen = FakeRetriever(HITS), FakeLLM(), []
    bot = ShopBot(retriever=retriever, llm=llm, details=DETAILS, method="bm25", top_k=2)

    result = bot.answer("big battery phone", on_chunk=seen.append)

    assert retriever.calls == [("big battery phone", "bm25", 2)]
    assert result.text == "The Galaxy A15 [1] fits." and "".join(seen) == result.text
    assert result.products[0]["title"] == "Samsung Galaxy A15"       # search result beats old export
    assert result.products[0]["description"].startswith("5000mAh")  # details were added
    assert "5000mAh battery" in llm.messages[1]["content"]
    assert set(result.timings) == {"retrieval", "first_token", "total"}
    assert result.timings["retrieval"] <= result.timings["first_token"] <= result.timings["total"]


def test_no_products_skips_the_llm():
    llm = FakeLLM()
    result = ShopBot(retriever=FakeRetriever([]), llm=llm, details={}).answer("zzz")
    assert result.text == NO_RESULTS and result.products == [] and llm.messages is None


def test_stream_yields_llm_pieces():
    bot = ShopBot(retriever=FakeRetriever(HITS), llm=FakeLLM(("a", "b")), details={})
    assert list(bot.stream("q")) == ["a", "b"]
    assert list(ShopBot(retriever=FakeRetriever([]), llm=FakeLLM(), details={}).stream("q")) == [NO_RESULTS]
