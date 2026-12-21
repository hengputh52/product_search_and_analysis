"""ShopBot: the RAG pipeline in one class.

    1. Retrieve  find the best products for the question (ranking/retrieve.py, hybrid by default)
    2. Augment   add their full details and put them in the prompt (details.py, prompt.py)
    3. Generate  the LLM writes an answer from those products only (llm.py)

Every answer records how long each step took (Answer.timings, in seconds):
    retrieval     search time
    first_token   question -> first answer word on screen (what the user "feels")
    total         question -> complete answer
"""
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

from product_search_analysis.config import RAG_METHOD, RAG_TOP_K
from product_search_analysis.rag.details import load_details
from product_search_analysis.rag.guardrails import (
    VerificationReport,
    align_products_with_answer,
    check_query_intent,
    filter_and_gate_products,
    verify_answer,
)
from product_search_analysis.rag.llm import create_llm
from product_search_analysis.rag.prompt import build_messages

NO_RESULTS = ("Sorry, I couldn't find any products for that. "
              "Try naming the kind of product, e.g. \"wireless earbuds\" or \"gaming laptop\".")


@dataclass
class Answer:
    question: str
    text: str
    products: list[dict]                       # what the LLM was shown; [1] in the text = products[0]
    timings: dict[str, float] = field(default_factory=dict)
    verification: VerificationReport | None = None
    refused: bool = False
    scope_reason: str = "ok"


class ShopBot:
    """Answer shopping questions from our product data.

    Everything slow (index, embeddings, product details, the LLM) is loaded once and reused,
    so create one ShopBot and ask it many questions. Tests pass fakes for retriever/llm/details.
    """

    def __init__(self, retriever=None, llm=None, details: dict | None = None,
                 method: str = RAG_METHOD, top_k: int = RAG_TOP_K,
                 provider: str | None = None, guardrails: bool = True):
        if retriever is None:
            # Imported here so the RAG code (and its tests) load without the search index.
            from product_search_analysis.ranking.retrieve import get_retriever
            retriever = get_retriever()
        self.retriever = retriever
        self.llm = llm or create_llm(provider=provider)
        self.details = load_details() if details is None else details
        self.method = method
        self.top_k = top_k
        self.guardrails = guardrails

    # ---------- 1 + 2: retrieve and add details ----------

    def find_products(self, question: str) -> list[dict]:
        """The top products for the question, each with its full details."""
        hits = self.retriever.retrieve(question, self.method, self.top_k)
        # Search fields (rank, score, price, ...) win over the exported copy; the export adds
        # description, specs and features.
        return [{**self.details.get(hit["product_id"], {}), **hit} for hit in hits]

    # ---------- 3: generate ----------

    def answer(self, question: str, on_chunk: Callable[[str], None] | None = None) -> Answer:
        """Answer one question. `on_chunk` gets each piece of text as it arrives (for streaming)."""
        start = time.perf_counter()

        if self.guardrails:
            intent = check_query_intent(question)
            if not intent.allowed:
                refusal = intent.refusal_message or NO_RESULTS
                if on_chunk:
                    on_chunk(refusal)
                elapsed = time.perf_counter() - start
                timings = {"retrieval": 0.0, "first_token": elapsed, "total": elapsed}
                report = VerificationReport(status="refused", grounded=False, sanitized_answer=refusal)
                return Answer(question, refusal, [], timings, verification=report,
                              refused=True, scope_reason=intent.reason)

        products = self.find_products(question)
        timings = {"retrieval": time.perf_counter() - start}

        if self.guardrails and products:
            scope, products = filter_and_gate_products(
                question, products, method=self.method, retriever=self.retriever
            )
            if not scope.allowed:
                refusal = scope.refusal_message or NO_RESULTS
                if on_chunk:
                    on_chunk(refusal)
                timings["first_token"] = timings["total"] = time.perf_counter() - start
                report = VerificationReport(status="refused", grounded=False, sanitized_answer=refusal)
                return Answer(question, refusal, [], timings, verification=report,
                              refused=True, scope_reason=scope.reason)

        if not products:                     # nothing to talk about: skip the LLM (instant answer)
            if on_chunk:
                on_chunk(NO_RESULTS)
            timings["first_token"] = timings["total"] = time.perf_counter() - start
            report = VerificationReport(status="refused", grounded=False, sanitized_answer=NO_RESULTS)
            return Answer(question, NO_RESULTS, [], timings, verification=report,
                          refused=True, scope_reason="low_relevance")

        pieces = []
        for piece in self.llm.stream(build_messages(question, products)):
            if not pieces:
                timings["first_token"] = time.perf_counter() - start
            pieces.append(piece)
            if on_chunk:
                on_chunk(piece)
        timings["total"] = time.perf_counter() - start
        timings.setdefault("first_token", timings["total"])
        raw_text = "".join(pieces).strip()
        if self.guardrails:
            report = verify_answer(raw_text, products, query=question)
            aligned_text, aligned_products, aligned_cited = align_products_with_answer(
                report.sanitized_answer, products
            )
            report.sanitized_answer = aligned_text
            report.cited_indices = aligned_cited
            if not aligned_products:
                report.grounded = False
                report.status = "refused"
            return Answer(question, aligned_text, aligned_products, timings, verification=report)
        return Answer(question, raw_text, products, timings)

    def stream(self, question: str) -> Iterator[str]:
        """The answer as a stream of text pieces, e.g. for a web API that streams to the browser."""
        if self.guardrails:
            intent = check_query_intent(question)
            if not intent.allowed:
                yield intent.refusal_message or NO_RESULTS
                return
        products = self.find_products(question)
        if self.guardrails and products:
            scope, products = filter_and_gate_products(
                question, products, method=self.method, retriever=self.retriever
            )
            if not scope.allowed:
                yield scope.refusal_message or NO_RESULTS
                return
        if not products:
            yield NO_RESULTS
            return
        yield from self.llm.stream(build_messages(question, products))

    def warm_up(self) -> None:
        """Load the search models and the LLM now, so the first user does not wait for loading."""
        self.find_products("warm up")
        if hasattr(self.llm, "warm_up"):
            self.llm.warm_up()
