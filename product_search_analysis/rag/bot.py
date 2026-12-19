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


class ShopBot:
    """Answer shopping questions from our product data.

    Everything slow (index, embeddings, product details, the LLM) is loaded once and reused,
    so create one ShopBot and ask it many questions. Tests pass fakes for retriever/llm/details.
    """

    def __init__(self, retriever=None, llm=None, details: dict | None = None,
                 method: str = RAG_METHOD, top_k: int = RAG_TOP_K,
                 provider: str | None = None):
        if retriever is None:
            # Imported here so the RAG code (and its tests) load without the search index.
            from product_search_analysis.ranking.retrieve import get_retriever
            retriever = get_retriever()
        self.retriever = retriever
        self.llm = llm or create_llm(provider=provider)
        self.details = load_details() if details is None else details
        self.method = method
        self.top_k = top_k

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
        products = self.find_products(question)
        timings = {"retrieval": time.perf_counter() - start}

        if not products:                     # nothing to talk about: skip the LLM (instant answer)
            if on_chunk:
                on_chunk(NO_RESULTS)
            timings["first_token"] = timings["total"] = time.perf_counter() - start
            return Answer(question, NO_RESULTS, [], timings)

        pieces = []
        for piece in self.llm.stream(build_messages(question, products)):
            if not pieces:
                timings["first_token"] = time.perf_counter() - start
            pieces.append(piece)
            if on_chunk:
                on_chunk(piece)
        timings["total"] = time.perf_counter() - start
        timings.setdefault("first_token", timings["total"])
        return Answer(question, "".join(pieces).strip(), products, timings)

    def stream(self, question: str) -> Iterator[str]:
        """The answer as a stream of text pieces, e.g. for a web API that streams to the browser."""
        products = self.find_products(question)
        if not products:
            yield NO_RESULTS
            return
        yield from self.llm.stream(build_messages(question, products))

    def warm_up(self) -> None:
        """Load the search models and the LLM now, so the first user does not wait for loading."""
        self.find_products("warm up")
        if hasattr(self.llm, "warm_up"):
            self.llm.warm_up()
