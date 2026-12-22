"""ShopBot: the RAG pipeline in one class.

    1. Retrieve  find the best products for the question (ranking/retrieve.py, hybrid by default)
    2. Augment   add their full details and put them in the prompt (details.py, prompt.py)
    3. Generate  the LLM writes an answer from those products only (llm.py)

Every answer records how long each step took (Answer.timings, in seconds):
    retrieval     search time
    first_token   question -> first answer word on screen (what the user "feels")
    total         question -> complete answer
"""
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

from product_search_analysis.config import (
    HYBRID_CANDIDATES,
    RAG_METHOD,
    RAG_MIN_DENSE_SCORE,
    RAG_TOP_K,
)
from product_search_analysis.rag.details import load_details
from product_search_analysis.rag.filters import (
    apply_constraints,
    has_hard_constraints,
    parse_constraints,
)
from product_search_analysis.rag.guardrails import (
    VerificationReport,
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
from product_search_analysis.rag.llm import create_llm
from product_search_analysis.rag.prompt import build_messages
from product_search_analysis.search.spelling import correct_query, format_spelling_notice

NO_RESULTS = ("Sorry, I couldn't find any products for that. "
              "Try naming the kind of product, e.g. \"wireless earbuds\" or \"gaming laptop\".")

_FOLLOW_UP_CUES = (
    "which one", "which ones", "that one", "those", "these", "them",
    "it", "its", "they", "their", "any other", "what else", "anything else",
    "the first", "the second", "the third", "cheaper", "lighter", "better",
    "smaller", "bigger", "longer", "faster", "more expensive",
)

_FOLLOW_UP_STARTS = (
    "what about", "how about", "and", "also", "or", "what if",
    "can it", "does it", "do they", "is it", "are they", "compare",
    "under", "over", "below", "above", "between", "with", "without", "for",
)

_CATEGORY_NOUNS = (
    "laptop", "laptops", "phone", "phones", "smartphone", "smartphones",
    "tablet", "tablets", "headphones", "headphone", "earbuds", "earbud",
    "earphones", "earphone", "speaker", "speakers", "tv", "tvs", "television",
    "monitor", "monitors", "camera", "cameras", "watch", "watches",
    "smartwatch", "powerbank", "power bank", "charger", "chargers",
    "keyboard", "keyboards", "printer", "printers", "desktop", "desktops",
    "mouse", "cable", "cables", "case", "cases", "mini pc",
    "e-reader", "ereader", "kindle", "handheld",
)

_CUE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(c) for c in sorted(_FOLLOW_UP_CUES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_START_RE = re.compile(
    r"^\s*(?:" + "|".join(re.escape(p) for p in sorted(_FOLLOW_UP_STARTS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_CATEGORY_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(n) for n in sorted(_CATEGORY_NOUNS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _is_follow_up(text: str) -> bool:
    """Return True when a user turn looks like a follow-up rather than a standalone topic."""
    if not text:
        return False
    if _CUE_RE.search(text) or _START_RE.search(text):
        return True
    return len(text.split()) <= 4 and not _CATEGORY_RE.search(text)


def contextualize_query(question: str, history: list[dict] | None) -> str:
    """Prepend the most recent anchor user topic when `question` looks like a follow-up."""
    q = (question or "").strip()
    if not q or not history:
        return q
    prior_users = [
        str(msg.get("content") or "").strip()
        for msg in history
        if isinstance(msg, dict) and msg.get("role") == "user" and str(msg.get("content") or "").strip()
    ]
    if not prior_users or not _is_follow_up(q):
        return q
    anchor = next((u for u in reversed(prior_users) if not _is_follow_up(u)), prior_users[-1])
    if anchor.lower() in q.lower():
        return q
    return f"{anchor} {q}"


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
                 provider: str | None = None,
                 min_score: float | None = RAG_MIN_DENSE_SCORE,
                 guardrails: bool = True):
        if retriever is None:
            # Imported here so the RAG code (and its tests) load without the search index.
            from product_search_analysis.ranking.retrieve import get_retriever
            retriever = get_retriever()
        self.retriever = retriever
        self.llm = llm or create_llm(provider=provider)
        self.details = load_details() if details is None else details
        self.method = method
        self.top_k = top_k
        self.min_score = min_score
        self.guardrails = guardrails

    # ---------- 1 + 2: retrieve and add details ----------

    def _apply_confidence_gate(self, query: str, hits: list[dict]) -> list[dict]:
        """Drop off-topic hits whose dense cosine similarity falls below `self.min_score`."""
        if self.min_score is None or not hits:
            return hits
        if self.method == "dense":
            gated = []
            for hit in hits:
                score = hit["dense_score"] if hit.get("dense_score") is not None else hit.get("score")
                if score is not None and score >= self.min_score:
                    gated.append(hit)
            return gated
        if self.method == "hybrid":
            if any(hit.get("dense_score") is not None for hit in hits):
                return [
                    hit for hit in hits
                    if hit.get("dense_score") is not None and hit["dense_score"] >= self.min_score
                ]
            ranker_fn = getattr(self.retriever, "ranker", None)
            if not callable(ranker_fn):
                return hits
            try:
                dense_ranker = ranker_fn("dense")
                dense_hits = dense_ranker.search(query, max(HYBRID_CANDIDATES, len(hits) * 4))
            except Exception:
                return hits
            dense_scores = {doc_id: float(score) for doc_id, score in dense_hits}
            gated = []
            for hit in hits:
                pid = hit["product_id"]
                score = dense_scores.get(pid, -1.0)
                if score >= self.min_score:
                    gated.append({**hit, "dense_score": score})
            return gated
        return hits

    def _translate_for_search(self, text: str) -> str:
        if not has_khmer(text):
            return (text or "").strip()
        return translate_khmer_query(text, llm=self.llm)

    def _effective_query(self, question: str, history: list[dict] | None = None) -> tuple[str, str, dict[str, str]]:
        """Return (normalized_question, effective_retrieval_query, spelling_changes)."""
        raw_lower = (question or "").strip().lower()
        search_q = self._translate_for_search(question)
        search_q, raw_changes = correct_query(search_q, index=getattr(self.retriever, "index", None))
        changes = {w: r for w, r in raw_changes.items() if w.lower() in raw_lower}
        translated_history = None
        if history:
            translated_history = [
                {
                    **msg,
                    "content": correct_query(
                        self._translate_for_search(str(msg.get("content") or "")),
                        index=getattr(self.retriever, "index", None),
                    )[0]
                    if msg.get("role") == "user"
                    else msg.get("content", ""),
                }
                if isinstance(msg, dict)
                else msg
                for msg in history
            ]
        return search_q, contextualize_query(search_q, translated_history), changes

    def find_products(
        self,
        question: str,
        history: list[dict] | None = None,
        *,
        effective_query: str | None = None,
    ) -> list[dict]:
        """The top products for the question, each with its full details."""
        if effective_query is None:
            _, effective_query, _ = self._effective_query(question, history)
        constraints = parse_constraints(effective_query)
        fetch_k = self.top_k * 4 if has_hard_constraints(constraints) else self.top_k
        hits = self.retriever.retrieve(effective_query, self.method, fetch_k)
        hits = self._apply_confidence_gate(effective_query, hits)
        if not hits:
            return []
        # Search fields (rank, score, price, ...) win over the exported copy; the export adds
        # description, specs and features.
        enriched = [{**self.details.get(hit["product_id"], {}), **hit} for hit in hits]
        if has_hard_constraints(constraints):
            enriched = apply_constraints(enriched, constraints)
        return enriched[:self.top_k]

    # ---------- 3: generate ----------

    def answer(self, question: str, on_chunk: Callable[[str], None] | None = None,
               history: list[dict] | None = None) -> Answer:
        """Answer one question. `on_chunk` gets each piece of text as it arrives (for streaming)."""
        start = time.perf_counter()
        is_khmer = has_khmer(question)
        no_results_msg = KHMER_NO_RESULTS if is_khmer else NO_RESULTS

        if self.guardrails:
            intent = localize_scope_check(check_query_intent(question), is_khmer=is_khmer)
            if not intent.allowed:
                refusal = intent.refusal_message or no_results_msg
                if on_chunk:
                    on_chunk(refusal)
                elapsed = time.perf_counter() - start
                timings = {"retrieval": 0.0, "first_token": elapsed, "total": elapsed}
                report = VerificationReport(status="refused", grounded=False, sanitized_answer=refusal)
                return Answer(question, refusal, [], timings, verification=report,
                              refused=True, scope_reason=intent.reason)

        search_q, effective_query, spelling_changes = self._effective_query(question, history)
        corrected_display = search_q if (spelling_changes and not is_khmer) else None
        spelling_notice = (
            format_spelling_notice(corrected_display or effective_query, spelling_changes, is_khmer=is_khmer)
            if spelling_changes
            else ""
        )
        answer_prefix = f"{spelling_notice}\n\n" if spelling_notice else ""
        llm_question = corrected_display or question
        if self.guardrails and is_khmer and search_q != (question or "").strip():
            translated_intent = localize_scope_check(check_query_intent(search_q), is_khmer=True)
            if not translated_intent.allowed:
                refusal = translated_intent.refusal_message or no_results_msg
                if on_chunk:
                    on_chunk(refusal)
                elapsed = time.perf_counter() - start
                timings = {"retrieval": 0.0, "first_token": elapsed, "total": elapsed}
                report = VerificationReport(status="refused", grounded=False, sanitized_answer=refusal)
                return Answer(question, refusal, [], timings, verification=report,
                              refused=True, scope_reason=translated_intent.reason)

        products = self.find_products(question, history=history, effective_query=effective_query)
        timings = {"retrieval": time.perf_counter() - start}

        skip_dense_regating = self.method == "dense" and any(p.get("dense_score") is not None for p in products)
        if self.guardrails and products and not skip_dense_regating:
            scope, products = filter_and_gate_products(
                effective_query, products, method=self.method, retriever=self.retriever,
                has_history=bool(history),
                min_dense_score=self.min_score if self.min_score is not None else -1.0,
            )
            if not scope.allowed:
                scope = localize_scope_check(scope, is_khmer=is_khmer)
                refusal = scope.refusal_message or no_results_msg
                if on_chunk:
                    on_chunk(refusal)
                timings["first_token"] = timings["total"] = time.perf_counter() - start
                report = VerificationReport(status="refused", grounded=False, sanitized_answer=refusal)
                return Answer(question, refusal, [], timings, verification=report,
                              refused=True, scope_reason=scope.reason)

        if not products:                     # nothing to talk about: skip the LLM (instant answer)
            final_no_results = f"{answer_prefix}{no_results_msg}" if answer_prefix else no_results_msg
            if on_chunk:
                on_chunk(final_no_results)
            timings["first_token"] = timings["total"] = time.perf_counter() - start
            report = VerificationReport(status="refused", grounded=False, sanitized_answer=final_no_results)
            return Answer(question, final_no_results, [], timings, verification=report,
                          refused=True, scope_reason="low_relevance")

        pieces = []
        if answer_prefix:
            timings["first_token"] = time.perf_counter() - start
            pieces.append(answer_prefix)
            if on_chunk:
                on_chunk(answer_prefix)
        messages = build_messages(
            llm_question,
            products,
            history=history,
            spec_query=effective_query if effective_query != (llm_question or "").strip() else None,
        )
        for piece in self.llm.stream(messages):
            if "first_token" not in timings:
                timings["first_token"] = time.perf_counter() - start
            pieces.append(piece)
            if on_chunk:
                on_chunk(piece)
        timings["total"] = time.perf_counter() - start
        timings.setdefault("first_token", timings["total"])
        raw_text = "".join(pieces).strip()
        if self.guardrails:
            verify_q = f"{question} {effective_query}" if (is_khmer or spelling_changes) else question
            report = verify_answer(raw_text, products, query=verify_q)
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

    def stream(self, question: str, history: list[dict] | None = None) -> Iterator[str]:
        """The answer as a stream of text pieces, e.g. for a web API that streams to the browser."""
        is_khmer = has_khmer(question)
        no_results_msg = KHMER_NO_RESULTS if is_khmer else NO_RESULTS
        if self.guardrails:
            intent = localize_scope_check(check_query_intent(question), is_khmer=is_khmer)
            if not intent.allowed:
                yield intent.refusal_message or no_results_msg
                return
        search_q, effective_query, spelling_changes = self._effective_query(question, history)
        corrected_display = search_q if (spelling_changes and not is_khmer) else None
        spelling_notice = (
            format_spelling_notice(corrected_display or effective_query, spelling_changes, is_khmer=is_khmer)
            if spelling_changes
            else ""
        )
        answer_prefix = f"{spelling_notice}\n\n" if spelling_notice else ""
        llm_question = corrected_display or question
        if self.guardrails and is_khmer and search_q != (question or "").strip():
            translated_intent = localize_scope_check(check_query_intent(search_q), is_khmer=True)
            if not translated_intent.allowed:
                yield translated_intent.refusal_message or no_results_msg
                return
        products = self.find_products(question, history=history, effective_query=effective_query)
        skip_dense_regating = self.method == "dense" and any(p.get("dense_score") is not None for p in products)
        if self.guardrails and products and not skip_dense_regating:
            scope, products = filter_and_gate_products(
                effective_query, products, method=self.method, retriever=self.retriever,
                has_history=bool(history),
                min_dense_score=self.min_score if self.min_score is not None else -1.0,
            )
            if not scope.allowed:
                scope = localize_scope_check(scope, is_khmer=is_khmer)
                yield scope.refusal_message or no_results_msg
                return
        if not products:
            yield f"{answer_prefix}{no_results_msg}" if answer_prefix else no_results_msg
            return
        if answer_prefix:
            yield answer_prefix
        yield from self.llm.stream(
            build_messages(
                llm_question,
                products,
                history=history,
                spec_query=effective_query if effective_query != (llm_question or "").strip() else None,
            )
        )

    def warm_up(self) -> None:
        """Load the search models and the LLM now, so the first user does not wait for loading."""
        self.find_products("warm up")
        if hasattr(self.llm, "warm_up"):
            self.llm.warm_up()
