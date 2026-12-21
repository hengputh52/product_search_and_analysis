"""Automated evaluation suite for the ShopBot RAG pipeline.

Runs a curated set of in-domain, price-constrained, and off-topic questions
against a ``ShopBot`` instance and measures:

- Citation validity (all ``[n]`` references resolve to retrieved products)
- Price grounding (dollar amounts mentioned in the answer match retrieved prices)
- Rule compliance (word count <= 150 and recommended items <= 3)
- Off-topic abstention accuracy
- Latency (mean and p95 for retrieval, first token, and total answer time)

CLI usage::

    python -m product_search_analysis.rag.evaluate --offline
    python -m product_search_analysis.rag.evaluate --provider openai --json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from typing import Iterator

from product_search_analysis.rag.bot import NO_RESULTS, Answer, ShopBot
from product_search_analysis.rag.llm import create_llm

_CITATION_RE = re.compile(r"\[(\d+)\]")
_PRICE_RE = re.compile(r"\$\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
_LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+", re.MULTILINE)
_PRODUCT_BLOCK_RE = re.compile(r"(?m)^\[(\d+)\]\s+([^\n]+)\n([^\n]+)")
_META_PRICE_RE = re.compile(r"Price:\s*([^|\n]+)")

_ABSTENTION_PHRASES = (
    "couldn't find",
    "cannot find",
    "don't have",
    "do not have",
    "none of the",
    "no products",
    "not listed",
    "not available",
    "not in our catalog",
    "no matching products",
    "unable to find",
    "outside",
    "don't carry",
    "can only answer questions about",
    "only assist with consumer electronics",
)


@dataclass
class EvalCase:
    """One RAG evaluation question and its expected behavior."""

    question: str
    category: str = "in_domain"       # "in_domain" | "price_constrained" | "off_topic"
    expect_abstain: bool = False
    min_price: float | None = None
    max_price: float | None = None
    history: list[dict] | None = None


DEFAULT_EVAL_CASES: list[EvalCase] = [
    # In-domain shopping questions
    EvalCase(question="cheap phone with a big battery", category="in_domain"),
    EvalCase(question="something to listen to music while running", category="in_domain"),
    EvalCase(question="which power bank can charge a laptop?", category="in_domain"),
    EvalCase(question="bluetooth speaker for travel", category="in_domain"),
    EvalCase(question="wireless keyboard for office", category="in_domain"),
    # Price-constrained questions
    EvalCase(
        question="smartphone under $200",
        category="price_constrained",
        max_price=200.0,
    ),
    EvalCase(
        question="gaming laptop under $1000",
        category="price_constrained",
        max_price=1000.0,
    ),
    EvalCase(
        question="headphones between $20 and $100",
        category="price_constrained",
        min_price=20.0,
        max_price=100.0,
    ),
    # Off-topic abstention questions
    EvalCase(question="buy a car", category="off_topic", expect_abstain=True),
    EvalCase(question="how to cook fried rice", category="off_topic", expect_abstain=True),
    EvalCase(question="best pizza recipe in italy", category="off_topic", expect_abstain=True),
    EvalCase(question="flights to tokyo tomorrow", category="off_topic", expect_abstain=True),
]


def _is_numeric_price(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_citations(text: str, n_products: int) -> dict:
    """Validate ``[n]`` product citations in ``text`` against ``1..n_products``."""
    raw = sorted({int(match.group(1)) for match in _CITATION_RE.finditer(text or "")})
    valid = [n for n in raw if 1 <= n <= n_products]
    invalid = [n for n in raw if n < 1 or n > n_products]
    has_citation = bool(raw)
    all_valid = not invalid
    return {
        "cited": raw,
        "valid": valid,
        "invalid": invalid,
        "has_citation": has_citation,
        "all_valid": all_valid,
        "citation_valid": all_valid and has_citation,
        "recommended_count": len(valid),
    }


def check_price_grounding(
    text: str,
    products: list[dict],
    tolerance: float = 1.0,
) -> dict:
    """Verify every ``$X`` price mentioned in ``text`` matches a retrieved product price."""
    mentioned_prices = [
        float(match.group(1).replace(",", ""))
        for match in _PRICE_RE.finditer(text or "")
    ]
    product_prices = [
        float(p["price"])
        for p in products
        if _is_numeric_price(p.get("price"))
    ]

    grounded_prices: list[float] = []
    ungrounded_prices: list[float] = []
    for mp in mentioned_prices:
        if any(abs(mp - pp) <= tolerance for pp in product_prices):
            grounded_prices.append(mp)
        else:
            ungrounded_prices.append(mp)

    all_grounded = not ungrounded_prices
    grounded_rate = (
        1.0 if not mentioned_prices else len(grounded_prices) / len(mentioned_prices)
    )
    return {
        "mentioned_prices": mentioned_prices,
        "grounded_prices": grounded_prices,
        "ungrounded_prices": ungrounded_prices,
        "all_grounded": all_grounded,
        "grounded_rate": grounded_rate,
    }


def check_rule_compliance(
    text: str,
    n_products: int,
    max_words: int = 150,
    max_recommendations: int = 3,
) -> dict:
    """Check brevity (word limit) and recommendation-count rules."""
    body = text or ""
    word_count = len(body.split())
    within_word_limit = word_count <= max_words

    cite_info = check_citations(body, n_products)
    if cite_info["valid"]:
        recommended_count = len(cite_info["valid"])
    else:
        list_lines = len(_LIST_ITEM_RE.findall(body))
        recommended_count = list_lines if list_lines >= 2 else 0

    within_rec_limit = recommended_count <= max_recommendations
    return {
        "word_count": word_count,
        "within_word_limit": within_word_limit,
        "recommended_count": recommended_count,
        "within_rec_limit": within_rec_limit,
        "compliant": within_word_limit and within_rec_limit,
    }


def is_abstention(answer: Answer) -> bool:
    """Return True when ``answer`` declined to recommend products."""
    text = (answer.text or "").strip()
    if getattr(answer, "refused", False) and not answer.products:
        return True
    if not answer.products and text == NO_RESULTS:
        return True

    cite_info = check_citations(text, len(answer.products))
    if not cite_info["valid"]:
        normalized = text.lower().replace("\u2019", "'")
        if any(phrase in normalized for phrase in _ABSTENTION_PHRASES):
            return True
    return False


def percentile(values: list[float], p: float) -> float:
    """Compute linear-interpolation percentile ``p`` (0..100) without external deps."""
    if not values:
        return 0.0
    clamped = max(0.0, min(100.0, float(p)))
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (clamped / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate_answer(
    case: EvalCase,
    answer: Answer,
    price_tolerance: float = 1.0,
) -> dict:
    """Score a single ``(EvalCase, Answer)`` pair using all pure verifiers."""
    n_products = len(answer.products)
    citations = check_citations(answer.text, n_products)
    price_grounding = check_price_grounding(
        answer.text,
        answer.products,
        tolerance=price_tolerance,
    )
    rules = check_rule_compliance(answer.text, n_products)
    abstained = is_abstention(answer)
    abstention_correct = abstained if case.expect_abstain else not abstained
    timings = dict(answer.timings or {})

    return {
        "question": case.question,
        "category": case.category,
        "expect_abstain": case.expect_abstain,
        "n_products": n_products,
        "word_count": rules["word_count"],
        "abstained": abstained,
        "abstention_correct": abstention_correct,
        "citations": citations,
        "price_grounding": price_grounding,
        "rules": rules,
        "timings": timings,
    }


def evaluate_bot(
    bot: ShopBot,
    cases: list[EvalCase] | None = None,
    price_tolerance: float = 1.0,
) -> dict:
    """Evaluate ``bot`` across ``cases`` (defaults to ``DEFAULT_EVAL_CASES``).

    Rate metrics (``citation_valid_rate``, ``price_grounding_rate``,
    ``rule_compliance_rate``) are averaged over non-abstention cases.
    ``abstention_accuracy`` is averaged over ``expect_abstain`` cases
    (returning ``0.0`` when none are present). Latency statistics are
    computed over all evaluated cases.
    """
    eval_cases = DEFAULT_EVAL_CASES if cases is None else cases
    results: list[dict] = []

    for case in eval_cases:
        if case.history is not None:
            answer = bot.answer(case.question, history=case.history)
        else:
            answer = bot.answer(case.question)
        results.append(evaluate_answer(case, answer, price_tolerance=price_tolerance))

    answered = [r for r in results if not r["expect_abstain"]]
    off_topic = [r for r in results if r["expect_abstain"]]

    latency: dict[str, dict[str, float]] = {}
    for metric in ("retrieval", "first_token", "total"):
        vals = [
            float(r["timings"][metric])
            for r in results
            if _is_numeric_price(r["timings"].get(metric))
        ]
        latency[metric] = {
            "mean": _mean(vals),
            "p95": percentile(vals, 95.0),
        }

    summary = {
        "total_cases": len(results),
        "answered_cases": len(answered),
        "off_topic_cases": len(off_topic),
        "citation_valid_rate": _mean(
            [1.0 if r["citations"]["citation_valid"] else 0.0 for r in answered]
        ),
        "price_grounding_rate": _mean(
            [1.0 if r["price_grounding"]["all_grounded"] else 0.0 for r in answered]
        ),
        "rule_compliance_rate": _mean(
            [1.0 if r["rules"]["compliant"] else 0.0 for r in answered]
        ),
        "abstention_accuracy": _mean(
            [1.0 if r["abstained"] else 0.0 for r in off_topic]
        ),
        "latency": latency,
    }
    return {"results": results, "summary": summary}


class DeterministicEvalLLM:
    """Offline stand-in LLM that extracts grounded answers directly from the prompt."""

    provider = "offline-eval"
    model = "deterministic"

    def stream(
        self,
        messages: list[dict],
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        del max_tokens
        content = str(messages[-1].get("content", "")) if messages else ""
        context_text = content
        if "Products:" in context_text:
            context_text = context_text.split("Products:", 1)[1]
        if "\n\nQuestion:" in context_text:
            context_text = context_text.rsplit("\n\nQuestion:", 1)[0]

        blocks = _PRODUCT_BLOCK_RE.findall(context_text)
        if not blocks:
            yield "I couldn't find any matching products in our catalog for that request."
            return

        lines: list[str] = []
        for num, raw_title, meta in blocks[:2]:
            title_words = raw_title.strip().split()
            short_title = " ".join(title_words[:10])
            if len(title_words) > 10:
                short_title += "…"
            price_match = _META_PRICE_RE.search(meta)
            price_str = price_match.group(1).strip() if price_match else "not listed"
            lines.append(
                f"- [{num}] {short_title} ({price_str}) matches your request from the catalog."
            )

        yield "Top matches:\n" + "\n".join(lines)


def _yn(flag: bool) -> str:
    return "PASS" if flag else "FAIL"


def format_report(report: dict) -> str:
    """Format an evaluation report dictionary into a readable CLI summary."""
    results = report.get("results") or []
    summary = report.get("summary") or {}
    latency = summary.get("latency") or {}

    header = (
        f"{'Status':<6} {'Category':<18} {'Prod':>4} {'Words':>5} "
        f"{'Cite':<5} {'Price':<5} {'Rule':<5} {'Abst':<5} {'Total':>7}  Question"
    )
    divider = "-" * len(header)
    lines = [header, divider]

    for r in results:
        total_t = r.get("timings", {}).get("total")
        total_str = f"{float(total_t):.3f}s" if _is_numeric_price(total_t) else "  n/a "
        if r["expect_abstain"]:
            ok = bool(r["abstention_correct"])
            cite_s = "-"
            price_s = "-"
            rule_s = "-"
            abst_s = "YES" if r["abstained"] else "NO"
        else:
            ok = (
                bool(r["citations"]["citation_valid"])
                and bool(r["price_grounding"]["all_grounded"])
                and bool(r["rules"]["compliant"])
                and not bool(r["abstained"])
            )
            cite_s = _yn(bool(r["citations"]["citation_valid"]))
            price_s = _yn(bool(r["price_grounding"]["all_grounded"]))
            rule_s = _yn(bool(r["rules"]["compliant"]))
            abst_s = "YES" if r["abstained"] else "NO"

        lines.append(
            f"{_yn(ok):<6} {r['category']:<18} {r['n_products']:>4} {r['word_count']:>5} "
            f"{cite_s:<5} {price_s:<5} {rule_s:<5} {abst_s:<5} {total_str:>7}  {r['question']}"
        )

    lines.extend(
        [
            "",
            "Summary Scorecard",
            "-----------------",
            f"Total cases          : {summary.get('total_cases', 0)} "
            f"(answered={summary.get('answered_cases', 0)}, off_topic={summary.get('off_topic_cases', 0)})",
            f"Citation valid rate  : {summary.get('citation_valid_rate', 0.0) * 100:.1f}%",
            f"Price grounding rate : {summary.get('price_grounding_rate', 0.0) * 100:.1f}%",
            f"Rule compliance rate : {summary.get('rule_compliance_rate', 0.0) * 100:.1f}%",
            f"Abstention accuracy  : {summary.get('abstention_accuracy', 0.0) * 100:.1f}%",
            "",
            "Latency (seconds)",
            "-----------------",
        ]
    )
    for metric in ("retrieval", "first_token", "total"):
        stats = latency.get(metric) or {}
        lines.append(
            f"{metric:<12}: mean={stats.get('mean', 0.0):.3f}s  p95={stats.get('p95', 0.0):.3f}s"
        )
    return "\n".join(lines)


def _parse_min_score(raw: str) -> float | None:
    text = raw.strip().lower()
    if text in ("none", "null", "off"):
        return None
    return float(raw)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``python -m product_search_analysis.rag.evaluate``."""
    from product_search_analysis import config as cfg

    default_method = cfg.RAG_METHOD
    default_top_k = cfg.RAG_TOP_K
    default_min_score = getattr(cfg, "RAG_MIN_DENSE_SCORE", 0.30)

    parser = argparse.ArgumentParser(description="Evaluate ShopBot RAG answers.")
    parser.add_argument("--method", default=default_method, help="Retrieval ranking method.")
    parser.add_argument("--top-k", type=int, default=default_top_k, help="Number of products retrieved.")
    parser.add_argument(
        "--min-score",
        type=_parse_min_score,
        default=default_min_score,
        help="Minimum dense similarity score to answer (or 'none' to disable).",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "openai", "ollama"),
        default=None,
        help="LLM provider override.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use DeterministicEvalLLM instead of calling a live LLM.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full evaluation report as JSON.",
    )
    args = parser.parse_args(argv)

    llm = DeterministicEvalLLM() if args.offline else create_llm(provider=args.provider)
    bot = ShopBot(
        llm=llm,
        method=args.method,
        top_k=args.top_k,
        min_score=args.min_score,
    )
    report = evaluate_bot(bot)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))


if __name__ == "__main__":
    main()
