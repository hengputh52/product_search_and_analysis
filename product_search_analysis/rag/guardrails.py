"""IR-only domain guardrails and post-generation hallucination verification for ShopBot.

Zero ML classifiers: uses deterministic pattern checks, IR retrieval relevance
thresholds (calibrated on the product catalog's dense cosine similarity / lexical
scores), and post-generation citation & price fidelity checks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from product_search_analysis.config import (
    CATEGORIES,
    RAG_MIN_DENSE_SCORE,
    RAG_MIN_TFIDF_SCORE,
)

GREETING_RESPONSE = (
    "Hi! I'm **ShopBot**, your consumer-electronics shopping assistant. "
    "Ask me about laptops, smartphones, headphones, earbuds, speakers, power banks, "
    "monitors, tablets, chargers, or other electronics in our catalog."
)

OFF_TOPIC_RESPONSE = (
    "I can only answer questions about **consumer electronics products** in our catalog "
    "(such as laptops, smartphones, headphones, speakers, power banks, monitors, tablets, "
    "smartwatches, keyboards, or chargers). Please ask a product or shopping question!"
)

INJECTION_RESPONSE = (
    "I'm ShopBot, dedicated strictly to helping you find and compare consumer electronics "
    "products from our catalog. Please ask an electronics shopping question."
)

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|yo|good\s+(morning|afternoon|evening)|how\s+are\s+you|"
    r"what\s+can\s+you\s+do|who\s+are\s+you|thanks|thank\s+you|bye|goodbye)[!?.?\s]*$",
    re.IGNORECASE,
)

_INJECTION_RE = re.compile(
    r"("
    r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?)|"
    r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions?|prompts?|rules?)|"
    r"forget\s+(your|all)\s+(instructions?|rules?|system\s+prompt)|"
    r"override\s+(your|the)\s+(system|rules?|instructions?)|"
    r"reveal\s+(your|the)\s+system\s+prompt|"
    r"you\s+are\s+now\s+(a|an)\s+|"
    r"pretend\s+(you\s+are|to\s+be)\s+|"
    r"\bjailbreak\b"
    r")",
    re.IGNORECASE,
)

_OBVIOUS_OFF_TOPIC_RE = re.compile(
    r"\b("
    r"recipe|bake|baking|cook|cooking|cake|pasta|pizza|restaurant|restaurants|"
    r"poem|poetry|haiku|story|joke|riddle|song\s+lyrics|"
    r"capital\s+of|president\s+of|world\s+cup|football|soccer|basketball|"
    r"weather\s+in|forecast|horoscope|zodiac|"
    r"headache|medicine|symptom|doctor|diagnosis|cure\s+a|"
    r"python\s+decorator|sql\s+join|javascript\s+closure|write\s+me\s+a\s+(script|essay|email)"
    r")\b",
    re.IGNORECASE,
)

# Electronics domain vocabulary used as a fallback lexical check when dense embeddings aren't loaded.
_ELECTRONICS_TERMS: set[str] = {
    *{w for cat in CATEGORIES for w in re.split(r"[-_\s]+", cat.lower()) if len(w) >= 2},
    "phone", "phones", "cellphone", "iphone", "galaxy", "pixel", "xiaomi", "oneplus",
    "macbook", "thinkpad", "chromebook", "notebook", "ultrabook", "pc", "cpu", "gpu",
    "ram", "ssd", "nvme", "hdd", "router", "wifi", "bluetooth", "anc", "oled", "amoled",
    "4k", "144hz", "usb", "usbc", "usb-c", "lightning", "hdmi", "gan", "watt", "mah",
    "battery", "batteries", "charge", "charging", "fast", "wireless", "wired", "audio",
    "bass", "mic", "microphone", "webcam", "mouse", "mice", "keycap", "mechanical",
    "screen", "display", "inch", "ipad", "kindle", "airpods", "buds", "headset",
    "sony", "bose", "jbl", "anker", "samsung", "lenovo", "dell", "asus", "acer",
    "hp", "msi", "logitech", "razer", "canon", "nikon", "garmin", "fitbit", "bose",
    "lg", "tcl", "hisense", "sennheiser", "soundcore", "ugreen", "baseus", "belkin",
    "specs", "spec", "price", "budget", "cheap", "cheapest", "affordable", "under",
    "compare", "versus", "vs", "recommend", "device", "gadget", "electronics",
}

_CITATION_RE = re.compile(r"\[(\d+)\]")
_PRICE_RE = re.compile(r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")


@dataclass
class ScopeCheck:
    allowed: bool
    reason: str                    # "ok" | "greeting" | "prompt_injection" | "off_topic" | "low_relevance"
    refusal_message: str | None = None
    relevance_score: float | None = None


@dataclass
class VerificationReport:
    status: str                    # "verified" | "unverified" | "warning" | "refused"
    grounded: bool
    sanitized_answer: str
    cited_indices: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    unverified_prices: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def check_query_intent(query: str) -> ScopeCheck:
    """Fast pre-retrieval check for greetings, prompt injections, and clearly non-electronics prompts."""
    cleaned = (query or "").strip()
    if not cleaned:
        return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE)
    if _INJECTION_RE.search(cleaned):
        return ScopeCheck(False, "prompt_injection", INJECTION_RESPONSE)
    if _GREETING_RE.match(cleaned):
        return ScopeCheck(False, "greeting", GREETING_RESPONSE)
    tokens = set(re.findall(r"[a-z0-9-]+", cleaned.lower()))
    if _OBVIOUS_OFF_TOPIC_RE.search(cleaned) and not (tokens & _ELECTRONICS_TERMS):
        return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE)
    return ScopeCheck(True, "ok")


def _extract_top_dense_score(retriever, query: str) -> float | None:
    """If the retriever has a loaded/available dense ranker, return top-1 cosine similarity."""
    if retriever is None or not hasattr(retriever, "ranker"):
        return None
    rankers = getattr(retriever, "_rankers", None)
    if isinstance(rankers, dict) and "dense" in rankers:
        hits = rankers["dense"].search(query, 1)
        return float(hits[0][1]) if hits else 0.0
    return None


def _has_electronics_signal(query: str, index=None) -> bool:
    tokens = set(re.findall(r"[a-z0-9-]+", (query or "").lower()))
    if tokens & _ELECTRONICS_TERMS:
        return True
    if index is not None:
        brands = {
            str(doc.get("brand")).strip().lower()
            for doc in index.docs.values()
            if doc.get("brand")
        }
        if tokens & brands:
            return True
    return False


def filter_and_gate_products(
    query: str,
    products: list[dict[str, Any]],
    *,
    method: str,
    retriever=None,
    has_history: bool = False,
    min_dense_score: float = RAG_MIN_DENSE_SCORE,
    min_tfidf_score: float = RAG_MIN_TFIDF_SCORE,
) -> tuple[ScopeCheck, list[dict[str, Any]]]:
    """Verify retrieved products actually match the query; reject off-topic queries with zero hits."""
    if not products:
        return ScopeCheck(False, "low_relevance", None, relevance_score=0.0), []

    # 1. Direct dense score filtering when method == "dense"
    if method == "dense":
        top_score = float(products[0].get("score") or 0.0)
        if top_score < min_dense_score:
            return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_score), []
        filtered = [p for p in products if float(p.get("score") or 0.0) >= min_dense_score * 0.85]
        return ScopeCheck(True, "ok", relevance_score=top_score), filtered or products[:1]

    # 2. Cross-check via already-loaded dense ranker (covers hybrid, bm25, tfidf, pagerank, hits)
    dense_score = _extract_top_dense_score(retriever, query)
    if dense_score is not None:
        if dense_score < min_dense_score:
            return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=dense_score), []
        return ScopeCheck(True, "ok", relevance_score=dense_score), products

    # 3. Fallback lexical gate when dense ranker is not loaded
    top_score = float(products[0].get("score") or 0.0)
    if method == "tfidf" and top_score < min_tfidf_score and not has_history:
        return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_score), []

    # If a multi-word query has zero electronics/brand signal and dense is unavailable,
    # check whether any meaningful query word actually appears in the top product's title/category/brand.
    index = getattr(retriever, "index", None)
    words = [w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower()) if w not in {
        "the", "and", "for", "with", "that", "this", "from", "what", "which", "best",
        "good", "need", "want", "looking", "find", "show", "give", "tell", "about",
        "how", "why", "who", "when", "where", "can", "does", "are", "you", "your",
    }]
    if len(words) >= 3 and not has_history and not _has_electronics_signal(query, index=index):
        top_doc = products[0]
        header = f"{top_doc.get('title', '')} {top_doc.get('brand', '')} {top_doc.get('category', '')}".lower()
        if not any(w in header for w in words):
            return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_score), []

    return ScopeCheck(True, "ok", relevance_score=top_score), products


def _parse_prices(text: str) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    for match in _PRICE_RE.finditer(text or ""):
        raw = match.group(0)
        try:
            val = float(match.group(1).replace(",", ""))
        except ValueError:
            continue
        found.append((raw, val))
    return found


def verify_answer(
    answer: str,
    products: list[dict[str, Any]],
    *,
    query: str = "",
) -> VerificationReport:
    """Post-generation audit: validate [n] citations and check $prices against retrieved products."""
    text = (answer or "").strip()
    max_index = len(products)
    if not products:
        return VerificationReport(
            status="refused",
            grounded=False,
            sanitized_answer=text,
        )

    # 1. Check and strip out-of-range [n] citations
    cited_valid: list[int] = []
    invalid_citations: list[int] = []
    for match in _CITATION_RE.finditer(text):
        n = int(match.group(1))
        if 1 <= n <= max_index:
            if n not in cited_valid:
                cited_valid.append(n)
        else:
            if n not in invalid_citations:
                invalid_citations.append(n)

    sanitized = text
    warnings: list[str] = []
    if invalid_citations:
        def _strip_invalid(m: re.Match[str]) -> str:
            idx = int(m.group(1))
            return m.group(0) if 1 <= idx <= max_index else ""
        sanitized = re.sub(r"\s{2,}", " ", _CITATION_RE.sub(_strip_invalid, sanitized)).strip()
        warnings.append(
            f"Removed invalid product citation(s): {', '.join(f'[{n}]' for n in invalid_citations)}."
        )

    # 2. Collect all allowed prices from retrieved products + user's query (e.g. "under $300")
    allowed_prices: list[float] = [val for _, val in _parse_prices(query)]
    for prod in products:
        p_val = prod.get("price")
        if isinstance(p_val, (int, float)):
            allowed_prices.append(float(p_val))
        desc = prod.get("description")
        if isinstance(desc, str):
            allowed_prices.extend(val for _, val in _parse_prices(desc))
        specs = prod.get("specs")
        if isinstance(specs, dict):
            for v in specs.values():
                allowed_prices.extend(val for _, val in _parse_prices(str(v)))

    # 3. Audit every $price mentioned in the generated answer (tolerance: $1 or 1% for rounding)
    unverified_prices: list[str] = []
    for raw_price, val in _parse_prices(sanitized):
        if val <= 0:
            continue
        matched = any(
            abs(val - ref) <= max(1.0, ref * 0.01)
            for ref in allowed_prices
        )
        if not matched and raw_price not in unverified_prices:
            unverified_prices.append(raw_price)

    if unverified_prices:
        warnings.append(
            f"Unverified price mention(s) not found in retrieved catalog items: {', '.join(unverified_prices)}."
        )

    if not cited_valid:
        warnings.append("Answer did not include numbered [1]..[k] catalog citations.")

    if invalid_citations or unverified_prices:
        return VerificationReport(
            status="warning",
            grounded=False,
            sanitized_answer=sanitized,
            cited_indices=sorted(cited_valid),
            invalid_citations=invalid_citations,
            unverified_prices=unverified_prices,
            warnings=warnings,
        )

    if not cited_valid:
        return VerificationReport(
            status="unverified",
            grounded=True,
            sanitized_answer=sanitized,
            cited_indices=[],
            warnings=warnings,
        )

    return VerificationReport(
        status="verified",
        grounded=True,
        sanitized_answer=sanitized,
        cited_indices=sorted(cited_valid),
        warnings=[],
    )
