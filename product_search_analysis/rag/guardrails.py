"""IR-only domain guardrails, per-product relevance filtering, and answer-product alignment.

Zero ML classifiers: uses deterministic pattern checks, IR retrieval relevance
thresholds (dense cosine similarity, lexical score cliffs, device-vs-accessory
category alignment, and brand filtering), and post-generation citation/price
auditing + 1-to-1 alignment between the LLM answer and recommended product cards.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from product_search_analysis.config import (
    CATEGORIES,
    RAG_MIN_BM25_RATIO,
    RAG_MIN_DENSE_RATIO,
    RAG_MIN_DENSE_SCORE,
    RAG_MIN_TFIDF_RATIO,
    RAG_MIN_TFIDF_SCORE,
)
from product_search_analysis.rag.khmer import (
    KHMER_GREETING_RESPONSE,
    KHMER_INJECTION_RESPONSE,
    KHMER_NO_RESULTS,
    KHMER_OFF_TOPIC_RESPONSE,
    has_khmer,
    is_khmer_greeting,
    normalize_khmer_digits,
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

_NO_MATCH_ANSWER_RE = re.compile(
    r"("
    r"none\s+of\s+the\s+(provided|listed|available|given)?\s*products\s+(fit|match)|"
    r"no\s+(matching|suitable|relevant)\s+products|"
    r"couldn['’]t\s+find\s+any\s+(matching\s+)?products|"
    r"do\s+not\s+have\s+any\s+.*\s+in\s+(the|our)\s+catalog|"
    r"(?:can['’]t|cannot|unable\s+to)\s+(?:help|assist)\s+with\s+that|"
    r"only\s+(?:assist|help|answer(?:\s+questions)?)\s+(?:with|about)\s+(?:consumer\s+)?electronics|"
    r"not\s+(?:related\s+to|about)\s+(?:consumer\s+)?electronics|"
    r"outside\s+(?:my|the)\s+scope|"
    r"មិនមានផលិតផល|រកមិនឃើញផលិតផល|មិនអាចជួយ(?:បានទេ|ឆ្លើយ)|"
    r"អាចជួយឆ្លើយបានតែ|ក្រៅពីផលិតផលអេឡិចត្រូនិក"
    r")",
    re.IGNORECASE,
)

# Accessory terms: if absent from the user query, accessories matching a main device name are pruned.
_ACCESSORY_QUERY_TERMS = {
    "case", "cases", "cover", "covers", "strap", "straps", "band", "bands",
    "cable", "cables", "cord", "adapter", "adaptor", "charger", "chargers",
    "charging", "powerbank", "powerbanks", "stand", "mount", "bag", "sleeve",
    "protector", "dock", "hub", "dongle", "replacement", "eartip", "eartips",
}
_ACCESSORY_CATEGORIES = {
    "phone-case", "tablet-case", "watch-straps", "adapter-cable",
    "powerbank", "charger", "wireless-charger",
}
_ACCESSORY_TITLE_RE = re.compile(
    r"\b("
    r"power\s*bank|charging\s+dock|wireless\s+charger|wall\s+charger|car\s+charger|"
    r"extension\s+cable|usb[- ]?c\s+cable|ethernet\s+cable|adapter\s+cable|"
    r"watch\s+strap|watch\s+band|silicone\s+band|peakform\s+band|replacement\s+band|"
    r"protective\s+case|silicone\s+case|screen\s+protector|carrying\s+case|"
    r"laptop\s+stand|notebook\s+stand|tablet\s+stand|phone\s+stand|cooling\s+pad|"
    r"case\s+for|cover\s+for|strap\s+for|band\s+for|charger\s+for|cable\s+for"
    r")\b",
    re.IGNORECASE,
)

# Explicit primary-device terms -> compatible catalog categories.
# Checked only when the user did not explicitly request an accessory (e.g. "iphone case" -> phone-case).
_DEVICE_INTENT_RULES: list[tuple[re.Pattern[str], set[str], bool]] = [
    # (pattern, allowed_categories, block_accessory_titles)
    (re.compile(r"\b(earbuds?|earphones?|airpods?|ear\s*buds?|tws)\b", re.I),
     {"earbuds", "earphones", "headphones", "audio"}, True),
    (re.compile(r"\b(headphones?|headsets?|over[- ]?ear|on[- ]?ear)\b", re.I),
     {"headphones", "earbuds", "earphones", "audio", "gaming"}, True),
    (re.compile(r"\b(speakers?|soundbars?|subwoofers?)\b", re.I),
     {"speaker", "audio"}, True),
    (re.compile(r"\b(laptops?|notebooks?|ultrabooks?|macbooks?|thinkpads?|chromebooks?)\b", re.I),
     {"laptop", "computer", "apple"}, True),
    (re.compile(r"\b(smartphones?|cell\s*phones?|iphones?|phones?)\b", re.I),
     {"smartphone", "apple"}, True),
    (re.compile(r"\b(tablets?|ipads?)\b", re.I),
     {"tablet", "apple"}, True),
    (re.compile(r"\b(smart\s*watch(?:es)?|watches?|fitness\s+trackers?)\b", re.I),
     {"smartwatch", "wearable", "apple"}, True),
    (re.compile(r"\b(monitors?)\b", re.I),
     {"monitor", "gaming"}, True),
    (re.compile(r"\b(tvs?|televisions?|smart\s+tv)\b", re.I),
     {"tv"}, True),
    (re.compile(r"\b(keyboards?)\b", re.I),
     {"keyboard", "computer-accessories", "gaming"}, True),
    (re.compile(r"\b(printers?)\b", re.I),
     {"printer"}, True),
    (re.compile(r"\b(cameras?|dslr|mirrorless)\b", re.I),
     {"camera"}, True),
    (re.compile(r"\b(mini\s*pcs?|desktops?)\b", re.I),
     {"mini_pc", "desktop", "computer", "gaming"}, True),
    (re.compile(r"\b(power\s*banks?)\b", re.I),
     {"powerbank"}, False),
    (re.compile(r"\b(chargers?|gan\s+chargers?)\b", re.I),
     {"charger", "wireless-charger", "adapter-cable"}, False),
    (re.compile(r"\b(phone\s+cases?|iphone\s+cases?)\b", re.I),
     {"phone-case"}, False),
    (re.compile(r"\b(tablet\s+cases?|ipad\s+cases?)\b", re.I),
     {"tablet-case"}, False),
    (re.compile(r"\b(watch\s+(?:straps?|bands?))\b", re.I),
     {"watch-straps"}, False),
]

# Non-brand generic words that sometimes appear in noisy brand fields
_GENERIC_BRAND_WORDS = {
    "mini", "pro", "max", "air", "plus", "smart", "ultra", "lite", "wireless",
    "bluetooth", "gaming", "audio", "sound", "tech", "digital", "power", "fast",
    "mobile", "phone", "watch", "laptop", "tablet", "speaker", "headphone",
    "headphones", "earbuds", "keyboard", "monitor", "charger", "cable", "case",
    "usb", "led", "new", "black", "white", "blue", "red", "gold", "silver",
    "generic", "unknown", "none", "other", "brand", "music", "sport", "true",
    "portable", "waterproof", "noise", "cancelling", "anc", "open", "ear",
}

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
    "hp", "msi", "logitech", "razer", "canon", "nikon", "garmin", "fitbit",
    "lg", "tcl", "hisense", "sennheiser", "soundcore", "ugreen", "baseus", "belkin",
    "specs", "spec", "price", "budget", "cheap", "cheapest", "affordable", "under",
    "compare", "versus", "vs", "recommend", "device", "gadget", "electronics",
}

_CITATION_RE = re.compile(r"\[(\d+)\]")
_PRICE_RE = re.compile(r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")
_TITLE_STOPWORDS = {
    "the", "and", "for", "with", "from", "new", "newest", "pro", "max", "mini",
    "plus", "ultra", "wireless", "bluetooth", "black", "white", "blue", "silver",
    "gray", "grey", "gold", "in", "stock", "off", "free", "usb", "type", "inch",
}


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


def localize_scope_check(scope: ScopeCheck, *, is_khmer: bool) -> ScopeCheck:
    """Return a Khmer-localized refusal/greeting ScopeCheck when the user wrote in Khmer."""
    if not is_khmer or scope.allowed:
        return scope
    localized_messages = {
        "greeting": KHMER_GREETING_RESPONSE,
        "prompt_injection": KHMER_INJECTION_RESPONSE,
        "off_topic": KHMER_OFF_TOPIC_RESPONSE,
        "low_relevance": KHMER_NO_RESULTS,
    }
    return ScopeCheck(
        allowed=False,
        reason=scope.reason,
        refusal_message=localized_messages.get(scope.reason, KHMER_OFF_TOPIC_RESPONSE),
        relevance_score=scope.relevance_score,
    )


def check_query_intent(query: str) -> ScopeCheck:
    """Fast pre-retrieval check for greetings, prompt injections, and clearly non-electronics prompts."""
    cleaned = (query or "").strip()
    if not cleaned:
        return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE)
    if _INJECTION_RE.search(cleaned):
        return ScopeCheck(False, "prompt_injection", INJECTION_RESPONSE)
    if is_khmer_greeting(cleaned):
        return ScopeCheck(False, "greeting", KHMER_GREETING_RESPONSE)
    if _GREETING_RE.match(cleaned):
        return ScopeCheck(False, "greeting", GREETING_RESPONSE)
    tokens = set(re.findall(r"[a-z0-9-]+", cleaned.lower()))
    if _OBVIOUS_OFF_TOPIC_RE.search(cleaned) and not (tokens & _ELECTRONICS_TERMS):
        return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE)
    return ScopeCheck(True, "ok")


def _score_candidates_with_dense(
    retriever,
    query: str,
    product_ids: list[str],
) -> tuple[float | None, dict[str, float]]:
    """If dense ranker is already loaded, return (catalog_top_sim, {pid: sim}) for candidates."""
    if retriever is None or not hasattr(retriever, "_rankers"):
        return None, {}
    rankers = getattr(retriever, "_rankers", None)
    if not isinstance(rankers, dict) or "dense" not in rankers:
        return None, {}
    dense_ranker = rankers["dense"]

    # Fast exact cosine similarity directly against unit vectors (no full re-sort needed)
    vectors = getattr(dense_ranker, "vectors", None)
    ids = getattr(dense_ranker, "ids", None)
    encode_query = getattr(dense_ranker, "encode_query", None)
    if vectors is not None and ids is not None and callable(encode_query) and len(ids) > 0:
        q_vec = encode_query(query)
        all_scores = vectors @ q_vec
        top_sim = float(all_scores.max()) if len(all_scores) else 0.0
        id_to_idx = getattr(dense_ranker, "_id_to_idx", None)
        if id_to_idx is None:
            id_to_idx = {str(pid): idx for idx, pid in enumerate(ids)}
            try:
                dense_ranker._id_to_idx = id_to_idx
            except Exception:
                pass
        cand_scores = {
            pid: float(all_scores[id_to_idx[pid]])
            for pid in product_ids
            if pid in id_to_idx
        }
        return top_sim, cand_scores

    # Fallback for test stub rankers (e.g. FakeDenseRanker) that only expose .search()
    limit = max(len(ids) if ids else 50, len(product_ids) * 4, 25)
    hits = dense_ranker.search(query, limit)
    top_sim = float(hits[0][1]) if hits else 0.0
    score_map = {str(pid): float(score) for pid, score in hits}
    return top_sim, {pid: score_map[pid] for pid in product_ids if pid in score_map}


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


def _detect_device_intent(query: str) -> tuple[set[str] | None, bool]:
    """Return (allowed_categories, block_accessory_titles) when query names a clear product type."""
    q = (query or "").strip()
    q_tokens = set(re.findall(r"[a-z0-9-]+", q.lower()))
    asks_for_accessory = bool(q_tokens & _ACCESSORY_QUERY_TERMS)

    matched_categories: set[str] = set()
    block_accessories = False

    # Check explicit accessory phrases first (e.g., "iphone case", "watch band", "power bank")
    for pattern, categories, block_acc in _DEVICE_INTENT_RULES:
        if not block_acc and pattern.search(q):
            matched_categories.update(categories)

    if matched_categories:
        return matched_categories, False

    # If user explicitly asked for an accessory (e.g., "charger for laptop", "macbook sleeve"),
    # do not restrict to the host device category.
    if asks_for_accessory:
        return None, False

    for pattern, categories, block_acc in _DEVICE_INTENT_RULES:
        if block_acc and pattern.search(q):
            matched_categories.update(categories)
            block_accessories = True

    return (matched_categories or None), block_accessories


def _filter_by_device_intent(query: str, products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    allowed_categories, block_accessories = _detect_device_intent(query)
    if not allowed_categories and not block_accessories:
        return products

    filtered = list(products)
    if allowed_categories:
        cat_matches = [
            p for p in filtered
            if str(p.get("category") or "").strip().lower() in allowed_categories
        ]
        # Apply strict category filter whenever at least one candidate has a matching category
        if cat_matches:
            filtered = cat_matches

    if block_accessories:
        non_acc = [
            p for p in filtered
            if str(p.get("category") or "").strip().lower() not in _ACCESSORY_CATEGORIES
            and not _ACCESSORY_TITLE_RE.search(str(p.get("title") or ""))
        ]
        if non_acc:
            filtered = non_acc

    return filtered


def _filter_by_explicit_brand(
    query: str,
    products: list[dict[str, Any]],
    index=None,
) -> list[dict[str, Any]]:
    """If the user names explicit brand(s) present in our catalog, keep only matching brands."""
    q_tokens = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
    known_brands: set[str] = set()
    for prod in products:
        b = str(prod.get("brand") or "").strip().lower()
        if b and len(b) >= 3 and b not in _GENERIC_BRAND_WORDS and " " not in b:
            known_brands.add(b)
    if index is not None:
        for doc in index.docs.values():
            b = str(doc.get("brand") or "").strip().lower()
            if b and len(b) >= 3 and b not in _GENERIC_BRAND_WORDS and " " not in b:
                known_brands.add(b)

    requested_brands = q_tokens & known_brands
    if not requested_brands:
        return products

    brand_matches = []
    for prod in products:
        prod_brand = str(prod.get("brand") or "").strip().lower()
        title_tokens = set(re.findall(r"[a-z0-9]+", str(prod.get("title") or "").lower()))
        if prod_brand in requested_brands or bool(title_tokens & requested_brands):
            brand_matches.append(prod)

    return brand_matches if brand_matches else products


def _renumber_products(products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**prod, "rank": idx} for idx, prod in enumerate(products, start=1)]


def filter_and_gate_products(
    query: str,
    products: list[dict[str, Any]],
    *,
    method: str,
    retriever=None,
    has_history: bool = False,
    max_results: int | None = None,
    min_dense_score: float = RAG_MIN_DENSE_SCORE,
    min_dense_ratio: float = RAG_MIN_DENSE_RATIO,
    min_tfidf_score: float = RAG_MIN_TFIDF_SCORE,
    min_tfidf_ratio: float = RAG_MIN_TFIDF_RATIO,
    min_bm25_ratio: float = RAG_MIN_BM25_RATIO,
) -> tuple[ScopeCheck, list[dict[str, Any]]]:
    """Gate off-topic queries AND prune weakly relevant / mismatched candidate products.

    Returns up to `max_results` genuinely relevant products (fewer than `max_results`
    when the catalog has fewer true matches instead of padding with unrelated items).
    """
    if not products:
        return ScopeCheck(False, "low_relevance", None, relevance_score=0.0), []

    # Guard against untranslated pure-Khmer queries matching random [UNK] tokens in MiniLM
    if has_khmer(query) and not re.search(r"[a-zA-Z0-9]", query or ""):
        return ScopeCheck(False, "off_topic", KHMER_OFF_TOPIC_RESPONSE, relevance_score=0.0), []

    kept = list(products)
    top_score = float(kept[0].get("score") or 0.0)
    relevance_score = top_score

    # 1. Dense relevance gate & per-product semantic pruning
    if method == "dense":
        if top_score < min_dense_score:
            return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_score), []
        cutoff = max(min_dense_score, top_score * min_dense_ratio)
        kept = [p for p in kept if float(p.get("score") or 0.0) >= cutoff]
    else:
        top_dense, dense_map = _score_candidates_with_dense(
            retriever, query, [str(p.get("product_id") or "") for p in kept]
        )
        if top_dense is not None:
            relevance_score = top_dense
            if top_dense < min_dense_score:
                return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_dense), []
            if dense_map:
                dense_cutoff = max(min_dense_score, top_dense * min_dense_ratio)
                dense_kept = [
                    p for p in kept
                    if dense_map.get(str(p.get("product_id") or ""), top_dense) >= dense_cutoff
                ]
                if dense_kept:
                    kept = dense_kept

        # 2. Lexical score-drop cliff pruning for non-dense rankers
        if method == "tfidf":
            if top_score < min_tfidf_score and not has_history:
                return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_score), []
            tfidf_cutoff = max(min_tfidf_score, top_score * min_tfidf_ratio)
            tfidf_kept = [p for p in kept if float(p.get("score") or 0.0) >= tfidf_cutoff]
            if tfidf_kept:
                kept = tfidf_kept
        elif method in ("bm25", "bm25_pagerank", "bm25_hits") and top_score > 0:
            bm25_cutoff = top_score * min_bm25_ratio
            bm25_kept = [p for p in kept if float(p.get("score") or 0.0) >= bm25_cutoff]
            if bm25_kept:
                kept = bm25_kept

        # 3. Fallback domain check when dense embeddings are unavailable
        if top_dense is None:
            index = getattr(retriever, "index", None)
            words = [
                w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())
                if w not in {
                    "the", "and", "for", "with", "that", "this", "from", "what", "which", "best",
                    "good", "need", "want", "looking", "find", "show", "give", "tell", "about",
                    "how", "why", "who", "when", "where", "can", "does", "are", "you", "your",
                }
            ]
            if len(words) >= 3 and not has_history and not _has_electronics_signal(query, index=index):
                top_doc = kept[0]
                header = f"{top_doc.get('title', '')} {top_doc.get('brand', '')} {top_doc.get('category', '')}".lower()
                if not any(w in header for w in words):
                    return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_score), []

    # 4. Device-vs-accessory category alignment + explicit brand filter
    kept = _filter_by_device_intent(query, kept)
    kept = _filter_by_explicit_brand(query, kept, index=getattr(retriever, "index", None))

    if max_results is not None and max_results > 0:
        kept = kept[:max_results]

    return ScopeCheck(True, "ok", relevance_score=relevance_score), _renumber_products(kept)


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


def _match_products_by_title(answer: str, products: list[dict[str, Any]]) -> list[int]:
    """Fallback matcher when an LLM names recommended products without writing [n] citations."""
    ans_lower = (answer or "").lower()
    ans_tokens = set(re.findall(r"[a-z0-9]+", ans_lower))
    matched: list[tuple[int, int]] = []  # (position_in_answer, 1-based product index)

    for idx, prod in enumerate(products, start=1):
        title = str(prod.get("title") or "").strip()
        if not title:
            continue
        title_lower = title.lower()
        # Direct full or prefix match (before first separator | , - ( or ' with ' / ' for ', or first 5 words)
        short_title = re.split(r"[|,(\-–]|\s+(?:with|for)\s+", title_lower)[0].strip()
        first_five = " ".join(title_lower.split()[:5])
        pos = -1
        for candidate_phrase in (title_lower, short_title, first_five):
            if len(candidate_phrase) >= 8:
                found_at = ans_lower.find(candidate_phrase)
                if found_at != -1:
                    pos = found_at
                    break
        if pos == -1:
            # Distinctive token overlap (model numbers or >=3 meaningful title tokens)
            sig_tokens = [
                tok for tok in re.findall(r"[a-z0-9]+", title_lower)
                if len(tok) >= 3 and tok not in _TITLE_STOPWORDS
            ]
            # Check alphanumeric model identifiers (e.g., wh1000xm5, ev516, g14, q45, a15)
            model_tokens = [tok for tok in sig_tokens if any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok)]
            overlap = [tok for tok in sig_tokens if tok in ans_tokens]
            if (model_tokens and any(tok in ans_tokens for tok in model_tokens)) or (
                len(sig_tokens) >= 3 and len(overlap) >= min(3, len(sig_tokens))
            ):
                first_tok = next((tok for tok in overlap if tok in ans_lower), None)
                pos = ans_lower.find(first_tok) if first_tok else len(ans_lower)

        if pos != -1:
            matched.append((pos, idx))

    matched.sort(key=lambda pair: (pair[0], pair[1]))
    seen: list[int] = []
    for _, idx in matched:
        if idx not in seen:
            seen.append(idx)
    return seen


def align_products_with_answer(
    answer: str,
    products: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[int]]:
    """Align recommended product cards 1-to-1 with the products actually cited/named in the answer.

    - If the answer explicitly states no products fit and cites none -> returns [].
    - If the answer cites a subset of [1..k] (or names specific products without [n]) ->
      keeps ONLY those products in order, re-numbers them #1..#N, and remaps [old]->[new]
      citations in the answer so every card matches its citation exactly.
    - Returns (aligned_answer, aligned_products, aligned_cited_indices).
    """
    text = (answer or "").strip()
    if not products:
        return text, [], []

    max_index = len(products)
    cited_order: list[int] = []
    for match in _CITATION_RE.finditer(text):
        n = int(match.group(1))
        if 1 <= n <= max_index and n not in cited_order:
            cited_order.append(n)

    if cited_order:
        if cited_order == list(range(1, max_index + 1)):
            return text, _renumber_products(products), cited_order
        remap = {old_idx: new_idx for new_idx, old_idx in enumerate(cited_order, start=1)}
        aligned_products = [
            {**products[old_idx - 1], "rank": new_idx}
            for new_idx, old_idx in enumerate(cited_order, start=1)
        ]

        def _remap_cite(m: re.Match[str]) -> str:
            old_n = int(m.group(1))
            return f"[{remap[old_n]}]" if old_n in remap else m.group(0)

        remapped_text = _CITATION_RE.sub(_remap_cite, text)
        return remapped_text, aligned_products, list(range(1, len(aligned_products) + 1))

    # No [n] citations were written: check if the LLM refused or said nothing matched
    if _NO_MATCH_ANSWER_RE.search(text):
        return text, [], []

    # Try matching named product titles in the answer so cards still align with what was recommended
    named_order = _match_products_by_title(text, products)
    if named_order:
        aligned_products = [
            {**products[old_idx - 1], "rank": new_idx}
            for new_idx, old_idx in enumerate(named_order, start=1)
        ]
        return text, aligned_products, []

    # If the LLM wrote a full sentence with zero citations and zero named products/brands,
    # do not show unrelated product cards underneath a refusal or non-product reply.
    if len(text) >= 20:
        ans_lower = text.lower()
        mentions_any_brand = any(
            (b := str(p.get("brand") or "").strip().lower())
            and len(b) >= 3
            and b not in _GENERIC_BRAND_WORDS
            and re.search(rf"\b{re.escape(b)}\b", ans_lower)
            for p in products
        )
        if not mentions_any_brand:
            return text, [], []

    return text, _renumber_products(products), []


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
        sanitized = re.sub(r"[ \t]{2,}", " ", _CITATION_RE.sub(_strip_invalid, sanitized)).strip()
        warnings.append(
            f"Removed invalid product citation(s): {', '.join(f'[{n}]' for n in invalid_citations)}."
        )

    # 2. Collect all allowed prices from retrieved products + user's query (e.g. "under $300")
    allowed_prices: list[float] = [val for _, val in _parse_prices(normalize_khmer_digits(query))]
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
