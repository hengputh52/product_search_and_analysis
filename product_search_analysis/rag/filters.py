"""Structured price and brand constraint extraction and filtering for RAG.

Pure, dependency-free helpers that parse hard constraints (price bounds, brand
names) and soft budget hints from a user question, then apply tiered filtering
to ranked candidate products without mutating input dicts or emptying results.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable

# Curated lowercase consumer electronics brands.
# Excludes generic words (other, eg, nothing, smart, mini) and product-line
# names (iphone, macbook) so third-party accessories are not wrongly dropped.
KNOWN_BRANDS: frozenset[str] = frozenset({
    "apple",
    "samsung",
    "logitech",
    "dell",
    "lenovo",
    "hp",
    "xiaomi",
    "asus",
    "huawei",
    "acer",
    "sony",
    "jbl",
    "anker",
    "oneplus",
    "lg",
    "oppo",
    "vivo",
    "honor",
    "microsoft",
    "google",
    "msi",
    "razer",
    "bose",
    "sennheiser",
    "canon",
    "nikon",
    "transcend",
    "sandisk",
    "seagate",
    "tp-link",
    "netgear",
    "belkin",
    "ugreen",
    "baseus",
    "philips",
    "panasonic",
    "toshiba",
    "motorola",
    "nokia",
    "realme",
    "garmin",
    "fitbit",
    "kindle",
    "blackview",
    "boat",
    "prolink",
    "nillkin",
    "corsair",
    "steelseries",
    "hyperx",
    "keychron",
    "benq",
    "aoc",
    "viewsonic",
    "epson",
    "brother",
    "dyson",
    "marshall",
    "skullcandy",
    "beats",
    "jabra",
    "soundcore",
    "edifier",
    "aukey",
    "mophie",
    "spigen",
    "otterbox",
    "cabletime",
})

_BUDGET_HINT_RE = re.compile(
    r"(?<!\w)(?:budget|cheap|cheaper|cheapest|affordable|inexpensive|low-cost|economical)(?!\w)",
    re.IGNORECASE,
)

# Comma-formatted or plain integer/decimal number.
_NUM_PATTERN = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"

# Non-currency units guarded when '$' is absent (longest-first to avoid partial matches).
_NON_CURRENCY_UNITS = (
    "inches",
    "hours",
    "watts",
    "inch",
    "watt",
    "mins",
    "lbs",
    "ghz",
    "mhz",
    "khz",
    "mah",
    "hrs",
    "min",
    "lb",
    "oz",
    "kg",
    "mm",
    "cm",
    "ft",
    "in",
    "hz",
    "wh",
    "gb",
    "tb",
    "mb",
    "mp",
    "hr",
    "px",
    "g",
    "m",
    "w",
)
_UNIT_LOOKAHEAD_RE = re.compile(
    r"\s*(?:%|(?:" + "|".join(_NON_CURRENCY_UNITS) + r")(?!\w))",
    re.IGNORECASE,
)

# Range patterns evaluated first so matched spans can be masked before single bounds.
_RANGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # between $X and $Y | between X and Y | between $X - $Y
    re.compile(
        rf"(?<!\w)between\s+(?P<c1>\$)?\s*(?P<n1>{_NUM_PATTERN})\s*(?:and|[-–])\s*(?P<c2>\$)?\s*(?P<n2>{_NUM_PATTERN})",
        re.IGNORECASE,
    ),
    # from $X to $Y | from X to Y
    re.compile(
        rf"(?<!\w)from\s+(?P<c1>\$)?\s*(?P<n1>{_NUM_PATTERN})\s+to\s+(?P<c2>\$)?\s*(?P<n2>{_NUM_PATTERN})",
        re.IGNORECASE,
    ),
    # $X to $Y | $X - $Y | $X-$Y (requires '$' on the leading number to avoid model numbers)
    re.compile(
        rf"(?P<c1>\$)\s*(?P<n1>{_NUM_PATTERN})\s*(?:to|[-–])\s*(?P<c2>\$)?\s*(?P<n2>{_NUM_PATTERN})",
        re.IGNORECASE,
    ),
)

_UPPER_PHRASES = (
    "no more than",
    "cheaper than",
    "less than",
    "budget of",
    "at most",
    "maximum",
    "budget",
    "below",
    "under",
    "up to",
    "max",
)
_LOWER_PHRASES = (
    "starting from",
    "starting at",
    "more than",
    "at least",
    "minimum",
    "above",
    "over",
    "min",
)


def _compile_bound_pattern(phrases: tuple[str, ...], symbols: tuple[str, ...]) -> re.Pattern[str]:
    word_alt = "|".join(re.escape(p) for p in phrases)
    sym_alt = "|".join(re.escape(s) for s in symbols)
    return re.compile(
        rf"(?:(?<!\w)(?:{word_alt})(?!\w)|(?:{sym_alt}))\s*(?P<currency>\$)?\s*(?P<num>{_NUM_PATTERN})",
        re.IGNORECASE,
    )


_UPPER_BOUND_RE = _compile_bound_pattern(_UPPER_PHRASES, ("<=", "<"))
_LOWER_BOUND_RE = _compile_bound_pattern(_LOWER_PHRASES, (">=", ">"))

_DEFAULT_BRAND_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(b) for b in sorted(KNOWN_BRANDS, key=len, reverse=True)) + r")(?!\w)",
    re.IGNORECASE,
)


def _parse_number(raw: str) -> float:
    return float(raw.replace(",", ""))


def _has_unit_after(text: str, pos: int) -> bool:
    return _UNIT_LOOKAHEAD_RE.match(text, pos) is not None


def _is_valid_price_token(text: str, has_currency: bool, end_pos: int) -> bool:
    if has_currency:
        return True
    return not _has_unit_after(text, end_pos)


def _mask_span(text: str, start: int, end: int) -> str:
    return text[:start] + (" " * (end - start)) + text[end:]


def _build_brand_regex(known_brands: Iterable[str] | None) -> re.Pattern[str] | None:
    if known_brands is None:
        return _DEFAULT_BRAND_RE
    cleaned = sorted(
        {str(b).strip().lower() for b in known_brands if b and str(b).strip()},
        key=len,
        reverse=True,
    )
    if not cleaned:
        return None
    return re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(b) for b in cleaned) + r")(?!\w)",
        re.IGNORECASE,
    )


def _extract_brands(text: str, known_brands: Iterable[str] | None) -> list[str]:
    pattern = _build_brand_regex(known_brands)
    if pattern is None:
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    for match in pattern.finditer(text):
        brand = match.group(0).lower()
        if brand not in seen:
            seen.add(brand)
            ordered.append(brand)
    return ordered


def parse_constraints(question: str, known_brands: Iterable[str] | None = None) -> dict:
    """Extract structured price bounds, brand filters, and soft budget hints.

    Returns:
        Dict with keys ``min_price`` (float | None), ``max_price`` (float | None),
        ``brands`` (list[str] deduplicated lowercase in mention order), and
        ``budget_hint`` (bool).
    """
    empty = {"min_price": None, "max_price": None, "brands": [], "budget_hint": False}
    if not isinstance(question, str) or not question.strip():
        return empty

    min_price: float | None = None
    max_price: float | None = None
    budget_hint = _BUDGET_HINT_RE.search(question) is not None
    brands = _extract_brands(question, known_brands)

    masked = question

    # 1. Range patterns first (mask matched spans so single bounds ignore them).
    for pattern in _RANGE_PATTERNS:
        for match in pattern.finditer(masked):
            c1 = match.group("c1") is not None
            c2 = match.group("c2") is not None
            # Reject unit-suffixed numbers when '$' is absent.
            if not _is_valid_price_token(masked, c1, match.end("n1")):
                continue
            if not _is_valid_price_token(masked, c2, match.end("n2")):
                continue
            low = _parse_number(match.group("n1"))
            high = _parse_number(match.group("n2"))
            if low > high:
                low, high = high, low
            min_price = low
            max_price = high
            masked = _mask_span(masked, match.start(), match.end())
            break
        if min_price is not None and max_price is not None:
            break

    # 2. Upper bound (max_price).
    if max_price is None:
        for match in _UPPER_BOUND_RE.finditer(masked):
            has_currency = match.group("currency") is not None
            if not _is_valid_price_token(masked, has_currency, match.end("num")):
                continue
            max_price = _parse_number(match.group("num"))
            masked = _mask_span(masked, match.start(), match.end())
            break

    # 3. Lower bound (min_price).
    if min_price is None:
        for match in _LOWER_BOUND_RE.finditer(masked):
            has_currency = match.group("currency") is not None
            if not _is_valid_price_token(masked, has_currency, match.end("num")):
                continue
            min_price = _parse_number(match.group("num"))
            masked = _mask_span(masked, match.start(), match.end())
            break

    if min_price is not None and max_price is not None and min_price > max_price:
        min_price, max_price = max_price, min_price

    return {
        "min_price": min_price,
        "max_price": max_price,
        "brands": brands,
        "budget_hint": budget_hint,
    }


def has_hard_constraints(constraints: dict | None) -> bool:
    """Return True iff constraints contain a price bound or at least one brand."""
    if not constraints:
        return False
    return (
        constraints.get("min_price") is not None
        or constraints.get("max_price") is not None
        or bool(constraints.get("brands"))
    )


def _matches_brand(product: dict, brand_list: list[str], brand_re: re.Pattern[str] | None) -> bool:
    if not brand_list:
        return True
    raw_brand = product.get("brand")
    if isinstance(raw_brand, str) and raw_brand.strip():
        lowered = raw_brand.strip().lower()
        if lowered in brand_list:
            return True
        return brand_re is not None and brand_re.search(lowered) is not None
    title = product.get("title")
    if isinstance(title, str) and title.strip() and brand_re is not None:
        return brand_re.search(title) is not None
    return False


def _price_status(product: dict, min_price: float | None, max_price: float | None) -> str:
    if min_price is None and max_price is None:
        return "match"
    price = product.get("price")
    if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price):
        return "unpriced"
    if min_price is not None and price < min_price:
        return "violates"
    if max_price is not None and price > max_price:
        return "violates"
    return "match"


def _tag_fallback(items: list[dict], note: str) -> list[dict]:
    return [{**item, "constraint_fallback": True, "constraint_note": note} for item in items]


def apply_constraints(products: list[dict], constraints: dict | None) -> list[dict]:
    """Filter ranked products using tiered constraint matching without mutating inputs.

    Tiers (preserving input ranking order):
      1. Strict matches (brand matches AND price matches).
      2. Unpriced brand matches (brand matches AND price is missing/non-numeric),
         returned as shallow copies tagged with ``constraint_fallback=True``.
      3. Fallback (avoids returning an empty list): prefers brand-matching
         candidates if any exist, otherwise returns all input products, as
         shallow copies tagged with ``constraint_fallback=True`` and an
         explanatory ``constraint_note``.
    """
    if not products or not has_hard_constraints(constraints):
        return list(products)

    assert constraints is not None
    min_price = constraints.get("min_price")
    max_price = constraints.get("max_price")
    brand_list = [str(b).strip().lower() for b in (constraints.get("brands") or []) if str(b).strip()]
    brand_re = _build_brand_regex(brand_list) if brand_list else None
    has_price = min_price is not None or max_price is not None

    brand_matches: list[dict] = []
    strict_matches: list[dict] = []
    unpriced_brand_matches: list[dict] = []

    for product in products:
        if not _matches_brand(product, brand_list, brand_re):
            continue
        brand_matches.append(product)
        status = _price_status(product, min_price, max_price)
        if status == "match":
            strict_matches.append(product)
        elif status == "unpriced":
            unpriced_brand_matches.append(product)

    if strict_matches:
        return strict_matches

    if unpriced_brand_matches:
        return _tag_fallback(
            unpriced_brand_matches,
            "No priced products matched the exact price constraint; showing unpriced candidates.",
        )

    if brand_matches:
        return _tag_fallback(
            brand_matches,
            "No products matched the exact price constraint; showing closest matching-brand candidates.",
        )

    if has_price and brand_list:
        note = "No products matched the requested brand and price constraints; showing closest candidates."
    elif brand_list:
        note = "No products matched the requested brand constraint; showing closest candidates."
    else:
        note = "No products matched the exact price constraint; showing closest candidates."
    return _tag_fallback(products, note)
