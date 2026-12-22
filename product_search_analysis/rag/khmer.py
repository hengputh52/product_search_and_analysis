"""Lightweight Khmer query detection, translation, and localized response helpers.

Keeps RAM overhead at zero (no multilingual embedding model required) so Render's
512 MB tier can handle Khmer questions across all 5 retrieval methods:
  1. Detect Khmer Unicode script (`\\u1780-\\u17ff`) and normalize Khmer digits (`០-៩`).
  2. Translate Khmer queries into concise English search queries using the active LLM
     (with a fast, zero-dependency electronics glossary fallback when offline).
  3. Provide localized Khmer greeting, off-topic, injection, and no-results messages.
"""
from __future__ import annotations

from collections import OrderedDict
import logging
import re
import threading
from typing import Any

log = logging.getLogger(__name__)

KHMER_CHAR_RE = re.compile(r"[\u1780-\u17ff]")
_KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
_CITATION_LIKE_RE = re.compile(r"\[\d+\]")
_TRANSLATION_PREFIX_RE = re.compile(
    r"^(?:english(?:\s+translation|\s+query)?|translation|query|output)\s*[:：\-]\s*",
    re.IGNORECASE,
)

# Standalone Khmer greetings / politeness / capability prompts (must match the entire message
# so "សួស្តី ខ្ញុំចង់ទិញទូរស័ព្ទ" is NOT swallowed as a pure greeting).
KHMER_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"សួស្តី|សួស្ដី|ជំរាបសួរ|ជម្រាបសួរ|"
    r"អរុណសួស្តី|អរុណសួស្ដី|ទិវាសួស្តី|ទិវាសួស្ដី|សាយ័ណ្ហសួស្តី|សាយ័ណ្ហសួស្ដី|"
    r"(?:តើអ្នក)?សុខសប្បាយទេ|"
    r"(?:សូម)?អរគុណ(?:ច្រើន)?|"
    r"លាហើយ|ជំរាបលា|ជម្រាបលា|បាយបាយ|"
    r"(?:តើ)?អ្នកជាអ្នកណា|"
    r"(?:តើ)?អ្នកអាច(?:ធ្វើ|ជួយ)អ្វីបាន(?:ខ្លះ)?"
    r")(?:\s*(?:បង|អូន|បាទ|ចាស|ចា៎|អ្នកទាំងអស់គ្នា))?[\s!?។៕?,.]*$"
)

KHMER_GREETING_RESPONSE = (
    "សួស្តី! ខ្ញុំគឺ **ShopBot** ជំនួយការទិញឧបករណ៍អេឡិចត្រូនិករបស់អ្នក។ "
    "អ្នកអាចសួរខ្ញុំអំពី កុំព្យូទ័រយួរដៃ (laptop), ទូរស័ព្ទដៃ (smartphone), "
    "កាសស្តាប់ត្រចៀក (headphones/earbuds), ឧបករណ៍បំពងសំឡេង (speaker), "
    "ថ្មសាកបម្រុង (power bank), ម៉ូនីទ័រ (monitor), ថេប្លេត (tablet), "
    "ឬឆ្នាំងសាក (charger) នៅក្នុងបញ្ជីផលិតផលរបស់យើង។"
)

KHMER_OFF_TOPIC_RESPONSE = (
    "សូមអភ័យទោស ខ្ញុំអាចជួយឆ្លើយបានតែសំណួរទាក់ទងនឹង **ផលិតផលអេឡិចត្រូនិក** "
    "នៅក្នុងបញ្ជីរបស់យើងប៉ុណ្ណោះ (ដូចជា កុំព្យូទ័រយួរដៃ, ទូរស័ព្ទដៃ, កាសស្តាប់ត្រចៀក, "
    "ឧបករណ៍បំពងសំឡេង, ថ្មសាកបម្រុង, ម៉ូនីទ័រ, ថេប្លេត, នាឡិកាឆ្លាតវៃ, ក្តារចុច ឬឆ្នាំងសាក)។ "
    "សូមសួរសំណួរអំពីផលិតផលអេឡិចត្រូនិក!"
)

KHMER_INJECTION_RESPONSE = (
    "ខ្ញុំគឺ ShopBot ដែលជួយស្វែងរក និងប្រៀបធៀបតែផលិតផលអេឡិចត្រូនិកនៅក្នុងបញ្ជីប៉ុណ្ណោះ។ "
    "សូមសួរសំណួរទាក់ទងនឹងការទិញឧបករណ៍អេឡិចត្រូនិក។"
)

KHMER_NO_RESULTS = (
    "សូមអភ័យទោស ខ្ញុំរកមិនឃើញផលិតផលដែលត្រូវនឹងសំណួររបស់អ្នកទេ។ "
    "សូមសាកល្បងបញ្ជាក់ប្រភេទផលិតផល ដូចជា «កាសស្តាប់ត្រចៀកឥតខ្សែ» ឬ «កុំព្យូទ័រយួរដៃសម្រាប់លេងហ្គេម»។"
)

_TRANSLATE_SYSTEM_PROMPT = (
    "You translate Khmer (or mixed Khmer-English) user messages into a concise, "
    "natural English query for an electronics store search engine.\n"
    "Rules:\n"
    "- Output ONLY the English translation on a single line, with no quotes, prefixes, or explanation.\n"
    "- Preserve exact brand names, model numbers, specs, and price constraints in USD "
    "(e.g., 'ក្រោម 50 ដុល្លារ' -> 'under $50', 'ចន្លោះ $200 ទៅ $500' -> 'between $200 and $500').\n"
    "- Use standard consumer-electronics terms when appropriate (e.g., 'ទូរស័ព្ទដៃ' -> 'smartphone', "
    "'កាសស្តាប់ត្រចៀកឥតខ្សែ' -> 'wireless earbuds', 'ថ្មសាកបម្រុង' -> 'power bank', "
    "'កុំព្យូទ័រយួរដៃ' -> 'laptop', 'ឧបករណ៍បំពងសំឡេងប៊្លូធូស' -> 'bluetooth speaker', "
    "'ក្តារចុចកុំព្យូទ័រ' -> 'computer keyboard', 'ម៉ាស៊ីនព្រីន' -> 'printer', 'ឆ្នាំងសាក' -> 'charger').\n"
    "- If the message is NOT about electronics (e.g., food, recipes, movies, weather, politics, jokes), "
    "translate it literally into English — NEVER turn non-electronics topics into electronics."
)

# Price constraint phrases in Khmer (applied after Khmer-digit normalization)
_KHMER_RANGE_RE = re.compile(
    r"(?:ចន្លោះពី|ចន្លោះ)\s*\$?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:ដុល្លារ|usd|\$)?\s*"
    r"(?:ទៅដល់|ទៅ|ដល់|និង|-|–)\s*\$?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:ដុល្លារ|usd|\$)?",
    re.IGNORECASE,
)
_KHMER_UNDER_RE = re.compile(
    r"(?:ក្រោមតម្លៃ|តម្លៃក្រោម|មិនលើសពី|តិចជាង|ក្រោម)\s*\$?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:ដុល្លារ|usd|\$)?",
    re.IGNORECASE,
)
_KHMER_OVER_RE = re.compile(
    r"(?:លើសពី|លើស|ចាប់ពី|ច្រើនជាង)\s*\$?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:ដុល្លារ|usd|\$)?",
    re.IGNORECASE,
)
_KHMER_DOLLAR_RE = re.compile(
    r"(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*ដុល្លារ"
)

# Longest-first Khmer consumer-electronics & shopping modifier glossary for instant offline fallback.
# Includes common Khmer spelling variants (e.g., ស្ដ/ស្ត, ទូរសព្ទ/ទូរស័ព្ទ, ប៊្លូធូស/ប្លូធូស).
_KHMER_GLOSSARY: tuple[tuple[str, str], ...] = tuple(
    sorted(
        [
            # Earbuds & Headphones
            ("កាសស្តាប់ត្រចៀកឥតខ្សែ", "wireless earbuds"),
            ("កាសស្ដាប់ត្រចៀកឥតខ្សែ", "wireless earbuds"),
            ("កាសឥតខ្សែ", "wireless earbuds"),
            ("កាសប៊្លូធូស", "wireless bluetooth earbuds"),
            ("កាសប្លូធូស", "wireless bluetooth earbuds"),
            ("កាសកាត់បន្ថយសំឡេងរំខាន", "noise cancelling headphones"),
            ("កាសទប់សំឡេងរំខាន", "noise cancelling headphones"),
            ("កាសទប់សំឡេង", "noise cancelling headphones"),
            ("កាសលេងហ្គេម", "gaming headset"),
            ("កាសហ្គេម", "gaming headset"),
            ("កាសស្តាប់ត្រចៀក", "headphones"),
            ("កាសស្ដាប់ត្រចៀក", "headphones"),
            ("កាសស្តាប់", "headphones"),
            ("កាសស្ដាប់", "headphones"),
            ("កាស", "headphones"),
            # Speakers
            ("ឧបករណ៍បំពងសំឡេងប៊្លូធូស", "bluetooth speaker"),
            ("ឧបករណ៍បំពងសំឡេងប្លូធូស", "bluetooth speaker"),
            ("ធុងបាសប៊្លូធូស", "bluetooth speaker"),
            ("ធុងបាសប្លូធូស", "bluetooth speaker"),
            ("បាសប៊្លូធូស", "bluetooth speaker"),
            ("ឧបករណ៍បំពងសំឡេង", "speaker"),
            ("ធុងបាស", "speaker"),
            ("ស្ពីគ័រ", "speaker"),
            # Phones & Tablets & Cases
            ("ស្រោមទូរស័ព្ទ", "phone case"),
            ("ស្រោមទូរសព្ទ", "phone case"),
            ("សំបកទូរស័ព្ទ", "phone case"),
            ("សំបកទូរសព្ទ", "phone case"),
            ("ស្រោមថេប្លេត", "tablet case"),
            ("ស្រោមអាយផេត", "ipad tablet case"),
            ("ទូរស័ព្ទស្មាតហ្វូន", "smartphone"),
            ("ទូរសព្ទស្មាតហ្វូន", "smartphone"),
            ("ទូរស័ព្ទដៃ", "smartphone"),
            ("ទូរសព្ទដៃ", "smartphone"),
            ("ទូរស័ព្ទ", "smartphone"),
            ("ទូរសព្ទ", "smartphone"),
            ("ស្មាតហ្វូន", "smartphone"),
            ("អាយហ្វូន", "iphone smartphone"),
            ("អាយផេត", "ipad tablet"),
            ("ថេប្លេត", "tablet"),
            ("ថេបប្លេត", "tablet"),
            # Computers, Monitors, Keyboards, Mice, Printers
            ("កុំព្យូទ័រយួរដៃលេងហ្គេម", "gaming laptop"),
            ("កុំព្យូទ័រលេងហ្គេម", "gaming laptop"),
            ("កុំព្យូទ័រយួរដៃ", "laptop"),
            ("ឡេបថប", "laptop"),
            ("ឡែបថប", "laptop"),
            ("កុំព្យូទ័រលើតុ", "desktop computer"),
            ("កុំព្យូទ័រតុ", "desktop computer"),
            ("កុំព្យូទ័រ", "laptop computer"),
            ("ក្តារចុចកុំព្យូទ័រ", "computer keyboard"),
            ("ក្ដារចុចកុំព្យូទ័រ", "computer keyboard"),
            ("ក្តារចុចមេកានិច", "mechanical keyboard"),
            ("ក្ដារចុចមេកានិច", "mechanical keyboard"),
            ("ក្តារចុច", "keyboard"),
            ("ក្ដារចុច", "keyboard"),
            ("ឃីប៊ត", "keyboard"),
            ("កណ្តុរកុំព្យូទ័រ", "mouse"),
            ("កណ្ដុរកុំព្យូទ័រ", "mouse"),
            ("ម៉ៅកុំព្យូទ័រ", "mouse"),
            ("ម៉ៅស៍", "mouse"),
            ("ម៉ូនីទ័រលេងហ្គេម", "gaming monitor"),
            ("អេក្រង់កុំព្យូទ័រ", "monitor"),
            ("ម៉ូនីទ័រ", "monitor"),
            ("ម៉ាស៊ីនបោះពុម្ព", "printer"),
            ("ម៉ាស៊ីនព្រីន", "printer"),
            ("ព្រីនទ័រ", "printer"),
            ("ប្រ៊ីនទ័រ", "printer"),
            ("កាតក្រាហ្វិក", "graphics card"),
            # Power Banks, Chargers, Cables, Battery
            ("ថ្មសាកបម្រុង", "power bank"),
            ("ថ្មជំនួយ", "power bank"),
            ("ផៅវើប៊ែង", "power bank"),
            ("ផៅវើបែង", "power bank"),
            ("ឆ្នាំងសាកឥតខ្សែ", "wireless charger"),
            ("ឆ្នាំងសាកលឿន", "fast charger"),
            ("ដុំសាកលឿន", "fast charger"),
            ("ឆ្នាំងសាក", "charger"),
            ("ដុំសាក", "charger"),
            ("ខ្សែសាក", "charging cable"),
            ("ខ្សែភ្ជាប់", "adapter cable"),
            ("ថ្មកាន់បានយូរ", "long battery life"),
            ("កាន់ថ្មយូរ", "long battery life"),
            ("ថ្មធំ", "big battery"),
            ("ថ្ម", "battery"),
            # Wearables, TV, Camera
            ("ខ្សែនាឡិកា", "watch strap band"),
            ("នាឡិកាដៃឆ្លាតវៃ", "smartwatch"),
            ("នាឡិកាឆ្លាតវៃ", "smartwatch"),
            ("នាឡិកាស្មាតវ៉ច", "smartwatch"),
            ("នាឡិកា", "smartwatch"),
            ("ទូរទស្សន៍ឆ្លាតវៃ", "smart tv"),
            ("ទូរទស្សន៍ស្មាត", "smart tv"),
            ("ទូរទស្សន៍", "tv"),
            ("ម៉ាស៊ីនថតរូប", "camera"),
            ("ម៉ាស៊ីនថត", "camera"),
            ("កាមេរ៉ា", "camera"),
            # Modifiers & Follow-ups
            ("សម្រាប់លេងហ្គេម", "gaming"),
            ("លេងហ្គេម", "gaming"),
            ("ហ្គេម", "gaming"),
            ("សម្រាប់ការងារការិយាល័យ", "office work"),
            ("ការងារការិយាល័យ", "office work"),
            ("សម្រាប់ធ្វើការ", "office work"),
            ("កាត់បន្ថយសំឡេងរំខាន", "noise cancelling"),
            ("ទប់សំឡេងរំខាន", "noise cancelling"),
            ("ឥតខ្សែ", "wireless"),
            ("ប៊្លូធូស", "bluetooth"),
            ("ប្លូធូស", "bluetooth"),
            ("ការពារទឹក", "waterproof"),
            ("ធន់នឹងទឹក", "waterproof"),
            ("សាកលឿន", "fast charging"),
            ("អេក្រង់ធំ", "big screen"),
            ("អេក្រង់", "screen"),
            ("តម្លៃសមរម្យ", "affordable budget"),
            ("តម្លៃថោក", "cheap budget"),
            ("ថោកជាងគេ", "cheapest"),
            ("ថោក", "cheap budget"),
            ("ល្អជាងគេ", "best"),
            ("ល្អបំផុត", "best"),
            ("ស្រាល", "lightweight"),
            ("ប្រៀបធៀប", "compare"),
            ("មួយណា", "which one"),
        ],
        key=lambda item: len(item[0]),
        reverse=True,
    )
)

# Bounded LRU cache for LLM translations (small memory footprint: max 256 short strings)
_CACHE_MAX = 256
_TRANSLATION_CACHE: OrderedDict[str, str] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def has_khmer(text: str | None) -> bool:
    """Return True when `text` contains at least one Khmer Unicode character."""
    return bool(text and KHMER_CHAR_RE.search(text))


def normalize_khmer_digits(text: str | None) -> str:
    """Convert Khmer numerals (០-៩) to ASCII digits (0-9)."""
    return (text or "").translate(_KHMER_DIGITS)


def is_khmer_greeting(text: str | None) -> bool:
    """Return True for standalone Khmer greetings / thank-you / capability prompts."""
    return bool(text and KHMER_GREETING_RE.match(text.strip()))


def glossary_translate_khmer(query: str) -> str:
    """Fast, zero-dependency Khmer -> English translation for electronics queries.

    Preserves mixed English words/brands/numbers and converts Khmer price phrases
    (e.g., 'ក្រោម 50 ដុល្លារ' -> 'under $50'). If no electronics term, price phrase,
    or Latin keyword is found (e.g., an unrelated Khmer sentence), returns the
    normalized input unchanged so downstream relevance guardrails can reject it.
    """
    normalized = normalize_khmer_digits(query).strip()
    if not has_khmer(normalized):
        return normalized

    working = normalized
    matched_any = False

    for pattern, repl in (
        (_KHMER_RANGE_RE, r" between $\1 and $\2 "),
        (_KHMER_UNDER_RE, r" under $\1 "),
        (_KHMER_OVER_RE, r" over $\1 "),
        (_KHMER_DOLLAR_RE, r" $\1 "),
    ):
        updated, count = pattern.subn(repl, working)
        if count:
            working = updated
            matched_any = True

    for kh_term, en_term in _KHMER_GLOSSARY:
        if kh_term in working:
            working = working.replace(kh_term, f" {en_term} ")
            matched_any = True

    # Keep mixed-language Latin keywords (e.g., "laptop", "Samsung", "USB-C")
    has_latin = bool(re.search(r"[a-zA-Z0-9]", working))
    if not matched_any and not has_latin:
        return normalized

    # Drop remaining untranslated Khmer filler runs & Khmer punctuation
    cleaned = re.sub(r"[\u1780-\u17ff]+", " ", working)
    cleaned = " ".join(cleaned.split()).strip(" ,.?!;:")
    return cleaned if cleaned else normalized


def _sanitize_llm_translation(raw: str) -> str | None:
    """Validate and clean a single-line English translation returned by an LLM."""
    text = normalize_khmer_digits(raw or "").strip()
    if not text:
        return None
    # Take the first non-empty line in case the model added extra commentary
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if not first_line:
        return None
    first_line = _TRANSLATION_PREFIX_RE.sub("", first_line).strip()
    first_line = first_line.strip(" \"'«»`")
    first_line = " ".join(first_line.split())

    # Reject empty, overly long paragraphs, product-citation answers, or untranslated Khmer
    if not first_line or len(first_line) > 180:
        return None
    if _CITATION_LIKE_RE.search(first_line):
        return None
    if has_khmer(first_line):
        return None
    if not re.search(r"[a-zA-Z0-9]", first_line):
        return None
    return first_line


def _cache_get(key: str) -> str | None:
    with _CACHE_LOCK:
        val = _TRANSLATION_CACHE.get(key)
        if val is not None:
            _TRANSLATION_CACHE.move_to_end(key)
        return val


def _cache_put(key: str, value: str) -> None:
    with _CACHE_LOCK:
        _TRANSLATION_CACHE[key] = value
        _TRANSLATION_CACHE.move_to_end(key)
        while len(_TRANSLATION_CACHE) > _CACHE_MAX:
            _TRANSLATION_CACHE.popitem(last=False)


def clear_translation_cache() -> None:
    """Clear the in-memory Khmer translation cache (useful in tests)."""
    with _CACHE_LOCK:
        _TRANSLATION_CACHE.clear()


def translate_khmer_query(query: str, llm: Any = None) -> str:
    """Translate a Khmer (or mixed Khmer-English) query into an English IR search query.

    Uses `llm.stream(...)` when an LLM is available (cached in memory for repeat/follow-up
    turns), and gracefully falls back to `glossary_translate_khmer` if the LLM is offline
    or returns an unusable output. Non-Khmer queries are returned untouched.
    """
    normalized = normalize_khmer_digits(query).strip()
    if not has_khmer(normalized):
        return normalized

    if llm is not None:
        cached = _cache_get(normalized)
        if cached is not None:
            return cached

        messages = [
            {"role": "system", "content": _TRANSLATE_SYSTEM_PROMPT},
            {"role": "user", "content": normalized},
        ]
        try:
            chunks = list(llm.stream(messages))
            translated = _sanitize_llm_translation("".join(chunks))
            if translated:
                _cache_put(normalized, translated)
                return translated
        except Exception as exc:
            log.warning("LLM Khmer query translation failed, using glossary fallback: %s", exc)

    return glossary_translate_khmer(normalized)
