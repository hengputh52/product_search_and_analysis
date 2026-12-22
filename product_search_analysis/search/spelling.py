"""Lightweight IR query spelling correction using Damerau-Levenshtein edit distance.

Builds a compact unstemmed vocabulary from the in-memory product index (titles, brands,
categories) plus canonical consumer-electronics & brand terms. Out-of-vocabulary query
tokens (e.g., "iphoine", "iphon", "headphne", "samsng", "wirless") are corrected to the
closest high-frequency catalog term before retrieval and guardrails run.

Design safeguards:
  - Pure Python stdlib (zero extra dependencies, <1 ms per query, <200 KB RAM).
  - Never modifies digits/model codes ("15", "g14", "5g", "20000mah"), short tokens
    (<=3 chars), Khmer/non-ASCII tokens, or known English shopping words.
  - Uses strict length-scaled edit-distance caps (d<=1 for len 4-6; d<=2 with matching
    first letter for len >=7) so unrelated off-topic words ("avenger", "doomdays",
    "chocolate", "minecraft") are never distorted into electronics terms.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Any
from weakref import WeakKeyDictionary

from product_search_analysis.config import CATEGORIES
from product_search_analysis.rag.filters import KNOWN_BRANDS

_WORD_RE = re.compile(r"[a-zA-Z]+")
_TOKEN_SPAN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")

# Canonical electronics, brand, and shopping constraint words always included as valid targets.
_CORE_ELECTRONICS_VOCAB: frozenset[str] = frozenset({
    *{w for cat in CATEGORIES for w in re.split(r"[-_\s]+", cat.lower()) if len(w) >= 4},
    *{b for b in KNOWN_BRANDS if b.isalpha() and len(b) >= 4},
    "iphone", "iphones", "ipad", "ipads", "macbook", "macbooks", "airpods", "imac",
    "galaxy", "pixel", "thinkpad", "ideapad", "zenbook", "vivobook", "chromebook",
    "ultrabook", "notebook", "notebooks", "laptop", "laptops", "desktop", "desktops",
    "computer", "computers", "phone", "phones", "smartphone", "smartphones",
    "tablet", "tablets", "smartwatch", "smartwatches", "watch", "watches", "wearable",
    "earbud", "earbuds", "earphone", "earphones", "headphone", "headphones", "headset",
    "headsets", "speaker", "speakers", "soundbar", "soundbars", "subwoofer",
    "monitor", "monitors", "television", "keyboard", "keyboards", "mechanical",
    "mouse", "printer", "printers", "camera", "cameras", "webcam", "microphone",
    "powerbank", "charger", "chargers", "charging", "cable", "cables", "adapter",
    "router", "wireless", "bluetooth", "waterproof", "portable", "lightweight",
    "noise", "cancelling", "canceling", "battery", "batteries", "screen", "display",
    "gaming", "office", "budget", "cheap", "cheaper", "cheapest", "affordable",
    "under", "over", "above", "below", "between", "price", "specs", "compare",
    "processor", "graphics", "memory", "storage", "fast", "compact", "durable",
})

# Common English query words (length >= 4) that should NOT be treated as typos even if
# they rarely appear in product titles.
_ENGLISH_KEEP_WORDS: frozenset[str] = frozenset({
    "about", "above", "after", "again", "against", "almost", "also", "alternative",
    "alternatives", "always", "another", "anything", "around", "back", "basic",
    "because", "before", "below", "best", "better", "between", "bigger", "both",
    "brand", "brands", "bright", "bring", "budget", "build", "built", "buying",
    "call", "calls", "carrying", "case", "cases", "cheap", "cheaper", "cheapest",
    "check", "choose", "class", "clean", "clear", "close", "color", "colors",
    "come", "comes", "comfortable", "compact", "compare", "comparison", "compatible",
    "cool", "cost", "could", "count", "counts", "cover", "covers", "daily", "dark",
    "data", "days", "deal", "deals", "decent", "deep", "design", "detail", "details",
    "device", "devices", "difference", "different", "does", "doing", "dollar", "dollars",
    "down", "draw", "drawing", "drive", "during", "each", "easy", "edit", "editing",
    "else", "enough", "even", "ever", "every", "everyday", "everything", "exact",
    "excellent", "expensive", "extra", "fast", "faster", "feature", "features",
    "feel", "file", "files", "film", "films", "find", "fine", "first", "fitness",
    "flat", "fold", "follow", "free", "from", "front", "full", "function", "gadget",
    "gadgets", "game", "games", "gaming", "general", "gift", "give", "goes", "going",
    "good", "great", "half", "hand", "hands", "hard", "have", "having", "hear",
    "heavy", "help", "helpful", "here", "high", "higher", "highest", "hold", "home",
    "hour", "hours", "house", "huge", "ideal", "image", "inch", "inches", "include",
    "includes", "including", "indoor", "inexpensive", "info", "information", "inside",
    "instead", "into", "item", "items", "just", "keep", "kind", "know", "large",
    "larger", "largest", "last", "lasting", "late", "latest", "less", "life", "light",
    "lighter", "lightweight", "like", "line", "link", "list", "listed", "listen",
    "listening", "little", "live", "living", "long", "longer", "longest", "look",
    "looking", "looks", "loud", "louder", "love", "lower", "lowest", "made", "main",
    "make", "makes", "making", "many", "match", "matching", "maximum", "mean",
    "medium", "meet", "meeting", "meetings", "might", "mini", "minimum", "minus",
    "mobile", "mode", "model", "models", "modern", "money", "month", "months", "more",
    "most", "mount", "move", "movie", "movies", "much", "multi", "music", "must",
    "name", "named", "near", "need", "needed", "needs", "neither", "never", "newest",
    "next", "nice", "night", "none", "normal", "note", "notes", "nothing", "number",
    "office", "often", "older", "ones", "online", "only", "onto", "open", "option",
    "options", "order", "original", "other", "others", "outdoor", "outdoors", "output",
    "outside", "over", "overall", "pack", "pair", "part", "parts", "party", "pass",
    "people", "perfect", "performance", "person", "personal", "photo", "photos",
    "pick", "picture", "pictures", "piece", "place", "plan", "play", "playing",
    "playtime", "please", "plug", "plus", "pocket", "point", "pool", "popular",
    "port", "portable", "ports", "possible", "power", "prefer", "premium", "pretty",
    "price", "priced", "prices", "pricing", "primary", "print", "printing", "pro",
    "product", "products", "professional", "program", "programming", "protect",
    "protection", "protective", "provide", "pure", "purpose", "quality", "question",
    "quick", "quiet", "quite", "range", "rate", "rated", "rating", "ratings", "read",
    "reading", "ready", "real", "really", "reason", "recommend", "recommendation",
    "recommendations", "recommended", "record", "recording", "regular", "related",
    "reliable", "remote", "replace", "replacement", "resistant", "resolution", "result",
    "results", "review", "reviews", "right", "room", "round", "running", "safe",
    "sale", "same", "save", "saving", "school", "scratch", "scratches", "screen",
    "screens", "search", "second", "seem", "selfie", "sell", "selling", "send",
    "series", "setup", "several", "shape", "share", "sharp", "short", "should",
    "show", "showing", "side", "signal", "silent", "similar", "simple", "since",
    "single", "size", "sized", "sizes", "sleep", "sleeve", "slim", "slow", "small",
    "smaller", "smallest", "smart", "smooth", "soft", "solid", "some", "someone",
    "something", "sometimes", "song", "songs", "soon", "sort", "sound", "sounds",
    "space", "spec", "special", "specific", "specifications", "specs", "speed",
    "spend", "sport", "sports", "stand", "standard", "standby", "start", "starting",
    "stay", "step", "steps", "still", "stock", "stop", "store", "story", "strap",
    "straps", "stream", "streaming", "strong", "student", "students", "studio",
    "study", "studying", "stuff", "style", "stylish", "such", "suggest", "suggestion",
    "suitable", "super", "support", "supports", "sure", "swim", "swimming", "switch",
    "system", "table", "take", "taking", "talk", "talking", "tall", "task", "tasks",
    "team", "tech", "tell", "term", "test", "text", "than", "thank", "thanks", "that",
    "their", "them", "then", "there", "these", "they", "thick", "thin", "thing",
    "things", "think", "third", "this", "those", "though", "three", "through", "time",
    "times", "tiny", "today", "together", "tone", "tools", "total", "touch", "tough",
    "track", "tracker", "tracking", "travel", "traveling", "travelling", "true",
    "truly", "turn", "twice", "type", "types", "ultra", "under", "unit", "unlike",
    "unlocked", "until", "upgrade", "usage", "used", "useful", "user", "users",
    "using", "usual", "usually", "value", "version", "versus", "very", "video",
    "videos", "view", "viewing", "voice", "volume", "wait", "walk", "walking", "wall",
    "want", "wanted", "warm", "warranty", "watch", "watching", "water", "waterproof",
    "watt", "watts", "wear", "wearing", "weather", "week", "weeks", "weight", "well",
    "were", "what", "when", "where", "which", "while", "white", "whole", "whom",
    "whose", "wide", "wifi", "will", "wind", "window", "windows", "wire", "wired",
    "wireless", "with", "within", "without", "wonder", "word", "words", "work",
    "working", "workout", "workouts", "works", "world", "worth", "would", "write",
    "writing", "wrong", "year", "years", "yellow", "your", "yourself", "zero", "zoom",
})

_MIN_CATALOG_DF = 5
_CACHE: WeakKeyDictionary[Any, "SpellCorrector"] = WeakKeyDictionary()
_DEFAULT_CORRECTOR: "SpellCorrector | None" = None


def damerau_levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    """Optimal string alignment (Damerau-Levenshtein) distance with early exit > max_dist."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la == 0:
        return lb
    if lb == 0:
        return la

    prev2: list[int] | None = None
    prev = list(range(lb + 1))

    for i in range(1, la + 1):
        ca = a[i - 1]
        curr = [i] + [0] * lb
        row_min = i
        for j in range(1, lb + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            val = min(
                prev[j] + 1,          # deletion
                curr[j - 1] + 1,      # insertion
                prev[j - 1] + cost,   # substitution
            )
            if (
                prev2 is not None
                and i > 1
                and j > 1
                and ca == b[j - 2]
                and a[i - 2] == cb
            ):
                trans = prev2[j - 2] + 1
                if trans < val:
                    val = trans
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev
        prev = curr

    return prev[lb]


class SpellCorrector:
    """Catalog-grounded IR spelling corrector using Damerau-Levenshtein distance."""

    def __init__(
        self,
        target_freq: dict[str, int],
        known_words: set[str],
        priority_words: frozenset[str] = _CORE_ELECTRONICS_VOCAB,
    ):
        self._target_freq = target_freq
        self._known_words = known_words
        self._priority_words = priority_words
        # Bucket candidate words by length for fast lookup
        self._by_len: dict[int, list[str]] = {}
        for word in target_freq:
            self._by_len.setdefault(len(word), []).append(word)

    @classmethod
    def from_index(cls, index: Any = None) -> "SpellCorrector":
        """Build (and cache) a SpellCorrector from an in-memory inverted Index."""
        global _DEFAULT_CORRECTOR
        if index is None:
            if _DEFAULT_CORRECTOR is None:
                target_freq = {w: 50 for w in _CORE_ELECTRONICS_VOCAB}
                known = set(_CORE_ELECTRONICS_VOCAB) | set(_ENGLISH_KEEP_WORDS)
                _DEFAULT_CORRECTOR = cls(target_freq=target_freq, known_words=known)
            return _DEFAULT_CORRECTOR

        cached = _CACHE.get(index)
        if cached is not None:
            return cached

        doc_freq: Counter[str] = Counter()
        docs = getattr(index, "docs", None) or {}
        for doc in docs.values():
            if not isinstance(doc, dict):
                continue
            header = " ".join(
                str(doc.get(field) or "")
                for field in ("title", "brand", "category")
            ).lower()
            words = {w for w in _WORD_RE.findall(header) if len(w) >= 4}
            for w in words:
                doc_freq[w] += 1

        # Targets: high-frequency catalog header terms + canonical electronics/brand words
        min_df = _MIN_CATALOG_DF if len(docs) >= 50 else 1
        target_freq: dict[str, int] = {
            word: freq for word, freq in doc_freq.items() if freq >= min_df
        }
        for word in _CORE_ELECTRONICS_VOCAB:
            target_freq[word] = max(target_freq.get(word, 0), 25)

        # Known words never get overwritten: frequent catalog words + English shopping words
        known_min_df = 3 if len(docs) >= 50 else 1
        known_words: set[str] = (
            {word for word, freq in doc_freq.items() if freq >= known_min_df}
            | set(_CORE_ELECTRONICS_VOCAB)
            | set(_ENGLISH_KEEP_WORDS)
        )

        corrector = cls(target_freq=target_freq, known_words=known_words)
        try:
            _CACHE[index] = corrector
        except TypeError:
            pass
        return corrector

    def correct_word(self, word: str) -> str:
        """Return the best catalog correction for a single alphabetic token, or `word` unchanged."""
        low = word.lower()
        n = len(low)
        if n < 4 or not low.isascii() or not low.isalpha():
            return word
        if low in self._known_words:
            return word

        max_dist = 1 if n <= 6 else 2
        best_word: str | None = None
        best_key: tuple[int, int, int, int, int, str] | None = None

        for cand_len in range(max(4, n - max_dist), n + max_dist + 1):
            for cand in self._by_len.get(cand_len, ()):
                # 4-letter tokens have too many 1-substitution collisions with unrelated
                # English words (e.g. "cake"->"case", "song"->"sony", "cook"->"dock").
                # Only correct 4-letter tokens when they are an adjacent transposition of a
                # 4-letter priority word (e.g. "snoy"->"sony", "ipda"->"ipad") or missing
                # 1 letter from a 5-letter priority word (e.g. "undr"->"under", "ankr"->"anker").
                if n == 4:
                    if cand not in self._priority_words:
                        continue
                    if cand_len == 4 and sorted(cand) != sorted(low):
                        continue
                    if cand_len == 5 and cand[0] != low[0]:
                        continue
                    if cand_len < 4:
                        continue
                dist = damerau_levenshtein(low, cand, max_dist=max_dist)
                if dist > max_dist:
                    continue
                # For edit distance 2, require matching first character to prevent
                # unrelated off-topic words from snapping to random electronics words.
                if dist >= 2 and cand[0] != low[0]:
                    continue
                same_first = 0 if cand[0] == low[0] else 1
                is_priority = 0 if cand in self._priority_words else 1
                freq = self._target_freq.get(cand, 0)
                len_diff = abs(cand_len - n)
                key = (dist, same_first, is_priority, -freq, len_diff, cand)
                if best_key is None or key < best_key:
                    best_key = key
                    best_word = cand

        return best_word if best_word is not None else word

    def correct_query(self, query: str) -> tuple[str, dict[str, str]]:
        """Correct misspelled ASCII tokens in `query`, returning (corrected_query, changes)."""
        text = (query or "").strip()
        if not text:
            return text, {}

        changes: dict[str, str] = {}

        def _replace(match: re.Match[str]) -> str:
            token = match.group(0)
            # Leave hyphenated codes (usb-c, wh-1000xm5) and alphanumeric tokens untouched
            if "-" in token or any(ch.isdigit() for ch in token):
                return token
            fixed = self.correct_word(token)
            if fixed.lower() != token.lower():
                changes[token] = fixed
                return fixed
            return token

        corrected = _TOKEN_SPAN_RE.sub(_replace, text)
        return corrected, changes


def correct_query(query: str, index: Any = None) -> tuple[str, dict[str, str]]:
    """Convenience wrapper: correct query typos against `index` and return (corrected, changes)."""
    return SpellCorrector.from_index(index).correct_query(query)


def format_spelling_notice(
    corrected_query: str,
    changes: dict[str, str],
    *,
    is_khmer: bool = False,
) -> str:
    """Format a user-facing 'Did you mean ...' notice explaining corrected typo words."""
    if not changes:
        return ""
    items = list(changes.items())
    if is_khmer:
        if len(items) == 1:
            wrong, right = items[0]
            return f"តើអ្នកចង់មានន័យថា **{right}** ជំនួសឱ្យ `{wrong}` មែនទេ? ខាងក្រោមនេះជាលទ្ធផលដែលបានកែតម្រូវ៖"
        pairs = ", ".join(f"**{right}** (ជំនួសឱ្យ `{wrong}`)" for wrong, right in items)
        return f"តើអ្នកចង់មានន័យថា {pairs} មែនទេ? ខាងក្រោមនេះជាលទ្ធផលដែលបានកែតម្រូវ៖"

    if len(items) == 1:
        wrong, right = items[0]
        return f"Did you mean **{corrected_query}**? Showing results for **{right}** instead of `{wrong}`."
    parts = [f"**{right}** (instead of `{wrong}`)" for wrong, right in items]
    joined = f"{', '.join(parts[:-1])} and {parts[-1]}" if len(parts) > 2 else " and ".join(parts)
    return f"Did you mean **{corrected_query}**? Showing results for {joined}."

