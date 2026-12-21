"""Shared tokenizer: technical compounds, Khmer, normalization and offsets.

Known compounds have one canonical token (USB-C / USB C -> usbc). Positions
count these lexical units, including discarded stop words. Khmer uses optional
khmer-nltk; without it contiguous Khmer runs remain searchable.
"""
import re
from functools import lru_cache

import snowballstemmer

from product_search_analysis.cleaning import normalize_text

_COMPOUND_RE = re.compile(
    r"\b(?:usb[-\s]+[ac]|type[-\s]+[ac]|wi[-\s]+fi|"
    r"(?:in|on)[-\s]+ear|built[-\s]+in|quad[-\s]+core)\b", re.I
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9][a-z0-9]*)*(?:-[a-z0-9]+(?:\.[0-9][a-z0-9]*)*)*|[\u1780-\u17ff]+")
_KHMER_RE = re.compile(r"[\u1780-\u17ff]+")
_DASHES = str.maketrans({c: "-" for c in "‐‑‒–—−"})
_COMPOUNDS = frozenset("usbc usba typec typea wifi inear onear builtin quadcore".split())

# Words too common to help a search. Small on purpose - product text is short.
# Pronouns are dropped because queries use them ("charge my phone") and products
# almost never do, except brand names like WD "My Passport", which then outrank
# real matches. "us" is kept: in product text it usually means "US plug".
STOP_WORDS = frozenset("""
a an and are as at be but by for from has have in into is it its of on or not
that the their then there these this to was were will with you your
i me my we our he him his she her they them
""".split())
KHMER_STOP_WORDS = frozenset({"និង", "ឬ", "ជា", "នៅ", "ក្នុង", "ដែល", "របស់", "មាន", "សម្រាប់"})
_stemmer = snowballstemmer.stemmer("english")
_IRREGULAR = {"mice": "mouse", "children": "child", "men": "man", "women": "woman",
              "feet": "foot", "teeth": "tooth", "better": "good", "best": "good",
              "running": "run", "ran": "run", "bought": "buy"}


def normalize_compounds(text: str) -> str:
    """Canonicalize common spaced/hyphenated terms before stop-word filtering."""
    return _COMPOUND_RE.sub(lambda m: re.sub(r"[-\s]+", "", m.group()), text.translate(_DASHES))


@lru_cache(maxsize=1)
def _khmer_segmenter():
    try:
        from khmernltk import word_tokenize
        return lambda text: word_tokenize(text, return_tokens=True)
    except ImportError:
        return None


def lexical_tokens(text) -> list[str]:
    """Lexical units before stop-word filtering or stemming.

    The fallback splits Khmer at whitespace, zero-width spaces, punctuation or
    script changes; it does not claim dictionary segmentation.
    """
    words = _TOKEN_RE.findall(normalize_compounds(normalize_text(text).lower()))
    result = []
    for word in words:
        if _KHMER_RE.fullmatch(word):
            for run in re.findall(r"[\u1780-\u17d3\u17dc-\u17dd]+|[\u17e0-\u17e9]+", word):
                segmenter = _khmer_segmenter()
                result.extend(t for t in (segmenter(run) if segmenter else [run]) if _KHMER_RE.fullmatch(t))
        else:
            result.append(word.replace("-", ""))
    return result


@lru_cache(maxsize=8192)
def _lemma(word: str) -> str:
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    try:
        from nltk.stem import WordNetLemmatizer
        return WordNetLemmatizer().lemmatize(word)
    except (ImportError, LookupError):
        # Conservative plural fallback; never download a corpus implicitly.
        if len(word) > 4 and word.endswith("ies"):
            return word[:-3] + "y"
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            return word[:-1]
        return word


def tokenize_with_positions(text, start_pos: int = 0, mode: str = "stem") -> list[tuple[str, int]]:
    """Return (term, offset); discarded words still consume a position.

    Modes: stem (Snowball), lemma (optional WordNet / lightweight fallback), none.
    Decimals, mixed digit tokens and Khmer bypass English normalization.
    """
    if mode not in {"stem", "lemma", "none"}:
        raise ValueError("mode must be 'stem', 'lemma', or 'none'")
    result = []
    for pos, word in enumerate(lexical_tokens(text), start=start_pos):
        if word in STOP_WORDS or word in KHMER_STOP_WORDS:
            continue
        if word not in _COMPOUNDS and re.fullmatch(r"[a-z]+", word):
            if mode == "stem":
                word = _stemmer.stemWord(word)
            elif mode == "lemma":
                word = _lemma(word)
        result.append((word, pos))
    return result


def tokenize(text, mode: str = "stem") -> list[str]:
    """Return search terms; existing tokenize(text) callers retain the list API."""
    return [term for term, _ in tokenize_with_positions(text, mode=mode)]
