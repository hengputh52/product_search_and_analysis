from product_search_analysis.search.text import tokenize
from product_search_analysis.search.text import tokenize_with_positions
import pytest


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Bluetooth SPEAKER!!!") == ["bluetooth", "speaker"]


def test_tokenize_removes_stop_words():
    # "the" and "and" are stop-words and should be dropped
    assert tokenize("the speaker and the bass") == ["speaker", "bass"]


def test_tokenize_removes_pronouns_but_keeps_us():
    # "my" in a query must not match WD "My Passport" drives; "us" can mean "US plug"
    assert tokenize("charge my phone") == ["charg", "phone"]
    assert tokenize("us plug") == ["us", "plug"]


def test_tokenize_stems_plural_to_singular():
    # a search for "speakers" and a product saying "speaker" must share a token
    assert tokenize("speakers") == tokenize("speaker")


def test_tokenize_keeps_digits():
    assert tokenize("20000mAh power bank") == ["20000mah", "power", "bank"]


def test_tokenize_strips_html():
    assert tokenize("<b>Waterproof</b> speaker") == ["waterproof", "speaker"]


def test_tokenize_handles_none_and_empty():
    assert tokenize(None) == []
    assert tokenize("") == []


@pytest.mark.parametrize("hyphenated,spaced,canonical", [
    ("USB-C", "usb c", "usbc"), ("USB-A", "usb a", "usba"),
    ("Type-C", "type c", "typec"), ("Type-A", "type a", "typea"),
    ("Wi-Fi", "wi fi", "wifi"), ("in-ear", "in ear", "inear"),
    ("on-ear", "on ear", "onear"), ("built-in", "built in", "builtin"),
    ("quad-core", "quad core", "quadcore"),
])
def test_technical_compounds(hyphenated, spaced, canonical):
    assert tokenize(hyphenated) == tokenize(spaced) == tokenize(canonical) == [canonical]


def test_decimals_models_and_unicode_hyphens():
    assert tokenize("15.6 3.5mm Bluetooth 5.3 802.11 WH-1000XM5") == [
        "15.6", "3.5mm", "bluetooth", "5.3", "802.11", "wh1000xm5"]
    assert tokenize("USB‑A") == ["usba"]
    assert tokenize("in-ear") != tokenize("on-ear")


def test_positions_preserve_stop_word_gaps():
    assert tokenize_with_positions("case for the phone") == [("case", 0), ("phone", 3)]
    assert tokenize_with_positions("the USB-A and 3.5mm", start_pos=10) == [("usba", 11), ("3.5mm", 13)]
    assert tokenize_with_positions(None) == []


def test_khmer_fallback_and_stop_words(monkeypatch):
    from product_search_analysis.search import text
    monkeypatch.setattr(text, "_khmer_segmenter", lambda: None)
    assert tokenize("ទូរស័ព្ទ និង កុំព្យូទ័រ") == ["ទូរស័ព្ទ", "កុំព្យូទ័រ"]
    assert tokenize("ទូរស័ព្ទ។កុំព្យូទ័រ") == ["ទូរស័ព្ទ", "កុំព្យូទ័រ"]
    assert tokenize_with_positions("ទូរស័ព្ទ និង phone") == [("ទូរស័ព្ទ", 0), ("phone", 2)]


def test_optional_khmer_segmenter(monkeypatch):
    from product_search_analysis.search import text
    monkeypatch.setattr(text, "_khmer_segmenter", lambda: lambda s: ["ទូរស័ព្ទ", "និង", "កុំព្យូទ័រ"])
    assert tokenize("ទូរស័ព្ទនិងកុំព្យូទ័រ") == ["ទូរស័ព្ទ", "កុំព្យូទ័រ"]


def test_khmer_library_requests_token_list(monkeypatch):
    import sys
    from types import SimpleNamespace
    from product_search_analysis.search import text
    calls = []
    def fake_word_tokenize(value, return_tokens=False):
        calls.append(return_tokens)
        return [value] if return_tokens else value
    monkeypatch.setitem(sys.modules, "khmernltk", SimpleNamespace(word_tokenize=fake_word_tokenize))
    text._khmer_segmenter.cache_clear()
    try:
        assert tokenize("ទូរស័ព្ទ") == ["ទូរស័ព្ទ"]
        assert calls == [True]
    finally:
        text._khmer_segmenter.cache_clear()


def test_normalization_modes():
    assert tokenize("speakers running", mode="none") == ["speakers", "running"]
    assert tokenize("speakers running", mode="stem") == ["speaker", "run"]
    assert tokenize("mice children running", mode="lemma") == ["mouse", "child", "run"]
    with pytest.raises(ValueError, match="mode"):
        tokenize("speaker", mode="invalid")
