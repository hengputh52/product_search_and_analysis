from product_search_analysis.search import search_boolean
from product_search_analysis.search.index import Index
import json
import pytest


def make_index() -> Index:
    """A tiny in-memory index (no database) so the parser tests run fast and offline."""
    idx = Index()
    idx.add("p1", "JBL Bluetooth Speaker", "portable waterproof speaker", [])
    idx.add("p2", "Sony Headphones", "wireless bluetooth headphones", [])
    idx.add("p3", "Anker Power Bank", "20000mah portable charger", ["fast charging"])
    return idx


def ids(results) -> list[str]:
    return sorted(r["product_id"] for r in results)


def test_single_term():
    assert ids(search_boolean("speaker", make_index())) == ["p1"]


def test_stemmed_query_matches_document():
    # "speakers" stems to "speaker" and still finds p1
    assert ids(search_boolean("speakers", make_index())) == ["p1"]


def test_and():
    assert ids(search_boolean("bluetooth AND speaker", make_index())) == ["p1"]


def test_implicit_and():
    # adjacent terms are ANDed, so this equals "bluetooth AND speaker"
    assert ids(search_boolean("bluetooth speaker", make_index())) == ["p1"]


def test_or():
    assert ids(search_boolean("speaker OR headphones", make_index())) == ["p1", "p2"]


def test_not():
    # bluetooth (p1, p2) AND NOT speaker (p1) -> p2
    assert ids(search_boolean("bluetooth NOT speaker", make_index())) == ["p2"]


def test_or_binds_looser_than_and():
    # speaker OR (bluetooth AND headphones) -> p1, p2
    assert ids(search_boolean("speaker OR bluetooth AND headphones", make_index())) == ["p1", "p2"]


def test_parentheses_override_precedence():
    # (speaker OR headphones) AND bluetooth -> p1, p2
    assert ids(search_boolean("(speaker OR headphones) AND bluetooth", make_index())) == ["p1", "p2"]


def test_phrase_matches_adjacent_words():
    assert ids(search_boolean('"portable waterproof"', make_index())) == ["p1"]


def test_phrase_requires_adjacency():
    # p1 has "portable ... speaker" but not "portable speaker" adjacent
    assert ids(search_boolean('"portable speaker"', make_index())) == []


def test_empty_query_returns_nothing():
    assert search_boolean("", make_index()) == []


def test_stop_word_positions_and_stop_only_phrase():
    idx = Index()
    idx.add("gap", "case for the phone", "", [])
    idx.add("adjacent", "case phone", "", [])
    assert ids(search_boolean('"case phone"', idx)) == ["adjacent"]
    assert ids(search_boolean('"case for the phone"', idx)) == ["gap"]
    assert search_boolean('"to be or not to be"', idx) == []


def test_field_boundaries_even_with_large_proximity():
    idx = Index()
    idx.add("title", "Anker Power", "Bank", [])
    idx.add("features", "", "", ["power", "bank"])
    idx.add("brand", "Power", "", [], brand="Bank")
    idx.add("specs", "", "", [], specs={"Power": "", "Bank": "yes"})
    assert search_boolean('"power bank"', idx) == []
    assert search_boolean('"power bank"~1000', idx) == []
    assert ids(search_boolean("power AND bank", idx)) == ["brand", "features", "title"]


def test_brand_specs_and_category_exclusion():
    idx = Index()
    idx.add("p", "Device", "", [], brand="Acme", category="excludedcategory",
            specs={"Panel": "15.6", "Port": "USB-A", "Bluetooth": "5.3",
                   "Old price": "oldpricetoken", "Price (as shown)": "shownpricetoken", "Empty": None})
    for query in ["acme", "15.6", "usb a", '"USB-A"', '"Bluetooth 5.3"']:
        assert ids(search_boolean(query, idx)) == ["p"]
    for query in ["excludedcategory", "oldpricetoken", "shownpricetoken", "empty"]:
        assert search_boolean(query, idx) == []


def test_technical_and_khmer_queries():
    idx = Index()
    idx.add("in", "Wi-Fi in-ear USB-C 3.5mm ទូរស័ព្ទ", "", [])
    idx.add("on", "on-ear USB-A", "", [])
    assert ids(search_boolean('wi fi AND "usb c" AND 3.5mm', idx)) == ["in"]
    assert ids(search_boolean("in-ear", idx)) == ["in"]
    assert ids(search_boolean("on ear", idx)) == ["on"]
    assert ids(search_boolean("ទូរស័ព្ទ", idx)) == ["in"]


@pytest.mark.parametrize("query", ['"power bank', 'speaker "bank', '"power bank"~-1',
                                      '"power bank"~x', '"power bank"~', 'AND speaker',
                                      'speaker OR', 'speaker AND OR bank', '(speaker'])
def test_invalid_queries(query):
    with pytest.raises(ValueError):
        search_boolean(query, make_index())


def test_ordered_proximity_total_slop():
    idx = Index()
    for pid, title in [("a", "power bank"), ("b", "power portable bank"),
                       ("c", "power very portable bank"), ("d", "power one two three bank"),
                       ("e", "bank power"), ("f", "power power bank")]:
        idx.add(pid, title, "", [])
    assert ids(search_boolean('"power bank"~0', idx)) == ["a", "f"]
    assert ids(search_boolean('"power bank"~2', idx)) == ["a", "b", "c", "f"]
    idx.add("g", "power compact portable bank", "", [])
    assert ids(search_boolean('"power portable bank"~1', idx)) == ["b", "c", "g"]
    assert ids(search_boolean('"power power"', idx)) == ["f"]


def test_sorted_merges_and_shortest_first(monkeypatch):
    from product_search_analysis.search import boolean
    assert boolean._intersect(["a", "c", "e"], ["b", "c", "e", "f"]) == ["c", "e"]
    assert boolean._union(["a", "c"], ["b", "c", "d"]) == ["a", "b", "c", "d"]
    assert boolean._difference(["a", "b", "c"], ["b", "d"]) == ["a", "c"]
    assert boolean._difference(["a"], []) == ["a"]
    idx = Index()
    for pid, title in [("c", "common"), ("b", "common medium"), ("a", "common medium rare")]:
        idx.add(pid, title, "", [])
    idx.finalize()
    assert list(idx.positions("common")) == ["a", "b", "c"]
    calls = []
    merge = boolean._intersect
    def traced(left, right):
        calls.append((len(left), len(right)))
        return merge(left, right)
    monkeypatch.setattr(boolean, "_intersect", traced)
    assert ids(search_boolean("common AND medium AND rare", idx)) == ["a"]
    assert calls == [(1, 2), (1, 3)]
    assert ids(search_boolean("NOT rare", idx)) == ["b", "c"]


def test_offline_builder_and_index_round_trip(tmp_path):
    from product_search_analysis.search.index import build_index_from_jsonl, fields_sql, save_index, load_index
    older = {"product_id": "z", "title": "obsolete", "brand": "Acme", "category": "hidden", "specs": {"port": "USB-C"}}
    newer = {**older, "title": "New device"}
    (tmp_path / "products_shop_2026-01-01_000000.jsonl").write_text(json.dumps(older) + "\n", encoding="utf-8")
    (tmp_path / "products_shop_2026-01-02_000000.jsonl").write_text(
        json.dumps(newer) + "\n" + json.dumps({**newer, "product_id": "a"}) + "\n", encoding="utf-8")
    idx = build_index_from_jsonl(tmp_path)
    assert list(idx.positions("devic")) == ["a", "z"]
    assert ids(search_boolean("acme AND usb c", idx)) == ["a", "z"]
    assert search_boolean("obsolete OR hidden", idx) == []
    assert fields_sql().endswith("ORDER BY product_id")
    assert "specs" in fields_sql()
    path = tmp_path / "index.pkl"
    save_index(idx, path)
    assert ids(search_boolean('"new device"', load_index(path))) == ["a", "z"]
    idx.add("a", "Replacement", "", [])
    save_index(idx, path)
    assert ids(search_boolean("replacement", load_index(path))) == ["a"]
    assert ids(search_boolean("device", load_index(path))) == ["z"]


def test_empty_offline_exports_fail_clearly(tmp_path):
    from product_search_analysis.search.index import build_index_from_jsonl
    with pytest.raises(ValueError, match="No product exports"):
        build_index_from_jsonl(tmp_path)


def test_database_builder_includes_specs_and_brand():
    from types import SimpleNamespace
    from decimal import Decimal
    from product_search_analysis.search.index import build_index, fields_sql
    names = fields_sql().removeprefix("SELECT ").split(" FROM ")[0].split(", ")
    product = {"product_id": "p", "title": "Device", "description": "", "features": [],
               "brand": "Acme", "specs": {"Port": "USB-A"}, "price": Decimal("12.5"),
               "category": "hidden"}
    class Cursor:
        description = [SimpleNamespace(name=name) for name in names]
        def __iter__(self):
            yield [product.get(name) for name in names]
    class Connection:
        def execute(self, sql):
            assert sql == fields_sql()
            return Cursor()
    idx = build_index(Connection())
    assert ids(search_boolean("acme AND usb a", idx)) == ["p"]
    assert idx.docs["p"]["price"] == 12.5
    assert search_boolean("hidden", idx) == []


def test_legacy_pickle_and_separate_cached_paths(tmp_path):
    import pickle
    from product_search_analysis.search.index import load_index, save_index
    legacy = make_index()
    del legacy.field_ranges
    del legacy._finalized
    first = tmp_path / "legacy.pkl"
    first.write_bytes(pickle.dumps(legacy))
    restored = load_index(first)
    assert ids(search_boolean("bluetooth", restored)) == ["p1", "p2"]
    restored.add("p1", "Replacement", "", [])
    assert ids(search_boolean("bluetooth", restored)) == ["p2"]
    second = tmp_path / "other.pkl"
    save_index(Index(), second)
    assert load_index(second).docs == {}
    assert ids(search_boolean("bluetooth", load_index(first))) == ["p1", "p2"]
