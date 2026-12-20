"""Tests for passage-level dense retrieval (ranking/dense.py).

No model is downloaded: a fake encoder turns text into word-count vectors over a tiny
vocabulary, so the tests are fast and run offline.
"""
import json

import numpy as np
import pytest

from product_search_analysis.ranking import dense
from product_search_analysis.ranking.dense import (
    DenseRanker,
    build_embeddings_from_jsonl,
    build_passages,
    load_dense_ranker,
    load_embeddings,
    product_vectors,
    save_embeddings,
)
from product_search_analysis.ranking.retrieve import Retriever
from product_search_analysis.search.index import Index

VOCAB = ["speaker", "bass", "battery", "charger", "phone", "screen", "waterproof", "music"]


def fake_vector(text: str) -> np.ndarray:
    words = text.lower().replace(",", " ").replace(":", " ").split()
    vector = np.array([words.count(w) for w in VOCAB], dtype=np.float32) + 1e-3
    return vector / np.linalg.norm(vector)


class FakeModel:
    """Stands in for SentenceTransformer: only encode() is used."""

    def encode(self, texts, **kwargs):
        return np.array([fake_vector(t) for t in texts], dtype=np.float32)


def words(n: int, word: str = "filler") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


# ---------- build_passages ----------

def test_short_product_is_one_passage_with_title_and_brand_prefix():
    passages = build_passages({"title": "Flip 6", "brand": "JBL", "description": "Portable speaker."})
    assert passages == ["Flip 6 (JBL): Portable speaker."]


def test_long_product_is_split_into_overlapping_passages():
    product = {"title": "Phone", "brand": "", "description": words(100)}
    passages = build_passages(product, max_words=40, overlap=10)
    bodies = [p.removeprefix("Phone: ").split() for p in passages]
    assert all(p.startswith("Phone: ") for p in passages)       # every passage keeps the product's name
    assert all(len(p.split()) <= 40 for p in passages)
    assert bodies[0][-10:] == bodies[1][:10]                     # neighbours share `overlap` words
    covered = {w for body in bodies for w in body}
    assert covered == set(words(100).split())                    # nothing is lost at the end


def test_passages_include_brand_features_and_specs_but_never_the_category():
    product = {"title": "Galaxy A55", "brand": "Samsung", "category": "smartphone",
               "description": "A phone.", "features": ["5000 mAh battery"],
               "specs": {"Screen": "6.6 inch", "Old price": "$500", "Category": "smartphone"}}
    text = " ".join(build_passages(product))
    assert "(Samsung)" in text
    assert "5000 mAh battery" in text and "Screen: 6.6 inch" in text
    assert "smartphone" not in text.lower()                      # the benchmark's relevance label
    assert "$500" not in text                                    # skipped spec


def test_features_already_in_the_description_are_not_repeated():
    product = {"title": "X", "description": "CPU: M2 | RAM: 8GB", "features": ["CPU: M2", "Wi-Fi 6"],
               "specs": {"RAM": "8GB"}}
    assert build_passages(product) == ["X: CPU: M2 | RAM: 8GB. Wi-Fi 6"]


def test_specs_saved_as_json_text_are_read():
    assert "Color: Black" in build_passages({"title": "X", "specs": json.dumps({"Color": "Black"})})[0]


def test_product_without_text_is_its_title_only():
    assert build_passages({"title": "Mystery box", "brand": "Acme"}) == ["Mystery box (Acme)"]
    assert build_passages({}) == []


def test_bad_passage_sizes_are_rejected():
    with pytest.raises(ValueError):
        build_passages({"title": "X"}, max_words=20, overlap=20)


def test_product_text_is_unchanged():
    assert dense.product_text("A", "b", ["c"]) == "A. b. c"


# ---------- DenseRanker: MaxP over passages ----------

def chunked_ranker() -> DenseRanker:
    passages = ["Phone (Acme): big screen phone",            # p1, passage 1
                "Phone (Acme): battery battery charger",      # p1, passage 2
                "Speaker (Boom): speaker bass music",         # p2
                "Charger (Volt): charger"]                    # p3
    ids = ["p1", "p1", "p2", "p3"]
    vectors = np.array([fake_vector(p) for p in passages])
    return DenseRanker(ids, vectors, fake_vector, passages=passages)


def test_product_scores_as_its_best_passage_and_appears_once():
    hits = chunked_ranker().search("battery charger", 10)
    assert [doc_id for doc_id, _ in hits] == ["p1", "p3", "p2"]    # p1 once, though it has 2 passages
    best = float(fake_vector("Phone (Acme): battery battery charger") @ fake_vector("battery charger"))
    assert hits[0][1] == pytest.approx(best)


def test_search_with_passages_returns_the_matching_passage():
    hit = chunked_ranker().search_with_passages("screen", 1)[0]
    assert hit["product_id"] == "p1"
    assert hit["matched_passage"] == "Phone (Acme): big screen phone"


def test_best_passage_picks_the_closest_passage_of_one_product():
    ranker = chunked_ranker()
    assert ranker.best_passage("p1", "charger battery") == "Phone (Acme): battery battery charger"
    assert ranker.best_passage("p1", "screen") == "Phone (Acme): big screen phone"
    assert ranker.best_passage("nope", "screen") is None


def test_equal_scores_are_ordered_by_product_id():
    vectors = np.array([[1.0, 0.0]] * 3)
    ranker = DenseRanker(["b", "a", "a"], vectors, lambda q: np.array([1.0, 0.0]))
    assert [doc_id for doc_id, _ in ranker.search("x", 5)] == ["a", "b"]


def test_one_vector_per_product_behaves_as_before():
    ranker = DenseRanker(["p1", "p2"], np.array([[1.0, 0.0], [0.0, 1.0]]), lambda q: np.array([0.0, 1.0]))
    assert ranker.search("x", 2) == [("p2", 1.0), ("p1", 0.0)]
    assert ranker.search_with_passages("x", 1)[0]["matched_passage"] is None
    assert ranker.search("x", 0) == []


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        DenseRanker(["p1"], np.zeros((2, 2)), fake_vector)


def test_retriever_adds_matched_passage_for_dense_and_hybrid():
    index = Index()
    index.add("p1", "Phone", "big screen phone", [], category="smartphone")
    index.add("p2", "Speaker", "speaker bass", [], category="speaker")
    index.add("p3", "Charger", "charger", [], category="charger")
    retriever = Retriever(index, rankers={"dense": chunked_ranker()})
    for method in ("dense", "hybrid"):
        top = retriever.retrieve("battery charger", method, 3)
        p1 = next(r for r in top if r["product_id"] == "p1")
        assert p1["matched_passage"] == "Phone (Acme): battery battery charger", method
        assert "dense_score" in p1
    assert "matched_passage" not in retriever.retrieve("charger", "bm25", 3)[0]


# ---------- saving and loading ----------

def test_chunked_embeddings_round_trip(tmp_path):
    path = tmp_path / "embeddings.npz"
    ranker = chunked_ranker()
    save_embeddings(ranker.ids, ranker.vectors, path, passages=ranker.passages, build_seconds=1.5)
    data = load_embeddings(path)
    assert data["ids"] == ranker.ids and data["passages"] == ranker.passages
    assert data["build_seconds"] == 1.5

    loaded = load_dense_ranker(path, model=FakeModel())
    expected = ranker.search("battery", 3)
    got = loaded.search("battery", 3)
    assert [doc_id for doc_id, _ in got] == [doc_id for doc_id, _ in expected]
    assert [score for _, score in got] == pytest.approx([score for _, score in expected])
    assert loaded.best_passage("p2", "music") == "Speaker (Boom): speaker bass music"


def test_old_embeddings_without_passages_still_load(tmp_path):
    path = tmp_path / "embeddings.npz"
    vectors = np.array([fake_vector("speaker"), fake_vector("charger")])
    # the format written before passages existed
    np.savez(path, ids=np.array(["p1", "p2"]), vectors=vectors, model=np.array(dense.DENSE_MODEL_NAME))
    ranker = load_dense_ranker(path, model=FakeModel())
    assert ranker.passages is None
    assert [doc_id for doc_id, _ in ranker.search("charger", 2)] == ["p2", "p1"]
    assert load_embeddings(path)["build_seconds"] is None


def test_embeddings_from_another_model_are_refused(tmp_path):
    path = tmp_path / "embeddings.npz"
    save_embeddings(["p1"], np.ones((1, 2), dtype=np.float32), path, model_name="some/other-model")
    with pytest.raises(ValueError, match="other-model"):
        load_dense_ranker(path, model=FakeModel())


def test_missing_embeddings_say_how_to_build_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="ranking.dense"):
        load_embeddings(tmp_path / "nothing.npz")


def test_product_vectors_averages_passages_per_product():
    ids, vectors = product_vectors(["b", "a", "a"], np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]))
    assert ids == ["a", "b"]
    assert vectors[0] == pytest.approx([2 ** -0.5, 2 ** -0.5])
    assert vectors[1] == pytest.approx([0.0, 1.0])


def write_jsonl(path, products):
    path.write_text("\n".join(json.dumps(p) for p in products) + "\n", encoding="utf-8")


def test_build_embeddings_from_jsonl(tmp_path):
    write_jsonl(tmp_path / "products_shop_2026-01-01_000000.jsonl", [
        {"product_id": "s:2", "title": "Speaker", "brand": "Boom", "description": "speaker bass"},
        {"product_id": "s:1", "title": "Old charger", "description": "charger"},
    ])
    # a newer export of s:1 replaces the older one
    write_jsonl(tmp_path / "products_shop_2026-02-01_000000.jsonl", [
        {"product_id": "s:1", "title": "Charger", "brand": "Volt", "description": "charger " + words(200)},
    ])
    (tmp_path / "products_notes.jsonl").write_text("not an export\n", encoding="utf-8")  # no timestamp: ignored

    ids, vectors, passages = build_embeddings_from_jsonl(FakeModel(), data_dir=tmp_path)
    assert ids[0] == "s:1" and ids[-1] == "s:2"                  # product_id order
    assert ids.count("s:1") > 1                                  # the long product was split
    assert all(p.startswith("Charger (Volt): ") for p, i in zip(passages, ids) if i == "s:1")
    assert vectors.shape == (len(ids), len(VOCAB))


def test_build_embeddings_from_jsonl_without_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="export"):
        build_embeddings_from_jsonl(FakeModel(), data_dir=tmp_path)


# ---------- multilingual models: presets, tokenizer audit, Khmer queries ----------

class FakeTokenizer:
    """Word-level tokenizer that knows only English words: like MiniLM's on Khmer text."""
    unk_token_id = 0
    model_max_length = 6

    def __call__(self, text, add_special_tokens=True):
        ids = [1 if word.isascii() else self.unk_token_id for word in text.split()]
        return {"input_ids": [101, *ids, 102] if add_special_tokens else ids}

    def num_special_tokens_to_add(self):
        return 2


def test_tokenizer_coverage_reports_unknown_khmer_tokens():
    report = dense.check_tokenizer_coverage(FakeTokenizer(), ["wireless earbuds", "ទូរស័ព្ទ ដៃ", "big ទូរស័ព្ទ"])
    english, khmer, mixed = report
    assert (english["script"], english["tokens"], english["unk_rate"]) == ("latin", 4, 0.0)
    assert (khmer["script"], khmer["unk_tokens"], khmer["unk_rate"]) == ("khmer", 2, 1.0)
    assert mixed["unk_rate"] == 0.5                       # special tokens are not counted


def test_tokenizer_coverage_flags_texts_over_the_model_limit():
    class FakeSentenceModel:
        tokenizer = FakeTokenizer()
        max_seq_length = 4

    short, long = dense.check_tokenizer_coverage(FakeSentenceModel(), ["a b", "a b c d e"])
    assert not short["over_limit"] and long["over_limit"]
    assert dense.check_tokenizer_coverage(FakeTokenizer(), ["a b c d e"])[0]["over_limit"]  # model_max_length 6


@pytest.fixture
def reload_config(monkeypatch):
    """Reload config with a changed environment, then put the real config back."""
    import importlib
    from product_search_analysis import config

    def reload(**env):
        for name in ("DENSE_MODEL_PROFILE", "DENSE_MODEL_NAME"):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return importlib.reload(config)

    yield reload
    monkeypatch.undo()
    importlib.reload(config)


def test_default_model_is_minilm_so_saved_embeddings_keep_working(reload_config):
    config = reload_config()
    assert config.DENSE_MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.DENSE_QUERY_PREFIX == config.DENSE_DOCUMENT_PREFIX == ""


def test_e5_profile_sets_its_prefixes(reload_config):
    config = reload_config(DENSE_MODEL_PROFILE="e5-multilingual")
    assert config.DENSE_MODEL_NAME == "intfloat/multilingual-e5-small"
    assert (config.DENSE_QUERY_PREFIX, config.DENSE_DOCUMENT_PREFIX) == ("query: ", "passage: ")


def test_model_name_overrides_the_profile(reload_config):
    assert reload_config(DENSE_MODEL_NAME="BAAI/bge-m3").DENSE_QUERY_PREFIX == ""
    config = reload_config(DENSE_MODEL_NAME="intfloat/multilingual-e5-small")
    assert config.DENSE_QUERY_PREFIX == "query: "         # a preset's model keeps its prefixes
    assert reload_config(DENSE_MODEL_NAME="my/own-model").DENSE_MODEL_NAME == "my/own-model"


def test_unknown_profile_is_refused(reload_config):
    with pytest.raises(ValueError, match="DENSE_MODEL_PROFILE"):
        reload_config(DENSE_MODEL_PROFILE="nope")


def test_benchmark_has_khmer_queries_on_real_categories():
    from product_search_analysis.config import CATEGORIES
    from product_search_analysis.ranking.benchmark import load_queries

    khmer = [q for q in load_queries() if q.get("group") == "khmer"]
    assert 8 <= len(khmer) <= 10
    assert all(dense._KHMER.search(q["query"]) for q in khmer)
    assert all(set(q["categories"]) <= set(CATEGORIES) for q in khmer)
    assert len({q["query"] for q in khmer}) == len(khmer)

