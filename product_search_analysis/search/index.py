"""Positional index over title, brand, description, features and informative specs.

Documents come from PostgreSQL or local JSONL exports; each
product is one document keyed by its product_id. The index stores, for every
term, which products contain it and at which positions - the positions are what
make phrase queries ("bluetooth speaker") possible.

Build it and save it to disk:
    python -m product_search_analysis.search.index
    python -m product_search_analysis.search.index --from-jsonl
Then query it from code:
    from product_search_analysis.search import search_boolean
"""
import argparse
import pickle
from decimal import Decimal
from pathlib import Path

from product_search_analysis.config import DATA_DIR, FIELD_POSITION_GAP, INDEX_FILE, SEARCH_RESULT_FIELDS
from product_search_analysis.search.text import tokenize_with_positions

# Lexical search fields; dense retrieval retains its title/description/features API.
SEARCHED_FIELDS = ["title", "brand", "description", "features", "specs"]
_SKIPPED_SPECS = {"price (as shown)", "old price"}


def document_fields(title, description, features, brand=None, specs=None) -> list[str]:
    """Searchable text fields, excluding category and uninformative specs."""
    fields = [title, brand, description, *(features or [])]
    for key, value in (specs or {}).items():
        if str(key).strip().lower() not in _SKIPPED_SPECS and value is not None and str(value).strip():
            if value != [] and value != {}:
                fields.append(f"{key}: {value}")
    return [str(f) for f in fields if f is not None and str(f).strip()]


def _document_tokens(title, description, features, brand=None, specs=None) -> list[str]:
    """Flat terms for diagnostics; indexing separately retains field boundaries."""
    return [term for field in document_fields(title, description, features, brand, specs)
            for term, _ in tokenize_with_positions(field)]


class Index:
    """An inverted index you can query.

    postings: term -> {product_id: [position, ...]}   (positions enable phrase search;
              the number of positions is also the term frequency used by TF-IDF and BM25)
    docs:     product_id -> {"title", "source_url", ...config.SEARCH_RESULT_FIELDS}
              (only to show results; this text is not searched)
    """

    def __init__(self):
        self.postings: dict[str, dict[str, list[int]]] = {}
        self.docs: dict[str, dict] = {}
        self.field_ranges: dict[str, list[tuple[int, int]]] = {}
        self._finalized = False

    def add(self, product_id, title, description, features, source_url=None, **info) -> None:
        """Index one product. `info` = extra fields to show with results (brand, category, ...)."""
        if product_id in self.docs:
            # Re-adding an ID replaces its old text, including removed terms.
            for term in list(self.postings):
                self.postings[term].pop(product_id, None)
                if not self.postings[term]:
                    del self.postings[term]
        self.docs[product_id] = {"title": title, "source_url": source_url, **info}
        if not hasattr(self, "field_ranges"):
            self.field_ranges = {}  # allow additions to older pickled indexes
        self.field_ranges[product_id] = []
        start = 0
        for field in document_fields(title, description, features, info.get("brand"), info.get("specs")):
            tokens = tokenize_with_positions(field, start_pos=start)
            if tokens:
                self.field_ranges[product_id].append((start, tokens[-1][1]))
                for term, position in tokens:
                    self.postings.setdefault(term, {}).setdefault(product_id, []).append(position)
                start = tokens[-1][1] + 1
            start += FIELD_POSITION_GAP
        self._finalized = False

    def finalize(self):
        """Sort posting doc IDs once after mutations; preserve the dict API."""
        if not getattr(self, "_finalized", False):
            self.postings = {term: dict(sorted(posting.items())) for term, posting in self.postings.items()}
            self.docs = dict(sorted(self.docs.items()))
            self._finalized = True
        return self

    @property
    def doc_ids(self) -> set:
        """Every product_id in the index (needed to evaluate NOT)."""
        return set(self.docs)

    def positions(self, term) -> dict:
        """product_id -> [positions] for one already-stemmed term ({} if absent)."""
        return self.postings.get(term, {})


def _plain(value):
    """PostgreSQL NUMERIC comes back as Decimal; plain floats are easier to use and print."""
    return float(value) if isinstance(value, Decimal) else value


def fields_sql() -> str:
    """SELECT the searched fields + the result fields (each column once)."""
    columns = dict.fromkeys(["product_id", *SEARCHED_FIELDS, *SEARCH_RESULT_FIELDS])
    return f"SELECT {', '.join(columns)} FROM products ORDER BY product_id"


def build_index(conn) -> Index:
    """Read every product from the database and build the inverted index."""
    index = Index()
    cursor = conn.execute(fields_sql())
    names = [column.name for column in cursor.description]
    for values in cursor:
        row = dict(zip(names, values))
        info = {field: _plain(row[field]) for field in SEARCH_RESULT_FIELDS if field != "title"}
        info["specs"] = row.get("specs") or {}
        index.add(row["product_id"], row["title"], row["description"], row["features"], **info)
    return index.finalize()


def build_index_from_jsonl(data_dir=DATA_DIR) -> Index:
    """Build offline from exports; newest snapshot wins for each product ID."""
    from product_search_analysis.rag.details import load_details

    details = load_details(Path(data_dir))
    if not details:
        raise ValueError(f"No product exports found in {data_dir}")
    index = Index()
    for product_id, row in sorted(details.items()):
        info = {field: _plain(row.get(field)) for field in SEARCH_RESULT_FIELDS if field != "title"}
        info["specs"] = row.get("specs") or {}
        index.add(product_id, row.get("title"), row.get("description"), row.get("features"), **info)
    return index.finalize()


def save_index(index: Index, path=INDEX_FILE) -> None:
    """Write the index to disk (pickle: fast to reload, keeps sets/dicts as-is)."""
    path = Path(path)
    index.finalize()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(index, f)


_cached: Index | None = None
_cached_key = None


def load_index(path=INDEX_FILE) -> Index:
    """Load the index from disk once and reuse it on later calls."""
    global _cached, _cached_key
    path = Path(path)
    key = (path.resolve(), path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None
    if _cached is None or key != _cached_key or key is None:
        if not path.exists():
            raise FileNotFoundError(
                f"No index at {path}. Build it first: "
                "python -m product_search_analysis.search.index --from-jsonl"
            )
        with open(path, "rb") as f:
            _cached = pickle.load(f)
        _cached.finalize()
        _cached_key = key
    return _cached


def main() -> None:
    # Import the module under its real name and build through it, so the pickled
    # Index class is 'product_search_analysis.search.index.Index' and not '__main__.Index'
    # (python -m runs this file as __main__, a second copy of this module).
    from product_search_analysis.search import index as index_module

    parser = argparse.ArgumentParser(description="Build the positional product index.")
    parser.add_argument("--from-jsonl", action="store_true", help="use local exports without PostgreSQL")
    args = parser.parse_args()
    if args.from_jsonl:
        index = index_module.build_index_from_jsonl()
    else:
        from product_search_analysis import db
        with db.connect() as conn:
            index = index_module.build_index(conn)
    index_module.save_index(index)
    print(f"Indexed {len(index.docs)} products, {len(index.postings)} unique terms "
          f"-> {INDEX_FILE}")


if __name__ == "__main__":
    main()
