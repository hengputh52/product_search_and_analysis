"""Human relevance judgments and inter-annotator agreement utilities."""
import argparse
import csv
import json
import random
from pathlib import Path

from product_search_analysis.config import BENCHMARK_DIR, BENCHMARK_QUERIES_FILE


RUBRIC = """Human qrels grading rubric
0 = Not relevant
1 = Somewhat relevant
2 = Useful
3 = Highly relevant

Leave grade blank if the relevance is uncertain and use notes for team discussion.
"""


def load_qrels(path) -> dict[str, dict[str, int]]:
    """Load annotated qrels from CSV or JSON as query -> product_id -> grade."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "qrels" in data:
            data = data["qrels"]
        if isinstance(data, dict):
            result = {}
            for query, judgments in data.items():
                if isinstance(judgments, list):
                    result[str(query)] = {
                        str(row["product_id"]): int(row["grade"])
                        for row in judgments if row.get("grade") not in (None, "")
                    }
                else:
                    result[str(query)] = {str(pid): int(grade) for pid, grade in judgments.items()}
        else:
            result = {}
            for row in data:
                result.setdefault(str(row["query"]), {})[str(row["product_id"])] = int(row["grade"])
    elif path.suffix.lower() == ".csv":
        result = {}
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if not row.get("grade"):
                    continue
                result.setdefault(row["query"], {})[row["product_id"]] = int(row["grade"])
    else:
        raise ValueError("qrels must be a CSV or JSON file")

    for query, judgments in result.items():
        for product_id, grade in judgments.items():
            if grade not in (0, 1, 2, 3):
                raise ValueError(f"Invalid grade {grade} for {query!r} / {product_id}; expected 0..3")
    return result


def pool(retriever, queries=None, methods=None, top_k=10, seed=42,
         output=None, csv_path=None, json_path=None, output_dir=None) -> list[dict]:
    """Pool top candidates across rankers and return blinded annotation rows."""
    if queries is None:
        queries = json.loads(Path(BENCHMARK_QUERIES_FILE).read_text(encoding="utf-8"))
    if methods is None:
        from product_search_analysis.ranking.retrieve import available_methods
        methods = [m for m in ("tfidf", "bm25", "dense", "hybrid") if m in available_methods()]

    rng = random.Random(seed)
    rows = []
    seen = set()
    for judgment in queries:
        candidates = {}
        for method in methods:
            try:
                results = retriever.retrieve(judgment["query"], method, top_k)
            except (ValueError, FileNotFoundError):
                continue
            for rank, result in enumerate(results, start=1):
                candidates.setdefault(result["product_id"], result)
        for product_id, result in candidates.items():
            key = (judgment["query"], product_id)
            if key in seen:
                continue
            seen.add(key)
            doc = retriever.index.docs.get(product_id, {})
            rows.append({
                "query": judgment["query"],
                "group": judgment.get("group", "all"),
                "product_id": product_id,
                "title": doc.get("title", result.get("title", "")),
                "category": doc.get("category", result.get("category", "")),
                "price": doc.get("price", result.get("price", "")),
                "source": doc.get("source", result.get("source", "")),
                "source_url": doc.get("source_url", result.get("source_url", "")),
                "grade": "",
                "notes": "",
            })
    rng.shuffle(rows)

    if output_dir is not None:
        output_dir = Path(output_dir)
        csv_path = csv_path or output_dir / "qrels_pool.csv"
        json_path = json_path or output_dir / "qrels_pool.json"
    elif output is not None:
        output = Path(output)
        csv_path = csv_path or output
    csv_path = Path(csv_path or BENCHMARK_DIR / "qrels_pool.csv")
    json_path = Path(json_path or BENCHMARK_DIR / "qrels_pool.json")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["query", "group", "product_id", "title", "category", "price",
                  "source", "source_url", "grade", "notes"]
    mode = "x" if not csv_path.exists() else "w"
    with csv_path.open(mode, encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (csv_path.parent / "README_qrels.txt").write_text(RUBRIC, encoding="utf-8")
    return rows


def cohens_kappa(a, b, weights=None) -> float:
    """Cohen's kappa. weights=None uses unweighted; weights='quadratic' uses quadratic."""
    if weights == "quadratic":
        return quadratic_kappa(a, b)
    a = [int(v) for v in a]
    b = [int(v) for v in b]
    if len(a) != len(b) or not a:
        return 0.0
    categories = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    pa = {c: a.count(c) / n for c in categories}
    pb = {c: b.count(c) / n for c in categories}
    expected = sum(pa[c] * pb[c] for c in categories)
    if weights is None:
        return (observed - expected) / (1 - expected) if expected < 1 else 1.0

    observed_weighted = 0.0
    expected_weighted = 0.0
    for i in categories:
        for j in categories:
            if weights == "quadratic":
                weight = (i - j) ** 2
            else:
                weight = float(weights)
            max_distance = (max(categories) - min(categories)) ** 2
            w = 1 - weight / max_distance if max_distance else 1.0
            cell = sum(1 for x, y in zip(a, b) if x == i and y == j) / n
            observed_weighted += w * cell
            expected_weighted += w * pa[i] * pb[j]
    return (observed_weighted - expected_weighted) / (1 - expected_weighted) if expected_weighted < 1 else 1.0


def annotator_agreement(file_a, file_b) -> dict:
    """Compare two annotation files and list borderline disagreements."""
    qrels_a = load_qrels(file_a)
    qrels_b = load_qrels(file_b)
    common = {}
    disagreements = []
    for query in sorted(set(qrels_a) & set(qrels_b)):
        for product_id in sorted(set(qrels_a[query]) & set(qrels_b[query])):
            grade_a = qrels_a[query][product_id]
            grade_b = qrels_b[query][product_id]
            common.setdefault(query, {})[product_id] = (grade_a, grade_b)
            if grade_a != grade_b:
                disagreements.append({
                    "query": query, "product_id": product_id,
                    "a": grade_a, "b": grade_b,
                    "adjacent": abs(grade_a - grade_b) <= 1,
                })
    pairs = [value for judgments in common.values() for value in judgments.values()]
    a = [pair[0] for pair in pairs]
    b = [pair[1] for pair in pairs]
    exact = sum(x == y for x, y in zip(a, b)) / len(a) if a else 0.0
    adjacent = sum(abs(x - y) <= 1 for x, y in zip(a, b)) / len(a) if a else 0.0
    return {
        "exact_agreement": exact,
        "adjacent_agreement": adjacent,
        "kappa": cohens_kappa(a, b),
        "kappa_unweighted": cohens_kappa(a, b),
        "kappa_quadratic": quadratic_kappa(a, b),
        "disagreements": disagreements,
    }


def quadratic_kappa(a, b) -> float:
    """Cohen's kappa with quadratic weights on grades 0--3."""
    a = [int(v) for v in a]
    b = [int(v) for v in b]
    if len(a) != len(b) or not a:
        return 0.0
    categories = sorted(set(a) | set(b))
    n = len(a)
    max_distance = 9
    observed = expected = 0.0
    pa = {c: a.count(c) / n for c in categories}
    pb = {c: b.count(c) / n for c in categories}
    for i in categories:
        for j in categories:
            weight = 1 - (i - j) ** 2 / max_distance
            observed += weight * sum(1 for x, y in zip(a, b) if x == i and y == j) / n
            expected += weight * pa[i] * pb[j]
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


agreement = annotator_agreement


def main() -> None:
    parser = argparse.ArgumentParser(description="Human graded relevance pooling and agreement.")
    sub = parser.add_subparsers(dest="command", required=True)
    pool_parser = sub.add_parser("pool")
    pool_parser.add_argument("--queries", type=Path, default=BENCHMARK_QUERIES_FILE)
    pool_parser.add_argument("--top-k", type=int, default=10)
    pool_parser.add_argument("--methods", nargs="+",
                             default=["tfidf", "bm25", "dense", "hybrid"])
    pool_parser.add_argument("--seed", type=int, default=42)
    pool_parser.add_argument("--output", type=Path, default=BENCHMARK_DIR / "qrels_pool.csv")
    agreement_parser = sub.add_parser("agreement")
    agreement_parser.add_argument("file_a")
    agreement_parser.add_argument("file_b")
    args = parser.parse_args()

    if args.command == "agreement":
        result = annotator_agreement(args.file_a, args.file_b)
        print(f"Exact agreement: {result['exact_agreement']:.3%}")
        print(f"Adjacent agreement: {result['adjacent_agreement']:.3%}")
        print(f"Cohen kappa (unweighted): {result['kappa_unweighted']:.3f}")
        print(f"Cohen kappa (quadratic): {result['kappa_quadratic']:.3f}")
        if result["disagreements"]:
            print("Borderline disagreements:")
            for case in result["disagreements"]:
                print(f"- {case['query']} / {case['product_id']}: "
                      f"a={case['a']} b={case['b']}")
        return

    from product_search_analysis.ranking.retrieve import get_retriever
    queries = json.loads(args.queries.read_text(encoding="utf-8"))
    rows = pool(get_retriever(), queries, args.methods, args.top_k, args.seed,
                csv_path=args.output)
    print(f"Wrote {len(rows)} blinded annotations to {args.output}")


if __name__ == "__main__":
    main()
