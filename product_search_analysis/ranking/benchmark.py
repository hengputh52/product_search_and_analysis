"""Benchmark every registered retrieval method on the same queries.

Queries live in benchmark_queries.json (config.BENCHMARK_QUERIES_FILE), one object each:
    {"query": "jbl speaker",                      the search text
     "categories": ["speaker", "audio"],           result categories that count as relevant
     "title_words": ["jbl"],                       optional: words the title must also contain
     "group": "brand",                             optional: averaged separately in the report
     "note": "..."}                                optional: why the judgment looks like this
Add a query by adding an object; no code change needed.

We have no hand-labelled relevance judgments, so relevance is approximated
automatically from the shop's category (+ title words). Categories are noisy and
are NOT part of the indexed text, so the check is fair to every method but only
approximate: compare methods with each other, don't read the numbers as exact quality.

Metrics (k = --top-k, default 10), defined in METRICS below; add one with one line:
    P@5, P@k    share of the top 5 / top k results that are relevant
    R@k         share of ALL relevant products that made it into the top k. Our categories
                hold many products (often 100+), so R@10 is small by design: at most 10 / total
    F1@k        harmonic mean of P@k and R@k
    MAP@k       mean of Average Precision: precision at each relevant rank, divided by
                ALL relevant products (slide formula), so it is small like R@k
    MRR         1 / rank of the first relevant result (0 if none), averaged
    nDCG@k      rewards relevant results near the top; 1.0 = perfect order
    ms/query    average search time, after one warm-up query per method

Run (needs the index and the embeddings, see retrieve.py):
    python -m product_search_analysis.ranking.benchmark                          # every method
    python -m product_search_analysis.ranking.benchmark --methods tfidf bm25 --top-k 20
    python -m product_search_analysis.ranking.benchmark --queries my_queries.json
Results are printed and saved to data/benchmark/benchmark_<date_time>.{md,json}.
"""
import argparse
import json
import logging
import math
import time
import random
from datetime import datetime
from pathlib import Path

from product_search_analysis.config import BENCHMARK_DIR, BENCHMARK_QUERIES_FILE, DEFAULT_TOP_K
from product_search_analysis.ranking.retrieve import available_methods, get_retriever


# ---------- relevance and metrics (pure functions, tested in test/test_search_ranking.py) ----------

def is_relevant(doc: dict, judgment: dict) -> bool:
    """Approximate relevance: expected category, and the required title words if any."""
    if doc.get("category") not in judgment["categories"]:
        return False
    title = (doc.get("title") or "").lower()
    return all(word.lower() in title for word in judgment.get("title_words", []))


def precision_at(relevant: list[bool | int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(bool(rel) for rel in relevant[:k]) / k


def recall_at(relevant: list[bool | int], k: int, total_relevant: int) -> float:
    """Share of all relevant documents found in the top k."""
    if k <= 0 or total_relevant <= 0:
        return 0.0
    return sum(bool(rel) for rel in relevant[:k]) / total_relevant


def f1_at(relevant: list[bool | int], k: int, total_relevant: int) -> float:
    precision = precision_at(relevant, k)
    recall = recall_at(relevant, k, total_relevant)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def average_precision(relevant: list[bool | int], k: int, total_relevant: int) -> float:
    """AP@k using the slide formula (1 / R) * sum(P(i) * rel(i))."""
    if k <= 0 or total_relevant <= 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, rel in enumerate(relevant[:k], start=1):
        if rel:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / total_relevant


def reciprocal_rank(relevant: list[bool]) -> float:
    for rank, rel in enumerate(relevant, start=1):
        if rel:
            return 1 / rank
    return 0.0


def ndcg_at(relevant: list[bool | int], k: int, total_relevant: int,
            ideal: list[bool | int] | None = None) -> float:
    """nDCG@k with binary or graded (0--3) relevance.

    Gain is exponential: (2**grade - 1) / log2(rank + 1).  Binary calls remain
    unchanged because True=1 and False=0 give the standard binary gain.
    """
    if k <= 0:
        return 0.0

    def gain(value):
        grade = int(value) if value is not None else 0
        return max(2 ** grade - 1, 0)

    dcg = sum(gain(rel) / math.log2(rank + 1)
              for rank, rel in enumerate(relevant[:k], start=1))
    if ideal is not None:
        ideal_grades = list(ideal)
    else:
        # Binary/list calls retain the old definition: the first total_relevant
        # positions are ideal.  Graded lists use the best available grades.
        has_grades = any(isinstance(rel, int) and not isinstance(rel, bool) for rel in relevant)
        if has_grades:
            ideal_grades = sorted((int(rel) for rel in relevant), reverse=True)
        else:
            ideal_grades = [1] * max(0, total_relevant) + [0] * max(0, k)
    ideal_grades = sorted((int(v) for v in ideal_grades), reverse=True)[:k]
    idcg = sum(gain(rel) / math.log2(rank + 1)
               for rank, rel in enumerate(ideal_grades, start=1))
    return dcg / idcg if idcg else 0.0


# Metric name (with {k} filled in) -> function(relevant flags, k, number of relevant products).
# Add a metric here and it shows up in every report.
METRICS = {
    "P@1": lambda relevant, k, total: precision_at(relevant, 1),
    "P@3": lambda relevant, k, total: precision_at(relevant, 3),
    "P@5": lambda relevant, k, total: precision_at(relevant, 5),
    "P@{k}": lambda relevant, k, total: precision_at(relevant, k),
    "R@5": lambda relevant, k, total: recall_at(relevant, 5, total),
    "R@{k}": lambda relevant, k, total: recall_at(relevant, k, total),
    "F1@{k}": lambda relevant, k, total: f1_at(relevant, k, total),
    "MAP@{k}": lambda relevant, k, total: average_precision(relevant, k, total),
    "MRR": lambda relevant, k, total: reciprocal_rank(relevant),
    "nDCG@5": lambda relevant, k, total: ndcg_at(relevant, 5, total),
    "nDCG@{k}": lambda relevant, k, total: ndcg_at(relevant, k, total),
}
TIME_METRIC = "ms/query"


# ---------- running ----------

def load_queries(path: Path = BENCHMARK_QUERIES_FILE) -> list[dict]:
    queries = json.loads(Path(path).read_text(encoding="utf-8"))
    for q in queries:
        if not q.get("query") or not q.get("categories"):
            raise ValueError(f"{path}: every query needs 'query' and 'categories': {q}")
    return queries


def _average(rows: list[dict], names: list[str]) -> dict:
    return {name: sum(row[name] for row in rows) / len(rows) for name in names}


def run_benchmark(retriever, queries: list[dict], methods: list[str], k: int,
                  qrels: dict | None = None) -> dict:
    """Run every query with every method.
    Returns {"summary": {method: metrics}, "by_group": {group: {method: metrics}}, "per_query": [...]}."""
    metric_names = [name.format(k=k) for name in METRICS] + [TIME_METRIC]
    # how many relevant products exist for each query (for nDCG); same for every method
    if qrels:
        totals = [
            sum(grade > 0 for grade in qrels.get(q["query"], {}).values())
            for q in queries
        ]
    else:
        totals = [sum(is_relevant(doc, q) for doc in retriever.index.docs.values()) for q in queries]

    per_query = []
    for method in methods:
        if queries:
            retriever.retrieve(queries[0]["query"], method, k) # warm-up: build ranker / load model
        for judgment, total_relevant in zip(queries, totals):
            start = time.perf_counter()
            results = retriever.retrieve(judgment["query"], method, k)
            elapsed_ms = (time.perf_counter() - start) * 1000

            if qrels:
                grades = qrels.get(judgment["query"], {})
                relevant = [grades.get(r["product_id"], 0) for r in results]
            else:
                relevant = [is_relevant(r, judgment) for r in results]
            scores = {name.format(k=k): metric(relevant, k, total_relevant) for name, metric in METRICS.items()}
            per_query.append({"method": method, "query": judgment["query"],
                              "group": judgment.get("group", "all"), **scores, TIME_METRIC: elapsed_ms,
                              "top_3": [r.get("title") for r in results[:3]]})

    summary = {m: _average([r for r in per_query if r["method"] == m], metric_names) for m in methods}
    groups = list(dict.fromkeys(r["group"] for r in per_query))
    by_group = {g: {m: _average([r for r in per_query if r["method"] == m and r["group"] == g], metric_names)
                    for m in methods} for g in groups}
    cutoffs = {}
    cutoff_metric_names = ("P", "R", "F1", "MAP", "nDCG")
    for cutoff in (1, 3, 5, 10):
        cutoffs[str(cutoff)] = {}
        for method in methods:
            cutoff_values = {}
            for query_row in (r for r in per_query if r["method"] == method):
                judgment = next(q for q in queries if q["query"] == query_row["query"])
                if qrels:
                    grades = qrels.get(judgment["query"], {})
                    total_relevant = sum(v > 0 for v in grades.values())
                    relevant = [grades.get(r["product_id"], 0)
                                 for r in retriever.retrieve(judgment["query"], method, cutoff)]
                else:
                    total_relevant = sum(is_relevant(doc, judgment) for doc in retriever.index.docs.values())
                    relevant = [is_relevant(r, judgment)
                                for r in retriever.retrieve(judgment["query"], method, cutoff)]
                cutoff_values.setdefault("P", []).append(precision_at(relevant, cutoff))
                cutoff_values.setdefault("R", []).append(recall_at(relevant, cutoff, total_relevant))
                cutoff_values.setdefault("F1", []).append(f1_at(relevant, cutoff, total_relevant))
                cutoff_values.setdefault("MAP", []).append(average_precision(relevant, cutoff, total_relevant))
                cutoff_values.setdefault("nDCG", []).append(ndcg_at(relevant, cutoff, total_relevant))
            cutoffs[str(cutoff)][method] = {
                name + f"@{cutoff}": sum(vals) / len(vals) if vals else 0.0
                for name, vals in cutoff_values.items()
            }
    return {"summary": summary, "by_group": by_group, "per_query": per_query,
            "cutoffs": cutoffs}


def _table(rows: dict[str, dict], first_column: str) -> list[str]:
    names = list(next(iter(rows.values())))
    lines = [f"| {first_column} | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, scores in rows.items():
        lines.append(f"| {label} | " + " | ".join(
            f"{scores[n]:.1f}" if n == TIME_METRIC else f"{scores[n]:.3f}" for n in names) + " |")
    return lines


def paired_comparison(per_query: list[dict], method_a: str, method_b: str,
                      metric: str) -> dict:
    """Paired comparison of two methods on the same queries."""
    a = {}
    b = {}
    if isinstance(per_query, dict) and method_a in per_query and method_b in per_query:
        values_a = per_query[method_a]
        values_b = per_query[method_b]
        if isinstance(values_a, dict):
            common = sorted(set(values_a) & set(values_b))
            a = {key: float(values_a[key]) for key in common}
            b = {key: float(values_b[key]) for key in common}
        else:
            a = {i: float(value) for i, value in enumerate(values_a)}
            b = {i: float(value) for i, value in enumerate(values_b)}
    else:
        for row in per_query:
            key = (row.get("query"), row.get("group", "all"))
            if row["method"] == method_a:
                a[key] = float(row[metric])
            elif row["method"] == method_b:
                b[key] = float(row[metric])
    common = sorted(set(a) & set(b))
    if not common:
        return {"mean_delta": 0.0, "wins": 0, "ties": 0, "losses": 0,
                "win_tie_loss": {"wins": 0, "ties": 0, "losses": 0},
                "t_test_p": 1.0, "wilcoxon_p": 1.0,
                "paired_t_p": 1.0, "paired_wilcoxon_p": 1.0,
                "delta": 0.0, "p_ttest": 1.0, "p_wilcoxon": 1.0}

    diffs = [a[key] - b[key] for key in common]
    wins = sum(delta > 1e-12 for delta in diffs)
    losses = sum(delta < -1e-12 for delta in diffs)
    ties = len(diffs) - wins - losses
    mean_delta = sum(diffs) / len(diffs)
    t_p = 1.0
    wilcoxon_p = 1.0
    non_zero = [delta for delta in diffs if abs(delta) >= 1e-12]
    try:
        from scipy import stats
        if len(diffs) >= 2 and non_zero:
            t_p = float(stats.ttest_rel([a[key] for key in common],
                                        [b[key] for key in common]).pvalue)
        if non_zero:
            wilcoxon_p = float(stats.wilcoxon([a[key] for key in common],
                                              [b[key] for key in common]).pvalue)
    except (ImportError, ValueError, TypeError):
        # Lightweight stdlib fallback when scipy is omitted (e.g. 512 MB production containers)
        if len(diffs) >= 2 and non_zero:
            n = len(diffs)
            var = sum((d - mean_delta) ** 2 for d in diffs) / (n - 1)
            if var > 0:
                t_stat = abs(mean_delta) / math.sqrt(var / n)
                # Normal approximation for two-sided p-value (accurate for n >= 20)
                t_p = math.erfc(t_stat / math.sqrt(2.0))
        if len(non_zero) >= 2:
            ranked = sorted(enumerate(non_zero), key=lambda kv: abs(kv[1]))
            ranks = [0.0] * len(non_zero)
            i = 0
            while i < len(ranked):
                j = i
                while j + 1 < len(ranked) and abs(abs(ranked[j + 1][1]) - abs(ranked[i][1])) < 1e-12:
                    j += 1
                avg_rank = (i + j + 2) / 2.0
                for k_idx in range(i, j + 1):
                    ranks[ranked[k_idx][0]] = avg_rank
                i = j + 1
            w_plus = sum(r for d, r in zip(non_zero, ranks) if d > 0)
            m = len(non_zero)
            mean_w = m * (m + 1) / 4.0
            std_w = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
            if std_w > 0:
                z = max(0.0, abs(w_plus - mean_w) - 0.5) / std_w
                wilcoxon_p = math.erfc(z / math.sqrt(2.0))
    result = {
        "mean_delta": mean_delta,
        "delta": mean_delta,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_tie_loss": {"wins": wins, "ties": ties, "losses": losses},
        "t_test_p": t_p,
        "wilcoxon_p": wilcoxon_p,
        "paired_t_p": t_p,
        "paired_wilcoxon_p": wilcoxon_p,
        "p_ttest": t_p,
        "p_wilcoxon": wilcoxon_p,
    }
    return result


def compare_benchmarks(before: dict, after: dict) -> dict:
    """Diff a previous benchmark JSON against a new benchmark JSON."""
    before_summary = before.get("summary", {})
    after_summary = after.get("summary", {})
    method_diffs = {}
    metrics = set()
    for values in (before_summary, after_summary):
        for method_values in values.values():
            metrics.update(method_values)
    for metric in sorted(metrics):
        method_diffs[metric] = {}
        for method in sorted(set(before_summary) | set(after_summary)):
            old = before_summary.get(method, {}).get(metric, 0.0)
            new = after_summary.get(method, {}).get(metric, 0.0)
            method_diffs[metric][method] = {"before": old, "after": new, "delta": new - old}

    group_diffs = {}
    before_groups = before.get("by_group", {})
    after_groups = after.get("by_group", {})
    for group in sorted(set(before_groups) | set(after_groups)):
        group_diffs[group] = {}
        for method in sorted(set(before_groups.get(group, {})) | set(after_groups.get(group, {}))):
            old = before_groups.get(group, {}).get(method, {}).get("nDCG@" + str(before.get("top_k", 10)), 0.0)
            new = after_groups.get(group, {}).get(method, {}).get("nDCG@" + str(after.get("top_k", 10)), 0.0)
            group_diffs[group][method] = {"before": old, "after": new, "delta": new - old}
    return {"methods": method_diffs, "groups": group_diffs}


def markdown_report(result: dict, k: int, n_queries: int, n_docs: int) -> str:
    summary = result["summary"]
    ndcg = f"nDCG@{k}"
    lines = [f"# Retrieval benchmark ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"{n_queries} queries, {n_docs} products, top {k}. "
             "Relevance = expected category (+ title words); approximate, see benchmark.py.", "",
             *_table(summary, "method")]

    if len(result["by_group"]) > 1:
        lines += ["", f"## {ndcg} by query group", "",
                  *_table({g: {m: s[ndcg] for m, s in methods.items()}
                           for g, methods in result["by_group"].items()}, "group")]

    if "cutoffs" in result:
        lines += ["", "## Multi-cutoff summary", ""]
        cutoff_rows = {}
        for cutoff, methods in result["cutoffs"].items():
            for method, values in methods.items():
                cutoff_rows.setdefault(method, {})[f"k={cutoff}"] = values
        for method in summary:
            lines += [f"### {method}",
                      "| cutoff | P | R | F1 | MAP | nDCG |",
                      "|---|---:|---:|---:|---:|---:|"]
            for cutoff in ("1", "3", "5", "10"):
                values = result["cutoffs"].get(cutoff, {}).get(method, {})
                lines.append("| {} | {} | {} | {} | {} | {} |".format(
                    cutoff,
                    f"{values.get(f'P@{cutoff}', 0):.3f}",
                    f"{values.get(f'R@{cutoff}', 0):.3f}",
                    f"{values.get(f'F1@{cutoff}', 0):.3f}",
                    f"{values.get(f'MAP@{cutoff}', 0):.3f}",
                    f"{values.get(f'nDCG@{cutoff}', 0):.3f}",
                ))

    comparisons = [("bm25", "tfidf"), ("dense", "bm25"),
                   ("hybrid", "bm25"), ("hybrid", "dense")]
    significance = []
    metric = f"nDCG@{k}"
    for method_a, method_b in comparisons:
        if method_a not in summary or method_b not in summary:
            continue
        cmp_result = paired_comparison(result["per_query"], method_a, method_b, metric)
        significance.append((method_a, method_b, cmp_result))
    if significance:
        lines += ["", "## Pairwise significance", "",
                  "| comparison | mean delta | W/T/L | paired t p | Wilcoxon p |",
                  "|---|---:|---:|---:|---:|"]
        for method_a, method_b, cmp_result in significance:
            wtl = cmp_result["win_tie_loss"]
            lines.append(f"| {method_a} vs {method_b} | {cmp_result['mean_delta']:+.3f} "
                         f"| {wtl['wins']}/{wtl['ties']}/{wtl['losses']} "
                         f"| {cmp_result['t_test_p']:.4g} | {cmp_result['wilcoxon_p']:.4g} |")

    lines += ["", f"## {ndcg} per query", "",
              "| query | " + " | ".join(summary) + " |", "|---|" + "---|" * len(summary)]
    by_query = {}
    for row in result["per_query"]:
        by_query.setdefault(row["query"], {})[row["method"]] = row[ndcg]
    for query, scores in by_query.items():
        lines.append(f"| {query} | " + " | ".join(f"{scores[m]:.2f}" for m in summary) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    methods = available_methods()
    parser = argparse.ArgumentParser(description="Benchmark the retrieval methods on the same queries.")
    parser.add_argument("--methods", nargs="+", choices=methods, default=methods)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--queries", type=Path, default=BENCHMARK_QUERIES_FILE, help="JSON file of queries")
    parser.add_argument("--qrels", type=Path, default=None, help="human-graded CSV or JSON qrels")
    parser.add_argument("--compare", type=Path, default=None, help="previous benchmark JSON for before/after diff")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    queries = load_queries(args.queries)
    qrels = None
    if args.qrels:
        from product_search_analysis.ranking.qrels import load_qrels
        qrels = load_qrels(args.qrels)
    retriever = get_retriever()
    result = run_benchmark(retriever, queries, args.methods, args.top_k, qrels=qrels)
    report = markdown_report(result, args.top_k, len(queries), len(retriever.index.docs))
    print(report)

    if args.compare:
        before = json.loads(args.compare.read_text(encoding="utf-8"))
        diff = compare_benchmarks(before, {"top_k": args.top_k, **result})
        print("\n## Before vs. after")
        print("| metric | method | before | after | delta |")
        print("|---|---|---:|---:|---:|")
        for metric, methods in diff["methods"].items():
            for method, values in methods.items():
                print(f"| {metric} | {method} | {values['before']:.3f} | "
                      f"{values['after']:.3f} | {values['delta']:+.3f} |")

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    with open(BENCHMARK_DIR / f"benchmark_{stamp}.md", "x", encoding="utf-8") as f:
        f.write(report)
    with open(BENCHMARK_DIR / f"benchmark_{stamp}.json", "x", encoding="utf-8") as f:
        json.dump({"top_k": args.top_k, "queries": queries, **result}, f, indent=2, ensure_ascii=False)
    print(f"Saved data/benchmark/benchmark_{stamp}.md and .json")


if __name__ == "__main__":
    main()
