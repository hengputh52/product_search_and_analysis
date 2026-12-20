"""Reproducible offline hyperparameter sweeps for BM25 and hybrid RRF."""
import argparse
import copy

from product_search_analysis.config import (
    BM25_B,
    BM25_K1,
    HYBRID_WEIGHTS,
    RRF_K,
)
from product_search_analysis.ranking.benchmark import paired_comparison, run_benchmark
from product_search_analysis.ranking.hybrid import HybridRanker
from product_search_analysis.ranking.rankers import BM25Ranker
from product_search_analysis.ranking.retrieve import Retriever


BM25_K1_GRID = [0.5, 0.9, 1.2, 1.5, 2.0]
BM25_B_GRID = [0.0, 0.3, 0.5, 0.75, 0.9, 1.0]
RRF_K_GRID = [20, 40, 60, 100]
HYBRID_WEIGHT_GRID = [[1, 1], [1, 1.5], [1, 2], [1.5, 1]]


def _evaluate(retriever, ranker, queries, k=10, qrels=None, method="bm25"):
    tuned = Retriever(retriever.index, rankers={method: ranker})
    return run_benchmark(tuned, queries, [method], k, qrels=qrels)


def sweep_bm25(retriever, queries, k1_values=None, b_values=None, k=10,
               qrels=None) -> list[dict]:
    """Evaluate every (k1, b) pair without changing config.py."""
    k1_values = k1_values or BM25_K1_GRID
    b_values = b_values or BM25_B_GRID
    rows = []
    for k1 in k1_values:
        for b in b_values:
            ranker = BM25Ranker(retriever.index, k1=k1, b=b)
            result = _evaluate(retriever, ranker, queries, k, qrels, "bm25")
            summary = result["summary"]["bm25"]
            row = {
                "k1": k1,
                "b": b,
                "nDCG@10": summary.get("nDCG@10", summary.get(f"nDCG@{k}", 0.0)),
                "MAP@10": summary.get("MAP@10", summary.get(f"MAP@{k}", 0.0)),
                "P@5": summary["P@5"],
                "R@5": summary["R@5"],
                "per_query": result["per_query"],
            }
            rows.append(row)
    return sorted(rows, key=lambda r: (-r["nDCG@10"], -r["MAP@10"], -r["P@5"]))


def sweep_hybrid(retriever, queries, rrf_k_values=None, weight_grid=None, k=10,
                 qrels=None) -> list[dict]:
    """Evaluate RRF k and weight grids using rankers already available on retriever."""
    rrf_k_values = rrf_k_values or RRF_K_GRID
    weight_grid = weight_grid or HYBRID_WEIGHT_GRID
    rows = []
    for rrf_k in rrf_k_values:
        for weights in weight_grid:
            rankers = []
            for method in ("bm25", "dense"):
                try:
                    rankers.append(retriever.ranker(method))
                except (ValueError, FileNotFoundError):
                    continue
            if len(rankers) < 2:
                continue
            ranker = HybridRanker(rankers, k=rrf_k, weights=list(weights))
            result = _evaluate(retriever, ranker, queries, k, qrels, "hybrid")
            summary = result["summary"]["hybrid"]
            rows.append({
                "rrf_k": rrf_k,
                "weights": list(weights),
                "nDCG@10": summary.get("nDCG@10", summary.get(f"nDCG@{k}", 0.0)),
                "MAP@10": summary.get("MAP@10", summary.get(f"MAP@{k}", 0.0)),
                "P@5": summary["P@5"],
                "R@5": summary["R@5"],
                "per_query": result["per_query"],
            })
    return sorted(rows, key=lambda r: (-r["nDCG@10"], -r["MAP@10"], -r["P@5"]))


def tune_bm25(retriever, queries, **kwargs) -> list[dict]:
    return sweep_bm25(retriever, queries, **kwargs)


def tune_hybrid(retriever, queries, **kwargs) -> list[dict]:
    return sweep_hybrid(retriever, queries, **kwargs)


def leaderboard(rows, baseline=None, metric="nDCG@10") -> list[dict]:
    """Rank a sweep and attach mean delta/p-value versus a baseline row when given."""
    ranked = copy.deepcopy(rows)
    ranked.sort(key=lambda r: (-r.get(metric, 0.0), -r.get("MAP@10", 0.0)))
    if baseline is not None:
        baseline_rows = baseline.get("per_query", []) if isinstance(baseline, dict) else []
        for row in ranked:
            if baseline_rows:
                comparison = paired_comparison(
                    baseline_rows + row["per_query"],
                    "baseline", "tuned", metric,
                )
                row["delta"] = row[metric] - baseline[metric]
                row["p_value"] = comparison["t_test_p"]
    return ranked


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune BM25 and hybrid RRF parameters.")
    parser.add_argument("--methods", nargs="+", choices=["bm25", "hybrid"], default=["bm25"])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--queries", type=str, default=None)
    args = parser.parse_args()

    from product_search_analysis.ranking.benchmark import load_queries
    from product_search_analysis.ranking.retrieve import get_retriever
    from product_search_analysis.config import BENCHMARK_QUERIES_FILE

    queries = load_queries(args.queries) if args.queries else load_queries(BENCHMARK_QUERIES_FILE)
    retriever = get_retriever()

    if "bm25" in args.methods:
        rows = sweep_bm25(retriever, queries, k=args.top_k)
        print("BM25 leaderboard (nDCG@10, MAP@10, P@5, R@5)")
        for index, row in enumerate(rows[:10], start=1):
            print(f"{index:2}. k1={row['k1']:.2f} b={row['b']:.2f} "
                  f"nDCG@10={row['nDCG@10']:.4f} MAP@10={row['MAP@10']:.4f} "
                  f"P@5={row['P@5']:.4f} R@5={row['R@5']:.4f}")

    if "hybrid" in args.methods:
        rows = sweep_hybrid(retriever, queries, k=args.top_k)
        print("Hybrid RRF leaderboard")
        for index, row in enumerate(rows[:10], start=1):
            print(f"{index:2}. k={row['rrf_k']} weights={row['weights']} "
                  f"nDCG@10={row['nDCG@10']:.4f} MAP@10={row['MAP@10']:.4f} "
                  f"P@5={row['P@5']:.4f} R@5={row['R@5']:.4f}")


if __name__ == "__main__":
    main()
