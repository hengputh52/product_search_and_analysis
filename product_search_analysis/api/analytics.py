"""IR analytics & benchmark aggregator for /api/v1/analytics (strictly IR-only)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from statistics import median
from typing import Any

import numpy as np

from product_search_analysis.config import (
    BENCHMARK_DIR,
    DENSE_MODEL_NAME,
    EMBEDDINGS_FILE,
    INDEX_FILE,
    LINK_GRAPH_FILE,
)
from product_search_analysis.ranking.benchmark import paired_comparison

_BENCHMARK_STAMP_RE = re.compile(r"benchmark_(\d{4}-\d{2}-\d{2}_\d{6})\.json$")
_PAIRWISE_PAIRS = [
    ("bm25", "tfidf"),
    ("bm25_pagerank", "bm25"),
    ("bm25_hits", "bm25"),
    ("dense", "bm25"),
    ("hybrid", "bm25"),
    ("hybrid", "dense"),
]


class IRAnalyticsService:
    """Computes live index stats, link graph stats, saved benchmark metrics, and telemetry."""

    def __init__(
        self,
        *,
        index_file: Path = INDEX_FILE,
        embeddings_file: Path = EMBEDDINGS_FILE,
        link_graph_file: Path = LINK_GRAPH_FILE,
        benchmark_dir: Path = BENCHMARK_DIR,
    ):
        self.index_file = Path(index_file)
        self.embeddings_file = Path(embeddings_file)
        self.link_graph_file = Path(link_graph_file)
        self.benchmark_dir = Path(benchmark_dir)
        self._embed_cache: tuple[tuple[int, int] | None, dict[str, Any]] = (None, {})
        self._graph_cache: tuple[tuple[int, int] | None, dict[str, Any]] = (None, {})
        self._index_cache: tuple[int, dict[str, Any]] | None = None
        self._bench_meta_cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        self._bench_payload_cache: dict[tuple[str, int, int], dict[str, Any]] = {}

    @staticmethod
    def _file_sig(path: Path) -> tuple[int, int] | None:
        if not path.exists():
            return None
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)

    def _index_stats(self, index) -> dict[str, Any]:
        docs = index.docs
        postings = index.postings
        cache_key = (len(docs) << 20) ^ len(postings)
        if self._index_cache is not None and self._index_cache[0] == cache_key:
            return self._index_cache[1]

        total_products = len(docs)
        unique_terms = len(postings)
        total_postings = sum(len(doc_map) for doc_map in postings.values())
        total_tokens = sum(
            len(positions)
            for doc_map in postings.values()
            for positions in doc_map.values()
        )
        avg_doc_length = round(total_tokens / total_products, 1) if total_products else 0.0

        sources: dict[str, int] = {}
        categories: dict[str, int] = {}
        prices: list[float] = []
        rated_count = 0
        for doc in docs.values():
            src = str(doc.get("source") or "unknown")
            cat = str(doc.get("category") or "uncategorized")
            sources[src] = sources.get(src, 0) + 1
            categories[cat] = categories.get(cat, 0) + 1
            price = doc.get("price")
            if isinstance(price, (int, float)) and not math.isnan(price) and price > 0:
                prices.append(float(price))
            if doc.get("rating") is not None:
                rated_count += 1

        sorted_sources = [
            {"name": name, "count": count, "share": round(count / total_products, 4) if total_products else 0.0}
            for name, count in sorted(sources.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        sorted_categories = [
            {"name": name, "count": count, "share": round(count / total_products, 4) if total_products else 0.0}
            for name, count in sorted(categories.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
        ]

        size_mb = round(self.index_file.stat().st_size / (1024 * 1024), 2) if self.index_file.exists() else 0.0
        payload = {
            "total_products": total_products,
            "unique_terms": unique_terms,
            "total_postings": total_postings,
            "total_tokens": total_tokens,
            "avg_doc_length": avg_doc_length,
            "index_size_mb": size_mb,
            "price_coverage": round(len(prices) / total_products, 4) if total_products else 0.0,
            "rating_coverage": round(rated_count / total_products, 4) if total_products else 0.0,
            "avg_price": round(sum(prices) / len(prices), 2) if prices else None,
            "median_price": round(median(prices), 2) if prices else None,
            "source_count": len(sources),
            "category_count": len(categories),
            "sources": sorted_sources,
            "top_categories": sorted_categories,
        }
        self._index_cache = (cache_key, payload)
        return payload

    def _embeddings_stats(self) -> dict[str, Any]:
        sig = self._file_sig(self.embeddings_file)
        if sig is None:
            return {
                "ready": False,
                "model_name": DENSE_MODEL_NAME,
                "vector_count": 0,
                "dimensions": 0,
                "size_mb": 0.0,
            }
        if self._embed_cache[0] == sig:
            return self._embed_cache[1]

        vector_count = 0
        dimensions = 0
        model_name = DENSE_MODEL_NAME
        try:
            with np.load(self.embeddings_file, allow_pickle=False) as data:
                if "vectors" in data:
                    shape = data["vectors"].shape
                    vector_count = int(shape[0]) if len(shape) >= 1 else 0
                    dimensions = int(shape[1]) if len(shape) >= 2 else 0
                if "model" in data:
                    raw_model = data["model"]
                    model_name = str(raw_model.item() if getattr(raw_model, "ndim", 0) == 0 else raw_model)
        except Exception:
            pass

        result = {
            "ready": vector_count > 0,
            "model_name": model_name,
            "vector_count": vector_count,
            "dimensions": dimensions,
            "size_mb": round(self.embeddings_file.stat().st_size / (1024 * 1024), 2),
        }
        self._embed_cache = (sig, result)
        return result

    def _link_graph_stats(self, index) -> dict[str, Any]:
        sig = self._file_sig(self.link_graph_file)
        if sig is None:
            return {
                "ready": False,
                "damping": None,
                "top_k": None,
                "min_sim": None,
                "catalog_nodes": 0,
                "catalog_edges": 0,
                "avg_out_degree": 0.0,
                "notebookcheck_nodes": 0,
                "notebookcheck_edges": 0,
                "size_mb": 0.0,
                "top_pagerank_products": [],
            }
        if self._graph_cache[0] == sig:
            return self._graph_cache[1]

        try:
            raw = json.loads(self.link_graph_file.read_text(encoding="utf-8"))
        except Exception:
            return {"ready": False, "catalog_nodes": 0, "catalog_edges": 0, "top_pagerank_products": []}

        meta = raw.get("metadata") or {}
        catalog_nodes = int(meta.get("catalog_nodes") or len((raw.get("catalog") or {}).get("graph") or {}))
        catalog_edges = int(meta.get("catalog_edges") or 0)
        nb_nodes = int(meta.get("notebookcheck_nodes") or len((raw.get("notebookcheck") or {}).get("graph") or {}))
        nb_edges = int(meta.get("notebookcheck_edges") or 0)
        pagerank_scores: dict[str, float] = (raw.get("catalog") or {}).get("pagerank") or {}

        top_pr: list[dict[str, Any]] = []
        for rank, (pid, pr_val) in enumerate(
            sorted(pagerank_scores.items(), key=lambda kv: kv[1], reverse=True)[:8],
            start=1,
        ):
            doc = index.docs.get(pid, {})
            top_pr.append(
                {
                    "rank": rank,
                    "product_id": pid,
                    "title": doc.get("title") or pid,
                    "brand": doc.get("brand"),
                    "category": doc.get("category"),
                    "price": doc.get("price"),
                    "source": doc.get("source"),
                    "pagerank": round(float(pr_val), 6),
                }
            )

        result = {
            "ready": True,
            "damping": meta.get("damping"),
            "top_k": meta.get("top_k"),
            "min_sim": meta.get("min_sim"),
            "catalog_nodes": catalog_nodes,
            "catalog_edges": catalog_edges,
            "avg_out_degree": round(catalog_edges / catalog_nodes, 2) if catalog_nodes else 0.0,
            "notebookcheck_nodes": nb_nodes,
            "notebookcheck_edges": nb_edges,
            "size_mb": round(self.link_graph_file.stat().st_size / (1024 * 1024), 2),
            "top_pagerank_products": top_pr,
        }
        self._graph_cache = (sig, result)
        return result

    def _list_benchmark_files(self) -> list[dict[str, Any]]:
        """Scan benchmark metadata with mtime/size caching without retaining raw JSON in RAM."""
        if not self.benchmark_dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        active_names: set[str] = set()
        for path in sorted(self.benchmark_dir.glob("benchmark_*.json"), reverse=True):
            sig = self._file_sig(path)
            if sig is None:
                continue
            active_names.add(path.name)
            cached = self._bench_meta_cache.get(path.name)
            if cached is not None and cached[0] == sig:
                entries.append(cached[1])
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            summary = data.get("summary") or {}
            if not summary:
                continue
            match = _BENCHMARK_STAMP_RE.search(path.name)
            stamp = match.group(1) if match else path.stem
            meta = {
                "filename": path.name,
                "timestamp": stamp.replace("_", " "),
                "top_k": int(data.get("top_k", 10)),
                "n_queries": len(data.get("queries") or []),
                "methods": list(summary.keys()),
                "has_cutoffs": bool(data.get("cutoffs")),
            }
            self._bench_meta_cache[path.name] = (sig, meta)
            entries.append(meta)
        # Drop deleted files from cache
        for stale in list(self._bench_meta_cache):
            if stale not in active_names:
                self._bench_meta_cache.pop(stale, None)
        return entries

    @staticmethod
    def _clean_float(value: Any, digits: int = 4) -> float:
        try:
            num = float(value)
            if math.isnan(num) or math.isinf(num):
                return 0.0
            return round(num, digits)
        except (TypeError, ValueError):
            return 0.0

    def _benchmark_payload(self, report_name: str | None = None) -> dict[str, Any]:
        reports = self._list_benchmark_files()
        if not reports:
            return {
                "available": False,
                "selected_report": None,
                "available_reports": [],
                "top_k": 10,
                "n_queries": 0,
                "methods": [],
                "best_method": None,
                "summary": {},
                "by_group": {},
                "cutoffs": {},
                "pairwise_significance": [],
                "per_query": [],
            }

        chosen = None
        if report_name:
            for item in reports:
                if item["filename"] == report_name:
                    chosen = item
                    break
        if chosen is None:
            # Prefer the report covering the most retrieval methods (tie-break: cutoffs, then newest)
            chosen = max(
                reports,
                key=lambda item: (len(item["methods"]), int(item["has_cutoffs"]), item["filename"]),
            )

        chosen_path = self.benchmark_dir / chosen["filename"]
        sig = self._file_sig(chosen_path)
        cache_key = (chosen["filename"], sig[0], sig[1]) if sig else None
        if cache_key is not None and cache_key in self._bench_payload_cache:
            return {**self._bench_payload_cache[cache_key], "available_reports": reports}

        try:
            raw = json.loads(chosen_path.read_text(encoding="utf-8"))
        except Exception:
            return {
                "available": False,
                "selected_report": None,
                "available_reports": reports,
                "top_k": 10,
                "n_queries": 0,
                "methods": [],
                "best_method": None,
                "summary": {},
                "by_group": {},
                "cutoffs": {},
                "pairwise_significance": [],
                "per_query": [],
            }
        top_k = int(raw.get("top_k", 10))
        ndcg_key = f"nDCG@{top_k}"
        summary_raw: dict[str, dict[str, Any]] = raw.get("summary") or {}
        summary = {
            method: {metric: self._clean_float(val, 4) for metric, val in scores.items()}
            for method, scores in summary_raw.items()
        }

        by_group_raw: dict[str, dict[str, dict[str, Any]]] = raw.get("by_group") or {}
        by_group = {
            group: {
                method: {metric: self._clean_float(val, 4) for metric, val in scores.items()}
                for method, scores in methods.items()
            }
            for group, methods in by_group_raw.items()
        }

        cutoffs_raw: dict[str, dict[str, dict[str, Any]]] = raw.get("cutoffs") or {}
        cutoffs = {
            cutoff: {
                method: {metric: self._clean_float(val, 4) for metric, val in scores.items()}
                for method, scores in methods.items()
            }
            for cutoff, methods in cutoffs_raw.items()
        }

        per_query_rows: list[dict[str, Any]] = raw.get("per_query") or []
        significance: list[dict[str, Any]] = []
        for method_a, method_b in _PAIRWISE_PAIRS:
            if method_a in summary and method_b in summary and per_query_rows:
                metric = ndcg_key if ndcg_key in summary[method_a] else next(iter(summary[method_a]), ndcg_key)
                cmp = paired_comparison(per_query_rows, method_a, method_b, metric)
                wtl = cmp["win_tie_loss"]
                significance.append(
                    {
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": metric,
                        "mean_delta": self._clean_float(cmp["mean_delta"], 4),
                        "wins": int(wtl["wins"]),
                        "ties": int(wtl["ties"]),
                        "losses": int(wtl["losses"]),
                        "paired_t_p": self._clean_float(cmp["t_test_p"], 6),
                        "wilcoxon_p": self._clean_float(cmp["wilcoxon_p"], 6),
                    }
                )

        # Compact per-query matrix for the UI
        query_map: dict[str, dict[str, Any]] = {}
        for row in per_query_rows:
            q = row.get("query", "")
            entry = query_map.setdefault(
                q,
                {"query": q, "group": row.get("group", "all"), "scores": {}},
            )
            val = row.get(ndcg_key)
            if val is not None:
                entry["scores"][row["method"]] = self._clean_float(val, 3)

        best_method = None
        if summary:
            best_method = max(
                summary.keys(),
                key=lambda m: (summary[m].get(ndcg_key, 0.0), summary[m].get("MRR", 0.0)),
            )

        payload = {
            "available": True,
            "selected_report": chosen["filename"],
            "timestamp": chosen["timestamp"],
            "available_reports": reports,
            "top_k": top_k,
            "n_queries": chosen["n_queries"] or len(query_map),
            "methods": list(summary.keys()),
            "best_method": best_method,
            "summary": summary,
            "by_group": by_group,
            "cutoffs": cutoffs,
            "pairwise_significance": significance,
            "per_query": list(query_map.values()),
        }
        if cache_key is not None:
            # Keep at most 2 parsed benchmark summaries cached in RAM
            if len(self._bench_payload_cache) >= 2:
                self._bench_payload_cache.pop(next(iter(self._bench_payload_cache)))
            self._bench_payload_cache[cache_key] = payload
        return payload

    def build_analytics(
        self,
        *,
        index,
        available_methods: list[str],
        default_method: str,
        dense_loading: bool,
        telemetry: dict[str, Any],
        report_name: str | None = None,
    ) -> dict[str, Any]:
        return {
            "index": self._index_stats(index),
            "embeddings": {
                **self._embeddings_stats(),
                "loading": dense_loading,
            },
            "link_graph": self._link_graph_stats(index),
            "methods": {
                "available": available_methods,
                "default": default_method,
            },
            "benchmark": self._benchmark_payload(report_name=report_name),
            "telemetry": telemetry,
        }
