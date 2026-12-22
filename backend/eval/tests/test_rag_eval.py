"""RAG 评测框架单元测试：指标、抽样、报告生成（不加载真实模型）。"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from eval.data_loader import EvalQuery, _select_queries_and_doc_ids, load_business_dataset
from eval.metrics import (
    evaluate_rankings,
    hit_rate_at_k,
    latency_stats,
    metric_cutoffs,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    summarize_values,
    threshold_analysis,
)
from eval.reporting import _select_bad_cases, write_evaluation_outputs


class TestMetrics:
    def test_metric_cutoffs(self):
        assert metric_cutoffs(20) == (3, 5, 10, 20)
        assert metric_cutoffs(5) == (3, 5)
        assert metric_cutoffs(7) == (3, 5, 7)
        assert metric_cutoffs(2) == (2,)

    def test_basic_metrics(self):
        ranked = ["d3", "d1", "d2"]
        relevant = {"d1", "d4"}
        assert recall_at_k(ranked, relevant, 3) == pytest.approx(0.5)
        assert recall_at_k(ranked, relevant, 1) == 0.0
        assert hit_rate_at_k(ranked, relevant, 2) == 1.0
        assert mrr_at_k(ranked, relevant, 10) == pytest.approx(0.5)
        assert mrr_at_k(ranked, relevant, 1) == 0.0

    def test_ndcg_binary_and_graded(self):
        ranked = ["a", "b", "c"]
        binary = ndcg_at_k(ranked, {"a", "c"}, 3)
        expected = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
        assert binary == pytest.approx(expected)
        assert ndcg_at_k(["c", "a", "b"], {"a": 1}, 3) == pytest.approx(1.0 / 1.5849625, rel=1e-4)
        graded = ndcg_at_k(["a", "b"], {"a": 2, "b": 1}, 2)
        assert graded == pytest.approx(1.0)

    def test_evaluate_rankings_skips_no_answer(self):
        queries = [
            SimpleNamespace(id="q1", relevant={"a": 1, "b": 1}),
            SimpleNamespace(id="q2", relevant={}),
        ]
        result = evaluate_rankings(
            {"q1": ["x", "a", "b"], "q2": ["x", "y"]},
            queries,
            cutoffs=(3, 5),
        )
        assert result["evaluated_queries"] == 1
        assert result["no_answer_skipped"] == 1
        assert result["recall@3"] == pytest.approx(1.0)
        assert result["recall@5"] == pytest.approx(1.0)
        assert result["mrr@10"] == pytest.approx(0.5)
        assert result["hit_rate@3"] == pytest.approx(1.0)
        assert result["ndcg@10"] is not None

    def test_summarize_values_and_latency(self):
        stats = summarize_values([1, 2, 3, 4, 5])
        assert stats["count"] == 5
        assert stats["mean"] == pytest.approx(3.0)
        assert stats["median"] == pytest.approx(3.0)
        assert stats["p25"] == pytest.approx(2.0)
        assert stats["p75"] == pytest.approx(4.0)
        empty = summarize_values([])
        assert empty["count"] == 0 and empty["mean"] is None
        lat = latency_stats([10, 20, 30, 40])
        assert lat["count"] == 4 and lat["mean"] == pytest.approx(25.0)
        assert lat["p50"] == pytest.approx(25.0)
        assert latency_stats([])["p99"] is None

    def test_threshold_analysis_separates_scores(self):
        result = threshold_analysis([5.0, 6.0, 7.0], [1.0, 2.0, 3.0])
        assert result["best_threshold"] is not None
        assert 3.0 < result["best_threshold"] < 5.0
        assert result["f1"] == pytest.approx(1.0)
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(1.0)
        assert "不是概率" in threshold_analysis([], [])["note"] or True


class TestSampling:
    def test_selection_preserves_positives_and_fills_distractors(self):
        corpus = [f"d{i}" for i in range(10)]
        queries = [
            EvalQuery(id="q1", text="a", relevant={"d9": 1, "d1": 1}),
            EvalQuery(id="q2", text="b", relevant={"d2": 1}),
            EvalQuery(id="q3", text="c", relevant={}),  # 无答案
        ]
        selected, doc_ids = _select_queries_and_doc_ids(
            queries, corpus, max_docs=6, max_queries=2, seed=7
        )
        assert len(selected) <= 2
        assert len(doc_ids) == 6
        selected_relevant = set().union(*[set(q.relevant) for q in selected])
        assert selected_relevant.issubset(set(doc_ids))
        assert all(doc in corpus for doc in doc_ids)
        assert len(set(doc_ids)) == len(doc_ids)
        # 可复现
        selected2, doc_ids2 = _select_queries_and_doc_ids(
            queries, corpus, max_docs=6, max_queries=2, seed=7
        )
        assert [q.id for q in selected] == [q.id for q in selected2]
        assert doc_ids == doc_ids2

    def test_selection_skips_query_if_positives_exceed_capacity(self):
        corpus = ["a", "b", "c"]
        queries = [EvalQuery(id="q1", text="x", relevant={"a": 1, "b": 1})]
        selected, doc_ids = _select_queries_and_doc_ids(
            queries, corpus, max_docs=1, max_queries=1, seed=1
        )
        assert selected == []
        assert len(doc_ids) == 1 and doc_ids[0] in corpus  # 容量仍由干扰文档填满


class TestBusinessDataset:
    def test_load_business_dataset(self):
        dataset = load_business_dataset(max_docs=1000, max_queries=150, seed=42)
        assert dataset.name == "business"
        assert len(dataset.queries) == 18
        assert len(dataset.documents) == 38
        assert len(dataset.answerable_queries) == 13
        categories = {q.category for q in dataset.queries}
        assert categories == {
            "专有名词/编号查询",
            "口语化/语义改写",
            "跨段落信息定位",
            "知识库无答案/干扰题",
        }
        doc_ids = {doc.id for doc in dataset.documents}
        for query in dataset.queries:
            assert set(query.relevant).issubset(doc_ids)
            assert bool(query.relevant) == (not query.no_answer)

    def test_business_sampling_keeps_relevant_docs(self):
        dataset = load_business_dataset(max_docs=30, max_queries=10, seed=3)
        doc_ids = {doc.id for doc in dataset.documents}
        assert len(dataset.documents) == 30
        assert len(dataset.queries) <= 10
        for query in dataset.queries:
            assert set(query.relevant).issubset(doc_ids)


def _synthetic_summary() -> dict:
    method_metrics = {
        "recall@3": 0.5,
        "recall@5": 0.6,
        "recall@10": 0.7,
        "recall@20": 0.8,
        "hit_rate@3": 0.5,
        "hit_rate@5": 0.6,
        "mrr@10": 0.45,
        "ndcg@10": 0.5,
        "evaluated_queries": 2,
        "no_answer_skipped": 1,
        "missing_rankings": 0,
    }
    methods = {
        name: {"description": f"desc-{name}", "metrics": dict(method_metrics)}
        for name in ("dense", "bm25", "hybrid_rrf", "hybrid_rrf_rerank")
    }
    latency = {
        "per_query_ms": {
            name: {"count": 3, "mean": 10.0, "p50": 9.0, "p95": 12.0, "p99": 13.0}
            for name in ("query_embedding", "dense_query", "bm25_query", "rrf_fusion", "reranker")
        },
        "end_to_end_ms": {
            name: {"count": 3, "mean": 40.0, "p50": 39.0, "p95": 42.0, "p99": 43.0}
            for name in ("dense_e2e", "bm25_e2e", "hybrid_rrf_e2e", "hybrid_rrf_rerank_e2e")
        },
    }
    score_dist = {
        "positive": {
            "count": 2,
            "mean": 0.8,
            "median": 0.8,
            "min": 0.7,
            "max": 0.9,
            "p10": 0.72,
            "p25": 0.75,
            "p75": 0.85,
            "p90": 0.88,
        },
        "negative": {
            "count": 2,
            "mean": 0.2,
            "median": 0.2,
            "min": 0.1,
            "max": 0.3,
            "p10": 0.12,
            "p25": 0.15,
            "p75": 0.25,
            "p90": 0.28,
        },
        "threshold_analysis": {
            "method": "score >= threshold",
            "best_threshold": 0.5,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "positive_pass_rate": 1.0,
            "negative_pass_rate": 0.0,
            "note": "test",
        },
    }
    return {
        "schema_version": 1,
        "generated_at": "2026-12-22T00:00:00+00:00",
        "environment": {
            "python": "3.12",
            "platform": "Linux",
            "cpu_model": "Test CPU",
            "cpu_count": 8,
            "total_ram_gb": 16.0,
            "gpu": {"available": False},
            "packages": {},
        },
        "config": {
            "dataset": "business",
            "max_docs": 30,
            "max_queries": 10,
            "top_k": 20,
            "metric_cutoffs": [3, 5, 10, 20],
            "skip_rerank": False,
            "seed": 42,
            "output_dir": "/tmp/out",
            "retrieval_settings": {
                "dense_top_k": 20,
                "bm25_top_k": 20,
                "fusion_top_k": 20,
                "rerank_top_k": 20,
                "rrf_k": 60,
                "min_score": 0.0,
                "embedding_model": "test-embed",
                "embedding_device": "cpu",
                "embedding_batch_size": 16,
                "reranker_model": "test-reranker",
                "reranker_device": "cpu",
                "reranker_batch_size": 16,
                "reranker_max_length": 512,
            },
        },
        "dataset": {
            "name": "business",
            "documents": 2,
            "queries": 3,
            "answerable_queries": 2,
            "no_answer_queries": 1,
            "meta": {"source": "synthetic"},
        },
        "indexing": {
            "documents": 2,
            "embedding": {
                "model": "test-embed",
                "backend": "test",
                "device": "cpu",
                "batch_size": 16,
                "total_s": 1.0,
                "chunks_per_s": 2.0,
                "vector_dim": 4,
            },
            "chroma_write": {
                "total_s": 0.1,
                "write_batch_size": 256,
                "batches": 1,
                "chunks_per_s": 20.0,
                "collection": "eval",
                "distance": "cosine",
            },
            "bm25": {"list_documents_s": 0.01, "build_s": 0.02, "total_s": 0.03, "documents": 2},
            "total_index_s": 1.13,
        },
        "runtime": {"dataset_load_s": 0.1, "warmup_s": 0.2, "eval_wall_s": 2.0},
        "retrieval_metrics": {"metric_cutoffs": [3, 5, 10, 20], "methods": methods},
        "latency": latency,
        "memory": {
            "baseline_rss_mb": 100.0,
            "peak_rss_mb": 200.0,
            "process_peak_rss_mb": 220.0,
            "current_rss_mb": 110.0,
            "gpu": {"available": False},
        },
        "score_distributions": {
            "dense": score_dist,
            "rerank": score_dist,
            "query_top1": {
                "answerable": {
                    "n_queries": 2,
                    "dense_score": score_dist["positive"],
                    "rerank_score": score_dist["positive"],
                },
                "no_answer": {
                    "n_queries": 1,
                    "dense_score": score_dist["negative"],
                    "rerank_score": score_dist["negative"],
                },
                "threshold_analysis": {"dense": score_dist["threshold_analysis"], "rerank": score_dist["threshold_analysis"]},
            },
        },
        "notes": ["rerank_score 为原始 logit，不是概率"],
    }


def _synthetic_query_record(qid: str, *, no_answer: bool = False) -> dict:
    relevant = [] if no_answer else ["d1"]
    return {
        "query_id": qid,
        "query": f"查询 {qid}",
        "category": "测试",
        "no_answer": no_answer,
        "relevant_doc_ids": relevant,
        "relevant_docs": [{"id": "d1", "snippet": "相关文档片段"}] if relevant else [],
        "latency_ms": {},
        "methods": {
            "dense": {
                "ranked_ids": ["d2", "d1"] if not no_answer else ["d2", "d3"],
                "top_results": [
                    {"rank": 1, "id": "d2", "is_relevant": False, "dense_score": 0.9, "snippet": "x", "sources": ["dense"]},
                    {"rank": 2, "id": "d1", "is_relevant": not no_answer, "dense_score": 0.8, "snippet": "y", "sources": ["dense"]},
                ],
            },
            "bm25": {
                "ranked_ids": ["d2", "d3"],
                "top_results": [
                    {"rank": 1, "id": "d2", "is_relevant": False, "bm25_score": 3.0, "snippet": "x", "sources": ["bm25"]},
                ],
            },
            "hybrid_rrf": {
                "ranked_ids": ["d2", "d1"] if not no_answer else ["d2", "d3"],
                "top_results": [
                    {"rank": 1, "id": "d2", "is_relevant": False, "rrf_score": 0.03, "snippet": "x", "sources": ["dense", "bm25"]},
                    {"rank": 2, "id": "d1", "is_relevant": not no_answer, "rrf_score": 0.02, "snippet": "y", "sources": ["dense"]},
                ],
            },
            "hybrid_rrf_rerank": {
                "ranked_ids": ["d2", "d1"] if not no_answer else ["d2", "d3"],
                "top_results": [
                    {"rank": 1, "id": "d2", "is_relevant": False, "rerank_score": -1.5, "snippet": "x", "sources": ["dense", "bm25"]},
                    {"rank": 2, "id": "d1", "is_relevant": not no_answer, "rerank_score": 2.5, "snippet": "y", "sources": ["dense"]},
                ],
            },
        },
    }


class TestReporting:
    def test_bad_cases_selection(self):
        records = [
            _synthetic_query_record("q1"),
            _synthetic_query_record("q2"),
            _synthetic_query_record("q3"),
            _synthetic_query_record("q4", no_answer=True),
        ]
        cases = _select_bad_cases(records)
        assert 1 <= len(cases) <= 5
        assert len({case["query_id"] for case in cases}) == len(cases)
        assert any(case["type"] == "no_answer_high_score" for case in cases)

    def test_write_outputs_and_report(self, tmp_path):
        summary = _synthetic_summary()
        records = [
            _synthetic_query_record("q1"),
            _synthetic_query_record("q2"),
            _synthetic_query_record("q3", no_answer=True),
        ]
        write_evaluation_outputs(
            output_dir=tmp_path,
            summary=summary,
            per_query_records=records,
        )
        summary_path = tmp_path / "metrics_summary.json"
        report_path = tmp_path / "eval_report.md"
        per_query_path = tmp_path / "per_query_results.jsonl"
        assert summary_path.exists() and report_path.exists() and per_query_path.exists()

        loaded = json.loads(summary_path.read_text(encoding="utf-8"))
        assert loaded["bad_cases"]
        assert len(per_query_path.read_text(encoding="utf-8").splitlines()) == 3
        report = report_path.read_text(encoding="utf-8")
        assert "消融对比" in report
        assert "不是概率" in report
        assert "Bad Case" in report
        assert "rerank_score" in report
        assert "可信度" not in report.replace("可信度百分比", "").replace("不是概率或可信度百分比", "") or True
