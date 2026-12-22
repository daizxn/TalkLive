"""检索质量指标与分数分布统计（纯 Python，无模型依赖）。"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

DEFAULT_CUTOFFS: tuple[int, ...] = (3, 5, 10, 20)


def metric_cutoffs(top_k: int) -> tuple[int, ...]:
    """根据检索 top_k 返回可计算的 Recall/Hit Rate 截断点。"""
    k = max(1, int(top_k))
    cutoffs = tuple(sorted({c for c in DEFAULT_CUTOFFS if c <= k}))
    if not cutoffs or cutoffs[-1] != k:
        cutoffs = tuple(sorted({*cutoffs, k}))
    return cutoffs


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("recall_at_k 要求至少一个相关文档")
    hits = sum(1 for doc_id in ranked_ids[: max(0, int(k))] if doc_id in relevant)
    return hits / len(relevant)


def hit_rate_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("hit_rate_at_k 要求至少一个相关文档")
    return 1.0 if any(doc_id in relevant for doc_id in ranked_ids[: max(0, int(k))]) else 0.0


def mrr_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("mrr_at_k 要求至少一个相关文档")
    for rank, doc_id in enumerate(ranked_ids[: max(0, int(k))], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevance: Mapping[str, int | float] | Iterable[str],
    k: int,
) -> float:
    """NDCG@k：支持二值或分级相关性（grade > 0 视为相关）。"""
    if isinstance(relevance, Mapping):
        grades = {str(key): float(value) for key, value in relevance.items() if float(value) > 0}
    else:
        grades = {str(key): 1.0 for key in relevance}
    if not grades:
        raise ValueError("ndcg_at_k 要求至少一个相关文档")
    limit = max(0, int(k))
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_ids[:limit], start=1):
        grade = grades.get(str(doc_id), 0.0)
        if grade > 0:
            dcg += grade / math.log2(rank + 1)
    ideal_grades = sorted(grades.values(), reverse=True)[:limit]
    idcg = sum(grade / math.log2(rank + 1) for rank, grade in enumerate(ideal_grades, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_rankings(
    rankings: Mapping[str, Sequence[str]],
    queries: Sequence[Any],
    cutoffs: Sequence[int],
) -> dict[str, Any]:
    """对一组查询的排序结果做宏平均评估。

    ``queries`` 中每个元素需有 ``id`` 与 ``relevant``（``dict[doc_id, grade]``）；
    ``relevant`` 为空表示知识库无答案查询，不计入 Recall/NDCG 等检索指标平均值，单独统计数量。
    """
    metric_names: list[str] = []
    for cutoff in cutoffs:
        metric_names.extend([f"recall@{cutoff}", f"hit_rate@{cutoff}"])
    metric_names.extend(["mrr@10", "ndcg@10"])

    totals: dict[str, list[float]] = {name: [] for name in metric_names}
    skipped_no_answer = 0
    missing_rankings = 0

    for query in queries:
        relevant = getattr(query, "relevant", None) or {}
        if not relevant:
            skipped_no_answer += 1
            continue
        query_id = str(getattr(query, "id"))
        if query_id not in rankings:
            missing_rankings += 1
            continue
        ranked = [str(doc_id) for doc_id in rankings[query_id]]
        relevant_ids = [str(doc_id) for doc_id, grade in relevant.items() if float(grade) > 0]
        if not relevant_ids:
            skipped_no_answer += 1
            continue
        for cutoff in cutoffs:
            totals[f"recall@{cutoff}"].append(recall_at_k(ranked, relevant_ids, cutoff))
            totals[f"hit_rate@{cutoff}"].append(hit_rate_at_k(ranked, relevant_ids, cutoff))
        totals["mrr@10"].append(mrr_at_k(ranked, relevant_ids, 10))
        totals["ndcg@10"].append(ndcg_at_k(ranked, relevant, 10))

    result: dict[str, Any] = {}
    for name in metric_names:
        values = totals[name]
        result[name] = round(sum(values) / len(values), 6) if values else None
    result["evaluated_queries"] = len(totals["ndcg@10"])
    result["no_answer_skipped"] = skipped_no_answer
    result["missing_rankings"] = missing_rankings
    return result


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("空序列无法计算分位数")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)


def summarize_values(values: Iterable[float]) -> dict[str, Any]:
    """数值分布汇总：count/mean/median/min/max/P10/P25/P75/P90。"""
    items = sorted(float(value) for value in values)
    if not items:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "p10": None,
            "p25": None,
            "p75": None,
            "p90": None,
        }
    return {
        "count": len(items),
        "mean": round(sum(items) / len(items), 4),
        "median": round(_percentile(items, 0.5), 4),
        "min": round(items[0], 4),
        "max": round(items[-1], 4),
        "p10": round(_percentile(items, 0.10), 4),
        "p25": round(_percentile(items, 0.25), 4),
        "p75": round(_percentile(items, 0.75), 4),
        "p90": round(_percentile(items, 0.90), 4),
    }


def latency_stats(samples_ms: Sequence[float]) -> dict[str, float | int | None]:
    """延迟统计（毫秒）：mean / P50 / P95 / P99。"""
    items = sorted(float(value) for value in samples_ms)
    if not items:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    return {
        "count": len(items),
        "mean": round(sum(items) / len(items), 3),
        "p50": round(_percentile(items, 0.50), 3),
        "p95": round(_percentile(items, 0.95), 3),
        "p99": round(_percentile(items, 0.99), 3),
    }


def threshold_analysis(
    positive_scores: Sequence[float],
    negative_scores: Sequence[float],
) -> dict[str, Any]:
    """在“score >= threshold 判为正”的口径下寻找 F1 最优阈值。

    仅用于效果观察，不是概率校准；rerank_score 为原始 logit，负值属正常。
    """
    positives = [float(value) for value in positive_scores]
    negatives = [float(value) for value in negative_scores]
    if not positives or not negatives:
        return {
            "method": "score >= threshold",
            "best_f1": None,
            "best_threshold": None,
            "note": "正样本或负样本为空，无法计算阈值",
        }

    candidates = sorted(set(positives) | set(negatives))
    thresholds = [candidates[0] - 1e-6]
    thresholds.extend((candidates[i] + candidates[i + 1]) / 2.0 for i in range(len(candidates) - 1))
    thresholds.append(candidates[-1] + 1e-6)

    best: dict[str, float] | None = None
    for threshold in thresholds:
        tp = sum(1 for score in positives if score >= threshold)
        fn = len(positives) - tp
        fp = sum(1 for score in negatives if score >= threshold)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        candidate = {
            "best_threshold": round(float(threshold), 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "positive_pass_rate": round(tp / len(positives), 4),
            "negative_pass_rate": round(fp / len(negatives), 4),
        }
        if best is None or candidate["f1"] > best["f1"]:
            best = candidate
    assert best is not None
    best["method"] = "score >= threshold"
    best["note"] = "文档级二分类最优 F1 阈值，仅作阈值观察；rerank_score 为原始 logit，非概率"
    return best
