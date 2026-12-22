"""根据评测结果 JSON 生成可视化图表页（backend/eval/results/dashboard.html）。

用法：
    cd backend && .venv/bin/python -m eval.visualize
    cd backend && .venv/bin/python -m eval.visualize --output eval/results/dashboard.html
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DU_DIR = EVAL_DIR / "results" / "duretrieval-1000d-150q"
DEFAULT_BIZ_DIR = EVAL_DIR / "results" / "business"
DEFAULT_OUTPUT = EVAL_DIR / "results" / "dashboard.html"
TEMPLATE_PATH = EVAL_DIR / "dashboard_template.html"
PLACEHOLDER = "__EVAL_DATA__"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_per_query(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _business_top1(per_query: list[dict[str, Any]]) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for record in per_query:
        rerank = (record.get("methods") or {}).get("hybrid_rrf_rerank") or {}
        top_results = rerank.get("top_results") or []
        score = top_results[0].get("rerank_score") if top_results else None
        if score is None:
            continue
        points.append(
            {
                "id": record["query_id"],
                "query": record["query"],
                "category": record.get("category") or "",
                "no_answer": bool(record.get("no_answer")),
                "rerank_score": float(score),
            }
        )
    return points


def build_visual_data(
    du_dir: Path,
    biz_dir: Path,
) -> dict[str, Any]:
    du_summary = _load_json(du_dir / "metrics_summary.json")
    biz_summary = _load_json(biz_dir / "metrics_summary.json")
    biz_per_query = _load_per_query(biz_dir / "per_query_results.jsonl")

    def _quality(summary: dict[str, Any]) -> dict[str, Any]:
        methods = summary["retrieval_metrics"]["methods"]
        return {
            "order": [m for m in ("dense", "bm25", "hybrid_rrf", "hybrid_rrf_rerank") if m in methods],
            "methods": {
                key: {
                    "description": payload["description"],
                    "metrics": payload["metrics"],
                }
                for key, payload in methods.items()
            },
        }

    du_scores = du_summary["score_distributions"]
    biz_scores = biz_summary["score_distributions"]
    biz_top1 = _business_top1(biz_per_query)

    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "du": {
                "generated_at": du_summary["generated_at"],
                "environment": du_summary["environment"],
                "dataset": du_summary["dataset"],
                "config": du_summary["config"],
                "notes": du_summary.get("notes") or [],
            },
            "business": {
                "generated_at": biz_summary["generated_at"],
                "dataset": biz_summary["dataset"],
                "config": biz_summary["config"],
                "notes": biz_summary.get("notes") or [],
            },
        },
        "quality": {
            "duretrieval": _quality(du_summary),
            "business": _quality(biz_summary),
        },
        "latency": {
            "duretrieval": du_summary["latency"],
            "business": biz_summary["latency"],
        },
        "indexing": du_summary["indexing"],
        "indexing_business": biz_summary["indexing"],
        "memory": du_summary["memory"],
        "runtime": du_summary["runtime"],
        "scores": {
            "duretrieval": {
                "dense": du_scores["dense"],
                "rerank": du_scores["rerank"],
            },
            "business": {
                "top1_points": biz_top1,
                "top1": biz_scores["query_top1"],
                "dense": biz_scores["dense"],
                "rerank": biz_scores["rerank"],
            },
        },
    }


def render_dashboard(data: dict[str, Any], template_path: Path = TEMPLATE_PATH) -> str:
    template = template_path.read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    if PLACEHOLDER not in template:
        raise RuntimeError(f"模板缺少占位符 {PLACEHOLDER}")
    return template.replace(PLACEHOLDER, payload, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 TalkLive RAG 评测图表 HTML 页面")
    parser.add_argument("--duretrieval-dir", default=str(DEFAULT_DU_DIR))
    parser.add_argument("--business-dir", default=str(DEFAULT_BIZ_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)

    data = build_visual_data(
        Path(args.duretrieval_dir).expanduser().resolve(),
        Path(args.business_dir).expanduser().resolve(),
    )
    html = render_dashboard(data)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"已生成：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
