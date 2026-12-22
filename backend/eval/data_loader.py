"""评测数据集加载与抽样：DuRetrieval 公开基准 + 本地中文业务回归集。"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
DATA_DIR = EVAL_DIR / "data"

DURETRIEVAL_REPO = "mteb/DuRetrieval"
_DURETRIEVAL_FILES = {
    "corpus": "corpus/dev-00000-of-00001.parquet",
    "qrels": "data/dev-00000-of-00001.parquet",
    "queries": "queries/dev-00000-of-00001.parquet",
}


@dataclass(frozen=True)
class EvalDocument:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalQuery:
    id: str
    text: str
    relevant: dict[str, int]
    category: str = ""
    no_answer: bool = False


@dataclass
class EvalDataset:
    name: str
    documents: list[EvalDocument]
    queries: list[EvalQuery]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def answerable_queries(self) -> list[EvalQuery]:
        return [query for query in self.queries if query.relevant]


def _hf_download_parquet(filename: str) -> Path:
    """优先读取本地 HF 缓存；缺失时再联网下载（可配合代理）。"""
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("缺少 huggingface_hub，无法加载 DuRetrieval（请安装 datasets 或 huggingface_hub）") from exc

    try:
        path = hf_hub_download(
            repo_id=DURETRIEVAL_REPO,
            filename=filename,
            repo_type="dataset",
            local_files_only=True,
        )
    except Exception:
        try:
            path = hf_hub_download(
                repo_id=DURETRIEVAL_REPO,
                filename=filename,
                repo_type="dataset",
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"下载 DuRetrieval 文件 {filename} 失败：{exc}。"
                "如直连超时，请先在终端执行 proxy 设置代理，或设置 HF_ENDPOINT 镜像后重试。"
            ) from exc
    return Path(path)


def _select_queries_and_doc_ids(
    queries: list[EvalQuery],
    corpus_ids: list[str],
    max_docs: int,
    max_queries: int,
    seed: int,
    *,
    allow_empty_relevant: bool = True,
) -> tuple[list[EvalQuery], list[str]]:
    """在不超过 max_docs 的前提下尽量多选 query，并保证其正样本文档全部入样。"""
    if max_docs < 1:
        raise ValueError("max_docs 必须 >= 1")
    if max_queries < 1:
        raise ValueError("max_queries 必须 >= 1")

    corpus_id_set = set(corpus_ids)
    rng = random.Random(seed)
    query_order = list(queries)
    rng.shuffle(query_order)

    selected_queries: list[EvalQuery] = []
    selected_doc_ids: list[str] = []
    selected_set: set[str] = set()

    for query in query_order:
        if len(selected_queries) >= max_queries or len(selected_doc_ids) >= max_docs:
            break
        valid_relevant = {
            doc_id: grade
            for doc_id, grade in query.relevant.items()
            if doc_id in corpus_id_set and float(grade) > 0
        }
        if query.relevant and not valid_relevant:
            # 正样本文档不在语料中（如 DuRetrieval 少量缺失 corpus-id），该 query 无法评估
            continue
        if not query.relevant and not allow_empty_relevant:
            continue
        new_positive_ids = [doc_id for doc_id in valid_relevant if doc_id not in selected_set]
        if len(selected_doc_ids) + len(new_positive_ids) > max_docs:
            continue
        selected_doc_ids.extend(new_positive_ids)
        selected_set.update(new_positive_ids)
        selected_queries.append(
            EvalQuery(
                id=query.id,
                text=query.text,
                relevant=valid_relevant,
                category=query.category,
                no_answer=not valid_relevant,
            )
        )

    # 用剩余容量补干扰文档，seed 固定以保证可复现
    remaining_capacity = max_docs - len(selected_doc_ids)
    if remaining_capacity > 0:
        distractors = [doc_id for doc_id in corpus_ids if doc_id not in selected_set]
        rng.shuffle(distractors)
        picked = distractors[:remaining_capacity]
        selected_doc_ids.extend(picked)
        selected_set.update(picked)

    # 恢复语料原顺序，避免索引顺序受 query 抽样影响
    selected_doc_id_set = set(selected_doc_ids)
    ordered_doc_ids = [doc_id for doc_id in corpus_ids if doc_id in selected_doc_id_set]
    return selected_queries, ordered_doc_ids


def load_business_dataset(
    data_dir: Path | None = None,
    *,
    max_docs: int = 1000,
    max_queries: int = 150,
    seed: int = 42,
) -> EvalDataset:
    """加载本地中文业务模板回归集（含无答案/干扰题）。"""
    base = Path(data_dir) if data_dir else DATA_DIR
    corpus_path = base / "business_corpus.jsonl"
    queries_path = base / "business_queries.jsonl"
    if not corpus_path.exists() or not queries_path.exists():
        raise FileNotFoundError(f"缺少本地业务评测数据：{corpus_path} / {queries_path}")

    raw_docs = _read_jsonl(corpus_path)
    raw_queries = _read_jsonl(queries_path)

    docs_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    corpus_ids: list[str] = []
    for line_no, row in enumerate(raw_docs, start=1):
        doc_id = str(row.get("id", "")).strip()
        text = str(row.get("text", "")).strip()
        if not doc_id or not text:
            raise ValueError(f"{corpus_path}:{line_no} 缺少 id 或 text")
        if doc_id in docs_by_id:
            raise ValueError(f"{corpus_path}:{line_no} 文档 id 重复：{doc_id}")
        docs_by_id[doc_id] = (
            text,
            {"title": str(row.get("title", "")), "source": "business_template"},
        )
        corpus_ids.append(doc_id)

    queries: list[EvalQuery] = []
    seen_query_ids: set[str] = set()
    for line_no, row in enumerate(raw_queries, start=1):
        query_id = str(row.get("query_id", "")).strip()
        text = str(row.get("query", "")).strip()
        category = str(row.get("category", "")).strip()
        relevant_ids = row.get("relevant_doc_ids") or []
        if not query_id or not text:
            raise ValueError(f"{queries_path}:{line_no} 缺少 query_id 或 query")
        if query_id in seen_query_ids:
            raise ValueError(f"{queries_path}:{line_no} query_id 重复：{query_id}")
        seen_query_ids.add(query_id)
        relevant: dict[str, int] = {}
        for doc_id in relevant_ids:
            doc_key = str(doc_id)
            if doc_key not in docs_by_id:
                raise ValueError(
                    f"{queries_path}:{line_no} 的 relevant_doc_ids 引用了不存在的文档：{doc_key}"
                )
            relevant[doc_key] = 1
        queries.append(
            EvalQuery(
                id=query_id,
                text=text,
                relevant=relevant,
                category=category,
                no_answer=not relevant,
            )
        )

    selected_queries, selected_doc_ids = _select_queries_and_doc_ids(
        queries,
        corpus_ids,
        max_docs=max_docs,
        max_queries=max_queries,
        seed=seed,
    )
    documents = [
        EvalDocument(
            id=doc_id,
            text=docs_by_id[doc_id][0],
            metadata=docs_by_id[doc_id][1],
        )
        for doc_id in selected_doc_ids
    ]

    positive_doc_ids: set[str] = set()
    positive_assignments = 0
    for query in selected_queries:
        if query.relevant:
            positive_doc_ids.update(query.relevant)
            positive_assignments += len(query.relevant)

    category_counts: dict[str, int] = {}
    for query in selected_queries:
        category_counts[query.category] = category_counts.get(query.category, 0) + 1

    return EvalDataset(
        name="business",
        documents=documents,
        queries=selected_queries,
        meta={
            "source": "本地中文业务模板 JSONL（backend/eval/data/）",
            "description": "4 类中文查询：专有名词/编号、口语化语义改写、跨段落信息定位、知识库无答案/干扰题",
            "total_documents_available": len(docs_by_id),
            "total_queries_available": len(queries),
            "positive_doc_assignments": positive_assignments,
            "unique_positive_docs": len(positive_doc_ids),
            "selected_distractor_docs": len(documents) - len(positive_doc_ids),
            "category_counts": category_counts,
            "seed": seed,
            "max_docs": max_docs,
            "max_queries": max_queries,
        },
    )


def load_duretrieval_dataset(
    *,
    max_docs: int = 1000,
    max_queries: int = 150,
    seed: int = 42,
) -> EvalDataset:
    """加载 mteb/DuRetrieval（纯中文），按 max_docs/max_queries 抽样并保留正样本。"""
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("缺少 pyarrow，无法读取 DuRetrieval parquet") from exc

    corpus_path = _hf_download_parquet(_DURETRIEVAL_FILES["corpus"])
    qrels_path = _hf_download_parquet(_DURETRIEVAL_FILES["qrels"])
    queries_path = _hf_download_parquet(_DURETRIEVAL_FILES["queries"])

    corpus_ids = [str(value) for value in pq.read_table(corpus_path, columns=["_id"])["_id"].to_pylist()]

    qrels_rows = pq.read_table(qrels_path).to_pylist()
    qrels_by_query: dict[str, dict[str, int]] = {}
    for row in qrels_rows:
        score = int(row.get("score") or 0)
        if score <= 0:
            continue
        qrels_by_query.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = score

    query_rows = pq.read_table(queries_path).to_pylist()
    all_queries = [
        EvalQuery(
            id=str(row["_id"]),
            text=str(row["text"]).strip(),
            relevant=dict(qrels_by_query.get(str(row["_id"]), {})),
            category="duretrieval",
            no_answer=False,
        )
        for row in query_rows
        if str(row.get("text", "")).strip()
    ]

    selected_queries, selected_doc_ids = _select_queries_and_doc_ids(
        all_queries,
        corpus_ids,
        max_docs=max_docs,
        max_queries=max_queries,
        seed=seed,
    )
    if not selected_queries:
        raise RuntimeError("DuRetrieval 抽样后没有可评估 query，请检查 qrels/corpus 或调大 --max-docs")

    table = pq.read_table(corpus_path, columns=["_id", "text", "title"])
    selected_array = pa.array(selected_doc_ids, type=pa.string())
    mask = pc.is_in(table["_id"], value_set=selected_array)
    filtered = table.filter(mask).to_pylist()
    docs_by_id: dict[str, dict[str, Any]] = {str(row["_id"]): row for row in filtered}

    documents: list[EvalDocument] = []
    for doc_id in selected_doc_ids:
        row = docs_by_id.get(doc_id)
        if row is None:
            continue
        title = str(row.get("title") or "").strip()
        text = str(row.get("text") or "").strip()
        content = f"{title}\n{text}" if title and not text.startswith(title) else text
        documents.append(
            EvalDocument(
                id=doc_id,
                text=content,
                metadata={"title": title, "source": "mteb/DuRetrieval"},
            )
        )

    positive_doc_ids = set().union(*(set(q.relevant) for q in selected_queries))
    return EvalDataset(
        name="duretrieval",
        documents=documents,
        queries=selected_queries,
        meta={
            "source": "mteb/DuRetrieval（纯中文检索基准，dev split）",
            "description": "DuReader_retrieval 中文阅读理解式段落检索基准；二值相关性 qrels",
            "total_documents_available": len(corpus_ids),
            "total_queries_available": len(all_queries),
            "positive_doc_assignments": sum(len(q.relevant) for q in selected_queries),
            "unique_positive_docs": len(positive_doc_ids),
            "selected_distractor_docs": len(documents) - len(positive_doc_ids),
            "seed": seed,
            "max_docs": max_docs,
            "max_queries": max_queries,
        },
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON 解析失败：{exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no} 必须是 JSON 对象")
            rows.append(row)
    return rows


def load_dataset(
    name: str,
    *,
    max_docs: int = 1000,
    max_queries: int = 150,
    seed: int = 42,
    data_dir: Path | None = None,
) -> EvalDataset:
    key = (name or "").strip().lower()
    if key in {"duretrieval", "mteb/duretrieval"}:
        return load_duretrieval_dataset(max_docs=max_docs, max_queries=max_queries, seed=seed)
    if key in {"business", "business_template"}:
        return load_business_dataset(
            data_dir=data_dir,
            max_docs=max_docs,
            max_queries=max_queries,
            seed=seed,
        )
    raise ValueError(f"未知数据集：{name!r}（可选：duretrieval / business）")
