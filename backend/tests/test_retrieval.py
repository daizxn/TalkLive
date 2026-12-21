"""第三阶段检索测试：BM25、RRF、Reranker、混合检索与降级。"""

import logging
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from app.config import Settings
from app.rag import reranker as reranker_module
from app.rag.reranker import Reranker, RerankerError
from app.rag.retriever import BM25Index, HybridRetriever, match_where, rrf_fuse, tokenize
from app.rag.schemas import RetrievedDocument


def _settings(**overrides) -> Settings:
    base = dict(
        dense_top_k=20,
        bm25_top_k=20,
        fusion_top_k=20,
        rerank_top_k=3,
        rrf_k=60,
        min_score=0.0,
        reranker_enabled=False,
    )
    base.update(overrides)
    return Settings(**base)


class FakeEmbedder:
    name = "fake-embedder"
    dim = 4

    def __init__(self, mapping: dict[str, list[float]], default=None, fail: bool = False):
        self.mapping = mapping
        self.default = default or [0.0, 0.0, 0.0, 0.0]
        self.fail = fail

    def embed_query(self, text: str) -> np.ndarray:
        if self.fail:
            raise RuntimeError("embedding exploded")
        for key, vector in self.mapping.items():
            if key in text:
                return np.asarray(vector, dtype=np.float32)
        return np.asarray(self.default, dtype=np.float32)


class FakeStore:
    """可控制向量分数与版本号的轻量 Store 替身。"""

    def __init__(self, entries):
        # entries: list[tuple[vector, RetrievedDocument]]
        self.entries = list(entries)
        self._version = 0
        self.query_error: Exception | None = None

    @property
    def version(self) -> int:
        return self._version

    def bump(self, entries=None):
        if entries is not None:
            self.entries = list(entries)
        self._version += 1

    def list_documents(self) -> list[RetrievedDocument]:
        return [doc for _, doc in self.entries]

    def query(
        self,
        query_vector,
        top_k=5,
        where=None,
        where_document=None,
        min_score=None,
    ) -> list[RetrievedDocument]:
        if self.query_error is not None:
            raise self.query_error
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q)) or 1.0
        scored = []
        for vector, doc in self.entries:
            if where is not None and not match_where(doc.metadata, where):
                continue
            v = np.asarray(vector, dtype=np.float32)
            score = float(np.dot(q, v) / (q_norm * (float(np.linalg.norm(v)) or 1.0)))
            if min_score is not None and score < float(min_score):
                continue
            scored.append(
                (
                    score,
                    replace(
                        doc,
                        dense_score=round(score, 4),
                        sources=("dense",),
                        distance=1.0 - score,
                    ),
                )
            )
        scored.sort(key=lambda item: (-item[0], item[1].id))
        return [doc for _, doc in scored[:top_k]]


class FakeReranker:
    name = "fake-reranker"

    def __init__(self, scores: dict[str, float] | None = None, fail: bool = False):
        self.scores = scores or {}
        self.fail = fail
        self.calls: list[tuple[str, list[str], int | None]] = []

    def rerank(self, query, documents, top_k=None):
        self.calls.append((query, [doc.id for doc in documents], top_k))
        if self.fail:
            raise RuntimeError("rerank exploded")
        limit = len(documents) if top_k is None else int(top_k)
        ranked = [
            replace(doc, rerank_score=float(self.scores.get(doc.id, 0.0)))
            for doc in documents
        ]
        ranked.sort(key=lambda doc: doc.rerank_score or 0.0, reverse=True)
        return ranked[:limit]


def _sample_docs() -> list[RetrievedDocument]:
    return [
        RetrievedDocument(
            id="1",
            content="标准版购买后 7 天内可以无理由申请退款，3 个工作日内原路退回。",
            metadata={"document_id": 1, "chunk_index": 0, "source": "handbook.md"},
        ),
        RetrievedDocument(
            id="2",
            content="产品型号 X100-Pro 私有化部署最低需要 8 核 16G 内存。",
            metadata={"document_id": 2, "chunk_index": 0, "source": "deploy.md"},
        ),
        RetrievedDocument(
            id="3",
            content="人工客服工作时间为每天 9:00 到 21:00，节假日照常服务。",
            metadata={"document_id": 3, "chunk_index": 0, "source": "handbook.md"},
        ),
    ]


def _sample_store() -> FakeStore:
    docs = _sample_docs()
    vectors = {
        "1": [1.0, 0.0, 0.0, 0.0],
        "2": [0.0, 1.0, 0.0, 0.0],
        "3": [0.0, 0.0, 1.0, 0.0],
    }
    return FakeStore([(vectors[d.id], d) for d in docs])


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
def test_retrieved_document_is_frozen_and_has_compat_properties():
    doc = RetrievedDocument(
        id="1",
        content="退款说明",
        metadata={"document_id": 5, "chunk_index": 2},
        dense_score=0.8,
        sources=("dense",),
    )
    with pytest.raises(FrozenInstanceError):
        doc.id = "2"  # type: ignore[misc]
    assert doc.document == "退款说明"
    assert doc.document_id == 5
    assert doc.chunk_index == 2
    assert doc.score == 0.8
    assert replace(doc, bm25_score=3.5, sources=("dense", "bm25")).bm25_score == 3.5


# ---------------------------------------------------------------------------
# 分词与 BM25
# ---------------------------------------------------------------------------
def test_tokenize_mixed_chinese_english_and_codes():
    tokens = tokenize("星云 X100-Pro 私有化部署 RMA-2024-001 最低 16G 内存！")
    assert "x100-pro" in tokens
    assert "x100" in tokens
    assert "pro" in tokens
    assert "rma-2024-001" in tokens
    assert "私有化" in tokens or "部署" in tokens
    assert "!" not in tokens
    assert "！" not in tokens
    assert tokenize("") == []
    assert tokenize("   ") == []


def test_bm25_build_upsert_delete_where_and_empty():
    index = BM25Index()
    docs = _sample_docs()
    index.build(docs)
    assert len(index) == 3

    hits = index.search("X100-Pro 部署需要什么配置", top_k=2)
    assert hits and hits[0].id == "2"
    assert hits[0].bm25_score and hits[0].bm25_score > 0
    assert hits[0].sources == ("bm25",)
    assert hits[0].dense_score is None

    hits = index.search("RMA-2024-001 工单", top_k=2)
    assert hits == []  # 语料中无该编号

    index.upsert(
        [
            RetrievedDocument(
                id="4",
                content="工单编号 RMA-2024-001 的售后处理流程",
                metadata={"document_id": 4, "chunk_index": 0, "source": "support.md"},
            )
        ]
    )
    assert len(index) == 4
    hits = index.search("RMA-2024-001", top_k=1)
    assert [hit.id for hit in hits] == ["4"]

    # metadata 过滤
    filtered = index.search("部署 内存", top_k=5, where={"document_id": 2})
    assert [hit.id for hit in filtered] == ["2"]
    assert index.search("部署", top_k=5, where={"source": "handbook.md"}) == []

    # 更新同一 ID：旧词项被移除
    index.upsert([replace(docs[1], content="服务时间 9 点到 21 点")])
    assert len(index) == 4
    assert index.search("X100-Pro", top_k=5) == []

    # 删除
    assert index.delete(["4", "missing", ""]) == 1
    assert len(index) == 3
    assert index.search("RMA-2024-001") == []
    assert index.delete_where({"document_id": 1}) == 1
    assert len(index) == 2
    assert index.delete(None) == 0

    # 空查询 / 空库
    assert index.search("   ") == []
    index.clear()
    assert len(index) == 0
    assert index.search("部署") == []


def test_match_where_operators():
    meta = {"document_id": 2, "source": "deploy.md", "chunk_index": 1}
    assert match_where(meta, None)
    assert match_where(meta, {})
    assert match_where(meta, {"document_id": 2})
    assert not match_where(meta, {"document_id": 3})
    assert match_where(meta, {"document_id": {"$in": [1, 2]}})
    assert not match_where(meta, {"document_id": {"$nin": [1, 2]}})
    assert match_where(meta, {"document_id": 2, "source": "deploy.md"})
    assert not match_where(meta, {"document_id": 2, "source": "other.md"})
    assert match_where(meta, {"$and": [{"document_id": 2}, {"source": "deploy.md"}]})
    assert match_where(meta, {"$or": [{"document_id": 9}, {"chunk_index": {"$gte": 1}}]})
    assert not match_where(meta, {"document_id": {"$gt": 5}})
    assert not match_where(meta, {"document_id": {"$unknown": 1}})


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------
def test_rrf_fuse_scores_dedupe_sources_and_topk():
    dense = [
        RetrievedDocument("a", "A", {}, dense_score=0.9, sources=("dense",)),
        RetrievedDocument("b", "B", {}, dense_score=0.8, sources=("dense",)),
    ]
    bm25 = [
        RetrievedDocument("b", "B", {}, bm25_score=5.0, sources=("bm25",)),
        RetrievedDocument("c", "C", {}, bm25_score=4.0, sources=("bm25",)),
    ]

    fused = rrf_fuse(dense, bm25, k=60, top_k=10)
    assert [doc.id for doc in fused] == ["b", "a", "c"]
    top = fused[0]
    assert top.sources == ("dense", "bm25")
    assert top.dense_score == 0.8
    assert top.bm25_score == 5.0
    assert top.rrf_score == pytest.approx(1 / 61 + 1 / 62, abs=1e-6)
    assert top.rerank_score is None
    assert fused[1].sources == ("dense",)
    assert fused[1].rrf_score == pytest.approx(1 / 61, abs=1e-6)
    assert fused[2].sources == ("bm25",)
    assert fused[2].rrf_score == pytest.approx(1 / 62, abs=1e-6)

    # 不修改输入对象
    assert dense[0].rrf_score is None
    assert bm25[0].rrf_score is None
    # top_k 截断与空输入
    assert [doc.id for doc in rrf_fuse(dense, bm25, k=60, top_k=1)] == ["b"]
    assert rrf_fuse([], [], k=60, top_k=5) == []
    only_dense = rrf_fuse(dense, [], k=10, top_k=5)
    assert [doc.id for doc in only_dense] == ["a", "b"]
    assert only_dense[0].rrf_score == pytest.approx(1 / 11, abs=1e-6)


# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------
class FakeRerankModel:
    def __init__(self, score_fn, fail: bool = False):
        self.score_fn = score_fn
        self.fail = fail
        self.calls = []

    def compute_score(self, sentence_pairs, **kwargs):
        self.calls.append((list(sentence_pairs), kwargs))
        if self.fail:
            raise RuntimeError("cuda oom")
        return [self.score_fn(pair[1]) for pair in sentence_pairs]


def test_reranker_scores_sorted_without_mutating_input():
    docs = _sample_docs()
    model = FakeRerankModel(lambda text: 3.0 if "退款" in text else (-1.5 if "客服" in text else 0.5))
    reranker = Reranker(
        model_name="fake/reranker",
        device="cpu",
        batch_size=8,
        max_length=256,
        model=model,
    )
    result = reranker.rerank("退款怎么申请", docs, top_k=2)

    assert len(result) == 2
    assert [doc.id for doc in result] == ["1", "2"]
    assert result[0].rerank_score == 3.0
    assert result[1].rerank_score == 0.5
    assert all(new is not old for new, old in zip(result, docs))
    assert all(doc.rerank_score is None for doc in docs)  # 输入未被修改
    assert result[0].content == docs[0].content
    assert result[0].metadata == docs[0].metadata

    pairs, kwargs = model.calls[0]
    assert pairs == [("退款怎么申请", doc.content) for doc in docs]
    assert kwargs == {"batch_size": 8, "max_length": 256}
    assert reranker.use_fp16 is False  # CPU 强制关闭 fp16

    # top_k=None 返回全部；空查询/空候选直接切片
    assert len(reranker.rerank("退款", docs)) == 3
    assert [doc.id for doc in reranker.rerank("", docs, top_k=2)] == ["1", "2"]
    assert reranker.rerank("退款", [], top_k=2) == []
    assert reranker.rerank("退款", docs, top_k=0) == []


def test_reranker_degrades_smoothly_on_inference_and_load_errors(caplog):
    docs = _sample_docs()

    broken = Reranker(device="cpu", model=FakeRerankModel(lambda _: 0.0, fail=True))
    with caplog.at_level(logging.WARNING):
        result = broken.rerank("退款", docs, top_k=2)
    assert [doc.id for doc in result] == ["1", "2"]
    assert all(doc.rerank_score is None for doc in result)
    assert "降级" in caplog.text

    # 加载失败（未注入模型时）
    caplog.clear()
    load_fail = Reranker(model_name="missing/model", device="cpu", model=None)
    original_loader = reranker_module._load_reranker_model

    def fail_loader(*args, **kwargs):
        raise RerankerError("模型文件不存在")

    reranker_module._load_reranker_model = fail_loader
    try:
        with caplog.at_level(logging.WARNING):
            result = load_fail.rerank("退款", docs, top_k=3)
    finally:
        reranker_module._load_reranker_model = original_loader
    assert [doc.id for doc in result] == ["1", "2", "3"]
    assert "降级" in caplog.text

    # 分数数量不一致同样降级
    mismatch = Reranker(
        device="cpu",
        model=FakeRerankModel(lambda _: 0.0),  # 返回长度正确，下面单独破坏
    )
    mismatch._model = type(
        "BadLen",
        (),
        {"compute_score": lambda self, pairs, **kwargs: [1.0]},
    )()
    with caplog.at_level(logging.WARNING):
        result = mismatch.rerank("退款", docs, top_k=2)
    assert [doc.id for doc in result] == ["1", "2"]
    assert "降级" in caplog.text


def test_reranker_model_cache_and_singleton(monkeypatch):
    created = []

    class StubFlagReranker:
        def __init__(self, model_name, **kwargs):
            created.append((model_name, kwargs))

    fake_module = type("FlagEmbeddingStub", (), {"FlagReranker": StubFlagReranker})
    monkeypatch.setitem(__import__("sys").modules, "FlagEmbedding", fake_module)
    reranker_module._MODEL_CACHE.clear()
    try:
        r1 = Reranker(model_name="stub/reranker", device="cpu", use_fp16=True)
        r2 = Reranker(model_name="stub/reranker", device="cpu", use_fp16=True)
        m1 = r1._get_model()
        m2 = r2._get_model()
        assert m1 is m2
        assert len(created) == 1
        assert created[0][0] == "stub/reranker"
        assert created[0][1]["use_fp16"] is False  # CPU 强制关闭 fp16
        assert created[0][1]["devices"] == "cpu"
    finally:
        reranker_module._MODEL_CACHE.clear()


# ---------------------------------------------------------------------------
# 混合检索器
# ---------------------------------------------------------------------------
def test_hybrid_retriever_dense_bm25_rrf_and_where_filter():
    store = _sample_store()
    embedder = FakeEmbedder(
        {
            "X100": [0.0, 0.0, 1.0, 0.0],  # 故意让 Dense 命中无关客服文档
            "退款": [1.0, 0.0, 0.0, 0.0],
        }
    )
    retriever = HybridRetriever(
        embedder=embedder,
        store=store,
        reranker=FakeReranker(),
        settings=_settings(),
    )

    dense = retriever.retrieve_dense("X100-Pro 部署", top_k=3)
    assert [doc.id for doc in dense] == ["3", "1", "2"]
    assert all("dense" in doc.sources for doc in dense)

    bm25 = retriever.retrieve_bm25("X100-Pro 部署", top_k=3)
    assert [doc.id for doc in bm25] == ["2"]
    assert bm25[0].sources == ("bm25",)

    results = retriever.retrieve("X100-Pro 部署", top_k=3)
    assert [doc.id for doc in results] == ["2", "3", "1"]
    top = results[0]
    assert top.sources == ("dense", "bm25")
    assert top.dense_score == 0.0
    assert top.bm25_score and top.bm25_score > 0
    assert top.rrf_score == pytest.approx(1 / 63 + 1 / 61, abs=1e-6)

    # metadata 过滤同时作用于 Dense 与 BM25
    only_deploy = retriever.retrieve(
        "X100-Pro 部署", top_k=5, where={"source": "deploy.md"}
    )
    assert [doc.id for doc in only_deploy] == ["2"]
    only_handbook = retriever.retrieve(
        "退款 售后", top_k=5, where={"document_id": 1}
    )
    assert [doc.id for doc in only_handbook] == ["1"]

    # 空查询
    assert retriever.retrieve("   ") == []
    assert retriever.retrieve_dense("") == []


def test_hybrid_retriever_rerank_threshold_and_fallback(caplog):
    store = _sample_store()
    embedder = FakeEmbedder(
        {
            "X100": [0.0, 0.0, 1.0, 0.0],
            "退款": [1.0, 0.0, 0.0, 0.0],
        }
    )
    fake_reranker = FakeReranker(scores={"1": 10.0, "2": 5.0, "3": 0.0})
    retriever = HybridRetriever(
        embedder=embedder,
        store=store,
        reranker=fake_reranker,
        settings=_settings(reranker_enabled=True, rerank_top_k=2),
    )
    results = retriever.retrieve("X100-Pro 部署", top_k=2)
    # 候选顺序为 [2,3,1]，reranker 把 1 排第一
    assert [doc.id for doc in results] == ["1", "2"]
    assert results[0].rerank_score == 10.0
    assert fake_reranker.calls == [("X100-Pro 部署", ["2", "3", "1"], 2)]

    # Reranker 异常时仍返回 RRF 顺序
    failing = HybridRetriever(
        embedder=embedder,
        store=store,
        reranker=FakeReranker(fail=True),
        settings=_settings(reranker_enabled=True, rerank_top_k=2),
    )
    with caplog.at_level(logging.WARNING):
        fallback = failing.retrieve("X100-Pro 部署", top_k=2)
    assert [doc.id for doc in fallback] == ["2", "3"]
    assert all(doc.rerank_score is None for doc in fallback)

    # 余弦相似度阈值仅作用于 Dense 阶段（RRF 前）
    threshold_retriever = HybridRetriever(
        embedder=embedder,
        store=store,
        reranker=FakeReranker(),
        settings=_settings(min_score=0.5),
    )
    thresholded = threshold_retriever.retrieve("X100-Pro 部署", top_k=5)
    assert [doc.id for doc in thresholded] == ["2", "3"]
    assert all(doc.dense_score is None or doc.dense_score >= 0.5 for doc in thresholded)

    # 单路异常降级：Dense 失败仍可返回 BM25 结果
    bad_embed = HybridRetriever(
        embedder=FakeEmbedder({}, fail=True),
        store=store,
        reranker=FakeReranker(),
        settings=_settings(),
    )
    with caplog.at_level(logging.WARNING):
        bm25_only = bad_embed.retrieve("X100-Pro 部署", top_k=2)
    assert [doc.id for doc in bm25_only] == ["2"]
    assert bm25_only[0].sources == ("bm25",)
    assert "Dense 召回失败" in caplog.text

    # BM25 失败仍可返回 Dense 结果
    class BrokenListStore(FakeStore):
        def list_documents(self):
            raise RuntimeError("chroma read failed")

    docs = _sample_docs()
    vectors = {"1": [1.0, 0.0, 0.0, 0.0], "2": [0.0, 1.0, 0.0, 0.0], "3": [0.0, 0.0, 1.0, 0.0]}
    broken_bm25 = HybridRetriever(
        embedder=embedder,
        store=BrokenListStore([(vectors[d.id], d) for d in docs]),
        reranker=FakeReranker(),
        settings=_settings(),
    )
    with caplog.at_level(logging.WARNING):
        dense_only = broken_bm25.retrieve("X100-Pro 部署", top_k=1)
    assert [doc.id for doc in dense_only] == ["3"]
    assert dense_only[0].sources == ("dense",)
    assert "BM25 召回失败" in caplog.text


def test_bm25_auto_rebuild_when_store_version_changes():
    store = _sample_store()
    embedder = FakeEmbedder({})
    retriever = HybridRetriever(
        embedder=embedder,
        store=store,
        reranker=FakeReranker(),
        settings=_settings(),
    )
    assert retriever.retrieve_bm25("RMA-2024-001") == []

    new_doc = RetrievedDocument(
        id="4",
        content="工单编号 RMA-2024-001 的售后处理流程",
        metadata={"document_id": 4, "chunk_index": 0, "source": "support.md"},
    )
    store.bump(store.entries + [([0.0, 0.0, 0.0, 1.0], new_doc)])
    hits = retriever.retrieve_bm25("RMA-2024-001")
    assert [doc.id for doc in hits] == ["4"]

    # 删除后版本变化，BM25 同步移除
    store.bump(store.entries[:-1])
    assert retriever.retrieve_bm25("RMA-2024-001") == []
