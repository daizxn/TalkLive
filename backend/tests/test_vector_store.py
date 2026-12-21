"""Chroma 持久化向量存储单元测试：写入/查询/删除/持久化/异常兜底。"""

import numpy as np
import pytest

from app.rag.vector_store import (
    VectorHit,
    VectorRecord,
    VectorStore,
    VectorStoreError,
    reset_chroma_clients,
)

RECORDS = [
    VectorRecord(
        id=1,
        document_id=10,
        vector=[1.0, 0.0, 0.0, 0.0],
        content="退款政策说明",
        metadata={"chunk_index": 0, "source": "handbook.md"},
    ),
    VectorRecord(
        id=2,
        document_id=10,
        vector=[0.0, 1.0, 0.0, 0.0],
        content="服务时间说明",
        metadata={"chunk_index": 1, "source": "handbook.md"},
    ),
    VectorRecord(
        id=3,
        document_id=11,
        vector=[0.8, 0.6, 0.0, 0.0],
        content="部署安装说明",
        metadata={"chunk_index": 0, "source": "deploy.md"},
    ),
]


def _store(tmp_path, name: str = "test_vectors", **kwargs) -> VectorStore:
    return VectorStore(persist_dir=tmp_path / "chroma", collection_name=name, **kwargs)


def test_empty_store_and_missing_collection(tmp_path):
    store = _store(tmp_path, name="never_created")
    assert len(store) == 0
    assert store.dim == 0
    assert store.query([1.0, 0.0, 0.0, 0.0], top_k=3) == []
    assert store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3) == []
    assert store.delete_ids([1, 2]) == 0
    assert store.delete_by_metadata({"document_id": 10}) == 0
    store.clear()  # 不存在集合时安全无操作


def test_upsert_dedupe_update_and_metadata(tmp_path):
    store = _store(tmp_path)
    assert store.upsert([]) == 0
    assert store.upsert(RECORDS) == 3
    assert len(store) == 3
    assert store.dim == 4

    # 批次内重复 ID 后者覆盖；对已有 ID 再次 upsert 应更新而非新增
    count = store.upsert(
        [
            VectorRecord(
                id=1,
                document_id=10,
                vector=[0.0, 0.0, 0.0, 1.0],
                content="旧内容",
                metadata={"chunk_index": 9, "source": "v1.md"},
            ),
            VectorRecord(
                id=1,
                document_id=10,
                vector=[0.0, 0.0, 0.0, 1.0],
                content="最终内容",
                metadata={"chunk_index": 9, "source": "v2.md"},
            ),
        ]
    )
    assert count == 1
    assert len(store) == 3

    hits = store.query([0.0, 0.0, 0.0, 1.0], top_k=1)
    hit = hits[0]
    assert isinstance(hit, VectorHit)
    assert hit.id == "1"
    assert hit.document == "最终内容"
    assert hit.metadata["source"] == "v2.md"
    assert hit.metadata["document_id"] == 10
    assert hit.document_id == 10
    assert hit.chunk_index == 9
    assert hit.distance == pytest.approx(0.0, abs=1e-4)
    assert hit.score == pytest.approx(1.0, abs=1e-4)


def test_query_metadata_filter_and_where_document(tmp_path):
    store = _store(tmp_path)
    store.upsert(RECORDS)

    where_doc = store.query([1.0, 0.0, 0.0, 0.0], top_k=5, where={"document_id": 10})
    assert {hit.id for hit in where_doc} == {"1", "2"}
    assert all(hit.metadata["document_id"] == 10 for hit in where_doc)

    # 多字段等值条件应自动 AND 组合，并可按来源过滤
    by_source = store.query([1.0, 0.0, 0.0, 0.0], top_k=5, where={"source": "deploy.md"})
    assert [hit.id for hit in by_source] == ["3"]

    by_text = store.query(
        [1.0, 0.0, 0.0, 0.0], top_k=5, where_document={"$contains": "部署"}
    )
    assert [hit.id for hit in by_text] == ["3"]

    top_hit = store.query([0.8, 0.6, 0.0, 0.0], top_k=1)[0]
    assert top_hit.id == "3"
    assert "部署安装说明" in top_hit.document
    assert top_hit.metadata["source"] == "deploy.md"
    assert 0.0 <= top_hit.distance < 0.01
    assert top_hit.score > 0.99

    # search 兼容接口仍支持 min_score 与 document_ids
    filtered = store.search(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=5, document_ids={11}
    )
    assert [cid for cid, _ in filtered] == [3]
    assert store.search(np.array([1.0, 0.0, 0.0, 0.0]), top_k=5, min_score=1.01) == []


def test_persistence_across_reconnect_and_closed_loop(tmp_path):
    path = tmp_path / "chroma"
    store = VectorStore(persist_dir=path, collection_name="closed_loop")
    store.upsert(RECORDS)
    assert len(store) == 3

    # 清空客户端缓存并重新实例化，模拟进程重启后从磁盘恢复
    reset_chroma_clients()
    assert (path / "chroma.sqlite3").exists()
    reopened = VectorStore(persist_dir=path, collection_name="closed_loop")
    assert len(reopened) == 3

    # 语义查询命中
    hits = reopened.query([0.8, 0.6, 0.0, 0.0], top_k=2)
    assert hits[0].id == "3"
    assert hits[0].document == "部署安装说明"
    assert hits[0].metadata["source"] == "deploy.md"
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert hits[1].id in {"1", "2"}

    # 按 metadata 删除文档 10 的全部分块
    removed = reopened.delete_by_metadata({"document_id": 10})
    assert removed == 2
    assert len(reopened) == 1

    # 再次重连确认删除已持久化，且被删分块不再命中
    reset_chroma_clients()
    reopened_again = VectorStore(persist_dir=path, collection_name="closed_loop")
    assert len(reopened_again) == 1
    after_delete = reopened_again.query([0.8, 0.6, 0.0, 0.0], top_k=5)
    assert [hit.id for hit in after_delete] == ["3"]


def test_delete_ids_and_invalid_inputs(tmp_path):
    store = _store(tmp_path)
    store.upsert(RECORDS)

    assert store.delete_ids([]) == 0
    assert store.delete_ids(["", None, "not-exist", 999]) == 0  # type: ignore[list-item]
    assert store.delete_ids(1) == 1
    assert len(store) == 2
    assert store.remove_chunk(2) == 1
    assert len(store) == 1

    # 空/无效 metadata 条件安全忽略
    assert store.delete_by_metadata({}) == 0
    assert store.delete_by_metadata(None) == 0
    assert store.delete_by_metadata("document_id=11") == 0  # type: ignore[arg-type]

    # 多字段等值条件删除
    assert store.delete_by_metadata({"document_id": 11, "source": "deploy.md"}) == 1
    assert len(store) == 0


def test_invalid_records_dimension_and_io_errors(tmp_path):
    store = _store(tmp_path, name="errors")
    # 无效记录被跳过，不写入
    assert store.upsert([("", 1, [1.0, 0.0, 0.0, 0.0]), (None, 1, [1.0, 0.0, 0.0, 0.0])]) == 0

    with pytest.raises(VectorStoreError, match="NaN/Inf"):
        store.upsert([VectorRecord(id=1, document_id=1, vector=[1.0, float("nan"), 0.0, 0.0])])
    with pytest.raises(VectorStoreError, match="维度不一致"):
        store.upsert(
            [
                VectorRecord(id=1, document_id=1, vector=[1.0, 0.0, 0.0, 0.0]),
                VectorRecord(id=2, document_id=1, vector=[1.0, 0.0, 0.0]),
            ]
        )

    store.upsert(RECORDS[:1])
    # 与集合已有维度不匹配
    with pytest.raises(VectorStoreError, match="维度不匹配"):
        store.upsert([VectorRecord(id=2, document_id=1, vector=[1.0, 0.0, 0.0])])

    # 查询空向量 / NaN 向量安全返回空
    assert store.query([], top_k=3) == []
    assert store.query([float("nan"), 0.0, 0.0, 0.0], top_k=3) == []
    with pytest.raises(VectorStoreError, match="where"):
        store.query([1.0, 0.0, 0.0, 0.0], top_k=3, where="invalid")  # type: ignore[arg-type]

    # 非法距离度量
    with pytest.raises(VectorStoreError, match="CHROMA_DISTANCE"):
        _store(tmp_path, name="bad_metric", distance="dot")

    # 持久化目录是文件而非目录 → IO 异常包装
    blocked = tmp_path / "not_a_dir"
    blocked.write_text("x", encoding="utf-8")
    bad_store = VectorStore(persist_dir=blocked, collection_name="io_error")
    with pytest.raises(VectorStoreError, match="持久化目录不可用"):
        bad_store.upsert(RECORDS[:1])

    # clear 后为空，重复 clear 安全
    store.clear()
    assert len(store) == 0
    store.clear()


def test_load_replaces_and_sync_prunes_stale(tmp_path):
    store = _store(tmp_path, name="sync_store")
    store.upsert(RECORDS)
    assert len(store) == 3

    # load 全量替换
    assert store.load(RECORDS[:2]) == 2
    assert len(store) == 2
    assert {hit.id for hit in store.query([1.0, 0.0, 0.0, 0.0], top_k=5)} == {"1", "2"}

    # sync 补齐缺失、清理陈旧（保留 id=2，新增 id=3，删除 id=1）
    assert store.sync(RECORDS[1:]) == 2
    assert len(store) == 2
    assert {hit.id for hit in store.query([1.0, 0.0, 0.0, 0.0], top_k=5)} == {"2", "3"}

    # 空记录 sync 清空全部
    assert store.sync([]) == 0
    assert len(store) == 0
