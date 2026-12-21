"""Chroma + BGE-M3 最小闭环验证脚本。

覆盖完整闭环：
1. 写入文档向量（BGE-M3 向量化 + 文本 + metadata）
2. 新进程重新连接 Chroma，验证持久化生效
3. BGE-M3 语义查询命中（含 metadata 过滤）
4. 按 metadata 删除后再次查询确认已移除，最后按 ID 清理并确认清空

用法：
    cd backend && .venv/bin/python scripts/verify_chroma.py
    # 模型已缓存时可离线运行：
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/verify_chroma.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.rag.embeddings import BGEEmbedder  # noqa: E402
from app.rag.vector_store import VectorRecord, VectorStore, reset_chroma_clients  # noqa: E402

COLLECTION = "talklive_verify"
TEXTS = [
    "标准版购买后 7 天内可无理由申请退款，退款将在 3 个工作日内原路退回。",
    "人工客服工作时间为每天 9:00 到 21:00，节假日照常服务。",
    "私有化部署最低需要 8 核 16G 内存的服务器，并预留 200GB 磁盘空间。",
]
METADATA = [
    {"chunk_index": 0, "source": "handbook.md", "document_title": "产品手册"},
    {"chunk_index": 1, "source": "handbook.md", "document_title": "产品手册"},
    {"chunk_index": 0, "source": "deploy.md", "document_title": "部署指南"},
]
DOCUMENT_IDS = [1, 1, 2]


def _build_embedder() -> BGEEmbedder:
    cfg = get_settings()
    return BGEEmbedder(
        model_name=cfg.embedding_model or "BAAI/bge-m3",
        device=cfg.embedding_device,
        batch_size=cfg.embedding_batch_size,
        max_length=cfg.embedding_max_length,
        max_chars=cfg.embedding_max_chars,
        normalize=cfg.embedding_normalize,
        use_fp16=cfg.embedding_use_fp16,
        cache_dir=cfg.embedding_cache_dir or None,
    )


def _cos_sanity(vector: np.ndarray, expected_dim: int = 1024) -> None:
    assert vector.shape == (expected_dim,), vector.shape
    assert np.allclose(np.linalg.norm(vector), 1.0, atol=1e-4)


def phase_write(persist_dir: Path) -> None:
    embedder = _build_embedder()
    vectors = embedder.embed_documents(TEXTS)
    assert vectors.shape == (len(TEXTS), embedder.dim)
    records = [
        VectorRecord(
            id=idx + 1,
            document_id=DOCUMENT_IDS[idx],
            vector=vectors[idx],
            content=TEXTS[idx],
            metadata={
                "chunk_id": idx + 1,
                "document_id": DOCUMENT_IDS[idx],
                **METADATA[idx],
            },
        )
        for idx in range(len(TEXTS))
    ]

    store = VectorStore(persist_dir=persist_dir, collection_name=COLLECTION)
    store.load(records)
    assert len(store) == len(records), len(store)
    print(
        f"[write] 已写入 {len(store)} 条向量（embedder={embedder.name}，path={persist_dir}）",
        flush=True,
    )


def phase_verify(persist_dir: Path) -> int:
    embedder = _build_embedder()
    reset_chroma_clients()
    store = VectorStore(persist_dir=persist_dir, collection_name=COLLECTION)
    assert len(store) == len(TEXTS), f"重连后向量数量异常：{len(store)}"
    assert store.dim == 1024, store.dim
    print(f"[reconnect] 新进程重连成功：count={len(store)} dim={store.dim} path={persist_dir}")

    query_vector = embedder.embed_query("退款多久能到账？")
    _cos_sanity(query_vector)
    hits = store.query(query_vector, top_k=3)
    assert hits, "语义查询无结果"
    top = hits[0]
    assert top.id == "1", hits
    assert "退款" in top.document and top.metadata["source"] == "handbook.md"
    assert top.metadata["document_id"] == 1 and top.metadata["chunk_index"] == 0
    assert top.score > 0.5, top.score
    print(
        f"[query] 语义查询命中：id={top.id} score={top.score} distance={top.distance:.4f} "
        f"source={top.metadata['source']} content={top.document[:20]}..."
    )

    filtered = store.query(query_vector, top_k=3, where={"source": "deploy.md"})
    assert [hit.id for hit in filtered] == ["3"], filtered
    print(f"[filter] metadata 过滤命中：where={{source: deploy.md}} -> {[hit.id for hit in filtered]}")

    removed = store.delete_by_metadata({"document_id": 1})
    assert removed == 2, removed
    assert len(store) == 1
    after_hits = store.query(query_vector, top_k=5)
    assert all(hit.id not in {"1", "2"} for hit in after_hits), after_hits
    assert [hit.id for hit in after_hits] == ["3"], after_hits
    print(f"[delete] 按 metadata 删除 {removed} 条，再次查询仅剩：{[hit.id for hit in after_hits]}")

    # 再次重连确认删除结果持久化
    reset_chroma_clients()
    reopened = VectorStore(persist_dir=persist_dir, collection_name=COLLECTION)
    assert len(reopened) == 1
    remaining_hits = reopened.query(query_vector, top_k=5)
    assert [hit.id for hit in remaining_hits] == ["3"], remaining_hits

    assert reopened.delete_ids([3]) == 1
    reset_chroma_clients()
    empty_store = VectorStore(persist_dir=persist_dir, collection_name=COLLECTION)
    assert len(empty_store) == 0
    assert empty_store.query(query_vector, top_k=5) == []
    print("[delete] 按 ID 删除剩余向量，重连后确认集合为空，查询返回 []")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Chroma + BGE-M3 持久化向量存储验证")
    parser.add_argument("--persist-dir", type=Path, default=None)
    parser.add_argument("--phase", choices=["all", "verify"], default="all")
    args = parser.parse_args()

    persist_dir = args.persist_dir or Path(tempfile.mkdtemp(prefix="talklive-chroma-verify-"))
    if args.phase == "verify":
        phase_verify(persist_dir)
        return 0

    phase_write(persist_dir)
    # 通过独立子进程验证重新连接后的持久化与完整闭环
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--persist-dir", str(persist_dir), "--phase", "verify"],
        check=False,
    )
    if result.returncode != 0:
        print("FAIL: Chroma 闭环验证失败", file=sys.stderr)
        return result.returncode
    print("PASS: Chroma 持久化写入 → 重连 → BGE 语义查询 → 删除清理 闭环验证通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
