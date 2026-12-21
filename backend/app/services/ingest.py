"""知识库写入与检索服务。"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Chunk, Document
from ..rag.embeddings import get_embedder
from ..rag.loaders import EmptyDocumentError, UnsupportedFileError, load_document
from ..rag.retriever import get_retriever
from ..rag.splitter import split_text
from ..rag.types import RetrievedChunk
from ..rag.vector_store import VectorRecord, vector_store

logger = logging.getLogger(__name__)

__all__ = [
    "DuplicateDocumentError",
    "IngestError",
    "EmptyDocumentError",
    "UnsupportedFileError",
    "ingest_document",
    "reindex_document",
    "delete_document",
    "search_chunks",
    "load_index_from_db",
]


class DuplicateDocumentError(ValueError):
    def __init__(self, existing_id: int):
        super().__init__(f"已存在相同内容的文档（id={existing_id}）")
        self.existing_id = existing_id


class IngestError(RuntimeError):
    pass


def _index_document(db: Session, doc: Document) -> None:
    """切分 → 向量化 → 写入 chunks → 更新 Chroma 向量存储。"""
    cfg = get_settings()
    embedder = get_embedder()

    chunks = split_text(doc.raw_text, chunk_size=cfg.chunk_size, overlap=cfg.chunk_overlap)
    if not chunks:
        raise EmptyDocumentError("文档切分后没有有效内容")

    try:
        vectors = embedder.embed_documents([c.content for c in chunks])
    except Exception as exc:  # noqa: BLE001
        raise IngestError(str(exc)) from exc

    old_chunk_ids = list(db.scalars(select(Chunk.id).where(Chunk.document_id == doc.id)).all())

    # 先算好向量，再替换旧分段，避免失败时丢失已有索引
    db.query(Chunk).filter(Chunk.document_id == doc.id).delete(synchronize_session=False)
    rows: list[Chunk] = []
    for chunk, vec in zip(chunks, vectors):
        row = Chunk(
            document_id=doc.id,
            chunk_index=chunk.index,
            content=chunk.content,
            char_count=chunk.char_count,
            embedding=np.asarray(vec, dtype=np.float32).tobytes(),
            meta={"filename": doc.filename},
        )
        db.add(row)
        rows.append(row)
    db.flush()

    records = [
        VectorRecord(
            id=row.id,
            document_id=doc.id,
            vector=np.asarray(vec, dtype=np.float32),
            content=row.content,
            metadata={
                "chunk_id": int(row.id),
                "document_id": int(doc.id),
                "chunk_index": int(row.chunk_index),
                "source": doc.filename or "",
                "document_title": doc.title or "",
                "content_type": doc.content_type or "",
                "embedder": embedder.name,
            },
        )
        for row, vec in zip(rows, vectors)
    ]
    # 先写入新向量再清理旧分段 ID，避免更新过程中出现检索空窗或残留旧分段
    vector_store.upsert(records)
    new_ids = {row.id for row in rows}
    stale_ids = [chunk_id for chunk_id in old_chunk_ids if chunk_id not in new_ids]
    if stale_ids:
        vector_store.delete_ids(stale_ids)

    doc.chunk_count = len(rows)
    doc.embedder_name = embedder.name
    doc.error = None


def ingest_document(db: Session, filename: str, content_type: str, data: bytes) -> Document:
    text = load_document(filename, data)
    sha256 = hashlib.sha256(data).hexdigest()

    existing = db.scalar(select(Document).where(Document.sha256 == sha256))
    if existing is not None:
        raise DuplicateDocumentError(existing.id)

    doc = Document(
        filename=Path(filename or "untitled.txt").name,
        title=Path(filename or "untitled.txt").stem,
        content_type=content_type or "",
        size_bytes=len(data),
        sha256=sha256,
        status="processing",
        raw_text=text,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    doc_id = doc.id

    try:
        _index_document(db, doc)
        doc.status = "ready"
        db.commit()
        db.refresh(doc)
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        failed = db.get(Document, doc_id)
        if failed is not None:
            failed.status = "failed"
            failed.error = str(exc)
            db.commit()
        raise IngestError(f"文档索引失败：{exc}") from exc
    return doc


def reindex_document(db: Session, doc: Document) -> Document:
    if not doc.raw_text:
        raise EmptyDocumentError("文档缺少原始文本，无法重建索引，请重新上传")
    doc_id = doc.id
    try:
        _index_document(db, doc)
        doc.status = "ready"
        db.commit()
        db.refresh(doc)
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        failed = db.get(Document, doc_id)
        if failed is not None:
            failed.status = "failed"
            failed.error = str(exc)
            db.commit()
        raise IngestError(f"重建索引失败：{exc}") from exc
    return doc


def delete_document(db: Session, doc: Document) -> None:
    doc_id = doc.id
    # 先清理向量，失败时数据库记录仍可重试删除
    vector_store.remove_document(doc_id)
    db.delete(doc)  # chunks 通过 relationship cascade 删除
    db.commit()


def load_index_from_db(db: Session) -> int:
    """启动时把数据库中的有效分段同步到 Chroma（补齐缺失、清理陈旧），返回同步的分段数。"""
    embedder = get_embedder()
    rows = db.execute(
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.chunk_index,
            Chunk.content,
            Chunk.embedding,
            Document.embedder_name,
            Document.filename,
            Document.title,
            Document.content_type,
        ).join(Document, Document.id == Chunk.document_id)
    ).all()
    records: list[VectorRecord] = []
    skipped = 0
    for (
        chunk_id,
        document_id,
        chunk_index,
        content,
        blob,
        doc_embedder,
        filename,
        title,
        content_type,
    ) in rows:
        if not blob:
            skipped += 1
            continue
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.shape[0] != embedder.dim or (doc_embedder and doc_embedder != embedder.name):
            skipped += 1
            continue
        records.append(
            VectorRecord(
                id=chunk_id,
                document_id=document_id,
                vector=vec.copy(),
                content=content or "",
                metadata={
                    "chunk_id": int(chunk_id),
                    "document_id": int(document_id),
                    "chunk_index": int(chunk_index),
                    "source": filename or "",
                    "document_title": title or "",
                    "content_type": content_type or "",
                    "embedder": doc_embedder or embedder.name,
                },
            )
        )
    if skipped:
        logger.warning(
            "向量索引：跳过 %d 个模型/维度不匹配的分段（当前 embedding=%s），请在知识库管理对相关文档重建索引",
            skipped,
            embedder.name,
        )
    synced = vector_store.sync(records)
    logger.info(
        "向量索引已同步 %d 个分段（collection=%s，embedding=%s）",
        synced,
        vector_store.collection_name,
        embedder.name,
    )
    return synced


def search_chunks(
    db: Session,
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
) -> list[RetrievedChunk]:
    """混合检索（Dense + BM25 → RRF → Reranker），返回带文档信息的召回片段。"""
    cfg = get_settings()
    query = (query or "").strip()
    if not query or len(vector_store) == 0:
        return []

    hits = get_retriever().retrieve(
        query,
        top_k=top_k or cfg.rerank_top_k,
        min_score=min_score,
    )
    if not hits:
        return []

    hit_ids: list[int] = []
    score_map: dict[int, float] = {}
    for hit in hits:
        try:
            chunk_id = int(hit.id)
        except ValueError:
            logger.warning("检索结果 ID 非整数，已跳过：%s", hit.id)
            continue
        if chunk_id in score_map:
            continue
        hit_ids.append(chunk_id)
        # 展示分优先使用 Dense 余弦相似度（0~1），缺失时退回 RRF 等融合分；
        # rerank_score 仅为原始排序分值，不作为“相似度”展示。
        if hit.dense_score is not None:
            score_map[chunk_id] = float(hit.dense_score)
        elif hit.rrf_score is not None:
            score_map[chunk_id] = float(hit.rrf_score)
        else:
            score_map[chunk_id] = float(hit.bm25_score or 0.0)

    chunk_rows = {
        c.id: c for c in db.scalars(select(Chunk).where(Chunk.id.in_(hit_ids))).all()
    }
    doc_ids = {c.document_id for c in chunk_rows.values()}
    docs = {
        d.id: d
        for d in db.scalars(select(Document).where(Document.id.in_(doc_ids))).all()
    }

    results: list[RetrievedChunk] = []
    for chunk_id in hit_ids:
        chunk = chunk_rows.get(chunk_id)
        if chunk is None:
            continue
        doc = docs.get(chunk.document_id)
        if doc is None or doc.status != "ready":
            continue
        results.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=doc.id,
                document_title=doc.title,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                score=score_map[chunk_id],
            )
        )
    return results
