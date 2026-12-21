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
from ..rag.splitter import split_text
from ..rag.types import RetrievedChunk
from ..rag.vector_store import vector_store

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
    """切分 → 向量化 → 写入 chunks → 更新向量索引。"""
    cfg = get_settings()
    embedder = get_embedder()

    chunks = split_text(doc.raw_text, chunk_size=cfg.chunk_size, overlap=cfg.chunk_overlap)
    if not chunks:
        raise EmptyDocumentError("文档切分后没有有效内容")

    try:
        vectors = embedder.embed_documents([c.content for c in chunks])
    except Exception as exc:  # noqa: BLE001
        raise IngestError(str(exc)) from exc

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

    vector_store.remove_document(doc.id)
    vector_store.add([(row.id, doc.id, np.asarray(vec, dtype=np.float32)) for row, vec in zip(rows, vectors)])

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
    db.delete(doc)  # chunks 通过 relationship cascade 删除
    db.commit()
    vector_store.remove_document(doc_id)


def load_index_from_db(db: Session) -> int:
    """启动时从数据库重建内存向量索引，返回加载的分段数。"""
    embedder = get_embedder()
    rows = db.execute(
        select(Chunk.id, Chunk.document_id, Chunk.embedding, Document.embedder_name).join(
            Document, Document.id == Chunk.document_id
        )
    ).all()
    entries: list[tuple[int, int, np.ndarray]] = []
    skipped = 0
    for chunk_id, document_id, blob, doc_embedder in rows:
        if not blob:
            skipped += 1
            continue
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.shape[0] != embedder.dim or (doc_embedder and doc_embedder != embedder.name):
            skipped += 1
            continue
        entries.append((chunk_id, document_id, vec.copy()))
    vector_store.load(entries)
    if skipped:
        logger.warning(
            "向量索引：跳过 %d 个模型/维度不匹配的分段（当前 embedding=%s），请在知识库管理对相关文档重建索引",
            skipped,
            embedder.name,
        )
    logger.info("向量索引已加载 %d 个分段（embedding=%s）", len(entries), embedder.name)
    return len(entries)


def search_chunks(
    db: Session,
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
) -> list[RetrievedChunk]:
    """向量相似度检索，返回带文档信息的召回片段。"""
    cfg = get_settings()
    query = (query or "").strip()
    if not query or len(vector_store) == 0:
        return []

    k = top_k or cfg.top_k
    threshold = cfg.min_score if min_score is None else min_score
    qvec = get_embedder().embed_query(query)
    hits = vector_store.search(qvec, top_k=k, min_score=threshold)
    if not hits:
        return []

    hit_ids = [chunk_id for chunk_id, _ in hits]
    score_map = {chunk_id: score for chunk_id, score in hits}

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
