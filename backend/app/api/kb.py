"""知识库管理接口：文档上传 / 列表 / 详情 / 删除 / 重建索引 / 检索测试。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Document
from ..rag.embeddings import EmbeddingError
from ..rag.loaders import EmptyDocumentError, UnsupportedFileError
from ..schemas import (
    ChunkOut,
    DocumentDetail,
    DocumentOut,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from ..services.ingest import (
    DuplicateDocumentError,
    IngestError,
    delete_document,
    ingest_document,
    reindex_document,
    search_chunks,
)

router = APIRouter(prefix="/api/kb", tags=["knowledge-base"])

MAX_CHUNKS_IN_DETAIL = 500


def _to_detail(doc: Document) -> DocumentDetail:
    chunks = [ChunkOut.model_validate(c) for c in doc.chunks[:MAX_CHUNKS_IN_DETAIL]]
    base = DocumentOut.model_validate(doc).model_dump()
    return DocumentDetail(**base, chunks=chunks)


@router.post("/documents", response_model=DocumentDetail, status_code=status.HTTP_201_CREATED)
def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)) -> DocumentDetail:
    cfg = get_settings()
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="文件内容为空")
    if len(data) > cfg.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"文件超过大小限制（{cfg.max_upload_mb} MB）")

    filename = file.filename or "untitled.txt"
    try:
        doc = ingest_document(db, filename, file.content_type or "", data)
    except UnsupportedFileError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except EmptyDocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DuplicateDocumentError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (IngestError, EmbeddingError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return _to_detail(doc)


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return db.scalars(select(Document).order_by(Document.created_at.desc(), Document.id.desc())).all()


@router.get("/documents/{doc_id}", response_model=DocumentDetail)
def get_document(doc_id: int, db: Session = Depends(get_db)) -> DocumentDetail:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    return _to_detail(doc)


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_document(doc_id: int, db: Session = Depends(get_db)) -> Response:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    delete_document(db, doc)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/documents/{doc_id}/reindex", response_model=DocumentDetail)
def reindex(doc_id: int, db: Session = Depends(get_db)) -> DocumentDetail:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    try:
        doc = reindex_document(db, doc)
    except EmptyDocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (IngestError, EmbeddingError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return _to_detail(doc)


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, db: Session = Depends(get_db)) -> SearchResponse:
    try:
        chunks = search_chunks(db, req.query, top_k=req.top_k)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"检索失败：{exc}") from exc
    hits = [
        SearchHit(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            document_title=c.document_title,
            chunk_index=c.chunk_index,
            score=c.score,
            content=c.content,
        )
        for c in chunks
    ]
    return SearchResponse(query=req.query, hits=hits)
