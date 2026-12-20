"""Pydantic 请求 / 响应模型。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SourceOut(BaseModel):
    index: int
    chunk_id: int
    document_id: int
    document_title: str
    chunk_index: int
    score: float
    content: str


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    chunk_index: int
    content: str
    char_count: int


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    title: str
    content_type: str
    size_bytes: int
    status: str
    error: str | None = None
    chunk_count: int
    embedder_name: str
    created_at: datetime
    updated_at: datetime


class DocumentDetail(DocumentOut):
    chunks: list[ChunkOut] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SearchHit(BaseModel):
    chunk_id: int
    document_id: int
    document_title: str
    chunk_index: int
    score: float
    content: str


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    log_id: int
    answer: str
    sources: list[SourceOut]
    latency_ms: int
    model: str


class QALogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str | None
    question: str
    answer: str
    model: str
    sources: list[dict[str, Any]]
    retrieved_count: int
    latency_ms: int
    error: str | None
    created_at: datetime


class QALogList(BaseModel):
    items: list[QALogOut]
    total: int
    page: int
    page_size: int
