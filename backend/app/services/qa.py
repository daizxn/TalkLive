"""RAG 问答服务：检索 → 构造提示词 → 生成回答 → 记录日志。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from ..models import QALog
from ..rag.llm import LLMError, get_llm
from ..rag.prompt import build_messages
from ..rag.types import RetrievedChunk
from .ingest import search_chunks

NO_KNOWLEDGE_ANSWER = "抱歉，知识库中暂未找到与该问题相关的资料。请先上传相关文档，或换一种问法再试。"
ANSWER_NOT_FOUND = "根据现有资料无法回答该问题，建议您补充相关文档。"


class InvalidQuestionError(ValueError):
    pass


@dataclass
class AnswerResult:
    log_id: int
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    latency_ms: int = 0
    model: str = ""

    def source_dicts(self) -> list[dict]:
        return [chunk.to_source(i) for i, chunk in enumerate(self.sources, start=1)]


def answer_question(
    db: Session,
    question: str,
    session_id: str | None = None,
    top_k: int | None = None,
) -> AnswerResult:
    question = (question or "").strip()
    if not question:
        raise InvalidQuestionError("问题不能为空")

    started = time.perf_counter()
    llm = get_llm()
    retrieved = search_chunks(db, question, top_k=top_k)

    error: str | None = None
    if retrieved:
        messages = build_messages(question, retrieved)
        try:
            answer = llm.generate(messages).strip()
        except LLMError as exc:
            answer = ""
            error = str(exc)
        except Exception as exc:  # noqa: BLE001
            answer = ""
            error = f"生成回答失败：{exc}"
        if not error and not answer:
            answer = ANSWER_NOT_FOUND
    else:
        answer = NO_KNOWLEDGE_ANSWER

    latency_ms = int((time.perf_counter() - started) * 1000)
    sources = [chunk.to_source(i) for i, chunk in enumerate(retrieved, start=1)]

    log = QALog(
        session_id=session_id,
        question=question,
        answer=answer,
        model=llm.name,
        sources=sources,
        retrieved_count=len(retrieved),
        latency_ms=latency_ms,
        error=error,
    )
    db.add(log)
    db.commit()
    db.refresh(log)

    if error:
        raise LLMError(f"{error}（日志 id={log.id}）")

    return AnswerResult(
        log_id=log.id,
        answer=answer,
        sources=retrieved,
        latency_ms=latency_ms,
        model=llm.name,
    )
