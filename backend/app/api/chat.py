"""问答接口：RAG 检索 + 大模型生成。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import get_db
from ..rag.llm import LLMError
from ..schemas import AskRequest, AskResponse
from ..services.qa import InvalidQuestionError, answer_question

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, db: Session = Depends(get_db)) -> AskResponse:
    try:
        result = answer_question(db, req.question, session_id=req.session_id, top_k=req.top_k)
    except InvalidQuestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return AskResponse(
        log_id=result.log_id,
        answer=result.answer,
        sources=result.source_dicts(),  # type: ignore[arg-type]
        latency_ms=result.latency_ms,
        model=result.model,
    )
