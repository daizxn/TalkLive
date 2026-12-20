"""问答日志接口：列表 / 检索 / 详情 / 删除。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import QALog
from ..schemas import QALogList, QALogOut

router = APIRouter(prefix="/api/logs", tags=["logs"])


@router.get("", response_model=QALogList)
def list_logs(
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    q: str | None = Query(None, max_length=200),
    db: Session = Depends(get_db),
) -> QALogList:
    stmt = select(QALog)
    count_stmt = select(func.count()).select_from(QALog)
    if q and q.strip():
        like = f"%{q.strip()}%"
        cond = or_(QALog.question.ilike(like), QALog.answer.ilike(like))
        stmt = stmt.where(cond)
        count_stmt = count_stmt.where(cond)

    total = int(db.scalar(count_stmt) or 0)
    items = db.scalars(
        stmt.order_by(QALog.created_at.desc(), QALog.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return QALogList(
        items=[QALogOut.model_validate(item) for item in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{log_id}", response_model=QALogOut)
def get_log(log_id: int, db: Session = Depends(get_db)) -> QALogOut:
    log = db.get(QALog, log_id)
    if log is None:
        raise HTTPException(status_code=404, detail="日志不存在")
    return QALogOut.model_validate(log)


@router.delete("/{log_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_log(log_id: int, db: Session = Depends(get_db)) -> Response:
    log = db.get(QALog, log_id)
    if log is None:
        raise HTTPException(status_code=404, detail="日志不存在")
    db.delete(log)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
