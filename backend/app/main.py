"""TalkLive 后端入口。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .api import chat, kb, logs, rtc
from .config import BASE_DIR, get_settings
from .db import SessionLocal, get_db, init_db
from .models import Document
from .rag.embeddings import get_embedder
from .rag.llm import get_llm
from .services.ingest import load_index_from_db
from .speech.tts import get_tts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("talklive")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    with SessionLocal() as db:
        load_index_from_db(db)
    cfg = get_settings()
    logger.info(
        "TalkLive 启动完成 | embedding=%s llm=%s tts=%s rtc=%s",
        get_embedder().name,
        get_llm().name,
        get_tts().name,
        rtc.rtc_available(),
    )
    yield


settings = get_settings()
app = FastAPI(title="TalkLive API", description="基于 RAG 的网页端数字人文档咨询系统", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(kb.router)
app.include_router(chat.router)
app.include_router(logs.router)
app.include_router(rtc.router)


@app.get("/api/health", tags=["system"])
def health(db: Session = Depends(get_db)) -> dict:
    return {
        "status": "ok",
        "app": settings.app_name,
        "llm": get_llm().name,
        "embedding": get_embedder().name,
        "tts": get_tts().name,
        "rtc": rtc.rtc_available(),
        "documents": int(db.scalar(select(func.count()).select_from(Document)) or 0),
    }


# 生产模式下若已构建前端（frontend/dist），由后端一并托管静态资源
_dist_dir = BASE_DIR.parent / "frontend" / "dist"
if _dist_dir.is_dir():  # pragma: no cover - 部署相关
    app.mount("/", StaticFiles(directory=str(_dist_dir), html=True), name="web")
