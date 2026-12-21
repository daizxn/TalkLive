"""应用配置：全部可通过环境变量或 backend/.env 覆盖。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _int(name: str, default: int) -> int:
    try:
        return int(_str(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_str(name, str(default)))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    return _str(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = "TalkLive"
    data_dir: Path = BASE_DIR / "data"
    cors_origins: str = "*"

    # ---- 文档切分 ----
    chunk_size: int = 500
    chunk_overlap: int = 80
    max_upload_mb: int = 20

    # ---- 检索（Top-K 与阈值配置化）----
    top_k: int = 5  # 兼容旧配置的默认返回条数；第三阶段最终条数使用 rerank_top_k
    # Dense 余弦相似度阈值（cosine: score = 1 - distance），仅作用于 Dense 召回阶段（RRF 之前）
    min_score: float = 0.0
    dense_top_k: int = 20
    bm25_top_k: int = 20
    fusion_top_k: int = 20
    rerank_top_k: int = 5
    rrf_k: int = 60

    # ---- Reranker（本地 BGE-Reranker-v2-m3 精排）----
    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "auto"  # auto / cpu / cuda / cuda:0
    reranker_batch_size: int = 16
    reranker_max_length: int = 512
    reranker_use_fp16: bool = True  # 仅 CUDA 生效，CPU 自动关闭
    reranker_cache_dir: str = ""  # 模型缓存目录，留空使用 HF 默认缓存

    # ---- 向量存储（Chroma 持久化）----
    # 留空时使用 data_dir / "chroma"
    chroma_persist_dir: str = ""
    chroma_collection: str = "talklive_chunks"
    chroma_distance: str = "cosine"  # cosine / l2 / ip

    # ---- 向量化（bge 本地 BGE-M3 / hashing 离线哈希 / openai 兼容接口）----
    embedding_provider: str = "bge"
    embedding_dim: int = 1024
    # 模型名；留空时 bge 默认 BAAI/bge-m3，openai 默认 text-embedding-3-small
    embedding_model: str = ""
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""
    embedding_timeout_s: float = 30.0
    # ---- BGE-M3 本地推理参数 ----
    embedding_device: str = "auto"  # auto / cpu / cuda / cuda:0
    embedding_batch_size: int = 16
    embedding_max_length: int = 512  # token 上限，超出由 tokenizer 截断
    embedding_max_chars: int = 4096  # 字符上限，超出先截断并记录日志
    embedding_normalize: bool = True  # 输出 L2 归一化，供余弦相似度点积使用
    embedding_use_fp16: bool = True  # 仅 CUDA 生效，CPU 自动关闭
    embedding_cache_dir: str = ""  # 模型缓存目录，留空使用 HF 默认缓存

    # ---- 大模型（extractive 离线兜底 / openai 兼容接口）----
    llm_provider: str = "extractive"
    llm_model: str = "deepseek-chat"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_temperature: float = 0.3
    llm_max_tokens: int = 1024
    llm_timeout_s: float = 60.0

    # ---- 语音合成（placeholder 离线占位 / edge / openai 兼容接口）----
    tts_provider: str = "placeholder"
    tts_voice: str = "zh-CN-XiaoxiaoNeural"
    tts_rate: str = "+0%"
    tts_model: str = "tts-1"
    tts_base_url: str = "https://api.openai.com/v1"
    tts_api_key: str = ""
    tts_timeout_s: float = 30.0

    # ---- 数字人渲染与 WebRTC ----
    avatar_width: int = 640
    avatar_height: int = 480
    avatar_fps: int = 25

    @property
    def db_path(self) -> Path:
        return self.data_dir / "talklive.db"

    @property
    def chroma_path(self) -> Path:
        raw = self.chroma_persist_dir.strip()
        return Path(raw).expanduser() if raw else self.data_dir / "chroma"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()] or ["*"]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        data_dir=Path(_str("TALKLIVE_DATA_DIR", str(BASE_DIR / "data"))),
        cors_origins=_str("CORS_ORIGINS", "*"),
        chunk_size=max(_int("CHUNK_SIZE", 500), 50),
        chunk_overlap=max(_int("CHUNK_OVERLAP", 80), 0),
        max_upload_mb=_int("MAX_UPLOAD_MB", 20),
        top_k=max(_int("RETRIEVAL_TOP_K", 5), 1),
        min_score=_float("RETRIEVAL_MIN_SCORE", 0.0),
        dense_top_k=max(_int("RETRIEVAL_DENSE_TOP_K", _int("DENSE_TOP_K", 20)), 1),
        bm25_top_k=max(_int("RETRIEVAL_BM25_TOP_K", _int("BM25_TOP_K", 20)), 1),
        fusion_top_k=max(_int("RETRIEVAL_FUSION_TOP_K", _int("FUSION_TOP_K", 20)), 1),
        rerank_top_k=max(_int("RETRIEVAL_RERANK_TOP_K", _int("RERANK_TOP_K", 5)), 1),
        rrf_k=max(_int("RRF_K", 60), 1),
        reranker_enabled=_bool("RERANKER_ENABLED", True),
        reranker_model=_str("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
        reranker_device=_str("RERANKER_DEVICE", "auto").lower(),
        reranker_batch_size=max(_int("RERANKER_BATCH_SIZE", 16), 1),
        reranker_max_length=max(_int("RERANKER_MAX_LENGTH", 512), 16),
        reranker_use_fp16=_bool("RERANKER_USE_FP16", True),
        reranker_cache_dir=_str("RERANKER_CACHE_DIR", ""),
        chroma_persist_dir=_str("CHROMA_PERSIST_DIR", ""),
        chroma_collection=_str("CHROMA_COLLECTION_NAME", "talklive_chunks"),
        chroma_distance=_str("CHROMA_DISTANCE", "cosine").lower(),
        embedding_provider=_str("EMBEDDING_PROVIDER", "bge").lower(),
        embedding_dim=_int("EMBEDDING_DIM", 1024),
        embedding_model=_str("EMBEDDING_MODEL", ""),
        embedding_base_url=_str("EMBEDDING_BASE_URL", "https://api.openai.com/v1"),
        embedding_api_key=_str("EMBEDDING_API_KEY", ""),
        embedding_timeout_s=_float("EMBEDDING_TIMEOUT_S", 30.0),
        embedding_device=_str("EMBEDDING_DEVICE", "auto").lower(),
        embedding_batch_size=max(_int("EMBEDDING_BATCH_SIZE", 16), 1),
        embedding_max_length=max(_int("EMBEDDING_MAX_LENGTH", 512), 16),
        embedding_max_chars=max(_int("EMBEDDING_MAX_CHARS", 4096), 16),
        embedding_normalize=_bool("EMBEDDING_NORMALIZE", True),
        embedding_use_fp16=_bool("EMBEDDING_USE_FP16", True),
        embedding_cache_dir=_str("EMBEDDING_CACHE_DIR", ""),
        llm_provider=_str("LLM_PROVIDER", "extractive").lower(),
        llm_model=_str("LLM_MODEL", "deepseek-chat"),
        llm_base_url=_str("LLM_BASE_URL", "https://api.deepseek.com/v1"),
        llm_api_key=_str("LLM_API_KEY", ""),
        llm_temperature=_float("LLM_TEMPERATURE", 0.3),
        llm_max_tokens=_int("LLM_MAX_TOKENS", 1024),
        llm_timeout_s=_float("LLM_TIMEOUT_S", 60.0),
        tts_provider=_str("TTS_PROVIDER", "placeholder").lower(),
        tts_voice=_str("TTS_VOICE", "zh-CN-XiaoxiaoNeural"),
        tts_rate=_str("TTS_RATE", "+0%"),
        tts_model=_str("TTS_MODEL", "tts-1"),
        tts_base_url=_str("TTS_BASE_URL", "https://api.openai.com/v1"),
        tts_api_key=_str("TTS_API_KEY", ""),
        tts_timeout_s=_float("TTS_TIMEOUT_S", 30.0),
        avatar_width=_int("AVATAR_WIDTH", 640),
        avatar_height=_int("AVATAR_HEIGHT", 480),
        avatar_fps=_int("AVATAR_FPS", 25),
    )


settings = get_settings()
