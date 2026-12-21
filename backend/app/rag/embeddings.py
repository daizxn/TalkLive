"""文本向量化：本地 BGE-M3（默认）、离线哈希向量与 OpenAI 兼容 Embedding 接口。

统一对外接口（Embedder）：
- ``embed_documents(texts) -> (n, dim) float32``，默认 L2 归一化，可直接用点积计算余弦相似度；
- ``embed_query(text) -> (dim,) float32``；
- ``name``：后端标识（会写入文档记录/健康检查），``dim``：向量维度。

BGE-M3 模型采用进程内懒加载单例：首次向量化时加载一次并在后续请求复用，
``FlagEmbedding`` 采用延迟导入，未安装时不影响 hashing 离线模式，但会在使用 bge 时给出明确错误。
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import unicodedata
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any

import numpy as np

from ..config import Settings, get_settings

logger = logging.getLogger(__name__)

BGE_DEFAULT_MODEL = "BAAI/bge-m3"
BGE_M3_DIM = 1024
_BGE_PROVIDERS = {"bge", "bge-m3", "bge_m3"}


class EmbeddingError(RuntimeError):
    pass


def _finalize_vectors(matrix: np.ndarray, normalize: bool) -> np.ndarray:
    """校验并规范化向量矩阵：转 float32、检查有限值、按需 L2 归一化。"""
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.size and not np.all(np.isfinite(matrix)):
        raise EmbeddingError("向量包含 NaN/Inf")
    if not normalize:
        return matrix
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return (matrix / safe).astype(np.float32)


class Embedder(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """返回 (n, dim) 的 float32 向量矩阵（默认 L2 归一化）。"""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


# ---------------------------------------------------------------------------
# 离线哈希向量：基于词 / 字 n-gram 的 feature hashing，无外部依赖，适用演示与离线运行
# ---------------------------------------------------------------------------
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 1024):
        if dim < 64:
            dim = 64
        self.dim = dim
        self.name = f"hashing:{dim}"

    @staticmethod
    def _tokens(text: str) -> list[tuple[str, float]]:
        text = unicodedata.normalize("NFKC", text or "").lower()
        tokens: list[tuple[str, float]] = []

        for word in _WORD_RE.findall(text):
            tokens.append((f"w:{word}", 1.0))
            if len(word) > 3:
                for i in range(len(word) - 2):
                    tokens.append((f"c:{word[i:i + 3]}", 0.35))

        for run in _CJK_RE.findall(text):
            for ch in run:
                tokens.append((f"u:{ch}", 0.6))
            for i in range(len(run) - 1):
                tokens.append((f"b:{run[i:i + 2]}", 1.4))
            for i in range(len(run) - 2):
                tokens.append((f"t:{run[i:i + 3]}", 1.0))
        return tokens

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token, weight in self._tokens(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._embed_one(t) for t in texts]).astype(np.float32)


# ---------------------------------------------------------------------------
# BGE-M3 本地模型（FlagEmbedding 懒加载 + 进程级模型缓存）
# ---------------------------------------------------------------------------
def _resolve_device(device: str) -> str:
    """解析推理设备：auto 自动选择 CUDA/CPU，显式 cuda 不可用时回退 CPU。"""
    device = (device or "auto").strip().lower()
    if device in {"", "auto"}:
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            return "cpu"
    if device.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                return device
        except Exception:  # noqa: BLE001
            pass
        logger.warning("配置的推理设备 %s 不可用（CUDA 未就绪），回退 CPU", device)
        return "cpu"
    return device


_MODEL_LOAD_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str, bool, bool, str], Any] = {}


def _load_bge_model(
    model_name: str,
    device: str,
    use_fp16: bool,
    normalize: bool,
    cache_dir: str | None,
) -> Any:
    """按配置加载并缓存 BGE 模型，同一进程内相同配置只加载一次。"""
    key = (model_name, device, use_fp16, normalize, cache_dir or "")
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    with _MODEL_LOAD_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached

        try:
            from FlagEmbedding import BGEM3FlagModel
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(
                "BGE 模型依赖 FlagEmbedding 未安装，请执行 `pip install -e \".[bge]\"` 安装后重试"
            ) from exc

        logger.info(
            "加载 BGE 模型 %s | device=%s fp16=%s normalize=%s cache_dir=%s",
            model_name,
            device,
            use_fp16,
            normalize,
            cache_dir or "default",
        )
        kwargs: dict[str, Any] = {
            "normalize_embeddings": normalize,
            "use_fp16": use_fp16,
            "devices": device,
        }
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        try:
            model = BGEM3FlagModel(model_name, **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.exception("BGE 模型加载失败：%s（device=%s）", model_name, device)
            raise EmbeddingError(f"BGE 模型加载失败（{model_name}）：{exc}") from exc

        _MODEL_CACHE[key] = model
        logger.info("BGE 模型加载完成：%s（device=%s）", model_name, device)
        return model


class BGEEmbedder(Embedder):
    """基于 BGE-M3 的语义向量化，支持批量、截断、归一化与异常兜底。"""

    def __init__(
        self,
        model_name: str = BGE_DEFAULT_MODEL,
        device: str = "auto",
        batch_size: int = 16,
        max_length: int = 512,
        max_chars: int = 4096,
        normalize: bool = True,
        use_fp16: bool = True,
        cache_dir: str | None = None,
        dim: int = BGE_M3_DIM,
        model: Any | None = None,
    ):
        self.model_name = (model_name or BGE_DEFAULT_MODEL).strip()
        self.device = _resolve_device(device)
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(16, int(max_length))
        self.max_chars = max(1, int(max_chars)) if max_chars else 0
        self.normalize = bool(normalize)
        # fp16 仅在 CUDA 上启用，CPU 推理强制关闭避免报错
        self.use_fp16 = bool(use_fp16) and self.device.startswith("cuda")
        self.cache_dir = cache_dir or None
        self.dim = int(dim)
        self.name = f"bge:{self.model_name}"
        self._model = model
        self._encode_lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = _load_bge_model(
                self.model_name,
                self.device,
                self.use_fp16,
                self.normalize,
                self.cache_dir,
            )
        return self._model

    def _prepare_texts(self, texts: list[str]) -> list[str]:
        cleaned: list[str] = []
        empty_count = 0
        truncated = 0
        for text in texts:
            if text is None:
                text = ""
            elif not isinstance(text, str):
                text = str(text)
            text = text.replace("\x00", " ").strip()
            if not text:
                empty_count += 1
                cleaned.append("")
                continue
            if self.max_chars and len(text) > self.max_chars:
                truncated += 1
                text = text[: self.max_chars]
            cleaned.append(text)

        if empty_count:
            logger.warning(
                "BGE 向量化：%d/%d 条文本为空，对应位置输出零向量",
                empty_count,
                len(texts),
            )
        if truncated:
            logger.warning(
                "BGE 向量化：%d 条文本超过 %d 字符，已截断（token 上限 %d 由 tokenizer 再截断）",
                truncated,
                self.max_chars,
                self.max_length,
            )
        return cleaned

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        try:
            with self._encode_lock:
                output = model.encode(
                    texts,
                    batch_size=self.batch_size,
                    max_length=self.max_length,
                    return_dense=True,
                    return_sparse=False,
                    return_colbert_vecs=False,
                )
            dense = output.get("dense_vecs") if isinstance(output, dict) else None
            if dense is None:
                raise EmbeddingError("BGE 模型未返回 dense_vecs")
            matrix = np.asarray(dense, dtype=np.float32)
            if matrix.ndim == 1:
                matrix = matrix.reshape(1, -1)
            if matrix.ndim != 2 or matrix.shape[0] != len(texts):
                raise EmbeddingError(
                    f"BGE 返回向量形状异常：{matrix.shape}，输入 {len(texts)} 条"
                )
            if matrix.shape[1] != self.dim:
                raise EmbeddingError(
                    f"BGE 返回向量维度异常：期望 {self.dim}，实际 {matrix.shape[1]}"
                )
            return _finalize_vectors(matrix, self.normalize)
        except EmbeddingError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("BGE 推理失败（model=%s，batch=%d）", self.model_name, len(texts))
            raise EmbeddingError(f"BGE 向量化失败：{exc}") from exc

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)

        cleaned = self._prepare_texts(items)
        result = np.zeros((len(cleaned), self.dim), dtype=np.float32)
        non_empty_idx = [i for i, text in enumerate(cleaned) if text]
        if not non_empty_idx:
            return result

        for start in range(0, len(non_empty_idx), self.batch_size):
            batch_idx = non_empty_idx[start : start + self.batch_size]
            vectors = self._encode_batch([cleaned[i] for i in batch_idx])
            for i, vector in zip(batch_idx, vectors):
                result[i] = vector
        return result


# ---------------------------------------------------------------------------
# OpenAI 兼容 Embeddings（OpenAI / Qwen / 智谱 / Ollama 等）
# ---------------------------------------------------------------------------
class OpenAICompatEmbedder(Embedder):
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        dim: int = 1024,
        timeout_s: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim  # 首次调用后按实际返回维度校正
        self.timeout_s = timeout_s
        self.name = f"openai:{model}"

    def _request(self, inputs: list[str]) -> np.ndarray:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model, "input": inputs},
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"Embedding 接口调用失败：{exc}") from exc

        items = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
        if len(items) != len(inputs):
            raise EmbeddingError("Embedding 接口返回数量与输入不一致")
        matrix: np.ndarray = np.asarray([item["embedding"] for item in items], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] == 0:
            raise EmbeddingError("Embedding 接口返回格式异常")
        self.dim = int(matrix.shape[1])
        return _finalize_vectors(matrix, True)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # 分批请求，避免单次请求体过大
        batch_size = 32
        batches = [self._request(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
        return np.vstack(batches).astype(np.float32)


def create_embedder(cfg: Settings | None = None) -> Embedder:
    cfg = cfg or get_settings()
    provider = (cfg.embedding_provider or "").strip().lower()

    if provider in _BGE_PROVIDERS:
        return BGEEmbedder(
            model_name=cfg.embedding_model or BGE_DEFAULT_MODEL,
            device=cfg.embedding_device,
            batch_size=cfg.embedding_batch_size,
            max_length=cfg.embedding_max_length,
            max_chars=cfg.embedding_max_chars,
            normalize=cfg.embedding_normalize,
            use_fp16=cfg.embedding_use_fp16,
            cache_dir=cfg.embedding_cache_dir or None,
        )
    if provider == "openai":
        return OpenAICompatEmbedder(
            base_url=cfg.embedding_base_url,
            api_key=cfg.embedding_api_key,
            model=cfg.embedding_model or "text-embedding-3-small",
            dim=cfg.embedding_dim,
            timeout_s=cfg.embedding_timeout_s,
        )
    if provider in {"hashing", "hash"}:
        return HashingEmbedder(dim=cfg.embedding_dim)

    raise ValueError(
        f"未知的 EMBEDDING_PROVIDER：{cfg.embedding_provider!r}（可选：bge / hashing / openai）"
    )


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    embedder = create_embedder()
    logger.info("Embedding 后端已初始化：%s（dim=%d）", embedder.name, embedder.dim)
    return embedder
