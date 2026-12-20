"""文本向量化：离线哈希向量（默认）与 OpenAI 兼容 Embedding 接口。"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np

from ..config import Settings, get_settings


class EmbeddingError(RuntimeError):
    pass


class Embedder(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """返回 (n, dim) 的 float32 L2 归一化矩阵。"""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


# ---------------------------------------------------------------------------
# 离线哈希向量：基于词 / 字 n-gram 的 feature hashing，无外部依赖，适合演示与离线运行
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
        matrix = np.asarray([item["embedding"] for item in items], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] == 0:
            raise EmbeddingError("Embedding 接口返回格式异常")
        self.dim = int(matrix.shape[1])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # 分批请求，避免单次请求体过大
        batch_size = 32
        batches = [self._request(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
        return np.vstack(batches).astype(np.float32)


def create_embedder(cfg: Settings | None = None) -> Embedder:
    cfg = cfg or get_settings()
    provider = cfg.embedding_provider.lower()
    if provider == "openai":
        return OpenAICompatEmbedder(
            base_url=cfg.embedding_base_url,
            api_key=cfg.embedding_api_key,
            model=cfg.embedding_model,
            dim=cfg.embedding_dim,
            timeout_s=cfg.embedding_timeout_s,
        )
    return HashingEmbedder(dim=cfg.embedding_dim)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return create_embedder()
