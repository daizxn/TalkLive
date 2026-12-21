"""BGE-Reranker-v2-m3 精排封装。

- 模型采用进程级懒加载缓存（相同配置只加载一次），首次 ``rerank()`` 时才加载；
- ``rerank_score`` 是交叉编码器输出的原始相关性分值（logit），**仅用于排序，不是概率/置信度**，
  禁止直接当作“可信度百分比”展示或参与业务阈值判断；
- ``rerank()`` 为同步接口：若在 FastAPI ``async def`` 路由中调用，需通过
  ``starlette.concurrency.run_in_threadpool`` 或独立推理服务隔离，避免阻塞事件循环；
- 模型加载或推理异常时平滑降级：返回输入顺序（即 RRF 顺序）切片并记录告警日志。
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import replace
from functools import lru_cache
from typing import Any

from ..config import get_settings
from .schemas import RetrievedDocument

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

_MODEL_LOAD_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str, bool, str], Any] = {}


class RerankerError(RuntimeError):
    pass


def _resolve_device(device: str | None) -> str:
    """解析推理设备：None/auto 自动选择 CUDA/CPU，显式 cuda 不可用时回退 CPU。"""
    value = (device or "auto").strip().lower()
    if value in {"", "auto"}:
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            return "cpu"
    if value.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                return value
        except Exception:  # noqa: BLE001
            pass
        logger.warning("Reranker 配置的设备 %s 不可用（CUDA 未就绪），回退 CPU", device)
        return "cpu"
    return value


def _load_reranker_model(
    model_name: str,
    device: str,
    use_fp16: bool,
    cache_dir: str | None,
) -> Any:
    key = (model_name, device, use_fp16, cache_dir or "")
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    with _MODEL_LOAD_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached

        try:
            from FlagEmbedding import FlagReranker
        except Exception as exc:  # noqa: BLE001
            raise RerankerError(
                "Reranker 依赖 FlagEmbedding 未安装，请执行 `pip install -e \".[bge]\"` 安装后重试"
            ) from exc

        logger.info(
            "加载 Reranker 模型 %s | device=%s fp16=%s cache_dir=%s",
            model_name,
            device,
            use_fp16,
            cache_dir or "default",
        )
        kwargs: dict[str, Any] = {"use_fp16": use_fp16, "devices": device}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        try:
            model = FlagReranker(model_name, **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Reranker 模型加载失败：%s（device=%s）", model_name, device)
            raise RerankerError(f"Reranker 模型加载失败（{model_name}）：{exc}") from exc

        _MODEL_CACHE[key] = model
        logger.info("Reranker 模型加载完成：%s（device=%s）", model_name, device)
        return model


class Reranker:
    """BGE-Reranker-v2-m3 精排器。

    静态配置在 ``__init__`` 固化；运行时参数（query / documents / top_k）在 ``rerank()`` 传入。
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
        use_fp16: bool | None = None,
        cache_dir: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = (model_name or DEFAULT_RERANKER_MODEL).strip()
        self.device = _resolve_device(device)
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(16, int(max_length))
        if use_fp16 is None:
            self.use_fp16 = self.device.startswith("cuda")
        else:
            self.use_fp16 = bool(use_fp16) and self.device.startswith("cuda")
        self.cache_dir = cache_dir or None
        self.name = f"reranker:{self.model_name}"
        self._model = model
        self._infer_lock = threading.Lock()
        self._load_lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    self._model = _load_reranker_model(
                        self.model_name,
                        self.device,
                        self.use_fp16,
                        self.cache_dir,
                    )
        return self._model

    @staticmethod
    def _coerce_scores(raw_scores: Any, expected: int) -> list[float]:
        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()
        if isinstance(raw_scores, (int, float)):
            values = [float(raw_scores)]
        else:
            try:
                values = [float(value) for value in raw_scores]
            except (TypeError, ValueError) as exc:
                raise RerankerError(f"Reranker 返回分数格式异常：{raw_scores!r}") from exc
        if len(values) != expected:
            raise RerankerError(
                f"Reranker 返回分数数量不一致：期望 {expected}，实际 {len(values)}"
            )
        if any(not math.isfinite(value) for value in values):
            raise RerankerError("Reranker 返回了非有限分值（NaN/Inf）")
        return values

    def rerank(
        self,
        query: str,
        documents: list[RetrievedDocument],
        top_k: int | None = None,
    ) -> list[RetrievedDocument]:
        """对候选文档重新打分并按 rerank_score 降序返回新列表。

        - 不修改输入对象与列表（使用 ``dataclasses.replace`` 生成新对象）；
        - ``query`` 或 ``documents`` 为空时直接返回原顺序切片 ``[:top_k]``；
        - 模型加载/推理异常时降级返回原 RRF 顺序切片并记录告警。
        """
        docs = list(documents)
        if top_k is None:
            limit = len(docs)
        else:
            try:
                limit = max(0, int(top_k))
            except (TypeError, ValueError):
                limit = len(docs)
        query_text = (query or "").strip() if isinstance(query, str) else str(query or "").strip()
        if not query_text or not docs:
            return docs[:limit]
        if limit == 0:
            return []

        pairs = [(query_text, doc.content or "") for doc in docs]
        try:
            model = self._get_model()
            with self._infer_lock:
                raw_scores = model.compute_score(
                    pairs,
                    batch_size=self.batch_size,
                    max_length=self.max_length,
                )
            scores = self._coerce_scores(raw_scores, len(docs))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Reranker 精排失败（model=%s，documents=%d），降级返回原顺序：%s",
                self.model_name,
                len(docs),
                exc,
            )
            return docs[:limit]

        reranked = [
            replace(doc, rerank_score=score) for doc, score in zip(docs, scores)
        ]
        reranked.sort(
            key=lambda doc: doc.rerank_score if doc.rerank_score is not None else float("-inf"),
            reverse=True,
        )
        return reranked[:limit]

    def clear_model(self) -> None:
        """丢弃当前实例引用的模型（测试/释放显存用）。"""
        self._model = None


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    cfg = get_settings()
    return Reranker(
        model_name=cfg.reranker_model,
        device=cfg.reranker_device,
        batch_size=cfg.reranker_batch_size,
        max_length=cfg.reranker_max_length,
        use_fp16=cfg.reranker_use_fp16,
        cache_dir=cfg.reranker_cache_dir or None,
    )
