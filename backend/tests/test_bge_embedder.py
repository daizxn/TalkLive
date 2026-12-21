"""BGEEmbedder 封装层单元测试（使用假模型，不下载真实权重）。"""

import logging

import numpy as np
import pytest

from app.config import Settings
from app.rag import embeddings
from app.rag.embeddings import BGEEmbedder, EmbeddingError, create_embedder


class FakeBGEModel:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.calls: list[tuple[list[str], dict]] = []

    def encode(self, sentences, **kwargs):
        self.calls.append((list(sentences), kwargs))
        matrix = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for i, text in enumerate(sentences):
            matrix[i, 0] = float(len(text))
            matrix[i, 1] = 1.0
        return {"dense_vecs": matrix}


def test_create_embedder_provider_selection_is_lazy():
    bge = create_embedder(
        Settings(
            embedding_provider="bge",
            embedding_model="BAAI/bge-m3",
            embedding_device="cpu",
            embedding_batch_size=8,
        )
    )
    assert isinstance(bge, BGEEmbedder)
    assert bge.name == "bge:BAAI/bge-m3"
    assert bge.dim == 1024
    assert bge.batch_size == 8
    assert bge.use_fp16 is False
    # 未触发真实模型加载
    assert bge._model is None

    # 默认模型名
    default_bge = create_embedder(Settings(embedding_provider="bge"))
    assert default_bge.name == "bge:BAAI/bge-m3"

    hashing = create_embedder(Settings(embedding_provider="hashing", embedding_dim=512))
    assert hashing.name == "hashing:512"

    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        create_embedder(Settings(embedding_provider="unknown"))


def test_bge_embed_documents_batches_and_normalizes():
    model = FakeBGEModel()
    emb = BGEEmbedder(device="cpu", batch_size=2, model=model)

    texts = ["al", "", "   ", "b" * 10, "c" * 5]
    matrix = emb.embed_documents(texts)

    assert matrix.shape == (5, 1024)
    assert matrix.dtype == np.float32
    assert np.allclose(matrix[1], 0.0)
    assert np.allclose(matrix[2], 0.0)
    norms = np.linalg.norm(matrix[[0, 3, 4]], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # 顺序保持一致：长度越大，第一维分量占比越高
    assert matrix[3, 0] > matrix[4, 0] > matrix[0, 0]
    # 空文本不送入模型，非空共 3 条按 batch_size=2 分为 2 批
    assert [len(batch) for batch, _ in model.calls] == [2, 1]
    kwargs = model.calls[0][1]
    assert kwargs["return_dense"] is True
    assert kwargs["max_length"] == 512
    assert kwargs["batch_size"] == 2


def test_bge_empty_input_and_all_whitespace(caplog):
    model = FakeBGEModel()
    emb = BGEEmbedder(device="cpu", model=model)

    assert emb.embed_documents([]).shape == (0, 1024)
    assert model.calls == []

    with caplog.at_level(logging.WARNING):
        result = emb.embed_documents(["", " \n\t "])
    assert result.shape == (2, 1024)
    assert np.all(result == 0.0)
    assert model.calls == []
    assert "为空" in caplog.text


def test_bge_truncates_long_text(caplog):
    model = FakeBGEModel()
    emb = BGEEmbedder(device="cpu", max_chars=10, model=model)

    with caplog.at_level(logging.WARNING):
        matrix = emb.embed_documents(["x" * 100])

    sent_text = model.calls[0][0][0]
    assert len(sent_text) == 10
    assert "已截断" in caplog.text
    assert matrix.shape == (1, 1024)


def test_bge_wraps_model_errors():
    class BrokenModel:
        def encode(self, sentences, **kwargs):
            raise RuntimeError("cuda out of memory")

    emb = BGEEmbedder(device="cpu", model=BrokenModel())
    with pytest.raises(EmbeddingError, match="cuda out of memory"):
        emb.embed_query("你好")

    class WrongShapeModel:
        def encode(self, sentences, **kwargs):
            return {"dense_vecs": np.ones((len(sentences), 8), dtype=np.float32)}

    emb = BGEEmbedder(device="cpu", model=WrongShapeModel())
    with pytest.raises(EmbeddingError, match="维度异常"):
        emb.embed_documents(["你好"])

    class MissingDenseModel:
        def encode(self, sentences, **kwargs):
            return {"lexical_weights": []}

    emb = BGEEmbedder(device="cpu", model=MissingDenseModel())
    with pytest.raises(EmbeddingError, match="dense_vecs"):
        emb.embed_documents(["你好"])


def test_bge_model_cache_reuses_loaded_instance(monkeypatch):
    created = []

    class StubModel:
        def __init__(self, model_name, **kwargs):
            created.append((model_name, kwargs))

    # 通过 sys.modules 伪装的 FlagEmbedding 模块提供 BGEM3FlagModel
    import sys
    import types

    fake_module = types.ModuleType("FlagEmbedding")
    fake_module.BGEM3FlagModel = StubModel # type: ignore
    monkeypatch.setitem(sys.modules, "FlagEmbedding", fake_module)
    embeddings._MODEL_CACHE.clear()

    emb1 = BGEEmbedder(model_name="stub/model", device="cpu", use_fp16=True)
    emb2 = BGEEmbedder(model_name="stub/model", device="cpu", use_fp16=True)
    m1 = emb1._get_model()
    m2 = emb2._get_model()

    assert m1 is m2
    assert len(created) == 1
    assert created[0][0] == "stub/model"
    # CPU 上强制关闭 fp16
    assert created[0][1]["use_fp16"] is False
    assert created[0][1]["devices"] == "cpu"
    embeddings._MODEL_CACHE.clear()
