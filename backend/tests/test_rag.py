"""RAG 核心组件单元测试：切分、向量化、向量检索、提示词。"""

import numpy as np

from app.rag.embeddings import HashingEmbedder
from app.rag.prompt import build_messages
from app.rag.splitter import split_text
from app.rag.types import RetrievedChunk
from app.rag.vector_store import VectorStore


def test_split_text_prefers_natural_boundaries():
    text = "第一段内容说明。" * 30 + "\n\n" + "第二段内容补充！" * 30
    chunks = split_text(text, chunk_size=120, overlap=30)
    assert len(chunks) > 2
    assert all(c.char_count <= 120 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # 相邻片段存在重叠上下文
    assert any(chunks[i].content[-8:] in chunks[i + 1].content for i in range(len(chunks) - 1))


def test_split_text_empty_and_hard_cut():
    assert split_text("   \n\t ") == []
    chunks = split_text("啊" * 250, chunk_size=100, overlap=20)
    assert len(chunks) >= 3
    assert all(c.char_count <= 100 for c in chunks)


def test_hashing_embedder_similarity():
    emb = HashingEmbedder(dim=512)
    docs = emb.embed_documents(
        ["数字人唇形同步与TTS语音合成", "今天天气不错适合出游", "WebRTC 低延迟推流和字幕同步"]
    )
    assert docs.shape == (3, 512)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)

    q = emb.embed_query("数字人 TTS 语音合成唇形")
    scores = docs @ q
    assert int(np.argmax(scores)) == 0


def test_vector_store_search_and_remove(tmp_path):
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="rag_vectors")
    store.add(
        [
            (1, 10, np.array([1.0, 0.0, 0.0, 0.0])),
            (2, 10, np.array([0.0, 1.0, 0.0, 0.0])),
            (3, 11, np.array([0.9, 0.1, 0.0, 0.0])),
        ]
    )
    hits = store.search(np.array([1.0, 0.0, 0.0, 0.0]), top_k=2)
    assert [cid for cid, _ in hits] == [1, 3]

    store.remove_document(10)
    hits = store.search(np.array([0.0, 1.0, 0.0, 0.0]), top_k=5)
    assert [cid for cid, _ in hits] == [3]

    # 维度不匹配时安全返回空
    assert store.search(np.array([1.0, 0.0, 0.0]), top_k=5) == []


def test_prompt_contains_context_and_question():
    chunks = [RetrievedChunk(1, 2, "产品手册", 0, "退款将在 3 个工作日内原路退回。", 0.91)]
    messages = build_messages("退款多久到账？", chunks)
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "退款将在 3 个工作日内原路退回。" in messages[1]["content"]
    assert "退款多久到账？" in messages[1]["content"]
    assert 'id="1"' in messages[1]["content"]
