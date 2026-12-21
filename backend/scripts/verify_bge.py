"""BGE-M3 语义向量最小验证脚本：对比语义相近 / 无关句子的余弦相似度。

用法：
    cd backend && .venv/bin/python scripts/verify_bge.py
    # 指定模型或设备（默认读取 EMBEDDING_* 配置，默认 BAAI/bge-m3 + auto 设备）
    EMBEDDING_DEVICE=cpu .venv/bin/python scripts/verify_bge.py
    # 指定缓存目录
    EMBEDDING_CACHE_DIR=~/.cache/huggingface .venv/bin/python scripts/verify_bge.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.rag.embeddings import BGEEmbedder, HashingEmbedder  # noqa: E402

# (锚点句, 语义相近句, 无关句)
PAIRS = [
    (
        "如何申请退款？",
        "标准版购买后七天内可以无理由退款的流程是什么？",
        "今天天气晴朗，适合去公园散步。",
    ),
    (
        "数字人通过语音合成和唇形同步进行实时播报",
        "TTS 生成的语音驱动数字人口型动画",
        "股票市场今日收盘上涨百分之二。",
    ),
    (
        "How do I reset my account password?",
        "I forgot my login credentials and need to recover access.",
        "The quick brown fox jumps over the lazy dog.",
    ),
]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> int:
    cfg = get_settings()
    embedder = BGEEmbedder(
        model_name=cfg.embedding_model or "BAAI/bge-m3",
        device=cfg.embedding_device,
        batch_size=cfg.embedding_batch_size,
        max_length=cfg.embedding_max_length,
        max_chars=cfg.embedding_max_chars,
        normalize=cfg.embedding_normalize,
        use_fp16=cfg.embedding_use_fp16,
        cache_dir=cfg.embedding_cache_dir or None,
    )
    hashing = HashingEmbedder(dim=1024)

    sent_anchors = [p[0] for p in PAIRS]
    sent_related = [p[1] for p in PAIRS]
    sent_unrelated = [p[2] for p in PAIRS]

    anchors = embedder.embed_documents(sent_anchors)
    related = embedder.embed_documents(sent_related)
    unrelated = embedder.embed_documents(sent_unrelated)
    for matrix in (anchors, related, unrelated):
        assert matrix.shape == (len(PAIRS), 1024), matrix.shape
        assert matrix.dtype == np.float32
        assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4)

    h_anchors = hashing.embed_documents(sent_anchors)
    h_related = hashing.embed_documents(sent_related)
    h_unrelated = hashing.embed_documents(sent_unrelated)

    print(f"Embedder: {embedder.name} | device={embedder.device} fp16={embedder.use_fp16}")
    header = f"{'#':>2}  {'bge_rel':>8} {'bge_irr':>8} | {'hash_rel':>8} {'hash_irr':>8}"
    print(header)
    print("-" * len(header))
    failed = False
    for i in range(len(PAIRS)):
        bge_rel = _cos(anchors[i], related[i])
        bge_irr = _cos(anchors[i], unrelated[i])
        h_rel = _cos(h_anchors[i], h_related[i])
        h_irr = _cos(h_anchors[i], h_unrelated[i])
        print(f"{i + 1:>2}  {bge_rel:>8.4f} {bge_irr:>8.4f} | {h_rel:>8.4f} {h_irr:>8.4f}")
        if not (bge_rel > bge_irr + 0.1 and bge_rel > 0.5):
            failed = True

    # 交叉验证：单条问题向量与批量结果语义一致（fp16 下批量/单条存在 ~1e-4 数值差异）
    q = embedder.embed_query(PAIRS[0][0])
    assert q.shape == (1024,)
    assert _cos(q, anchors[0]) > 0.9999, "embed_query 与 embed_documents 结果不一致"

    if failed:
        print("FAIL: BGE 相似度区分度不足", file=sys.stderr)
        return 1
    print("PASS: BGE-M3 语义相近句子相似度显著高于无关句子")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
