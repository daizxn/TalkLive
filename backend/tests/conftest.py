"""测试引导：必须在导入 app 之前设置环境变量，使用独立的临时数据目录。"""

import os
import tempfile

os.environ["TALKLIVE_DATA_DIR"] = tempfile.mkdtemp(prefix="talklive-test-")
os.environ["LLM_PROVIDER"] = "extractive"
os.environ["EMBEDDING_PROVIDER"] = "hashing"
os.environ["EMBEDDING_DIM"] = "512"
os.environ["TTS_PROVIDER"] = "placeholder"
os.environ["RERANKER_ENABLED"] = "false"  # 单元测试不加载真实重排模型，真实模型由 scripts/verify_retrieval.py 验证
os.environ["CHUNK_SIZE"] = "200"
os.environ["CHUNK_OVERLAP"] = "40"

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c
