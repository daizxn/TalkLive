"""REST API 端到端测试：知识库导入 → 检索 → 问答 → 日志 → 删除。"""

SAMPLE_DOC = """# 星云智能客服产品手册

## 退款政策
用户购买标准版后 7 天内可以无理由申请退款，退款将在 3 个工作日内原路退回。
企业版退款需要联系客户经理提交书面申请，审核通过后 10 个工作日内到账。

## 服务时间
人工客服工作时间为每天 9:00 到 21:00，节假日照常服务。
在线数字人客服 7×24 小时在线，可以随时咨询产品问题。

## 安装部署
标准版支持公有云 SaaS 部署，开通账号后即可使用。
私有化部署最低需要 8 核 16G 内存的服务器，并预留 200GB 磁盘空间。
"""


def _upload(client, name: str = "handbook.md", content: str = SAMPLE_DOC):
    return client.post(
        "/api/kb/documents",
        files={"file": (name, content.encode("utf-8"), "text/markdown")},
    )


def test_health(client):
    data = client.get("/api/health").json()
    assert data["status"] == "ok"
    assert data["llm"] == "extractive"
    assert data["embedding"].startswith("hashing")
    assert data["tts"] == "placeholder"


def test_full_flow(client):
    # 上传文档并完成切分、向量化
    resp = _upload(client)
    assert resp.status_code == 201, resp.text
    doc = resp.json()
    assert doc["status"] == "ready"
    assert doc["chunk_count"] >= 1
    assert len(doc["chunks"]) == doc["chunk_count"]
    doc_id = doc["id"]

    # 文档列表
    docs = client.get("/api/kb/documents").json()
    assert any(d["id"] == doc_id for d in docs)

    # 相似度检索
    search = client.post("/api/kb/search", json={"query": "退款需要多久到账", "top_k": 3}).json()
    assert search["hits"]
    assert any(
        any(k in h["content"] for k in ("退款", "退回", "到账")) for h in search["hits"]
    )

    # RAG 问答（离线抽取式 LLM）
    ask = client.post(
        "/api/chat/ask",
        json={"question": "标准版退款多久到账？", "session_id": "test-session"},
    )
    assert ask.status_code == 200, ask.text
    answer = ask.json()
    assert answer["answer"]
    assert "退款" in answer["answer"]  # 离线抽取式回答命中了退款相关句子
    assert "[1]" in answer["answer"]
    assert answer["sources"]
    assert answer["sources"][0]["document_title"] == "handbook"
    assert answer["log_id"] > 0

    # 问答日志
    logs = client.get("/api/logs", params={"q": "退款", "page_size": 5}).json()
    assert logs["total"] >= 1
    assert logs["items"][0]["question"] == "标准版退款多久到账？"
    log_id = answer["log_id"]
    detail = client.get(f"/api/logs/{log_id}").json()
    assert detail["sources"]

    # 重复上传相同内容 → 409
    assert _upload(client).status_code == 409

    # 重建索引
    reindexed = client.post(f"/api/kb/documents/{doc_id}/reindex")
    assert reindexed.status_code == 200
    assert reindexed.json()["chunk_count"] == doc["chunk_count"]

    # 删除文档后检索为空
    assert client.delete(f"/api/kb/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/kb/documents/{doc_id}").status_code == 404
    assert client.post("/api/kb/search", json={"query": "退款"}).json()["hits"] == []

    # 删除日志
    assert client.delete(f"/api/logs/{log_id}").status_code == 204
    assert client.get(f"/api/logs/{log_id}").status_code == 404


def test_question_without_knowledge(client):
    resp = client.post("/api/chat/ask", json={"question": "完全没有相关资料的问题 XYZ"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["sources"] == []
    assert "暂未找到" in data["answer"]
    assert client.delete(f"/api/logs/{data['log_id']}").status_code == 204


def test_upload_validation(client):
    bad_ext = client.post(
        "/api/kb/documents", files={"file": ("virus.exe", b"MZ", "application/octet-stream")}
    )
    assert bad_ext.status_code == 415

    empty = client.post("/api/kb/documents", files={"file": ("empty.txt", b"  \n\t ", "text/plain")})
    assert empty.status_code == 422

    blank_question = client.post("/api/chat/ask", json={"question": "   "})
    assert blank_question.status_code == 422
