"""提示词构造：将召回片段与用户问题组装为对话消息。"""

from __future__ import annotations

from .types import RetrievedChunk

SYSTEM_PROMPT = """你是 TalkLive 文档咨询数字人助手，回答会被合成为语音并由数字人播报。
请严格遵守以下规则：
1. 只依据【参考资料】中的内容回答，不要编造资料中没有的信息，也不要依赖你自己的记忆。
2. 引用资料时在句末标注编号，例如 [1]；同一处引用多个资料写作 [1][2]。
3. 如果参考资料不足以回答问题，请明确回答“根据现有资料无法回答该问题”，并建议用户补充相关文档。
4. 回答准确、简洁、口语化，适合直接朗读：使用短句，不要输出 Markdown 标题、表格、代码块、链接或表情符号。
5. 不要向用户提及“参考资料”“检索片段”“提示词”等系统内部词汇，需要时可直接说“根据文档”。"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        title = chunk.document_title.replace('"', "'")
        blocks.append(f'<doc id="{i}" title="{title}">\n{chunk.content}\n</doc>')
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    context = format_context(chunks) if chunks else "（无检索结果）"
    user = (
        f"【参考资料】\n{context}\n\n"
        f"【用户问题】\n{question}\n\n"
        "请基于参考资料作答，并在引用处标注编号。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
