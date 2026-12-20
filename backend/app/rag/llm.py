"""大模型适配层：OpenAI 兼容 Chat Completions 与离线抽取式兜底。"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from functools import lru_cache

from ..config import Settings, get_settings


class LLMError(RuntimeError):
    pass


class LLM(ABC):
    name: str

    @abstractmethod
    def generate(self, messages: list[dict[str, str]]) -> str:
        """输入 chat messages，返回助手回答文本。"""


_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;\n])")


def _match_tokens(text: str) -> set[str]:
    text = (text or "").lower()
    tokens = set(re.findall(r"[a-z0-9]{2,}", text))
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
    return tokens


class ExtractiveLLM(LLM):
    """离线兜底：不调用外部模型，从检索片段中挑选与问题最相关的句子拼装回答。

    仅用于无 API Key 时跑通全链路演示，回答质量明显弱于真实大模型。
    """

    name = "extractive"

    def generate(self, messages: list[dict[str, str]]) -> str:
        user = messages[-1]["content"] if messages else ""
        docs = re.findall(r'<doc id="(\d+)"[^>]*>\n?(.*?)\n?</doc>', user, flags=re.S)
        if not docs:
            return "根据现有资料无法回答该问题，请先上传相关文档。"

        question_match = re.search(r"【用户问题】\s*\n(.+?)(?:\n\n|\Z)", user, flags=re.S)
        question = question_match.group(1).strip() if question_match else ""
        q_tokens = _match_tokens(question)

        # 对每个文档中的句子按与问题的字面重合度打分
        candidates: list[tuple[float, int, str]] = []
        for order, (doc_id, body) in enumerate(docs):
            doc_bonus = max(0.0, 0.04 - order * 0.01)
            for raw in _SENTENCE_SPLIT.split(body):
                sentence = " ".join(raw.split())
                if len(sentence) < 6:
                    continue
                s_tokens = _match_tokens(sentence)
                overlap = len(q_tokens & s_tokens) / len(q_tokens) if q_tokens and s_tokens else 0.0
                candidates.append((overlap + doc_bonus, int(doc_id), sentence))
        if not candidates:
            return "根据现有资料无法回答该问题，建议补充相关文档。"

        candidates.sort(key=lambda item: item[0], reverse=True)
        picked: list[tuple[int, str]] = []
        seen: set[str] = set()
        for _, doc_id, sentence in candidates:
            if sentence in seen:
                continue
            seen.add(sentence)
            if len(sentence) > 90:
                sentence = sentence[:90].rstrip() + "……"
            if sentence[-1] not in "。！？!?；;.…":
                sentence += "。"
            picked.append((doc_id, sentence))
            if len(picked) >= 2:
                break

        return "根据知识库中的文档资料：" + "".join(f"{s} [{doc_id}]" for doc_id, s in picked)


class OpenAICompatLLM(LLM):
    """兼容 OpenAI /chat/completions 协议（DeepSeek、Qwen、Moonshot、Ollama 等）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        timeout_s: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.name = model

    def generate(self, messages: list[dict[str, str]]) -> str:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"大模型接口调用失败：{exc}") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMError("大模型返回了空回答")
        return content.strip()


def create_llm(cfg: Settings | None = None) -> LLM:
    cfg = cfg or get_settings()
    if cfg.llm_provider == "openai":
        return OpenAICompatLLM(
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key,
            model=cfg.llm_model,
            temperature=cfg.llm_temperature,
            max_tokens=cfg.llm_max_tokens,
            timeout_s=cfg.llm_timeout_s,
        )
    return ExtractiveLLM()


@lru_cache(maxsize=1)
def get_llm() -> LLM:
    return create_llm()
