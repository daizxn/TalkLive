"""TTS 适配层：placeholder（离线占位）/ edge-tts / OpenAI 兼容语音接口。"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..config import Settings, get_settings
from .audio_utils import TARGET_SAMPLE_RATE, decode_audio_to_pcm16, pcm_duration_ms
from .subtitles import SubtitleSegment, build_timeline, estimate_weight, split_subtitle_segments


class TTSException(RuntimeError):
    pass


@dataclass
class AudioClip:
    """一次语音播报的完整结果：音频 + 字幕时间轴。"""

    pcm: np.ndarray  # int16，单声道，sample_rate
    sample_rate: int
    duration_ms: int
    segments: list[SubtitleSegment] = field(default_factory=list)
    provider: str = "placeholder"
    voice: str = "placeholder"
    text: str = ""


class TTSProvider(ABC):
    name: str

    @abstractmethod
    async def synthesize(self, text: str) -> AudioClip:
        """把文本合成为音频与字幕时间轴。"""


def _placeholder_pcm(weight: float, seg_ms: int, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """生成类似音节起伏的占位音，用于离线演示唇形/字幕/打断链路。"""
    n = int(seg_ms * sample_rate / 1000)
    if n <= 0:
        return np.zeros(0, dtype=np.int16)
    t = np.arange(n, dtype=np.float32) / sample_rate
    duration_s = n / sample_rate
    syllables = max(1, int(round(weight)))
    syl_rate = syllables / max(duration_s, 0.05)

    pulse = np.clip(np.sin(2 * np.pi * syl_rate * t), 0.0, None)
    env = 0.16 + 0.84 * (pulse ** 1.5)

    fade = min(n // 2, int(sample_rate * 0.015))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[:fade] *= ramp
        env[-fade:] *= ramp[::-1]

    carrier = 0.30 * np.sin(2 * np.pi * 185.0 * t) + 0.10 * np.sin(2 * np.pi * 370.0 * t)
    wave = carrier * env
    return np.clip(wave * 32767.0, -32768, 32767).astype(np.int16)


class PlaceholderTTS(TTSProvider):
    """离线占位 TTS：不依赖网络，按字数估算时长并生成音节化提示音。"""

    name = "placeholder"

    async def synthesize(self, text: str) -> AudioClip:
        text = " ".join((text or "").split())
        if not text:
            raise TTSException("待合成文本为空")
        segments = split_subtitle_segments(text)
        if not segments:
            raise TTSException("待合成文本为空")

        durations = [max(420, int(round(estimate_weight(s) * 190))) for s in segments]
        total_ms = sum(durations)
        timeline = build_timeline(segments, total_ms)

        parts: list[np.ndarray] = []
        for seg in timeline:
            seg_ms = max(seg.end_ms - seg.start_ms, 10)
            parts.append(_placeholder_pcm(estimate_weight(seg.text), seg_ms))
        pcm = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)
        duration_ms = pcm_duration_ms(pcm, TARGET_SAMPLE_RATE)
        if timeline:
            timeline[-1].end_ms = duration_ms
        return AudioClip(
            pcm=pcm,
            sample_rate=TARGET_SAMPLE_RATE,
            duration_ms=duration_ms,
            segments=timeline,
            provider=self.name,
            voice="placeholder",
            text=text,
        )


class EdgeTTS(TTSProvider):
    """微软 Edge 在线语音（edge-tts），免费、音质好，需要联网。"""

    name = "edge"

    def __init__(self, voice: str = "zh-CN-XiaoxiaoNeural", rate: str = "+0%"):
        self.voice = voice
        self.rate = rate

    async def synthesize(self, text: str) -> AudioClip:
        text = " ".join((text or "").split())
        if not text:
            raise TTSException("待合成文本为空")
        try:
            import edge_tts
        except ImportError as exc:  # pragma: no cover
            raise TTSException("使用 edge-tts 需要安装 edge-tts 包") from exc

        communicate = edge_tts.Communicate(text, self.voice, rate=self.rate)
        audio = bytearray()
        try:
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    audio.extend(chunk["data"])
        except Exception as exc:  # noqa: BLE001
            raise TTSException(f"edge-tts 合成失败：{exc}") from exc
        if not audio:
            raise TTSException("edge-tts 未返回音频数据")

        pcm = await asyncio.to_thread(decode_audio_to_pcm16, bytes(audio), TARGET_SAMPLE_RATE)
        if len(pcm) == 0:
            raise TTSException("edge-tts 音频解码为空")
        duration_ms = pcm_duration_ms(pcm, TARGET_SAMPLE_RATE)
        timeline = build_timeline(split_subtitle_segments(text), duration_ms)
        return AudioClip(
            pcm=pcm,
            sample_rate=TARGET_SAMPLE_RATE,
            duration_ms=duration_ms,
            segments=timeline,
            provider=self.name,
            voice=self.voice,
            text=text,
        )


class OpenAICompatTTS(TTSProvider):
    """OpenAI 兼容的 /audio/speech 接口（OpenAI、硅基流动等）。"""

    name = "openai"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "tts-1",
        voice: str = "alloy",
        timeout_s: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.timeout_s = timeout_s

    async def synthesize(self, text: str) -> AudioClip:
        import httpx

        text = " ".join((text or "").split())
        if not text:
            raise TTSException("待合成文本为空")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "voice": self.voice,
            "input": text,
            "response_format": "mp3",
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(f"{self.base_url}/audio/speech", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.content
        except Exception as exc:  # noqa: BLE001
            raise TTSException(f"TTS 接口调用失败：{exc}") from exc

        pcm = await asyncio.to_thread(decode_audio_to_pcm16, data, TARGET_SAMPLE_RATE)
        if len(pcm) == 0:
            raise TTSException("TTS 接口返回的音频为空")
        duration_ms = pcm_duration_ms(pcm, TARGET_SAMPLE_RATE)
        timeline = build_timeline(split_subtitle_segments(text), duration_ms)
        return AudioClip(
            pcm=pcm,
            sample_rate=TARGET_SAMPLE_RATE,
            duration_ms=duration_ms,
            segments=timeline,
            provider=self.name,
            voice=self.voice,
            text=text,
        )


def create_tts(cfg: Settings | None = None) -> TTSProvider:
    cfg = cfg or get_settings()
    provider = cfg.tts_provider.lower()
    if provider == "edge":
        return EdgeTTS(voice=cfg.tts_voice, rate=cfg.tts_rate)
    if provider == "openai":
        voice = cfg.tts_voice if cfg.tts_voice and not cfg.tts_voice.endswith("Neural") else "alloy"
        return OpenAICompatTTS(
            base_url=cfg.tts_base_url,
            api_key=cfg.tts_api_key,
            model=cfg.tts_model,
            voice=voice,
            timeout_s=cfg.tts_timeout_s,
        )
    return PlaceholderTTS()


@lru_cache(maxsize=1)
def get_tts() -> TTSProvider:
    return create_tts()
