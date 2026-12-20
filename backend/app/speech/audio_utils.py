"""音频工具：把各种编码（mp3/wav 等）解码为 48kHz 单声道 PCM16。"""

from __future__ import annotations

import io

import numpy as np

TARGET_SAMPLE_RATE = 48000


class AudioDecodeError(RuntimeError):
    pass


def decode_audio_to_pcm16(data: bytes, target_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """使用 PyAV 解码任意音频字节流，返回 int16 单声道 PCM。"""
    if not data:
        return np.zeros(0, dtype=np.int16)
    try:
        import av
    except ImportError as exc:  # pragma: no cover
        raise AudioDecodeError("音频解码需要安装 av（PyAV）") from exc

    chunks: list[np.ndarray] = []
    try:
        with av.open(io.BytesIO(data)) as container:
            if not container.streams.audio:
                raise AudioDecodeError("音频数据中没有可用的音频流")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="s16", layout="mono", rate=target_rate)
            for frame in container.decode(stream):
                for out_frame in resampler.resample(frame):
                    chunks.append(out_frame.to_ndarray().reshape(-1))
            for out_frame in resampler.resample(None):
                chunks.append(out_frame.to_ndarray().reshape(-1))
    except AudioDecodeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AudioDecodeError(f"音频解码失败：{exc}") from exc

    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(chunks).astype(np.int16, copy=False)


def pcm_duration_ms(pcm: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> int:
    return int(round(len(pcm) * 1000 / sample_rate))
