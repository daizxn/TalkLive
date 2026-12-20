"""aiortc 媒体轨道：数字人视频帧与 TTS 音频帧。"""

from __future__ import annotations

import asyncio
import fractions
import time

import numpy as np

from ..speech.session import DigitalHumanSession

try:  # aiortc / av 为可选依赖：未安装时不影响 REST 接口启动
    from aiortc import AudioStreamTrack, VideoStreamTrack
    from aiortc.mediastreams import MediaStreamError
    from av import AudioFrame, VideoFrame
except Exception as _import_error:  # pragma: no cover - 依赖缺失时走占位基类
    _AIOrtcImportError = _import_error

    class AudioStreamTrack:  # type: ignore[no-redef]
        kind = "audio"

    class VideoStreamTrack:  # type: ignore[no-redef]
        kind = "video"

    class MediaStreamError(Exception):  # type: ignore[no-redef]
        pass

    AudioFrame = None  # type: ignore[assignment]
    VideoFrame = None  # type: ignore[assignment]


class AvatarAudioTrack(AudioStreamTrack):  # type: ignore[misc,valid-type]
    """20ms 一帧的 48kHz 单声道 PCM 音轨；待机时输出静音保持连接。"""

    kind = "audio"
    SAMPLE_RATE = 48000
    FRAMES_PER_PACKET = 960  # 20ms

    def __init__(self, session: DigitalHumanSession):
        super().__init__()
        self._session = session
        self._pts = 0
        self._next_time: float | None = None

    async def recv(self) -> "AudioFrame":
        if AudioFrame is None:
            raise RuntimeError(f"aiortc/av 未安装：{_AIOrtcImportError}")
        if self.readyState != "live":
            raise MediaStreamError

        now = time.monotonic()
        if self._next_time is None:
            self._next_time = now
        delay = self._next_time - now
        if delay > 0:
            await asyncio.sleep(delay)
        self._next_time += self.FRAMES_PER_PACKET / self.SAMPLE_RATE
        if self._next_time < time.monotonic() - 0.5:
            self._next_time = time.monotonic()

        samples = self._session.read_audio(self.FRAMES_PER_PACKET)
        frame = AudioFrame.from_ndarray(
            np.ascontiguousarray(samples.reshape(1, -1)), format="s16", layout="mono"
        )
        frame.sample_rate = self.SAMPLE_RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, self.SAMPLE_RATE)
        self._pts += self.FRAMES_PER_PACKET
        return frame


class AvatarVideoTrack(VideoStreamTrack):  # type: ignore[misc,valid-type]
    """固定帧率输出数字人画面，口型与待机动画由会话状态驱动。"""

    kind = "video"

    def __init__(self, session: DigitalHumanSession, fps: int = 25):
        super().__init__()
        self._session = session
        self._fps = max(1, int(fps))
        self._frame_duration = 1.0 / self._fps
        self._pts = 0
        self._next_time: float | None = None

    async def recv(self) -> "VideoFrame":
        if VideoFrame is None:
            raise RuntimeError(f"aiortc/av 未安装：{_AIOrtcImportError}")
        if self.readyState != "live":
            raise MediaStreamError

        now = time.monotonic()
        if self._next_time is None:
            self._next_time = now
        delay = self._next_time - now
        if delay > 0:
            await asyncio.sleep(delay)
        self._next_time += self._frame_duration
        if self._next_time < time.monotonic() - 0.5:
            self._next_time = time.monotonic()

        state = self._session.avatar_state(time.monotonic())
        image = await asyncio.to_thread(self.session_renderer_render, state)
        frame = VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, self._fps)
        self._pts += 1
        return frame

    def session_renderer_render(self, state):
        return self._session.renderer.render(state)
