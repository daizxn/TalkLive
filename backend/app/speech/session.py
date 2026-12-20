"""数字人会话状态机：语音合成 → 音频/视频时钟同步 → 字幕事件 → 打断控制。

该模块不直接依赖 aiortc，方便单元测试；与 WebRTC 轨道的对接在 ``rtc/tracks.py``。
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable

import numpy as np

from ..avatar.renderer import AvatarRenderer, AvatarState
from ..speech.tts import AudioClip, TTSProvider

logger = logging.getLogger(__name__)

EventEmitter = Callable[[dict], Awaitable[None]]


def _normalize_text(text: str) -> str:
    return " ".join((text or "").split())


class DigitalHumanSession:
    """单个 WebRTC 会话的数字人播报控制。"""

    def __init__(
        self,
        session_id: str,
        renderer: AvatarRenderer,
        tts: TTSProvider,
        emit: EventEmitter,
        lead_s: float = 0.15,
    ):
        self.session_id = session_id
        self.renderer = renderer
        self.tts = tts
        self._emit_cb = emit
        self._lead_s = lead_s

        self.state: str = "idle"  # idle | preparing | speaking
        self._clip: AudioClip | None = None
        self._clip_start: float | None = None  # monotonic 时间：音频开始播放的时刻
        self._audio_cursor: int = 0  # 已送出的样本数（播放进度）
        self._turn_id: str | None = None
        self._log_id: int | None = None
        self._task: asyncio.Task | None = None
        self._closed = False

        # 口型平滑
        self._mouth = 0.0
        self._level = 0.0

    # ------------------------------------------------------------------ 事件
    async def emit(self, payload: dict) -> None:
        try:
            await self._emit_cb(payload)
        except Exception:  # noqa: BLE001 - 连接断开时忽略发送失败
            logger.debug("事件发送失败（连接可能已关闭）: %s", payload.get("type"))

    # ------------------------------------------------------------------ 播报
    async def handle_speak(self, turn_id: str, text: str, log_id: int | None = None) -> None:
        """发起一次播报；若正在播报则静默取消旧任务。"""
        text = _normalize_text(text)
        if not text:
            await self.emit({"type": "error", "message": "播报文本为空"})
            return

        await self._cancel_current(notify=False)
        self._turn_id = turn_id
        self._log_id = log_id
        self.state = "preparing"
        await self.emit({"type": "state", "state": "preparing", "turn_id": turn_id, "log_id": log_id})
        self._task = asyncio.create_task(self._run_speak(turn_id, text, log_id), name=f"speak-{turn_id}")

    async def _run_speak(self, turn_id: str, text: str, log_id: int | None) -> None:
        try:
            started = time.monotonic()
            clip = await self.tts.synthesize(text)
            if self._closed or self._turn_id != turn_id:
                return

            self._clip = clip
            self._audio_cursor = 0
            self._mouth = 0.0
            self._level = 0.0
            self._clip_start = time.monotonic() + self._lead_s
            self.state = "speaking"

            await self.emit(
                {
                    "type": "state",
                    "state": "speaking",
                    "turn_id": turn_id,
                    "log_id": log_id,
                    "duration_ms": clip.duration_ms,
                    "provider": clip.provider,
                    "synth_ms": int((time.monotonic() - started) * 1000),
                    "segments": [seg.to_dict() for seg in clip.segments],
                }
            )

            # 以音频实际播放进度驱动字幕，保证字幕与声音同步
            for seg in clip.segments:
                target = int(seg.start_ms * clip.sample_rate / 1000)
                if not await self._wait_playhead(target, turn_id):
                    return
                await self.emit(
                    {
                        "type": "subtitle",
                        "turn_id": turn_id,
                        "index": seg.index,
                        "text": seg.text,
                        "start_ms": seg.start_ms,
                        "end_ms": seg.end_ms,
                    }
                )

            if not await self._wait_playhead(len(clip.pcm), turn_id):
                return

            self._reset_playback()
            self.state = "idle"
            await self.emit({"type": "speaking_end", "turn_id": turn_id, "reason": "completed"})
            await self.emit({"type": "state", "state": "idle", "turn_id": turn_id})
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("语音播报失败: session=%s", self.session_id)
            if self._turn_id == turn_id:
                self._reset_playback()
                self.state = "idle"
                await self.emit({"type": "error", "turn_id": turn_id, "message": f"语音合成失败：{exc}"})
                await self.emit({"type": "state", "state": "idle", "turn_id": turn_id})
        finally:
            if self._task is asyncio.current_task():
                self._task = None

    async def _wait_playhead(self, target_sample: int, turn_id: str) -> bool:
        """等待音频播放进度到达指定样本位置；被打断/切换轮次时返回 False。"""
        while self._audio_cursor < target_sample:
            if self._closed or self._turn_id != turn_id:
                return False
            await asyncio.sleep(0.01)
        return not self._closed and self._turn_id == turn_id

    # ------------------------------------------------------------------ 打断
    async def interrupt(self, reason: str = "user") -> bool:
        """打断当前播报，立即回到待机状态。"""
        was_active = self.state in ("preparing", "speaking")
        turn_id = self._turn_id
        await self._cancel_current(notify=False)
        if not was_active:
            return False
        await self.emit({"type": "interrupted", "turn_id": turn_id, "reason": reason})
        await self.emit({"type": "state", "state": "idle", "turn_id": turn_id})
        return True

    async def _cancel_current(self, notify: bool = False) -> None:
        task = self._task
        turn_id = self._turn_id
        self._task = None
        self._reset_playback()
        self.state = "idle"
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        if notify and turn_id:
            await self.emit({"type": "interrupted", "turn_id": turn_id, "reason": "replaced"})

    def _reset_playback(self) -> None:
        self._clip = None
        self._clip_start = None
        self._audio_cursor = 0
        self._turn_id = None
        self._log_id = None
        self._mouth = 0.0
        self._level = 0.0

    # ------------------------------------------------------------------ 媒体输出
    def read_audio(self, frames: int) -> np.ndarray:
        """供音频轨道读取下一段 PCM（int16，单声道）。未播报时返回静音。"""
        out = np.zeros(frames, dtype=np.int16)
        clip = self._clip
        if self.state != "speaking" or clip is None or self._clip_start is None:
            return out
        if time.monotonic() < self._clip_start:
            return out
        start = self._audio_cursor
        if start >= len(clip.pcm):
            return out
        chunk = clip.pcm[start : start + frames]
        out[: len(chunk)] = chunk
        self._audio_cursor = start + len(chunk)
        return out

    def avatar_state(self, now: float) -> AvatarState:
        """计算当前帧数字人状态：口型开合由当前播放位置的音频 RMS 驱动。"""
        clip = self._clip
        if self.state != "speaking" or clip is None:
            self._mouth = max(0.0, self._mouth - 0.25)
            self._level = max(0.0, self._level - 0.25)
            return AvatarState(
                t=now,
                speaking=False,
                mouth_open=self._mouth,
                mouth_wide=0.5,
                level=self._level,
            )

        rate = clip.sample_rate
        pos = self._audio_cursor
        half = int(rate * 0.025)
        win_start = max(0, pos - half)
        win_end = min(len(clip.pcm), pos + half)
        if win_end > win_start:
            window = clip.pcm[win_start:win_end].astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(window * window)))
        else:
            rms = 0.0

        target_mouth = max(0.0, min(1.0, (rms - 0.012) / 0.14))
        target_level = max(0.0, min(1.0, rms / 0.22))
        # 指数平滑，口型开合更自然
        self._mouth = self._mouth * 0.5 + target_mouth * 0.5
        self._level = self._level * 0.6 + target_level * 0.4
        wide = 0.35 + 0.4 * (1.0 - self._level) + 0.1 * math.sin(now * 9.0)
        return AvatarState(
            t=now,
            speaking=True,
            mouth_open=self._mouth,
            mouth_wide=max(0.0, min(1.0, wide)),
            level=self._level,
        )

    # ------------------------------------------------------------------ 生命周期
    async def close(self) -> None:
        self._closed = True
        await self._cancel_current(notify=False)
