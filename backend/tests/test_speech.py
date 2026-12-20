"""语音与数字人会话单元测试：字幕时间轴、占位 TTS、播报状态机、占位渲染器。"""

import asyncio

import numpy as np
import pytest

from app.avatar.renderer import AvatarState, PlaceholderAvatarRenderer
from app.speech.session import DigitalHumanSession
from app.speech.subtitles import build_timeline, split_subtitle_segments
from app.speech.tts import PlaceholderTTS, TTSException


def test_subtitle_segments_and_timeline():
    text = (
        "您好，欢迎咨询星云智能客服。标准版支持七天无理由退款！"
        "企业版需要联系客户经理，审核通过后十个工作日内到账。"
    )
    segments = split_subtitle_segments(text)
    assert len(segments) >= 3
    assert all(len(s) <= 42 for s in segments)
    assert "".join(segments).replace(" ", "") == text.replace(" ", "")

    timeline = build_timeline(segments, 6000)
    assert timeline[0].start_ms == 0
    assert timeline[-1].end_ms == 6000
    for prev, cur in zip(timeline, timeline[1:]):
        assert prev.end_ms == cur.start_ms
        assert cur.end_ms >= cur.start_ms


def test_placeholder_tts_clip():
    clip = asyncio.run(PlaceholderTTS().synthesize("您好，这是语音合成测试。"))
    assert clip.duration_ms > 0
    assert len(clip.pcm) == round(clip.duration_ms * clip.sample_rate / 1000)
    assert clip.pcm.dtype == np.int16
    assert clip.segments and clip.segments[-1].end_ms == clip.duration_ms
    assert int(np.abs(clip.pcm).max()) > 1000  # 确实生成了音频而不是静音


def test_placeholder_tts_rejects_empty_text():
    with pytest.raises(TTSException):
        asyncio.run(PlaceholderTTS().synthesize("   "))


def test_session_complete_and_interrupt():
    async def scenario():
        events: list[dict] = []

        async def emit(ev: dict) -> None:
            events.append(ev)

        session = DigitalHumanSession(
            session_id="s1", renderer=None, tts=PlaceholderTTS(), emit=emit, lead_s=0.01  # type: ignore[arg-type]
        )

        # ---- 正常播报直到结束 ----
        await session.handle_speak("turn-1", "这是第一句完整的播报内容。这是第二句完整的播报内容。", log_id=7)
        for _ in range(300):
            await asyncio.sleep(0.01)
            session.read_audio(960)
            if session.state == "idle" and any(e["type"] == "speaking_end" for e in events):
                break

        types = [e["type"] for e in events]
        assert "subtitle" in types
        assert "speaking_end" in types
        speaking_event = next(e for e in events if e["type"] == "state" and e["state"] == "speaking")
        assert speaking_event["turn_id"] == "turn-1"
        assert speaking_event["duration_ms"] > 0
        assert len(speaking_event["segments"]) == 2
        assert session.state == "idle"
        assert all(e.get("turn_id") != "turn-1" or e["type"] != "interrupted" for e in events)

        # ---- 播报过程被打断 ----
        events.clear()
        await session.handle_speak("turn-2", "这是一段比较长的播报文本，用来测试打断控制。" * 4)
        for _ in range(100):
            await asyncio.sleep(0.005)
            session.read_audio(960)
            if session.state == "speaking":
                break
        assert session.state == "speaking"

        interrupted = await session.interrupt("user")
        assert interrupted is True
        assert session.state == "idle"
        assert any(e["type"] == "interrupted" and e["reason"] == "user" for e in events)
        assert np.all(session.read_audio(960) == 0)

        # 打断后口型回到静默
        state = session.avatar_state(1.0)
        assert state.speaking is False

        await session.close()

    asyncio.run(scenario())


def test_session_emits_error_for_empty_text():
    async def scenario():
        events: list[dict] = []

        async def emit(ev: dict) -> None:
            events.append(ev)

        session = DigitalHumanSession("s2", None, PlaceholderTTS(), emit)  # type: ignore[arg-type]
        await session.handle_speak("turn-x", "   ")
        assert any(e["type"] == "error" for e in events)
        assert session.state == "idle"
        await session.close()

    asyncio.run(scenario())


def test_avatar_renderer_frames():
    renderer = PlaceholderAvatarRenderer(320, 240)
    idle = renderer.render(AvatarState(t=0.0))
    talking = renderer.render(
        AvatarState(t=1.0, speaking=True, mouth_open=1.0, mouth_wide=0.5, level=0.8)
    )
    assert idle.shape == (240, 320, 3)
    assert idle.dtype == np.uint8
    assert idle.flags["C_CONTIGUOUS"]
    # 播报帧与待机帧存在明显像素差异（口型/头部位置变化）
    assert int(np.abs(idle.astype(np.int16) - talking.astype(np.int16)).sum()) > 5000
