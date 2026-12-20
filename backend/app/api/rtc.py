"""WebRTC 信令与播报控制 WebSocket。

协议（JSON）：
  客户端 → 服务端
    {"type": "offer", "sdp": "..."}                 SDP Offer
    {"type": "ice", "candidate": {...}}             本地 ICE 候选
    {"type": "speak", "turn_id": "...", "text": "...", "log_id": 1}   发起播报
    {"type": "interrupt", "reason": "user"}         打断当前播报
    {"type": "ping"}
  服务端 → 客户端
    {"type": "answer", "sdp": "..."}                SDP Answer
    {"type": "ice", "candidate": {...}}             服务端 ICE 候选
    {"type": "state", "state": "idle|preparing|speaking", ...}
    {"type": "subtitle", "text": "...", "start_ms": 0, "end_ms": 1200, ...}
    {"type": "speaking_end", "turn_id": "...", "reason": "completed"}
    {"type": "interrupted", "turn_id": "...", "reason": "user"}
    {"type": "error", "message": "..."}
    {"type": "pong"}
"""

from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from ..avatar.renderer import create_renderer
from ..config import get_settings
from ..speech.session import DigitalHumanSession
from ..speech.tts import get_tts

logger = logging.getLogger(__name__)
router = APIRouter(tags=["rtc"])


def rtc_available() -> bool:
    try:
        import aiortc  # noqa: F401
        import av  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


@router.websocket("/ws/rtc/{session_id}")
async def rtc_signaling(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    if not rtc_available():
        await websocket.send_json(
            {"type": "error", "message": "WebRTC 依赖未安装，请执行 pip install aiortc av"}
        )
        await websocket.close(code=1011)
        return

    from aiortc import RTCIceCandidate, RTCPeerConnection, RTCSessionDescription

    from ..rtc.tracks import AvatarAudioTrack, AvatarVideoTrack

    cfg = get_settings()
    pc: RTCPeerConnection | None = None

    async def emit(payload: dict) -> None:
        if websocket.client_state == WebSocketState.CONNECTED:
            try:
                await websocket.send_json(payload)
            except Exception:  # noqa: BLE001
                pass

    session = DigitalHumanSession(
        session_id=session_id,
        renderer=create_renderer(cfg),
        tts=get_tts(),
        emit=emit,
    )
    await emit({"type": "ready", "session_id": session_id})

    async def close_peer() -> None:
        nonlocal pc
        if pc is not None:
            try:
                await pc.close()
            except Exception:  # noqa: BLE001
                pass
            pc = None

    async def create_peer() -> RTCPeerConnection:
        nonlocal pc
        await close_peer()
        peer = RTCPeerConnection()
        pc = peer

        @peer.on("icecandidate")
        async def on_icecandidate(candidate):
            if candidate is None:
                return
            await emit(
                {
                    "type": "ice",
                    "candidate": {
                        "candidate": candidate.candidate,
                        "sdpMid": candidate.sdpMid,
                        "sdpMLineIndex": candidate.sdpMLineIndex,
                    },
                }
            )

        @peer.on("connectionstatechange")
        async def on_connectionstatechange():
            if pc is not peer:  # 忽略已被替换的旧连接事件
                return
            state = peer.connectionState
            logger.info("WebRTC 连接状态变化: session=%s state=%s", session_id, state)
            await emit({"type": "connection", "state": state})
            if state in ("failed", "closed"):
                await session.interrupt("connection_lost")

        peer.addTrack(AvatarAudioTrack(session))
        peer.addTrack(AvatarVideoTrack(session, fps=cfg.avatar_fps))
        return peer

    try:
        while True:
            try:
                msg = await websocket.receive_json()
            except WebSocketDisconnect:
                break
            except Exception:  # noqa: BLE001 - 非 JSON 消息
                await emit({"type": "error", "message": "消息格式错误，需要 JSON 对象"})
                continue

            if not isinstance(msg, dict):
                await emit({"type": "error", "message": "消息格式错误，需要 JSON 对象"})
                continue

            mtype = msg.get("type")
            if mtype == "offer":
                sdp = msg.get("sdp")
                if not sdp:
                    await emit({"type": "error", "message": "offer 缺少 sdp 字段"})
                    continue
                try:
                    peer = await create_peer()
                    await peer.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
                    answer = await peer.createAnswer()
                    await peer.setLocalDescription(answer)
                    await emit({"type": "answer", "sdp": peer.localDescription.sdp})
                except Exception as exc:  # noqa: BLE001
                    logger.exception("处理 offer 失败: session=%s", session_id)
                    await emit({"type": "error", "message": f"建立 WebRTC 连接失败：{exc}"})
            elif mtype == "ice":
                candidate = msg.get("candidate") or {}
                if pc is None or pc.remoteDescription is None:
                    continue  # 正常流程中 offer 先于 candidate 到达
                try:
                    await pc.addIceCandidate(
                        RTCIceCandidate(
                            candidate=candidate.get("candidate", ""),
                            sdpMid=candidate.get("sdpMid"),
                            sdpMLineIndex=candidate.get("sdpMLineIndex"),
                        )
                    )
                except Exception:  # noqa: BLE001
                    logger.warning("添加 ICE 候选失败: session=%s", session_id, exc_info=True)
            elif mtype == "speak":
                text = str(msg.get("text") or "")
                turn_id = str(msg.get("turn_id") or uuid.uuid4().hex)
                raw_log_id = msg.get("log_id")
                log_id: int | None = None
                if isinstance(raw_log_id, (int, float)) and not isinstance(raw_log_id, bool):
                    log_id = int(raw_log_id)
                elif isinstance(raw_log_id, str) and raw_log_id.isdigit():
                    log_id = int(raw_log_id)
                await session.handle_speak(turn_id, text, log_id)
            elif mtype == "interrupt":
                await session.interrupt(str(msg.get("reason") or "user"))
            elif mtype == "ping":
                await emit({"type": "pong"})
            else:
                await emit({"type": "error", "message": f"未知消息类型：{mtype}"})
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001
        logger.exception("WebRTC 信令异常: session=%s", session_id)
    finally:
        await session.close()
        await close_peer()
        if websocket.client_state == WebSocketState.CONNECTED:
            try:
                await websocket.close()
            except Exception:  # noqa: BLE001
                pass
