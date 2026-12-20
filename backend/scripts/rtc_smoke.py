"""WebRTC 端到端冒烟脚本：验证信令、ICE、音视频收帧、播报、字幕与打断。

用法：先启动后端（uvicorn app.main:app --port 8000），再执行：
    .venv/bin/python scripts/rtc_smoke.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import websockets
from aiortc import RTCIceCandidate, RTCPeerConnection, RTCSessionDescription

SPEAK_TEXT = "您好，标准版购买后七天内可以无理由申请退款，退款将在三个工作日内原路退回。"


async def receive_until(inbox: asyncio.Queue, predicate, timeout_s: float) -> list[dict]:
    """从事件队列中收集消息直到 predicate(msg) 为真或超时。"""
    collected: list[dict] = []
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        remaining = max(0.05, deadline - time.monotonic())
        try:
            msg = await asyncio.wait_for(inbox.get(), timeout=min(1.0, remaining))
        except asyncio.TimeoutError:
            continue
        collected.append(msg)
        if predicate(msg):
            return collected
    raise TimeoutError(f"等待事件超时，已收到: {[m.get('type') for m in collected]}")


async def run(url: str, timeout_s: float) -> int:
    pc = RTCPeerConnection()
    frames = {"audio": 0, "video": 0}
    tasks: list[asyncio.Task] = []
    inbox: asyncio.Queue[dict] = asyncio.Queue()
    connected = asyncio.Event()

    async def consume(track, kind: str) -> None:
        try:
            while True:
                await track.recv()
                frames[kind] += 1
        except Exception:  # noqa: BLE001 - 连接关闭时正常退出
            pass

    @pc.on("track")
    def on_track(track) -> None:
        tasks.append(asyncio.create_task(consume(track, track.kind)))

    @pc.on("connectionstatechange")
    async def on_connectionstatechange() -> None:
        if pc.connectionState == "connected":
            connected.set()

    async with websockets.connect(url, max_size=None) as ws:

        async def reader() -> None:
            try:
                async for raw in ws:
                    msg = json.loads(raw)
                    mtype = msg.get("type")
                    if mtype == "answer":
                        await pc.setRemoteDescription(RTCSessionDescription(sdp=msg["sdp"], type="answer"))
                    elif mtype == "ice":
                        cand = msg.get("candidate") or {}
                        try:
                            await pc.addIceCandidate(
                                RTCIceCandidate(
                                    candidate=cand.get("candidate", ""),
                                    sdpMid=cand.get("sdpMid"),
                                    sdpMLineIndex=cand.get("sdpMLineIndex"),
                                )
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    else:
                        await inbox.put(msg)
            except Exception:  # noqa: BLE001 - 连接关闭
                pass

        reader_task = asyncio.create_task(reader())

        @pc.on("icecandidate")
        async def on_icecandidate(candidate) -> None:
            if candidate is None:
                return
            await ws.send(
                json.dumps(
                    {
                        "type": "ice",
                        "candidate": {
                            "candidate": candidate.candidate,
                            "sdpMid": candidate.sdpMid,
                            "sdpMLineIndex": candidate.sdpMLineIndex,
                        },
                    }
                )
            )

        pc.addTransceiver("video", direction="recvonly")
        pc.addTransceiver("audio", direction="recvonly")
        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        await ws.send(json.dumps({"type": "offer", "sdp": offer.sdp}))

        # 1) ICE 建连
        await asyncio.wait_for(connected.wait(), timeout=timeout_s)

        # 2) 接收音视频帧
        deadline = time.monotonic() + timeout_s
        while frames["audio"] < 5 or frames["video"] < 5:
            if time.monotonic() > deadline:
                raise TimeoutError(f"未收到足够的媒体帧: {frames}")
            await asyncio.sleep(0.1)

        # 3) 完整播报：speaking → subtitle → speaking_end
        await ws.send(json.dumps({"type": "speak", "turn_id": "smoke-1", "text": SPEAK_TEXT, "log_id": 1}))
        events = await receive_until(
            inbox, lambda m: m.get("type") == "speaking_end" and m.get("turn_id") == "smoke-1", timeout_s=20
        )
        types = [m.get("type") for m in events]
        subtitles = [m for m in events if m.get("type") == "subtitle"]
        speaking = [m for m in events if m.get("type") == "state" and m.get("state") == "speaking"]
        errors = [m for m in events if m.get("type") == "error"]
        if errors:
            raise RuntimeError(f"服务端返回错误: {errors}")
        if not speaking or not subtitles:
            raise RuntimeError(f"播报事件不完整: {types}")

        # 4) 播报中打断：speaking → interrupt → interrupted + idle
        await ws.send(json.dumps({"type": "speak", "turn_id": "smoke-2", "text": SPEAK_TEXT * 3, "log_id": 2}))
        await receive_until(
            inbox,
            lambda m: m.get("type") == "state" and m.get("state") == "speaking" and m.get("turn_id") == "smoke-2",
            timeout_s=15,
        )
        await ws.send(json.dumps({"type": "interrupt", "reason": "user"}))
        events = await receive_until(
            inbox, lambda m: m.get("type") == "state" and m.get("state") == "idle", timeout_s=5
        )
        if not any(m.get("type") == "interrupted" for m in events):
            raise RuntimeError(f"未收到 interrupted 事件: {[m.get('type') for m in events]}")

        # 打断后仍能继续接收媒体帧（回到待机画面）
        frames_before = dict(frames)
        await asyncio.sleep(0.5)
        if frames["audio"] <= frames_before["audio"] or frames["video"] <= frames_before["video"]:
            raise RuntimeError(f"打断后媒体流中断: {frames_before} -> {frames}")

        print(
            f"RTC smoke OK | frames={frames} | subtitles={len(subtitles)} | "
            f"turns=2 (completed + interrupted)"
        )

        reader_task.cancel()
        for task in tasks:
            task.cancel()
        await pc.close()
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="TalkLive WebRTC 端到端冒烟测试")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws/rtc/smoke")
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()
    try:
        return asyncio.run(run(args.url, args.timeout))
    except Exception as exc:  # noqa: BLE001
        print(f"RTC smoke FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
