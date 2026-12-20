"""数字人渲染层：内置轻量占位渲染器（Pillow 实时绘制 + 音频驱动口型）。

真实项目可替换为 Wav2Lip / MuseTalk / SadTalker 等唇形驱动模型：
实现 ``AvatarRenderer`` 接口（输入 ``AvatarState``，输出 RGB 帧）即可无缝接入。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from ..config import Settings, get_settings


@dataclass
class AvatarState:
    t: float = 0.0  # 单调时钟秒数，用于待机动作
    speaking: bool = False
    mouth_open: float = 0.0  # 0~1，当前音频响度映射
    mouth_wide: float = 0.5  # 0~1，口型宽度（元音变化占位）
    blink: float = 0.0  # 0~1，眨眼程度（0 为睁开）
    level: float = 0.0  # 0~1，整体音量


class AvatarRenderer(ABC):
    width: int
    height: int

    @abstractmethod
    def render(self, state: AvatarState) -> np.ndarray:
        """返回 HxWx3 的 uint8 RGB 图像帧。"""


class PlaceholderAvatarRenderer(AvatarRenderer):
    """内置占位数字人：西装顾问形象，支持待机呼吸/眨眼与音频驱动口型。"""

    def __init__(self, width: int = 640, height: int = 480):
        self.width = int(width)
        self.height = int(height)
        self._ss = 2  # 2 倍超采样抗锯齿
        self._W = self.width * self._ss
        self._H = self.height * self._ss
        self._scale = self._W / 640.0
        self._bg = self._build_background()

    # ---- 静态背景（渐变 + 光晕 + 装饰圆环）----
    def _build_background(self) -> Image.Image:
        W, H = self._W, self._H
        ys = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]

        top = np.array([13, 26, 47], dtype=np.float32)
        bottom = np.array([22, 45, 72], dtype=np.float32)
        grad = top[None, None, :] * (1.0 - ys[..., None]) + bottom[None, None, :] * ys[..., None]
        grad = np.broadcast_to(grad, (H, W, 3)).copy()

        dist = np.sqrt(((xs - 0.5) / 0.52) ** 2 + ((ys - 0.42) / 0.62) ** 2)
        glow = np.clip(1.0 - dist, 0.0, 1.0) ** 2
        glow_color = np.array([56, 165, 172], dtype=np.float32)
        grad += glow[..., None] * glow_color[None, None, :] * 0.5

        img = Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        cx, cy = W / 2, H * 0.42
        for ratio, alpha, width in ((0.62, 44, 3), (0.74, 24, 2), (0.86, 14, 2)):
            rr = ratio * H
            d.ellipse(
                (cx - rr, cy - rr * 0.84, cx + rr, cy + rr * 0.84),
                outline=(110, 220, 220, alpha),
                width=max(1, int(width * self._scale)),
            )
        return Image.alpha_composite(img, overlay).convert("RGB")

    def _p(self, value: float) -> float:
        return value * self._scale

    def _ellipse(self, x: float, y: float, rx: float, ry: float) -> tuple[float, float, float, float]:
        return (self._p(x - rx), self._p(y - ry), self._p(x + rx), self._p(y + ry))

    def render(self, state: AvatarState) -> np.ndarray:
        img = self._bg.copy()
        draw = ImageDraw.Draw(img, "RGBA")
        s = self._scale
        t = state.t
        speaking = state.speaking
        level = max(0.0, min(1.0, state.level))
        mouth = max(0.0, min(1.0, state.mouth_open))

        # 眨眼：约每 4.2 秒一次
        phase = t % 4.2
        blink = math.sin(math.pi * phase / 0.18) if phase < 0.18 else 0.0
        blink = max(blink, max(0.0, min(1.0, state.blink)))

        # 待机 / 播报时的头部微动
        if speaking:
            bob_y = math.sin(t * 6.5) * (1.8 + 2.6 * level)
            bob_x = math.sin(t * 2.3) * 1.2
        else:
            bob_y = math.sin(t * 1.5) * 2.2
            bob_x = math.sin(t * 0.7) * 1.5
        cx = 320.0 + bob_x
        cy = 200.0 + bob_y

        # ---- 肩膀 / 西装 ----
        draw.ellipse(self._ellipse(320, 522, 228, 192), fill=(45, 71, 100, 255))
        draw.ellipse(self._ellipse(320, 508, 186, 150), fill=(53, 84, 118, 255))
        # 衬衫领口
        draw.polygon(
            [
                (self._p(320), self._p(374)),
                (self._p(288), self._p(338)),
                (self._p(352), self._p(338)),
            ],
            fill=(222, 233, 244, 255),
        )
        # 翻领
        draw.line(
            [(self._p(288), self._p(338)), (self._p(320), self._p(388)), (self._p(352), self._p(338))],
            fill=(31, 50, 73, 255),
            width=max(2, int(5 * s)),
            joint="curve",
        )
        # 脖子
        draw.rounded_rectangle(
            (self._p(cx - 26), self._p(cy + 66), self._p(cx + 26), self._p(cy + 134)),
            radius=self._p(14),
            fill=(226, 185, 160, 255),
        )

        # ---- 头发（后层）----
        draw.ellipse(self._ellipse(cx, cy - 18, 94, 100), fill=(38, 43, 56, 255))
        # 耳朵
        draw.ellipse(self._ellipse(cx - 86, cy + 10, 13, 22), fill=(232, 190, 165, 255))
        draw.ellipse(self._ellipse(cx + 86, cy + 10, 13, 22), fill=(232, 190, 165, 255))
        # 脸
        draw.ellipse(self._ellipse(cx, cy + 6, 82, 98), fill=(243, 210, 188, 255))
        # 腮红
        draw.ellipse(self._ellipse(cx - 52, cy + 34, 17, 10), fill=(240, 158, 148, 46))
        draw.ellipse(self._ellipse(cx + 52, cy + 34, 17, 10), fill=(240, 158, 148, 46))
        # 刘海与侧发
        draw.ellipse(self._ellipse(cx, cy - 72, 50, 24), fill=(38, 43, 56, 255))
        draw.ellipse(self._ellipse(cx - 58, cy - 62, 22, 28), fill=(38, 43, 56, 255))
        draw.ellipse(self._ellipse(cx + 58, cy - 62, 22, 28), fill=(38, 43, 56, 255))

        # ---- 眉毛 ----
        brow_y = cy - 32
        draw.line(
            [(self._p(cx - 54), self._p(brow_y + 2)), (self._p(cx - 38), self._p(brow_y - 5)), (self._p(cx - 17), self._p(brow_y))],
            fill=(52, 42, 40, 255),
            width=max(2, int(5 * s)),
            joint="curve",
        )
        draw.line(
            [(self._p(cx + 54), self._p(brow_y + 2)), (self._p(cx + 38), self._p(brow_y - 5)), (self._p(cx + 17), self._p(brow_y))],
            fill=(52, 42, 40, 255),
            width=max(2, int(5 * s)),
            joint="curve",
        )

        # ---- 眼睛 ----
        eye_y = cy - 4
        eye_h = 12.0 * (1.0 - 0.9 * blink)
        for sign in (-1, 1):
            ex = cx + sign * 34
            if blink < 0.72:
                draw.ellipse(self._ellipse(ex, eye_y, 17, max(1.5, eye_h)), fill=(252, 252, 250, 255))
                draw.ellipse(self._ellipse(ex, eye_y + 1, 8.5, 8.5), fill=(62, 42, 32, 255))
                draw.ellipse(self._ellipse(ex, eye_y + 1, 4.2, 4.2), fill=(22, 16, 14, 255))
                draw.ellipse(self._ellipse(ex - 3, eye_y - 2, 2.4, 2.4), fill=(255, 255, 255, 255))
            else:
                draw.line(
                    [(self._p(ex - 16), self._p(eye_y)), (self._p(ex + 16), self._p(eye_y))],
                    fill=(60, 44, 38, 255),
                    width=max(2, int(4.5 * s)),
                )

        # ---- 眼镜（顾问气质）----
        for sign in (-1, 1):
            ex = cx + sign * 34
            draw.ellipse(
                self._ellipse(ex, eye_y, 24, 20),
                outline=(48, 72, 104, 215),
                width=max(1, int(3.2 * s)),
            )
        draw.line(
            [(self._p(cx - 10), self._p(eye_y)), (self._p(cx + 10), self._p(eye_y))],
            fill=(48, 72, 104, 215),
            width=max(1, int(3 * s)),
        )
        draw.line(
            [(self._p(cx - 58), self._p(eye_y - 2)), (self._p(cx - 84), self._p(eye_y - 6))],
            fill=(48, 72, 104, 200),
            width=max(1, int(3 * s)),
        )
        draw.line(
            [(self._p(cx + 58), self._p(eye_y - 2)), (self._p(cx + 84), self._p(eye_y - 6))],
            fill=(48, 72, 104, 200),
            width=max(1, int(3 * s)),
        )

        # ---- 鼻子 ----
        draw.line(
            [(self._p(cx - 1), self._p(cy + 10)), (self._p(cx - 8), self._p(cy + 27)), (self._p(cx + 3), self._p(cy + 29))],
            fill=(214, 168, 146, 255),
            width=max(2, int(4 * s)),
            joint="curve",
        )

        # ---- 嘴巴（口型由 mouth_open 驱动）----
        my = cy + 52
        if mouth < 0.08:
            draw.arc(
                (self._p(cx - 26), self._p(my - 14), self._p(cx + 26), self._p(my + 15)),
                start=20,
                end=160,
                fill=(156, 62, 74, 255),
                width=max(2, int(5 * s)),
            )
        else:
            w = max(34.0, min(64.0, 54.0 - 10.0 * mouth + 10.0 * (1.0 - state.mouth_wide)))
            h = 6.0 + 44.0 * mouth
            draw.ellipse(
                (self._p(cx - w / 2), self._p(my - h / 2), self._p(cx + w / 2), self._p(my + h / 2)),
                fill=(104, 34, 46, 255),
            )
            if h > 14:
                draw.ellipse(
                    (
                        self._p(cx - w * 0.28),
                        self._p(my + h * 0.02),
                        self._p(cx + w * 0.28),
                        self._p(my + h * 0.4),
                    ),
                    fill=(214, 102, 118, 255),
                )
            if mouth > 0.2:
                teeth_h = max(3.0, h * 0.22)
                draw.rounded_rectangle(
                    (self._p(cx - w * 0.3), self._p(my - h / 2 + 2), self._p(cx + w * 0.3), self._p(my - h / 2 + 2 + teeth_h)),
                    radius=self._p(2),
                    fill=(246, 246, 240, 255),
                )

        # ---- 耳麦（客服 / 咨询场景）----
        draw.arc(
            (self._p(cx - 96), self._p(cy - 108), self._p(cx + 96), self._p(cy + 66)),
            start=200,
            end=340,
            fill=(34, 46, 64, 255),
            width=max(2, int(5 * s)),
        )
        draw.rounded_rectangle(
            (self._p(cx + 84), self._p(cy - 4), self._p(cx + 102), self._p(cy + 36)),
            radius=self._p(8),
            fill=(34, 46, 64, 255),
        )
        draw.line(
            [(self._p(cx + 96), self._p(cy + 34)), (self._p(cx + 72), self._p(my + 8)), (self._p(cx + 44), self._p(my + 12))],
            fill=(34, 46, 64, 255),
            width=max(2, int(4 * s)),
            joint="curve",
        )
        draw.ellipse(self._ellipse(cx + 42, my + 12, 6, 6), fill=(34, 46, 64, 255))

        out = img.resize((self.width, self.height), Image.Resampling.LANCZOS)
        return np.asarray(out, dtype=np.uint8)


def create_renderer(cfg: Settings | None = None) -> AvatarRenderer:
    cfg = cfg or get_settings()
    return PlaceholderAvatarRenderer(width=cfg.avatar_width, height=cfg.avatar_height)
