"""字幕切分与时间轴估算。"""

from __future__ import annotations

from dataclasses import dataclass

SENTENCE_ENDINGS = set("。！？!?；;\n")
SOFT_BREAKS = set("，,、：: ")
CLOSING_MARKS = set('”’"）)】]》')


@dataclass
class SubtitleSegment:
    index: int
    text: str
    start_ms: int
    end_ms: int

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "text": self.text,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
        }


def _split_long(segment: str, max_chars: int) -> list[str]:
    if len(segment) <= max_chars:
        return [segment]
    result: list[str] = []
    rest = segment
    while len(rest) > max_chars:
        window = rest[:max_chars]
        cut = -1
        for idx in range(len(window) - 1, max(1, max_chars // 3) - 1, -1):
            if window[idx] in SOFT_BREAKS:
                cut = idx + 1
                break
        if cut <= 0:
            cut = max_chars
        piece = rest[:cut].strip()
        if piece:
            result.append(piece)
        rest = rest[cut:].strip()
    if rest:
        result.append(rest)
    return result


def split_subtitle_segments(text: str, max_chars: int = 42) -> list[str]:
    """按句末标点切分字幕短句，过长时再按逗号等软断点拆分。"""
    text = " ".join((text or "").split())
    if not text:
        return []

    pieces: list[str] = []
    buf: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        buf.append(ch)
        if ch in SENTENCE_ENDINGS:
            while i + 1 < len(text) and text[i + 1] in CLOSING_MARKS:
                i += 1
                buf.append(text[i])
            piece = "".join(buf).strip()
            if piece:
                pieces.append(piece)
            buf = []
        i += 1
    tail = "".join(buf).strip()
    if tail:
        pieces.append(tail)

    # 合并过短片段，避免字幕频繁闪烁
    merged: list[str] = []
    for piece in pieces:
        if merged and (
            (len(merged[-1]) + len(piece) <= 12)
            or (len(piece) < 6 and len(merged[-1]) + len(piece) <= max_chars)
        ):
            merged[-1] = merged[-1] + piece
        else:
            merged.append(piece)

    out: list[str] = []
    for piece in merged:
        out.extend(_split_long(piece, max_chars))
    return [s for s in out if s]


def estimate_weight(text: str) -> float:
    """粗略估计朗读时长权重：汉字 1.0，字母数字 0.5，标点停顿不等。"""
    weight = 0.0
    for ch in text or "":
        if ch.isspace():
            continue
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            weight += 1.0
        elif ch in "，,、：:；;":
            weight += 0.6
        elif ch in SENTENCE_ENDINGS or ch in "。！？!?":
            weight += 0.8
        elif ch.isalnum():
            weight += 0.5
        else:
            weight += 0.15
    return max(weight, 1.0)


def build_timeline(segments: list[str], total_duration_ms: int) -> list[SubtitleSegment]:
    """按字符权重把总时长分摊到各字幕片段。"""
    if not segments:
        return []
    total_ms = max(int(total_duration_ms), 1)
    weights = [estimate_weight(s) for s in segments]
    total_weight = sum(weights) or 1.0

    timeline: list[SubtitleSegment] = []
    cursor = 0
    accumulated = 0.0
    last = len(segments) - 1
    for i, (text, weight) in enumerate(zip(segments, weights)):
        accumulated += weight
        if i == last:
            end = total_ms
        else:
            end = int(round(total_ms * accumulated / total_weight))
            end = max(cursor, min(end, total_ms))
        timeline.append(SubtitleSegment(index=i, text=text, start_ms=cursor, end_ms=end))
        cursor = end
    return timeline
