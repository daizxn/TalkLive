"""文本切分：面向中英文的递归字符切分器，支持重叠窗口。"""

from __future__ import annotations

from dataclasses import dataclass

SEPARATORS: list[str] = [
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    ". ",
    "! ",
    "? ",
    "; ",
    "，",
    ", ",
    " ",
    "",
]


@dataclass
class TextChunk:
    index: int
    content: str
    char_count: int


def _normalize(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def _split_keep_separator(text: str, sep: str) -> list[str]:
    if sep == "":
        return [text]
    if sep == "\n\n":
        parts = [p.strip("\n") for p in text.split("\n\n")]
        return [p for p in parts if p]
    parts = text.split(sep)
    if len(parts) == 1:
        return [text]
    out = [p + sep for p in parts[:-1]]
    out.append(parts[-1])
    return [p for p in out if p]


def _to_atoms(text: str, separators: list[str], max_len: int) -> list[str]:
    """递归拆分为长度不超过 max_len 的原子片段（保留分隔符）。"""
    if len(text) <= max_len:
        return [text]
    if not separators:
        return [text[i : i + max_len] for i in range(0, len(text), max_len)]

    sep, rest = separators[0], separators[1:]
    parts = _split_keep_separator(text, sep)
    if len(parts) <= 1:
        return _to_atoms(text, rest, max_len)

    atoms: list[str] = []
    for part in parts:
        if len(part) <= max_len:
            atoms.append(part)
        else:
            atoms.extend(_to_atoms(part, rest, max_len))
    return atoms


def split_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[TextChunk]:
    """把长文本切分为带重叠的片段。

    - 优先在段落、句子、逗号等自然边界断开；
    - 相邻片段保留约 ``overlap`` 个字符的重叠上下文；
    - 超长且无分隔符的内容按 ``chunk_size`` 硬切。
    """
    text = _normalize(text)
    if not text:
        return []
    if chunk_size < 10:
        raise ValueError("chunk_size 过小")
    overlap = max(0, min(overlap, chunk_size - 1))

    atoms = _to_atoms(text, SEPARATORS, chunk_size)
    chunks: list[TextChunk] = []
    n = len(atoms)
    start = 0

    while start < n:
        end = start
        length = 0
        while end < n and (length == 0 or length + len(atoms[end]) <= chunk_size):
            length += len(atoms[end])
            end += 1

        content = "".join(atoms[start:end]).strip()
        if content:
            chunks.append(TextChunk(index=len(chunks), content=content, char_count=len(content)))

        if end >= n:
            break

        # 回退若干原子作为重叠上下文，但必须至少前进一个原子
        back = end
        overlap_len = 0
        while back > start + 1 and overlap_len + len(atoms[back - 1]) <= overlap:
            back -= 1
            overlap_len += len(atoms[back])
        start = back if back > start else end

    return chunks
