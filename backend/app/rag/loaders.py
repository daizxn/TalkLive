"""文档加载器：把上传文件转为纯文本。"""

from __future__ import annotations

import io
from pathlib import Path


class UnsupportedFileError(ValueError):
    pass


class EmptyDocumentError(ValueError):
    pass


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx"}


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="replace")


def _load_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - 依赖已声明
        raise RuntimeError("读取 PDF 需要安装 pypdf") from exc
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n\n".join(pages)


def _load_docx(data: bytes) -> str:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("读取 DOCX 需要安装 python-docx") from exc
    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def load_document(filename: str, data: bytes) -> str:
    """根据扩展名解析文档并返回规范化文本。"""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = "、".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileError(f"不支持的文件类型 {ext or '(无扩展名)'}，支持：{supported}")

    if ext in {".txt", ".md", ".markdown"}:
        text = _decode_text(data)
    elif ext == ".pdf":
        text = _load_pdf(data)
    else:  # .docx
        text = _load_docx(data)

    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    # 压缩过多空行，但保留段落分隔
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    text = text.strip()
    if not text:
        raise EmptyDocumentError("未能从文档中提取到有效文本（扫描件 PDF 需先做 OCR）")
    return text
