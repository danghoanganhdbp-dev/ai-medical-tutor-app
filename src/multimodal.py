"""Multimodal Processing & Safe Visual Rendering Helpers (Images, PDF/DOCX/PPTX, SVG)."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image


MEDICAL_IMAGE_SAFETY_NOTE = (
    "[LƯU Ý ẢNH Y KHOA]: Phân tích hình ảnh chỉ phục vụ mục đích học tập & ôn thi. "
    "Không đưa ra chẩn đoán xác định chỉ dựa vào một hình ảnh khi thiếu bối cảnh lâm sàng và thăm khám trực tiếp."
)


def prepare_image_attachment(file_bytes: bytes, filename: str, max_dim: int = 1600) -> Dict[str, Any]:
    """Compress/resize an uploaded image with Pillow so mobile 4G uploads stay fast."""
    img = Image.open(io.BytesIO(file_bytes))
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))

    out = io.BytesIO()
    fmt = "PNG" if filename.lower().endswith(".png") else "JPEG"
    if fmt == "JPEG" and img.mode == "RGBA":
        img = img.convert("RGB")
    img.save(out, format=fmt, optimize=True, quality=85)
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return {
        "kind": "image",
        "filename": filename,
        "mime_type": mime,
        "bytes": out.getvalue(),
        "size_label": f"{img.size[0]}x{img.size[1]}",
        "source_label": f"ẢNH NGƯỜI DÙNG TẢI LÊN: {filename}",
    }


def extract_document_attachment(
    file_bytes: bytes,
    filename: str,
    max_chars: int = 12000,
) -> Dict[str, Any]:
    """Extract clean text from PDF, DOCX, PPTX, TXT, or Markdown uploads (0 VND)."""
    ext = Path(filename).suffix.lower()
    text_parts: List[str] = []
    page_count = 0

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        page_count = len(reader.pages)
        for idx, page in enumerate(reader.pages[:30], start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                text_parts.append(f"[Trang {idx}]\n{txt}")
    elif ext == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(file_bytes))
        for para in doc.paragraphs:
            t = para.text.strip()
            if t:
                text_parts.append(t)
        for tbl in doc.tables:
            for row in tbl.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    text_parts.append(" | ".join(cells))
        page_count = max(1, len(text_parts) // 25)
    elif ext == ".pptx":
        from pptx import Presentation

        prs = Presentation(io.BytesIO(file_bytes))
        page_count = len(prs.slides)
        for idx, slide in enumerate(prs.slides, start=1):
            if idx > 40:
                break
            slide_lines = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_lines.append(shape.text.strip())
            if slide_lines:
                text_parts.append(f"[Slide {idx}]\n" + "\n".join(slide_lines))
    elif ext in (".txt", ".md", ".csv"):
        text_parts.append(file_bytes.decode("utf-8", errors="replace"))
        page_count = 1
    else:
        raise ValueError(f"Định dạng `{ext}` chưa được hỗ trợ. Hãy dùng PDF, DOCX, PPTX, TXT, MD hoặc ảnh PNG/JPG.")

    combined = "\n\n".join(text_parts).strip()
    truncated = False
    if len(combined) > max_chars:
        combined = combined[:max_chars] + "\n\n...[Đã rút gọn bớt để vừa giới hạn miễn phí; hãy hỏi theo từng phần nếu tài liệu dài]"
        truncated = True

    # If PDF is scanned (very little extracted text) and <= 10 MB, keep raw PDF bytes for Gemini multimodal fallback
    raw_pdf_bytes = file_bytes if (ext == ".pdf" and len(combined) < 200 and len(file_bytes) <= 10 * 1024 * 1024) else None

    return {
        "kind": "document",
        "filename": filename,
        "ext": ext,
        "pages": page_count,
        "text": combined,
        "truncated": truncated,
        "raw_pdf_bytes": raw_pdf_bytes,
        "source_label": f"TÀI LIỆU TẢI LÊN: {filename}",
    }


def sanitize_svg(svg_code: str) -> str:
    """Strip scripts and inline event handlers before rendering AI-generated SVG diagrams."""
    cleaned = re.sub(r"<script\b[^>]*>.*?</script>", "", svg_code, flags=re.S | re.I)
    cleaned = re.sub(r"\son\w+\s*=\s*(['\"]).*?\1", "", cleaned, flags=re.S | re.I)
    cleaned = re.sub(r"javascript:", "", cleaned, flags=re.I)
    return cleaned.strip()
