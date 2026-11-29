from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from PIL import Image

from customs_copilot.schemas.documents import BoundingBox

from typing import Any
import fitz


def render_pdf_to_pngs(
    pdf_source: bytes | str | Path,
    dpi: int = 250,
    max_dimension: int = 2048,
    max_pages: int = 12,
) -> list[bytes]:
    """Render each PDF page to PNG bytes using PyMuPDF, capped at max_dimension."""
    pdf_bytes = (
        Path(pdf_source).read_bytes()
        if isinstance(pdf_source, (str, Path))
        else pdf_source
    )
    doc: Any = fitz.Document(stream=pdf_bytes, filetype="pdf")
    zoom = dpi / 72.0
    matrix: Any = fitz.Matrix(zoom, zoom)
    pages_png: list[bytes] = []

    try:
        total = min(len(doc), max_pages)
        for idx in range(total):
            page = doc[idx]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            pil_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

            if max(pil_img.size) > max_dimension:
                pil_img.thumbnail(
                    (max_dimension, max_dimension), Image.Resampling.LANCZOS
                )

            buf = io.BytesIO()
            pil_img.save(buf, format="PNG", optimize=True)
            pages_png.append(buf.getvalue())
    finally:
        doc.close()

    return pages_png


def crop_evidence_bbox(
    page_png: bytes,
    bbox: BoundingBox,
    padding_ratio: float = 0.015,
) -> bytes:
    """Crop a normalized BoundingBox region from a rendered page PNG."""
    img = Image.open(io.BytesIO(page_png)).convert("RGB")
    w, h = img.size

    px1 = max(0, int((bbox.xmin - padding_ratio) * w))
    py1 = max(0, int((bbox.ymin - padding_ratio) * h))
    px2 = min(w, int((bbox.xmax + padding_ratio) * w))
    py2 = min(h, int((bbox.ymax + padding_ratio) * h))

    if px2 - px1 < 10 or py2 - py1 < 10:
        return page_png

    cropped = img.crop((px1, py1, px2, py2))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()
