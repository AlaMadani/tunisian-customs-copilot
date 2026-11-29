# tests/unit/test_extraction.py
from pathlib import Path

from customs_copilot.extraction.pdf_renderer import (
    crop_evidence_bbox,
    render_pdf_to_pngs,
)
from customs_copilot.providers.nvidia_nim import parse_nemotron_markup
from customs_copilot.schemas.documents import BoundingBox


def test_parse_nemotron_markup_extracts_bboxes_and_classes() -> None:
    raw = (
        "<x_0.10><y_0.05>COMMERCIAL INVOICE<x_0.60><y_0.12><class_Title>"
        "<x_0.10><y_0.20>Invoice No: INV-2026-0842<x_0.55><y_0.25><class_Text>"
    )
    blocks = parse_nemotron_markup(raw, page_number=1)
    assert len(blocks) == 2
    assert blocks[0].block_type == "Title"
    assert (blocks[0].xmin, blocks[0].ymin, blocks[0].xmax, blocks[0].ymax) == (
        0.10,
        0.05,
        0.60,
        0.12,
    )
    assert "INV-2026-0842" in blocks[1].text


def test_pdf_render_and_crop_roundtrip() -> None:
    pdf_path = Path("data/samples/invoice_01.pdf")
    assert pdf_path.exists(), "Run `uv run python scripts/generate_test_pdfs.py` first."

    pngs = render_pdf_to_pngs(pdf_path, dpi=150)
    assert len(pngs) == 1
    assert pngs[0].startswith(b"\x89PNG")

    cropped = crop_evidence_bbox(
        pngs[0], BoundingBox(page=1, xmin=0.05, ymin=0.05, xmax=0.50, ymax=0.25)
    )
    assert cropped.startswith(b"\x89PNG")
    assert len(cropped) < len(pngs[0])
