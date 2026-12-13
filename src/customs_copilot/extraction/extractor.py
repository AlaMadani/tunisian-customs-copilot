from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from customs_copilot.extraction.classifier import classify_document
from customs_copilot.extraction.models import (
    DetectedDocumentType,
    ExtractedDocument,
    FieldEvidence,
    ParsedDocumentModel,
)
from customs_copilot.extraction.pdf_renderer import render_pdf_to_pngs
from customs_copilot.providers.base import ModelProvider, ParsedBlock
from customs_copilot.schemas.documents import (
    BillOfLading,
    BoundingBox,
    CommercialInvoice,
    DocumentType,
    PackingList,
)

SCHEMA_BY_DOC_TYPE: dict[DocumentType, type[ParsedDocumentModel]] = {
    "commercial_invoice": CommercialInvoice,
    "packing_list": PackingList,
    "bill_of_lading": BillOfLading,
}


def _flatten_scalar_fields(data: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for k, v in data.items():
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(_flatten_scalar_fields(v, path))
        elif isinstance(v, list):
            for idx, item in enumerate(v):
                if isinstance(item, dict):
                    flat.update(_flatten_scalar_fields(item, f"{path}[{idx}]"))
                elif item is not None:
                    flat[f"{path}[{idx}]"] = str(item)
        elif v is not None and str(v).strip():
            flat[path] = str(v).strip()
    return flat


def _block_to_bbox(block: ParsedBlock) -> BoundingBox | None:
    if block.xmin >= block.xmax or block.ymin >= block.ymax:
        return None
    return BoundingBox(
        page=block.page,
        xmin=block.xmin,
        ymin=block.ymin,
        xmax=block.xmax,
        ymax=block.ymax,
    )


def _map_fields_to_evidence(
    extracted_dict: dict[str, Any],
    all_blocks: list[ParsedBlock],
) -> dict[str, FieldEvidence]:
    evidence: dict[str, FieldEvidence] = {}
    for field_path, val in _flatten_scalar_fields(extracted_dict).items():
        if len(val) < 2:
            continue
        needle = val.lower().replace(",", "").replace(" ", "")
        for blk in all_blocks:
            haystack = blk.text.lower().replace(",", "").replace(" ", "")
            if needle in haystack:
                bbox = _block_to_bbox(blk)
                if bbox is not None:
                    evidence[field_path] = FieldEvidence(
                        field_path=field_path,
                        value=val,
                        bbox=bbox,
                        snippet=blk.text[:240],
                    )
                break
    return evidence


async def extract_document_from_pdf(
    pdf_source: bytes | str | Path,
    provider: ModelProvider,
    filename: str | None = None,
    forced_doc_type: DocumentType | None = None,
) -> tuple[ExtractedDocument, ParsedDocumentModel | None, list[bytes]]:
    """Render PDF -> parse pages -> classify -> extract Pydantic schema -> attach bbox evidence."""
    doc_name = filename or (
        Path(pdf_source).name if isinstance(pdf_source, (str, Path)) else "upload.pdf"
    )
    page_pngs = render_pdf_to_pngs(pdf_source)
    if not page_pngs:
        raise ValueError(f"PDF '{doc_name}' produced 0 rendered pages.")

    pages_blocks = await asyncio.gather(
        *(
            provider.parse_page_image(png, page_number=i + 1)
            for i, png in enumerate(page_pngs)
        )
    )
    all_blocks: list[ParsedBlock] = [blk for page in pages_blocks for blk in page]
    parser_used = (
        "vision-fallback"
        if all_blocks and all_blocks[0].block_type == "VisionFallback"
        else "nemotron-3.5-parse"
    )

    doc_type: DetectedDocumentType
    if forced_doc_type is not None:
        doc_type = forced_doc_type
        confidence = 1.0
    else:
        clf = await classify_document(provider, pages_blocks[0], first_page_png=None)
        doc_type = clf.doc_type
        confidence = clf.confidence

    if doc_type == "unknown":
        return (
            ExtractedDocument(
                filename=doc_name,
                doc_type="unknown",
                classification_confidence=confidence,
                parser_used=parser_used,
                page_count=len(page_pngs),
            ),
            None,
            page_pngs,
        )

    schema_cls = SCHEMA_BY_DOC_TYPE[doc_type]
    combined_markdown = "\n\n".join(
        f"=== PAGE {i + 1} ===\n"
        + "\n\n".join(b.text for b in blocks if b.text.strip())
        for i, blocks in enumerate(pages_blocks)
    )
    extraction_prompt = (
        f"Extract all structured fields for this `{doc_type}` document.\n"
        "Pay close attention to HS codes, Incoterms, ISO 4217 currency, net vs. gross weight (kg), "
        "package counts, container numbers, country of origin (ISO 2-3 letter code), and totals.\n"
        "Do NOT fix arithmetic errors printed on the document—extract the exact numbers shown "
        "so downstream deterministic audit rules can catch them.\n"
        "Set `bbox` fields to null (bounding boxes are attached automatically downstream).\n\n"
        f"Parsed Document Content:\n{combined_markdown}"
    )

    typed_model = await provider.extract_structured(
        prompt=extraction_prompt,
        response_model=schema_cls,
        image_bytes=None if combined_markdown.strip() else page_pngs[0],
    )

    data_dict = typed_model.model_dump(mode="json")
    evidence = _map_fields_to_evidence(data_dict, all_blocks)

    meta = ExtractedDocument(
        filename=doc_name,
        doc_type=doc_type,
        classification_confidence=confidence,
        parser_used=parser_used,
        page_count=len(page_pngs),
        data=data_dict,
        evidence=evidence,
    )
    return meta, typed_model, page_pngs
