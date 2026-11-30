from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from customs_copilot.schemas.documents import (
    BillOfLading,
    BoundingBox,
    CommercialInvoice,
    PackingList,
)
from customs_copilot.schemas.documents import (
    DocumentType as DocumentType,
)

DetectedDocumentType = DocumentType | Literal["unknown"]
ParsedDocumentModel = CommercialInvoice | PackingList | BillOfLading


class ClassificationResult(BaseModel):
    doc_type: DetectedDocumentType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class FieldEvidence(BaseModel):
    field_path: str
    value: str
    bbox: BoundingBox
    snippet: str


class ExtractedDocument(BaseModel):
    filename: str
    doc_type: DetectedDocumentType
    classification_confidence: float
    parser_used: str
    page_count: int
    data: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, FieldEvidence] = Field(default_factory=dict)
