from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from customs_copilot.extraction.models import ExtractedDocument
from customs_copilot.schemas.audit import AuditReport
from customs_copilot.schemas.documents import BoundingBox, DossierDocuments
from customs_copilot.schemas.tariff import HSClassificationResult

DossierReviewStatus = Literal[
    "BLOCKED_CRITICAL_ERRORS",
    "NEEDS_HUMAN_REVIEW",
    "READY_FOR_DECLARANT_SIGN_OFF",
]


class EvidenceCrop(BaseModel):
    rule_id: str
    field_path: str
    bbox: BoundingBox
    image_base64: str = Field(
        description="PNG base64 crop of the flagged document region"
    )


class DossierAuditResult(BaseModel):
    dossier_id: str
    status: DossierReviewStatus
    documents: DossierDocuments
    extracted_metadata: list[ExtractedDocument]
    hs_classifications: list[HSClassificationResult]
    audit_report: AuditReport
    evidence_crops: list[EvidenceCrop] = Field(default_factory=list)
    reextraction_attempts: int = 0
    execution_trace: list[str] = Field(default_factory=list)
    requires_human_verification: Literal[True] = True
