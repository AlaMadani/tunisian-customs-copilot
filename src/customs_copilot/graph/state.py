from __future__ import annotations

from typing import TypedDict

from customs_copilot.extraction.models import ExtractedDocument
from customs_copilot.schemas.audit import AuditReport
from customs_copilot.schemas.documents import DocumentType, DossierDocuments
from customs_copilot.schemas.dossier import DossierAuditResult, EvidenceCrop
from customs_copilot.schemas.tariff import HSClassificationResult


class DossierGraphState(TypedDict, total=False):
    # Inputs
    dossier_id: str
    pdf_inputs: list[tuple[str, bytes]]  # (filename, pdf_bytes)
    preferential_eur1: bool

    # Working state across nodes
    dossier: DossierDocuments
    extracted_metadata: list[ExtractedDocument]
    page_pngs_by_doc: dict[DocumentType, list[bytes]]
    hs_classifications: list[HSClassificationResult]
    audit_report: AuditReport
    evidence_crops: list[EvidenceCrop]

    # Cyclic self-correction & observability
    retry_count: int
    max_retries: int
    trace: list[str]

    # Final output
    final_result: DossierAuditResult
