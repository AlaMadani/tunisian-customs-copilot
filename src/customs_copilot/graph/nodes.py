from __future__ import annotations

import asyncio
import base64
import logging
from decimal import Decimal

from customs_copilot.audit.engine import run_deterministic_audit
from customs_copilot.config.settings import Settings
from customs_copilot.extraction.extractor import extract_document_from_pdf
from customs_copilot.extraction.models import ExtractedDocument
from customs_copilot.extraction.pdf_renderer import crop_evidence_bbox
from customs_copilot.graph.state import DossierGraphState
from customs_copilot.providers.base import ModelProvider
from customs_copilot.rag.hs_classifier import classify_line_item_hs
from customs_copilot.rag.tariff_index import TariffHybridIndex
from customs_copilot.schemas.audit import AuditFinding, AuditReport
from customs_copilot.schemas.documents import (
    BillOfLading,
    BoundingBox,
    CommercialInvoice,
    DocumentType,
    DossierDocuments,
    PackingList,
)
from customs_copilot.schemas.dossier import (
    DossierAuditResult,
    DossierReviewStatus,
    EvidenceCrop,
)
from customs_copilot.schemas.rag import TariffEntry as TaxTariffEntry
from customs_copilot.schemas.tariff import HSClassificationResult

logger = logging.getLogger(__name__)


def _find_first_bbox(meta: ExtractedDocument, prefix: str = "") -> BoundingBox | None:
    for path, ev in meta.evidence.items():
        if not prefix or path.startswith(prefix):
            return ev.bbox
    return None


def _hydrate_document_bboxes(
    invoice: CommercialInvoice,
    packing_list: PackingList | None,
    bill_of_lading: BillOfLading | None,
    meta_by_type: dict[DocumentType, ExtractedDocument],
) -> DossierDocuments:
    inv_meta = meta_by_type.get("commercial_invoice")
    if inv_meta is not None:
        updated_items = []
        for idx, item in enumerate(invoice.line_items):
            bbox = item.bbox or _find_first_bbox(inv_meta, f"line_items[{idx}]")
            updated_items.append(item.model_copy(update={"bbox": bbox}))
        invoice = invoice.model_copy(update={"line_items": updated_items})

    if packing_list is not None and packing_list.bbox is None:
        pl_meta = meta_by_type.get("packing_list")
        if pl_meta is not None:
            packing_list = packing_list.model_copy(
                update={"bbox": _find_first_bbox(pl_meta)}
            )

    if bill_of_lading is not None and bill_of_lading.bbox is None:
        bl_meta = meta_by_type.get("bill_of_lading")
        if bl_meta is not None:
            bill_of_lading = bill_of_lading.model_copy(
                update={"bbox": _find_first_bbox(bl_meta)}
            )

    return DossierDocuments(
        invoice=invoice,
        packing_list=packing_list,
        bill_of_lading=bill_of_lading,
    )


def _to_tax_tariff_entry(res: HSClassificationResult) -> TaxTariffEntry:
    """Convert percentage rates from Tariff RAG into fractional rates for Day 3 tax_engine."""
    return TaxTariffEntry(
        ngp_code=res.recommended_ngp_code,
        chapter=res.recommended_ngp_code[:2],
        description_fr=res.recommended_description_fr,
        dd_rate=(res.duty_rate_dd / Decimal("100")).quantize(Decimal("0.0001")),
        tva_rate=(res.vat_rate_tva / Decimal("100")).quantize(Decimal("0.0001")),
        fodec_applicable=res.fodec_rate > Decimal("0"),
        legal_note=res.reasoning,
    )


def _doc_type_for_field_path(field_path: str) -> DocumentType:
    if field_path.startswith("packing_list"):
        return "packing_list"
    if field_path.startswith("bill_of_lading"):
        return "bill_of_lading"
    return "commercial_invoice"


def _resolve_finding_bbox(
    finding: AuditFinding,
    meta_by_type: dict[DocumentType, ExtractedDocument],
    page_pngs_by_doc: dict[DocumentType, list[bytes]],
) -> BoundingBox | None:
    """Resolve a finding's bounding box from extracted field evidence, or fall back to page 1."""
    if finding.bbox is not None:
        return finding.bbox

    doc_type = _doc_type_for_field_path(finding.field_path)
    meta = meta_by_type.get(doc_type)
    if meta is not None:
        # Strip leading 'invoice.' / 'packing_list.' / 'bill_of_lading.' prefix
        relative_path = (
            finding.field_path.split(".", 1)[1]
            if "." in finding.field_path
            else finding.field_path
        )
        if relative_path in meta.evidence:
            return meta.evidence[relative_path].bbox
        for path, ev in meta.evidence.items():
            if path.startswith(relative_path):
                return ev.bbox

    if finding.reextractable and page_pngs_by_doc.get(doc_type):
        return BoundingBox(page=1, xmin=0.0, ymin=0.0, xmax=1.0, ymax=1.0)
    return None


class DossierNodes:
    """Dependency-injected LangGraph nodes for the Customs Clearance Copilot."""

    def __init__(
        self,
        provider: ModelProvider,
        tariff_index: TariffHybridIndex,
        settings: Settings,
    ) -> None:
        self._provider = provider
        self._tariff_index = tariff_index
        self._settings = settings

    async def ingest_and_extract(self, state: DossierGraphState) -> DossierGraphState:
        pdf_inputs = state.get("pdf_inputs", [])
        if not pdf_inputs:
            raise ValueError("No PDF documents provided to ingest_and_extract.")

        results = await asyncio.gather(
            *(
                extract_document_from_pdf(pdf_bytes, self._provider, filename=fname)
                for fname, pdf_bytes in pdf_inputs
            )
        )

        invoice: CommercialInvoice | None = None
        packing_list: PackingList | None = None
        bill_of_lading: BillOfLading | None = None
        extracted_metadata: list[ExtractedDocument] = []
        meta_by_type: dict[DocumentType, ExtractedDocument] = {}
        page_pngs_by_doc: dict[DocumentType, list[bytes]] = {}

        for meta, parsed_model, page_pngs in results:
            extracted_metadata.append(meta)
            if isinstance(parsed_model, CommercialInvoice):
                invoice = parsed_model
                meta_by_type["commercial_invoice"] = meta
                page_pngs_by_doc["commercial_invoice"] = page_pngs
            elif isinstance(parsed_model, PackingList):
                packing_list = parsed_model
                meta_by_type["packing_list"] = meta
                page_pngs_by_doc["packing_list"] = page_pngs
            elif isinstance(parsed_model, BillOfLading):
                bill_of_lading = parsed_model
                meta_by_type["bill_of_lading"] = meta
                page_pngs_by_doc["bill_of_lading"] = page_pngs

        if invoice is None:
            raise ValueError("Dossier must include a valid Commercial Invoice.")

        dossier = _hydrate_document_bboxes(
            invoice, packing_list, bill_of_lading, meta_by_type
        )
        trace = list(state.get("trace", []))
        trace.append(
            f"ingest_and_extract: parsed {len(extracted_metadata)} document(s)"
        )

        return {
            "dossier": dossier,
            "extracted_metadata": extracted_metadata,
            "page_pngs_by_doc": page_pngs_by_doc,
            "retry_count": 0,
            "max_retries": state.get(
                "max_retries", self._settings.max_reextraction_retries
            ),
            "trace": trace,
        }

    async def classify_tariffs(self, state: DossierGraphState) -> DossierGraphState:
        dossier = state["dossier"]
        classifications = await asyncio.gather(
            *(
                classify_line_item_hs(item, self._tariff_index, self._provider)
                for item in dossier.invoice.line_items
            )
        )
        trace = list(state.get("trace", []))
        trace.append(
            f"classify_tariffs: classified {len(classifications)} invoice line(s)"
        )
        return {
            "hs_classifications": list(classifications),
            "trace": trace,
        }

    async def deterministic_audit(self, state: DossierGraphState) -> DossierGraphState:
        dossier = state["dossier"]
        hs_results = state.get("hs_classifications", [])
        preferential_eur1 = state.get("preferential_eur1", False)

        tariff_by_line: dict[int, TaxTariffEntry] = {
            res.line_number: _to_tax_tariff_entry(res) for res in hs_results
        }

        report: AuditReport = run_deterministic_audit(
            dossier=dossier,
            tariff_by_line=tariff_by_line,
            weight_tolerance_pct=Decimal(str(self._settings.weight_tolerance_pct)),
            amount_tolerance_abs=Decimal(str(self._settings.amount_tolerance_abs)),
            preferential_eur1=preferential_eur1,
        )

        # Surface HS6 classification mismatches discovered by Hybrid RAG
        extra_findings: list[AuditFinding] = []
        item_by_num = {item.line_number: item for item in dossier.invoice.line_items}
        for res in hs_results:
            if res.matches_declared_hs6 is False:
                item = item_by_num.get(res.line_number)
                extra_findings.append(
                    AuditFinding(
                        rule_id="R10_HS_CLASSIFICATION_MISMATCH",
                        severity="WARNING",
                        field_path=f"invoice.line_items[{res.line_number - 1}].declared_hs_code",
                        message=(
                            f"Line {res.line_number} declared HS '{res.declared_hs_code}' conflicts "
                            f"with recommended Tunisian NGP '{res.recommended_ngp_code}' "
                            f"({res.recommended_description_fr})."
                        ),
                        expected_value=res.recommended_ngp_code,
                        actual_value=res.declared_hs_code,
                        reextractable=False,
                        bbox=item.bbox if item else None,
                    )
                )

        all_findings = [*report.findings, *extra_findings]
        page_pngs_by_doc = state.get("page_pngs_by_doc", {})
        meta_by_type: dict[DocumentType, ExtractedDocument] = {
            m.doc_type: m
            for m in state.get("extracted_metadata", [])
            if m.doc_type != "unknown"
        }
        enriched_findings: list[AuditFinding] = []
        for finding in [*report.findings, *extra_findings]:
            resolved_bbox = _resolve_finding_bbox(
                finding, meta_by_type, page_pngs_by_doc
            )
            if resolved_bbox is not None and finding.bbox is None:
                finding = finding.model_copy(update={"bbox": resolved_bbox})
            enriched_findings.append(finding)
        passed = not any(f.severity == "CRITICAL" for f in enriched_findings)
        final_report = report.model_copy(
            update={"passed": passed, "findings": enriched_findings}
        )

        # Generate PNG evidence crops for findings that have bounding boxes
        page_pngs_by_doc = state.get("page_pngs_by_doc", {})
        crops: list[EvidenceCrop] = []
        for finding in enriched_findings:
            if finding.bbox is None:
                continue
            doc_type = _doc_type_for_field_path(finding.field_path)
            pages = page_pngs_by_doc.get(doc_type, [])
            page_idx = finding.bbox.page - 1
            if 0 <= page_idx < len(pages):
                cropped_png = crop_evidence_bbox(pages[page_idx], finding.bbox)
                crops.append(
                    EvidenceCrop(
                        rule_id=finding.rule_id,
                        field_path=finding.field_path,
                        bbox=finding.bbox,
                        image_base64=base64.b64encode(cropped_png).decode("ascii"),
                    )
                )

        trace = list(state.get("trace", []))
        trace.append(
            f"deterministic_audit (pass #{state.get('retry_count', 0) + 1}): "
            f"passed={passed}, findings={len(all_findings)}"
        )
        return {
            "audit_report": final_report,
            "evidence_crops": crops,
            "trace": trace,
        }

    async def targeted_reextract(self, state: DossierGraphState) -> DossierGraphState:
        """Zoom into bounding boxes of re-extractable CRITICAL findings to rule out OCR misreads."""
        dossier = state["dossier"]
        report = state["audit_report"]
        page_pngs_by_doc = state.get("page_pngs_by_doc", {})
        retry_count = state.get("retry_count", 0) + 1
        trace = list(state.get("trace", []))

        reextractable = [
            f
            for f in report.findings
            if f.severity == "CRITICAL" and f.reextractable and f.bbox is not None
        ]

        updated_dossier = dossier
        for finding in reextractable:
            assert finding.bbox is not None
            doc_type = _doc_type_for_field_path(finding.field_path)
            pages = page_pngs_by_doc.get(doc_type, [])
            page_idx = finding.bbox.page - 1
            if not (0 <= page_idx < len(pages)):
                continue

            cropped_png = crop_evidence_bbox(
                pages[page_idx], finding.bbox, padding_ratio=0.04
            )
            verify_prompt = (
                "A deterministic customs audit flagged a critical discrepancy:\n"
                f"- Rule: {finding.rule_id}\n"
                f"- Field: {finding.field_path}\n"
                f"- Detail: {finding.message}\n\n"
                "Inspect this zoomed-in document crop carefully. If an OCR misread occurred, "
                "return the corrected document JSON; if the printed document genuinely contains "
                "this discrepancy, preserve the exact printed numbers."
            )

            try:
                if doc_type == "commercial_invoice":
                    prompt = (
                        f"{verify_prompt}\n\nCurrent Invoice JSON:\n"
                        f"{updated_dossier.invoice.model_dump_json()}"
                    )
                    new_inv = await self._provider.extract_structured(
                        prompt=prompt,
                        response_model=CommercialInvoice,
                        image_bytes=cropped_png,
                    )
                    updated_dossier = updated_dossier.model_copy(
                        update={"invoice": new_inv}
                    )
                elif (
                    doc_type == "packing_list"
                    and updated_dossier.packing_list is not None
                ):
                    prompt = (
                        f"{verify_prompt}\n\nCurrent Packing List JSON:\n"
                        f"{updated_dossier.packing_list.model_dump_json()}"
                    )
                    new_pl = await self._provider.extract_structured(
                        prompt=prompt,
                        response_model=PackingList,
                        image_bytes=cropped_png,
                    )
                    updated_dossier = updated_dossier.model_copy(
                        update={"packing_list": new_pl}
                    )
                elif (
                    doc_type == "bill_of_lading"
                    and updated_dossier.bill_of_lading is not None
                ):
                    prompt = (
                        f"{verify_prompt}\n\nCurrent Bill of Lading JSON:\n"
                        f"{updated_dossier.bill_of_lading.model_dump_json()}"
                    )
                    new_bl = await self._provider.extract_structured(
                        prompt=prompt,
                        response_model=BillOfLading,
                        image_bytes=cropped_png,
                    )
                    updated_dossier = updated_dossier.model_copy(
                        update={"bill_of_lading": new_bl}
                    )

                trace.append(
                    f"targeted_reextract (attempt {retry_count}): re-verified {finding.field_path}"
                )
            except Exception as exc:
                logger.warning(
                    "Targeted re-extraction failed on %s: %s", finding.field_path, exc
                )
                trace.append(
                    f"targeted_reextract (attempt {retry_count}): fallback kept original on {finding.field_path}"
                )

        return {
            "dossier": updated_dossier,
            "retry_count": retry_count,
            "trace": trace,
        }

    async def finalize_review(self, state: DossierGraphState) -> DossierGraphState:
        report = state["audit_report"]
        trace = list(state.get("trace", []))

        has_critical = any(f.severity == "CRITICAL" for f in report.findings)
        has_warnings = any(f.severity == "WARNING" for f in report.findings)

        status: DossierReviewStatus
        if has_critical:
            status = "BLOCKED_CRITICAL_ERRORS"
        elif has_warnings:
            status = "NEEDS_HUMAN_REVIEW"
        else:
            status = "READY_FOR_DECLARANT_SIGN_OFF"

        trace.append(f"finalize_review: status={status} (human sign-off required)")

        final_result = DossierAuditResult(
            dossier_id=state.get("dossier_id", "DOSSIER-001"),
            status=status,
            documents=state["dossier"],
            extracted_metadata=state.get("extracted_metadata", []),
            hs_classifications=state.get("hs_classifications", []),
            audit_report=report,
            evidence_crops=state.get("evidence_crops", []),
            reextraction_attempts=state.get("retry_count", 0),
            execution_trace=trace,
        )
        return {"final_result": final_result, "trace": trace}
