from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel

from customs_copilot.config.settings import Settings
from customs_copilot.extraction.classifier import ClassificationResult
from customs_copilot.graph.workflow import run_dossier_pipeline
from customs_copilot.providers.base import ParsedBlock
from customs_copilot.rag.tariff_index import TariffHybridIndex
from customs_copilot.schemas.documents import (
    BillOfLading,
    CommercialInvoice,
    InvoiceLineItem,
    PackingList,
)

T = TypeVar("T", bound=BaseModel)


class _ScriptedDossierProvider:
    """Deterministic mock provider simulating extraction, RAG, and targeted re-extraction."""

    def __init__(self, *, fix_total_on_reextract: bool) -> None:
        self.fix_total_on_reextract = fix_total_on_reextract
        self.invoice_calls = 0
        self._clf_calls = 0

    async def parse_page_image(
        self, image_bytes: bytes, page_number: int
    ) -> list[ParsedBlock]:
        return [
            ParsedBlock(
                block_type="Table",
                text="INV-2026-0842 15800.00 12500.00 1420.0 1580.0 8413702100",
                page=page_number,
                xmin=0.05,
                ymin=0.10,
                xmax=0.95,
                ymax=0.80,
            )
        ]

    async def extract_structured(
        self,
        prompt: str,
        response_model: type[T],
        image_bytes: bytes | None = None,
        system_prompt: str | None = None,
    ) -> T:
        if response_model is ClassificationResult:
            doc_types = ["bill_of_lading", "commercial_invoice", "packing_list"]
            doc_type = doc_types[self._clf_calls % len(doc_types)]
            self._clf_calls += 1
            return response_model.model_validate(
                {
                    "doc_type": doc_type,
                    "confidence": 0.99,
                    "reasoning": "Mock classification",
                }
            )

        if response_model is CommercialInvoice:
            self.invoice_calls += 1
            # First pass has an OCR typo (15800.00 instead of 15200.00)
            declared_total = (
                Decimal("15200.00")
                if (self.fix_total_on_reextract and self.invoice_calls > 1)
                else Decimal("15800.00")
            )
            inv = CommercialInvoice(
                invoice_number="INV-2026-0842",
                invoice_date=date(2026, 11, 18),
                exporter_name="MECCANICA MILANO S.R.L.",
                importer_name="STE TUNISIENNE INDUSTRIE SARL",
                currency="EUR",
                incoterm="CIF",
                freight_cost=Decimal("850.00"),
                insurance_cost=Decimal("150.00"),
                declared_total=declared_total,
                line_items=[
                    InvoiceLineItem(
                        line_number=1,
                        description="Centrifugal Water Pumps",
                        declared_hs_code="8413.70.21",
                        country_of_origin="IT",
                        quantity=Decimal("10"),
                        unit="PCS",
                        unit_price=Decimal("1250.00"),
                        line_total=Decimal("12500.00"),
                    ),
                    InvoiceLineItem(
                        line_number=2,
                        description="Industrial Brass Valves",
                        declared_hs_code="8481.80.81",
                        country_of_origin="IT",
                        quantity=Decimal("20"),
                        unit="PCS",
                        unit_price=Decimal("85.00"),
                        line_total=Decimal("1700.00"),
                    ),
                ],
            )
            return response_model.model_validate(inv.model_dump())

        if response_model is PackingList:
            pl = PackingList(
                packing_list_number="PL-2026-0842",
                invoice_reference="INV-2026-0842",
                total_packages=12,
                total_net_weight_kg=Decimal("1240.0"),
                total_gross_weight_kg=Decimal("1420.0"),
            )
            return response_model.model_validate(pl.model_dump())

        if response_model is BillOfLading:
            bl = BillOfLading(
                bl_number="MSCU-TN-994821",
                port_of_loading="GENOA",
                port_of_discharge="RADES",
                container_numbers=["MSCU4829104"],
                total_packages=12,
                gross_weight_kg=Decimal("1420.0"),
                freight_prepaid=True,
            )
            return response_model.model_validate(bl.model_dump())

        # Tariff LLM selection fallback
        selected = "8481808100" if "Valves" in prompt else "8413702100"
        return response_model.model_validate(
            {
                "selected_ngp_code": selected,
                "confidence": 0.96,
                "reasoning": "Exact NGP match.",
            }
        )

    async def embed_texts(
        self, texts: list[str], input_type: str = "passage"
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for t in texts:
            low = t.lower()
            vectors.append(
                [
                    1.0 if ("pump" in low or "pompe" in low) else 0.0,
                    (
                        1.0
                        if ("valve" in low or "vanne" in low or "robinet" in low)
                        else 0.0
                    ),
                    0.1,
                ]
            )
        return vectors

    async def rerank(
        self, query: str, passages: list[str], top_k: int = 5
    ) -> list[tuple[int, float]]:
        return [(i, 1.0 - i * 0.1) for i in range(min(top_k, len(passages)))]

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_langgraph_self_correction_recovers_ocr_typo(tmp_path: Path) -> None:
    sample_dir = Path("data/samples")
    pdfs = [(p.name, p.read_bytes()) for p in sorted(sample_dir.glob("*.pdf"))]
    assert len(pdfs) == 3, "Run `uv run python scripts/generate_test_pdfs.py` first."

    settings = Settings(nvidia_api_key="test-key", max_reextraction_retries=2)
    index = TariffHybridIndex.from_json_file(
        Path("data/tariff/tunisian_ngp_sample.json"), cache_dir=tmp_path
    )
    provider = _ScriptedDossierProvider(fix_total_on_reextract=True)

    result = await run_dossier_pipeline(
        pdf_inputs=pdfs,
        provider=provider,
        tariff_index=index,
        dossier_id="DOSSIER-SELF-HEAL",
        preferential_eur1=False,
        settings=settings,
    )

    assert result.reextraction_attempts == 1
    assert result.status == "READY_FOR_DECLARANT_SIGN_OFF"
    assert result.audit_report.passed is True
    assert result.requires_human_verification is True
    assert len(result.hs_classifications) == 2
    assert result.audit_report.total_estimated_duties_tnd > Decimal("0.000")


@pytest.mark.asyncio
async def test_langgraph_blocks_persistent_discrepancy_after_max_retries(
    tmp_path: Path,
) -> None:
    sample_dir = Path("data/samples")
    pdfs = [(p.name, p.read_bytes()) for p in sorted(sample_dir.glob("*.pdf"))]

    settings = Settings(nvidia_api_key="test-key", max_reextraction_retries=1)
    index = TariffHybridIndex.from_json_file(
        Path("data/tariff/tunisian_ngp_sample.json"), cache_dir=tmp_path
    )
    provider = _ScriptedDossierProvider(fix_total_on_reextract=False)

    result = await run_dossier_pipeline(
        pdf_inputs=pdfs,
        provider=provider,
        tariff_index=index,
        dossier_id="DOSSIER-BLOCKED",
        settings=settings,
    )

    assert result.reextraction_attempts == 1
    assert result.status == "BLOCKED_CRITICAL_ERRORS"
    assert result.audit_report.passed is False
    assert any(f.rule_id == "R02_INVOICE_TOTAL" for f in result.audit_report.findings)
    assert len(result.evidence_crops) >= 1
