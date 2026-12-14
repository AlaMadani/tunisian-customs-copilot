# tests/unit/test_ui.py
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image

from customs_copilot.api.app import create_app
from customs_copilot.config.settings import Settings
from customs_copilot.rag.tariff_index import TariffHybridIndex
from customs_copilot.ui.formatters import format_dossier_view, format_signoff_receipt
from customs_copilot.ui.gradio_app import build_gradio_blocks


def _make_tiny_png_b64() -> str:
    img = Image.new("RGB", (32, 16), color=(220, 38, 38))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_format_dossier_view_renders_tables_crops_and_banner() -> None:
    payload = {
        "cached": True,
        "elapsed_ms": 14,
        "result": {
            "dossier_id": "DEMO-TEST-01",
            "status": "BLOCKED_CRITICAL_ERRORS",
            "reextraction_attempts": 2,
            "audit_report": {
                "passed": False,
                "findings": [
                    {
                        "severity": "CRITICAL",
                        "rule_id": "R02_INVOICE_TOTAL",
                        "field_path": "invoice.declared_total",
                        "message": "Invoice total mismatch.",
                        "reextractable": True,
                    }
                ],
            },
            "tariff_classifications": [
                {
                    "line_number": 1,
                    "description": "Centrifugal Water Pumps",
                    "declared_hs_code": "841370",
                    "ngp_code": "8413702100",
                    "dd_rate": 0.15,
                    "tva_rate": 0.19,
                    "hs6_match": True,
                    "justification": "Matches NGP centrifugal pump heading.",
                }
            ],
            "tax_calculation": {
                "total_cif_tnd": "45000.000",
                "total_dd_tnd": "6750.000",
                "total_fodec_tnd": "450.000",
                "total_tva_tnd": "9918.000",
                "total_rpd_tnd": "513.540",
                "total_duties_and_taxes_tnd": "17631.540",
                "line_items": [],
            },
            "evidence_crops": [
                {
                    "rule_id": "R02_INVOICE_TOTAL",
                    "field_path": "invoice.declared_total",
                    "doc_type": "commercial_invoice",
                    "page": 1,
                    "image_base64": _make_tiny_png_b64(),
                }
            ],
            "execution_trace": [
                "ingest_and_extract",
                "deterministic_audit",
                "finalize_review",
            ],
        },
    }

    view = format_dossier_view(payload)
    assert view.dossier_id == "DEMO-TEST-01"
    assert view.status == "BLOCKED_CRITICAL_ERRORS"
    assert "BLOCKED" in view.banner_html
    assert "17,631.540 TND" in view.banner_html
    assert view.findings_rows[0][1] == "R02_INVOICE_TOTAL"
    assert view.tariff_rows[0][3] == "8413702100"
    assert view.tax_rows[-1][0] == "TOTAL"
    assert len(view.evidence_gallery) == 1
    img, caption = view.evidence_gallery[0]
    assert img.size == (32, 16)
    assert "R02_INVOICE_TOTAL" in caption
    assert "ingest_and_extract" in view.trace_markdown


def test_format_dossier_view_compatible_with_cached_demo_json() -> None:
    cache_file = Path("data/samples/cached_demo_result.json")
    if not cache_file.is_file():
        return
    cached_result = json.loads(cache_file.read_text(encoding="utf-8"))
    view = format_dossier_view(
        {"cached": True, "elapsed_ms": 5, "result": cached_result}
    )

    assert view.dossier_id == "DEMO-DOSSIER-2026-0842"
    assert view.findings_rows
    assert view.tariff_rows
    assert view.tax_rows[-1][0] == "TOTAL"
    assert view.tax_rows[-1][-1] != "—"


def test_format_signoff_receipt() -> None:
    md = format_signoff_receipt(
        {
            "dossier_id": "D-42",
            "decision": "APPROVED",
            "declarant_name": "Amine Ben Ali",
            "signed_at": "2026-12-13T20:00:00Z",
            "override_reason": "Amended supplier invoice verified at Port of Rades.",
            "notes": "Cleared on channel green.",
        }
    )
    assert "APPROVED" in md
    assert "Amine Ben Ali" in md
    assert "Port of Rades" in md


def test_gradio_blocks_builds_cleanly(tmp_path: Path) -> None:
    settings = Settings(
        nvidia_api_key="test-key",
        sample_cache_path=tmp_path / "demo.json",
    )
    index = TariffHybridIndex.from_json_file(
        Path("data/tariff/tunisian_ngp_sample.json"), cache_dir=tmp_path
    )
    api_app = create_app(settings=settings, tariff_index=index)
    blocks = build_gradio_blocks(api_app)
    assert blocks.title == "Tunisian Customs Clearance Pre-Audit Copilot"
