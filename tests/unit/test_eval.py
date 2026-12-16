# tests/unit/test_eval.py
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from customs_copilot.eval.harness import (
    DossierEvalCase,
    evaluate_dossier_result,
    render_markdown_report,
    summarize_eval_scores,
)


def test_evaluate_perfect_clean_dossier() -> None:
    case = DossierEvalCase(
        case_id="CLEAN-01",
        description="Clean dossier with zero discrepancies.",
        expected_status="READY_FOR_DECLARANT_SIGN_OFF",
        expected_rule_ids=[],
        expected_ngp_by_line={1: "8413702100"},
        expected_total_duties_tnd=Decimal("5000.000"),
        max_reextraction_attempts=1,
    )
    result = {
        "dossier_id": "CLEAN-01",
        "status": "READY_FOR_DECLARANT_SIGN_OFF",
        "reextraction_attempts": 0,
        "audit_report": {
            "passed": True,
            "findings": [],
            "total_estimated_duties_tnd": "5000.000",
        },
        "hs_classifications": [
            {"line_number": 1, "recommended_ngp_code": "8413702100"}
        ],
        "evidence_crops": [],
    }
    score = evaluate_dossier_result(case, result)
    assert score.passed is True
    assert score.finding_f1 == 1.0
    assert score.tariff_ngp_accuracy == 1.0
    assert score.evidence_coverage == 1.0
    assert score.tax_within_tolerance is True


def test_evaluate_detects_missed_rule_and_tax_drift() -> None:
    case = DossierEvalCase(
        case_id="DRIFT-01",
        description="Missed critical rule and tax error above tolerance.",
        expected_status="BLOCKED_CRITICAL_ERRORS",
        expected_rule_ids=["R02_INVOICE_TOTAL", "R04_WEIGHT_PL_VS_BL"],
        expected_ngp_by_line={1: "8413702100"},
        expected_total_duties_tnd=Decimal("18638.497"),
        tax_tolerance_tnd=Decimal("1.000"),
    )
    result = {
        "dossier_id": "DRIFT-01",
        "status": "BLOCKED_CRITICAL_ERRORS",
        "reextraction_attempts": 2,
        "audit_report": {
            "passed": False,
            "findings": [{"rule_id": "R02_INVOICE_TOTAL", "severity": "CRITICAL"}],
            "total_estimated_duties_tnd": "18700.000",
        },
        "hs_classifications": [
            {"line_number": 1, "recommended_ngp_code": "8413709999"}
        ],
        "evidence_crops": [
            {"rule_id": "R02_INVOICE_TOTAL", "image_base64": "ZmFrZQ=="}
        ],
    }
    score = evaluate_dossier_result(case, result)
    assert score.passed is False
    assert score.missed_rules == ["R04_WEIGHT_PL_VS_BL"]
    assert score.finding_recall == 0.5
    assert score.tariff_ngp_accuracy == 0.0
    assert score.tariff_hs6_accuracy == 1.0
    assert score.tax_within_tolerance is False
    assert score.evidence_coverage == 1.0

    summary = summarize_eval_scores([score])
    md = render_markdown_report(summary)
    assert "DRIFT-01" in md
    assert "FAIL" in md


def test_benchmark_passes_against_cached_demo_result() -> None:
    cache_path = Path("data/samples/cached_demo_result.json")
    bench_path = Path("data/eval/dossier_benchmark.json")
    if not cache_path.is_file() or not bench_path.is_file():
        return

    cases = [
        DossierEvalCase.model_validate(item)
        for item in json.loads(bench_path.read_text(encoding="utf-8"))
    ]
    cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
    scores = [evaluate_dossier_result(case, cached_payload) for case in cases]
    summary = summarize_eval_scores(scores)
    assert summary.passed_cases == summary.total_cases
    assert summary.mean_finding_f1 == 1.0
