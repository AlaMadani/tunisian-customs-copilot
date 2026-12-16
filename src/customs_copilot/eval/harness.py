# src/customs_copilot/eval/harness.py
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel, Field

from customs_copilot.graph.workflow import DossierAuditResult


class DossierEvalCase(BaseModel):
    case_id: str
    description: str
    expected_status: str
    expected_rule_ids: list[str] = Field(default_factory=list)
    expected_ngp_by_line: dict[int, str] = Field(default_factory=dict)
    expected_total_duties_tnd: Decimal | None = None
    tax_tolerance_tnd: Decimal = Decimal("5.000")
    max_reextraction_attempts: int = Field(default=2, ge=0)


class DossierCaseScore(BaseModel):
    case_id: str
    passed: bool
    status_match: bool
    expected_status: str
    actual_status: str
    finding_precision: float
    finding_recall: float
    finding_f1: float
    missed_rules: list[str] = Field(default_factory=list)
    false_positive_rules: list[str] = Field(default_factory=list)
    tariff_ngp_accuracy: float
    tariff_hs6_accuracy: float
    tax_within_tolerance: bool | None = None
    tax_abs_error_tnd: Decimal | None = None
    evidence_coverage: float
    retries_used: int
    retries_within_budget: bool


class EvalSuiteSummary(BaseModel):
    total_cases: int
    passed_cases: int
    pass_rate: float
    mean_finding_f1: float
    mean_ngp_accuracy: float
    mean_hs6_accuracy: float
    mean_evidence_coverage: float
    cases: list[DossierCaseScore]


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def _compute_prf(expected: set[str], detected: set[str]) -> tuple[float, float, float]:
    if not expected and not detected:
        return 1.0, 1.0, 1.0
    if not expected:
        return 0.0, 1.0, 0.0
    if not detected:
        return 0.0, 0.0, 0.0
    tp = len(expected & detected)
    precision = tp / len(detected)
    recall = tp / len(expected)
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def evaluate_dossier_result(
    case: DossierEvalCase,
    result: DossierAuditResult | dict[str, Any],
) -> DossierCaseScore:
    """Evaluate one dossier audit result against ground-truth expectations."""
    payload = (
        result.model_dump(mode="json")
        if isinstance(result, DossierAuditResult)
        else result
    )

    actual_status = str(payload.get("status", "UNKNOWN"))
    status_match = actual_status == case.expected_status

    audit_report = payload.get("audit_report")
    report_dict = audit_report if isinstance(audit_report, dict) else {}
    raw_findings = report_dict.get("findings")
    findings = (
        [f for f in raw_findings if isinstance(f, dict)]
        if isinstance(raw_findings, list)
        else []
    )

    expected_rules = set(case.expected_rule_ids)
    detected_rules = {str(f.get("rule_id", "")) for f in findings if f.get("rule_id")}
    precision, recall, f1 = _compute_prf(expected_rules, detected_rules)
    missed_rules = sorted(expected_rules - detected_rules)
    false_positives = sorted(detected_rules - expected_rules)

    # Tariff NGP-10 and HS-6 accuracy
    raw_tariffs = payload.get("hs_classifications")
    tariffs = (
        [t for t in raw_tariffs if isinstance(t, dict)]
        if isinstance(raw_tariffs, list)
        else []
    )
    tariff_by_line: dict[int, str] = {}
    for idx, item in enumerate(tariffs, start=1):
        line_num = int(item.get("line_number", idx))
        ngp = str(
            item.get("recommended_ngp_code") or item.get("ngp_code") or ""
        ).strip()
        tariff_by_line[line_num] = ngp

    if case.expected_ngp_by_line:
        ngp_hits = 0
        hs6_hits = 0
        for line_num, expected_ngp in case.expected_ngp_by_line.items():
            actual_ngp = tariff_by_line.get(line_num, "")
            if actual_ngp == expected_ngp:
                ngp_hits += 1
            if actual_ngp[:6] == expected_ngp[:6] and len(expected_ngp) >= 6:
                hs6_hits += 1
        total_lines = len(case.expected_ngp_by_line)
        tariff_ngp_accuracy = ngp_hits / total_lines
        tariff_hs6_accuracy = hs6_hits / total_lines
    else:
        tariff_ngp_accuracy = 1.0
        tariff_hs6_accuracy = 1.0

    # Tax tolerance check
    tax_within_tolerance: bool | None = None
    tax_abs_error: Decimal | None = None
    if case.expected_total_duties_tnd is not None:
        actual_tax = _to_decimal(report_dict.get("total_estimated_duties_tnd"))
        if actual_tax is None:
            tax_within_tolerance = False
        else:
            tax_abs_error = abs(actual_tax - case.expected_total_duties_tnd)
            tax_within_tolerance = tax_abs_error <= case.tax_tolerance_tnd

    # Visual evidence coverage for CRITICAL findings
    critical_rules = {
        str(f.get("rule_id", ""))
        for f in findings
        if str(f.get("severity", "")).upper() == "CRITICAL" and f.get("rule_id")
    }
    raw_crops = payload.get("evidence_crops")
    crops = (
        [c for c in raw_crops if isinstance(c, dict)]
        if isinstance(raw_crops, list)
        else []
    )
    cropped_rules = {
        str(c.get("rule_id", ""))
        for c in crops
        if c.get("rule_id")
        and isinstance(c.get("image_base64"), str)
        and c["image_base64"]
    }
    if critical_rules:
        evidence_coverage = len(critical_rules & cropped_rules) / len(critical_rules)
    else:
        evidence_coverage = 1.0

    retries_used = int(payload.get("reextraction_attempts", 0))
    retries_within_budget = retries_used <= case.max_reextraction_attempts

    passed = (
        status_match
        and f1 == 1.0
        and tariff_hs6_accuracy == 1.0
        and (tax_within_tolerance is not False)
        and retries_within_budget
    )

    return DossierCaseScore(
        case_id=case.case_id,
        passed=passed,
        status_match=status_match,
        expected_status=case.expected_status,
        actual_status=actual_status,
        finding_precision=round(precision, 4),
        finding_recall=round(recall, 4),
        finding_f1=round(f1, 4),
        missed_rules=missed_rules,
        false_positive_rules=false_positives,
        tariff_ngp_accuracy=round(tariff_ngp_accuracy, 4),
        tariff_hs6_accuracy=round(tariff_hs6_accuracy, 4),
        tax_within_tolerance=tax_within_tolerance,
        tax_abs_error_tnd=tax_abs_error,
        evidence_coverage=round(evidence_coverage, 4),
        retries_used=retries_used,
        retries_within_budget=retries_within_budget,
    )


def summarize_eval_scores(scores: list[DossierCaseScore]) -> EvalSuiteSummary:
    """Aggregate case-level scores into a suite summary."""
    total = len(scores)
    if total == 0:
        return EvalSuiteSummary(
            total_cases=0,
            passed_cases=0,
            pass_rate=0.0,
            mean_finding_f1=0.0,
            mean_ngp_accuracy=0.0,
            mean_hs6_accuracy=0.0,
            mean_evidence_coverage=0.0,
            cases=[],
        )
    passed_cases = sum(1 for s in scores if s.passed)
    return EvalSuiteSummary(
        total_cases=total,
        passed_cases=passed_cases,
        pass_rate=round(passed_cases / total, 4),
        mean_finding_f1=round(sum(s.finding_f1 for s in scores) / total, 4),
        mean_ngp_accuracy=round(sum(s.tariff_ngp_accuracy for s in scores) / total, 4),
        mean_hs6_accuracy=round(sum(s.tariff_hs6_accuracy for s in scores) / total, 4),
        mean_evidence_coverage=round(
            sum(s.evidence_coverage for s in scores) / total, 4
        ),
        cases=scores,
    )


def render_markdown_report(summary: EvalSuiteSummary) -> str:
    """Format an evaluation suite summary as a Markdown scorecard."""
    lines = [
        "## Pre-Audit Evaluation Scorecard",
        "",
        f"- **Cases Passed:** {summary.passed_cases}/{summary.total_cases} ({summary.pass_rate:.1%})",
        f"- **Mean Discrepancy F1:** {summary.mean_finding_f1:.3f}",
        f"- **Mean NGP-10 Accuracy:** {summary.mean_ngp_accuracy:.1%}",
        f"- **Mean HS-6 Accuracy:** {summary.mean_hs6_accuracy:.1%}",
        f"- **Mean Visual Evidence Coverage:** {summary.mean_evidence_coverage:.1%}",
        "",
        "| Case | Pass | Status | Rule F1 | NGP-10 | HS-6 | Tax Err (TND) | Evidence | Retries |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in summary.cases:
        tax_str = (
            f"{c.tax_abs_error_tnd:.3f}" if c.tax_abs_error_tnd is not None else "—"
        )
        lines.append(
            f"| `{c.case_id}` | {'PASS' if c.passed else 'FAIL'} | `{c.actual_status}` "
            f"| {c.finding_f1:.3f} | {c.tariff_ngp_accuracy:.0%} | {c.tariff_hs6_accuracy:.0%} "
            f"| {tax_str} | {c.evidence_coverage:.0%} | {c.retries_used} |"
        )
    return "\n".join(lines)
