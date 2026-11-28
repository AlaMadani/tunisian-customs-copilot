from decimal import Decimal

from customs_copilot.audit.rules import (
    check_cross_doc_weights_and_packages,
    check_document_references_and_completeness,
    check_invoice_grand_total,
    check_invoice_line_math,
    check_packing_list_weights,
)
from customs_copilot.audit.tax_engine import (
    calculate_tunisian_taxes,
    compute_line_cif_tnd,
    quantize_tnd,
)
from customs_copilot.schemas.audit import AuditFinding, AuditReport, TaxBreakdown
from customs_copilot.schemas.documents import DossierDocuments
from customs_copilot.schemas.rag import TariffEntry


def run_deterministic_audit(
    dossier: DossierDocuments,
    tariff_by_line: dict[int, TariffEntry] | None = None,
    *,
    weight_tolerance_pct: Decimal = Decimal("0.02"),
    amount_tolerance_abs: Decimal = Decimal("0.05"),
    fx_rates: dict[str, Decimal] | None = None,
    preferential_eur1: bool = False,
) -> AuditReport:
    """Execute all deterministic customs checks and compute Tunisian duty estimates."""
    findings: list[AuditFinding] = []
    findings.extend(check_invoice_line_math(dossier, amount_tolerance_abs))
    findings.extend(check_invoice_grand_total(dossier, amount_tolerance_abs))
    findings.extend(check_packing_list_weights(dossier))
    findings.extend(check_cross_doc_weights_and_packages(dossier, weight_tolerance_pct))
    findings.extend(check_document_references_and_completeness(dossier))

    tax_estimates: list[TaxBreakdown] = []
    if tariff_by_line:
        for item in dossier.invoice.line_items:
            tariff = tariff_by_line.get(item.line_number)
            if tariff is None:
                continue
            cif_tnd = compute_line_cif_tnd(dossier.invoice, item, fx_rates=fx_rates)
            tax_estimates.append(
                calculate_tunisian_taxes(
                    cif_value_tnd=cif_tnd,
                    tariff=tariff,
                    preferential_eur1=preferential_eur1,
                )
            )

    total_duties = quantize_tnd(sum((t.total_duties_tnd for t in tax_estimates), Decimal("0.000")))
    passed = not any(f.severity == "CRITICAL" for f in findings)

    return AuditReport(
        passed=passed,
        findings=findings,
        tax_estimates=tax_estimates,
        total_estimated_duties_tnd=total_duties,
    )
