import re
from decimal import Decimal

from customs_copilot.schemas.audit import AuditFinding
from customs_copilot.schemas.documents import DossierDocuments

PRE_CIF_INCOTERMS = {"EXW", "FCA", "FAS", "FOB"}
INSURANCE_MISSING_INCOTERMS = {"CFR", "CPT"}
HS_CODE_PATTERN = re.compile(r"^\d{6}(\d{2})?(\d{2})?(\d)?$")


def _normalize_ref(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def check_invoice_line_math(
    dossier: DossierDocuments,
    amount_tolerance: Decimal,
) -> list[AuditFinding]:
    """R01: Verify quantity * unit_price == line_total for every invoice line."""
    findings: list[AuditFinding] = []
    for item in dossier.invoice.line_items:
        expected = item.quantity * item.unit_price
        diff = abs(expected - item.line_total)
        if diff > amount_tolerance:
            findings.append(
                AuditFinding(
                    rule_id="R01_LINE_MATH",
                    severity="CRITICAL",
                    field_path=f"invoice.line_items[{item.line_number - 1}].line_total",
                    message=(
                        f"Line {item.line_number} arithmetic mismatch: "
                        f"{item.quantity} x {item.unit_price} = {expected:.2f}, "
                        f"but document declares {item.line_total:.2f}."
                    ),
                    expected_value=f"{expected:.2f}",
                    actual_value=f"{item.line_total:.2f}",
                    reextractable=True,
                    bbox=item.bbox,
                )
            )
    return findings


def check_invoice_grand_total(
    dossier: DossierDocuments,
    amount_tolerance: Decimal,
) -> list[AuditFinding]:
    """R02: Verify declared_total matches sum(lines) or sum(lines) + freight + insurance."""
    inv = dossier.invoice
    lines_sum = sum((item.line_total for item in inv.line_items), Decimal("0.00"))
    with_charges = lines_sum + inv.freight_cost + inv.insurance_cost

    matches_lines = abs(lines_sum - inv.declared_total) <= amount_tolerance
    matches_with_charges = abs(with_charges - inv.declared_total) <= amount_tolerance

    if not (matches_lines or matches_with_charges):
        return [
            AuditFinding(
                rule_id="R02_INVOICE_TOTAL",
                severity="CRITICAL",
                field_path="invoice.declared_total",
                message=(
                    f"Declared invoice total ({inv.declared_total:.2f}) matches neither "
                    f"line sum ({lines_sum:.2f}) nor line sum + freight/insurance "
                    f"({with_charges:.2f})."
                ),
                expected_value=f"{with_charges:.2f}",
                actual_value=f"{inv.declared_total:.2f}",
                reextractable=True,
            )
        ]
    return []


def check_packing_list_weights(dossier: DossierDocuments) -> list[AuditFinding]:
    """R03: Net weight can never physically exceed gross weight."""
    pl = dossier.packing_list
    if pl is None:
        return []
    if pl.total_net_weight_kg > pl.total_gross_weight_kg:
        return [
            AuditFinding(
                rule_id="R03_NET_EXCEEDS_GROSS",
                severity="CRITICAL",
                field_path="packing_list.total_net_weight_kg",
                message=(
                    f"Net weight ({pl.total_net_weight_kg} kg) exceeds "
                    f"gross weight ({pl.total_gross_weight_kg} kg)."
                ),
                expected_value=f"<= {pl.total_gross_weight_kg}",
                actual_value=str(pl.total_net_weight_kg),
                reextractable=True,
                bbox=pl.bbox,
            )
        ]
    return []


def check_cross_doc_weights_and_packages(
    dossier: DossierDocuments,
    weight_tolerance_pct: Decimal,
) -> list[AuditFinding]:
    """R04 & R05: Reconcile gross weight and package count between Packing List and B/L."""
    pl, bl = dossier.packing_list, dossier.bill_of_lading
    if pl is None or bl is None:
        return []

    findings: list[AuditFinding] = []
    max_weight = max(pl.total_gross_weight_kg, bl.gross_weight_kg)
    rel_diff = abs(pl.total_gross_weight_kg - bl.gross_weight_kg) / max_weight

    if rel_diff > weight_tolerance_pct:
        findings.append(
            AuditFinding(
                rule_id="R04_WEIGHT_PL_VS_BL",
                severity="CRITICAL",
                field_path="bill_of_lading.gross_weight_kg",
                message=(
                    f"Gross weight discrepancy of {rel_diff * 100:.2f}% between "
                    f"Packing List ({pl.total_gross_weight_kg} kg) and "
                    f"B/L ({bl.gross_weight_kg} kg)."
                ),
                expected_value=str(pl.total_gross_weight_kg),
                actual_value=str(bl.gross_weight_kg),
                reextractable=True,
                bbox=bl.bbox,
            )
        )

    if pl.total_packages != bl.total_packages:
        findings.append(
            AuditFinding(
                rule_id="R05_PACKAGE_COUNT_MISMATCH",
                severity="CRITICAL",
                field_path="bill_of_lading.total_packages",
                message=(
                    f"Package count mismatch: Packing List declares {pl.total_packages}, "
                    f"while B/L declares {bl.total_packages}."
                ),
                expected_value=str(pl.total_packages),
                actual_value=str(bl.total_packages),
                reextractable=True,
                bbox=bl.bbox,
            )
        )

    return findings


def check_document_references_and_completeness(
    dossier: DossierDocuments,
) -> list[AuditFinding]:
    """R06-R09: Cross-reference integrity, Incoterm CIF readiness, HS format, missing docs."""
    findings: list[AuditFinding] = []
    inv = dossier.invoice
    pl = dossier.packing_list

    # R06: Packing list invoice reference
    if (
        pl is not None
        and pl.invoice_reference
        and _normalize_ref(pl.invoice_reference) != _normalize_ref(inv.invoice_number)
    ):
        findings.append(
            AuditFinding(
                rule_id="R06_INVOICE_REF_MISMATCH",
                severity="WARNING",
                field_path="packing_list.invoice_reference",
                message=(
                    f"Packing List references invoice '{pl.invoice_reference}', "
                    f"expected '{inv.invoice_number}'."
                ),
                expected_value=inv.invoice_number,
                actual_value=pl.invoice_reference,
                reextractable=True,
                bbox=pl.bbox,
            )
        )

    # R07: Tunisian customs requires CIF valuation (Valeur en Douane)
    if inv.incoterm in PRE_CIF_INCOTERMS and inv.freight_cost == Decimal("0.00"):
        findings.append(
            AuditFinding(
                rule_id="R07_MISSING_CIF_FREIGHT",
                severity="WARNING",
                field_path="invoice.freight_cost",
                message=(
                    f"Incoterm is {inv.incoterm} with 0.00 freight cost. "
                    "Tunisian customs valuation requires freight & insurance "
                    "to establish CIF value."
                ),
                expected_value="> 0.00",
                actual_value="0.00",
                reextractable=False,
            )
        )
    elif inv.incoterm in INSURANCE_MISSING_INCOTERMS and inv.insurance_cost == Decimal("0.00"):
        findings.append(
            AuditFinding(
                rule_id="R07_MISSING_CIF_INSURANCE",
                severity="INFO",
                field_path="invoice.insurance_cost",
                message=(
                    f"Incoterm is {inv.incoterm} with 0.00 insurance cost. "
                    "Confirm local marine insurance certificate for CIF customs base."
                ),
                reextractable=False,
            )
        )

    # R08: Declared HS / NGP code format validation
    for item in inv.line_items:
        if not item.declared_hs_code:
            findings.append(
                AuditFinding(
                    rule_id="R08_MISSING_HS_CODE",
                    severity="INFO",
                    field_path=f"invoice.line_items[{item.line_number - 1}].declared_hs_code",
                    message=(
                        f"Line {item.line_number} has no declared HS/NGP code; "
                        "Tariff RAG classification required."
                    ),
                    reextractable=False,
                    bbox=item.bbox,
                )
            )
        else:
            cleaned = re.sub(r"[\s.\-]", "", item.declared_hs_code)
            if not HS_CODE_PATTERN.match(cleaned):
                findings.append(
                    AuditFinding(
                        rule_id="R08_INVALID_HS_FORMAT",
                        severity="WARNING",
                        field_path=f"invoice.line_items[{item.line_number - 1}].declared_hs_code",
                        message=(
                            f"Line {item.line_number} HS code '{item.declared_hs_code}' "
                            "is not a valid 6/8/10-digit HS/NGP (or 11-digit NDP) code."
                        ),
                        actual_value=item.declared_hs_code,
                        reextractable=True,
                        bbox=item.bbox,
                    )
                )

    # R09: Supporting document completeness
    if pl is None:
        findings.append(
            AuditFinding(
                rule_id="R09_MISSING_PACKING_LIST",
                severity="WARNING",
                field_path="packing_list",
                message="Packing List is missing from dossier; net/gross weight checks skipped.",
                reextractable=False,
            )
        )
    if dossier.bill_of_lading is None:
        findings.append(
            AuditFinding(
                rule_id="R09_MISSING_BILL_OF_LADING",
                severity="WARNING",
                field_path="bill_of_lading",
                message=(
                    "Bill of Lading is missing from dossier; "
                    "carrier weight/package cross-check skipped."
                ),
                reextractable=False,
            )
        )

    return findings
