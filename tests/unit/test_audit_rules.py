from decimal import Decimal

import pytest

from customs_copilot.audit import run_deterministic_audit
from customs_copilot.schemas import (
    BillOfLading,
    CommercialInvoice,
    DossierDocuments,
    Incoterm,
    InvoiceLineItem,
    PackingList,
)


def _build_clean_dossier(
    *,
    incoterm: Incoterm = "CIF",
    freight_cost: Decimal = Decimal("150.00"),
    insurance_cost: Decimal = Decimal("50.00"),
    declared_total: Decimal = Decimal("1450.00"),
    line_total: Decimal = Decimal("1250.00"),
    declared_hs_code: str | None = "8471.30.00.00",
    pl_net_kg: Decimal = Decimal("450.00"),
    pl_gross_kg: Decimal = Decimal("500.00"),
    bl_gross_kg: Decimal = Decimal("500.00"),
    pl_packages: int = 10,
    bl_packages: int = 10,
) -> DossierDocuments:
    invoice = CommercialInvoice(
        invoice_number="INV-2026-042",
        exporter_name="Marseille Tech SAS",
        importer_name="Tunis Automation SARL",
        currency="EUR",
        incoterm=incoterm,
        freight_cost=freight_cost,
        insurance_cost=insurance_cost,
        declared_total=declared_total,
        line_items=[
            InvoiceLineItem(
                line_number=1,
                description="Industrial PLC controller",
                declared_hs_code=declared_hs_code,
                country_of_origin="FR",
                quantity=Decimal("10"),
                unit="PCS",
                unit_price=Decimal("125.00"),
                line_total=line_total,
            )
        ],
    )
    packing_list = PackingList(
        packing_list_number="PL-2026-042",
        invoice_reference="INV-2026-042",
        total_packages=pl_packages,
        total_net_weight_kg=pl_net_kg,
        total_gross_weight_kg=pl_gross_kg,
    )
    bill_of_lading = BillOfLading(
        bl_number="MSCU-889911",
        port_of_loading="FRMRS",
        port_of_discharge="TNRAD",
        total_packages=bl_packages,
        gross_weight_kg=bl_gross_kg,
    )
    return DossierDocuments(
        invoice=invoice,
        packing_list=packing_list,
        bill_of_lading=bill_of_lading,
    )


def test_clean_three_document_dossier_passes() -> None:
    report = run_deterministic_audit(_build_clean_dossier())

    assert report.passed is True
    assert not any(f.severity == "CRITICAL" for f in report.findings)
    assert report.findings == []


def test_r01_line_math_mismatch_triggers_critical_reextractable() -> None:
    dossier = _build_clean_dossier(
        line_total=Decimal("1350.00"),
        declared_total=Decimal("1550.00"),
    )
    report = run_deterministic_audit(dossier)

    assert report.passed is False
    r01 = [f for f in report.findings if f.rule_id == "R01_LINE_MATH"]
    assert len(r01) == 1
    assert r01[0].severity == "CRITICAL"
    assert r01[0].reextractable is True
    assert r01[0].expected_value == "1250.00"
    assert r01[0].actual_value == "1350.00"


@pytest.mark.parametrize(
    ("declared_total", "should_fail"),
    [
        (Decimal("1250.00"), False),  # equals sum(lines)
        (Decimal("1450.00"), False),  # equals sum(lines) + freight + insurance
        (Decimal("1500.00"), True),  # matches neither
    ],
)
def test_r02_invoice_grand_total_modes(
    declared_total: Decimal,
    should_fail: bool,
) -> None:
    dossier = _build_clean_dossier(declared_total=declared_total)
    report = run_deterministic_audit(dossier)
    r02 = [f for f in report.findings if f.rule_id == "R02_INVOICE_TOTAL"]

    assert bool(r02) is should_fail
    if should_fail:
        assert report.passed is False
        assert r02[0].severity == "CRITICAL"
        assert r02[0].reextractable is True


def test_r03_net_weight_exceeds_gross_weight_triggers_critical() -> None:
    dossier = _build_clean_dossier(
        pl_net_kg=Decimal("520.00"),
        pl_gross_kg=Decimal("500.00"),
        bl_gross_kg=Decimal("500.00"),
    )
    report = run_deterministic_audit(dossier)

    assert report.passed is False
    r03 = [f for f in report.findings if f.rule_id == "R03_NET_EXCEEDS_GROSS"]
    assert len(r03) == 1
    assert r03[0].severity == "CRITICAL"
    assert r03[0].reextractable is True


def test_r04_weight_pl_vs_bl_boundary_1_9_pct_passes_and_2_1_pct_fails() -> None:
    within_tolerance = _build_clean_dossier(
        pl_net_kg=Decimal("900.00"),
        pl_gross_kg=Decimal("1000.00"),
        bl_gross_kg=Decimal("981.00"),  # 1.9% diff
    )
    ok_report = run_deterministic_audit(within_tolerance)
    assert ok_report.passed is True
    assert not any(f.rule_id == "R04_WEIGHT_PL_VS_BL" for f in ok_report.findings)

    over_tolerance = _build_clean_dossier(
        pl_net_kg=Decimal("900.00"),
        pl_gross_kg=Decimal("1000.00"),
        bl_gross_kg=Decimal("979.00"),  # 2.1% diff
    )
    fail_report = run_deterministic_audit(over_tolerance)
    assert fail_report.passed is False
    r04 = [f for f in fail_report.findings if f.rule_id == "R04_WEIGHT_PL_VS_BL"]
    assert len(r04) == 1
    assert r04[0].severity == "CRITICAL"
    assert r04[0].reextractable is True


def test_r05_package_mismatch_and_r07_missing_cif_freight() -> None:
    dossier = _build_clean_dossier(
        incoterm="FOB",
        freight_cost=Decimal("0.00"),
        insurance_cost=Decimal("0.00"),
        declared_total=Decimal("1250.00"),
        pl_packages=10,
        bl_packages=9,
    )
    report = run_deterministic_audit(dossier)
    rule_ids = {f.rule_id for f in report.findings}

    assert report.passed is False
    assert "R05_PACKAGE_COUNT_MISMATCH" in rule_ids
    assert "R07_MISSING_CIF_FREIGHT" in rule_ids


def test_r08_hs_code_format_validation() -> None:
    valid_report = run_deterministic_audit(_build_clean_dossier(declared_hs_code="8471.30.00.00"))
    assert not any(f.rule_id == "R08_INVALID_HS_FORMAT" for f in valid_report.findings)

    invalid_report = run_deterministic_audit(_build_clean_dossier(declared_hs_code="8471.3X"))
    r08 = [f for f in invalid_report.findings if f.rule_id == "R08_INVALID_HS_FORMAT"]
    assert len(r08) == 1
    assert r08[0].severity == "WARNING"
    assert r08[0].reextractable is True
