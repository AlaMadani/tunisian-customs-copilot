from decimal import Decimal

from customs_copilot.audit import (
    calculate_tunisian_taxes,
    compute_line_cif_tnd,
    run_deterministic_audit,
)
from customs_copilot.schemas import (
    CommercialInvoice,
    DossierDocuments,
    InvoiceLineItem,
    TariffEntry,
)


def _industrial_tariff() -> TariffEntry:
    return TariffEntry(
        ngp_code="8413702100",
        chapter="84",
        description_fr="Pompes centrifuges industrielles",
        dd_rate=Decimal("0.20"),
        tva_rate=Decimal("0.19"),
        fodec_applicable=True,
    )


def test_standard_industrial_import_cascade() -> None:
    result = calculate_tunisian_taxes(
        cif_value_tnd=Decimal("10000.000"),
        tariff=_industrial_tariff(),
    )

    assert result.dd_amount_tnd == Decimal("2000.000")
    assert result.fodec_amount_tnd == Decimal("100.000")
    assert result.tva_amount_tnd == Decimal("2299.000")
    assert result.rpd_amount_tnd == Decimal("131.970")
    assert result.total_duties_tnd == Decimal("4530.970")


def test_small_shipment_clamps_rpd_to_six_tnd_minimum() -> None:
    tariff = TariffEntry(
        ngp_code="8504409000",
        chapter="85",
        description_fr="Convertisseurs statiques",
        dd_rate=Decimal("0.00"),
        tva_rate=Decimal("0.19"),
        fodec_applicable=True,
    )
    # CIF = 500 -> FODEC = 5.000, TVA = 95.950, raw 3% RPD = 3.029 -> clamped to 6.000
    result = calculate_tunisian_taxes(cif_value_tnd=Decimal("500.000"), tariff=tariff)

    assert result.dd_amount_tnd == Decimal("0.000")
    assert result.fodec_amount_tnd == Decimal("5.000")
    assert result.tva_amount_tnd == Decimal("95.950")
    assert result.rpd_amount_tnd == Decimal("6.000")
    assert result.total_duties_tnd == Decimal("106.950")


def test_preferential_eur1_zeroes_dd_while_keeping_fodec_tva_rpd() -> None:
    result = calculate_tunisian_taxes(
        cif_value_tnd=Decimal("10000.000"),
        tariff=_industrial_tariff(),
        preferential_eur1=True,
    )

    assert result.dd_rate == Decimal("0.00")
    assert result.dd_amount_tnd == Decimal("0.000")
    assert result.fodec_amount_tnd == Decimal("100.000")
    assert result.tva_amount_tnd == Decimal("1919.000")
    assert result.rpd_amount_tnd == Decimal("60.570")
    assert result.total_duties_tnd == Decimal("2079.570")


def test_proportional_freight_and_insurance_allocation_under_fob() -> None:
    line1 = InvoiceLineItem(
        line_number=1,
        description="Pump housing",
        declared_hs_code="8413702100",
        quantity=Decimal("3"),
        unit_price=Decimal("100.00"),
        line_total=Decimal("300.00"),  # 30% share
    )
    line2 = InvoiceLineItem(
        line_number=2,
        description="Impeller assembly",
        declared_hs_code="8413702100",
        quantity=Decimal("7"),
        unit_price=Decimal("100.00"),
        line_total=Decimal("700.00"),  # 70% share
    )
    invoice = CommercialInvoice(
        invoice_number="INV-FOB-01",
        exporter_name="Lyon Export",
        importer_name="Sfax Import",
        currency="EUR",
        incoterm="FOB",
        freight_cost=Decimal("100.00"),
        insurance_cost=Decimal("20.00"),
        declared_total=Decimal("1120.00"),
        line_items=[line1, line2],
    )

    fx = {"EUR": Decimal("3.350")}
    # Line 1: (300 + 30 + 6) * 3.350 = 1125.600 TND
    # Line 2: (700 + 70 + 14) * 3.350 = 2626.400 TND
    cif_line1 = compute_line_cif_tnd(invoice, line1, fx_rates=fx)
    cif_line2 = compute_line_cif_tnd(invoice, line2, fx_rates=fx)

    assert cif_line1 == Decimal("1125.600")
    assert cif_line2 == Decimal("2626.400")

    # End-to-end check through run_deterministic_audit
    tariff = _industrial_tariff()
    report = run_deterministic_audit(
        DossierDocuments(invoice=invoice),
        tariff_by_line={1: tariff, 2: tariff},
        fx_rates=fx,
    )
    assert len(report.tax_estimates) == 2
    expected_total = (
        report.tax_estimates[0].total_duties_tnd + report.tax_estimates[1].total_duties_tnd
    )
    assert report.total_estimated_duties_tnd == expected_total
