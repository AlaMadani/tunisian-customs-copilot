from decimal import ROUND_HALF_UP, Decimal

from customs_copilot.schemas.audit import TaxBreakdown
from customs_copilot.schemas.documents import CommercialInvoice, InvoiceLineItem
from customs_copilot.schemas.rag import TariffEntry

MILLIME = Decimal("0.001")
FODEC_STANDARD_RATE = Decimal("0.01")
RPD_RATE = Decimal("0.03")
RPD_MIN_PER_ARTICLE_TND = Decimal("6.000")

# Deterministic baseline FX table (injectable so tests stay offline and reproducible)
DEFAULT_FX_TO_TND: dict[str, Decimal] = {
    "TND": Decimal("1.000"),
    "EUR": Decimal("3.350"),
    "USD": Decimal("3.100"),
    "GBP": Decimal("3.950"),
    "CNY": Decimal("0.430"),
}

ADD_FREIGHT_INCOTERMS = {"EXW", "FCA", "FAS", "FOB"}
ADD_INSURANCE_INCOTERMS = {"EXW", "FCA", "FAS", "FOB", "CFR", "CPT"}


def quantize_tnd(amount: Decimal) -> Decimal:
    return amount.quantize(MILLIME, rounding=ROUND_HALF_UP)


def compute_line_cif_tnd(
    invoice: CommercialInvoice,
    item: InvoiceLineItem,
    fx_rates: dict[str, Decimal] | None = None,
) -> Decimal:
    """Allocate freight/insurance proportionally to a line item and convert to TND."""
    rates = fx_rates or DEFAULT_FX_TO_TND
    currency = invoice.currency.upper()
    if currency not in rates:
        raise ValueError(f"Unsupported currency '{currency}'. Provide an explicit FX rate to TND.")

    lines_total = sum((li.line_total for li in invoice.line_items), Decimal("0.00"))
    share = item.line_total / lines_total if lines_total > 0 else Decimal("0")

    cif_foreign = item.line_total
    if invoice.incoterm in ADD_FREIGHT_INCOTERMS:
        cif_foreign += invoice.freight_cost * share
    if invoice.incoterm in ADD_INSURANCE_INCOTERMS:
        cif_foreign += invoice.insurance_cost * share

    return quantize_tnd(cif_foreign * rates[currency])


def calculate_tunisian_taxes(
    cif_value_tnd: Decimal,
    tariff: TariffEntry,
    preferential_eur1: bool = False,
) -> TaxBreakdown:
    """Compute exact Tunisian import duties (DD, FODEC, TVA, RPD) using Decimal math."""
    effective_dd_rate = Decimal("0.00") if preferential_eur1 else tariff.dd_rate
    dd_amount = quantize_tnd(cif_value_tnd * effective_dd_rate)

    fodec_rate = FODEC_STANDARD_RATE if tariff.fodec_applicable else Decimal("0.00")
    fodec_amount = quantize_tnd(cif_value_tnd * fodec_rate)

    tva_base = cif_value_tnd + dd_amount + fodec_amount
    tva_amount = quantize_tnd(tva_base * tariff.tva_rate)

    duties_before_rpd = dd_amount + fodec_amount + tva_amount
    rpd_calculated = quantize_tnd(duties_before_rpd * RPD_RATE)
    rpd_amount = max(RPD_MIN_PER_ARTICLE_TND, rpd_calculated)

    total_duties = quantize_tnd(duties_before_rpd + rpd_amount)

    return TaxBreakdown(
        hs_code=tariff.ngp_code,
        cif_value_tnd=quantize_tnd(cif_value_tnd),
        dd_rate=effective_dd_rate,
        dd_amount_tnd=dd_amount,
        fodec_rate=fodec_rate,
        fodec_amount_tnd=fodec_amount,
        tva_rate=tariff.tva_rate,
        tva_amount_tnd=tva_amount,
        rpd_amount_tnd=rpd_amount,
        total_duties_tnd=total_duties,
    )
