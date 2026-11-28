from decimal import Decimal

import pytest
from pydantic import ValidationError

from customs_copilot.schemas import (
    BoundingBox,
    CommercialInvoice,
    InvoiceLineItem,
)


def _valid_line_item(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "line_number": 1,
        "description": "Pompe centrifuge industrielle",
        "declared_hs_code": "8413702100",
        "country_of_origin": "FR",
        "quantity": "10",
        "unit": "PCS",
        "unit_price": "125.05",
        "line_total": "1250.50",
    }
    payload.update(overrides)
    return payload


def _valid_invoice(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "invoice_number": "INV-2026-001",
        "invoice_date": "2026-11-15",
        "exporter_name": "Atelier Lyon SAS",
        "importer_name": "Societe Tunisienne Ind.",
        "currency": "EUR",
        "incoterm": "CIF",
        "freight_cost": "150.00",
        "insurance_cost": "25.50",
        "declared_total": "1426.00",
        "line_items": [_valid_line_item()],
    }
    payload.update(overrides)
    return payload


def test_commercial_invoice_parses_string_decimals() -> None:
    invoice = CommercialInvoice.model_validate(_valid_invoice())

    assert invoice.declared_total == Decimal("1426.00")
    assert invoice.freight_cost == Decimal("150.00")
    assert invoice.line_items[0].line_total == Decimal("1250.50")
    assert isinstance(invoice.line_items[0].unit_price, Decimal)


@pytest.mark.parametrize(
    "coords",
    [
        {"page": 1, "xmin": 0.5, "ymin": 0.1, "xmax": 0.5, "ymax": 0.8},  # xmin == xmax
        {"page": 1, "xmin": 0.6, "ymin": 0.1, "xmax": 0.4, "ymax": 0.8},  # xmin > xmax
        {"page": 1, "xmin": 0.1, "ymin": 0.7, "xmax": 0.8, "ymax": 0.2},  # ymin > ymax
        {"page": 1, "xmin": 0.1, "ymin": 0.1, "xmax": 1.2, "ymax": 0.8},  # > 1.0
        {"page": 0, "xmin": 0.1, "ymin": 0.1, "xmax": 0.8, "ymax": 0.8},  # page < 1
    ],
)
def test_invalid_bounding_box_raises_validation_error(
    coords: dict[str, float | int],
) -> None:
    with pytest.raises(ValidationError):
        BoundingBox.model_validate(coords)


def test_valid_bounding_box_succeeds() -> None:
    bbox = BoundingBox(page=1, xmin=0.1, ymin=0.2, xmax=0.9, ymax=0.8)
    assert bbox.page == 1
    assert bbox.xmax == 0.9


def test_negative_unit_price_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        InvoiceLineItem.model_validate(_valid_line_item(unit_price="-10.00"))


def test_empty_line_items_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        CommercialInvoice.model_validate(_valid_invoice(line_items=[]))
