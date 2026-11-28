from datetime import date
from decimal import Decimal
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

DocumentType = Literal["commercial_invoice", "packing_list", "bill_of_lading"]
Incoterm = Literal["EXW", "FCA", "FAS", "FOB", "CFR", "CIF", "CPT", "CIP", "DAP", "DPU", "DDP"]


class BoundingBox(BaseModel):
    page: int = Field(ge=1)
    xmin: float = Field(ge=0.0, le=1.0)
    ymin: float = Field(ge=0.0, le=1.0)
    xmax: float = Field(ge=0.0, le=1.0)
    ymax: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.xmin >= self.xmax or self.ymin >= self.ymax:
            raise ValueError(
                "Invalid bounding box: min coordinates must be strictly less than max."
            )
        return self


class InvoiceLineItem(BaseModel):
    line_number: int = Field(ge=1)
    description: str = Field(min_length=2)
    declared_hs_code: str | None = Field(
        default=None,
        description="6 to 10 digit HS/NGP code if present",
    )
    country_of_origin: str | None = Field(default=None, min_length=2, max_length=3)
    quantity: Decimal = Field(gt=0)
    unit: str = Field(default="PCS")
    unit_price: Decimal = Field(ge=0)
    line_total: Decimal = Field(ge=0)
    bbox: BoundingBox | None = None


class CommercialInvoice(BaseModel):
    invoice_number: str = Field(min_length=1)
    invoice_date: date | None = None
    exporter_name: str
    importer_name: str
    currency: str = Field(
        min_length=3,
        max_length=3,
        description="ISO 4217 code, e.g. EUR, USD",
    )
    incoterm: Incoterm | None = None
    freight_cost: Decimal = Field(default=Decimal("0.00"), ge=0)
    insurance_cost: Decimal = Field(default=Decimal("0.00"), ge=0)
    declared_total: Decimal = Field(gt=0)
    line_items: list[InvoiceLineItem] = Field(min_length=1)


class PackingList(BaseModel):
    packing_list_number: str | None = None
    invoice_reference: str | None = None
    total_packages: int = Field(ge=1)
    total_net_weight_kg: Decimal = Field(gt=0)
    total_gross_weight_kg: Decimal = Field(gt=0)
    bbox: BoundingBox | None = None


class BillOfLading(BaseModel):
    bl_number: str = Field(min_length=1)
    port_of_loading: str | None = None
    port_of_discharge: str | None = None
    container_numbers: list[str] = Field(default_factory=list)
    total_packages: int = Field(ge=1)
    gross_weight_kg: Decimal = Field(gt=0)
    freight_prepaid: bool | None = None
    bbox: BoundingBox | None = None


class DossierDocuments(BaseModel):
    invoice: CommercialInvoice
    packing_list: PackingList | None = None
    bill_of_lading: BillOfLading | None = None
