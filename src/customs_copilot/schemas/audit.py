from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from customs_copilot.schemas.documents import BoundingBox

Severity = Literal["CRITICAL", "WARNING", "INFO"]


class AuditFinding(BaseModel):
    rule_id: str = Field(description="Stable deterministic rule code, e.g. R01_LINE_MATH")
    severity: Severity
    field_path: str
    message: str
    expected_value: str | None = None
    actual_value: str | None = None
    reextractable: bool = Field(
        default=False,
        description="True when mismatch could stem from OCR error rather than real fraud/typo",
    )
    bbox: BoundingBox | None = None


class TaxBreakdown(BaseModel):
    hs_code: str
    cif_value_tnd: Decimal = Field(ge=0)
    dd_rate: Decimal = Field(ge=0, le=1)
    dd_amount_tnd: Decimal = Field(ge=0)
    fodec_rate: Decimal = Field(default=Decimal("0.01"), ge=0, le=1)
    fodec_amount_tnd: Decimal = Field(ge=0)
    tva_rate: Decimal = Field(ge=0, le=1)
    tva_amount_tnd: Decimal = Field(ge=0)
    rpd_amount_tnd: Decimal = Field(ge=0)
    total_duties_tnd: Decimal = Field(ge=0)


class AuditReport(BaseModel):
    passed: bool
    findings: list[AuditFinding] = Field(default_factory=list)
    tax_estimates: list[TaxBreakdown] = Field(default_factory=list)
    total_estimated_duties_tnd: Decimal = Field(default=Decimal("0.00"), ge=0)
