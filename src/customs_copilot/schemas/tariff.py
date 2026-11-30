from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, Field


class TariffEntry(BaseModel):
    ngp_code: str = Field(
        min_length=6,
        max_length=12,
        description="Tunisian 10-digit NGP code (digits only, e.g. 8501522000)",
    )
    hs6_code: str = Field(min_length=6, max_length=6)
    chapter: str = Field(min_length=2, max_length=2)
    description_fr: str
    description_en: str
    duty_rate_dd: Decimal = Field(ge=0, description="Droit de Douane (%)")
    vat_rate_tva: Decimal = Field(ge=0, description="TVA (%)")
    fodec_rate: Decimal = Field(default=Decimal("1.0"), ge=0, description="FODEC (%)")
    special_controls: list[str] = Field(default_factory=list)
    preferential_regimes: list[str] = Field(default_factory=list)
    notes: str = ""

    def to_search_text(self) -> str:
        controls = ", ".join(self.special_controls) if self.special_controls else "None"
        return (
            f"NGP {self.ngp_code} | HS6 {self.hs6_code} | "
            f"FR: {self.description_fr} | EN: {self.description_en} | "
            f"DD: {self.duty_rate_dd}% TVA: {self.vat_rate_tva}% | "
            f"Controls: {controls} | Notes: {self.notes}"
        )


class TariffCandidate(BaseModel):
    entry: TariffEntry
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None


class HSClassificationResult(BaseModel):
    line_number: int = Field(ge=1)
    item_description: str
    declared_hs_code: str | None = None
    recommended_ngp_code: str
    recommended_description_fr: str
    confidence: float = Field(ge=0.0, le=1.0)
    matches_declared_hs6: bool | None = None
    duty_rate_dd: Decimal
    vat_rate_tva: Decimal
    fodec_rate: Decimal
    required_controls: list[str] = Field(default_factory=list)
    reasoning: str
    top_candidates: list[TariffCandidate] = Field(default_factory=list)
