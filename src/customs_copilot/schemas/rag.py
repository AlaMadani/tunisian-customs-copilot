from decimal import Decimal

from pydantic import BaseModel, Field


class TariffEntry(BaseModel):
    ngp_code: str = Field(description="Tunisian 10-digit NGP / HS code")
    chapter: str
    description_fr: str
    description_en: str = ""
    dd_rate: Decimal = Field(ge=0, le=1)
    tva_rate: Decimal = Field(ge=0, le=1)
    fodec_applicable: bool = True
    legal_note: str = ""


class HSCandidate(BaseModel):
    entry: TariffEntry
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rerank_score: float = 0.0
    rationale: str = ""
