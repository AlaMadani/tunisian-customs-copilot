from __future__ import annotations

import re

from pydantic import BaseModel, Field

from customs_copilot.providers.base import ModelProvider
from customs_copilot.rag.tariff_index import TariffHybridIndex
from customs_copilot.schemas.documents import InvoiceLineItem
from customs_copilot.schemas.tariff import HSClassificationResult, TariffCandidate


class _LLMSelection(BaseModel):
    selected_ngp_code: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


def _normalize_hs(code: str | None) -> str | None:
    if not code:
        return None
    digits = re.sub(r"\D", "", code)
    return digits if len(digits) >= 4 else None


def _build_query_from_line_item(item: InvoiceLineItem) -> str:
    parts = [item.description]
    if item.declared_hs_code:
        parts.append(f"HS {item.declared_hs_code}")
    if item.country_of_origin:
        parts.append(f"Origin {item.country_of_origin}")
    return " | ".join(parts)


async def classify_line_item_hs(
    item: InvoiceLineItem,
    index: TariffHybridIndex,
    provider: ModelProvider,
    top_k: int = 5,
    use_reranker: bool = True,
) -> HSClassificationResult:
    """Retrieve Tunisian NGP candidates and select the best grounded tariff classification."""
    query = _build_query_from_line_item(item)
    candidates: list[TariffCandidate] = await index.search(
        query=query,
        provider=provider,
        top_k=top_k,
        use_reranker=use_reranker,
    )
    if not candidates:
        raise RuntimeError(f"No tariff candidates returned for line {item.line_number}.")

    candidate_lines = "\n".join(
        f"- NGP {c.entry.ngp_code} (HS6 {c.entry.hs6_code}): "
        f"{c.entry.description_fr} / {c.entry.description_en} "
        f"[DD={c.entry.duty_rate_dd}%, TVA={c.entry.vat_rate_tva}%, Notes={c.entry.notes}]"
        for c in candidates
    )

    prompt = (
        "You are a Tunisian customs tariff specialist (Douane Tunisienne - NGP).\n"
        "Select the SINGLE best `selected_ngp_code` from the candidate list below for this invoice line item.\n"
        "You MUST pick an exact `ngp_code` from the candidates. Do NOT blindly trust `declared_hs_code` "
        "if the item description contradicts it.\n\n"
        f"Invoice Line Item:\n"
        f"- Description: {item.description}\n"
        f"- Declared HS Code: {item.declared_hs_code or 'Not provided'}\n"
        f"- Quantity: {item.quantity} {item.unit}\n"
        f"- Unit Price: {item.unit_price}\n"
        f"- Country of Origin: {item.country_of_origin or 'Unknown'}\n\n"
        f"Candidate Tunisian NGP Entries:\n{candidate_lines}\n"
    )

    selection = await provider.extract_structured(
        prompt=prompt,
        response_model=_LLMSelection,
    )

    selected_digits = re.sub(r"\D", "", selection.selected_ngp_code)
    chosen_candidate = next(
        (c for c in candidates if c.entry.ngp_code == selected_digits),
        None,
    )

    confidence = selection.confidence
    reasoning = selection.reasoning
    if chosen_candidate is None:
        chosen_candidate = candidates[0]
        confidence = min(confidence, 0.5)
        reasoning = (
            f"Model suggested unlisted code '{selection.selected_ngp_code}'; "
            f"grounded fallback to top candidate {chosen_candidate.entry.ngp_code}. {reasoning}"
        )

    declared_norm = _normalize_hs(item.declared_hs_code)
    matches_hs6: bool | None = None
    if declared_norm is not None and len(declared_norm) >= 6:
        matches_hs6 = declared_norm[:6] == chosen_candidate.entry.hs6_code

    entry = chosen_candidate.entry
    return HSClassificationResult(
        line_number=item.line_number,
        item_description=item.description,
        declared_hs_code=item.declared_hs_code,
        recommended_ngp_code=entry.ngp_code,
        recommended_description_fr=entry.description_fr,
        confidence=confidence,
        matches_declared_hs6=matches_hs6,
        duty_rate_dd=entry.duty_rate_dd,
        vat_rate_tva=entry.vat_rate_tva,
        fodec_rate=entry.fodec_rate,
        required_controls=entry.special_controls,
        reasoning=reasoning,
        top_candidates=candidates,
    )
