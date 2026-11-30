from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel

from customs_copilot.providers.base import ParsedBlock
from customs_copilot.rag.hs_classifier import classify_line_item_hs
from customs_copilot.rag.tariff_index import TariffHybridIndex
from customs_copilot.schemas.documents import InvoiceLineItem

T = TypeVar("T", bound=BaseModel)


class _FakeProvider:
    def __init__(self, selected_ngp: str = "8501522000") -> None:
        self.embed_calls = 0
        self.selected_ngp = selected_ngp

    async def parse_page_image(self, image_bytes: bytes, page_number: int) -> list[ParsedBlock]:
        return []

    async def extract_structured(
        self,
        prompt: str,
        response_model: type[T],
        image_bytes: bytes | None = None,
        system_prompt: str | None = None,
    ) -> T:
        return response_model.model_validate(
            {
                "selected_ngp_code": self.selected_ngp,
                "confidence": 0.94,
                "reasoning": "Matches 15 kW industrial three-phase induction motor (750W-75kW).",
            }
        )

    async def embed_texts(self, texts: list[str], input_type: str = "passage") -> list[list[float]]:
        self.embed_calls += 1
        vectors: list[list[float]] = []
        for t in texts:
            low = t.lower()
            vectors.append(
                [
                    1.0 if ("motor" in low or "moteur" in low) else 0.0,
                    (
                        1.0
                        if ("solar" in low or "photovoltaique" in low or "onduleur" in low)
                        else 0.0
                    ),
                    1.0 if ("pump" in low or "pompe" in low) else 0.0,
                    0.1,
                ]
            )
        return vectors

    async def rerank(
        self, query: str, passages: list[str], top_k: int = 5
    ) -> list[tuple[int, float]]:
        scored = [
            (idx, 10.0 if "8501522000" in p else 1.0 - idx * 0.05) for idx, p in enumerate(passages)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_hybrid_search_caches_embeddings_and_reranks(tmp_path: Path) -> None:
    tariff_path = Path("data/tariff/tunisian_ngp_sample.json")
    provider = _FakeProvider()

    index1 = TariffHybridIndex.from_json_file(
        tariff_path, cache_dir=tmp_path, cache_namespace="test_embed"
    )
    results = await index1.search("Three-phase AC electric motor 15 kW IE3", provider, top_k=3)

    assert len(results) == 3
    assert results[0].entry.ngp_code == "8501522000"
    assert results[0].rerank_score == 10.0
    assert provider.embed_calls == 2  # 1 passage batch + 1 query

    # Second index instance should hit disk cache for passages (only 1 query call)
    index2 = TariffHybridIndex.from_json_file(
        tariff_path, cache_dir=tmp_path, cache_namespace="test_embed"
    )
    await index2.search("15 kW industrial motor", provider, top_k=3)
    assert provider.embed_calls == 3


@pytest.mark.asyncio
async def test_classify_line_item_detects_hs_mismatch(tmp_path: Path) -> None:
    tariff_path = Path("data/tariff/tunisian_ngp_sample.json")
    provider = _FakeProvider(selected_ngp="8501522000")
    index = TariffHybridIndex.from_json_file(tariff_path, cache_dir=tmp_path)

    # Misdeclared as 8501.51 (<=750W) even though description says 15 kW
    item = InvoiceLineItem(
        line_number=1,
        description="Three-phase AC induction motor 15 kW 400V IE3",
        declared_hs_code="8501.51.00",
        country_of_origin="DE",
        quantity=Decimal("4"),
        unit="PCS",
        unit_price=Decimal("1250.00"),
        line_total=Decimal("5000.00"),
    )

    result = await classify_line_item_hs(item, index, provider)
    assert result.recommended_ngp_code == "8501522000"
    assert result.matches_declared_hs6 is False
    assert result.duty_rate_dd == Decimal("0.0")
    assert "Controle Technique (Ministere du Commerce)" in result.required_controls
