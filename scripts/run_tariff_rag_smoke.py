import asyncio
from decimal import Decimal

from customs_copilot.config.settings import get_settings
from customs_copilot.providers.factory import get_model_provider
from customs_copilot.rag.hs_classifier import classify_line_item_hs
from customs_copilot.rag.tariff_index import TariffHybridIndex
from customs_copilot.schemas.documents import InvoiceLineItem


async def main() -> None:
    settings = get_settings()
    provider = get_model_provider(settings)
    index = TariffHybridIndex.from_json_file(
        json_path=settings.tariff_data_path,
        cache_dir=settings.tariff_cache_dir,
        cache_namespace=settings.nim_embed_model,
    )

    test_items = [
        InvoiceLineItem(
            line_number=1,
            description="Three-phase AC industrial electric motor 15 kW IE3",
            declared_hs_code="8501.51.00",  # intentional mismatch (<=750W vs 15kW)
            country_of_origin="DE",
            quantity=Decimal("5"),
            unit="PCS",
            unit_price=Decimal("1100.00"),
            line_total=Decimal("5500.00"),
        ),
        InvoiceLineItem(
            line_number=2,
            description="Onduleur photovoltaique hybride 10 kVA DC/AC",
            declared_hs_code="8504.40.84",
            country_of_origin="CN",
            quantity=Decimal("10"),
            unit="PCS",
            unit_price=Decimal("820.00"),
            line_total=Decimal("8200.00"),
        ),
        InvoiceLineItem(
            line_number=3,
            description="Enterprise rackmount GPU server 2U without monitor",
            declared_hs_code=None,
            country_of_origin="US",
            quantity=Decimal("2"),
            unit="PCS",
            unit_price=Decimal("9500.00"),
            line_total=Decimal("19000.00"),
        ),
    ]

    try:
        for item in test_items:
            res = await classify_line_item_hs(item, index, provider)
            print(f"\n{'=' * 65}")
            print(f"Line {res.line_number}: {res.item_description}")
            print(
                f"Declared HS: {res.declared_hs_code} -> Recommended NGP: {res.recommended_ngp_code} "
                f"(match_hs6={res.matches_declared_hs6}, conf={res.confidence:.2f})"
            )
            print(
                f"Rates: DD={res.duty_rate_dd}% | TVA={res.vat_rate_tva}% | FODEC={res.fodec_rate}%"
            )
            print(f"Controls: {res.required_controls}")
            print(f"Reason: {res.reasoning}")
    finally:
        await provider.close()


if __name__ == "__main__":
    asyncio.run(main())
