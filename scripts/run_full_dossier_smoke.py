import asyncio
from pathlib import Path

from customs_copilot.config.settings import get_settings
from customs_copilot.graph.workflow import run_dossier_pipeline
from customs_copilot.providers.factory import get_model_provider
from customs_copilot.rag.tariff_index import TariffHybridIndex


async def main() -> None:
    settings = get_settings()
    provider = get_model_provider(settings)
    index = TariffHybridIndex.from_json_file(
        json_path=settings.tariff_data_path,
        cache_dir=settings.tariff_cache_dir,
        cache_namespace=settings.nim_embed_model,
    )

    pdfs = [
        (p.name, p.read_bytes()) for p in sorted(Path("data/samples").glob("*.pdf"))
    ]

    try:
        result = await run_dossier_pipeline(
            pdf_inputs=pdfs,
            provider=provider,
            tariff_index=index,
            dossier_id="DOSSIER-2026-0842",
            preferential_eur1=False,
            settings=settings,
        )
        print(f"\n{'=' * 70}")
        print(f"Dossier ID:   {result.dossier_id}")
        print(f"Final Status: {result.status}")
        print(f"Retries Used: {result.reextraction_attempts}")
        print(f"Total Duties: {result.audit_report.total_estimated_duties_tnd} TND")
        print("\nExecution Trace:")
        for step in result.execution_trace:
            print(f"  -> {step}")

        print("\nAudit Findings:")
        for f in result.audit_report.findings:
            print(f"  [{f.severity}] {f.rule_id} ({f.field_path}): {f.message}")

        print("\nHS / NGP Classifications:")
        for c in result.hs_classifications:
            print(
                f"  Line {c.line_number}: {c.item_description} -> NGP {c.recommended_ngp_code} "
                f"(DD={c.duty_rate_dd}%, TVA={c.vat_rate_tva}%, match_hs6={c.matches_declared_hs6})"
            )
    finally:
        await provider.close()


if __name__ == "__main__":
    asyncio.run(main())
