# scripts/warm_sample_cache.py
from __future__ import annotations

import asyncio
from pathlib import Path

from customs_copilot.api.sample_cache import JsonFileCache
from customs_copilot.config.settings import get_settings
from customs_copilot.graph.workflow import DossierAuditResult, run_dossier_pipeline
from customs_copilot.providers.nvidia_nim import NvidiaNimProvider
from customs_copilot.rag.tariff_index import TariffHybridIndex


async def main() -> None:
    settings = get_settings()
    pdf_paths = sorted(settings.sample_dossier_dir.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDFs found in {settings.sample_dossier_dir}.")

    pdf_inputs = [(p.name, p.read_bytes()) for p in pdf_paths]
    index = TariffHybridIndex.from_json_file(
        settings.tariff_data_path, cache_dir=settings.tariff_cache_dir
    )
    provider = NvidiaNimProvider(settings)
    try:
        result = await run_dossier_pipeline(
            pdf_inputs=pdf_inputs,
            provider=provider,
            tariff_index=index,
            dossier_id="DEMO-DOSSIER-2026-0842",
            preferential_eur1=False,
            settings=settings,
        )
    finally:
        await provider.close()

    cache = JsonFileCache(Path(settings.sample_cache_path), DossierAuditResult)
    cache.save(result)
    print(
        f"Cached demo dossier '{result.dossier_id}' ({result.status}) -> {settings.sample_cache_path}"
    )


if __name__ == "__main__":
    asyncio.run(main())
