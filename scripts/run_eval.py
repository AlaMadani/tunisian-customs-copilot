# scripts/run_eval.py
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from customs_copilot.config.settings import get_settings
from customs_copilot.eval.harness import (
    DossierCaseScore,
    DossierEvalCase,
    evaluate_dossier_result,
    render_markdown_report,
    summarize_eval_scores,
)
from customs_copilot.graph.workflow import run_dossier_pipeline
from customs_copilot.providers.nvidia_nim import NvidiaNimProvider
from customs_copilot.rag.tariff_index import TariffHybridIndex


async def _run_eval(mode: str, benchmark_path: Path, report_out: Path | None) -> int:
    raw_cases = json.loads(benchmark_path.read_text(encoding="utf-8"))
    cases = [DossierEvalCase.model_validate(item) for item in raw_cases]
    settings = get_settings()
    scores: list[DossierCaseScore] = []

    if mode == "cached":
        if not settings.sample_cache_path.is_file():
            raise SystemExit(
                f"Cached demo result not found at {settings.sample_cache_path}. "
                "Run `uv run python scripts/warm_sample_cache.py` first."
            )
        cached_payload = json.loads(
            settings.sample_cache_path.read_text(encoding="utf-8")
        )
        for case in cases:
            scores.append(evaluate_dossier_result(case, cached_payload))
    else:
        pdf_paths = sorted(settings.sample_dossier_dir.glob("*.pdf"))
        if not pdf_paths:
            raise SystemExit(f"No sample PDFs found in {settings.sample_dossier_dir}.")
        pdf_inputs = [(p.name, p.read_bytes()) for p in pdf_paths]
        index = TariffHybridIndex.from_json_file(
            settings.tariff_data_path, cache_dir=settings.tariff_cache_dir
        )
        provider = NvidiaNimProvider(settings)
        try:
            for case in cases:
                result = await run_dossier_pipeline(
                    pdf_inputs=pdf_inputs,
                    provider=provider,
                    tariff_index=index,
                    dossier_id=case.case_id,
                    preferential_eur1=False,
                    settings=settings,
                )
                scores.append(evaluate_dossier_result(case, result))
        finally:
            await provider.close()

    summary = summarize_eval_scores(scores)
    print(render_markdown_report(summary))

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {report_out}")

    return 0 if summary.passed_cases == summary.total_cases else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Customs Pre-Audit evaluation suite."
    )
    parser.add_argument(
        "--mode",
        choices=["cached", "live"],
        default="cached",
        help="Evaluate cached demo JSON (offline) or execute live NVIDIA NIM pipeline.",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("data/eval/dossier_benchmark.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save JSON evaluation report.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run_eval(args.mode, args.benchmark, args.out)))


if __name__ == "__main__":
    main()
