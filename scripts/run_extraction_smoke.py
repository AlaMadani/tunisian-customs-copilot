# scripts/run_extraction_smoke.py
import asyncio
import json
from pathlib import Path

from customs_copilot.extraction.extractor import extract_document_from_pdf
from customs_copilot.providers.factory import get_model_provider


async def main() -> None:
    provider = get_model_provider()
    try:
        for pdf in sorted(Path("data/samples").glob("*.pdf")):
            print(f"\n{'=' * 60}\nProcessing: {pdf.name}")
            meta, _, _ = await extract_document_from_pdf(pdf, provider)
            print(f"Type:       {meta.doc_type} (conf={meta.classification_confidence:.2f})")
            print(f"Parser:     {meta.parser_used}")
            print(f"Evidence:   {len(meta.evidence)} fields mapped to bounding boxes")
            print(json.dumps(meta.data, indent=2, ensure_ascii=False))
    finally:
        await provider.close()


if __name__ == "__main__":
    asyncio.run(main())
