from __future__ import annotations

from customs_copilot.extraction.models import ClassificationResult
from customs_copilot.providers.base import ModelProvider, ParsedBlock

CLASSIFIER_PROMPT = """
Classify the trade/customs document below into exactly one `doc_type`:
- `commercial_invoice`: Facture commerciale / commercial invoice with unit prices, line items & total value.
- `packing_list`: Liste de colisage / packing list with package counts, net & gross weights.
- `bill_of_lading`: Connaissement maritime (B/L), Air Waybill (AWB), vessel/container/ports of loading & discharge.
- `unknown`: Anything else.

Document page 1 text:
---
{page_text}
---
"""


async def classify_document(
    provider: ModelProvider,
    first_page_blocks: list[ParsedBlock],
    first_page_png: bytes | None = None,
) -> ClassificationResult:
    page_text = "\n\n".join(b.text for b in first_page_blocks if b.text.strip())
    prompt = CLASSIFIER_PROMPT.format(page_text=page_text[:4000])
    return await provider.extract_structured(
        prompt=prompt,
        response_model=ClassificationResult,
        image_bytes=first_page_png,
    )
