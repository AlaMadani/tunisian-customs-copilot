from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class ParsedBlock(BaseModel):
    block_type: str
    text: str
    page: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float


class ModelProvider(Protocol):
    async def parse_page_image(self, image_bytes: bytes, page_number: int) -> list[ParsedBlock]:
        """Extract layout blocks, tables, and normalized bounding boxes from a PDF page PNG."""
        ...

    async def extract_structured(
        self,
        prompt: str,
        response_model: type[T],
        image_bytes: bytes | None = None,
        system_prompt: str | None = None,
    ) -> T:
        """Return a validated Pydantic model from text and/or an optional page image."""
        ...

    async def embed_texts(self, texts: list[str], input_type: str = "passage") -> list[list[float]]:
        """Generate dense embedding vectors for tariff documents or search queries."""
        ...

    async def rerank(
        self, query: str, passages: list[str], top_k: int = 5
    ) -> list[tuple[int, float]]:
        """Return (original_index, relevance_score) pairs sorted descending."""
        ...

    async def close(self) -> None:
        """Release underlying HTTP connections."""
        ...
