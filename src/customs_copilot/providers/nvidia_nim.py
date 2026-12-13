# src/customs_copilot/providers/nvidia_nim.py
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from customs_copilot.config.settings import Settings, get_settings
from customs_copilot.providers.base import ParsedBlock

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_NEMOTRON_BLOCK_RE = re.compile(
    r"<x_(?P<x1>[0-9.]+)><y_(?P<y1>[0-9.]+)>"
    r"(?P<text>.*?)"
    r"<x_(?P<x2>[0-9.]+)><y_(?P<y2>[0-9.]+)>"
    r"<class_(?P<cls>[^>]+)>",
    re.DOTALL,
)

# Models in your NIM catalog that accept text-only input (skip during vision failover)
_TEXT_ONLY_MODEL_TOKENS = (
    "nemotron-3.5-lightning",
    "nemotron-3-ultra",
    "nemotron-3.5-bolt",
    "minimax",
    "kimi",
    "glm-",
    "step-",
    "starcoder",
    "inkling",
)


def parse_nemotron_markup(raw_content: str, page_number: int) -> list[ParsedBlock]:
    """Parse Nemotron 3.5 Parse coordinate and semantic class tokens into ParsedBlocks."""
    blocks: list[ParsedBlock] = []
    for match in _NEMOTRON_BLOCK_RE.finditer(raw_content):
        text = match.group("text").strip()
        if not text:
            continue
        x1 = max(0.0, min(1.0, float(match.group("x1"))))
        y1 = max(0.0, min(1.0, float(match.group("y1"))))
        x2 = max(0.0, min(1.0, float(match.group("x2"))))
        y2 = max(0.0, min(1.0, float(match.group("y2"))))
        blocks.append(
            ParsedBlock(
                block_type=match.group("cls").strip(),
                text=text,
                page=page_number,
                xmin=min(x1, x2),
                ymin=min(y1, y2),
                xmax=max(x1, x2),
                ymax=max(y1, y2),
            )
        )

    if not blocks and raw_content.strip():
        blocks.append(
            ParsedBlock(
                block_type="Text",
                text=raw_content.strip(),
                page=page_number,
                xmin=0.0,
                ymin=0.0,
                xmax=1.0,
                ymax=1.0,
            )
        )
    return blocks


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _is_text_only_model(model_name: str) -> bool:
    lowered = model_name.lower()
    return any(token in lowered for token in _TEXT_ONLY_MODEL_TOKENS)


def _build_chat_body(
    *,
    model_name: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    json_mode: bool,
) -> dict[str, Any]:
    """Build a NIM chat-completions payload tuned to the target model's API constraints."""
    body: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    lowered = model_name.lower()
    if "nemotron-3.5-super-vl" in lowered:
        body["temperature"] = 0.0
        body["reasoning_effort"] = "none"
    elif "nemotron-3.5-lightning" in lowered:
        body["temperature"] = 0.01
        body["reasoning_budget"] = 0
    else:
        body["temperature"] = 0.0

    return body


class NvidiaNimProvider:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._semaphore = asyncio.Semaphore(self._settings.nim_max_concurrency)
        api_key = self._settings.nvidia_api_key.get_secret_value()
        if not api_key:
            raise ValueError("NVIDIA_API_KEY is missing. Set it in your .env file.")

        self._base_url = self._settings.nvidia_base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self._settings.nim_timeout_seconds),
            headers={"Authorization": f"Bearer {api_key}"},
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _post_with_retry(
        self,
        url: str,
        *,
        json_body: dict[str, Any] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                async with self._semaphore:
                    resp = await self._client.post(
                        url,
                        json=json_body,
                        files=files,
                        headers=extra_headers,
                    )
                if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                    await asyncio.sleep(1.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                return resp
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                status = exc.response.status_code
                # Do not retry permanent 4xx errors (400, 401, 404, 410, 422)
                if 400 <= status < 500 and status != 429:
                    break
                if attempt < 2:
                    await asyncio.sleep(1.5 * (2**attempt))
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < 2:
                    await asyncio.sleep(1.5 * (2**attempt))

        raise RuntimeError(
            f"NIM request failed for {url}: {type(last_exc).__name__}: {last_exc}"
        ) from last_exc

    async def parse_page_image(
        self, image_bytes: bytes, page_number: int
    ) -> list[ParsedBlock]:
        """Parse a rendered PNG page via Nemotron Parse, with Vision LLM fallback."""
        files = {"document": (f"page_{page_number}.png", image_bytes, "image/png")}
        try:
            resp = await self._post_with_retry(
                self._settings.nvidia_parse_url,
                files=files,
                extra_headers={"Accept": "application/json"},
            )
            payload: dict[str, Any] = resp.json()
            raw_content = str(payload.get("content", ""))
            return parse_nemotron_markup(raw_content, page_number=page_number)
        except Exception as exc:
            if not self._settings.nim_parse_fallback_to_vision:
                raise
            logger.warning(
                "Nemotron Parse unavailable (%s). Falling back to %s vision OCR.",
                exc,
                self._settings.nim_llm_model,
            )
            return await self._parse_page_vision_fallback(image_bytes, page_number)

    async def _parse_page_vision_fallback(
        self,
        image_bytes: bytes,
        page_number: int,
    ) -> list[ParsedBlock]:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        vision_model = (
            self._settings.nim_llm_model
            if not _is_text_only_model(self._settings.nim_llm_model)
            else "nvidia/nemotron-3.5-super-vl-120b-a12b"
        )
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Transcribe this customs/trade document page verbatim into clean Markdown. "
                            "Preserve all numbers, HS codes, weights, Incoterms, currencies, dates, "
                            "and tables exactly as printed. Do not summarize or fix arithmetic."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ]
        body = _build_chat_body(
            model_name=vision_model,
            messages=messages,
            max_tokens=4096,
            json_mode=False,
        )
        resp = await self._post_with_retry(
            f"{self._base_url}/chat/completions", json_body=body
        )
        raw_content = resp.json()["choices"][0]["message"].get("content") or ""
        return [
            ParsedBlock(
                block_type="VisionFallback",
                text=str(raw_content),
                page=page_number,
                xmin=0.0,
                ymin=0.0,
                xmax=1.0,
                ymax=1.0,
            )
        ]

    async def extract_structured(
        self,
        prompt: str,
        response_model: type[T],
        image_bytes: bytes | None = None,
        system_prompt: str | None = None,
    ) -> T:
        """Extract strictly validated Pydantic JSON with 1 automatic validation-repair retry."""
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        sys_msg = system_prompt or (
            "You are a precision customs and international trade document extractor. "
            "Return ONLY a valid JSON object strictly conforming to the provided JSON Schema. "
            "Never invent values. Use null for missing optional fields. "
            "Preserve exact printed numbers, currencies, HS codes, weights, and reference IDs."
        )
        user_text = (
            f"{prompt}\n\n"
            f"Target JSON Schema:\n```json\n{schema_json}\n```\n"
            "Return ONLY raw JSON matching this schema."
        )

        user_content: str | list[dict[str, Any]]
        if image_bytes:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            user_content = [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                },
            ]
        else:
            user_content = user_text

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_content},
        ]

        models_to_try: list[str] = [self._settings.nim_llm_model]
        fallback = self._settings.nim_fallback_llm_model
        if (
            fallback
            and fallback != self._settings.nim_llm_model
            and (image_bytes is None or not _is_text_only_model(fallback))
        ):
            models_to_try.append(fallback)

        last_err: Exception | None = None
        for model_idx, active_model in enumerate(models_to_try):
            attempt_messages = list(messages)
            for attempt in range(2):
                body = _build_chat_body(
                    model_name=active_model,
                    messages=attempt_messages,
                    max_tokens=2048,
                    json_mode=True,
                )
                try:
                    resp = await self._post_with_retry(
                        f"{self._base_url}/chat/completions", json_body=body
                    )
                except RuntimeError as exc:
                    last_err = exc
                    if model_idx + 1 < len(models_to_try):
                        logger.warning(
                            "Primary model %s timed out/failed (%s); failing over to %s.",
                            active_model,
                            exc,
                            models_to_try[model_idx + 1],
                        )
                        break
                    raise

                raw_text = str(
                    resp.json()["choices"][0]["message"].get("content") or ""
                )
                cleaned = _strip_json_fences(raw_text)

                try:
                    return response_model.model_validate_json(cleaned)
                except (ValidationError, json.JSONDecodeError) as exc:
                    last_err = exc
                    if attempt == 0:
                        attempt_messages.append(
                            {"role": "assistant", "content": raw_text}
                        )
                        attempt_messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Your JSON failed validation with this error:\n{exc}\n"
                                    "Fix ONLY the invalid fields and return valid JSON."
                                ),
                            }
                        )

        raise ValueError(
            f"Failed to validate {response_model.__name__} after retry: {last_err}"
        ) from last_err

    async def embed_texts(
        self, texts: list[str], input_type: str = "passage"
    ) -> list[list[float]]:
        body: dict[str, Any] = {
            "model": self._settings.nim_embed_model,
            "input": texts,
            "input_type": input_type,
            "encoding_format": "float",
            "truncate": "END",
        }
        resp = await self._post_with_retry(
            f"{self._base_url}/embeddings", json_body=body
        )
        data: list[dict[str, Any]] = sorted(
            resp.json()["data"], key=lambda item: int(item["index"])
        )
        return [[float(x) for x in item["embedding"]] for item in data]

    async def rerank(
        self,
        query: str,
        passages: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        body: dict[str, Any] = {
            "model": self._settings.nim_rerank_model,
            "query": {"text": query},
            "passages": [{"text": p} for p in passages],
            "truncate": "END",
        }
        resp = await self._post_with_retry(
            self._settings.nvidia_rerank_url, json_body=body
        )
        rankings: list[dict[str, Any]] = resp.json().get("rankings", [])
        ranked = [(int(r["index"]), float(r["logit"])) for r in rankings]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]
