# tests/unit/test_api.py
from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from customs_copilot.api.app import create_app
from customs_copilot.api.sample_cache import JsonFileCache
from customs_copilot.config.settings import Settings
from customs_copilot.graph.workflow import DossierAuditResult
from customs_copilot.rag.tariff_index import TariffHybridIndex


class _DummyProvider:
    async def parse_page_image(self, image_bytes: bytes, page_number: int) -> list[Any]:
        return []

    async def extract_structured(
        self,
        prompt: str,
        response_model: type[Any],
        image_bytes: bytes | None = None,
        system_prompt: str | None = None,
    ) -> Any:
        raise NotImplementedError

    async def embed_texts(
        self, texts: list[str], input_type: str = "passage"
    ) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    async def rerank(
        self, query: str, passages: list[str], top_k: int = 5
    ) -> list[tuple[int, float]]:
        return [(i, 1.0) for i in range(min(top_k, len(passages)))]


def _mock_result(dossier_id: str, status: str) -> DossierAuditResult:
    return DossierAuditResult.model_construct(
        dossier_id=dossier_id,
        status=status,
        reextraction_attempts=0,
    )


def _make_test_app(
    tmp_path: Path,
    *,
    rate_limit: int = 5,
    status: str = "READY_FOR_DECLARANT_SIGN_OFF",
    call_counter: list[int] | None = None,
) -> Any:
    settings = Settings(
        nvidia_api_key="test-key",
        api_rate_limit_requests=rate_limit,
        api_rate_limit_window_seconds=60,
        max_upload_file_mb=1,
        sample_dossier_dir=Path("data/samples"),
        sample_cache_path=tmp_path / "cached_demo.json",
    )
    index = TariffHybridIndex.from_json_file(
        Path("data/tariff/tunisian_ngp_sample.json"), cache_dir=tmp_path
    )

    async def _fake_runner(**kwargs: Any) -> DossierAuditResult:
        if call_counter is not None:
            call_counter.append(1)
        return _mock_result(dossier_id=str(kwargs["dossier_id"]), status=status)

    return create_app(
        settings=settings,
        provider=_DummyProvider(),  # type: ignore[arg-type]
        tariff_index=index,
        audit_runner=_fake_runner,
    )


@pytest.mark.asyncio
async def test_health_endpoint(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        resp = await client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["tariff_entries"] > 0
        assert body["sample_cache_ready"] is False


@pytest.mark.asyncio
async def test_audit_rejects_invalid_and_oversized_uploads(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        # Non-PDF extension
        r_ext = await client.post(
            "/api/v1/dossiers/audit",
            files=[("files", ("notes.txt", b"hello", "text/plain"))],
        )
        assert r_ext.status_code == 400

        # Fake PDF without %PDF- header
        r_magic = await client.post(
            "/api/v1/dossiers/audit",
            files=[("files", ("fake.pdf", b"not-a-pdf", "application/pdf"))],
        )
        assert r_magic.status_code == 400

        # Oversized PDF (> 1 MB test limit)
        big_pdf = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 64))
        r_big = await client.post(
            "/api/v1/dossiers/audit",
            files=[("files", ("huge.pdf", big_pdf, "application/pdf"))],
        )
        assert r_big.status_code == 413


@pytest.mark.asyncio
async def test_audit_rate_limiting_per_ip(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path, rate_limit=2)
    valid_pdf = b"%PDF-1.4\n%%EOF"
    headers = {"X-Forwarded-For": "197.14.10.22"}

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        r1 = await client.post(
            "/api/v1/dossiers/audit",
            files=[("files", ("inv.pdf", valid_pdf, "application/pdf"))],
            data={"dossier_id": "D-1"},
            headers=headers,
        )
        assert r1.status_code == 200
        assert r1.headers["X-RateLimit-Remaining"] == "1"

        r2 = await client.post(
            "/api/v1/dossiers/audit",
            files=[("files", ("inv.pdf", valid_pdf, "application/pdf"))],
            data={"dossier_id": "D-2"},
            headers=headers,
        )
        assert r2.status_code == 200
        assert r2.headers["X-RateLimit-Remaining"] == "0"

        r3 = await client.post(
            "/api/v1/dossiers/audit",
            files=[("files", ("inv.pdf", valid_pdf, "application/pdf"))],
            data={"dossier_id": "D-3"},
            headers=headers,
        )
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1


@pytest.mark.asyncio
async def test_sample_dossier_serves_from_cache_on_second_call(tmp_path: Path) -> None:
    calls: list[int] = []
    app = _make_test_app(tmp_path, call_counter=calls)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        r1 = await client.get("/api/v1/sample-dossier")
        assert r1.status_code == 200
        assert r1.json()["cached"] is False
        assert len(calls) == 1

        r2 = await client.get("/api/v1/sample-dossier")
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_sign_off_blocks_unjustified_critical_override(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path, status="BLOCKED_CRITICAL_ERRORS")
    valid_pdf = b"%PDF-1.4\n%%EOF"

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        r_audit = await client.post(
            "/api/v1/dossiers/audit",
            files=[("files", ("inv.pdf", valid_pdf, "application/pdf"))],
            data={"dossier_id": "D-BLOCKED"},
        )
        assert r_audit.status_code == 200

        # Approving BLOCKED dossier without override_reason -> 409 Conflict
        r_denied = await client.post(
            "/api/v1/dossiers/D-BLOCKED/sign-off",
            json={"declarant_name": "Amine Ben Ali", "decision": "APPROVED"},
        )
        assert r_denied.status_code == 409

        # Providing a written override_reason -> 200 OK
        r_ok = await client.post(
            "/api/v1/dossiers/D-BLOCKED/sign-off",
            json={
                "declarant_name": "Amine Ben Ali",
                "decision": "APPROVED",
                "override_reason": "Amended supplier invoice verified at Port of Rades.",
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["decision"] == "APPROVED"


def test_json_file_cache_disk_roundtrip(tmp_path: Path) -> None:
    class _Item(BaseModel):
        code: str
        score: int

    cache = JsonFileCache(tmp_path / "item.json", _Item)
    assert cache.is_warm is False
    assert cache.load() is None

    cache.save(_Item(code="NGP-8413", score=99))
    reloaded = JsonFileCache(tmp_path / "item.json", _Item)
    assert reloaded.is_warm is True
    loaded = reloaded.load()
    assert loaded == _Item(code="NGP-8413", score=99)
