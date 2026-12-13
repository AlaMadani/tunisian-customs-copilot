# src/customs_copilot/api/app.py
from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware

from customs_copilot.api.rate_limit import SlidingWindowRateLimiter, extract_client_ip
from customs_copilot.api.sample_cache import JsonFileCache
from customs_copilot.api.schemas import (
    AuditResponse,
    HealthResponse,
    SignOffRecord,
    SignOffRequest,
)
from customs_copilot.config.settings import Settings, get_settings
from customs_copilot.graph.workflow import DossierAuditResult, run_dossier_pipeline
from customs_copilot.providers.base import ModelProvider
from customs_copilot.providers.nvidia_nim import NvidiaNimProvider
from customs_copilot.rag.tariff_index import TariffHybridIndex

AuditRunner = Callable[..., Awaitable[DossierAuditResult]]


def _validate_pdf_bytes(filename: str, content: bytes, max_bytes: int) -> None:
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file '{filename}'. Only .pdf documents are accepted.",
        )
    if not content:
        raise HTTPException(status_code=400, detail=f"File '{filename}' is empty.")
    if len(content) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"File '{filename}' exceeds the {max_mb} MB limit.",
        )
    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail=f"File '{filename}' does not have a valid PDF header.",
        )


def _apply_rate_headers(response: Response, limit: int, remaining: int) -> None:
    response.headers["X-RateLimit-Limit"] = str(limit)
    response.headers["X-RateLimit-Remaining"] = str(remaining)


def create_app(
    *,
    settings: Settings | None = None,
    provider: ModelProvider | None = None,
    tariff_index: TariffHybridIndex | None = None,
    audit_runner: AuditRunner = run_dossier_pipeline,
) -> FastAPI:
    """Create a configured FastAPI application with dependency injection for testing."""
    cfg = settings or get_settings()
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=cfg.api_rate_limit_requests,
        window_seconds=cfg.api_rate_limit_window_seconds,
    )
    sample_cache: JsonFileCache[DossierAuditResult] = JsonFileCache(
        cfg.sample_cache_path, DossierAuditResult
    )
    dossier_store: OrderedDict[str, DossierAuditResult] = OrderedDict()
    signoff_store: dict[str, SignOffRecord] = {}
    owns_provider = provider is None

    def _store_dossier(result: DossierAuditResult) -> None:
        dossier_store[result.dossier_id] = result
        dossier_store.move_to_end(result.dossier_id)
        while len(dossier_store) > cfg.max_stored_dossiers:
            evicted_id, _ = dossier_store.popitem(last=False)
            signoff_store.pop(evicted_id, None)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        active_index = tariff_index or TariffHybridIndex.from_json_file(
            cfg.tariff_data_path, cache_dir=cfg.tariff_cache_dir
        )
        active_provider: ModelProvider | None = provider
        if active_provider is None and cfg.nvidia_api_key.get_secret_value():
            active_provider = NvidiaNimProvider(cfg)

        app.state.tariff_index = active_index
        app.state.provider = active_provider
        sample_cache.load()
        try:
            yield
        finally:
            if owns_provider and isinstance(active_provider, NvidiaNimProvider):
                await active_provider.close()

    app = FastAPI(
        title="Tunisian Customs Clearance Pre-Audit Copilot API",
        version="0.1.0",
        description=(
            "Multimodal customs pre-audit engine for Tunisian imports: cross-document "
            "reconciliation, NGP tariff classification, tax cascade, and declarant sign-off."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _require_provider(request: Request) -> ModelProvider:
        active_provider: ModelProvider | None = getattr(
            request.app.state, "provider", None
        )
        if active_provider is None:
            raise HTTPException(
                status_code=503,
                detail="Model provider is not configured. Set NVIDIA_API_KEY in environment.",
            )
        return active_provider

    async def _enforce_rate_limit(request: Request, response: Response) -> None:
        client_ip = extract_client_ip(request)
        decision = await rate_limiter.check(client_ip)
        if not decision.allowed:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Rate limit exceeded ({decision.limit} live audits per "
                    f"{cfg.api_rate_limit_window_seconds}s). Try again later or use the "
                    "pre-loaded sample dossier."
                ),
                headers={
                    "Retry-After": str(decision.retry_after_seconds),
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                },
            )
        _apply_rate_headers(response, decision.limit, decision.remaining)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        index: TariffHybridIndex = request.app.state.tariff_index
        return HealthResponse(
            active_provider=cfg.active_provider,
            llm_model=cfg.nim_llm_model,
            tariff_entries=len(index.entries),
            sample_cache_ready=sample_cache.is_warm,
        )

    @app.get("/api/v1/sample-dossier", response_model=AuditResponse, tags=["dossiers"])
    async def get_sample_dossier(
        request: Request,
        response: Response,
        refresh: Annotated[
            bool, Query(description="Force live re-run against NIM.")
        ] = False,
    ) -> AuditResponse:
        started = time.perf_counter()
        if not refresh:
            cached_result = sample_cache.load()
            if cached_result is not None:
                _store_dossier(cached_result)
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                return AuditResponse(
                    cached=True, elapsed_ms=elapsed_ms, result=cached_result
                )

        await _enforce_rate_limit(request, response)
        active_provider = _require_provider(request)

        pdf_paths = sorted(cfg.sample_dossier_dir.glob("*.pdf"))
        if not pdf_paths:
            raise HTTPException(
                status_code=404,
                detail=f"No sample PDFs found in {cfg.sample_dossier_dir}.",
            )

        pdf_inputs = [(p.name, p.read_bytes()) for p in pdf_paths]
        result = await audit_runner(
            pdf_inputs=pdf_inputs,
            provider=active_provider,
            tariff_index=request.app.state.tariff_index,
            dossier_id="DEMO-DOSSIER-2026-0842",
            preferential_eur1=False,
            settings=cfg,
        )
        sample_cache.save(result)
        _store_dossier(result)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return AuditResponse(cached=False, elapsed_ms=elapsed_ms, result=result)

    @app.post("/api/v1/dossiers/audit", response_model=AuditResponse, tags=["dossiers"])
    async def audit_dossier(
        request: Request,
        response: Response,
        files: Annotated[list[UploadFile], File(description="Customs dossier PDFs")],
        dossier_id: Annotated[str | None, Form()] = None,
        preferential_eur1: Annotated[bool, Form()] = False,
    ) -> AuditResponse:
        if not files:
            raise HTTPException(status_code=400, detail="Upload at least one PDF file.")
        if len(files) > cfg.max_upload_files:
            raise HTTPException(
                status_code=400,
                detail=f"Too many files. Maximum allowed per dossier is {cfg.max_upload_files}.",
            )

        max_bytes = cfg.max_upload_file_mb * 1024 * 1024
        pdf_inputs: list[tuple[str, bytes]] = []
        for upload in files:
            filename = upload.filename or "unnamed.pdf"
            content = await upload.read()
            _validate_pdf_bytes(filename, content, max_bytes=max_bytes)
            pdf_inputs.append((filename, content))

        await _enforce_rate_limit(request, response)
        active_provider = _require_provider(request)

        effective_id = (
            dossier_id.strip()
            if dossier_id and dossier_id.strip()
            else f"DOSSIER-{uuid.uuid4().hex[:8].upper()}"
        )
        started = time.perf_counter()
        try:
            result = await audit_runner(
                pdf_inputs=pdf_inputs,
                provider=active_provider,
                tariff_index=request.app.state.tariff_index,
                dossier_id=effective_id,
                preferential_eur1=preferential_eur1,
                settings=cfg,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=502, detail=f"Upstream AI error: {exc}"
            ) from exc

        _store_dossier(result)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return AuditResponse(cached=False, elapsed_ms=elapsed_ms, result=result)

    @app.get(
        "/api/v1/dossiers/{dossier_id}",
        response_model=DossierAuditResult,
        tags=["dossiers"],
    )
    async def get_dossier(dossier_id: str) -> DossierAuditResult:
        result = dossier_store.get(dossier_id)
        if result is None:
            raise HTTPException(
                status_code=404, detail=f"Dossier '{dossier_id}' not found."
            )
        return result

    @app.post(
        "/api/v1/dossiers/{dossier_id}/sign-off",
        response_model=SignOffRecord,
        tags=["governance"],
    )
    async def sign_off_dossier(
        dossier_id: str, payload: SignOffRequest
    ) -> SignOffRecord:
        result = dossier_store.get(dossier_id)
        if result is None:
            raise HTTPException(
                status_code=404, detail=f"Dossier '{dossier_id}' not found."
            )

        if (
            result.status == "BLOCKED_CRITICAL_ERRORS"
            and payload.decision == "APPROVED"
        ):
            reason = (payload.override_reason or "").strip()
            if len(reason) < 10:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Cannot approve a BLOCKED_CRITICAL_ERRORS dossier without an "
                        "override_reason of at least 10 characters."
                    ),
                )

        record = SignOffRecord(
            dossier_id=dossier_id,
            dossier_status=result.status,
            declarant_name=payload.declarant_name.strip(),
            decision=payload.decision,
            override_reason=(
                payload.override_reason.strip() if payload.override_reason else None
            ),
            notes=payload.notes.strip() if payload.notes else None,
            signed_at=datetime.now(UTC),
        )
        signoff_store[dossier_id] = record
        return record

    return app


app = create_app()
