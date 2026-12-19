# src/customs_copilot/ui/gradio_app.py
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, cast

import gradio as gr
import httpx
from fastapi import FastAPI
from PIL import Image

from customs_copilot.api.app import create_app
from customs_copilot.ui.formatters import (
    WORKSPACE_CSS,
    build_empty_banner_html,
    build_error_banner_html,
    format_dossier_view,
    format_signoff_receipt,
)

_FINDINGS_HEADERS = ["Severity", "Rule", "Field Path", "Finding", "Re-extractable"]
_TARIFF_HEADERS = [
    "Line",
    "Description",
    "Invoice HS",
    "NGP 10-Digit",
    "DD",
    "TVA",
    "HS6 Match",
    "Legal Rationale",
]
_TAX_HEADERS = [
    "Line",
    "Item / NGP",
    "CIF (TND)",
    "DD (TND)",
    "FODEC (TND)",
    "TVA (TND)",
    "RPD (TND)",
    "Total Tax (TND)",
]

# Gradio 6 moved `theme` and `css` from `gr.Blocks(...)` to `launch()` / `mount_gradio_app()`.
# Inspecting the installed signature keeps this file warning-free on both Gradio 5.x and 6.x.
_MOUNT_ACCEPTS_APP_STYLING = (
    "css" in inspect.signature(gr.mount_gradio_app).parameters
    and "theme" in inspect.signature(gr.mount_gradio_app).parameters
)


def _build_workspace_theme() -> gr.Theme:
    """Create a balanced light/dark theme tailored for dense customs audit tables."""
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
    )


def _client_ip_headers(request: gr.Request | None) -> dict[str, str]:
    if request is None:
        return {}
    forwarded = request.headers.get("x-forwarded-for") if request.headers else None
    if forwarded:
        return {"X-Forwarded-For": forwarded}
    if request.client and request.client.host:
        return {"X-Forwarded-For": request.client.host}
    return {}


def _extract_error_detail(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {resp.text[:300]}"


def build_gradio_blocks(api_app: FastAPI) -> gr.Blocks:
    """Build the interactive Gradio declarant workspace backed by the FastAPI app."""

    async def handle_load_sample(
        request: gr.Request,
    ) -> tuple[
        str,
        str,
        list[list[str]],
        list[tuple[Image.Image, str]],
        list[list[str]],
        list[list[str]],
        str,
        dict[str, Any],
        str,
    ]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_app),
            base_url="http://local",
            timeout=180.0,
        ) as client:
            resp = await client.get(
                "/api/v1/sample-dossier",
                headers=_client_ip_headers(request),
            )

        if resp.status_code != 200:
            return (
                "",
                build_error_banner_html(_extract_error_detail(resp)),
                [],
                [],
                [],
                [],
                "",
                {},
                "",
            )

        view = format_dossier_view(resp.json())
        return (
            view.dossier_id,
            view.banner_html,
            view.findings_rows,
            view.evidence_gallery,
            view.tariff_rows,
            view.tax_rows,
            view.trace_markdown,
            view.raw_payload,
            "_Awaiting declarant sign-off._",
        )

    async def handle_live_audit(
        uploaded_files: list[str] | None,
        dossier_id: str,
        preferential_eur1: bool,
        request: gr.Request,
    ) -> tuple[
        str,
        str,
        list[list[str]],
        list[tuple[Image.Image, str]],
        list[list[str]],
        list[list[str]],
        str,
        dict[str, Any],
        str,
    ]:
        if not uploaded_files:
            return (
                "",
                build_error_banner_html(
                    "Upload at least one PDF document before running a live audit."
                ),
                [],
                [],
                [],
                [],
                "",
                {},
                "",
            )

        multipart_files: list[tuple[str, tuple[str, bytes, str]]] = []
        for file_path in uploaded_files:
            path = Path(file_path)
            multipart_files.append(
                ("files", (path.name, path.read_bytes(), "application/pdf"))
            )

        form_data: dict[str, str] = {
            "preferential_eur1": str(preferential_eur1).lower()
        }
        if dossier_id.strip():
            form_data["dossier_id"] = dossier_id.strip()

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_app),
            base_url="http://local",
            timeout=300.0,
        ) as client:
            resp = await client.post(
                "/api/v1/dossiers/audit",
                files=multipart_files,
                data=form_data,
                headers=_client_ip_headers(request),
            )

        if resp.status_code != 200:
            return (
                "",
                build_error_banner_html(_extract_error_detail(resp)),
                [],
                [],
                [],
                [],
                "",
                {},
                "",
            )

        view = format_dossier_view(resp.json())
        return (
            view.dossier_id,
            view.banner_html,
            view.findings_rows,
            view.evidence_gallery,
            view.tariff_rows,
            view.tax_rows,
            view.trace_markdown,
            view.raw_payload,
            "_Awaiting declarant sign-off._",
        )

    async def handle_sign_off(
        active_dossier_id: str,
        declarant_name: str,
        decision: str,
        override_reason: str,
        notes: str,
    ) -> str:
        if not active_dossier_id:
            return "**Error:** Load or audit a dossier before submitting sign-off."
        if len(declarant_name.strip()) < 2:
            return "**Error:** Enter the declarant's full name (at least 2 characters)."

        payload: dict[str, Any] = {
            "declarant_name": declarant_name.strip(),
            "decision": decision,
            "override_reason": override_reason.strip() or None,
            "notes": notes.strip() or None,
        }
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_app),
            base_url="http://local",
            timeout=30.0,
        ) as client:
            resp = await client.post(
                f"/api/v1/dossiers/{active_dossier_id}/sign-off",
                json=payload,
            )

        if resp.status_code != 200:
            return f"**Sign-Off Blocked:** {_extract_error_detail(resp)}"

        return format_signoff_receipt(resp.json())

    blocks_kwargs: dict[str, Any] = {
        "title": "Tunisian Customs Clearance Pre-Audit Copilot",
    }
    if not _MOUNT_ACCEPTS_APP_STYLING:
        blocks_kwargs["theme"] = _build_workspace_theme()
        blocks_kwargs["css"] = WORKSPACE_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        active_dossier_state = gr.State(value="")

        gr.Markdown(
            "# L'Agent IA de Dédouanement — Tunisian Customs Pre-Audit Copilot\n"
            "Multimodal document reconciliation, grounded Tunisian NGP tariff classification, "
            "and deterministic DD / FODEC / TVA / RPD tax verification powered by NVIDIA NIM.\n\n"
            "> **Governance Notice:** Decision-support pre-audit only. Final customs declarations "
            "remain the legal responsibility of the licensed *commissionnaire en douane agréé*. "
            "OpenAPI docs are available at `/docs`."
        )

        with gr.Row():
            with gr.Column(scale=1):
                demo_btn = gr.Button(
                    "Load Pre-Audited Demo Dossier (Instant)",
                    variant="primary",
                )
                gr.Markdown(
                    "Loads the cached Port of Radès industrial import dossier "
                    "(Commercial Invoice + Packing List + B/L) with zero API latency."
                )

            with gr.Column(scale=2):
                pdf_upload = gr.File(
                    label="Upload Dossier PDFs (Invoice, Packing List, Bill of Lading)",
                    file_count="multiple",
                    file_types=[".pdf"],
                    type="filepath",
                )
                with gr.Row():
                    dossier_id_input = gr.Textbox(
                        label="Dossier ID (optional)",
                        placeholder="e.g. RADES-2026-0912",
                    )
                    eur1_checkbox = gr.Checkbox(
                        label="EUR.1 Preferential Origin (0% DD)",
                        value=False,
                    )
                run_audit_btn = gr.Button("Run Live Pre-Audit", variant="secondary")

        status_banner = gr.HTML(value=build_empty_banner_html())

        with gr.Tabs():
            with gr.Tab("1. Audit Discrepancies & Visual Evidence"):
                findings_table = gr.Dataframe(
                    headers=_FINDINGS_HEADERS,
                    label="Cross-Document Reconciliation Findings",
                    interactive=False,
                    wrap=True,
                )
                evidence_gallery = gr.Gallery(
                    label="Cropped Source Evidence (Bounding-Box Verification)",
                    columns=2,
                    object_fit="contain",
                    height="auto",
                )

            with gr.Tab("2. NGP Tariff Classification"):
                tariff_table = gr.Dataframe(
                    headers=_TARIFF_HEADERS,
                    label="Grounded Tunisian NGP Classifications",
                    interactive=False,
                    wrap=True,
                )

            with gr.Tab("3. Tunisian Tax Cascade (TND)"):
                tax_table = gr.Dataframe(
                    headers=_TAX_HEADERS,
                    label="CIF -> DD -> FODEC -> TVA -> RPD Breakdown",
                    interactive=False,
                    wrap=True,
                )

            with gr.Tab("4. Agent Trace & Raw JSON"):
                trace_md = gr.Markdown(
                    value="_Run or load a dossier to inspect the trace._"
                )
                raw_json = gr.JSON(label="Structured DossierAuditResult")

        gr.Markdown("---\n## Declarant Sign-Off (Human-in-the-Loop Governance)")
        with gr.Row():
            declarant_input = gr.Textbox(
                label="Declarant Name",
                placeholder="e.g. Amine Ben Ali",
            )
            decision_radio = gr.Radio(
                choices=["APPROVED", "REJECTED", "ESCALATED"],
                value="ESCALATED",
                label="Decision",
            )
        with gr.Row():
            override_input = gr.Textbox(
                label="Critical Override Justification (required to APPROVE blocked dossiers)",
                placeholder="Document verified amendment or port customs confirmation (min 10 chars)...",
            )
            notes_input = gr.Textbox(
                label="Audit Notes (optional)",
                placeholder="Additional filing remarks...",
            )
        signoff_btn = gr.Button("Record Declarant Sign-Off", variant="primary")
        signoff_output = gr.Markdown(value="_No sign-off recorded yet._")

        audit_outputs = [
            active_dossier_state,
            status_banner,
            findings_table,
            evidence_gallery,
            tariff_table,
            tax_table,
            trace_md,
            raw_json,
            signoff_output,
        ]

        demo_btn.click(
            fn=handle_load_sample,
            inputs=[],
            outputs=audit_outputs,
        )
        run_audit_btn.click(
            fn=handle_live_audit,
            inputs=[pdf_upload, dossier_id_input, eur1_checkbox],
            outputs=audit_outputs,
        )
        signoff_btn.click(
            fn=handle_sign_off,
            inputs=[
                active_dossier_state,
                declarant_input,
                decision_radio,
                override_input,
                notes_input,
            ],
            outputs=[signoff_output],
        )

    return cast(gr.Blocks, demo)


def create_web_app() -> FastAPI:
    """Create the unified FastAPI + Gradio application for local run & deployment."""
    api_app = create_app()
    demo = build_gradio_blocks(api_app)
    mount_kwargs: dict[str, Any] = {"path": "/"}
    if _MOUNT_ACCEPTS_APP_STYLING:
        mount_kwargs["theme"] = _build_workspace_theme()
        mount_kwargs["css"] = WORKSPACE_CSS
    mount_fn = cast(Any, gr.mount_gradio_app)
    return cast(FastAPI, mount_fn(api_app, demo, **mount_kwargs))
