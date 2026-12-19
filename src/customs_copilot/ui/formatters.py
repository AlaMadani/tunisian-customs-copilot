# src/customs_copilot/ui/formatters.py
from __future__ import annotations

import base64
import html
import io
from dataclasses import dataclass
from typing import Any

from PIL import Image

# Semantic banner metadata: status -> (css_modifier, indicator_dot_label, display_title)
_STATUS_META: dict[str, tuple[str, str, str]] = {
    "READY_FOR_DECLARANT_SIGN_OFF": (
        "ready",
        "PASS",
        "READY FOR DECLARANT SIGN-OFF",
    ),
    "NEEDS_HUMAN_REVIEW": (
        "review",
        "REVIEW",
        "NEEDS HUMAN REVIEW",
    ),
    "BLOCKED_CRITICAL_ERRORS": (
        "blocked",
        "BLOCKED",
        "BLOCKED — CRITICAL DISCREPANCIES",
    ),
}

# Shared Light & Dark mode CSS injected once by gradio_app.py.
# Scoped explicitly to `.cc-banner` and `.dark` so Gradio's `.prose` / dark-mode
# text rules never override banner foreground colors.
WORKSPACE_CSS = """
.cc-banner {
    --cc-bg: #f8fafc;
    --cc-border: #64748b;
    --cc-outline: #e2e8f0;
    --cc-title: #0f172a;
    --cc-text: #334155;
    --cc-muted: #475569;
    --cc-chip-bg: rgba(15, 23, 42, 0.04);
    --cc-chip-border: rgba(15, 23, 42, 0.12);
    --cc-pill-bg: #e2e8f0;
    --cc-pill-text: #0f172a;

    background: var(--cc-bg) !important;
    border: 1px solid var(--cc-outline) !important;
    border-left: 6px solid var(--cc-border) !important;
    border-radius: 10px !important;
    padding: 16px 20px !important;
    margin: 6px 0 10px 0 !important;
    color: var(--cc-text) !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
}

.cc-banner * {
    color: inherit !important;
}

.cc-banner--ready {
    --cc-bg: #ecfdf5;
    --cc-border: #16a34a;
    --cc-outline: #bbf7d0;
    --cc-title: #14532d;
    --cc-text: #166534;
    --cc-muted: #15803d;
    --cc-chip-bg: rgba(22, 163, 74, 0.08);
    --cc-chip-border: rgba(22, 163, 74, 0.24);
    --cc-pill-bg: #16a34a;
    --cc-pill-text: #ffffff;
}

.cc-banner--review {
    --cc-bg: #fffbeb;
    --cc-border: #d97706;
    --cc-outline: #fde68a;
    --cc-title: #78350f;
    --cc-text: #92400e;
    --cc-muted: #b45309;
    --cc-chip-bg: rgba(217, 119, 6, 0.08);
    --cc-chip-border: rgba(217, 119, 6, 0.26);
    --cc-pill-bg: #d97706;
    --cc-pill-text: #ffffff;
}

.cc-banner--blocked,
.cc-banner--error {
    --cc-bg: #fef2f2;
    --cc-border: #dc2626;
    --cc-outline: #fecaca;
    --cc-title: #7f1d1d;
    --cc-text: #991b1b;
    --cc-muted: #b91c1c;
    --cc-chip-bg: rgba(220, 38, 38, 0.07);
    --cc-chip-border: rgba(220, 38, 38, 0.22);
    --cc-pill-bg: #dc2626;
    --cc-pill-text: #ffffff;
}

/* Gradio Dark Mode overrides (body.dark / .dark) */
.dark .cc-banner {
    --cc-bg: #111827;
    --cc-border: #64748b;
    --cc-outline: #334155;
    --cc-title: #f8fafc;
    --cc-text: #e2e8f0;
    --cc-muted: #94a3b8;
    --cc-chip-bg: rgba(148, 163, 184, 0.12);
    --cc-chip-border: rgba(148, 163, 184, 0.24);
    --cc-pill-bg: #334155;
    --cc-pill-text: #f8fafc;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
}

.dark .cc-banner--ready {
    --cc-bg: #072617;
    --cc-border: #22c55e;
    --cc-outline: #14532d;
    --cc-title: #dcfce7;
    --cc-text: #bbf7d0;
    --cc-muted: #86efac;
    --cc-chip-bg: rgba(34, 197, 94, 0.14);
    --cc-chip-border: rgba(34, 197, 94, 0.30);
    --cc-pill-bg: #16a34a;
    --cc-pill-text: #ffffff;
}

.dark .cc-banner--review {
    --cc-bg: #291c07;
    --cc-border: #f59e0b;
    --cc-outline: #78350f;
    --cc-title: #fef3c7;
    --cc-text: #fde68a;
    --cc-muted: #fcd34d;
    --cc-chip-bg: rgba(245, 158, 11, 0.14);
    --cc-chip-border: rgba(245, 158, 11, 0.30);
    --cc-pill-bg: #d97706;
    --cc-pill-text: #ffffff;
}

.dark .cc-banner--blocked,
.dark .cc-banner--error {
    --cc-bg: #2a0f14;
    --cc-border: #ef4444;
    --cc-outline: #7f1d1d;
    --cc-title: #fee2e2;
    --cc-text: #fecaca;
    --cc-muted: #fca5a5;
    --cc-chip-bg: rgba(239, 68, 68, 0.15);
    --cc-chip-border: rgba(239, 68, 68, 0.32);
    --cc-pill-bg: #dc2626;
    --cc-pill-text: #ffffff;
}

.cc-banner__header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
}

.cc-banner__title-group {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}

.cc-banner__pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--cc-pill-bg) !important;
    color: var(--cc-pill-text) !important;
}

.cc-banner__title {
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: 0.01em;
    color: var(--cc-title) !important;
}

.cc-banner__source {
    font-size: 0.82rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--cc-chip-bg) !important;
    border: 1px solid var(--cc-chip-border) !important;
    color: var(--cc-muted) !important;
}

.cc-banner__metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-top: 12px;
}

.cc-banner__metric {
    background: var(--cc-chip-bg) !important;
    border: 1px solid var(--cc-chip-border) !important;
    border-radius: 8px;
    padding: 8px 12px;
    display: flex;
    flex-direction: column;
    gap: 2px;
}

.cc-banner__label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--cc-muted) !important;
}

.cc-banner__value {
    font-size: 0.96rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--cc-title) !important;
}

.cc-banner__message {
    font-size: 0.94rem;
    line-height: 1.5;
    color: var(--cc-text) !important;
}
"""


@dataclass(frozen=True)
class FormattedDossierView:
    dossier_id: str
    status: str
    banner_html: str
    findings_rows: list[list[str]]
    tariff_rows: list[list[str]]
    tax_rows: list[list[str]]
    evidence_gallery: list[tuple[Image.Image, str]]
    trace_markdown: str
    raw_payload: dict[str, Any]


def build_empty_banner_html() -> str:
    """Render the initial neutral workspace prompt banner (light & dark mode safe)."""
    return (
        '<div class="cc-banner cc-banner--neutral">'
        '<div class="cc-banner__message">'
        "Load the pre-audited demo dossier for an instant walkthrough, or upload your own "
        "Commercial Invoice, Packing List, and Bill of Lading PDFs."
        "</div></div>"
    )


def build_error_banner_html(message: str) -> str:
    """Render an escaped error alert banner (light & dark mode safe)."""
    safe_msg = html.escape(message)
    return (
        '<div class="cc-banner cc-banner--error">'
        '<div class="cc-banner__header">'
        '<div class="cc-banner__title-group">'
        '<span class="cc-banner__pill">ERROR</span>'
        '<span class="cc-banner__title">Request Could Not Be Completed</span>'
        "</div></div>"
        f'<div class="cc-banner__message" style="margin-top:8px;">{safe_msg}</div>'
        "</div>"
    )


def _pick(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _fmt_num(value: Any, decimals: int = 3) -> str:
    if value is None or value == "":
        return "—"
    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(value: Any) -> str:
    if value is None or value == "":
        return "—"
    try:
        num = float(value)
        if 0.0 < num < 1.0:
            num *= 100.0
        return f"{num:.1f}%"
    except (TypeError, ValueError):
        return str(value)


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _decode_png_base64(b64_data: str) -> Image.Image | None:
    cleaned = b64_data.strip()
    if "," in cleaned and cleaned.startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    try:
        raw = base64.b64decode(cleaned)
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img
    except Exception:
        return None


def _extract_findings(result: dict[str, Any]) -> list[dict[str, Any]]:
    report = _pick(result, "audit_report", "reconciliation_report")
    if isinstance(report, dict):
        findings = report.get("findings")
        if isinstance(findings, list):
            return [f for f in findings if isinstance(f, dict)]
    direct = _pick(result, "audit_findings", "findings", default=[])
    if isinstance(direct, list):
        return [f for f in direct if isinstance(f, dict)]
    return []


def _extract_tariffs(result: dict[str, Any]) -> list[dict[str, Any]]:
    items = _pick(
        result,
        "tariff_classifications",
        "hs_classifications",
        "classifications",
        default=[],
    )
    if isinstance(items, list):
        return [item for item in items if isinstance(item, dict)]
    return []


def _extract_tax_summary(result: dict[str, Any]) -> dict[str, Any]:
    tax = _pick(result, "tax_calculation", "tax_breakdown", "tax_summary", "taxes")
    if isinstance(tax, dict):
        return tax
    report = _pick(result, "audit_report", "reconciliation_report")
    if isinstance(report, dict) and (
        "tax_estimates" in report or "total_estimated_duties_tnd" in report
    ):
        return report
    return {}


def _build_findings_rows(findings: list[dict[str, Any]]) -> list[list[str]]:
    if not findings:
        return [["PASS", "—", "—", "No cross-document discrepancies detected.", "No"]]
    rows: list[list[str]] = []
    for f in findings:
        rows.append(
            [
                str(_pick(f, "severity", default="INFO")),
                str(_pick(f, "rule_id", "code", default="—")),
                str(_pick(f, "field_path", "field", default="—")),
                str(_pick(f, "message", "description", default="")),
                "Yes" if bool(_pick(f, "reextractable", default=False)) else "No",
            ]
        )
    return rows


def _build_tariff_rows(tariffs: list[dict[str, Any]]) -> list[list[str]]:
    if not tariffs:
        return [
            ["—", "No tariff classifications available.", "—", "—", "—", "—", "—", "—"]
        ]
    rows: list[list[str]] = []
    for idx, item in enumerate(tariffs, start=1):
        match_val = _pick(item, "matches_declared_hs6", "hs6_match", "hs_match")
        match_str = (
            "Yes" if match_val is True else ("No" if match_val is False else "—")
        )
        rows.append(
            [
                str(_pick(item, "line_number", default=idx)),
                str(_pick(item, "item_description", "description", default="—")),
                str(_pick(item, "declared_hs_code", "invoice_hs_code", default="—")),
                str(
                    _pick(
                        item, "recommended_ngp_code", "ngp_code", "hs_code", default="—"
                    )
                ),
                _fmt_pct(_pick(item, "duty_rate_dd", "dd_rate", "duty_rate")),
                _fmt_pct(_pick(item, "vat_rate_tva", "tva_rate", "vat_rate")),
                match_str,
                str(
                    _pick(item, "reasoning", "justification", "rationale", default="—")
                ),
            ]
        )
    return rows


def _build_tax_rows(tax: dict[str, Any]) -> tuple[list[list[str]], str]:
    if not tax:
        return [
            ["—", "Tax calculation unavailable.", "—", "—", "—", "—", "—", "—"]
        ], "—"

    lines = _pick(
        tax, "tax_estimates", "line_items", "lines", "line_breakdowns", default=[]
    )
    rows: list[list[str]] = []
    totals = {"cif": 0.0, "dd": 0.0, "fodec": 0.0, "tva": 0.0, "rpd": 0.0, "all": 0.0}
    seen = {k: False for k in totals}

    if isinstance(lines, list):
        for idx, line in enumerate(lines, start=1):
            if not isinstance(line, dict):
                continue
            cif = _pick(
                line,
                "cif_value_tnd",
                "cif_tnd",
                "customs_value_tnd",
                "customs_value_cif_tnd",
            )
            dd = _pick(
                line,
                "dd_tnd",
                "dd_amount_tnd",
                "customs_duty_tnd",
                "customs_duty_dd_tnd",
            )
            fodec = _pick(line, "fodec_tnd", "fodec_amount_tnd")
            tva = _pick(line, "tva_tnd", "tva_amount_tnd", "vat_tnd", "vat_tva_tnd")
            rpd = _pick(line, "rpd_tnd", "rpd_amount_tnd")
            line_total = _pick(
                line,
                "total_duties_tnd",
                "total_taxes_tnd",
                "total_tax_tnd",
                "line_total_tax_tnd",
                "total_duties_and_taxes_tnd",
            )

            for key, raw in (
                ("cif", cif),
                ("dd", dd),
                ("fodec", fodec),
                ("tva", tva),
                ("rpd", rpd),
                ("all", line_total),
            ):
                parsed = _to_float(raw)
                if parsed is not None:
                    totals[key] += parsed
                    seen[key] = True

            rows.append(
                [
                    str(_pick(line, "line_number", default=idx)),
                    str(
                        _pick(
                            line,
                            "ngp_code",
                            "hs_code",
                            "item_description",
                            "description",
                            default="—",
                        )
                    ),
                    _fmt_num(cif),
                    _fmt_num(dd),
                    _fmt_num(fodec),
                    _fmt_num(tva),
                    _fmt_num(rpd),
                    _fmt_num(line_total),
                ]
            )

    total_cif = _pick(tax, "total_cif_tnd", "cif_value_tnd")
    total_dd = _pick(tax, "total_dd_tnd", "dd_tnd")
    total_fodec = _pick(tax, "total_fodec_tnd", "fodec_tnd")
    total_tva = _pick(tax, "total_tva_tnd", "tva_tnd")
    total_rpd = _pick(tax, "total_rpd_tnd", "rpd_tnd")
    total_duties = _pick(
        tax,
        "total_estimated_duties_tnd",
        "total_duties_and_taxes_tnd",
        "total_duties_tnd",
        "total_taxes_tnd",
        "grand_total_tnd",
    )

    rows.append(
        [
            "TOTAL",
            "Dossier Aggregate (TND)",
            _fmt_num(
                total_cif
                if total_cif is not None
                else (totals["cif"] if seen["cif"] else None)
            ),
            _fmt_num(
                total_dd
                if total_dd is not None
                else (totals["dd"] if seen["dd"] else None)
            ),
            _fmt_num(
                total_fodec
                if total_fodec is not None
                else (totals["fodec"] if seen["fodec"] else None)
            ),
            _fmt_num(
                total_tva
                if total_tva is not None
                else (totals["tva"] if seen["tva"] else None)
            ),
            _fmt_num(
                total_rpd
                if total_rpd is not None
                else (totals["rpd"] if seen["rpd"] else None)
            ),
            _fmt_num(
                total_duties
                if total_duties is not None
                else (totals["all"] if seen["all"] else None)
            ),
        ]
    )
    resolved_total = (
        total_duties
        if total_duties is not None
        else (totals["all"] if seen["all"] else None)
    )
    return rows, f"{_fmt_num(resolved_total)} TND"


def _build_evidence_gallery(result: dict[str, Any]) -> list[tuple[Image.Image, str]]:
    crops = _pick(result, "evidence_crops", "crops", default=[])
    if not isinstance(crops, list):
        return []
    gallery: list[tuple[Image.Image, str]] = []
    for crop in crops:
        if not isinstance(crop, dict):
            continue
        b64 = _pick(crop, "image_base64", "png_base64", "base64_png")
        if not isinstance(b64, str) or not b64:
            continue
        img = _decode_png_base64(b64)
        if img is None:
            continue
        rule_id = str(_pick(crop, "rule_id", default="EVIDENCE"))
        field_path = str(_pick(crop, "field_path", default="document"))
        doc_type = str(_pick(crop, "doc_type", default=""))
        bbox = crop.get("bbox")
        page = (
            bbox.get("page", 1)
            if isinstance(bbox, dict)
            else _pick(crop, "page", default=1)
        )
        location = f"{doc_type} p.{page}".strip() if doc_type else f"p.{page}"
        caption = f"{rule_id} | {field_path} ({location})"
        gallery.append((img, caption))
    return gallery


def _build_trace_markdown(result: dict[str, Any]) -> str:
    trace = _pick(result, "execution_trace", "trace", "node_trace", default=[])
    if not isinstance(trace, list) or not trace:
        return "_No execution trace recorded._"
    lines = ["### LangGraph Execution Trace"]
    for idx, step in enumerate(trace, start=1):
        lines.append(f"{idx}. `{step}`")
    return "\n".join(lines)


def _metric_card(label: str, value: str) -> str:
    return (
        '<div class="cc-banner__metric">'
        f'<span class="cc-banner__label">{html.escape(label)}</span>'
        f'<span class="cc-banner__value">{html.escape(value)}</span>'
        "</div>"
    )


def _build_banner_html(
    *,
    dossier_id: str,
    status: str,
    cached: bool,
    elapsed_ms: int,
    retries: int,
    critical_count: int,
    warning_count: int,
    total_duties_str: str,
) -> str:
    modifier, pill, label = _STATUS_META.get(status, ("neutral", "STATUS", status))
    source_tag = "Cached Demo" if cached else "Live NVIDIA NIM"
    safe_label = html.escape(label)
    safe_pill = html.escape(pill)
    safe_source = html.escape(f"{source_tag} ({elapsed_ms} ms)")

    metrics_html = "".join(
        [
            _metric_card("Dossier", dossier_id),
            _metric_card("Critical", str(critical_count)),
            _metric_card("Warnings", str(warning_count)),
            _metric_card("Self-Correction Retries", str(retries)),
            _metric_card("Est. Duties & Taxes", total_duties_str),
        ]
    )

    return (
        f'<div class="cc-banner cc-banner--{modifier}">'
        '<div class="cc-banner__header">'
        '<div class="cc-banner__title-group">'
        f'<span class="cc-banner__pill">{safe_pill}</span>'
        f'<span class="cc-banner__title">{safe_label}</span>'
        "</div>"
        f'<span class="cc-banner__source">{safe_source}</span>'
        "</div>"
        f'<div class="cc-banner__metrics">{metrics_html}</div>'
        "</div>"
    )


def format_dossier_view(audit_response: dict[str, Any]) -> FormattedDossierView:
    """Transform an API AuditResponse JSON dict into display-ready Gradio components."""
    cached = bool(audit_response.get("cached", False))
    elapsed_ms = int(audit_response.get("elapsed_ms", 0))
    result = audit_response.get("result")
    if not isinstance(result, dict):
        result = audit_response

    dossier_id = str(_pick(result, "dossier_id", default="UNKNOWN"))
    status = str(_pick(result, "status", default="NEEDS_HUMAN_REVIEW"))
    retries = int(_pick(result, "reextraction_attempts", default=0))

    findings = _extract_findings(result)
    tariffs = _extract_tariffs(result)
    tax = _extract_tax_summary(result)

    critical_count = sum(
        1 for f in findings if str(f.get("severity", "")).upper() == "CRITICAL"
    )
    warning_count = sum(
        1 for f in findings if str(f.get("severity", "")).upper() == "WARNING"
    )

    findings_rows = _build_findings_rows(findings)
    tariff_rows = _build_tariff_rows(tariffs)
    tax_rows, total_duties_str = _build_tax_rows(tax)
    evidence_gallery = _build_evidence_gallery(result)
    trace_md = _build_trace_markdown(result)
    banner_html = _build_banner_html(
        dossier_id=dossier_id,
        status=status,
        cached=cached,
        elapsed_ms=elapsed_ms,
        retries=retries,
        critical_count=critical_count,
        warning_count=warning_count,
        total_duties_str=total_duties_str,
    )

    return FormattedDossierView(
        dossier_id=dossier_id,
        status=status,
        banner_html=banner_html,
        findings_rows=findings_rows,
        tariff_rows=tariff_rows,
        tax_rows=tax_rows,
        evidence_gallery=evidence_gallery,
        trace_markdown=trace_md,
        raw_payload=result,
    )


def format_signoff_receipt(record: dict[str, Any]) -> str:
    """Render a signed declarant governance record as Markdown."""
    dossier_id = record.get("dossier_id", "—")
    decision = record.get("decision", "—")
    declarant = record.get("declarant_name", "—")
    signed_at = record.get("signed_at", "—")
    override_reason = record.get("override_reason")
    notes = record.get("notes")

    lines = [
        f"### Sign-Off Recorded: `{decision}`",
        f"- **Dossier ID:** `{dossier_id}`",
        f"- **Declarant:** {declarant}",
        f"- **Timestamp (UTC):** `{signed_at}`",
    ]
    if override_reason:
        lines.append(f"- **Critical Override Justification:** {override_reason}")
    if notes:
        lines.append(f"- **Notes:** {notes}")
    return "\n".join(lines)
