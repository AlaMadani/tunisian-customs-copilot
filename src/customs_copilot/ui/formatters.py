# src/customs_copilot/ui/formatters.py
from __future__ import annotations

import base64
import html
import io
from dataclasses import dataclass
from typing import Any

from PIL import Image

_STATUS_STYLES: dict[str, tuple[str, str, str]] = {
    "READY_FOR_DECLARANT_SIGN_OFF": (
        "#14532d",
        "#dcfce7",
        "READY FOR DECLARANT SIGN-OFF",
    ),
    "NEEDS_HUMAN_REVIEW": (
        "#78350f",
        "#fef3c7",
        "NEEDS HUMAN REVIEW",
    ),
    "BLOCKED_CRITICAL_ERRORS": (
        "#7f1d1d",
        "#fee2e2",
        "BLOCKED — CRITICAL DISCREPANCIES",
    ),
}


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
        page = bbox.get("page", 1) if isinstance(bbox, dict) else _pick(crop, "page", default=1)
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
    fg, bg, label = _STATUS_STYLES.get(status, ("#1f2937", "#f3f4f6", status))
    source_tag = "Cached Demo" if cached else "Live NVIDIA NIM"
    safe_id = html.escape(dossier_id)
    safe_label = html.escape(label)
    safe_duties = html.escape(total_duties_str)
    return (
        f'<div style="border-left:6px solid {fg};background:{bg};color:{fg};'
        f'padding:14px 18px;border-radius:8px;margin-bottom:8px;">'
        f'<div style="font-size:1.1rem;font-weight:700;">{safe_label}</div>'
        f'<div style="margin-top:6px;font-size:0.92rem;display:flex;flex-wrap:wrap;gap:16px;">'
        f"<span><strong>Dossier:</strong> {safe_id}</span>"
        f"<span><strong>Source:</strong> {source_tag} ({elapsed_ms} ms)</span>"
        f"<span><strong>Critical:</strong> {critical_count}</span>"
        f"<span><strong>Warnings:</strong> {warning_count}</span>"
        f"<span><strong>Self-Correction Retries:</strong> {retries}</span>"
        f"<span><strong>Est. Duties &amp; Taxes:</strong> {safe_duties}</span>"
        f"</div></div>"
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
