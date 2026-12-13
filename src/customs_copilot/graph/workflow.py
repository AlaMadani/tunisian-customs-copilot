from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from customs_copilot.config.settings import Settings, get_settings
from customs_copilot.graph.nodes import DossierNodes
from customs_copilot.graph.state import DossierGraphState
from customs_copilot.providers.base import ModelProvider
from customs_copilot.rag.tariff_index import TariffHybridIndex
from customs_copilot.schemas.dossier import DossierAuditResult


def _route_after_audit(
    state: DossierGraphState,
) -> Literal["targeted_reextract", "finalize_review"]:
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)
    if retry_count >= max_retries:
        return "finalize_review"

    report = state.get("audit_report")
    if report is None:
        return "finalize_review"

    has_reextractable_critical = any(
        f.severity == "CRITICAL" and f.reextractable and f.bbox is not None
        for f in report.findings
    )
    if has_reextractable_critical:
        return "targeted_reextract"
    return "finalize_review"


def build_dossier_graph(
    provider: ModelProvider,
    tariff_index: TariffHybridIndex,
    settings: Settings | None = None,
) -> CompiledStateGraph[DossierGraphState, None, DossierGraphState, DossierGraphState]:
    cfg = settings or get_settings()
    nodes = DossierNodes(provider=provider, tariff_index=tariff_index, settings=cfg)

    graph = StateGraph(DossierGraphState)
    graph.add_node("ingest_and_extract", nodes.ingest_and_extract)
    graph.add_node("classify_tariffs", nodes.classify_tariffs)
    graph.add_node("deterministic_audit", nodes.deterministic_audit)
    graph.add_node("targeted_reextract", nodes.targeted_reextract)
    graph.add_node("finalize_review", nodes.finalize_review)

    graph.add_edge(START, "ingest_and_extract")
    graph.add_edge("ingest_and_extract", "classify_tariffs")
    graph.add_edge("classify_tariffs", "deterministic_audit")
    graph.add_conditional_edges(
        "deterministic_audit",
        _route_after_audit,
        {
            "targeted_reextract": "targeted_reextract",
            "finalize_review": "finalize_review",
        },
    )
    graph.add_edge("targeted_reextract", "deterministic_audit")
    graph.add_edge("finalize_review", END)

    return graph.compile()


async def run_dossier_pipeline(
    pdf_inputs: list[tuple[str, bytes]],
    provider: ModelProvider,
    tariff_index: TariffHybridIndex,
    *,
    dossier_id: str = "DOSSIER-001",
    preferential_eur1: bool = False,
    settings: Settings | None = None,
) -> DossierAuditResult:
    """Convenience entry point to execute the full LangGraph customs pre-audit pipeline."""
    app = build_dossier_graph(
        provider=provider, tariff_index=tariff_index, settings=settings
    )
    initial_state: DossierGraphState = {
        "dossier_id": dossier_id,
        "pdf_inputs": pdf_inputs,
        "preferential_eur1": preferential_eur1,
    }
    final_state = await app.ainvoke(initial_state)
    result = final_state.get("final_result")
    if not isinstance(result, DossierAuditResult):
        raise RuntimeError("Workflow completed without producing a DossierAuditResult.")
    return result


__all__ = [
    "DossierAuditResult",
    "build_dossier_graph",
    "run_dossier_pipeline",
]
