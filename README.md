<div align="center">

# Tunisian Customs Clearance Copilot
### *Copilote IA de Pré-Audit Douanier & Classification Tarifaire (Human-in-the-Loop)*

🔗 **Live Platform:** [customs-copilot.up.railway.app](https://customs-copilot.up.railway.app)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://www.langchain.com/langgraph)
[![Pydantic v2](https://img.shields.io/badge/Contracts-Pydantic%20v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![NVIDIA NIM](https://img.shields.io/badge/Inference-NVIDIA%20NIM-76B900?logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![Ruff](https://img.shields.io/badge/Linter-Ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Mypy Strict](https://img.shields.io/badge/Typing-mypy%20strict-2A6DB2)](https://mypy-lang.org/)
[![License: Proprietary](https://img.shields.io/badge/License-Proprietary%20%7C%20All%20Rights%20Reserved-1f2937.svg)](#9-compliance-disclaimer--proprietary-notice)

**Turn a 3-hour manual import dossier into a 15-minute verified customs pre-audit—with zero LLM math, grounded Tunisian NGP tariff classification, and 1-second bounding-box visual proof.**

</div>

---

<p align="center">
  <img src="data/photo.png" alt="Bounding-box evidence highlighting HS code 8413.70.21 on a commercial invoice PDF" width="820" />
</p>

---

## 1. The Problem & Product Philosophy

Customs brokers and freight forwarders (*transitaires* and *commissionnaires en douane*) operating across **Tunisia (Port of Radès, Tunis, Sousse, Sfax)**, **Morocco**, and **France / Francophone EU** process hundreds of multi-document import dossiers every month. A single shipment dossier frequently spans 10 to 50+ scanned pages: Commercial Invoices, Packing Lists, Bills of Lading (*connaissements*), EUR.1 Origin Certificates, and Freight Bills.

- **Manual Bottleneck:** Declarants spend hours re-keying line items, cross-checking weights, and searching thousands of pages of the *Tarif Douanier* (HS / Tunisian 10-digit NGP nomenclature).
- **High-Cost Discrepancies:** A small mismatch—such as a net weight exceeding gross weight, a weight variance between the Packing List and Bill of Lading, a missing EUR.1 certificate on an EU preferential claim, or a misclassified HS code—triggers immediate customs holds, physical inspections, and severe port demurrage penalties (*surestaries*) costing thousands of euros per container.

### Why a Human-in-the-Loop Copilot (Not an Autonomous Agent)

> **Architectural Rule:** No licensed customs broker can legally permit an LLM to auto-file government declarations unattended—a single hallucinated HS code creates legal and fiscal liability.

This platform is engineered strictly as a **Human-in-the-Loop Pre-Audit & Drafting Copilot** built around four non-negotiable guarantees:

1. **Zero LLM Arithmetic:** Every line-item multiplication, grand-total reconciliation, weight tolerance check, CIF allocation, and Tunisian tax calculation runs in pure, deterministic Python using `Decimal` arithmetic.
2. **Visual Grounding on Every Field:** Every extracted value maps back to normalized $[0.0, 1.0]$ bounding-box coordinates on the source PDF page so a declarant can verify the original scan in 1 second.
3. **Bounded Self-Correction Without Hallucination:** When a mathematical or cross-document rule flags a `reextractable=True` field, a cyclic LangGraph workflow crops the exact region and visually re-verifies it up to a hard retry cap—recovering genuine OCR typos while refusing to alter authentic document errors.
4. **Enforced Declarant Governance:** Tariff recommendations are grounded strictly in the local Tunisian NGP index, and `BLOCKED_CRITICAL_ERRORS` dossiers cannot be approved via the sign-off API without a documented override justification (`HTTP 409 Conflict` guardrail).

---

## 2. Core Capabilities

### Shipped in V1
- **Multi-Document Ingestion & Vision-Layout Parsing:** Ingests Commercial Invoices, Packing Lists, and Bills of Lading. Renders PDF pages to PNG and extracts structured layout blocks, tables, and normalized coordinates via **NVIDIA Nemotron 3.5 Parse** with automatic vision failover to **`nvidia/nemotron-3.5-super-vl-120b-a12b`** (and text-only failover to **`nvidia/nemotron-3.5-lightning-30b-a3b`**).
- **Prompt-Guarded Strict Extraction:** Extracts validated Pydantic v2 schemas while explicitly instructing the model *not* to silently repair printed math errors—preserving genuine supplier discrepancies for the deterministic audit layer.
- **Grounded Hybrid Tariff RAG:** Combines BM25 French/English customs terminology search, dense embeddings (`nvidia/nemotron-3.5-embed-1b`, cached to disk), and neural reranking (`nvidia/nemotron-3.5-rerank-8b`) over the curated Tunisian 10-digit **NGP** nomenclature with HS-6 mismatch detection and legal rationale.
- **Deterministic Cross-Document Audit Engine (`R01`–`R09`):** Runs sub-second offline checks across Invoice, Packing List, and Bill of Lading with explicit `reextractable` routing flags.
- **Exact Tunisian Douane Tax Engine:** Computes CIF customs valuation (*Valeur en Douane*) and the full Tunisian duty cascade (`DD`, `FODEC`, `TVA`, `RPD`) to 3-decimal millime precision ($0.001\text{ TND}$), including EU `EUR.1` preferential duty exemptions and the $6.000\text{ TND}$ RPD floor.
- **LangGraph Cyclic Self-Correction & Evidence Cropping:** Automatically crops tight PNG evidence snippets around flagged bounding boxes, executes bounded re-verification (`max_reextraction_retries=2`), and records an auditable step-by-step execution trace.
- **Unified FastAPI + Gradio Declarant Workspace:** Serves a Swagger-documented REST API (`/api/v1/*`, `/docs`), sliding-window per-IP rate limiting (`X-Forwarded-For`-aware), a pre-warmed disk+memory demo cache for instant zero-cost walkthroughs, and a 4-tab Gradio workspace mounted at `/` with visual evidence crops and declarant sign-off controls.
- **Automated Evaluation Harness & CI:** Scores dossier runs across status accuracy, rule precision/recall/F1, NGP-10/HS-6 accuracy, TND tax tolerance, and visual evidence coverage, backed by GitHub Actions (`ruff`, `mypy --strict`, `pytest`, and offline benchmark regression).

### Product Roadmap (Post-V1 / Commercial Expansion)
- **National Portal Draft Exports:** Direct structured CSV/XML exports formatted for **SINDA / TTN** (Tunisia), **BADR** (Morocco), and **Delta** (France).
- **Verified Client SKU Memory:** Tenant-isolated persistent memory mapping recurring importer SKUs to broker-approved NGP codes.
- **Multi-Tenant Broker Workspace:** Role-based access control, persistent PostgreSQL audit logs, and expanded multi-chapter Tunisian NGP coverage.
- **Expanded Multi-Provider Evaluation Suite:** Multi-dossier anomaly benchmark comparing NVIDIA NIM and Gemini backends on latency, cost per dossier, and OCR self-healing rate.

### Explicitly Out of Scope (Compliance Guardrails)
- Unattended direct filing into government customs systems (requires licensed broker accreditation).
- General freight-forwarding ERP, accounting ledgers, or live container GPS tracking.

---

## 3. System Architecture

```text
  Shipment PDFs (Invoice, Packing List, Bill of Lading)
                             │
                             ▼
            [ FastAPI Upload Validation & IP Rate Limiter ]
                             │
                             ▼
            [ PDF Renderer (PyMuPDF) -> Page PNGs ]
                             │
                             ▼
      [ NVIDIA Nemotron 3.5 Parse ] ──(fallback)──▶ [ Nemotron 3.5 Super VL 120B ]
       (Layout Blocks + Tables + [0..1] BBoxes)
                             │
                             ▼
      [ Document Classifier + Strict Pydantic v2 Extractor ]
       (ModelProvider Protocol: NVIDIA NIM w/ Semaphore & Failover)
                             │
                             ▼
      [ Grounded Hybrid NGP Tariff RAG ]
       • BM25 + Nemotron Embed 1B (cached) + Nemotron Rerank 8B
       • 10-Digit NGP Recommendation & HS-6 Mismatch Detection
                             │
                             ▼
      [ 100% Deterministic Audit & Tax Engine ] ◀──────────────┐
       • R01–R09 Cross-Document Reconciliation Rules           │
       • Exact Decimal Tax Cascade (CIF -> DD/FODEC/TVA/RPD)   │
                             │                                 │
          ┌──────────────────┴──────────────────┐              │
          │ reextractable=True & retries < max  │              │
          ▼                                     │              │
   [ Targeted BBox Crop & Visual Re-Verify ] ───┘              │
                                                │              │
          ┌─────────────────────────────────────┘              │
          │ Passed or Max Retries Reached                      │
          ▼                                                    │
   [ Unified FastAPI + Mounted Gradio Workspace (Port 7860) ]  │
    • Cropped PNG Evidence Gallery + 4-Tab Audit Inspector
    • Mandatory Declarant Sign-Off API (409 Guardrail on Blocked Dossiers)
```

### Swappable Provider Layer (`ModelProvider` Protocol)
Core business logic never imports vendor HTTP clients directly. All document parsing, structured JSON extraction, embedding, and reranking calls go through the `ModelProvider` protocol in `src/customs_copilot/providers/base.py`, keeping the entire deterministic audit, RAG, graph, API, and UI stack testable completely offline.

---

## 4. Deterministic Audit Rules & Tunisian Tax Cascade

### Cross-Document Reconciliation Rules (`src/customs_copilot/audit/rules.py`)

| Rule ID | Severity | Check Description | Re-extractable |
| :--- | :--- | :--- | :---: |
| `R01_LINE_MATH` | `CRITICAL` | Verifies $\text{quantity} \times \text{unit\_price} = \text{line\_total}$ within tolerance | Yes |
| `R02_INVOICE_TOTAL` | `CRITICAL` | Verifies `declared_total` matches $\sum \text{lines}$ or $\sum \text{lines} + \text{freight} + \text{insurance}$ | Yes |
| `R03_NET_EXCEEDS_GROSS` | `CRITICAL` | Flags physically impossible Packing Lists where $\text{net weight} > \text{gross weight}$ | Yes |
| `R04_WEIGHT_PL_VS_BL` | `CRITICAL` | Flags gross weight variance $> 2\%$ between Packing List and Bill of Lading | Yes |
| `R05_PACKAGE_COUNT_MISMATCH` | `CRITICAL` | Flags package count inequality between Packing List and Bill of Lading | Yes |
| `R06_INVOICE_REF_MISMATCH` | `WARNING` | Cross-checks normalized invoice reference number on the Packing List | Yes |
| `R07_MISSING_CIF_FREIGHT` | `WARNING` | Alerts when pre-CIF Incoterms (`EXW`, `FCA`, `FAS`, `FOB`) declare $0.00$ freight | No |
| `R07_MISSING_CIF_INSURANCE` | `INFO` | Alerts when `CFR` / `CPT` invoices declare $0.00$ insurance | No |
| `R08_MISSING_HS_CODE` / `INVALID_HS_FORMAT` | `INFO` / `WARNING` | Validates 6/8/10-digit HS/NGP (or 11-digit NDP) structure; flags missing codes for Tariff RAG | Conditional |
| `R09_MISSING_PACKING_LIST` / `BILL_OF_LADING` | `WARNING` | Reports missing supporting documents or EUR.1 verification requirements | No |

### Tunisian Douane Duty Cascade (`src/customs_copilot/audit/tax_engine.py`)

All monetary calculations use `Decimal` rounded `ROUND_HALF_UP` to Tunisian millimes ($0.001\text{ TND}$). Under pre-CIF Incoterms, freight and insurance are allocated proportionally across invoice lines before FX conversion to TND:

$$\text{DD} = \text{CIF}_{\text{TND}} \times r_{\text{DD}} \quad \text{(drops to } 0\% \text{ with valid EU EUR.1 origin)}$$

$$\text{FODEC} = \text{CIF}_{\text{TND}} \times r_{\text{FODEC}} \quad (r_{\text{FODEC}} = 1\% \text{ when applicable})$$

$$\text{TVA} = (\text{CIF}_{\text{TND}} + \text{DD} + \text{FODEC}) \times r_{\text{TVA}}$$

$$\text{RPD} = \max\!\left(6.000\text{ TND},\; 0.03 \times (\text{DD} + \text{FODEC} + \text{TVA})\right)$$

$$\text{Total Duties} = \text{DD} + \text{FODEC} + \text{TVA} + \text{RPD}$$

---

## 5. Repository Structure

```text
tunisian-customs-copilot/
├── .github/workflows/ci.yml     # Automated CI (ruff, mypy, pytest, cached eval harness)
├── data/
│   ├── eval/                    # Benchmark ground-truth expectations (dossier_benchmark.json)
│   ├── samples/                 # Synthetic 3-PDF dossier & pre-warmed cached_demo_result.json
│   ├── tariff/                  # Curated Tunisian NGP/HS JSON corpus & embedding cache
│   └── photo.png                # Hero bounding-box evidence visual
├── scripts/
│   ├── generate_test_pdfs.py    # Synthetic 3-PDF Port of Rades dossier generator
│   ├── run_full_dossier_smoke.py# Live end-to-end NVIDIA NIM pipeline smoke test
│   ├── warm_sample_cache.py     # Pre-computes instant demo cache for zero-cost UI loads
│   └── run_eval.py              # CLI evaluation runner (--mode cached | live)
├── src/customs_copilot/
│   ├── config/                  # Typed pydantic-settings configuration & model registry
│   ├── schemas/                 # Strict Pydantic v2 contracts (Decimal + normalized BBox)
│   ├── providers/               # ModelProvider protocol & NVIDIA NIM client with failover
│   ├── extraction/              # PDF renderer, document classifier, extractor, bbox cropper
│   ├── audit/                   # 100% deterministic reconciliation rules & Tunisian tax engine
│   ├── rag/                     # Hybrid search (BM25 + dense cosine) + neural reranker
│   ├── graph/                   # LangGraph cyclic self-correction orchestrator & state machine
│   ├── api/                     # FastAPI service, IP rate limiter, sample cache, sign-off API
│   ├── ui/                      # Pure view formatters & mounted Gradio declarant workspace
│   └── eval/                    # Quantitative scoring harness (F1, NGP accuracy, tax error)
├── tests/
│   └── unit/                    # 40+ offline unit tests (schemas, audit, tax, RAG, graph, API, UI, eval)
├── app.py                       # Unified FastAPI + Gradio entry point (reads $PORT)
├── Dockerfile                   # Non-root production container (uv + Python 3.12-slim)
├── railway.json                 # Railway Docker build & /health deployment config
├── .env.example                 # Documented environment variable template
└── pyproject.toml               # Single source of truth (deps, ruff, mypy, pytest)
```

---

## 6. Quickstart & Local Development

### Prerequisites
- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** (Astral package & virtual environment manager)
- Optional: a free-tier **NVIDIA Developer API key** from [build.nvidia.com](https://build.nvidia.com) (not required to run the test suite, cached evaluation, or instant demo workspace)

### 1. Clone & Sync Environment

```bash
git clone https://github.com/AlaMadani/tunisian-customs-copilot.git
cd tunisian-customs-copilot
uv sync
```

### 2. Configure Environment Variables (For Live Audits)

```bash
cp .env.example .env
```

Edit `.env` and add your credentials (never commit `.env`):

```ini
ACTIVE_PROVIDER=nvidia_nim
NVIDIA_API_KEY=nvapi-your-key-here
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_PARSE_URL=https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse
NVIDIA_RERANK_URL=https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking
NIM_LLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
NIM_FALLBACK_LLM_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
NIM_EMBED_MODEL=nvidia/nemotron-3.5-embed-1b
NIM_RERANK_MODEL=nvidia/nemotron-3.5-rerank-8b
NIM_PARSE_FALLBACK_TO_VISION=true
```

### 3. Launch the Unified Declarant Workspace & API

```bash
uv run python app.py
```

- **Declarant Workspace (Gradio UI):** `http://127.0.0.1:7860` — click **Load Pre-Audited Demo Dossier (Instant)** for an immediate zero-token walkthrough.
- **OpenAPI Swagger Docs:** `http://127.0.0.1:7860/docs`
- **Health Endpoint:** `http://127.0.0.1:7860/health`

### 4. Run Quality Gates, Offline Tests & Evaluation Harness

All static checks, unit tests, and the cached evaluation suite run completely offline without an API key:

```bash
uv run ruff check .
uv run mypy src/
uv run pytest -v
uv run python scripts/run_eval.py --mode cached
```

### 5. Live End-to-End Smoke Test & Cache Refresh (Requires `NVIDIA_API_KEY`)

```bash
uv run python scripts/run_full_dossier_smoke.py
uv run python scripts/warm_sample_cache.py
uv run python scripts/run_eval.py --mode live --out data/eval/last_live_report.json
```

---

## 7. API Reference & Evaluation Baseline

### REST Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Active provider, model ID, NGP index size, and demo cache readiness |
| `GET` | `/api/v1/sample-dossier` | Returns the pre-audited demo dossier (`?refresh=true` forces a rate-limited live run) |
| `POST` | `/api/v1/dossiers/audit` | Multipart PDF upload (`files`, optional `dossier_id`, `preferential_eur1`) |
| `GET` | `/api/v1/dossiers/{dossier_id}` | Retrieves a previously audited dossier from active session storage |
| `POST` | `/api/v1/dossiers/{dossier_id}/sign-off` | Records declarant decision (`APPROVED`, `REJECTED`, `ESCALATED`); returns `409 Conflict` if approving a `BLOCKED_CRITICAL_ERRORS` dossier without a written override reason |

### Benchmark Baseline (`DEMO-DOSSIER-2026-0842`)

Evaluated on the synthetic Port of Radès industrial import dossier (Centrifugal Water Pumps + Industrial Brass Valves with planted invoice total mismatch `R02_INVOICE_TOTAL` and Packing List vs. Bill of Lading $10.13\%$ weight discrepancy `R04_WEIGHT_PL_VS_BL`):

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Final Status** | `BLOCKED_CRITICAL_ERRORS` | Both critical anomalies caught; human override required |
| **Discrepancy Detection F1** | `1.000` | `R02_INVOICE_TOTAL` + `R04_WEIGHT_PL_VS_BL` detected with 0 false positives |
| **Tariff Classification Accuracy** | `100%` | Exact NGP-10 (`8413702100`, `8481808100`) and HS-6 match |
| **Estimated Duties & Taxes** | `18,638.497 TND` | Pure `Decimal` Tunisian cascade (`DD`, `FODEC`, `TVA`, `RPD`) |
| **Self-Correction Retries Used** | `2 / 2` | Re-verified cropped regions twice without fabricating fixes for genuine errors |

---

## 8. Docker & Serverless Deployment (Railway)

The repository ships with a non-root `Dockerfile` and `railway.json` configured to bind `${PORT:-7860}` with proxy header forwarding enabled for accurate per-IP rate limiting.

### Local Container Run

```bash
docker build -t tunisian-customs-copilot .
docker run --rm -p 7860:7860 --env-file .env tunisian-customs-copilot
```

### Deploying to Railway (Serverless Docker)

1. Connect this repository in [Railway](https://railway.com) (**New Project → Deploy from GitHub Repo**); `railway.json` automatically configures the Docker build and `/health` check.
2. Under **Service → Variables**, set:
   - `NVIDIA_API_KEY` = your `nvapi-...` key
   - `API_RATE_LIMIT_REQUESTS` = `10`
   - `MAX_UPLOAD_FILE_MB` = `5`
   - `GRADIO_ANALYTICS_ENABLED` = `False` *(prevents background telemetry from blocking serverless sleep)*
3. Under **Service → Settings → Deploy**, enable **Serverless** so the container sleeps during idle periods and wakes automatically on incoming requests.
4. Under **Service → Settings → Networking**, click **Generate Domain** to expose the live Gradio UI and FastAPI `/docs`.

---

## 9. Compliance Disclaimer & Proprietary Notice

**Regulatory Disclaimer:** *Tunisian Customs Clearance Copilot* is a pre-audit and drafting decision-support tool. It does not file customs declarations automatically and does not constitute binding legal or tariff advice. A licensed customs broker (*commissionnaire en douane agréé*) must review and validate all HS/NGP classifications, customs values, and supporting certificates before submission to national customs authorities.

**Copyright & Proprietary Notice:** Copyright © 2026 Ala Madani. **All Rights Reserved.**  
This software, its source code, curated data structures, and documentation are proprietary and confidential commercial property. Viewing this repository does not grant any license or right to copy, modify, redistribute, host, or use the software for commercial or production purposes without prior explicit written authorization from the copyright holder.