<div align="center">

# Tunisian Customs Clearance Copilot
### *Copilote IA de Pré-Audit Douanier & Classification Tarifaire (Human-in-the-Loop)*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![Pydantic v2](https://img.shields.io/badge/Contracts-Pydantic%20v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![NVIDIA NIM](https://img.shields.io/badge/Inference-NVIDIA%20NIM-76B900?logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![Ruff](https://img.shields.io/badge/Linter-Ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Mypy Strict](https://img.shields.io/badge/Typing-mypy%20strict-2A6DB2)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Turn a 3-hour manual import dossier into a 15-minute verified customs pre-audit—with zero LLM math and 1-second bounding-box visual proof.**

</div>

---

<!-- =========================================================================
     INDICATIVE HERO IMAGE PLACEHOLDER
     Replace `docs/assets/hero_bbox_evidence.png` once generated.
     Recommended visual: A zoomed-in crop of a scanned Commercial Invoice PDF
     showing an HS/NGP code and mismatched total highlighted with a red
     bounding box, paired with the deterministic audit alert card.
     ========================================================================= -->
<p align="center">
  <img src="data/photo.png" alt="Bounding-box evidence highlighting HS code 8413.70.21 on a commercial invoice PDF" width="820" />
</p>

---

## 1. The Problem & Product Philosophy

Customs brokers and freight forwarders (*transitaires* and *commissionnaires en douane*) operating across **Tunisia (Port of Radès, Tunis, Sousse, Sfax)**, **Morocco**, and **France / Francophone EU** process hundreds of multi-document import dossiers every month. A single shipment dossier frequently spans 10 to 50+ scanned pages: Commercial Invoices, Packing Lists, Bills of Lading (*connaissements*), EUR.1 Origin Certificates, and Freight Bills.

* **Manual Bottleneck:** Declarants spend hours re-keying line items, cross-checking weights, and searching thousands of pages of the *Tarif Douanier* (HS / Tunisian 10-digit NGP nomenclature).
* **High-Cost Discrepancies:** A small mismatch—such as a net weight exceeding gross weight, a weight variance between the Packing List and Bill of Lading, a missing EUR.1 certificate on an EU preferential claim, or a misclassified HS code—triggers immediate customs holds, physical inspections, and severe port demurrage penalties (*surestaries*) costing thousands of euros per container.

### Why a Human-in-the-Loop Copilot (Not an Autonomous Agent)

> **Architectural Rule:** No licensed customs broker can legally permit an LLM to auto-file government declarations unattended—a single hallucinated HS code creates legal and fiscal liability.

This project is engineered strictly as a **Human-in-the-Loop Pre-Audit & Drafting Copilot** built around three non-negotiable guarantees:

1. **Zero LLM Arithmetic:** Every line-item multiplication, grand-total reconciliation, weight tolerance check, CIF allocation, and Tunisian tax calculation runs in pure, deterministic Python using `Decimal` arithmetic.
2. **Visual Grounding on Every Field:** Every extracted value maps back to normalized $[0.0, 1.0]$ bounding-box coordinates on the source PDF page so a declarant can verify the original scan in 1 second.
3. **Cited Classification & Broker Sign-Off:** Tariff recommendations return Top-3 candidate HS/NGP codes grounded in official legal notes—the human declarant always makes the final confirmation.

---

## 2. Core Capabilities & MVP Scope

### Included in V1
* **Multi-Document Ingestion & Vision-Layout Parsing:** Ingests scanned commercial invoices, packing lists, bills of lading, certificates of origin, and DUM drafts. Renders pages to PNG via `pypdfium2` and extracts layout blocks, tables, and normalized coordinates with **NVIDIA Nemotron 3.5 Parse** (with automatic fallback to **Mistral Large 4** vision OCR).
* **Prompt-Guarded Exact Extraction:** Extracts strictly validated Pydantic v2 schemas while explicitly instructing the model *not* to silently repair printed math errors—preserving real invoice discrepancies for the deterministic audit layer.
* **Bounding-Box Evidence Cropping:** Automatically links extracted scalar fields back to layout blocks and crops tight PNG evidence snippets around flagged values.
* **Deterministic Cross-Document Audit Engine (`R01`–`R09`):** Runs sub-second offline checks across Invoice, Packing List, and Bill of Lading with explicit `reextractable` flags to distinguish potential OCR glitches from real document errors.
* **Exact Tunisian Douane Tax Engine:** Computes CIF customs valuation (*Valeur en Douane*) and the full Tunisian duty cascade (`DD`, `FODEC`, `TVA`, `RPD`) to 3-decimal millime precision ($0.001\text{ TND}$), including EU `EUR.1` preferential duty exemptions.
* **Grounded Hybrid Tariff RAG *(In Progress)*:** Combines BM25 exact French customs terminology search, dense embeddings (`nemotron-3.5-embed-1b`), and neural reranking (`nemotron-3.5-rerank-8b`) over the Tunisian NGP / HS nomenclature with legal citations.
* **Declaration Draft Export *(Planned)*:** Structured CSV/XML export formatted for rapid import into national portals (**SINDA / TTN** in Tunisia, **BADR** in Morocco, **Delta** in France) plus a private **Verified Client SKU Memory** table for recurring importer items.

### Explicitly Out of Scope (V1 Guardrails)
* Direct unattended filing into government customs APIs (requires state accreditation).
* Full freight-forwarding ERP, accounting ledger, or live container GPS tracking.

---

## 3. System Architecture

```text
  Shipment PDFs (Invoice, Packing List, Bill of Lading, EUR.1)
                             │
                             ▼
            [ pypdfium2 Renderer (250 DPI PNG) ]
                             │
                             ▼
      [ NVIDIA Nemotron 3.5 Parse ] ──(fallback)──▶ [ Mistral Large 4 Vision ]
       (Markdown + Tables + [0..1] BBoxes)
                             │
                             ▼
      [ Document Classifier + Strict Pydantic v2 Extractor ]
       (AIProvider Protocol: NVIDIA NIM / Google Gemini)
                             │
                             ▼
      [ Field-to-BBox Evidence Mapper + PNG Evidence Cropper ]
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
[ 100% Deterministic Audit Engine ]  [ Hybrid Tariff RAG (Upcoming) ]
  • R01–R09 Cross-Doc Rules            • BM25 + Nemotron Embed 1B
  • Exact Decimal Tax Cascade          • Nemotron Rerank 8B
  • reextractable=True routing         • Top-3 Cited NGP/HS Codes
              └──────────────┬──────────────┘
                             ▼
       [ LangGraph Self-Correction & Human-in-the-Loop Gate ]
                             │
                             ▼
       [ Split-Screen Verification UI + CSV/XML Portal Export ]
```

### Swappable Provider Layer (`AIProvider` Protocol)
Application code never imports vendor SDKs directly. All parsing, structured extraction, embedding, and reranking calls go through the `AIProvider` protocol in `src/customs_copilot/providers/base.py`, enabling 1-line switching between **NVIDIA NIM** and **Google Gemini** (or offline fakes in unit tests).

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
| `R09_MISSING_PACKING_LIST` / `BILL_OF_LADING` | `WARNING` | Reports missing supporting documents when cross-checks are skipped | No |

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
├── .github/workflows/           # CI pipelines (ruff, mypy, pytest)
├── data/
│   ├── sample_dossier/          # Generated synthetic PDFs with planted discrepancies
│   ├── samples/                 # Pre-loaded demo dossiers & cached outputs
│   └── tariff/                  # Curated Tunisian NGP/HS JSON corpus & embeddings
├── docs/
│   └── assets/                  # Architecture visuals & hero evidence screenshot
├── evals/
│   ├── dataset/                 # Labeled evaluation dossiers (clean + anomaly traps)
│   └── reports/                 # Benchmark results (NVIDIA NIM vs. Gemini)
├── scripts/
│   ├── generate_test_pdfs.py    # Zero-dependency synthetic 3-PDF dossier generator
│   └── run_extraction_smoke.py  # Live NVIDIA NIM end-to-end extraction smoke test
├── src/customs_copilot/
│   ├── config/                  # Typed pydantic-settings configuration & model registry
│   ├── schemas/                 # Strict Pydantic v2 contracts (Decimal + normalized BBox)
│   ├── providers/               # AIProvider protocol, NVIDIA NIM client, factory
│   ├── extraction/              # pypdfium2 renderer, classifier, extractor, bbox cropper
│   ├── audit/                   # 100% deterministic reconciliation rules & Tunisian tax engine
│   ├── rag/                     # Hybrid search (BM25 + dense cosine) + neural reranker
│   ├── graph/                   # LangGraph state machine, self-correction & HITL gate
│   ├── api/                     # FastAPI endpoints & rate-limiting middleware
│   └── ui/                      # Split-screen human verification UI
├── tests/
│   ├── unit/                    # Fast offline tests (schemas, audit rules, tax math, extraction)
│   └── integration/             # End-to-end mocked pipeline tests
├── .env.example                 # Documented environment variable template
├── Dockerfile                   # Lightweight production container
└── pyproject.toml               # Single source of truth (deps, ruff, mypy, pytest)
```

---

## 6. Quickstart & Local Development

### Prerequisites
* **Python 3.12+**
* **[uv](https://docs.astral.sh/uv/)** (Astral package & virtual environment manager)
* A free-tier **NVIDIA Developer API key** from [build.nvidia.com](https://build.nvidia.com) (and optionally a `GEMINI_API_KEY` from [aistudio.google.com](https://aistudio.google.com))

### 1. Clone & Sync Environment

```bash
git clone https://github.com/AlaMadani/tunisian-customs-copilot.git
cd tunisian-customs-copilot
uv sync
```

### 2. Configure Environment Variables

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
NIM_REASONING_MODEL=mistralai/mistral-large-4-1t-a52b
NIM_EMBED_MODEL=nvidia/nemotron-3.5-embed-1b
NIM_RERANK_MODEL=nvidia/nemotron-3.5-rerank-8b
NIM_PARSE_FALLBACK_TO_VISION=true
```

### 3. Generate the Synthetic Test Dossier

Generates 3 realistic PDFs (`invoice_01.pdf`, `packing_list_01.pdf`, `bl_01.pdf`) in `data/sample_dossier/` with intentionally planted anomalies (a $+600\text{ EUR}$ invoice total error, a $+160\text{ kg}$ weight discrepancy between Packing List and B/L, and an EU origin claim without an EUR.1 certificate):

```bash
uv run python scripts/generate_test_pdfs.py
```

### 4. Run Quality Gates & Offline Unit Tests

```bash
uv run ruff check .
uv run mypy src/
uv run pytest -v
```

### 5. Run the Live NVIDIA NIM Extraction Smoke Test

```bash
uv run python scripts/run_extraction_smoke.py
```

---

## 7. Implementation Roadmap

- [x] **Day 1 — Engineering Foundation:** `uv` + Python 3.12 toolchain, `src/customs_copilot/` modular layout, `ruff` + `mypy --strict` + `pytest` gates.
- [x] **Day 2 — Core Contracts & Abstraction:** Typed `pydantic-settings` config, strict `Decimal` Pydantic v2 schemas with normalized `[0.0, 1.0]` bounding boxes, and `AIProvider` protocol.
- [x] **Day 3 — Deterministic Brain:** Cross-document reconciliation rules (`R01`–`R09`) and 3-decimal millime Tunisian Douane tax cascade (`DD`, `FODEC`, `TVA`, `RPD`) with full offline unit test suite.
- [x] **Day 4 — Multimodal Extraction & Evidence Cropping:** `NvidiaNimProvider` (`nemotron-3.5-parse` + `Mistral Large 4` vision fallback), `pypdfium2` renderer, document classifier, field-to-bbox mapper, PNG cropper, and synthetic dossier smoke test.
- [X] **Day 5 — Grounded Hybrid Tariff RAG:** Tunisian 10-digit NGP/HS corpus ingestion, BM25 + `nemotron-3.5-embed-1b` cosine fusion + `nemotron-3.5-rerank-8b`, legal citations.
- [X] **Day 6 — LangGraph HITL Workflow & Verification UI:** Targeted visual re-extraction loop for `reextractable=True` findings, broker approval gate, and split-screen PDF highlight UI.
- [ ] **Day 7 — Evaluation Benchmark & Deployment:** Labeled anomaly benchmark (NVIDIA NIM vs. Gemini), Verified Client SKU Memory, CSV/XML portal export, and Dockerized deployment.

---

## 8. Compliance Disclaimer & License

**Disclaimer:** *Tunisian Customs Clearance Copilot* is a pre-audit and drafting decision-support tool. It does not file customs declarations automatically and does not constitute binding legal or tariff advice. A licensed customs broker (*commissionnaire en douane agréé*) must review and validate all HS/NGP classifications, customs values, and supporting certificates before submission to national customs authorities.

Licensed under the [MIT License](LICENSE).