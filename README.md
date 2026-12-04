# ClauseLens RAG

**A clause-aware Hybrid RAG system (Qdrant + BM25 RRF + Cross-Encoder Reranking) that eliminates `UNKNOWN` citations (`61.9% → 0%`) across 953 pages with `100% Hit@5`, `0.883–0.920 MRR@5`, and `12.5 ms` core retrieval.**  
Streams verifiable, document-, clause-, and page-cited answers in `~0.55 s` time-to-first-token via FastAPI and React, with automatic switching between cloud APIs and 100% offline local inference.

---

## Table of Contents

- [Overview](#overview)
- [Key Highlights](#key-highlights)
- [System Architecture](#system-architecture)
- [Measured Benchmarks & Timings](#measured-benchmarks--timings)
- [Verified Query & Citation Examples](#verified-query--citation-examples)
- [Expected Cloud & Next-Step Performance](#expected-cloud--next-step-performance)
- [Quick Start](#quick-start)
- [AWS Free Tier & Docker Deployment](#aws-free-tier--docker-deployment)
- [Project Structure](#project-structure)
- [Known Limitations](#known-limitations)

---

## Overview

Financial institutions, compliance teams, and analysts work across hundreds of pages of dense regulatory circulars (RBI Master Directions on KYC, NBFC Governance, Credit Cards, Account Aggregators, Capital Adequacy, Stressed Assets) alongside internal policies and reference handbooks. Manual clause lookup is slow, while generic LLM chat frequently hallucinates rules or loses source provenance.

**ClauseLens RAG** ingests multi-page PDFs into clause-aware chunks, enriches every chunk with structured metadata (`regulation`, `source_file`, `clause_number`, `page`, `topic`, `doc_id`), indexes them into Qdrant + BM25, and streams grounded answers with structured citation cards.

---

## Key Highlights

- **Zero `UNKNOWN` Citations (`61.9% → 0%`):** Fixed newline-collapsed regex matching, added Roman numeral and per-document clause inheritance, aligned cross-page character offsets, and sanitized downstream context/source builders so every retrieved chunk carries a valid clause or clean `Page <N>` citation.
- **Hybrid Retrieval + RRF Fusion:** Combines dense vector similarity (`Qdrant`, `top_k=30`) with lexical keyword matching (`BM25Okapi`, `top_k=30`) using Reciprocal Rank Fusion (`1 / (60 + rank)`).
- **Cross-Encoder Reranking:** Uses NVIDIA `nv-rerank-qa-mistral-4b:1` (`top_n=5`) when `NVIDIA_REASONING` is configured, with automatic fallback to RRF score ordering.
- **Real-Time Streaming Protocol:** FastAPI `/ask-stream` streams LLM tokens immediately as `text/plain` followed by a `\n__SOURCES__:<json>` sentinel rendered into interactive citation cards in React.
- **Dual Cloud / Local Execution:** Runs on NVIDIA NIM + Qdrant Cloud + Groq (`llama-3.3-70b-versatile`) when API keys are provided, or 100% locally with `intfloat/e5-small-v2`, file-backed Qdrant (`Backend/qdrant_local_db`), and Ollama (`phi3:mini`).

---

## System Architecture

```mermaid
flowchart LR
    A[PDF Corpus<br/>Backend/Data/&lt;CATEGORY&gt;/] --> B[Extraction<br/>PyMuPDF]
    B --> C[Clause Chunking<br/>400 tokens / 80 overlap]
    C --> D[Metadata Enrichment<br/>Clause, Topic, Page, doc_id]
    D --> E[(Qdrant Vector DB)]
    D --> F[(BM25Okapi Index)]

    Q[User Query] --> G[Lazy Query Embedder<br/>@lru_cache]
    G --> E
    Q --> F
    E --> H[RRF Fusion<br/>top_k = 30]
    F --> H
    H --> I[Cross-Encoder Reranker<br/>top_n = 5]
    I --> J[Context Builder + Strict Prompt]
    J --> K[Groq / Local Ollama LLM]
    K --> L[/ask-stream<br/>Tokens + __SOURCES__ JSON/]
    L --> M[React UI / Streamlit / CLI]
```

---

## Measured Benchmarks & Timings

All benchmarks below were directly measured on **57 PDFs (953 pages, 1,395 chunks)** spanning RBI Master Directions (`1,390` chunks) and two multi-chapter reference books (`5` chunks), running locally with `intfloat/e5-small-v2` (CPU, 384-dim), file-backed Qdrant, `NVIDIA_REASONING` disabled, and Ollama `phi3:mini` (3.8B).

### 1. Corpus & Metadata Quality (Before vs. After Citation Fix)

| Metric | Before Fix | After Fix |
| :--- | :--- | :--- |
| **Unique PDFs / Extracted Pages** | 55 PDFs | **57 PDFs / 953 pages** |
| **Total Chunks** | 1,080 (2 empty chunks) | **1,395** (0 empty chunks) |
| **Chunk Token Distribution (`cl100k_base`)** | — | Min `43` · Mean `366.0` · Median `363.0` · P95 `403.9` · Max `3,044` |
| **`UNKNOWN` Clause Rate** | **61.9%** (`668 / 1,080`) | **0%** (`0 / 1,395`) |
| **`UNKNOWN` `doc_id` Rate** | **61.9%** (`668 / 1,080`) | **0%** (`0 / 1,395`) |
| **Clean `Page <N>` Fallbacks (`N/A` clause)** | 0 | **12 / 1,395** (`0.86%`) |

### 2. Ingestion & Startup Throughput

| Pipeline Stage | Measured Time | Throughput |
| :--- | :--- | :--- |
| **PDF Extraction** (`a_data_extraction.py`) | `~2.3 s` | `~24 files/s` |
| **Clause Chunking** (`b_data_chunking.py`) | `~0.5–0.6 s` | `~99–108 docs/s` |
| **Metadata Enrichment** (`c_adding_metadata.py`) | `~0.1 s` | `~12,400–13,600 chunks/s` |
| **Embedding + Qdrant Upload** (`d_embedding_chunks.py`, CPU) | `61.3 s` | `22.76 chunks/s` |
| **HybridSearch Startup** (Qdrant scroll + BM25 index) | `1.430 s` | `1,395 chunks` |
| **Cold Embedding Init + First Query Embed** | `6.202 s` | One-time per process |

### 3. Retrieval Ablation (10 Curated Queries: 6 RBI + 4 Books, Uncached)

| Mode | Hit@1 | Hit@5 | MRR@5 | Avg Latency | P95 Latency | `UNKNOWN` in Top-5 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Dense Only (`e5-small-v2` + Qdrant)** | **9/10 (90%)** | **10/10 (100%)** | **0.920** | `12.6 ms` | `20.2 ms` | **0** |
| **BM25 Only (`BM25Okapi`)** | 8/10 (80%) | **10/10 (100%)** | 0.853 | `2.4 ms` | `5.0 ms` | **0** |
| **Hybrid (RRF, top-30 fusion)** | 8/10 (80%) | **10/10 (100%)** | 0.883 | `12.5 ms` | `13.7 ms` | **0** |

### 4. End-to-End Query Timings (`RAGPipeline.run`, Local `phi3:mini`)

| Query | Retrieval Time | Total E2E Latency | Sources Returned | Any `UNKNOWN` |
| :--- | :--- | :--- | :--- | :--- |
| *What is Beneficial Owner (BO) under KYC directions?* | `0.01 s` (cached) | `16.95 s` | 4 | `False` |
| *What is the election timeout in Raft...?* | `0.55 s` | `19.52 s` | 5 | `False` |
| *What is the vis-viva equation and what does mu represent?* | `0.58 s` | `24.70 s` | 5 | `False` |

---

## Verified Query & Citation Examples

Live `POST /ask-stream` responses from `Backend/main.py`:

<details>
<summary><strong>Example 1: Regulatory Query — "What is BOI?" (RBI KYC Directions)</strong></summary>

```json
[
  {
    "doc_id": "RBI | Non-Banking Financial Companies – Credit Information Reporting_part_32.pdf | Page 4",
    "regulation": "RBI",
    "source_file": "Non-Banking Financial Companies – Credit Information Reporting_part_32.pdf",
    "clause": "N/A",
    "page": 4,
    "topic": "KYC"
  },
  {
    "doc_id": "RBI | Non-Banking Financial Companies – Credit Information Reporting.pdf | Clause 2",
    "regulation": "RBI",
    "source_file": "Non-Banking Financial Companies – Credit Information Reporting.pdf",
    "clause": "2",
    "page": 8,
    "topic": "KYC"
  }
]
```
*(No `"UNKNOWN"` fields; chunks without an explicit clause cleanly fall back to `Page <N>`.)*

</details>

<details>
<summary><strong>Example 2: Reference Book Query — "Which Lagrange points are linearly stable...?" (Orbital_Mechanics_Primer.pdf)</strong></summary>

**Streamed Answer:**
> Linearly stable Lagrange points are L4 and L5.
>
> **Citations:**
> - `BOOKS | Orbital_Mechanics_Primer.pdf | Clause 3.1 | Page 2`
> - `BOOKS | Orbital_Mechanics_Primer.pdf | Clause 1.1 | Page 1`

**Top Book `__SOURCES__`:**
```json
[
  {
    "doc_id": "BOOKS | Orbital_Mechanics_Primer.pdf | Clause 3.1",
    "regulation": "BOOKS",
    "source_file": "Orbital_Mechanics_Primer.pdf",
    "clause": "3.1",
    "page": 2,
    "topic": "GENERAL"
  },
  {
    "doc_id": "BOOKS | Orbital_Mechanics_Primer.pdf | Clause 1.1",
    "regulation": "BOOKS",
    "source_file": "Orbital_Mechanics_Primer.pdf",
    "clause": "1.1",
    "page": 1,
    "topic": "GENERAL"
  }
]
```

</details>

<details>
<summary><strong>Example 3: Reference Book Query — "What happens in Two-Phase Commit if the coordinator crashes...?" (Distributed_Systems_Field_Guide.pdf)</strong></summary>

**Streamed Answer:**
> In the event of a coordinator crash after the prepare phase in a Two-Phase Commit protocol, the participants holding locks would remain blocked until the coordinator is recovered and the decision is communicated.

**Top Book `__SOURCES__`:**
```json
{
  "doc_id": "BOOKS | Distributed_Systems_Field_Guide.pdf | Clause 3.2",
  "regulation": "BOOKS",
  "source_file": "Distributed_Systems_Field_Guide.pdf",
  "clause": "3.2",
  "page": 3,
  "topic": "GENERAL"
}
```

</details>

---

## Expected Cloud & Next-Step Performance

When deploying with full cloud APIs and applying the planned pipeline cleanups (not benchmarked in the local run above):

- **Groq `llama-3.3-70b-versatile` (`GROQ_API_KEY` set):** Expected to cut end-to-end generation latency dramatically compared to local CPU/MPS `phi3:mini` (`16.95–24.70 s`) and improve strict citation adherence when mixed-domain documents appear in top-5 context.
- **NVIDIA Cross-Encoder Reranking (`NVIDIA_REASONING` set):** Expected to lift `Hit@1` and `MRR@5` above the unreranked `0.883` Hybrid RRF baseline by filtering out lexical BM25 false positives before LLM prompting.
- **Deduplicating `*_part_*.pdf` & Regex BM25 Tokenization:** `363 / 1,395` chunks (`26.0%`) in `Backend/Data/RBI/` are split `_part_*.pdf` copies of full circulars; excluding them during extraction and normalizing BM25 tokens with `re.findall(r"\w+", text.lower())` is expected to improve top-5 context diversity and hybrid ranking precision.

---

## Quick Start

### 1. Install Backend Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r Backend/requirements.txt
# Optional for 100% offline/local embeddings & PDF ingestion:
pip install sentence-transformers pymupdf
```

### 2. Configure Environment (Optional for Local Mode)
Copy `Backend/.env.example` to `Backend/.env`:
- **Cloud mode:** Fill in `QDRANT_URL`, `QDRANT_API_KEY`, `NVIDIA_API_KEY`, `NVIDIA_REASONING`, and `GROQ_API_KEY`.
- **Offline/local mode:** Leave `Backend/.env` empty and ensure Ollama has `phi3:mini` (`ollama pull phi3:mini`).

### 3. Ingest PDFs
```bash
python Backend/A_data_ingestion_pipe/e_pipeline.py
```

### 4. Start API & Frontend
```bash
# Terminal 1 — FastAPI backend
cd Backend && uvicorn main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React frontend
cd Frontend/frontend && npm install --legacy-peer-deps && npm run dev
```
Or launch the Streamlit UI:
```bash
streamlit run Backend/streamlit_app/app.py
```

---

## AWS Free Tier & Docker Deployment

You can host **ClauseLens RAG** on an **AWS Free Tier `t2.micro` / `t3.micro`** (Ubuntu, 1 GB RAM, 30 GB EBS) using cloud APIs (Groq + NVIDIA NIM + Qdrant Cloud Free Tier):

1. Add a 2 GB swap file on EC2 if building containers on the instance.
2. Note that [Backend/dockerfile](Backend/dockerfile) is lowercase while [docker-compose.yml](docker-compose.yml) references `Dockerfile`—rename `Backend/dockerfile` → `Backend/Dockerfile` on Linux.
3. Add `Backend/.env` with your API keys and start the stack:
   ```bash
   docker compose up -d --build
   ```
   Nginx serves the React build on port `80` and proxies `/api/*` to FastAPI on port `8000`.

---

## Project Structure

```text
├── Backend/
│   ├── A_data_ingestion_pipe/   # Extraction, clause chunking, metadata enrichment, embedding
│   ├── B_query_retrieval/       # Qdrant dense + BM25 sparse + RRF hybrid search
│   ├── C_query_reranking/       # NVIDIA cross-encoder reranker with score fallback
│   ├── D_rag_pipeline/          # Context builder, strict prompt, Groq/Ollama client, streaming pipeline
│   ├── Data/                    # Source PDFs grouped by category (RBI/, BOOKS/)
│   ├── streamlit_app/           # Streamlit UI
│   ├── main.py                  # FastAPI server (/health, /ask-stream)
│   ├── clirunner.py             # Interactive CLI runner
│   └── .env.example             # Environment variable template
├── Frontend/frontend/           # React + Vite + Tailwind CSS + Radix UI client
├── docker-compose.yml           # Full-stack Nginx + FastAPI container orchestration
└── README.md
```

---

## Known Limitations

- **Duplicate split PDFs:** `Backend/Data/RBI/` includes `*_part_*.pdf` files alongside full PDFs (`26.0%` of chunks).
- **Oversized unsplit blocks:** Clauses lacking split markers can exceed `CHUNK_SIZE = 400` tokens (observed max `3,044` tokens).
- **No metadata filter endpoint yet:** `/ask-stream` accepts `{"question": "..."}` without `regulation` or `source_file` filter parameters.
- **Upload dropzone UI:** [UploadDropzone.jsx](Frontend/frontend/src/components/UploadDropzone.jsx) is currently a disabled placeholder (`"Feature coming soon"`).
