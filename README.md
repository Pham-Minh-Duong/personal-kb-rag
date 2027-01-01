# Personal Knowledge Base RAG (v2.0)

A **local-first, privacy-preserving Retrieval-Augmented Generation (RAG)** service for Vietnamese and multilingual documents. Built with **FastAPI**, **ChromaDB**, **Vietnamese-aware BM25**, **Reciprocal Rank Fusion (RRF)**, **Ollama**, and a polished 3-tab **Web UI Dashboard** with streaming SSE answers, inline clickable citations, and a Retrieval Comparison Lab.

> **100% local:** document embeddings, hybrid indexing, and LLM generation run on your machine with zero external API fees or data egress.

---

## Key Features

- **Hybrid Retrieval (Dense + BM25 + RRF):** Combines ChromaDB cosine similarity with a positive-IDF Okapi BM25 index (including Vietnamese diacritic folding for accent-free queries) fused via **Reciprocal Rank Fusion (`1 / (k + rank)`)**.
- **Grounded Answers & Anti-Hallucination Gate:** Every response carries numbered inline citations (`[1]`, `[2]`, ...) linked to source file, optional PDF page, chunk index, and retrieval scores (`dense`, `bm25`, `rrf`). Queries below the relevance threshold trigger a deterministic refusal instead of letting the LLM fabricate answers.
- **Multi-Format Ingestion + SHA-256 Deduplication:** Parses `.docx` (paragraphs + tables), `.pdf` (page-by-page metadata), `.txt`, and `.md` with word-boundary-aware overlapping chunks and deterministic `doc_id` hashes to skip duplicate uploads.
- **Lifecycle Management & Streaming API:** Cached lifespan initialization (fixes per-request model reload overhead), REST endpoints for upload/list/delete/reindex/search/models, and **Server-Sent Events (`/chat/stream`)** streaming citations → tokens → completion timing.
- **Built-In 3-Tab Web UI (`/`):** Zero-build-step dark-mode dashboard with:
  - **Sidebar:** live health card, drag-and-drop multi-file upload, toast notifications, document search, SHA-256 & chunk badges, click-to-filter chat by file (`source_filter`), `Reindex` / `Reset`, and responsive mobile drawer.
  - **💬 Hỏi đáp RAG:** retrieval mode switcher (`hybrid` / `dense` / `bm25`), dynamic Ollama model selector (`/models`), `Top-K`, `min_relevance` threshold control, SSE streaming toggle, sample prompt chips (including an out-of-scope refusal test), and clickable inline `[1]`, `[2]` citation pills.
  - **🔍 So sánh Search (Retrieval Lab):** side-by-side comparison of `dense`, `bm25`, and `hybrid` results with score bars and per-mode latency.
  - **ℹ️ Hệ thống & Hướng dẫn:** live runtime config from `/health` plus testing guide.
- **Evaluation Harness, Tests & CI:** Reproducible retrieval benchmark (`eval/evaluate_retrieval.py`), automated `pytest` suite, and a **GitHub Actions CI** workflow.

---

## Architecture

```text
  .docx / .pdf / .txt / .md
             │
             ▼
  Document Loader (SHA-256 doc_id + overlap chunking + page metadata)
             │
       ┌─────┴──────────────────────────┐
       ▼                                ▼
  ChromaDB (cosine dense)       BM25 Index (VI diacritic folding)
       │                                │
       └──────────┬─────────────────────┘
                  ▼
     Reciprocal Rank Fusion (RRF, k=60)
                  │
                  ▼
     Relevance Gate (MIN_RELEVANCE_SCORE) ──► Low score: Safe Refusal
                  │
                  ▼
     Ollama LLM (llama3.2) ──► Cited answer [1][2] (REST or SSE stream)
```

---

## Retrieval Benchmark Results

Measured with `eval/evaluate_retrieval.py` on the curated **12-document, 18-query bilingual (Vietnamese/English)** dataset (`eval/benchmark_dataset.json`, including accent-free Vietnamese and exact error-code queries), `top_k = 3`, using local **Ollama `nomic-embed-text`**:

| Mode | Hit@1 | Hit@3 | Recall@3 | MRR | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dense` (ChromaDB cosine) | 0.8333 | 0.9444 | 0.9444 | 0.8796 | 813.48* |
| `bm25` (VI diacritic folding) | 0.8333 | **1.0000** | **1.0000** | **0.9167** | 0.49 |
| `hybrid` (Dense + BM25 + RRF) | 0.8333 | **1.0000** | **1.0000** | 0.9074 | 126.67 |

*\*First run mode (`dense`) includes cold Ollama embedding warmup latency on the first query. Saved report: `eval/benchmark_report_ollama.json`.*

**Honest scope note:** On a small 12-document corpus, lexical BM25 scores strongly because queries share terminology with exact notes, and Hybrid RRF improves **Hit@3 / Recall@3 from 94.44% → 100.00%** and **MRR from 0.8796 → 0.9074** over Dense-only. Larger multi-hundred-document corpora with heavier paraphrasing are needed to fully separate Hybrid RRF from BM25-only.

Reproduce locally:

```bash
python -m eval.evaluate_retrieval --provider ollama --model nomic-embed-text --top-k 3
# Or zero-dependency offline smoke benchmark (used in CI):
python -m eval.evaluate_retrieval --provider hash --top-k 3
```

---

## Project Structure

```text
personal-kb-rag/
├── app.py                        # FastAPI service (lifespan, timing header, REST + SSE, Web UI)
├── static/index.html             # Built-in 3-tab Web UI (chat, citations, retrieval lab, doc manager)
├── src/
│   ├── config.py                 # Env-driven runtime settings
│   ├── schemas.py                # Strict Pydantic v2 schemas
│   ├── document_loader.py        # .docx/.pdf/.txt/.md parsing, SHA-256 hash, overlap chunking
│   ├── embeddings.py             # Pluggable cached embedders (sentence_transformers | ollama | hash)
│   ├── retrieval.py              # VI accent-folding tokenizer, BM25+, Reciprocal Rank Fusion
│   ├── vector_db.py              # Thread-safe ChromaDB (persistent or HTTP) + hybrid store
│   └── rag_chain.py              # Grounded prompt, refusal gate, sync & SSE Ollama client
├── eval/
│   ├── benchmark_dataset.json    # 12 docs, 18 bilingual VI/EN queries
│   ├── benchmark_report_ollama.json
│   └── evaluate_retrieval.py     # Hit@k, Recall@k, MRR, latency benchmark CLI
├── tests/                        # 12 pytest unit & API integration tests
├── .github/workflows/ci.yml      # GitHub Actions: compileall + pytest + offline eval
├── data/                         # Sample documents (put your own .docx/.pdf/.txt/.md here)
├── Dockerfile                    # Slim image with /ready healthcheck
├── docker-compose.yml            # ChromaDB (healthy check) + FastAPI web stack
└── .env.example                  # Configuration reference
```

---

## Quickstart

### Option A: Local Development (Zero Docker Needed)

Prerequisites: Python 3.10+ and [Ollama](https://ollama.com/) with `llama3.2` (and optionally `nomic-embed-text` for fast Ollama embeddings).

```bash
ollama pull llama3.2
ollama pull nomic-embed-text

pip install -r requirements-dev.txt
```

Run using local persistent ChromaDB + Ollama embeddings (PowerShell):

```powershell
$env:CHROMA_MODE="persistent"
$env:EMBEDDING_PROVIDER="ollama"
$env:EMBEDDING_MODEL="nomic-embed-text"
python -m src.vector_db
uvicorn app:app --host 0.0.0.0 --port 8001 --reload
```

Open **`http://localhost:8001/`** for the Web UI or **`http://localhost:8001/docs`** for Swagger UI.

### Option B: Docker Compose (ChromaDB + FastAPI)

Prerequisites: Docker Desktop and [Ollama](https://ollama.com/) running on your host with `llama3.2` and `nomic-embed-text`:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text

git clone https://github.com/Pham-Minh-Duong/personal-kb-rag.git
cd personal-kb-rag
docker compose up -d --build
```

Then index documents in `./data/` (either click **Quét & index ./data/** in the Web UI or run):

```bash
curl -X POST http://localhost:8001/reindex
```

Open **`http://localhost:8001/`** for the Web UI or **`http://localhost:8001/docs`** for Swagger UI. ChromaDB is exposed on host port **`8002`** by default (`CHROMA_HOST_PORT=8002` to avoid conflicts on `8000`) and persists vectors under `/data`.

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Built-in 3-tab Web UI |
| `GET` | `/health` | System status, doc/chunk counts, Ollama reachability |
| `GET` | `/ready` | Lightweight readiness probe for Docker/orchestrators |
| `GET` | `/models` | List available non-embedding Ollama LLM models |
| `GET` | `/documents` | List indexed documents with SHA-256 & chunk counts |
| `POST` | `/documents/upload` | Upload `.docx`/`.pdf`/`.txt`/`.md` (deduped by SHA-256; `?force=true` to re-index) |
| `DELETE` | `/documents/{doc_id}` | Delete a document and all its chunks |
| `POST` | `/reindex` | Incrementally index `./data/` (`?reset=true` to rebuild collection) |
| `POST` | `/search` | Raw retrieval (`hybrid`, `dense`, or `bm25`) with scores & latency |
| `POST` | `/chat` | Grounded RAG answer with inline `[1]` citations & refusal gate |
| `POST` | `/chat/stream` | SSE stream: `citations` → `token` chunks → `done` |

Every HTTP response includes an `X-Process-Time-Ms` header.

---

## Testing & Verification

```bash
python -m compileall -q app.py src eval tests
python -m pytest -v
```

---

## Known Limitations & Roadmap

- In-memory BM25 snapshot works well for personal knowledge bases (hundreds–thousands of documents); very large corpora would benefit from a dedicated sparse index or PostgreSQL `pgvector` + `tsvector`.
- No cross-encoder reranker or authentication/multi-tenant isolation yet (intended for single-user local deployment).
- Scanned image-only PDFs without a text layer cannot be parsed by `pypdf` yet (OCR is not integrated).
- The refusal gate is tuned on cosine similarity; `nomic-embed-text` produces relatively high baseline cosine scores (~`0.65–0.75`) for Vietnamese text even on unrelated queries, so calibrating `MIN_RELEVANCE_SCORE` per embedding model is recommended (the system prompt still provides a second refusal layer).

## Author

**Pham Minh Duong** — Computer Science (AI Specialization), Saigon University  
[GitHub](https://github.com/Pham-Minh-Duong) · [LinkedIn](https://www.linkedin.com/in/ph%E1%BA%A1m-minh-d%C6%B0%C6%A1ng-937190385)
