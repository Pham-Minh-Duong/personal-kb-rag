"""FastAPI application for the Personal Knowledge Base RAG Service (v2.0).

Features:
- Lifespan-managed cached store & RAG engine (no per-request model reloading)
- Multi-format upload (.docx, .pdf, .txt, .md) with SHA-256 deduplication
- Hybrid retrieval (ChromaDB dense + Vietnamese-aware BM25 + Reciprocal Rank Fusion)
- Grounded answers with inline [1][2] citations, low-relevance refusal gate, and SSE streaming
- Health/readiness probes, request timing header, and built-in single-page Web UI
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.config import Settings, get_settings
from src.document_loader import SUPPORTED_EXTENSIONS
from src.rag_chain import RAGEngine
from src.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    DocumentInfo,
    HealthResponse,
    IngestResponse,
    ReindexResponse,
    SearchRequest,
    SearchResponse,
)
from src.vector_db import KnowledgeBaseStore

APP_VERSION = "2.0.0"
STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    settings: Settings | None = None,
    store: KnowledgeBaseStore | None = None,
    engine: RAGEngine | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("personal_kb_rag")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not hasattr(app.state, "store") or app.state.store is None:
            app.state.store = store or KnowledgeBaseStore(settings=cfg)
        if not hasattr(app.state, "engine") or app.state.engine is None:
            app.state.engine = engine or RAGEngine(store=app.state.store, settings=cfg)
        app.state.settings = cfg
        logger.info(
            "Started Personal KB RAG v%s (chroma=%s, embedder=%s:%s, llm=%s)",
            APP_VERSION,
            cfg.chroma_mode,
            cfg.embedding_provider,
            cfg.embedding_model,
            cfg.ollama_model,
        )
        yield

    app = FastAPI(
        title="Personal Knowledge Base RAG API",
        description=(
            "Local-first RAG service for Vietnamese & multilingual documents with "
            "Hybrid Retrieval (Dense + BM25 + RRF), inline citations, SSE streaming, "
            "and SHA-256 document deduplication."
        ),
        version=APP_VERSION,
        lifespan=lifespan,
    )

    if store is not None:
        app.state.store = store
    if engine is not None:
        app.state.engine = engine
    app.state.settings = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _get_store() -> KnowledgeBaseStore:
        return app.state.store

    def _get_engine() -> RAGEngine:
        return app.state.engine

    @app.get("/", include_in_schema=False)
    def root():
        index_file = STATIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {
            "service": "Personal Knowledge Base RAG API",
            "version": APP_VERSION,
            "docs": "/docs",
        }

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health():
        s = _get_store()
        e = _get_engine()
        docs = s.list_documents()
        return HealthResponse(
            status="ok",
            version=APP_VERSION,
            chroma_mode=cfg.chroma_mode,
            embedding_provider=cfg.embedding_provider,
            embedding_model=s.embedder.model_name,
            default_llm_model=cfg.ollama_model,
            document_count=len(docs),
            chunk_count=s.count_chunks(),
            ollama_reachable=e.check_ollama(),
        )

    @app.get("/ready", tags=["System"])
    def ready():
        try:
            chunks = _get_store().count_chunks()
            return {"ready": True, "chunk_count": chunks}
        except Exception as exc:
            return JSONResponse(status_code=503, content={"ready": False, "detail": str(exc)})

    @app.get("/models", tags=["System"])
    def list_models():
        e = _get_engine()
        return {
            "default_model": cfg.ollama_model,
            "models": e.list_ollama_models(),
        }

    @app.get("/documents", response_model=list[DocumentInfo], tags=["Documents"])
    def list_documents():
        return _get_store().list_documents()

    @app.post("/documents/upload", response_model=IngestResponse, tags=["Documents"])
    async def upload_document(
        file: UploadFile = File(...),
        force: bool = Query(default=False, description="Re-index even if SHA-256 already exists"),
    ):
        filename = Path(file.filename or "upload").name
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
            )

        max_bytes = cfg.max_upload_mb * 1024 * 1024
        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(payload) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum size limit ({cfg.max_upload_mb} MB).",
            )

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(payload)
                tmp_path = tmp.name
            return _get_store().ingest_file(tmp_path, source_name=filename, force=force)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    @app.delete("/documents/{doc_id}", response_model=DeleteResponse, tags=["Documents"])
    def delete_document(doc_id: str):
        deleted = _get_store().delete_document(doc_id)
        if deleted == 0:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return DeleteResponse(
            doc_id=doc_id,
            deleted_chunks=deleted,
            message=f"Deleted {deleted} chunk(s) for '{doc_id}'.",
        )

    @app.post("/reindex", response_model=ReindexResponse, tags=["Documents"])
    def reindex(reset: bool = Query(default=False, description="Clear collection before indexing")):
        return _get_store().reindex_directory(reset=reset)

    @app.post("/search", response_model=SearchResponse, tags=["Retrieval"])
    def search(request: SearchRequest):
        citations, latency_ms = _get_store().search(
            query=request.query,
            top_k=request.top_k,
            mode=request.mode,
            source_filter=request.source_filter,
        )
        return SearchResponse(
            query=request.query,
            mode=request.mode,
            latency_ms=latency_ms,
            results=citations,
        )

    @app.post("/chat", response_model=ChatResponse, tags=["RAG"])
    def chat(request: ChatRequest):
        try:
            return _get_engine().answer(
                question=request.question,
                model=request.model,
                top_k=request.top_k,
                mode=request.mode,
                source_filter=request.source_filter,
                min_relevance=request.min_relevance,
            )
        except Exception as exc:
            logger.exception("Error handling /chat request")
            raise HTTPException(status_code=502, detail=f"RAG generation error: {exc}") from exc

    @app.post("/chat/stream", tags=["RAG"])
    def chat_stream(request: ChatRequest):
        generator = _get_engine().stream_events(
            question=request.question,
            model=request.model,
            top_k=request.top_k,
            mode=request.mode,
            source_filter=request.source_filter,
            min_relevance=request.min_relevance,
        )
        return StreamingResponse(
            generator,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
