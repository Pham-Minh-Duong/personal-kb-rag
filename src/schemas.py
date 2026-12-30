"""Pydantic schemas for the Personal Knowledge Base RAG API."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid", "dense", "bm25"]


class Citation(BaseModel):
    index: int = Field(..., description="1-based inline citation marker, e.g. [1]")
    chunk_id: str
    doc_id: str
    source: str
    page: Optional[int] = None
    chunk_index: int
    snippet: str
    score: float = Field(..., description="Unified ranking score for the selected mode")
    dense_score: Optional[float] = Field(None, description="Cosine similarity in [0, 1]")
    bm25_score: Optional[float] = Field(None, description="Raw BM25 relevance score")
    rrf_score: Optional[float] = Field(None, description="Reciprocal Rank Fusion score")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=20)
    mode: RetrievalMode = Field(default="hybrid")
    source_filter: Optional[str] = Field(
        default=None, description="Optional exact filename filter"
    )


class SearchResponse(BaseModel):
    query: str
    mode: RetrievalMode
    latency_ms: float
    results: list[Citation]


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    model: Optional[str] = Field(default=None, description="Override default Ollama model")
    top_k: int = Field(default=4, ge=1, le=12)
    mode: RetrievalMode = Field(default="hybrid")
    source_filter: Optional[str] = None
    min_relevance: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Override minimum dense cosine similarity refusal threshold",
    )


class ChatResponse(BaseModel):
    question: str
    answer: str
    model: str
    mode: RetrievalMode
    grounded: bool = Field(
        ..., description="False when retrieval confidence was too low and refusal triggered"
    )
    citations: list[Citation]
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class DocumentInfo(BaseModel):
    doc_id: str
    source: str
    file_type: str
    chunk_count: int
    char_count: int
    sha256: str


class IngestResponse(BaseModel):
    status: Literal["indexed", "skipped_duplicate", "empty"]
    doc_id: Optional[str] = None
    source: str
    chunk_count: int = 0
    message: str


class ReindexResponse(BaseModel):
    indexed_files: int
    skipped_duplicates: int
    total_chunks: int
    errors: list[str] = Field(default_factory=list)


class DeleteResponse(BaseModel):
    doc_id: str
    deleted_chunks: int
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    chroma_mode: str
    embedding_provider: str
    embedding_model: str
    default_llm_model: str
    document_count: int
    chunk_count: int
    ollama_reachable: bool
