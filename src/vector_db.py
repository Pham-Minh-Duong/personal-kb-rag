"""Thread-safe Knowledge Base store wrapping ChromaDB + BM25 hybrid index.

Supports both:
- ``persistent`` mode (ChromaDB PersistentClient — zero-Docker local dev)
- ``http`` mode (ChromaDB HttpClient — Docker Compose microservice stack)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.document_loader import ParsedDocument, load_directory, load_file
from src.embeddings import EmbeddingProvider, create_embedder
from src.retrieval import BM25Index, IndexedChunk, reciprocal_rank_fusion
from src.schemas import Citation, DocumentInfo, IngestResponse, ReindexResponse, RetrievalMode

logger = logging.getLogger(__name__)


def _distance_to_cosine_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance (0 = identical, 2 = opposite) to [0, 1]."""
    sim = 1.0 - float(distance)
    return max(0.0, min(1.0, sim))


class KnowledgeBaseStore:
    """Manages document ingestion, deduplication, listing, deletion, and hybrid search."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: EmbeddingProvider | None = None,
        chroma_client: Any | None = None,
    ):
        self.settings = settings or get_settings()
        self.embedder = embedder or create_embedder(
            provider=self.settings.embedding_provider,
            model_name=self.settings.embedding_model,
            ollama_base_url=self.settings.ollama_base_url,
        )
        self._lock = threading.RLock()
        self._client = chroma_client or self._create_chroma_client()
        self._collection = self._get_or_create_collection()

        # In-memory snapshot for fast BM25 scoring (rebuilt lazily when invalidated)
        self._cached_chunks: list[IndexedChunk] = []
        self._bm25_index: BM25Index | None = None
        self._bm25_dirty = True

    def _create_chroma_client(self):
        import chromadb

        if self.settings.chroma_mode == "http":
            logger.info(
                "Connecting to ChromaDB HTTP server at %s:%s",
                self.settings.chroma_host,
                self.settings.chroma_port,
            )
            return chromadb.HttpClient(
                host=self.settings.chroma_host,
                port=self.settings.chroma_port,
            )

        os.makedirs(self.settings.chroma_persist_dir, exist_ok=True)
        logger.info("Opening persistent ChromaDB at %s", self.settings.chroma_persist_dir)
        return chromadb.PersistentClient(path=self.settings.chroma_persist_dir)

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _invalidate_bm25(self) -> None:
        self._bm25_dirty = True

    def _ensure_bm25(self) -> tuple[list[IndexedChunk], BM25Index]:
        if not self._bm25_dirty and self._bm25_index is not None:
            return self._cached_chunks, self._bm25_index

        raw = self._collection.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        chunks: list[IndexedChunk] = []
        for cid, text, meta in zip(ids, docs, metas):
            m = dict(meta or {})
            chunks.append(
                IndexedChunk(
                    chunk_id=cid,
                    doc_id=str(m.get("doc_id", "unknown")),
                    text=text or "",
                    metadata=m,
                )
            )
        self._cached_chunks = chunks
        self._bm25_index = BM25Index(chunks)
        self._bm25_dirty = False
        return chunks, self._bm25_index

    def has_doc(self, doc_id: str) -> bool:
        with self._lock:
            existing = self._collection.get(where={"doc_id": doc_id}, include=[])
            return bool(existing.get("ids"))

    def ingest_parsed_document(
        self,
        parsed: ParsedDocument,
        force: bool = False,
    ) -> IngestResponse:
        if not parsed.chunks:
            return IngestResponse(
                status="empty",
                doc_id=parsed.doc_id,
                source=parsed.source,
                chunk_count=0,
                message="No readable text extracted from document.",
            )

        with self._lock:
            if self.has_doc(parsed.doc_id):
                if not force:
                    return IngestResponse(
                        status="skipped_duplicate",
                        doc_id=parsed.doc_id,
                        source=parsed.source,
                        chunk_count=len(parsed.chunks),
                        message="Document with identical SHA-256 content already indexed.",
                    )
                self.delete_document(parsed.doc_id)

            texts = [c.text for c in parsed.chunks]
            embeddings = self.embedder.embed_documents(texts)
            self._collection.upsert(
                ids=[c.chunk_id for c in parsed.chunks],
                documents=texts,
                metadatas=[c.metadata for c in parsed.chunks],
                embeddings=embeddings,
            )
            self._invalidate_bm25()

        return IngestResponse(
            status="indexed",
            doc_id=parsed.doc_id,
            source=parsed.source,
            chunk_count=len(parsed.chunks),
            message=f"Indexed {len(parsed.chunks)} chunk(s) successfully.",
        )

    def ingest_file(
        self,
        file_path: str | os.PathLike[str],
        source_name: str | None = None,
        force: bool = False,
    ) -> IngestResponse:
        parsed = load_file(
            file_path,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            source_name=source_name,
        )
        return self.ingest_parsed_document(parsed, force=force)

    def reindex_directory(
        self,
        data_dir: str | os.PathLike[str] | None = None,
        reset: bool = False,
    ) -> ReindexResponse:
        target = Path(data_dir or self.settings.data_dir)
        errors: list[str] = []
        indexed_files = 0
        skipped_duplicates = 0
        total_chunks = 0

        with self._lock:
            if reset:
                try:
                    self._client.delete_collection(self.settings.collection_name)
                except Exception:
                    pass
                self._collection = self._get_or_create_collection()
                self._invalidate_bm25()

        docs = load_directory(
            target,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        for doc in docs:
            try:
                res = self.ingest_parsed_document(doc, force=reset)
                if res.status == "indexed":
                    indexed_files += 1
                    total_chunks += res.chunk_count
                elif res.status == "skipped_duplicate":
                    skipped_duplicates += 1
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(f"{doc.source}: {exc}")

        return ReindexResponse(
            indexed_files=indexed_files,
            skipped_duplicates=skipped_duplicates,
            total_chunks=total_chunks,
            errors=errors,
        )

    def list_documents(self) -> list[DocumentInfo]:
        with self._lock:
            chunks, _ = self._ensure_bm25()
            grouped: dict[str, dict[str, Any]] = {}
            for chunk in chunks:
                entry = grouped.setdefault(
                    chunk.doc_id,
                    {
                        "doc_id": chunk.doc_id,
                        "source": str(chunk.metadata.get("source", "unknown")),
                        "file_type": str(chunk.metadata.get("file_type", "unknown")),
                        "chunk_count": 0,
                        "char_count": 0,
                        "sha256": str(chunk.metadata.get("sha256", "")),
                    },
                )
                entry["chunk_count"] += 1
                entry["char_count"] += int(chunk.metadata.get("char_count", len(chunk.text)))
            return [
                DocumentInfo(**info)
                for info in sorted(grouped.values(), key=lambda x: x["source"].lower())
            ]

    def delete_document(self, doc_id: str) -> int:
        with self._lock:
            existing = self._collection.get(where={"doc_id": doc_id}, include=[])
            ids = existing.get("ids") or []
            if not ids:
                return 0
            self._collection.delete(ids=ids)
            self._invalidate_bm25()
            return len(ids)

    def count_chunks(self) -> int:
        with self._lock:
            return int(self._collection.count())

    def get_chunk_texts(self, chunk_ids: list[str]) -> dict[str, str]:
        with self._lock:
            chunks, _ = self._ensure_bm25()
            lookup = {c.chunk_id: c.text for c in chunks}
            return {cid: lookup[cid] for cid in chunk_ids if cid in lookup}

    def search(
        self,
        query: str,
        top_k: int | None = None,
        mode: RetrievalMode = "hybrid",
        source_filter: str | None = None,
    ) -> tuple[list[Citation], float]:
        t0 = time.perf_counter()
        k = top_k or self.settings.default_top_k

        with self._lock:
            all_chunks, bm25 = self._ensure_bm25()
            if not all_chunks:
                return [], round((time.perf_counter() - t0) * 1000, 2)

            if source_filter:
                eligible_indices = [
                    i for i, c in enumerate(all_chunks) if c.metadata.get("source") == source_filter
                ]
                eligible_chunks = [all_chunks[i] for i in eligible_indices]
            else:
                eligible_indices = list(range(len(all_chunks)))
                eligible_chunks = all_chunks

            if not eligible_chunks:
                return [], round((time.perf_counter() - t0) * 1000, 2)

            candidate_k = min(max(k * 3, 12), len(eligible_chunks))

            # Dense retrieval
            dense_ranked: list[tuple[IndexedChunk, float]] = []
            if mode in ("hybrid", "dense"):
                q_vec = self.embedder.embed_query(query)
                where = {"source": source_filter} if source_filter else None
                res = self._collection.query(
                    query_embeddings=[q_vec],
                    n_results=candidate_k,
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )
                r_ids = (res.get("ids") or [[]])[0]
                r_docs = (res.get("documents") or [[]])[0]
                r_metas = (res.get("metadatas") or [[]])[0]
                r_dists = (res.get("distances") or [[]])[0]
                for cid, doc_text, meta, dist in zip(r_ids, r_docs, r_metas, r_dists):
                    m = dict(meta or {})
                    dense_ranked.append(
                        (
                            IndexedChunk(
                                chunk_id=cid,
                                doc_id=str(m.get("doc_id", "unknown")),
                                text=doc_text or "",
                                metadata=m,
                            ),
                            _distance_to_cosine_similarity(dist),
                        )
                    )

            # Sparse BM25 retrieval
            bm25_ranked: list[tuple[IndexedChunk, float]] = []
            if mode in ("hybrid", "bm25"):
                all_scores = bm25.score_all(query)
                scored_pairs = [(all_chunks[i], all_scores[i]) for i in eligible_indices]
                scored_pairs.sort(key=lambda x: x[1], reverse=True)
                bm25_ranked = scored_pairs[:candidate_k]

        citations = reciprocal_rank_fusion(
            dense_ranked=dense_ranked,
            bm25_ranked=bm25_ranked,
            top_k=k,
            rrf_k=self.settings.rrf_k,
            mode=mode,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return citations, latency_ms


def build_vector_db(reset: bool = True) -> ReindexResponse:
    """CLI entry point: ``python -m src.vector_db``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    store = KnowledgeBaseStore()
    result = store.reindex_directory(reset=reset)
    logger.info(
        "Ingestion complete: indexed=%d, skipped_duplicates=%d, total_chunks=%d, errors=%d",
        result.indexed_files,
        result.skipped_duplicates,
        result.total_chunks,
        len(result.errors),
    )
    if result.errors:
        for err in result.errors:
            logger.error("Error: %s", err)
    return result


if __name__ == "__main__":
    build_vector_db(reset=True)
