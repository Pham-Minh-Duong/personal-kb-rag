"""Unit tests for Vietnamese-aware tokenization, BM25, and Hybrid RRF fusion."""

import chromadb

from src.config import Settings
from src.document_loader import DocumentChunk, ParsedDocument, compute_sha256
from src.embeddings import HashingEmbedder
from src.retrieval import BM25Index, IndexedChunk, reciprocal_rank_fusion, strip_accents, tokenize
from src.vector_db import KnowledgeBaseStore


def _make_chunk(doc_id: str, source: str, text: str) -> IndexedChunk:
    return IndexedChunk(
        chunk_id=f"{doc_id}_c0000",
        doc_id=doc_id,
        text=text,
        metadata={"doc_id": doc_id, "source": source, "chunk_index": 0},
    )


def test_strip_accents_handles_vietnamese():
    assert strip_accents("Điều phối đường dẫn") == "Dieu phoi duong dan"
    toks = tokenize("đồng thời")
    assert "đồng" in toks
    assert "dong" in toks


def test_bm25_matches_accent_free_vietnamese():
    chunks = [
        _make_chunk("d1", "a.md", "Docker Compose điều phối container FastAPI và ChromaDB."),
        _make_chunk("d2", "b.md", "Nấu ăn món phở bò truyền thống buổi sáng."),
    ]
    index = BM25Index(chunks)
    scores = index.score_all("dieu phoi container")
    assert scores[0] > scores[1]
    assert scores[0] > 0


def test_rrf_fuses_dense_and_bm25():
    c1 = _make_chunk("d1", "a.md", "alpha")
    c2 = _make_chunk("d2", "b.md", "beta")
    c3 = _make_chunk("d3", "c.md", "gamma")
    citations = reciprocal_rank_fusion(
        dense_ranked=[(c1, 0.9), (c2, 0.7)],
        bm25_ranked=[(c2, 4.5), (c3, 2.0)],
        top_k=3,
        rrf_k=60,
        mode="hybrid",
    )
    # c2 appears in both rankings (rank 2 dense + rank 1 bm25) -> wins RRF!
    assert citations[0].doc_id == "d2"
    assert citations[0].rrf_score is not None
    assert citations[0].dense_score == 0.7
    assert citations[0].bm25_score == 4.5


def test_store_deduplication_filter_and_delete():
    client = chromadb.EphemeralClient()
    settings = Settings(
        collection_name="test_store_ops",
        embedding_provider="hash",
        embedding_model="deterministic-hash-256",
    )
    store = KnowledgeBaseStore(
        settings=settings,
        embedder=HashingEmbedder(),
        chroma_client=client,
    )

    def _parsed(source: str, text: str) -> ParsedDocument:
        sha = compute_sha256(text.encode("utf-8"))
        did = f"doc_{sha[:16]}"
        return ParsedDocument(
            doc_id=did,
            source=source,
            file_type="md",
            sha256=sha,
            char_count=len(text),
            chunks=[
                DocumentChunk(
                    chunk_id=f"{did}_c0000",
                    doc_id=did,
                    text=text,
                    metadata={
                        "doc_id": did,
                        "source": source,
                        "file_type": "md",
                        "chunk_index": 0,
                        "sha256": sha,
                        "char_count": len(text),
                    },
                )
            ],
        )

    p1 = _parsed("errors.md", "Mã lỗi E-DB-4091 xảy ra khi xung đột khóa hàng MySQL.")
    p2 = _parsed("rag.md", "Hybrid retrieval kết hợp dense vector và BM25.")

    r1 = store.ingest_parsed_document(p1)
    r_dup = store.ingest_parsed_document(p1)
    r2 = store.ingest_parsed_document(p2)

    assert r1.status == "indexed"
    assert r_dup.status == "skipped_duplicate"
    assert r2.status == "indexed"
    assert len(store.list_documents()) == 2

    # Source filter restricts search scope
    res, _ = store.search("E-DB-4091", top_k=3, mode="hybrid", source_filter="rag.md")
    assert all(c.source == "rag.md" for c in res)

    deleted = store.delete_document(p1.doc_id)
    assert deleted == 1
    assert len(store.list_documents()) == 1
