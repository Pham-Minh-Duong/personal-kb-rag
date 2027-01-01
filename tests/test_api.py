"""FastAPI integration tests using ephemeral ChromaDB + mocked Ollama generator."""

import json
import uuid

import chromadb
from fastapi.testclient import TestClient

from app import create_app
from src.config import Settings
from src.embeddings import HashingEmbedder
from src.rag_chain import REFUSAL_MESSAGE, RAGEngine
from src.vector_db import KnowledgeBaseStore


class FakeRAGEngine(RAGEngine):
    def check_ollama(self) -> bool:
        return True

    def _generate_ollama(self, prompt: str, model: str) -> str:
        return "Theo tài liệu, Docker và Ollama được sử dụng [1]."

    def _stream_ollama(self, prompt: str, model: str):
        yield "Docker "
        yield "và Ollama [1]."


def _make_client() -> TestClient:
    collection = f"api_test_{uuid.uuid4().hex[:8]}"
    settings = Settings(
        collection_name=collection,
        embedding_provider="hash",
        embedding_model="deterministic-hash-256",
        min_relevance_score=0.25,
        max_upload_mb=1,
    )
    store = KnowledgeBaseStore(
        settings=settings,
        embedder=HashingEmbedder(),
        chroma_client=chromadb.EphemeralClient(),
    )
    engine = FakeRAGEngine(store=store, settings=settings)
    app = create_app(settings=settings, store=store, engine=engine)
    return TestClient(app)


def test_health_and_ready():
    with _make_client() as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert "X-Process-Time-Ms" in r.headers
        body = r.json()
        assert body["status"] == "ok"
        assert body["ollama_reachable"] is True
        assert client.get("/ready").status_code == 200
        ui = client.get("/")
        assert ui.status_code == 200
        assert "view-lab" in ui.text
        models = client.get("/models")
        assert models.status_code == 200
        assert "models" in models.json()


def test_upload_dedup_search_chat_and_delete():
    with _make_client() as client:
        content = "Dự án dùng FastAPI, ChromaDB, Docker và Ollama llama3.2 cho RAG cục bộ.".encode(
            "utf-8"
        )
        r1 = client.post(
            "/documents/upload",
            files={"file": ("stack.md", content, "text/markdown")},
        )
        assert r1.status_code == 200
        assert r1.json()["status"] == "indexed"
        doc_id = r1.json()["doc_id"]

        # Duplicate upload is skipped by SHA-256 hash
        r2 = client.post(
            "/documents/upload",
            files={"file": ("stack_copy.md", content, "text/markdown")},
        )
        assert r2.status_code == 200
        assert r2.json()["status"] == "skipped_duplicate"

        # Unsupported extension rejected
        bad = client.post(
            "/documents/upload",
            files={"file": ("virus.exe", b"MZ", "application/octet-stream")},
        )
        assert bad.status_code == 400

        # Hybrid search returns ranked citation
        sr = client.post(
            "/search",
            json={"query": "Ollama ChromaDB Docker", "mode": "hybrid", "top_k": 3},
        )
        assert sr.status_code == 200
        assert len(sr.json()["results"]) == 1
        assert sr.json()["results"][0]["source"] == "stack.md"

        # Grounded chat returns citations
        cr = client.post(
            "/chat",
            json={"question": "Dự án dùng công nghệ gì với Ollama?", "mode": "hybrid"},
        )
        assert cr.status_code == 200
        cb = cr.json()
        assert cb["grounded"] is True
        assert "[1]" in cb["answer"]
        assert len(cb["citations"]) == 1

        # Unrelated query triggers refusal gate (anti-hallucination)
        ref = client.post(
            "/chat",
            json={
                "question": "xyzzy plugh quantum banana recipe",
                "mode": "hybrid",
                "min_relevance": 0.9,
            },
        )
        assert ref.status_code == 200
        assert ref.json()["grounded"] is False
        assert ref.json()["answer"] == REFUSAL_MESSAGE

        # SSE streaming returns citations -> tokens -> done
        with client.stream(
            "POST",
            "/chat/stream",
            json={"question": "Docker Ollama", "mode": "hybrid"},
        ) as resp:
            assert resp.status_code == 200
            raw = resp.read().decode("utf-8")
        assert "event: citations" in raw
        assert "event: token" in raw
        assert "event: done" in raw
        for line in raw.splitlines():
            if line.startswith("data: "):
                json.loads(line[6:])

        # Delete removes doc cleanly
        dr = client.delete(f"/documents/{doc_id}")
        assert dr.status_code == 200
        assert dr.json()["deleted_chunks"] == 1
        assert client.delete(f"/documents/{doc_id}").status_code == 404
