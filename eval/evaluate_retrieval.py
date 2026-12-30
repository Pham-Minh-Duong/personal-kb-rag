"""Reproducible retrieval evaluation harness: Dense vs BM25 vs Hybrid (RRF).

Usage:
    python -m eval.evaluate_retrieval --provider ollama --model nomic-embed-text --top-k 3
    python -m eval.evaluate_retrieval --provider hash --top-k 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import chromadb

from src.config import Settings
from src.document_loader import DocumentChunk, ParsedDocument, compute_sha256
from src.embeddings import create_embedder
from src.schemas import RetrievalMode
from src.vector_db import KnowledgeBaseStore

DEFAULT_DATASET = Path(__file__).parent / "benchmark_dataset.json"


def _build_temp_store(
    documents: list[dict[str, str]],
    provider: str,
    model_name: str,
    ollama_base_url: str,
) -> KnowledgeBaseStore:
    # Ephemeral in-memory Chroma client keeps benchmark isolated from user data
    client = chromadb.EphemeralClient()
    collection_name = f"eval_{provider}_{abs(hash(model_name)) % 100000}"
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    settings = Settings(
        chroma_mode="persistent",
        collection_name=collection_name,
        embedding_provider=provider,
        embedding_model=model_name,
        ollama_base_url=ollama_base_url,
    )
    embedder = create_embedder(
        provider=provider,
        model_name=model_name,
        ollama_base_url=ollama_base_url,
    )
    store = KnowledgeBaseStore(settings=settings, embedder=embedder, chroma_client=client)

    for doc in documents:
        doc_id = doc["id"]
        text = doc["text"]
        sha = compute_sha256(text.encode("utf-8"))
        parsed = ParsedDocument(
            doc_id=doc_id,
            source=doc["source"],
            file_type=Path(doc["source"]).suffix.lstrip(".") or "txt",
            sha256=sha,
            char_count=len(text),
            chunks=[
                DocumentChunk(
                    chunk_id=f"{doc_id}_c0000",
                    doc_id=doc_id,
                    text=text,
                    metadata={
                        "doc_id": doc_id,
                        "source": doc["source"],
                        "file_type": Path(doc["source"]).suffix.lstrip(".") or "txt",
                        "chunk_index": 0,
                        "sha256": sha,
                        "char_count": len(text),
                    },
                )
            ],
        )
        store.ingest_parsed_document(parsed, force=True)

    return store


def evaluate(
    dataset_path: Path = DEFAULT_DATASET,
    provider: str = "ollama",
    model_name: str = "nomic-embed-text",
    ollama_base_url: str = "http://localhost:11434",
    top_k: int = 3,
) -> dict[str, Any]:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    documents = data["documents"]
    queries = data["queries"]

    store = _build_temp_store(
        documents=documents,
        provider=provider,
        model_name=model_name,
        ollama_base_url=ollama_base_url,
    )

    modes: list[RetrievalMode] = ["dense", "bm25", "hybrid"]
    summary: dict[str, dict[str, float]] = {}

    for mode in modes:
        hits = 0
        hit_at_1 = 0
        recall_sum = 0.0
        rr_sum = 0.0
        latency_sum = 0.0

        for item in queries:
            relevant = set(item["relevant"])
            citations, latency_ms = store.search(query=item["query"], top_k=top_k, mode=mode)
            retrieved_ids = [c.doc_id for c in citations]
            latency_sum += latency_ms

            if retrieved_ids and retrieved_ids[0] in relevant:
                hit_at_1 += 1

            matched = relevant.intersection(retrieved_ids)
            if matched:
                hits += 1
            recall_sum += len(matched) / len(relevant)

            rr = 0.0
            for rank, doc_id in enumerate(retrieved_ids, start=1):
                if doc_id in relevant:
                    rr = 1.0 / rank
                    break
            rr_sum += rr

        n = len(queries)
        summary[mode] = {
            "hit_at_1": round(hit_at_1 / n, 4),
            f"hit_at_{top_k}": round(hits / n, 4),
            f"recall_at_{top_k}": round(recall_sum / n, 4),
            "mrr": round(rr_sum / n, 4),
            "avg_latency_ms": round(latency_sum / n, 2),
        }

    return {
        "dataset": str(dataset_path.name),
        "num_documents": len(documents),
        "num_queries": len(queries),
        "provider": provider,
        "embedding_model": model_name,
        "top_k": top_k,
        "results": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Dense vs BM25 vs Hybrid (RRF) retrieval")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--provider", choices=["ollama", "sentence_transformers", "hash"], default="ollama")
    parser.add_argument("--model", default="")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    default_models = {
        "ollama": "nomic-embed-text",
        "sentence_transformers": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "hash": "deterministic-hash-256",
    }
    model_name = args.model or default_models[args.provider]

    report = evaluate(
        dataset_path=args.dataset,
        provider=args.provider,
        model_name=model_name,
        ollama_base_url=args.ollama_url,
        top_k=args.top_k,
    )

    k = report["top_k"]
    print(f"\n=== Retrieval Benchmark ({report['num_documents']} docs, {report['num_queries']} queries, top_k={k}) ===")
    print(f"Provider: {report['provider']} | Model: {report['embedding_model']}\n")
    print(f"{'Mode':<10} {'Hit@1':>8} {f'Hit@{k}':>8} {f'Recall@{k}':>10} {'MRR':>8} {'Latency(ms)':>13}")
    print("-" * 61)
    for mode, m in report["results"].items():
        print(
            f"{mode:<10} {m['hit_at_1']:>8.4f} {m[f'hit_at_{k}']:>8.4f} "
            f"{m[f'recall_at_{k}']:>10.4f} {m['mrr']:>8.4f} {m['avg_latency_ms']:>13.2f}"
        )

    if args.output_json:
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
